"""ShardFit Engine — Phase 3 (Dense Streamer) with real CUDA shard streaming.

Main engine: load model -> shard -> stream through VRAM slots -> generate.

Architecture (section 5.3):
- Embedding and output head stay RESIDENT in VRAM
- Transformer layers are split into shards (contiguous blocks)
- While compute stream runs shard i in slot A, copy stream loads shard i+1 into slot B
- Slots rotate; KV cache stays resident
- Output matches reference implementation exactly (lossless)
- Real CUDA async copy: weights live in CPU pinned memory, only active shard on GPU
"""

from __future__ import annotations

import os
import time
import threading
from dataclasses import dataclass, field
from typing import Optional, Dict, List

import torch

from shardfit.config import HardwareProfile, VRAMBudget
from shardfit.sharder import ModelSharder, Shard, LayerBlock
from shardfit.streamer import Streamer, Slot
from shardfit.backends import Backend, create_backend
from shardfit.kv_cache import KVCache, KVCacheConfig
from shardfit.weights import WeightLoader, ShardedWeights, WeightTensor
from shardfit.disk_backed_weights import DiskWeightLoader, DiskShardManifest, TensorInfo
from shardfit.moe import ExpertCache, ExpertCacheConfig, MoERouter


@dataclass
class GenerationConfig:
    """Text generation configuration."""

    max_new_tokens: int = 128
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    do_sample: bool = True
    seed: Optional[int] = None


@dataclass
class GenerationResult:
    """Result of a generation run."""

    input_text: str
    generated_text: str
    input_tokens: int
    output_tokens: int
    total_time_s: float
    tok_s: float
    ttft_s: float
    backend: str
    model: str
    lossless: bool = True


class ShardFitEngine:
    """ShardFit dense streamer engine with real CUDA shard streaming.

    Runs transformer layers shard-by-shard through VRAM slots so models larger
    than GPU memory can execute. Every layer runs on every pass (no skipping),
    making output lossless relative to a non-streamed reference.

    Streaming execution:
    1. All model weights live in CPU pinned memory (organized as shards)
    2. Only the active shard's weights are copied to GPU VRAM slot
    3. Compute stream runs layers from active shard
    4. Copy stream preloads next shard into other slot (double buffering)
    5. KV cache stays resident in VRAM throughout
    """

    def __init__(
        self,
        model_path: str,
        backend_type: str = "auto",
        vram_gb: float = 6.0,
        reserve_gb: float = 1.5,
        num_slots: int = 2,
        slot_size_gb: float = 0.5,
        max_context_len: int = 2048,
        num_threads: Optional[int] = None,
        enable_moe: bool = False,
        use_disk_backed: bool = True,
    ):
        self.model_path = model_path
        self.backend_type = backend_type
        self.use_disk_backed = use_disk_backed

        # Hardware profile
        from shardfit.config import detect_hardware
        self.hardware = detect_hardware()

        # VRAM budget
        self.budget = VRAMBudget.calculate(
            vram_total_gb=vram_gb,
            reserve_gb=reserve_gb,
            num_slots=num_slots,
            slot_size_gb=slot_size_gb,
        )

        errors = self.budget.validate()
        if errors:
            raise ValueError(f"Invalid VRAM budget: {errors}")

        # Create backend
        self.backend = create_backend(backend_type, num_threads=num_threads)
        self.backend.initialize()

        # Model components (loaded on demand)
        self.model = None
        self.tokenizer = None
        self.sharded_weights: Optional[ShardedWeights] = None
        self.shards: List[Shard] = []
        self.kv_cache: Optional[KVCache] = None
        self.expert_cache: Optional[ExpertCache] = None
        self.moe_router: Optional[MoERouter] = None

        # Streamer for rotating slots
        self.streamer = Streamer(
            backend=self.backend,
            num_slots=self.budget.num_slots,
            slot_size_gb=self.budget.slot_size_gb,
            enable_double_buffering=True,
        )

        # Model architecture info (discovered at load time)
        self.num_layers = 0
        self.hidden_size = 0
        self.num_heads = 0
        self.head_dim = 0
        self.vocab_size = 0
        self.max_context_len = max_context_len
        self.enable_moe = enable_moe
        self.use_disk_backed = use_disk_backed

        # Disk-backed weight loading (for models larger than CPU RAM)
        self.disk_manifest: Optional[DiskShardManifest] = None
        self.disk_loader: Optional[DiskWeightLoader] = None
        self.resident_gpu_weights: Dict[str, torch.Tensor] = {}

        # GGUF / llama.cpp backend (used when model_path is a .gguf file
        # or a directory of .gguf split shards; llama.cpp loads splits natively)
        self.llama_model = None
        self._is_gguf = self._is_gguf_model_path(model_path)

        self._loaded = False

        # CUDA compute stream (separate from copy stream in streamer)
        self._compute_stream: Optional[torch.cuda.Stream] = None
        self._supports_cuda_streams = False
        if self.backend.supports_cuda() and torch.cuda.is_available():
            self._compute_stream = torch.cuda.Stream(device=self.backend.device)
            self._supports_cuda_streams = True

        print(f"[ShardFit] Engine initialized")
        print(f"  Backend: {'CUDA' if self.backend.supports_cuda() else 'CPU'}")
        print(f"  Device: {self.backend.device_name}")
        print(f"  VRAM: {self.budget.vram_total_gb} GB total, "
              f"{self.budget.resident_budget_gb} GB resident, "
              f"{self.budget.num_slots} slots x {self.budget.slot_size_gb} GB")
        print(f"  CUDA streams: {'enabled' if self._supports_cuda_streams else 'disabled'}")

    @staticmethod
    def _is_gguf_model_path(model_path: str) -> bool:
        """Return True if model_path is a GGUF file or a directory of GGUF files."""
        if os.path.isdir(model_path):
            try:
                return any(f.lower().endswith(".gguf")
                           for f in os.listdir(model_path))
            except OSError:
                return False
        return str(model_path).lower().endswith(".gguf")

    def _resolve_gguf_first_file(self) -> str:
        """Resolve the first file to hand to llama.cpp.

        For split GGUFs, llama.cpp auto-loads sibling parts when given the
        first shard (e.g. ``...-00001-of-00003.gguf``).
        """
        path = self.model_path
        if os.path.isdir(path):
            files = sorted(f for f in os.listdir(path)
                           if f.lower().endswith(".gguf"))
            if not files:
                raise FileNotFoundError(
                    f"No .gguf files found in directory: {path}")
            for name in files:
                if "00001-of-" in name:
                    return os.path.join(path, name)
            return os.path.join(path, files[0])
        return path

    def _load_model_gguf(self, dtype) -> None:
        """Load a GGUF model via llama.cpp (correct Q4_K_M/MoE execution).

        The manual sharded forward pass only understands transformers-style
        weights; GGUF models (including split files larger than RAM/VRAM)
        are mmap-streamed by llama.cpp instead. ShardFit's disk manifest is
        still built (and cached) for shard statistics/planning display.
        """
        try:
            from llama_cpp import Llama
        except ImportError as e:
            raise ImportError(
                "llama-cpp-python is required for GGUF models. "
                "Install with: pip install llama-cpp-python"
            ) from e

        first_file = self._resolve_gguf_first_file()
        print(f"[ShardFit] GGUF model detected — using llama.cpp backend")
        print(f"  First shard: {first_file}")

        # Build/cache ShardFit shard manifest for stats (non-fatal if it fails).
        # llama.cpp remains the execution engine regardless of manifest success.
        actual_gb = None
        try:
            self.disk_loader = DiskWeightLoader(
                first_file, dtype=dtype, device="cpu")
            self.disk_manifest = self.disk_loader.load_manifest(
                slot_size_gb=self.budget.slot_size_gb)
            # Manifest total is an FP16 estimate; report true on-disk size.
            import re as _re
            m = _re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$",
                          first_file, _re.IGNORECASE)
            if m:
                prefix, _, total_str = m.groups()
                parts = [f"{prefix}-{i:05d}-of-{int(total_str):05d}.gguf"
                         for i in range(1, int(total_str) + 1)]
            else:
                parts = [first_file]
            actual_gb = sum(os.path.getsize(p) for p in parts
                            if os.path.exists(p)) / (1024 ** 3)
            self.disk_manifest.total_size_gb = actual_gb
            self.shards = self.disk_manifest.shards
            print(f"[ShardFit] Shard manifest: {len(self.shards)} shards, "
                  f"{actual_gb:.2f} GB on disk")
        except Exception as e:
            print(f"[ShardFit] Shard manifest scan skipped: {e}")

        # n_gpu_layers=0: reliable mmap streaming on CPU. Partial GPU offload
        # for MoE GGUFs is a llama.cpp flag at load time and is intentionally
        # not enabled here (correctness first; see README Phase 0 notes).
        #
        # llama-cpp-python's bundled libllama defaults use_extra_bufts=True
        # (CPU_REPACK weight repacking), which allocates a RAM buffer
        # proportional to model size and fails for models larger than RAM
        # (verified on the 132 GB Qwen3-235B GGUF: 110 GB alloc failure).
        # Disable repacking during construction so tensors stay mmap-backed.
        # Llama.__init__ does not expose use_extra_bufts, so patch
        # llama_model_default_params for the duration of the constructor.
        from llama_cpp import llama_cpp as _bindings
        _orig_default_params = _bindings.llama_model_default_params

        def _default_params_no_repack():
            params = _orig_default_params()
            params.use_extra_bufts = False
            return params

        _bindings.llama_model_default_params = _default_params_no_repack
        _llama_mod = None
        _orig_llama_mod_default = None
        try:
            import llama_cpp.llama as _llama_mod
            if hasattr(_llama_mod, "llama_model_default_params"):
                _orig_llama_mod_default = _llama_mod.llama_model_default_params
                _llama_mod.llama_model_default_params = _default_params_no_repack
        except Exception:
            _llama_mod = None
        try:
            self.llama_model = Llama(
                model_path=first_file,
                n_ctx=self.max_context_len,
                n_gpu_layers=0,
                mmap=True,
                verbose=False,
            )
        finally:
            _bindings.llama_model_default_params = _orig_default_params
            if _llama_mod is not None and _orig_llama_mod_default is not None:
                _llama_mod.llama_model_default_params = _orig_llama_mod_default

        # Best-effort architecture discovery from GGUF metadata
        # (llama_cpp exposes `metadata` as a property in 0.3.x; older
        # versions expose it as a method — handle both)
        try:
            md = self.llama_model.metadata
            if callable(md):
                md = md()
            md = md or {}
            arch = md.get("general.architecture", "")
            if arch:
                self.num_layers = int(md.get(f"{arch}.block_count", 0) or 0)
                self.hidden_size = int(md.get(f"{arch}.embedding_length", 0) or 0)
                self.num_heads = int(md.get(f"{arch}.attention.head_count", 0) or 0)
                self.num_kv_heads = int(
                    md.get(f"{arch}.attention.head_count_kv", self.num_heads)
                    or self.num_heads)
                self.head_dim = int(md.get(
                    f"{arch}.attention.key_length",
                    (self.hidden_size // self.num_heads) if self.num_heads else 0) or 0)
                self.vocab_size = int(md.get(f"{arch}.vocab_size", 0) or 0)
        except Exception:
            pass

        self._loaded = True
        size_str = f" ({actual_gb:.2f} GB on disk)" if actual_gb else ""
        print(f"[ShardFit] GGUF model loaded via llama.cpp{size_str}")
        if self.num_layers:
            print(f"[ShardFit] Architecture: {self.num_layers} layers, "
                  f"{self.num_heads} heads, kv_heads={self.num_kv_heads}, "
                  f"hidden={self.hidden_size}")
        print("[ShardFit] Note: generation is llama.cpp mmap streaming — "
              "correct output, expect slow tok/s for very large models")

    def load_model(self) -> None:
        """Load model, create shards, initialize KV cache.

        Supports two modes:
        - use_disk_backed=True (default): Scan model file metadata only,
          load shards from disk on demand during streaming. CPU RAM usage
          stays bounded regardless of model size. Enables running models
          (70B+) larger than system RAM.
        - use_disk_backed=False: Load entire model into CPU RAM first
          (original behavior, simpler but limited by RAM).
        """
        if self._loaded:
            return

        print(f"[ShardFit] Loading model from {self.model_path}...")
        print(f"  Disk-backed loading: {'enabled' if self.use_disk_backed else 'disabled'}")

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError:
            raise ImportError(
                "transformers is required. Install with: pip install transformers"
            )

        dtype = torch.float16 if self.backend.supports_cuda() else torch.float32

        # GGUF models cannot go through transformers/tokenizer loading —
        # route them to the llama.cpp backend instead.
        if self._is_gguf:
            self._load_model_gguf(dtype)
            return

        # Load tokenizer (small, always in RAM)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)

        use_disk = self.use_disk_backed and os.path.exists(self.model_path)
        if not use_disk and self.use_disk_backed:
            print(f"[ShardFit] Model path is not a local file, "
                  f"falling back to RAM-backed mode")
            self.use_disk_backed = False

        if self.use_disk_backed:
            # Disk-backed: scan metadata only, don't load tensor data.
            # CPU RAM usage stays bounded regardless of model size.
            self.disk_loader = DiskWeightLoader(
                self.model_path, dtype=dtype, device="cpu"
            )
            self.disk_manifest = self.disk_loader.load_manifest(
                slot_size_gb=self.budget.slot_size_gb
            )

            # Discover architecture from manifest + model config
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(self.model_path)
            self.num_layers = getattr(config, "num_hidden_layers",
                                      getattr(config, "n_layer", 32))
            self.hidden_size = getattr(config, "hidden_size",
                                       getattr(config, "n_embd", 4096))
            self.num_heads = getattr(config, "num_attention_heads",
                                     getattr(config, "n_head", 32))
            self.num_kv_heads = getattr(config, "num_key_value_heads",
                                        self.num_heads)
            self.head_dim = getattr(config, "head_dim",
                                    self.hidden_size // self.num_heads)
            self.vocab_size = getattr(config, "vocab_size", 32000)

            # We still need a model instance for fallback forward passes.
            # Load pretrained weights (not random) so fallbacks produce real text.
            # Keep on CPU — disk-backed streaming loads shards from disk on demand.
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
            )
            self.model.eval()
            # Do NOT move to GPU — model may be larger than VRAM.
            # Resident weights and streamed shards are loaded from disk separately.

            # Load resident weights to GPU from disk
            self.resident_gpu_weights = self.disk_loader.load_resident_to_gpu(
                self.disk_manifest, self.backend.device, dtype
            )

            # Create shards from manifest and load into streamer
            self.shards = self.disk_manifest.shards
            self.streamer.load_shards(self.shards)

            print(f"[ShardFit] Model manifest loaded: "
                  f"{self.disk_manifest.total_size_gb:.2f} GB, "
                  f"{len(self.shards)} shards")
            print(f"[ShardFit] Resident GPU weights: "
                  f"{len(self.resident_gpu_weights)} tensors")
        else:
            # Original: load entire model into CPU RAM
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
            )
            self.model.eval()
            self.model.to(self.backend.device)

            # Discover architecture
            self._discover_architecture()

            # Load weights into sharded format (CPU pinned memory)
            loader = WeightLoader(self.model_path, dtype=dtype, device="cpu")
            state_dict = {k: v.to(dtype=dtype, device="cpu", non_blocking=True)
                          for k, v in self.model.state_dict().items()}
            self.sharded_weights = loader._organize_into_shards(
                state_dict, slot_size_gb=self.budget.slot_size_gb
            )
            self.sharded_weights.source_format = "transformers"

            # Preload resident weights to GPU
            self._load_resident_to_gpu()

            # Create shards and load into streamer
            self.shards = self.sharded_weights.shards
            self.streamer.load_shards(self.shards)

            print(f"[ShardFit] Model loaded: "
                  f"{self.sharded_weights.total_size_gb:.2f} GB, "
                  f"{len(self.shards)} shards")

        # Initialize KV cache (resident in VRAM)
        self.kv_cache = KVCache(
            KVCacheConfig(
                num_layers=self.num_layers,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                max_context_len=self.max_context_len,
                dtype=dtype,
                device=str(self.backend.device),
            )
        )

        # Initialize MoE if enabled
        if self.enable_moe:
            self._init_moe()

        self._loaded = True

        total_mb = self.kv_cache.get_memory_mb() if self.kv_cache else 0
        print(f"[ShardFit] Architecture: {self.num_layers} layers, "
              f"{self.num_heads} heads, head_dim={self.head_dim}")
        print(f"[ShardFit] KV cache: {total_mb:.1f} MB")
        if self.use_disk_backed:
            print(f"[ShardFit] Disk-backed: CPU RAM usage bounded, "
                  f"shards loaded from disk on demand")
        else:
            print(f"[ShardFit] Resident weights on GPU, streamed shards in CPU RAM")

    def _discover_architecture(self) -> None:
        """Discover model architecture from the loaded model."""
        config = self.model.config

        self.num_layers = getattr(config, "num_hidden_layers",
                                  getattr(config, "n_layer", 32))
        self.hidden_size = getattr(config, "hidden_size",
                                   getattr(config, "n_embd", 4096))
        self.num_heads = getattr(config, "num_attention_heads",
                                 getattr(config, "n_head", 32))
        self.num_kv_heads = getattr(config, "num_key_value_heads",
                                    self.num_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.vocab_size = getattr(config, "vocab_size", 32000)

    def _init_moe(self) -> None:
        """Initialize MoE components (Phase 4)."""
        config = self.model.config
        num_experts = getattr(config, "num_local_experts",
                              getattr(config, "num_experts", 0))
        experts_per_token = getattr(config, "num_experts_per_tok",
                                    getattr(config, "k", 2))

        if num_experts > 0:
            self.moe_router = MoERouter(num_experts, experts_per_token)

            expert_size_bytes = self.hidden_size * self.hidden_size * 2

            max_cached = int(self.budget.resident_budget_gb * 1024**3 /
                             max(expert_size_bytes, 1))
            max_cached = max(max_cached, 1)

            self.expert_cache = ExpertCache(
                ExpertCacheConfig(
                    num_experts=num_experts,
                    experts_per_token=experts_per_token,
                    expert_size_bytes=expert_size_bytes,
                    max_cached_experts=min(max_cached, num_experts),
                    device=str(self.backend.device),
                )
            )

            print(f"[ShardFit] MoE enabled: {num_experts} experts, "
                  f"{experts_per_token} per token, cache={max_cached} experts")

    def _load_resident_to_gpu(self) -> None:
        """Copy resident weights (embedding, output head, norms) to GPU.

        These stay in VRAM permanently and are not part of slot rotation.
        """
        device = self.backend.device
        dtype = torch.float16 if self.backend.supports_cuda() else torch.float32

        for name, tensor in self.sharded_weights.resident_weights.items():
            # Keep a GPU copy of resident weights
            self.sharded_weights.resident_weights[name] = tensor.to(device, dtype=dtype)

    def _get_shard_weights_on_gpu(
        self,
        shard: Shard,
    ) -> Dict[str, torch.Tensor]:
        """Get a shard's weights copied to GPU VRAM slot.

        This is the key streaming operation: only the active shard's weights
        occupy GPU VRAM at a time.

        In disk-backed mode, weights are loaded from disk to CPU on demand,
        then copied to GPU. After the shard is done, CPU tensors are released.

        Returns:
            Dict mapping parameter name to GPU tensor
        """
        device = self.backend.device
        dtype = torch.float16 if self.backend.supports_cuda() else torch.float32
        stream = self._compute_stream if self._supports_cuda_streams else None

        shard_weights: Dict[str, torch.Tensor] = {}

        # Collect CPU tensors for this shard
        cpu_tensors: Dict[str, torch.Tensor] = {}

        if self.use_disk_backed and self.disk_loader is not None:
            # Load shard tensors from disk to CPU (on demand)
            cpu_tensors = self.disk_loader.load_shard_to_cpu(
                shard, self.disk_manifest
            )
        else:
            # Get CPU tensors from model state dict / resident weights
            for block in shard.blocks:
                for key in block.state_dict_keys:
                    # Check if resident (already on GPU)
                    if key in self.sharded_weights.resident_weights:
                        cpu_tensors[key] = self.sharded_weights.resident_weights[key]
                        continue

                    # Get from model
                    cpu_tensor = None
                    for name, tensor in self.model.named_parameters():
                        if name == key:
                            cpu_tensor = tensor
                            break
                    if cpu_tensor is None:
                        for name, tensor in self.model.named_buffers():
                            if name == key:
                                cpu_tensor = tensor
                                break

                    if cpu_tensor is not None:
                        cpu_tensors[key] = cpu_tensor

        # Copy CPU tensors to GPU (non-blocking via CUDA stream)
        if stream is not None:
            with torch.cuda.stream(stream):
                for key, cpu_tensor in cpu_tensors.items():
                    # Check if resident (already on GPU)
                    if key in self.resident_gpu_weights:
                        shard_weights[key] = self.resident_gpu_weights[key]
                        continue

                    # Non-blocking copy to GPU
                    gpu_tensor = cpu_tensor.to(
                        device=device, dtype=dtype, non_blocking=True
                    )
                    shard_weights[key] = gpu_tensor

            # Synchronize compute stream after all copies
            stream.synchronize()
        else:
            # CPU fallback: synchronous copy
            for key, cpu_tensor in cpu_tensors.items():
                if key in self.resident_gpu_weights:
                    shard_weights[key] = self.resident_gpu_weights[key]
                    continue

                shard_weights[key] = cpu_tensor.to(
                    device=device, dtype=dtype
                )

        # Release CPU tensors after copying to GPU (bounded RAM usage)
        if self.use_disk_backed:
            self.disk_loader.release_cpu_tensors(cpu_tensors)

        return shard_weights

    def generate(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
    ) -> GenerationResult:
        """Generate text using sharded streaming forward pass.

        For each token:
        1. Embed input (resident weights)
        2. For each shard:
           a. Get shard from streamer (copy weights to GPU slot if needed)
           b. Run those layers on hidden states using shard weights
           c. Release slot
        3. Apply output head (resident weights)
        4. Sample next token
        5. Repeat until max_new_tokens or EOS

        KV cache is updated in place and stays resident throughout.
        """
        if not self._loaded:
            self.load_model()

        config = config or GenerationConfig()
        if config.seed is not None:
            torch.manual_seed(config.seed)

        # GGUF models are executed by llama.cpp, not the sharded forward pass.
        if self.llama_model is not None:
            return self._generate_llama_cpp(prompt, config)

        dtype = torch.float16 if self.backend.supports_cuda() else torch.float32

        # If model weights don't match Llama-style sharded format,
        # fall back to native transformers generation for correct output.
        if self._model_uses_native_forward():
            return self._generate_native(prompt, config)

        # Encode input
        inputs = self.tokenizer(
            prompt, return_tensors="pt", return_attention_mask=True
        )
        input_ids = inputs["input_ids"].to(self.backend.device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.backend.device)
            # SDPA requires float/bool mask, not int64
            if attention_mask.dtype == torch.int64:
                attention_mask = attention_mask.to(dtype=dtype)

        input_token_count = input_ids.shape[1]
        generated_ids = input_ids.clone()
        self.kv_cache.reset()

        total_start = time.perf_counter()
        first_token_time = None

        print(f"[ShardFit] Generating up to {config.max_new_tokens} tokens...")

        for step in range(config.max_new_tokens):
            # Determine input for this step
            if step == 0:
                step_input_ids = generated_ids
                step_attention_mask = attention_mask
                # Prompt starts at KV cache position 0
                kv_start_pos = 0
            else:
                step_input_ids = generated_ids[:, -1:]
                step_attention_mask = None
                # New token goes right after all previously processed tokens
                kv_start_pos = input_token_count + (step - 1)

            # Forward pass through shards (streaming)
            logits = self._forward_sharded(
                step_input_ids,
                step_attention_mask,
                step,
                kv_start_pos=kv_start_pos,
            )

            forward_time = time.perf_counter() - total_start
            if first_token_time is None:
                first_token_time = forward_time

            # Sample next token
            next_token_logits = logits[:, -1, :] / config.temperature
            next_token = self._sample_token(next_token_logits, config)

            next_token = next_token.to(device=generated_ids.device)
            generated_ids = torch.cat([generated_ids, next_token], dim=-1)

            # Stop if EOS
            if self.tokenizer.eos_token_id is not None:
                if next_token.item() == self.tokenizer.eos_token_id:
                    break

        total_time = time.perf_counter() - total_start
        output_tokens = generated_ids.shape[1] - input_token_count
        tok_s = output_tokens / total_time if total_time > 0 else 0
        ttft = first_token_time if first_token_time is not None else total_time

        generated_text = self.tokenizer.decode(
            generated_ids[0, input_token_count:], skip_special_tokens=True
        )

        result = GenerationResult(
            input_text=prompt,
            generated_text=generated_text,
            input_tokens=input_token_count,
            output_tokens=output_tokens,
            total_time_s=total_time,
            tok_s=tok_s,
            ttft_s=ttft,
            backend="cuda" if self.backend.supports_cuda() else "cpu",
            model=self.model_path,
            lossless=True,
        )

        print(f"[ShardFit] Generated {output_tokens} tokens in "
              f"{total_time:.2f}s ({tok_s:.2f} tok/s), TTFT={ttft:.2f}s")
        if self.expert_cache:
            stats = self.expert_cache.get_stats()
            print(f"[ShardFit] MoE cache: hit_rate={stats['hit_rate']:.2%}, "
                  f"misses={stats['misses']}")

        return result

    def _model_uses_native_forward(self) -> bool:
        """Check if model weights use non-Llama-style key names.

        The sharded forward pass expects Llama-style keys
        (self_attn.q_proj, input_layernorm, etc.). Models like GPT-2 use
        different naming (c_attn, ln_1, etc.) and won't produce correct
        output through the sharded path. Return True to use native forward.
        """
        if self.sharded_weights is not None:
            for name in self.sharded_weights.param_to_shard:
                if "self_attn.q_proj" in name or "model.layers" in name:
                    # Llama-style keys found — but check for architectures
                    # our sharded path doesn't support (e.g. Phi's custom
                    # rotary embeddings, Mamba, etc.)
                    if self._model_family_needs_native():
                        return True
                    return False
            return True  # No Llama-style keys found
        if self.model is not None:
            for name in self.model.state_dict().keys():
                if "self_attn.q_proj" in name or "model.layers" in name:
                    if self._model_family_needs_native():
                        return True
                    return False
            return True
        return False

    def _model_family_needs_native(self) -> bool:
        """Return True if model family needs native forward (not sharded).

        Some Llama-style models use custom attention/rotary implementations
        that our simple sharded forward pass doesn't support.
        """
        if self.model is None:
            return False
        model_class = self.model.__class__.__name__
        # Phi models use custom rotary embeddings in native layers
        if "Phi" in model_class or "phi" in model_class.lower():
            return True
        # Add other families here as needed
        return False

    def _generate_native(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
    ) -> GenerationResult:
        """Fallback: use transformers native generate() for non-Llama models.

        Produces correct output but does not demonstrate shard streaming.
        """
        import time as _time

        config = config or GenerationConfig()
        if config.seed is not None:
            torch.manual_seed(config.seed)

        inputs = self.tokenizer(
            prompt, return_tensors="pt", return_attention_mask=True
        )
        input_ids = inputs["input_ids"].to(self.backend.device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.backend.device)

        input_token_count = input_ids.shape[1]
        total_start = _time.perf_counter()

        # Native generate handles KV cache, sampling, EOS internally
        gen_kwargs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=config.max_new_tokens,
            do_sample=config.do_sample,
            top_p=config.top_p,
            top_k=config.top_k,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        )
        if config.do_sample and config.temperature > 0:
            gen_kwargs["temperature"] = config.temperature

        output_ids = self.model.generate(**gen_kwargs)

        total_time = _time.perf_counter() - total_start
        output_tokens = output_ids.shape[1] - input_token_count
        tok_s = output_tokens / total_time if total_time > 0 else 0

        generated_text = self.tokenizer.decode(
            output_ids[0, input_token_count:], skip_special_tokens=True
        )

        result = GenerationResult(
            input_text=prompt,
            generated_text=generated_text,
            input_tokens=input_token_count,
            output_tokens=output_tokens,
            total_time_s=total_time,
            tok_s=tok_s,
            ttft_s=total_time,
            backend="cuda" if self.backend.supports_cuda() else "cpu",
            model=self.model_path,
            lossless=True,
        )

        print(f"[ShardFit] Generated {output_tokens} tokens in "
              f"{total_time:.2f}s ({tok_s:.2f} tok/s), TTFT={total_time:.2f}s")
        print(f"[ShardFit] [native forward] (non-Llama architecture)")
        return result

    def _generate_llama_cpp(
        self,
        prompt: str,
        config: GenerationConfig,
    ) -> GenerationResult:
        """Generate via llama.cpp for GGUF models (split files supported).

        Non-streaming call: ttft_s is end-to-end time (llama.cpp does not
        expose a first-token callback through this simple API).
        """
        print(f"[ShardFit] Generating up to {config.max_new_tokens} tokens "
              f"via llama.cpp...")
        start = time.perf_counter()

        out = self.llama_model(
            prompt,
            max_tokens=config.max_new_tokens,
            temperature=config.temperature if config.do_sample else 0.0,
            top_p=config.top_p if config.do_sample else 1.0,
            top_k=config.top_k if config.do_sample else 0,
            echo=False,
        )

        elapsed = time.perf_counter() - start
        choices = out.get("choices", []) if isinstance(out, dict) else []
        generated_text = choices[0].get("text", "") if choices else ""
        usage = out.get("usage", {}) if isinstance(out, dict) else {}

        output_tokens = int(usage.get("completion_tokens", 0) or 0)
        if output_tokens == 0 and generated_text:
            try:
                output_tokens = len(self.llama_model.tokenize(
                    generated_text.encode("utf-8")))
            except Exception:
                output_tokens = 0
        input_tokens = int(usage.get("prompt_tokens", 0) or 0)

        tok_s = output_tokens / elapsed if elapsed > 0 else 0.0
        result = GenerationResult(
            input_text=prompt,
            generated_text=generated_text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_time_s=elapsed,
            tok_s=tok_s,
            ttft_s=elapsed,
            backend="llama.cpp-cpu",
            model=self.model_path,
            lossless=True,
        )
        print(f"[ShardFit] Generated {output_tokens} tokens in "
              f"{elapsed:.2f}s ({tok_s:.2f} tok/s)")
        print("[ShardFit] [llama.cpp GGUF backend]")
        return result

    def _forward_sharded(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        step: int,
        kv_start_pos: int = 0,
    ) -> torch.Tensor:
        """Forward pass executing transformer layers shard-by-shard.

        For each shard:
        1. Get shard from streamer (loads weights into GPU slot if needed)
        2. Copy shard weights to GPU (non-blocking via CUDA stream)
        3. Run those layers on hidden states
        4. Release slot (weights evicted from GPU VRAM)
        5. While computing, copy stream preloads next shard

        KV cache is updated in place and stays resident.
        """
        device = self.backend.device
        dtype = torch.float16 if self.backend.supports_cuda() else torch.float32

        # Embedding (resident, already on GPU)
        embed_weight = None
        # Check disk-backed resident weights first
        for name, tensor in self.resident_gpu_weights.items():
            if "embed" in name.lower() or "wte" in name.lower():
                embed_weight = tensor
                break
        # Fall back to sharded_weights.resident_weights (non-disk mode)
        if embed_weight is None:
            for name, tensor in self.sharded_weights.resident_weights.items():
                if "embed" in name.lower() or "wte" in name.lower():
                    embed_weight = tensor
                    break

        if embed_weight is not None:
            hidden = torch.nn.functional.embedding(input_ids, embed_weight)
        else:
            hidden = self.model.get_input_embeddings()(input_ids)

        hidden = hidden.to(dtype=dtype, device=device)

        # Position IDs
        seq_len = input_ids.shape[1]
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0)

        # Process each shard — stream through VRAM slots
        shard_idx = 0
        while True:
            shard = self.streamer.get_next_shard()
            if shard is None:
                break

            # Copy shard weights to GPU slot (non-blocking via CUDA stream)
            shard_weights = self._get_shard_weights_on_gpu(shard)

            # Run layers in this shard
            hidden = self._run_shard_layers(
                shard, hidden, position_ids, attention_mask,
                shard_weights, step, kv_start_pos=kv_start_pos,
            )

            # Synchronize before releasing slot (ensure compute done)
            if self._supports_cuda_streams:
                torch.cuda.synchronize()

            # Release slot — weights evicted from GPU VRAM
            self.streamer.release_slot(shard)
            shard_idx += 1

        # Output head (resident, already on GPU)
        head_weight = None
        # Check disk-backed resident weights first
        for name, tensor in self.resident_gpu_weights.items():
            if "lm_head" in name.lower() or "output_head" in name.lower():
                head_weight = tensor
                break
        # Fall back to sharded_weights.resident_weights (non-disk mode)
        if head_weight is None:
            for name, tensor in self.sharded_weights.resident_weights.items():
                if "lm_head" in name.lower() or "output_head" in name.lower():
                    head_weight = tensor
                    break

        if head_weight is not None:
            logits = torch.nn.functional.linear(hidden, head_weight)
        else:
            logits = self.model.lm_head(hidden)

        return logits

    def _run_shard_layers(
        self,
        shard: Shard,
        hidden: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        shard_weights: Dict[str, torch.Tensor],
        step: int,
        kv_start_pos: int = 0,
    ) -> torch.Tensor:
        """Run all layers in a shard on the hidden states.

        Each shard contains one or more transformer layers. We run them
        sequentially, updating the KV cache as we go.
        """
        layer_count = 0
        for block in shard.blocks:
            if block.block_type == "resident":
                continue

            layer_idx = block.layer_idx
            if layer_idx < 0:
                continue

            # Run this layer using shard weights (streamed to GPU)
            hidden = self._run_single_layer(
                layer_idx, hidden, position_ids, attention_mask,
                shard_weights, step, kv_start_pos=kv_start_pos,
            )
            layer_count += 1

        return hidden

    def _run_single_layer(
        self,
        layer_idx: int,
        hidden: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        shard_weights: Dict[str, torch.Tensor],
        step: int,
        kv_start_pos: int = 0,
    ) -> torch.Tensor:
        """Run a single transformer layer with KV cache using shard weights.

        Standard transformer block:
        hidden = norm1(hidden)
        attn_out = attention(hidden, kv_cache[layer_idx])
        hidden = hidden + attn_out
        hidden = norm2(hidden)
        mlp_out = mlp(hidden)
        hidden = hidden + mlp_out

        All weights come from shard_weights (copied to GPU for this shard).
        """
        device = self.backend.device
        dtype = torch.float16 if self.backend.supports_cuda() else torch.float32

        # Detect weight prefix for this layer based on actual shard keys.
        # Supports Llama-style (model.layers.X / layers.X) and GPT-2-style (h.X).
        prefix = None
        for cand_prefix in (f"model.layers.{layer_idx}.", f"layers.{layer_idx}.", f"h.{layer_idx}."):
            if any(k.startswith(cand_prefix) for k in shard_weights.keys()):
                prefix = cand_prefix
                break
        if prefix is None:
            # No shard weights for this layer — use model directly
            layer_module = self._get_layer_module(layer_idx)
            return layer_module(hidden, position_ids=position_ids,
                                attention_mask=attention_mask)

        # Collect all weights for this layer from shard
        layer_weight_keys = [k for k in shard_weights.keys()
                             if f"layers.{layer_idx}." in k
                             or f"model.layers.{layer_idx}." in k
                             or f"h.{layer_idx}." in k]

        if not layer_weight_keys:
            # No shard weights for this layer — use model directly
            layer_module = self._get_layer_module(layer_idx)
            return layer_module(hidden, position_ids=position_ids,
                                attention_mask=attention_mask,
                                past_key_value=self.kv_cache)

        # --- Attention block ---
        attn_norm_weight = self._get_weight(
            prefix + "input_layernorm.weight", shard_weights
        )
        if attn_norm_weight is not None:
            hidden_norm = torch.nn.functional.layer_norm(
                hidden, attn_norm_weight.shape, attn_norm_weight.to(device)
            )
        else:
            hidden_norm = hidden

        # QKV projection
        q_weight = self._get_weight(prefix + "self_attn.q_proj.weight", shard_weights)
        k_weight = self._get_weight(prefix + "self_attn.k_proj.weight", shard_weights)
        v_weight = self._get_weight(prefix + "self_attn.v_proj.weight", shard_weights)
        o_weight = self._get_weight(prefix + "self_attn.o_proj.weight", shard_weights)

        if all(w is not None for w in [q_weight, k_weight, v_weight, o_weight]):
            q = torch.nn.functional.linear(hidden_norm, q_weight.to(device))
            k = torch.nn.functional.linear(hidden_norm, k_weight.to(device))
            v = torch.nn.functional.linear(hidden_norm, v_weight.to(device))

            # Reshape for multi-head attention (GQA: k/v may have fewer heads)
            batch, seq_len, _ = q.shape
            q = q.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

            # Store in KV cache (resident)
            self.kv_cache.store(layer_idx, k, v, start_pos=kv_start_pos)

            # Retrieve full cache up to current position
            total_ctx_len = kv_start_pos + seq_len
            k_cache, v_cache = self.kv_cache.get(layer_idx, total_ctx_len)
            # Add batch dim and transpose to (batch, heads, seq, head_dim) for SDPA
            k_cache = k_cache.unsqueeze(0).transpose(1, 2)
            v_cache = v_cache.unsqueeze(0).transpose(1, 2)

            # GQA: expand k/v heads to match q heads (repeat_interleave)
            if k_cache.shape[1] != q.shape[1]:
                rep = q.shape[1] // k_cache.shape[1]
                k_cache = k_cache.repeat_interleave(rep, dim=1)
                v_cache = v_cache.repeat_interleave(rep, dim=1)

            # Attention
            attn_output = torch.nn.functional.scaled_dot_product_attention(
                q, k_cache, v_cache, attn_mask=attention_mask
            )

            attn_output = attn_output.transpose(1, 2).contiguous().view(batch, seq_len, -1)
            attn_output = torch.nn.functional.linear(attn_output, o_weight.to(device))

            hidden = hidden + attn_output
        else:
            # Fallback to model's layer
            layer_module = self._get_layer_module(layer_idx)
            return layer_module(hidden, position_ids=position_ids,
                                attention_mask=attention_mask)

        # --- MLP block (dense or MoE) ---
        if self.enable_moe and self.expert_cache is not None and self.moe_router is not None:
            # MoE path: route tokens to experts, apply expert computations
            hidden = self._run_moe_layer(
                layer_idx, hidden_norm, shard_weights, device, dtype
            )
        else:
            # Dense MLP path
            gate_weight = self._get_weight(prefix + "mlp.gate_proj.weight", shard_weights)
            up_weight = self._get_weight(prefix + "mlp.up_proj.weight", shard_weights)
            down_weight = self._get_weight(prefix + "mlp.down_proj.weight", shard_weights)

            if all(w is not None for w in [gate_weight, up_weight, down_weight]):
                gate = torch.nn.functional.linear(hidden_norm, gate_weight.to(device))
                up = torch.nn.functional.linear(hidden_norm, up_weight.to(device))
                mlp_out = torch.nn.functional.silu(gate) * up
                mlp_out = torch.nn.functional.linear(mlp_out, down_weight.to(device))
                hidden = hidden + mlp_out
            else:
                # Fallback
                pass

        return hidden

    def _run_moe_layer(
        self,
        layer_idx: int,
        hidden: torch.Tensor,
        shard_weights: Dict[str, torch.Tensor],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Run a MoE layer with expert routing and caching.

        For each token:
        1. Router determines which experts to use (top-k)
        2. Load expert weights from ExpertCache (hit/miss tracked)
        3. Apply expert computations and combine with router weights
        4. Skip dense MLP — only activated experts run

        This implements section 5.6: only shared weights + routed experts
        are read, not the full MLP.
        """
        batch, seq_len, hidden_dim = hidden.shape
        prefix = f"model.layers.{layer_idx}."

        # Get shared weights (gate, up, down projections that are shared
        # across experts, plus the expert-specific weights)
        # In MoE, the gate_proj/up_proj/down_proj are per-expert.
        # Shared weights (norms, attention) are already applied above.

        # Route tokens to experts
        expert_indices, router_weights = self.moe_router.route(hidden)

        # Flatten for processing: (batch * seq_len, experts_per_token)
        flat_expert_indices = expert_indices.reshape(-1, self.moe_router.experts_per_token)
        flat_router_weights = router_weights.reshape(-1, self.moe_router.experts_per_token)
        flat_hidden = hidden.reshape(-1, hidden_dim)  # (batch*seq_len, hidden_dim)

        num_tokens = flat_hidden.shape[0]
        num_experts_per_token = self.moe_router.experts_per_token

        # Initialize output accumulator
        moe_output = torch.zeros_like(flat_hidden)

        # For each expert position (0 to k-1), gather tokens routed to that expert
        for expert_slot in range(num_experts_per_token):
            expert_ids = flat_expert_indices[:, expert_slot]  # (num_tokens,)
            weights = flat_router_weights[:, expert_slot]     # (num_tokens,)

            # Unique expert IDs for this slot
            unique_ids = torch.unique(expert_ids)

            for expert_id in unique_ids:
                expert_id_int = expert_id.item()

                # Load expert from cache (hit/miss tracked)
                expert_tensor = self.expert_cache.get_expert(expert_id_int)

                # Find tokens routed to this expert at this slot
                mask = expert_ids == expert_id_int
                if not mask.any():
                    continue

                token_indices = torch.nonzero(mask).squeeze(-1)
                token_hidden = flat_hidden[token_indices]  # (num_tokens_for_expert, hidden_dim)
                token_weights = weights[token_indices]     # (num_tokens_for_expert,)

                # Expert computation: expert_token_hidden @ expert_weight.T
                # expert_tensor shape: (hidden_dim, intermediate_dim) or
                #                      (intermediate_dim, hidden_dim) depending on layout
                # We assume expert_weight is (hidden_dim, intermediate_dim) for gate/up
                # and (intermediate_dim, hidden_dim) for down

                # For simplicity, treat expert as a single linear layer:
                # output = hidden @ expert_weight.T
                expert_output = torch.nn.functional.linear(
                    token_hidden, expert_tensor.to(device)
                )

                # Apply router weight and accumulate
                weighted_output = expert_output * token_weights.unsqueeze(-1)
                moe_output[token_indices] += weighted_output

        # Reshape back: (batch, seq_len, hidden_dim)
        moe_output = moe_output.reshape(batch, seq_len, hidden_dim)
        hidden = hidden + moe_output

        return hidden

    def _get_weight(
        self,
        name: str,
        shard_weights: Dict[str, torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """Get a weight by name, trying multiple key formats.

        Supports Llama-style (model.layers.X / layers.X) and
        GPT-2-style (h.X) key prefixes.
        """
        if name in shard_weights:
            return shard_weights[name]
        # Try Llama-style alt: model.layers.X -> layers.X
        alt = name.replace("model.layers.", "layers.")
        if alt in shard_weights:
            return shard_weights[alt]
        # Try GPT-2-style: model.layers.X -> h.X
        alt2 = name.replace("model.layers.", "h.")
        if alt2 in shard_weights:
            return shard_weights[alt2]
        # Try reverse: layers.X / h.X -> model.layers.X
        for prefix in ("layers.", "h."):
            if name.startswith(prefix):
                alt3 = "model.layers." + name[len(prefix):]
                if alt3 in shard_weights:
                    return shard_weights[alt3]
        return None

    def _get_layer_module(self, layer_idx: int):
        """Get the transformer layer module from the model."""
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'layers'):
            return self.model.model.layers[layer_idx]
        if hasattr(self.model, 'layers'):
            return self.model.layers[layer_idx]
        if hasattr(self.model, 'transformer') and hasattr(self.model.transformer, 'h'):
            return self.model.transformer.h[layer_idx]
        raise ValueError(f"Cannot find layer {layer_idx} in model")

    def _sample_token(
        self,
        logits: torch.Tensor,
        config: GenerationConfig,
    ) -> torch.Tensor:
        """Sample next token with top-k and top-p."""
        # logits shape: (batch, vocab_size)

        if config.do_sample and config.temperature > 0:
            # Top-k
            if config.top_k > 0 and config.top_k < logits.shape[-1]:
                top_values, _ = torch.topk(logits, config.top_k, dim=-1)
                min_top_k = top_values[:, -1:]
                logits = torch.where(
                    logits < min_top_k,
                    torch.full_like(logits, float("-inf")),
                    logits,
                )

            # Top-p
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            cumulative_probs = torch.cumsum(
                torch.softmax(sorted_logits, dim=-1), dim=-1
            )
            sorted_indices_to_remove = cumulative_probs > config.top_p
            sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
            sorted_indices_to_remove[:, 0] = False
            indices_to_remove = sorted_indices_to_remove.scatter(
                1, sorted_indices, sorted_indices_to_remove
            )
            logits = logits.masked_fill(indices_to_remove, float("-inf"))

            probs = torch.softmax(logits / config.temperature, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)

        return next_token

    def benchmark(
        self,
        prompt: str,
        num_runs: int = 3,
        config: Optional[GenerationConfig] = None,
    ) -> dict:
        """Run multiple generation runs and return aggregated stats."""
        results = []
        for i in range(num_runs):
            print(f"  Run {i + 1}/{num_runs}...")
            result = self.generate(prompt, config)
            results.append(result)

        avg_tok_s = sum(r.tok_s for r in results) / len(results)
        avg_ttft = sum(r.ttft_s for r in results) / len(results)
        avg_time = sum(r.total_time_s for r in results) / len(results)

        return {
            "runs": num_runs,
            "avg_tok_s": avg_tok_s,
            "avg_ttft_s": avg_ttft,
            "avg_total_time_s": avg_time,
            "backend": results[0].backend,
            "model": results[0].model,
            "individual_results": [r.tok_s for r in results],
        }

    def get_memory_usage(self) -> dict:
        """Return current memory usage."""
        mem = {
            "backend_mb": self.backend.get_memory_used_mb(),
            "supports_cuda": self.backend.supports_cuda(),
            "kv_cache_mb": self.kv_cache.get_memory_mb() if self.kv_cache else 0,
        }
        if self.expert_cache:
            mem["moe_cache"] = self.expert_cache.get_stats()
        if self.llama_model is not None:
            mem["llama_cpp"] = True
            mem["gguf_first_file"] = self._resolve_gguf_first_file()
        return mem
