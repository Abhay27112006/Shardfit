"""ShardFit terminal model launcher.

Scans this computer for runnable models (single/split GGUF files,
Hugging Face safetensors directories, HF cache snapshots), shows them
in a terminal table, and launches the selected one in the ShardFit
interactive chat. Terminal UI only — no GUI toolkit required.

Usage:
    python model_launcher.py            # from repo root
    shardfit-launch                     # if installed via setup.py
    SHARDFIT_SCAN_DIRS="D:\\\\models;E:\\\\ai"  # extra scan roots (; separated)
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.prompt import Confirm, Prompt
    from rich.table import Table
    HAS_RICH = True
except ImportError:  # pragma: no cover - rich is a declared dependency
    HAS_RICH = False

console = Console() if HAS_RICH else None

SPLIT_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)

# Directory names never descended into during broad drive scans.
# (Targeted roots such as the HF cache are still scanned explicitly.)
SKIP_DIRS = {
    "$RECYCLE.BIN", "System Volume Information", "SteamLibrary",
    "Windows", "Program Files", "Program Files (x86)", "ProgramData",
    "Recovery", "$WinREAgent", ".git", "node_modules", "target",
    "AppData", ".cache",
}


@dataclass
class ModelEntry:
    """One runnable model found on this computer."""

    name: str
    kind: str            # e.g. "GGUF split x3", "GGUF", "HF safetensors", "Safetensors dir"
    path: str            # runnable path (first shard for splits, dir for safetensors)
    size_gb: float
    complete: bool = True
    detail: str = ""


def _print(text: str, style: str = "") -> None:
    if HAS_RICH and console is not None:
        console.print(text, style=style or None)
    else:
        print(re.sub(r"\[/?[^\]]*\]", "", text))


def _ask(prompt: str, default: Optional[str] = None) -> str:
    """Rich Prompt.ask with plain-input fallback; EOF-safe."""
    try:
        if HAS_RICH:
            return Prompt.ask(prompt, default=default)
        suffix = f" [{default}]" if default else ""
        return input(f"{prompt}{suffix}: ").strip() or (default or "")
    except (EOFError, KeyboardInterrupt):
        raise KeyboardInterrupt from None


def _walk_files(root: Path, max_depth: int, prune: bool):
    """Yield files under root up to max_depth directory levels."""
    if not root.exists():
        return
    if root.is_file():
        yield root
        return
    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        try:
            depth = len(current.relative_to(root).parts)
        except ValueError:
            depth = 0
        if prune:
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        if depth >= max_depth:
            dirnames[:] = []
        for name in filenames:
            yield current / name


def _candidate_roots() -> list[tuple[Path, int, bool]]:
    """(root, max_depth, prune) scan roots, de-duplicated by resolved path."""
    roots: list[tuple[Path, int, bool]] = []

    def add(path: Path, depth: int, prune: bool) -> None:
        try:
            key = str(path.resolve())
        except OSError:
            return
        if any(str(r.resolve()) == key for r, _, _ in roots):
            return
        roots.append((path, depth, prune))

    # Extra roots from environment (OS path-separator separated)
    for part in os.environ.get("SHARDFIT_SCAN_DIRS", "").split(os.pathsep):
        part = part.strip()
        if part:
            add(Path(part), 6, False)

    # Repo-local models dir (repo root is three levels above this file:
    # src/shardfit/cli/launcher.py -> repo root)
    try:
        repo_root = Path(__file__).resolve().parents[3]
    except (IndexError, OSError):
        repo_root = Path.cwd()
    add(repo_root / "models", 4, False)
    add(Path.cwd() / "models", 4, False)

    # Hugging Face cache (default ~/.cache/huggingface, plus Windows variant)
    hf_home = Path(os.environ.get(
        "HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    add(hf_home / "hub", 6, False)
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        add(Path(local_app) / "huggingface" / "hub", 6, False)

    add(Path.home() / "models", 4, False)
    add(Path.home() / "Downloads", 3, False)

    # Every mounted drive, shallow (covers e.g. <drive>:\Qwen3-...\parts).
    if sys.platform.startswith("win"):
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            drive = Path(f"{letter}:/")
            try:
                if drive.exists():
                    add(drive, 3, True)
            except OSError:
                continue
    else:
        add(Path.home(), 3, True)

    return roots


def _hf_repo_name(cache_dir_name: str) -> str:
    """models--Qwen--Qwen2.5-0.5B -> Qwen/Qwen2.5-0.5B"""
    if cache_dir_name.startswith("models--"):
        rest = cache_dir_name[len("models--"):]
        parts = rest.split("--", 1)
        if len(parts) == 2:
            return f"{parts[0]}/{parts[1]}"
    return cache_dir_name


def scan_models() -> list[ModelEntry]:
    """Scan this computer for runnable ShardFit models.

    Returns entries sorted by size (largest first). Split GGUF parts are
    grouped into a single entry; incomplete splits are flagged.
    """
    gguf_files: list[Path] = []
    safetensor_dirs: dict[str, Path] = {}   # resolved dir -> dir (HF snapshots / config dirs)
    seen_files: set[str] = set()

    for root, max_depth, prune in _candidate_roots():
        # config.json + safetensors directories (HF model dirs / snapshots)
        if root.is_dir():
            for dirpath, dirnames, filenames in os.walk(root):
                current = Path(dirpath)
                try:
                    depth = len(current.relative_to(root).parts)
                except ValueError:
                    depth = 0
                if prune:
                    dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
                if depth >= max_depth:
                    dirnames[:] = []
                lower = {f.lower() for f in filenames}
                if "config.json" in lower and any(
                        f.lower().endswith(".safetensors") for f in filenames):
                    try:
                        safetensor_dirs[str(current.resolve())] = current
                    except OSError:
                        pass
        for f in _walk_files(root, max_depth, prune):
            try:
                key = str(f.resolve())
            except OSError:
                continue
            if key in seen_files:
                continue
            seen_files.add(key)
            if f.suffix.lower() == ".gguf":
                gguf_files.append(f)

    entries: list[ModelEntry] = []

    # --- Group GGUF files: splits together, singles alone ---
    split_groups: dict[tuple[str, str, int], list[Path]] = {}
    singles: list[Path] = []
    for f in gguf_files:
        m = SPLIT_RE.match(f.name)
        if m:
            prefix, _idx, total = m.groups()
            key = (str(f.parent), prefix, int(total))
            split_groups.setdefault(key, []).append(f)
        else:
            singles.append(f)

    for (parent, prefix, total), parts in split_groups.items():
        parts_sorted = sorted(parts)
        size_gb = sum(p.stat().st_size for p in parts_sorted) / (1024 ** 3)
        found = len(parts_sorted)
        entries.append(ModelEntry(
            name=prefix,
            kind=f"GGUF split x{found}" + (f"/{total}" if found != total else ""),
            path=str(parts_sorted[0]),
            size_gb=size_gb,
            complete=(found == total),
            detail=f"{found}/{total} parts in {parent}",
        ))

    for f in singles:
        entries.append(ModelEntry(
            name=f.stem,
            kind="GGUF",
            path=str(f),
            size_gb=f.stat().st_size / (1024 ** 3),
            complete=True,
            detail=str(f.parent),
        ))

    # --- Safetensors directories (including HF cache snapshots) ---
    for dirpath in safetensor_dirs.values():
        # Prefer the HF repo name when inside the hub cache
        name = dirpath.name
        for parent in dirpath.parents:
            if parent.name.startswith("models--"):
                name = _hf_repo_name(parent.name)
                break
        size = 0
        try:
            for child in dirpath.iterdir():
                if child.is_file():
                    size += child.stat().st_size
        except OSError:
            pass
        kind = "HF safetensors" if "snapshots" in dirpath.parts else "Safetensors dir"
        entries.append(ModelEntry(
            name=name,
            kind=kind,
            path=str(dirpath),
            size_gb=size / (1024 ** 3),
            complete=True,
            detail=str(dirpath.parent),
        ))

    entries.sort(key=lambda e: e.size_gb, reverse=True)
    return entries


def _render_models(models: list[ModelEntry]) -> None:
    if HAS_RICH and console is not None:
        table = Table(title="Models found on this computer",
                      header_style="bold cyan", border_style="cyan")
        table.add_column("#", style="cyan", width=4)
        table.add_column("Model", style="white")
        table.add_column("Type", style="green")
        table.add_column("Size", style="yellow", justify="right")
        table.add_column("Status", style="white")
        for i, m in enumerate(models, 1):
            status = "[green]ready[/green]" if m.complete else "[red]INCOMPLETE[/red]"
            table.add_row(str(i), m.name, m.kind, f"{m.size_gb:.2f} GB", status)
        console.print(table)
    else:
        print("\nModels found on this computer:")
        for i, m in enumerate(models, 1):
            status = "ready" if m.complete else "INCOMPLETE"
            print(f"  {i}. {m.name}  [{m.kind}]  {m.size_gb:.2f} GB  ({status})")


def _run_chat(entry: ModelEntry, backend: str, max_tokens: int,
              temperature: float) -> int:
    """Launch the interactive chat for the selected model.

    Prefers the repo-root demo_cli chat loop when present (richer UI);
    falls back to a minimal engine loop so the launcher also works
    when installed as a package without demo_cli.py.
    """
    repo_root = Path(__file__).resolve().parents[3]
    if (repo_root / "demo_cli.py").exists():
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        import demo_cli  # repo-root script, not part of the installed package
        return demo_cli.run_interactive_chat(
            entry.path, backend=backend,
            max_tokens=max_tokens, temperature=temperature)

    from shardfit.engine import GenerationConfig, ShardFitEngine

    engine = ShardFitEngine(model_path=entry.path, backend_type=backend)
    engine.load_model()
    config = GenerationConfig(max_new_tokens=max_tokens,
                              temperature=temperature, do_sample=True)
    _print("[bold cyan]Type your message (or 'quit')[/bold cyan]")
    while True:
        try:
            user_input = _ask("> ")
        except KeyboardInterrupt:
            break
        if user_input.strip().lower() in ("quit", "exit", "q"):
            break
        if not user_input.strip():
            continue
        result = engine.generate(user_input, config=config)
        _print(f"[ShardFit] {result.generated_text}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """Terminal UI loop: scan -> list -> pick -> run -> repeat."""
    if HAS_RICH and console is not None:
        console.print(Panel.fit(
            "[bold cyan]ShardFit Model Launcher[/bold cyan]\n"
            "[dim]Scan this computer, pick a model, run it in ShardFit[/dim]",
            border_style="cyan"))

    while True:
        if HAS_RICH and console is not None:
            with console.status("[cyan]Scanning for models...[/cyan]",
                                spinner="dots"):
                models = scan_models()
        else:
            print("Scanning for models...")
            models = scan_models()

        if not models:
            _print("[yellow]No models found.[/yellow] Place .gguf files or "
                   "Hugging Face model folders on disk, or set "
                   "SHARDFIT_SCAN_DIRS to extra folders, then rescan.")
        else:
            _render_models(models)

        try:
            choice = _ask("Enter a [bold]number[/bold] to run, "
                          "'r' to rescan, 'q' to quit", default="q").strip().lower()
        except KeyboardInterrupt:
            _print("\n[yellow]Goodbye![/yellow]")
            return 0

        if choice in ("q", "quit", "exit", ""):
            _print("[yellow]Goodbye![/yellow]")
            return 0
        if choice == "r":
            continue

        try:
            idx = int(choice)
        except ValueError:
            _print("[red]Please enter a number, 'r', or 'q'.[/red]")
            continue
        if not (1 <= idx <= len(models)):
            _print(f"[red]#{idx} is out of range (1..{len(models)}).[/red]")
            continue

        entry = models[idx - 1]

        if HAS_RICH and console is not None:
            console.print(Panel(
                f"[bold]{entry.name}[/bold]\n"
                f"Type: {entry.kind}\nSize: {entry.size_gb:.2f} GB\n"
                f"Path: {entry.path}\nDetail: {entry.detail}",
                title="Selected model", border_style="green"))
        else:
            print(f"\nSelected: {entry.name} [{entry.kind}] "
                  f"{entry.size_gb:.2f} GB\n  {entry.path}")

        if not entry.complete:
            _print("[bold red]WARNING: incomplete split - only "
                   f"{entry.detail.split()[0]} present.[/bold red] "
                   "The loader will likely fail until all parts are present.")
            try:
                if HAS_RICH and hasattr(console, "input"):
                    go = Prompt.ask("Run anyway?", choices=["y", "n"],
                                    default="n")
                else:
                    go = input("Run anyway? [y/N]: ").strip().lower() or "n"
            except (EOFError, KeyboardInterrupt):
                continue
            if go.lower() not in ("y", "yes"):
                continue

        try:
            default_backend = "cpu" if entry.kind.startswith("GGUF") else "auto"
            backend = _ask("Backend (auto/cpu/cuda)", default=default_backend)
            if backend not in ("auto", "cpu", "cuda"):
                _print(f"[yellow]Unknown backend '{backend}', using {default_backend}.[/yellow]")
                backend = default_backend
            max_tokens_raw = _ask("Max tokens per reply", default="128")
            try:
                max_tokens = max(1, min(4096, int(max_tokens_raw)))
            except ValueError:
                max_tokens = 128
            temp_raw = _ask("Temperature", default="0.7")
            try:
                temperature = float(temp_raw)
            except ValueError:
                temperature = 0.7
        except KeyboardInterrupt:
            continue

        try:
            _run_chat(entry, backend, max_tokens, temperature)
        except KeyboardInterrupt:
            _print("\n[yellow]Chat interrupted — back to launcher.[/yellow]")
        except Exception as e:
            _print(f"[bold red]Failed to run {entry.name}: {e}[/bold red]")


if __name__ == "__main__":
    sys.exit(main())
