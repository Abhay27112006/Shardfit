#!/usr/bin/env python3
"""
ShardFit Demo Script for HOD Presentation
Run: python demo_for_hod.py
"""

import subprocess
import sys
import os
import time

def run_demo(name, cmd, description):
    print("\n" + "="*70)
    print(f"DEMO: {name}")
    print(f"PURPOSE: {description}")
    print("="*70 + "\n")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=r"C:\Shardfit")
    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr)
    print(f"\n[{name}] COMPLETED")
    return result.returncode == 0

if __name__ == "__main__":
    print("="*70)
    print("SHARDFIT DEMONSTRATION FOR HOD")
    print("="*70)
    print("\nShardFit runs language models LARGER than your GPU VRAM")
    print("by streaming model shards through VRAM slots.")
    print("\nHardware: NVIDIA RTX 3050 6GB Laptop GPU")
    print("="*70)

    demos = [
        ("Phase 0: CPU vs GPU Baseline",
         "python demo_cli.py --demo-phase0",
         "Shows that GPU fails entirely for models larger than VRAM (14B on 6GB)"),
        ("Phase 2: Planner Speed Prediction",
         "python demo_cli.py --demo-planner",
         "Predicts tokens/second before running - go/no-go verdict"),
        ("Phase 3: Shard Streaming Visualization",
         "python demo_cli.py --demo-stream",
         "Real-time shard rotation through VRAM slots - only 1 shard on GPU at a time"),
    ]

    for name, cmd, desc in demos:
        run_demo(name, cmd, desc)
        time.sleep(1)

    print("\n" + "="*70)
    print("ALL CORE DEMOS COMPLETE")
    print("="*70)
    print("\nNext: Load the Qwen3-235B model (132 GB) from F: drive")
    print("to demonstrate running a model that EXCEEDS 6 GB VRAM.")
    print("\nCommand:")
    print('  python demo_cli.py --interactive --model "F:/Qwen3-235B-A22B-Q4_K_M.gguf" --backend cpu')
    print("="*70)
