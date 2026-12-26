#!/usr/bin/env python3
"""ShardFit terminal model launcher (repo-root entry point).

Scans this computer for models, lets you pick one, and runs it in
ShardFit's interactive chat. Terminal UI only.

Usage:
    python model_launcher.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from shardfit.cli.launcher import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
