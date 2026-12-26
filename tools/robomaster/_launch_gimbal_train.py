#!/usr/bin/env python3
"""Detached launcher for the Stage A gimbal PPO training.

Spawns ``scripts/train.py`` with an explicit argv list (no shell parsing),
detached from this launcher, stdout/stderr -> the export train.log.

Usage:
    python tools/robomaster/_launch_gimbal_train.py [num_envs] [max_iters]
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PY = REPO / ".venv-sim" / "Scripts" / "python.exe"
LOG = (Path(__file__).resolve().parents[2].joinpath('exports', 'robomaster_gimbal', 'live', 'train.log'))


def main() -> None:
    num_envs = sys.argv[1] if len(sys.argv) > 1 else "1024"
    iters = sys.argv[2] if len(sys.argv) > 2 else "400"
    LOG.parent.mkdir(parents=True, exist_ok=True)

    argv = [
        str(PY), "scripts/train.py",
        "--task", "robomaster.gimbal",
        "--model", "robomaster_s1",
        "--num_envs", num_envs,
        "--max-iterations", iters,
        "--no-tensorboard",
    ]
    env = os.environ.copy()
    f = open(LOG, "wb")
    DETACHED = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    p = subprocess.Popen(
        argv, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, env=env,
        creationflags=DETACHED, close_fds=True,
    )
    print(f"[launch] gimbal training PID={p.pid} envs={num_envs} iters={iters}")
    print(f"[launch] log={LOG}")


if __name__ == "__main__":
    main()
