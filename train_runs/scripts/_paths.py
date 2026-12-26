"""Workspace path resolution for the `train_runs/scripts` entry points.

Every script used to hard-code `D:\\robomaster project`, so a clone on another
machine (or another drive) failed at import time. Resolve it instead:

1. `ROBOMASTER_PROJECT_ROOT` environment variable, when set;
2. the first ancestor of this file that contains both `jumper-main/jumper-main`
   and `train_runs` (the normal in-repo case);
3. `Path.cwd()` under the same test (when scripts are run from the project root);
4. the historical absolute path, so nothing that worked before stops working.

English-only per repository rules; the Chinese notes live in `train_runs/docs`.
"""

from __future__ import annotations

import os
from pathlib import Path


def _looks_like_root(p: Path) -> bool:
    return (p / "jumper-main" / "jumper-main").is_dir() and (p / "train_runs").is_dir()


def project_root() -> Path:
    env = os.environ.get("ROBOMASTER_PROJECT_ROOT")
    if env:
        cand = Path(env).expanduser().resolve()
        if _looks_like_root(cand):
            return cand
    here = Path(__file__).resolve()
    for parent in here.parents:
        if _looks_like_root(parent):
            return parent
    cwd = Path.cwd().resolve()
    for parent in (cwd, *cwd.parents):
        if _looks_like_root(parent):
            return parent
    return Path(r"D:\robomaster project")


PROJECT_ROOT = project_root()
TRAIN_RUNS = PROJECT_ROOT / "train_runs"
REPO = PROJECT_ROOT / "jumper-main" / "jumper-main"
EXPORTS = PROJECT_ROOT / "exports"

__all__ = ["PROJECT_ROOT", "TRAIN_RUNS", "REPO", "EXPORTS", "project_root"]
