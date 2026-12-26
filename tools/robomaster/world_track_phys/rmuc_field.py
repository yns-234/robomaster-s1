"""Additive RMUC-2025 battlefield loader for `phys_scenes_v2` (Organizer integration).

This module is a thin bridge: it asks the rebuild composer
(`D:\\robomaster project\\train_runs\\rmuc_rebuild\\tools\\integrate\\compose_field.py`)
for the assembled field fragments (assets / static geoms / bodies / lights) and hands
them to `build_scene_v2_model`, so the RMUC scenes use the *real* official-battlefield
geometry instead of the old hand-placed boxes.

Nothing here modifies legacy behaviour: scenes without `rmuc_field=True` are untouched.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def _find_rebuild() -> Path:
    """Locate `train_runs/rmuc_rebuild` without hard-coding this machine's drive.

    Order: RMUC_REBUILD_DIR env var -> nearest ancestor holding both `train_runs`
    and `jumper-main` -> historical absolute path (kept so old scripts still run).
    """
    env = os.environ.get("RMUC_REBUILD_DIR")
    if env:
        cand = Path(env).expanduser().resolve()
        if (cand / "spec").is_dir() or cand.is_dir():
            return cand
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "train_runs" / "rmuc_rebuild"
        if (cand / "spec").is_dir():
            return cand
    return (Path(__file__).resolve().parents[3].joinpath('train_runs', 'rmuc_rebuild'))


REBUILD = _find_rebuild()
COMPOSER_DIR = REBUILD / "tools" / "integrate"


def _composer():
    if str(COMPOSER_DIR) not in sys.path:
        sys.path.insert(0, str(COMPOSER_DIR))
    import compose_field as cf  # noqa: WPS433 (deliberate late import)
    return cf


def load_parts(spec_path: str | None = None) -> dict:
    """Return {'assets','geoms','bodies','lights','modules','spec'} for the composed field."""
    cf = _composer()
    p = Path(spec_path) if spec_path else REBUILD / "spec" / "field_spec.json"
    spec = json.loads(p.read_text(encoding="utf-8"))
    parts = cf.collect(spec)
    parts["spec"] = spec
    return parts


def floor_attrs() -> str:
    """Calibrated contact attributes for the official PVC floor."""
    return _composer().floor_attrs()


__all__ = ["load_parts", "floor_attrs", "REBUILD"]
