"""Lightweight model asset declarations for RoboMaster S1.

Must NOT import mjlab, torch, mujoco or warp so `scripts/train.py --list` stays
fast and dependency-free (`tests/test_registry.py` enforces this).

Model versions
--------------
* ``robomaster_s1``     -- v1 original visual (``robomaster_s1.xml``), kept for legacy.
* ``robomaster_s1_v2``  -- v2 refined primitive visuals (``robomaster_s1_v2.xml``), Stage-B teacher.
* ``robomaster_s1_v3``  -- v3 primitive visuals rebuilt from the public CATIA preview
  (``robomaster_s1_v3.xml``): same joints / actuators / dynamics as v2, 3.30 kg.
* ``robomaster_s1_v4_cad`` -- v4 REAL CAD shell (``robomaster_s1_v4_cad.xml``):
  extracted from the public CATIA assembly of ysh3d.com project 542976 (116 mesh
  bodies, 516,536 source triangles -> 101,220 decimated triangles in 12 STL
  buckets); same 5-joint / 5-actuator / 3-body interface, 3.30 kg.

The *active* default asset (``S1_XML``) is v4 when the file exists, and can be
rolled back without editing code via the environment variable ``ROBOMASTER_MODEL`` =
``v1`` | ``v2`` | ``v3`` | ``v4`` (default ``v4``).
"""

from __future__ import annotations

import os
from pathlib import Path

from ...paths import ASSETS_DIR
from ...registry import AssetSpec

_S1_DIR = ASSETS_DIR / "robomaster"
S1_V1_XML: Path = _S1_DIR / "robomaster_s1.xml"
S1_V2_XML: Path = _S1_DIR / "robomaster_s1_v2.xml"
S1_V3_XML: Path = _S1_DIR / "robomaster_s1_v3.xml"
S1_V4_XML: Path = _S1_DIR / "robomaster_s1_v4_cad.xml"
S1_V5_PHYS_XML: Path = _S1_DIR / "robomaster_s1_v5_phys.xml"

_MODEL_CHOICES: dict[str, Path] = {
    "v1": S1_V1_XML,
    "v2": S1_V2_XML,
    "v3": S1_V3_XML,
    "v4": S1_V4_XML,
    "v5": S1_V5_PHYS_XML,
    "v5_phys": S1_V5_PHYS_XML,
}


def active_s1_xml() -> Path:
    """Return the active S1 XML (``ROBOMASTER_MODEL`` = v1|v2|v3|v4, default v4)."""
    choice = os.environ.get("ROBOMASTER_MODEL", "v4").strip().lower()
    path = _MODEL_CHOICES.get(choice)
    if path is None:
        raise ValueError(f"ROBOMASTER_MODEL must be one of {sorted(_MODEL_CHOICES)}, got {choice!r}")
    if not path.is_file():
        for fallback in (S1_V3_XML, S1_V2_XML, S1_V1_XML):
            if fallback.is_file():
                return fallback
    return path


#: Active default model (v4 CAD when present; rollback via ``ROBOMASTER_MODEL=v3|v2|v1``).
S1_XML: Path = active_s1_xml()

ROBOMASTER_ASSETS: tuple[AssetSpec, ...] = (
    AssetSpec(
        name="robomaster_s1",
        path=S1_XML,
        description=(
            "DJI RoboMaster S1 planar 5-DoF equivalent (body-frame velocity chassis + "
            f"2-axis gimbal), active model = {S1_XML.name}"
        ),
    ),
    AssetSpec(
        name="robomaster_s1_v2",
        path=S1_V2_XML,
        description="RoboMaster S1 v2 refined visuals (Stage-B teacher model; rollback asset)",
    ),
    AssetSpec(
        name="robomaster_s1_v3",
        path=S1_V3_XML,
        description="RoboMaster S1 v3 primitive visuals (rejected prototype; rollback asset)",
    ),
    AssetSpec(
        name="robomaster_s1_v4_cad",
        path=S1_V4_XML,
        description="RoboMaster S1 v4 CAD-accurate visuals from ysh3d CATIA assembly (101k tris; 3.30 kg; same interface as v2)",
    ),
    AssetSpec(
        name="robomaster_s1_v5_phys",
        path=S1_V5_PHYS_XML,
        description="RoboMaster S1 v5 real-physics 6-DoF chassis (freejoint + 4 independent rolling wheels + simplified collision + IMU, reusing v4 CAD visuals)",
    ),
)

__all__ = [
    "ROBOMASTER_ASSETS",
    "S1_XML",
    "S1_V1_XML",
    "S1_V2_XML",
    "S1_V3_XML",
    "S1_V4_XML",
    "S1_V5_PHYS_XML",
    "active_s1_xml",
]