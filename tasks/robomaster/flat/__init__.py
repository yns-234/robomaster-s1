"""robomaster.flat -- planar body-frame velocity tracking smoke task for S1.

Only imports the registry and lightweight asset declarations so
`scripts/train.py --list` stays free of simulation dependencies.
"""

from __future__ import annotations

from ...registry import register
from ..common.assets import ROBOMASTER_ASSETS

register(
    id="robomaster.flat",
    assets=ROBOMASTER_ASSETS,
    description="RoboMaster S1 planar body-frame velocity tracking (smoke test; chassis only, gimbal held at zero)",
    tags=("locomotion", "robomaster", "flat", "base"),
)
