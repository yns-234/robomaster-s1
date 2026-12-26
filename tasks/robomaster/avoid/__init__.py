"""robomaster.avoid -- Batch-4a low-dimensional obstacle-avoidance task for S1.

Only imports the registry and lightweight asset declarations so
`scripts/train.py --list` stays free of simulation dependencies.
"""

from __future__ import annotations

from ...registry import register
from ..common.assets import ROBOMASTER_ASSETS

register(
    id="robomaster.avoid",
    assets=ROBOMASTER_ASSETS,
    description="RoboMaster S1 obstacle avoidance to a 3.5 m goal (Batch 4a: low-dim obstacle perception, chassis only)",
    tags=("navigation", "obstacle_avoidance", "robomaster", "avoid", "base"),
)