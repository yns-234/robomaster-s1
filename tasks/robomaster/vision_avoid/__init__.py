"""robomaster.vision_avoid -- Batch-4b camera-based obstacle avoidance for S1.

Only imports the registry and lightweight asset declarations so
``scripts/train.py --list`` stays free of simulation dependencies (same
convention as ``tasks/robomaster/avoid``).
"""

from __future__ import annotations

from ...registry import register
from ..common.assets import ROBOMASTER_ASSETS

register(
    id="robomaster.vision_avoid",
    assets=ROBOMASTER_ASSETS,
    description="RoboMaster S1 camera-RGB obstacle avoidance to the 5.15 m goal "
    "(Batch 4b: CNN actor on on-board front camera, privileged low-dim critic, "
    "distilled from the 4a teacher)",
    tags=(
        "navigation",
        "obstacle_avoidance",
        "robomaster",
        "vision",
        "camera",
        "distillation",
    ),
)
