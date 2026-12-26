"""robomaster.vision_avoid_hard -- Stage B harder randomized vision avoidance.

Longer fenced corridor, seven mixed-shape obstacles, equivalent ramp uphill
drag, extended photometric + geometric vision DR, and a per-env easy-to-hard
curriculum.  Registration only; the real configs load on demand (same convention
as the other S1 tasks).
"""

from __future__ import annotations

from ...registry import register
from ..common.assets import ROBOMASTER_ASSETS

register(
    id="robomaster.vision_avoid_hard",
    assets=ROBOMASTER_ASSETS,
    description=(
        "RoboMaster S1 camera-RGB obstacle avoidance in a longer ~8.1 m fenced "
        "corridor with seven mixed-shape randomized obstacles, equivalent ramp "
        "uphill drag, extended vision DR and an easy-to-hard curriculum "
        "(Stage B; low-dim teacher PPO -> CNN vision student distillation)."
    ),
    tags=(
        "robomaster",
        "vision",
        "obstacle_avoidance",
        "randomization",
        "curriculum",
        "stage_b",
    ),
)
