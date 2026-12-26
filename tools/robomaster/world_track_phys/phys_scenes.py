"""Real-physics multi-terrain scenes for RoboMaster S1 v5 (all within real S1 limits).

All legacy impossible 5-22 cm vertical stairs have been replaced by physical
1.0-1.8 cm rounded speed bumps (`bumps`) and smooth cosine arches (`curved_ramp`)
or <=8.5 deg flat ramps, plus real ice slabs, rough cobble strips, guardrailed
narrow bridges, solid pillar gauntlets, and movable freejoint crates.
"""

from __future__ import annotations

from dataclasses import dataclass

from phys_terrain import PhysSeg


@dataclass
class PhysSceneCfg:
    sid: int
    key: str
    title: str
    L: float
    R: float
    width: float
    v_nom: float
    segments: dict[str, list[PhysSeg]]
    n_distractors: int = 0
    robot_half_w_m: float = 0.120
    two_exit_start: bool = False
    launch_stagger_s: float = 0.0
    exit_delta_m: float = 0.17
    difficulty_note: str = ""


def _pillars(u0: float, u1: float, lat_abs: float, rad: float, n: int):
    return [
        (round(u0 + (i + 0.5) * (u1 - u0) / n, 4), (lat_abs if i % 2 == 0 else -lat_abs), rad)
        for i in range(n)
    ]


def _staggered_gauntlet(
    gate_us: list[float],
    lat_main: float = 0.11,
    lat_wing: float = 0.29,
    lat_shoulder: float = 0.20,
    rad_main: float = 0.055,
    rad_wing: float = 0.042,
    rad_shoulder: float = 0.032,
    start_sign: float = 1.0,
):
    out = []
    for i, u in enumerate(gate_us):
        sgn = start_sign if i % 2 == 0 else -start_sign
        out.append((round(u, 4), round(sgn * lat_main, 4), rad_main))
        out.append((round(u + 0.08, 4), round(sgn * lat_wing, 4), rad_wing))
        out.append((round(u - 0.06, 4), round(sgn * lat_shoulder, 4), rad_shoulder))
    return out


def build_phys_scenes() -> list[PhysSceneCfg]:
    scenes: list[PhysSceneCfg] = []

    # S1: Gentle physical ramp + narrow bridge + light bumps + ice + 2 pillars.
    scenes.append(PhysSceneCfg(
        sid=1, key="phys_s1_ramps_loop",
        title="Phys S1: climbable 7deg ramp, 50cm bridge, 1.2cm bumps, ice slab, 2 pillars",
        L=2.6, R=0.72, width=0.80, v_nom=0.42, n_distractors=1,
        segments={
            "bottom": [
                PhysSeg("ramp_up", 0.30, 1.10, {"H": 0.10}),    # 7.1 deg
                PhysSeg("ramp_down", 1.10, 1.90, {"H": 0.10}),
                PhysSeg("narrow", 2.02, 2.52, {"width": 0.50}),
            ],
            "top": [
                PhysSeg("bumps", 0.15, 0.75, {"n": 3, "h": 0.012, "radius": 0.045}),
                PhysSeg("ice", 0.90, 1.60, {}),
                PhysSeg("pillars", 1.75, 2.40, {"pillars": _pillars(1.75, 2.40, 0.27, 0.045, 2)}),
            ],
        },
        difficulty_note="d1 real-physics baseline within S1 clearance",
    ))

    # S2: Real speed-bump pyramid + flat platform + gentle ramp + movable crate.
    scenes.append(PhysSceneCfg(
        sid=2, key="phys_s2_bumps_crates",
        title="Phys S2: 1.5cm speed bumps, raised plateau, gentle ramp, ice, pushable crates",
        L=2.6, R=0.72, width=0.78, v_nom=0.42, n_distractors=2,
        segments={
            "bottom": [
                PhysSeg("bumps", 0.25, 0.95, {"n": 4, "h": 0.015, "radius": 0.050}),
                PhysSeg("crates", 1.15, 1.65, {"items": [(1.30, 0.12, 0.055, 0.35), (1.50, -0.14, 0.055, 0.35)]}),
                PhysSeg("curved_ramp", 1.80, 2.50, {"H": 0.035, "n_slices": 10}),
            ],
            "top": [
                PhysSeg("ramp_up", 0.15, 0.90, {"H": 0.10}),
                PhysSeg("platform", 0.90, 1.30, {"H": 0.10}),
                PhysSeg("ramp_down", 1.30, 2.05, {"H": 0.10}),
                PhysSeg("ice", 2.12, 2.52, {}),
            ],
        },
        difficulty_note="d2 speed bumps + freejoint crate interaction",
    ))

    # S3: Long ice + cobble rough + smooth arch + 4-pillar cluster.
    scenes.append(PhysSceneCfg(
        sid=3, key="phys_s3_ice_rough",
        title="Phys S3: extended ice, rough cobbles, curved arch, 4-pillar cluster",
        L=2.8, R=0.74, width=0.78, v_nom=0.44, n_distractors=3,
        segments={
            "bottom": [
                PhysSeg("ice", 0.20, 1.05, {}),
                PhysSeg("rough", 1.15, 1.95, {"A": 0.010, "n_rows": 8}),
                PhysSeg("curved_ramp", 2.05, 2.75, {"H": 0.040, "n_slices": 10}),
            ],
            "top": [
                PhysSeg("rough", 0.15, 0.90, {"A": 0.012, "n_rows": 8}),
                PhysSeg("ice", 0.98, 1.70, {}),
                PhysSeg("pillars", 1.80, 2.70, {"pillars": _pillars(1.80, 2.70, 0.26, 0.048, 4)}),
            ],
        },
        difficulty_note="d3 traction-recovery focus with real mu=0.08 ice",
    ))

    # S4: Dual guardrailed narrow bridges + pillar maze + raised hill + crates.
    scenes.append(PhysSceneCfg(
        sid=4, key="phys_s4_narrow_maze",
        title="Phys S4: dual 46cm guardrailed bridges, 3-pillar maze, hill plateau, rough",
        L=2.8, R=0.74, width=0.76, v_nom=0.42, n_distractors=3,
        segments={
            "bottom": [
                PhysSeg("narrow", 0.25, 1.10, {"width": 0.46}),
                PhysSeg("pillars", 1.25, 2.15, {"pillars": _pillars(1.25, 2.15, 0.255, 0.048, 3)}),
                PhysSeg("crates", 2.30, 2.65, {"items": [(2.45, 0.0, 0.055, 0.40)]}),
            ],
            "top": [
                PhysSeg("ramp_up", 0.15, 0.85, {"H": 0.10}),
                PhysSeg("platform", 0.85, 1.15, {"H": 0.10}),
                PhysSeg("ramp_down", 1.15, 1.85, {"H": 0.10}),
                PhysSeg("rough", 1.92, 2.32, {"A": 0.010, "n_rows": 5}),
                PhysSeg("narrow", 2.38, 2.76, {"width": 0.46}),
            ],
        },
        difficulty_note="d4 tight physical corridor + maze + single crate obstacle",
    ))

    # S5: All-terrain physical boss (every surface class on one loop).
    scenes.append(PhysSceneCfg(
        sid=5, key="phys_s5_all_terrain_boss",
        title="Phys S5 boss: ice, 42cm bridge, pillars, gentle ramp, bumps, rough, crate",
        L=3.0, R=0.76, width=0.76, v_nom=0.44, n_distractors=4,
        segments={
            "bottom": [
                PhysSeg("ice", 0.20, 0.75, {}),
                PhysSeg("narrow", 0.82, 1.32, {"width": 0.42}),
                PhysSeg("pillars", 1.42, 2.16, {"pillars": _pillars(1.42, 2.16, 0.25, 0.045, 4)}),
                PhysSeg("curved_ramp", 2.26, 2.94, {"H": 0.040, "n_slices": 10}),
            ],
            "top": [
                PhysSeg("bumps", 0.12, 0.62, {"n": 3, "h": 0.015, "radius": 0.050}),
                PhysSeg("crates", 0.72, 1.05, {"items": [(0.88, 0.15, 0.055, 0.35)]}),
                PhysSeg("rough", 1.12, 1.65, {"A": 0.012, "n_rows": 6}),
                PhysSeg("narrow", 1.72, 2.22, {"width": 0.42}),
                PhysSeg("ice", 2.30, 2.86, {}),
            ],
        },
        difficulty_note="d5 all real-physics terrain classes combined",
    ))

    # S6: Extreme gauntlet (physical equivalent).
    scenes.append(PhysSceneCfg(
        sid=6, key="phys_s6_extreme_gauntlet",
        title="Phys S6 extreme: longest loop, 38cm bridges, 1.6cm bumps, rough, ice, dense pillars",
        L=3.2, R=0.82, width=0.72, v_nom=0.46, n_distractors=6,
        segments={
            "bottom": [
                PhysSeg("ice", 0.18, 0.64, {}),
                PhysSeg("narrow", 0.70, 1.14, {"width": 0.38}),
                PhysSeg("pillars", 1.24, 2.00, {"pillars": _pillars(1.24, 2.00, 0.24, 0.044, 5)}),
                PhysSeg("bumps", 2.08, 2.52, {"n": 4, "h": 0.016, "radius": 0.052}),
                PhysSeg("curved_ramp", 2.58, 3.16, {"H": 0.032, "n_slices": 10}),
            ],
            "top": [
                PhysSeg("rough", 0.10, 0.62, {"A": 0.014, "n_rows": 7}),
                PhysSeg("narrow", 0.68, 1.12, {"width": 0.38}),
                PhysSeg("ice", 1.18, 1.68, {}),
                PhysSeg("pillars", 1.76, 2.48, {"pillars": _pillars(1.76, 2.48, 0.24, 0.044, 5)}),
                PhysSeg("curved_ramp", 2.56, 3.14, {"H": 0.030, "n_slices": 10}),
            ],
        },
        difficulty_note="d6 extreme physical loop within S1 real chassis capability",
    ))

    # S6-v2: Staggered bollard gauntlet + dual launch exits + smooth arches (no clutter blocking start).
    scenes.append(PhysSceneCfg(
        sid=7, key="phys_s6v2_staggered_gauntlet",
        title="Phys S6-v2: dual-exit start, staggered bollards, 36cm bridge, curved gentle arches, ice, rough, crate",
        L=3.1, R=0.82, width=0.72, v_nom=0.40, n_distractors=0,
        two_exit_start=True, launch_stagger_s=0.20, exit_delta_m=0.17,
        segments={
            "bottom": [
                PhysSeg("start_gate", 0.28, 0.34, {"exit_delta": 0.17}),
                PhysSeg("ice", 0.44, 0.64, {}),
                PhysSeg("pillars", 0.78, 2.38, {"pillars": _staggered_gauntlet(
                    [0.92, 1.38, 1.84, 2.28], start_sign=1.0)}),
                PhysSeg("curved_ramp", 2.52, 3.06, {"H": 0.022, "n_slices": 10}),
            ],
            "top": [
                PhysSeg("narrow", 0.10, 0.38, {"width": 0.36}),
                PhysSeg("rough", 0.44, 0.68, {"A": 0.012, "n_rows": 5}),
                PhysSeg("pillars", 0.82, 2.36, {"pillars": _staggered_gauntlet(
                    [0.96, 1.40, 1.84, 2.26], start_sign=-1.0)}),
                PhysSeg("ice", 2.42, 2.64, {}),
                PhysSeg("curved_ramp", 2.68, 3.06, {"H": 0.018, "n_slices": 10}),
            ],
        },
        difficulty_note="d7 real-physics S6-v2: clear spawn/enroll sightline before start_gate",
    ))
    return scenes


def get_phys_scene(sid: int) -> PhysSceneCfg:
    for s in build_phys_scenes():
        if s.sid == sid:
            return s
    raise ValueError(f"unknown phys scene id {sid}")


__all__ = ["PhysSceneCfg", "build_phys_scenes", "get_phys_scene"]
