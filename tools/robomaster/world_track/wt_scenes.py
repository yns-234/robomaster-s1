"""Five increasingly hard world_track scenes (same harness, different layout / terrain / difficulty)."""
from __future__ import annotations

from dataclasses import dataclass, field

from wt_terrain import Seg


@dataclass
class SceneCfg:
    sid: int
    key: str
    title: str
    L: float
    R: float
    width: float
    gap: float
    laps: int
    v_nom: float
    segments: dict
    n_distractors: int
    distractor_modes: list
    motion: dict
    r_range: tuple = (0.075, 0.165)
    difficulty_note: str = ""
    # optional sampling ranges (defaults reproduce the exact historic behaviour of S1–S5)
    lookalike_hue_range: tuple = (0.22, 0.45)       # hue offset of 'lookalike' distractors
    lookalike_scale_range: tuple = (0.85, 1.12)     # size ratio of 'lookalike' distractors
    distractor_speed_range: tuple = (0.32, 0.55)    # sweep / lookalike speed (m/s)
    cross_amp_range: tuple = (0.52, 0.80)           # 'cross' lateral amplitude (m)
    cross_freq_range: tuple = (0.8, 1.5)            # 'cross' oscillation frequency (Hz)
    slalom_amp: float | None = None                 # lateral weave amplitude for analytic slalom guide (None = centreline)
    two_exit_start: bool = False                    # two exit gates per lane at start; alternating sequential launch
    launch_stagger_s: float = 0.0                   # delay between successive lane launches (s)
    exit_delta_m: float = 0.17                      # lateral offset of each exit centre (m)
    robot_half_w_m: float = 0.105                   # collision half width for narrow bridges (S1 official width 240 mm -> 0.120)


def _pillars(u0, u1, lat_abs, rad, n):
    import math
    us = [u0 + (i + 0.5) * (u1 - u0) / n for i in range(n)]
    out = []
    for i, u in enumerate(us):
        sgn = 1.0 if i % 2 == 0 else -1.0
        out.append((round(u, 4), sgn * lat_abs, rad))
    return out


def _staggered_gauntlet(gate_us, lat_main=0.11, lat_wing=0.29, lat_shoulder=0.20,
                        rad_main=0.060, rad_wing=0.045, rad_shoulder=0.035,
                        start_sign=1.0):
    """Long staggered bollard gauntlet: alternating left/right central blockers, each backed by
    two longitudinally offset, radius-varied side bollards so a straight centreline run is blocked.
    Main cylinders sit at +-lat_main (inside the 0.70 m lane, so |lat_main| < rad+0.165); the
    opposite-side corridor remains passable and adjacent opposite gates are spaced > 2*(rad+0.165)
    in 2-D so there is always a continuous weave corridor (no dead end)."""
    out = []
    for i, u in enumerate(gate_us):
        sgn = start_sign if i % 2 == 0 else -start_sign
        out.append((round(u, 4), round(sgn * lat_main, 4), rad_main))
        out.append((round(u + 0.075, 4), round(sgn * lat_wing, 4), rad_wing))
        out.append((round(u - 0.055, 4), round(sgn * lat_shoulder, 4), rad_shoulder))
    return out


def build_scenes() -> list[SceneCfg]:
    scenes = []

    # ── S1 坡道丘陵环（入门：宽道、低速、小幅目标摆动） ──────────────────────────
    L, R, W = 2.2, 0.70, 0.78
    scenes.append(SceneCfg(
        sid=1, key="scene1_ramps_loop", title="S1 ramps + rough + ice + narrow bridge + pillars (gentle loop)",
        L=L, R=R, width=W, gap=0.6, laps=6, v_nom=0.44,
        segments={
            "bottom": [
                Seg("ramp_up", 0.08, 0.78, {"H": 0.14}),
                Seg("ramp_down", 0.78, 1.48, {"H": 0.14}),
                Seg("narrow", 1.58, 2.08, {"width": 0.50}),
            ],
            "top": [
                Seg("rough", 0.12, 0.72, {"A": 0.030}),
                Seg("ice", 0.82, 1.42, {}),
                Seg("pillars", 1.50, 2.12, {"pillars": _pillars(1.50, 2.12, 0.28, 0.045, 2)}),
            ],
        },
        n_distractors=1, distractor_modes=["cross"],
        motion={"lead0": 1.55, "lead_amp": 0.35, "lead_freq": 0.55, "sway_amp": 0.28, "sway_freq": 0.8,
                "patterns": ["snake", "zigzag"]},
        r_range=(0.085, 0.165),
        difficulty_note="d1: gentle 14cm hills (10.6deg), 3cm rough, mild ice, 50cm bridge, 2 pillars, 1 moving distractor",
    ))

    # ── S2 台阶金字塔环 ────────────────────────────────────────────────────────
    L, R, W = 2.2, 0.70, 0.76
    scenes.append(SceneCfg(
        sid=2, key="scene2_stairs_pyramid", title="S2 stairs pyramid + platform + rough + ramp + ice + distractors",
        L=L, R=R, width=W, gap=0.6, laps=6, v_nom=0.44,
        segments={
            "bottom": [
                Seg("stairs_up", 0.08, 0.60, {"n": 4, "H": 0.20}),
                Seg("platform", 0.60, 0.88, {"H": 0.20}),
                Seg("stairs_down", 0.88, 1.40, {"n": 4, "H": 0.20}),
                Seg("rough", 1.48, 2.10, {"A": 0.035}),
            ],
            "top": [
                Seg("ramp_up", 0.08, 0.78, {"H": 0.13}),
                Seg("ramp_down", 0.78, 1.48, {"H": 0.13}),
                Seg("ice", 1.55, 2.10, {}),
            ],
        },
        n_distractors=2, distractor_modes=["cross", "static"],
        motion={"lead0": 1.6, "lead_amp": 0.45, "lead_freq": 0.6, "sway_amp": 0.33, "sway_freq": 0.9,
                "patterns": ["snake", "zigzag", "stopgo"]},
        r_range=(0.08, 0.165),
        difficulty_note="d2: 4x5cm stairs up/plateau/down, 13cm ramp, 3.5cm rough, ice, cross+static distractors",
    ))

    # ── S3 冰面碎石环 ──────────────────────────────────────────────────────────
    L, R, W = 2.4, 0.72, 0.76
    scenes.append(SceneCfg(
        sid=3, key="scene3_ice_scree", title="S3 ice + coarse rough + ramp + pillar cluster + 3 distractors incl. lookalike",
        L=L, R=R, width=W, gap=0.6, laps=6, v_nom=0.46,
        segments={
            "bottom": [
                Seg("ice", 0.08, 0.72, {}),
                Seg("rough", 0.78, 1.50, {"A": 0.048}),
                Seg("ramp_up", 1.56, 1.96, {"H": 0.12}),
                Seg("ramp_down", 1.96, 2.36, {"H": 0.12}),
            ],
            "top": [
                Seg("rough", 0.08, 0.70, {"A": 0.055}),
                Seg("ice", 0.76, 1.36, {}),
                Seg("pillars", 1.44, 2.34, {"pillars": _pillars(1.44, 2.34, 0.27, 0.05, 4)}),
            ],
        },
        n_distractors=3, distractor_modes=["cross", "sweep", "lookalike"],
        motion={"lead0": 1.65, "lead_amp": 0.55, "lead_freq": 0.7, "sway_amp": 0.40, "sway_freq": 1.1,
                "patterns": ["snake", "zigzag", "circle", "stopgo"]},
        r_range=(0.08, 0.165),
        difficulty_note="d3: long ice + 4.8-5.5cm rough, steeper ramp, 4-pillar cluster, sweep/cross/lookalike distractors",
    ))

    # ── S4 窄道柱阵环 ──────────────────────────────────────────────────────────
    L, R, W = 2.4, 0.72, 0.74
    scenes.append(SceneCfg(
        sid=4, key="scene4_narrow_pillar_maze", title="S4 two narrow bridges + pillar maze + ramp/platform + rough + 4 distractors",
        L=L, R=R, width=W, gap=0.6, laps=6, v_nom=0.46,
        segments={
            "bottom": [
                Seg("narrow", 0.08, 0.92, {"width": 0.48}),
                Seg("pillars", 0.98, 1.78, {"pillars": _pillars(0.98, 1.78, 0.265, 0.05, 3)}),
            ],
            "top": [
                Seg("ramp_up", 0.08, 0.52, {"H": 0.14}),
                Seg("platform", 0.52, 0.68, {"H": 0.14}),
                Seg("ramp_down", 0.68, 1.12, {"H": 0.14}),
                Seg("rough", 1.18, 1.80, {"A": 0.04}),
                Seg("narrow", 1.88, 2.36, {"width": 0.48}),
            ],
        },
        n_distractors=4, distractor_modes=["cross", "sweep", "static", "cross"],
        motion={"lead0": 1.7, "lead_amp": 0.65, "lead_freq": 0.8, "sway_amp": 0.45, "sway_freq": 1.25,
                "patterns": ["snake", "zigzag", "circle", "stopgo", "figure8"]},
        r_range=(0.075, 0.16),
        difficulty_note="d4: 48cm narrow bridges x2, 3-pillar maze, 2.5m hill w/ crest platform, rough, 4 distractors",
    ))

    # ── S5 全地形综合环 ────────────────────────────────────────────────────────
    L, R, W = 2.5, 0.75, 0.74
    scenes.append(SceneCfg(
        sid=5, key="scene5_all_terrain_boss", title="S5 boss: ice + narrow + pillar maze + ramp + stairs + rough + 5 distractors, fastest target",
        L=L, R=R, width=W, gap=0.6, laps=6, v_nom=0.48,
        segments={
            "bottom": [
                Seg("ice", 0.06, 0.52, {}),
                Seg("narrow", 0.55, 1.05, {"width": 0.46}),
                Seg("pillars", 1.10, 1.74, {"pillars": _pillars(1.10, 1.74, 0.26, 0.05, 4)}),
                Seg("ramp_up", 1.78, 2.16, {"H": 0.13}),
                Seg("ramp_down", 2.16, 2.50, {"H": 0.13}),
            ],
            "top": [
                Seg("stairs_up", 0.06, 0.42, {"n": 3, "H": 0.15}),
                Seg("platform", 0.42, 0.56, {"H": 0.15}),
                Seg("stairs_down", 0.56, 0.92, {"n": 3, "H": 0.15}),
                Seg("rough", 0.98, 1.46, {"A": 0.05}),
                Seg("narrow", 1.52, 1.98, {"width": 0.46}),
                Seg("ice", 2.02, 2.46, {}),
            ],
        },
        n_distractors=5, distractor_modes=["cross", "sweep", "lookalike", "cross", "static"],
        motion={"lead0": 1.75, "lead_amp": 0.75, "lead_freq": 0.9, "sway_amp": 0.52, "sway_freq": 1.45,
                "patterns": ["snake", "zigzag", "circle", "stopgo", "figure8"]},
        r_range=(0.075, 0.16),
        difficulty_note="d5: all 8 terrain classes on one loop, 46cm bridges x2, 5 distractors (incl. lookalike), fastest/widest target",
    ))

    # ── S6 极限综合挑战环（终极难度：更长更宽赛道、8 干扰、极窄桥、高台阶、chaos 运动）──────
    L, R, W = 2.9, 0.82, 0.70
    scenes.append(SceneCfg(
        sid=6, key="scene6_extreme_gauntlet", title="S6 extreme gauntlet: longest track, 8 distractors (3 cross/2 sweep/2 lookalike/1 static), 40cm bridges, 22cm stairs, chaos motion",
        L=L, R=R, width=W, gap=0.55, laps=6, v_nom=0.52,
        segments={
            "bottom": [
                Seg("ice", 0.04, 0.42, {}),
                Seg("narrow", 0.45, 0.89, {"width": 0.40}),
                Seg("pillars", 0.93, 1.51, {"pillars": _pillars(0.93, 1.51, 0.245, 0.045, 5)}),
                Seg("stairs_up", 1.55, 1.91, {"n": 4, "H": 0.22}),
                Seg("platform", 1.91, 2.07, {"H": 0.22}),
                Seg("stairs_down", 2.07, 2.43, {"n": 4, "H": 0.22}),
                Seg("ramp_up", 2.46, 2.68, {"H": 0.13}),
                Seg("ramp_down", 2.68, 2.90, {"H": 0.13}),
            ],
            "top": [
                Seg("rough", 0.04, 0.46, {"A": 0.062}),
                Seg("narrow", 0.48, 0.92, {"width": 0.40}),
                Seg("rough", 0.94, 1.34, {"A": 0.066}),
                Seg("ice", 1.36, 1.76, {}),
                Seg("pillars", 1.80, 2.38, {"pillars": _pillars(1.80, 2.38, 0.245, 0.045, 6)}),
                Seg("ramp_up", 2.42, 2.66, {"H": 0.14}),
                Seg("ramp_down", 2.66, 2.90, {"H": 0.14}),
            ],
        },
        n_distractors=8,
        distractor_modes=["cross", "sweep", "lookalike", "cross", "static", "lookalike", "sweep", "cross"],
        motion={"lead0": 1.50, "lead_amp": 0.85, "lead_freq": 1.05, "sway_amp": 0.62, "sway_freq": 1.75,
                "patterns": ["snake", "zigzag", "circle", "stopgo", "figure8", "chaos"]},
        r_range=(0.062, 0.145),
        lookalike_hue_range=(0.12, 0.28),
        lookalike_scale_range=(0.90, 1.08),
        distractor_speed_range=(0.42, 0.72),
        cross_amp_range=(0.58, 0.86),
        cross_freq_range=(1.0, 1.8),
        difficulty_note="d6: L=2.9m loop, 40cm bridges x2, 22cm 4-step stairs + platform, 13-14cm ramps, 6.2-6.6cm rough, ice x2, 5/6-pillar mazes, "
                        "8 distractors (3 cross/2 sweep/2 nearby-hue lookalike/1 static), fastest/largest-swing target incl. chaos motion",
    ))

    # ── S6-v2 交错桩阵极限环（旧 S6 保留，独立 sid=7；稳定优先但难度显著提高）──────────────────
    L, R, W = 2.9, 0.82, 0.70
    scenes.append(SceneCfg(
        sid=7, key="scene6v2_staggered_gauntlet",
        title="S6-v2 curved-ramp staggered gauntlet: 2 start exits per lane (20 lanes, alternating sequential launch), 4 alternating central-blocker gates per straight (3 staggered bollards/gate), 35cm bridge, smooth curved gentle ramps, 8cm rough, ice, 1 follower per robot (no distractors), S1 real-size envelope, v_nom=0.42 stability-first",
        L=L, R=R, width=W, gap=0.55, laps=6, v_nom=0.42,
        segments={
            "bottom": [
                Seg("start_gate", 0.05, 0.11, {"exit_delta": 0.17}),
                Seg("ice", 0.26, 0.42, {}),
                Seg("pillars", 0.56, 2.20, {"pillars": _staggered_gauntlet(
                    [0.72, 1.18, 1.64, 2.10], start_sign=1.0)}),
                Seg("curved_ramp", 2.42, 2.88, {"H": 0.024}),
            ],
            "top": [
                Seg("narrow", 0.06, 0.26, {"width": 0.35}),
                Seg("rough", 0.28, 0.44, {"A": 0.080}),
                Seg("pillars", 0.54, 2.18, {"pillars": _staggered_gauntlet(
                    [0.70, 1.16, 1.62, 2.08], start_sign=-1.0)}),
                Seg("ice", 2.21, 2.42, {}),
                Seg("curved_ramp", 2.44, 2.86, {"H": 0.022}),
            ],
        },
        n_distractors=0,
        distractor_modes=[],
        motion={"lead0": 1.45, "lead_amp": 0.95, "lead_freq": 1.15, "sway_amp": 0.68, "sway_freq": 1.90,
                "patterns": ["snake", "zigzag", "circle", "stopgo", "figure8", "chaos"]},
        r_range=(0.060, 0.145),
        slalom_amp=0.19,
        two_exit_start=True,
        launch_stagger_s=0.20,
        exit_delta_m=0.17,
        robot_half_w_m=0.120,
        difficulty_note="d7 S6-v2 curved-ramp revision: no stairs/platform/steep ramps; smooth arched ramps "
                        "(bottom H=2.4cm/0.46m, top H=2.2cm/0.42m, max slope ~9.4deg); two start exits per lane, "
                        "20 S1 launched alternately in sequence at 0.20s intervals then all run simultaneously; "
                        "each 1.64m straight gauntlet has 4 alternating central-blocking gates (main r=6.0cm at "
                        "+-11cm, staggered shoulder r=3.5cm + rear wing r=4.5cm); 35cm bridge, ice, 8cm rough, "
                        "1 follower per robot and 0 distractors; S1 official envelope 320x240x270mm, v_nom=0.42",
    ))
    return scenes


def get_scene(sid: int) -> SceneCfg:
    for s in build_scenes():
        if s.sid == sid:
            return s
    raise ValueError(f"unknown scene {sid}")