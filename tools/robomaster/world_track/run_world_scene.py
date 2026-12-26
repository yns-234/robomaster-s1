"""Run ONE world_track scene: 20 independent lanes (20 S1 robots + 20 terrain copies + 20 targets +
distractors) in ONE real MuJoCo desktop window (passive viewer), long multi-lap loop drive with
APPEARANCE-DRIVEN target tracking, appearance-prototype learning phase, visual classification and
metric export.

Tracking loop uses ONLY onboard-camera pixels + the learned appearance prototypes (no ground-truth
target pose):  onboard frame -> colour blob candidates -> 64x64 crop -> AppearanceEncoder -> cosine
vs own learned prototype -> pick candidate -> pixel offset -> gimbal yaw/pitch estimate (constant-
velocity prediction, 540 deg/s limit, +-250 deg / -20..+35 deg limits).  Ground-truth target pose is
used exclusively for offline evaluation metrics (angular error, lock rate, selection accuracy).

Usage (PowerShell):
  .venv-sim\\Scripts\\python.exe tools\\robomaster\\world_track\\run_world_scene.py --scene 1 --rate 2.5
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import pathlib
import sys
import time
from dataclasses import dataclass, field

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageGrab  # noqa: E402

from wt_common import (CAM_FOVY_DEG, CONTROL_DT, DECIMATION, EXPORTS_ROOT, GIMBAL_MAX_STEP,  # noqa: E402
                       GIMBAL_PITCH_LIMIT, GIMBAL_YAW_LIMIT, REPO_ROOT, SHAPES, ObjSpec, StadiumTrack,
                       sample_object)
from wt_encoder import (AppearanceEncoder, crop_half_px, crop_resize, project_point, quat_from_euler,  # noqa: E402
                        to_tensor_batch)
from wt_model import N_ENVS, LaneSpec, build_world_xml, grid_slots  # noqa: E402
from wt_scenes import get_scene  # noqa: E402
from wt_terrain import LaneTerrain, PILLAR_CONTACT_INFLATION_M, ROBOT_HALF_W_M  # noqa: E402
from wt_vision import color_signature, colour_likelihood_candidates, detect_candidates, hsv_prepare  # noqa: E402

EXPORTS = EXPORTS_ROOT / "robomaster_world_track"

TY = math.tan(math.radians(CAM_FOVY_DEG) / 2.0)
COS_ACCEPT = 0.45            # min bank cosine (best over the 12 enrollment embeddings) to accept a candidate
COL_ACCEPT = 0.88            # colour-dominant acceptance: colour signature >= this AND cos >= COS_WEAK
COS_WEAK = -0.25
COL_NEAR = 0.80              # continuity acceptance (near predicted pixel): colour >= COL_NEAR AND cos >= COS_NEAR
COS_NEAR = -0.05             # -- legality bar: a lookalike / stray blob near the prediction cannot hold a lock on its own
GATE_NEAR = 0.60             # spatial gate above which a candidate counts as 'near the predicted target'
GATE_MIN = 0.30              # min combined spatial gate when a proprioceptive prediction exists
GATE_PRIOR_LOCK = 0.35       # locked track must keep the prior waypoint plausible ...
GATE_PRIOR_ACQ = 0.45        # ... and a (re)acquisition needs an even stronger prior match
PRIOR_SIG_U = 32.0           # prior-waypoint gate sigma (px, horizontal)
PRIOR_SIG_V = 18.0           # prior-waypoint gate sigma (px, vertical)
PRIOR_HOVER = 0.36           # prior target height above terrain (m), legal target-motion prior (not GT pose)
PRIOR_W = 0.55               # weight of the combined spatial gate in the candidate score
PEAK_FRAC = 0.50            # colour-likelihood threshold relative to the frame peak (0.35 merged target with other high-weight bins)
PEND_RADIUS = 30.0           # (re)acquisition: two consecutive ticks must pick the same blob within this radius (px)
LOST_HOLD_TICKS = 8          # keep predicting on last estimate for up to 8 lost ticks (0.8 s @10Hz) before wide search sweep
SERVO_STEP = 0.10            # max gimbal-joint change per control step (rad): limited proportional visual servo
SERVO_LEAD = 0.60            # lead compensation for the soft inner position servo (joint-error feedback)
SERVO_GAIN = 1.00
PRED_GAIN = 0.70            # damping of the constant-angular-rate extrapolation between visual fixations
AB_ALPHA = 0.65              # alpha-beta filter gains on the gimbal-centered target angles
AB_BETA = 0.20
MAX_FIX_STEP = 0.1396        # max visual correction per fixation (rad) = 8 deg (a wrong candidate cannot throw the gimbal)
RATE_CLAMP = 1.5             # max |angular rate| used for extrapolation (rad/s)
PILLAR_EVENT_COOLDOWN_STEPS = 12  # 0.60 s @ CONTROL_DT=0.05: one discrete pillar event per contact burst


def tri(x: float) -> float:
    return 2.0 / math.pi * math.asin(max(-1.0, min(1.0, math.sin(x))))


def clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _smoothstep(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * t)


def _dpi_aware() -> None:
    """Make screenshots match physical pixels (no PowerShell / external scripts)."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _find_windows(title_substr: str = "MuJoCo"):
    """Read-only EnumWindows scan for visible top-level windows whose title contains title_substr."""
    user32 = ctypes.windll.user32
    matches = []

    class RECT(ctypes.Structure):
        _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

    user32.IsWindowVisible.argtypes = [ctypes.c_void_p]
    user32.IsWindowVisible.restype = ctypes.c_bool
    user32.GetWindowTextLengthW.argtypes = [ctypes.c_void_p]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetWindowRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(RECT)]
    user32.GetWindowRect.restype = ctypes.c_bool

    ENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    def cb(hwnd, _lparam):
        try:
            if not user32.IsWindowVisible(hwnd):
                return True
            n = user32.GetWindowTextLengthW(hwnd)
            if n <= 0:
                return True
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            title = buf.value
            if title_substr.lower() not in title.lower():
                return True
            rect = RECT()
            if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                return True
            w, h = rect.right - rect.left, rect.bottom - rect.top
            if w > 60 and h > 60:
                matches.append((w * h, hwnd, title, w, h))
        except Exception:
            pass
        return True

    user32.EnumWindows(ENUMPROC(cb), 0)
    matches.sort(key=lambda m: -m[0])
    return matches


def _capture_window_py(out_path: pathlib.Path, title_substr: str = "MuJoCo"):
    """Capture a visible MuJoCo window via ctypes PrintWindow(PW_RENDERFULLCONTENT) + PIL. Pure Python."""
    _dpi_aware()
    matches = _find_windows(title_substr)
    if not matches:
        return False, 0, 0, f"no visible window matching {title_substr!r}"
    _, hwnd, title, w, h = matches[0]
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32

    class RECT(ctypes.Structure):
        _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", ctypes.c_uint32), ("biWidth", ctypes.c_int32), ("biHeight", ctypes.c_int32),
            ("biPlanes", ctypes.c_uint16), ("biBitCount", ctypes.c_uint16), ("biCompression", ctypes.c_uint32),
            ("biSizeImage", ctypes.c_uint32), ("biXPelsPerMeter", ctypes.c_int32),
            ("biYPelsPerMeter", ctypes.c_int32), ("biClrUsed", ctypes.c_uint32), ("biClrImportant", ctypes.c_uint32),
        ]

    class BITMAPINFO(ctypes.Structure):
        _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", ctypes.c_uint32 * 3)]

    user32.GetWindowDC.argtypes = [ctypes.c_void_p]
    user32.GetWindowDC.restype = ctypes.c_void_p
    user32.ReleaseDC.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    user32.ReleaseDC.restype = ctypes.c_int
    user32.PrintWindow.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
    user32.PrintWindow.restype = ctypes.c_bool
    gdi32.CreateCompatibleDC.argtypes = [ctypes.c_void_p]
    gdi32.CreateCompatibleDC.restype = ctypes.c_void_p
    gdi32.CreateDIBSection.argtypes = [ctypes.c_void_p, ctypes.POINTER(BITMAPINFO), ctypes.c_uint,
                                       ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint32]
    gdi32.CreateDIBSection.restype = ctypes.c_void_p
    gdi32.SelectObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    gdi32.SelectObject.restype = ctypes.c_void_p
    gdi32.DeleteObject.argtypes = [ctypes.c_void_p]
    gdi32.DeleteObject.restype = ctypes.c_bool
    gdi32.DeleteDC.argtypes = [ctypes.c_void_p]
    gdi32.DeleteDC.restype = ctypes.c_bool

    hdc_win = user32.GetWindowDC(hwnd)
    hdc_mem = gdi32.CreateCompatibleDC(hdc_win)
    bmi = BITMAPINFO()
    bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bmi.bmiHeader.biWidth = w
    bmi.bmiHeader.biHeight = -h  # top-down DIB
    bmi.bmiHeader.biPlanes = 1
    bmi.bmiHeader.biBitCount = 32
    bmi.bmiHeader.biCompression = 0  # BI_RGB
    bmi.bmiHeader.biSizeImage = w * h * 4
    ppv = ctypes.c_void_p()
    hbm = gdi32.CreateDIBSection(hdc_mem, ctypes.byref(bmi), 0, ctypes.byref(ppv), None, 0)
    old = None
    ok = False
    try:
        if not hbm or not ppv.value:
            return False, w, h, "CreateDIBSection failed"
        old = gdi32.SelectObject(hdc_mem, hbm)
        ok = bool(user32.PrintWindow(hwnd, hdc_mem, 2))
        if not ok:
            ok = bool(user32.PrintWindow(hwnd, hdc_mem, 0))
        raw = ctypes.string_at(ppv.value, w * h * 4)
        img = Image.frombuffer("RGB", (w, h), raw, "raw", "BGRX", 0, 1).copy()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path)
        return ok, w, h, f"title={title!r}"
    finally:
        if old:
            gdi32.SelectObject(hdc_mem, old)
        if hbm:
            gdi32.DeleteObject(hbm)
        if hdc_mem:
            gdi32.DeleteDC(hdc_mem)
        if hdc_win:
            user32.ReleaseDC(hwnd, hdc_win)


def _capture_desktop_py(out_path: pathlib.Path):
    """Capture the real Windows virtual desktop using Pillow's GDI grabber (pure Python)."""
    _dpi_aware()
    img = ImageGrab.grab(all_screens=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return img.size[0], img.size[1]


def slalom_delta_ref(cfg, track, s: float):
    """Smooth lateral reference for the S6-v2 alternating gauntlet (None for legacy scenes / corners).
    Gates are every 3rd pillar (main blocker); target lateral = opposite of the gate's main block.
    A short hold at each gate plus a cosine ease keeps clear of the staggered shoulder/wing bollards."""
    amp = getattr(cfg, "slalom_amp", None)
    if amp is None:
        return None
    r = track.straight_uv(s % track.P, 0.0)
    if r is None:
        return None
    side, u, _ = r
    for seg in cfg.segments.get(side, []):
        if seg.kind != "pillars":
            continue
        mains = seg.params["pillars"][0::3]
        if len(mains) < 2:
            continue
        us = [m[0] for m in mains]
        targets = [(-amp if m[1] > 0 else amp) for m in mains]
        lead_zero = us[0] - 0.28
        tail_zero = us[-1] + 0.30
        pre, post = 0.08, 0.07
        if u <= lead_zero or u >= tail_zero:
            return None
        if u < us[0] - pre:
            return targets[0] * _smoothstep((u - lead_zero) / (us[0] - pre - lead_zero))
        for i in range(len(us)):
            if us[i] - pre <= u <= us[i] + post:
                return targets[i]
            if i < len(us) - 1 and us[i] + post < u < us[i + 1] - pre:
                a = us[i] + post
                b = us[i + 1] - pre
                w = _smoothstep((u - a) / (b - a))
                return targets[i] * (1.0 - w) + targets[i + 1] * w
        if us[-1] + post < u < tail_zero:
            return targets[-1] * (1.0 - _smoothstep((u - (us[-1] + post)) / (tail_zero - (us[-1] + post))))
    return None


def lane_delta_ref(cfg, track, s: float, lane):
    """Combined S6-v2 lateral reference: two-exit start lane (alternating left/right, merge by u=0.24)
    followed by the alternating pillar slalom; None outside those zones (normal pure-pursuit)."""
    if getattr(cfg, "two_exit_start", False) and lane is not None:
        r0 = track.straight_uv(s % track.P, 0.0)
        if r0 is not None and r0[0] == "bottom":
            u0 = r0[1]
            if u0 <= 0.12:
                return lane.exit_delta
            if u0 < 0.24:
                w = _smoothstep((u0 - 0.12) / 0.12)
                return lane.exit_delta * (1.0 - w)
    return slalom_delta_ref(cfg, track, s)


def pct(arr, q):
    return float(np.percentile(arr, q)) if len(arr) else float("nan")


@dataclass
class Lane:
    idx: int
    slot: tuple
    spec: ObjSpec
    dspecs: list
    pattern: str
    mpar: dict
    drt: list
    # runtime state
    s_unw: float = 0.0
    launch_time: float = 0.0
    exit_delta: float = 0.0
    z_cmd: float = 0.0
    pitch_cmd: float = 0.0
    roll_cmd: float = 0.0
    gyaw_cmd: float = 0.0
    gpitch_cmd: float = 0.0
    prev_xy: tuple | None = None
    mileage: float = 0.0
    laps: float = 0.0
    err_comp: list = field(default_factory=list)
    err_yaw: list = field(default_factory=list)
    err_pitch: list = field(default_factory=list)
    locked: list = field(default_factory=list)
    in_view: list = field(default_factory=list)
    tdist: list = field(default_factory=list)
    xs: list = field(default_factory=list)
    ys: list = field(default_factory=list)
    ss: list = field(default_factory=list)
    terr_steps: dict = field(default_factory=dict)
    terr_passes: dict = field(default_factory=dict)
    prev_kind: str = "flat"
    wall_hits: int = 0
    pillar_hits: int = 0
    pillar_events: int = 0
    pillar_event_last_step: int = -10**9
    pillar_events_by_key: dict = field(default_factory=dict)
    off_track: int = 0
    ice_steps: int = 0
    ramp_climb_steps: int = 0
    max_abs_delta: float = 0.0
    last_cmd: dict = field(default_factory=dict)
    # vision / appearance stats
    vis: dict = field(default_factory=lambda: {"has": False, "yaw_g": 0.0, "pitch_g": 0.0, "t": 0.0, "vyaw": 0.0,
                                               "vpitch": 0.0, "lost": 99, "search_t": 0.0, "u": 0.0, "v": 0.0,
                                               "obs": None})
    sel_n: int = 0
    sel_ok: int = 0
    own_cos: list = field(default_factory=list)
    centroid_err: list = field(default_factory=list)
    cands_n: list = field(default_factory=list)
    queries: int = 0
    correct: int = 0
    cos_true: list = field(default_factory=list)
    cos_best_other: list = field(default_factory=list)
    q_records: list = field(default_factory=list)
    d_gy: list = field(default_factory=list)
    d_gp: list = field(default_factory=list)
    d_psi: list = field(default_factory=list)
    d_tb: list = field(default_factory=list)
    d_cmd: list = field(default_factory=list)
    d_est: list = field(default_factory=list)
    d_lost: list = field(default_factory=list)


def sample_lane(idx: int, slot, cfg, rng: np.random.Generator, shape: str, track: StadiumTrack) -> Lane:
    spec = sample_object(rng, shape=shape, r_range=cfg.r_range)
    m = cfg.motion
    mpar = {
        "lead0": float(m["lead0"] + rng.uniform(-0.10, 0.15)),
        "lead_amp": float(m["lead_amp"] * rng.uniform(0.85, 1.15)),
        "lead_freq": float(m["lead_freq"] * rng.uniform(0.85, 1.2)),
        "sway_amp": float(m["sway_amp"] * rng.uniform(0.85, 1.15)),
        "sway_freq": float(m["sway_freq"] * rng.uniform(0.85, 1.2)),
        "ph2": float(rng.uniform(0, 2 * math.pi)),
        "t0": float(rng.uniform(0, 2 * math.pi)),
        "hover": float(rng.uniform(0.33, 0.40)),
        "ph3": float(rng.uniform(0, 2 * math.pi)),
        "spin_amp": float(rng.uniform(0.35, 0.75)),
        "spin_freq": float(rng.uniform(0.5, 0.9)),
        "ring_tilt": math.radians(spec.p.get("tilt_deg", 0.0)),
    }
    pattern = str(rng.choice(m["patterns"]))
    drt = []
    for k, mode in enumerate(cfg.distractor_modes):
        if mode == "lookalike":
            import colorsys
            c1 = colorsys.hsv_to_rgb((colorsys.rgb_to_hsv(*spec.color1)[0] + rng.uniform(*cfg.lookalike_hue_range)) % 1.0,
                                     rng.uniform(0.6, 1.0), rng.uniform(0.7, 1.0))
            c2 = colorsys.hsv_to_rgb((colorsys.rgb_to_hsv(*spec.color2)[0] + rng.uniform(*cfg.lookalike_hue_range)) % 1.0,
                                     rng.uniform(0.6, 1.0), rng.uniform(0.7, 1.0))
            ds = ObjSpec(shape=spec.shape, r=spec.r * float(rng.uniform(*cfg.lookalike_scale_range)), texture=spec.texture,
                         color1=tuple(c1), color2=tuple(c2), p=dict(spec.p))
        else:
            ds = sample_object(rng, r_range=(0.07, 0.15))
        if mode == "cross":
            pr = {"side": str(rng.choice(["bottom", "top"])), "u": float(rng.uniform(0.15 * cfg.L, 0.85 * cfg.L)),
                  "amp": float(rng.uniform(*cfg.cross_amp_range)), "freq": float(rng.uniform(*cfg.cross_freq_range)),
                  "phase": float(rng.uniform(0, 2 * math.pi)), "z": 0.50}
        elif mode in ("sweep", "lookalike"):
            pr = {"dir": float(rng.choice([-1.0, 1.0])), "v": float(rng.uniform(*cfg.distractor_speed_range)),
                  "lat": float(rng.uniform(-0.26, 0.26)), "s0": float(rng.uniform(0, track.P)), "z": 0.48}
        else:
            pr = {"side": str(rng.choice(["bottom", "top"])), "u": float(rng.uniform(0.15 * cfg.L, 0.85 * cfg.L)),
                  "lat": float(rng.choice([-1.0, 1.0]) * rng.uniform(0.52, 0.72)), "z": 0.50}
        drt.append({"mode": mode, "spec": ds, "p": pr})
    return Lane(idx=idx, slot=slot, spec=spec, dspecs=[d["spec"] for d in drt], pattern=pattern, mpar=mpar, drt=drt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=int, required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--rate", type=float, default=2.5, help="sim speed relative to wall clock")
    ap.add_argument("--encoder", default=str(EXPORTS / "appearance_encoder" / "encoder.pt"))
    ap.add_argument("--obs-frames", type=int, default=12)
    ap.add_argument("--percept-every", type=int, default=2, help="control steps between onboard-camera perception ticks (2 = 0.10 s, 10 Hz)")
    ap.add_argument("--cam-w", type=int, default=192)
    ap.add_argument("--cam-h", type=int, default=108)
    ap.add_argument("--max-steps", type=int, default=6500)
    ap.add_argument("--no-encoder", action="store_true")
    ap.add_argument("--no-screens", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--debug-tick0", action="store_true")
    ap.add_argument("--debug-ticks", type=int, default=0, help="record per-lane candidate trace for the first N perception ticks")
    ap.add_argument("--debug-save-ticks", default="", help="comma separated perception tick indices whose onboard frames are saved")
    args = ap.parse_args()

    cfg = get_scene(args.scene)
    out = pathlib.Path(args.out) if args.out else EXPORTS / cfg.key
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("stage*.png"):
        try:
            old.unlink()
        except OSError:
            pass
    log_lines = []

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    t_start = time.time()
    log(f"=== world_track scene {cfg.sid} ({cfg.key}) :: {cfg.title}")
    track = StadiumTrack(cfg.L, cfg.R, cfg.width)
    terr = LaneTerrain(track, cfg.segments, robot_half_w_m=float(getattr(cfg, "robot_half_w_m", ROBOT_HALF_W_M)))
    foot_w = cfg.L + 2 * cfg.R + cfg.width + 0.3
    foot_d = 2 * cfg.R + cfg.width + 0.3
    slots, sx, sy = grid_slots(foot_w, foot_d, cfg.gap)
    rng = np.random.default_rng(args.seed + cfg.sid * 17)
    shapes = list(SHAPES) + [str(rng.choice(SHAPES)) for _ in range(N_ENVS - len(SHAPES))]
    rng.shuffle(shapes)
    lanes: list[Lane] = [sample_lane(i, slots[i], cfg, np.random.default_rng(args.seed + cfg.sid * 1000 + i), shapes[i], track)
                         for i in range(N_ENVS)]
    two_exit = bool(getattr(cfg, "two_exit_start", False))
    exit_delta_m = float(getattr(cfg, "exit_delta_m", 0.17))
    launch_stagger_s = float(getattr(cfg, "launch_stagger_s", 0.0))
    for l in lanes:
        if two_exit:
            l.exit_delta = exit_delta_m if (l.idx % 2 == 0) else -exit_delta_m
            l.launch_time = round(l.idx * launch_stagger_s, 4)
        else:
            l.exit_delta = 0.0
            l.launch_time = 0.0
    if two_exit:
        log("start exits: lane i even -> LEFT exit (+delta), odd -> RIGHT exit (-delta); launch sequence: "
            + ", ".join(f"L{l.idx}@{l.launch_time:.2f}s" for l in lanes))
    log(f"perimeter={track.P:.3f} m, target laps={cfg.laps} -> {cfg.laps * track.P:.2f} m nominal per robot; "
        f"lane width={cfg.width}; distractors/lane={cfg.n_distractors}; followers/lane=1")
    log("targets: " + ", ".join(f"L{l.idx}:{l.spec.shape}/{l.spec.texture}/r={l.spec.r:.3f}/{l.pattern}" for l in lanes))

    # ── build world ───────────────────────────────────────────────────────
    lane_specs = [LaneSpec(idx=l.idx, slot=l.slot, target=l.spec, distractors=l.dspecs) for l in lanes]
    xml = build_world_xml(terr, lane_specs)
    xml_path = out / f"world_scene{cfg.sid}.xml"
    xml_path.write_text(xml, encoding="utf-8")
    t0 = time.time()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    log(f"world compiled: nbody={model.nbody} ngeom={model.ngeom} njoint={model.njnt} nu={model.nu} nmocap={model.nmocap} ncam={model.ncam} "
        f"xml={len(xml) / 1e6:.2f}MB compile={time.time() - t0:.2f}s")

    def jid(name):
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        assert j >= 0, name
        return j

    def aid(name):
        a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        assert a >= 0, name
        return a

    qa, qv, ca, cam_ids, mpid_t, mpid_d = [], [], [], [], [], []
    for l in lanes:
        p = f"r{l.idx:02d}_"
        q, v = {}, {}
        for jn in ("base_x", "base_y", "base_z", "base_pitch", "base_roll", "base_yaw", "gimbal_yaw", "gimbal_pitch"):
            j = jid(p + jn)
            q[jn] = int(model.jnt_qposadr[j])
            v[jn] = int(model.jnt_dofadr[j])
        qa.append(q); qv.append(v)
        ca.append({k: aid(f"{p}act_{k}") for k in ("bx", "by", "byaw", "gyaw", "gpitch")})
        cam_ids.append(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, p + "front_camera"))
        mpid_t.append(int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"t{l.idx:02d}")]))
        mpid_d.append([int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"d{l.idx:02d}_{k}")])
                       for k in range(len(l.drt))])

    CAM_W, CAM_H = args.cam_w, args.cam_h
    FY = (CAM_H / 2.0) / TY          # focal length in pixels (square pixels)
    FX = FY
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))

    # ── encoder ───────────────────────────────────────────────────────────
    enc = None
    enc_meta, enc_train = {}, {}
    if not args.no_encoder:
        ck = torch.load(args.encoder, map_location="cpu", weights_only=False)
        enc = AppearanceEncoder(emb_dim=int(ck["emb_dim"]))
        enc.load_state_dict(ck["state_dict"])
        enc = enc.to(device).eval()
        enc_meta = ck.get("meta", {})
        tr_path = pathlib.Path(args.encoder).parent / "train_report.json"
        if tr_path.exists():
            enc_train = json.loads(tr_path.read_text(encoding="utf-8"))
            enc_train.pop("specs", None)
        log(f"encoder loaded: {args.encoder} (emb_dim={ck['emb_dim']}, held-out val top1={enc_meta.get('val_top1_acc')})")

    # ── initial state ─────────────────────────────────────────────────────
    x0, y0, hx0, hy0 = track.point(0.0)
    for l in lanes:
        q = qa[l.idx]
        for jn in q:
            data.qpos[q[jn]] = 0.0
        px, py, pyaw = x0, y0, math.atan2(hy0, hx0)
        if two_exit:
            px, py = track.uv_to_xy("bottom", 0.012, l.exit_delta)
            pyaw = 0.0
        data.qpos[q["base_x"]] = px
        data.qpos[q["base_y"]] = py
        data.qpos[q["base_yaw"]] = pyaw
        l.prev_xy = (px, py)
    mujoco.mj_forward(model, data)

    def distractor_pose(d, t):
        pr = d["p"]; mode = d["mode"]
        if mode == "cross":
            delta = pr["amp"] * math.sin(2 * math.pi * pr["freq"] * t + pr["phase"])
            x, y = track.uv_to_xy(pr["side"], pr["u"], delta)
            return x, y, pr["z"]
        if mode in ("sweep", "lookalike"):
            s = (pr["s0"] + pr["dir"] * pr["v"] * t) % track.P
            x, y, hx, hy = track.point(s)
            return x - hy * pr["lat"], y + hx * pr["lat"], pr["z"]
        x, y = track.uv_to_xy(pr["side"], pr["u"], pr["lat"])
        return x, y, pr["z"]

    def set_distractors(t):
        for l in lanes:
            for k, d in enumerate(l.drt):
                lx, ly, z = distractor_pose(d, t)
                data.mocap_pos[mpid_d[l.idx][k]] = (l.slot[0] + lx, l.slot[1] + ly, z)
                data.mocap_quat[mpid_d[l.idx][k]] = quat_from_euler(0.6 * math.sin(0.7 * t + k), 0.0, 0.0)

    def target_pose(l: Lane, t: float):
        mp = l.mpar
        w1 = 2 * math.pi * mp["lead_freq"]; w2 = 2 * math.pi * mp["sway_freq"]
        tau = t + mp["t0"]
        pat = l.pattern
        if pat == "snake":
            fl, fs = math.sin(w1 * tau), math.sin(w2 * tau + mp["ph2"])
        elif pat == "zigzag":
            fl, fs = tri(w1 * tau), tri(w2 * tau + mp["ph2"])
        elif pat == "stopgo":
            g = math.tanh(3.0 * math.sin(w1 * tau))
            fl, fs = g, math.sin(w2 * tau + mp["ph2"]) * (0.55 + 0.45 * abs(g))
        elif pat == "circle":
            fl, fs = math.cos(w1 * tau), math.sin(w1 * tau)
        elif pat == "chaos":
            # quasi-periodic two-tone lead + sway (S6): fast, non-repeating-looking oscillation
            fl = 0.55 * math.sin(w1 * tau) + 0.45 * math.sin(1.73 * w1 * tau + mp["ph2"])
            fs = 0.55 * math.sin(w2 * tau + mp["ph2"]) + 0.45 * math.sin(1.37 * w2 * tau + mp["ph3"])
        else:  # figure8
            fl, fs = math.sin(w1 * tau), math.sin(2 * w1 * tau)
        lead = mp["lead0"] + mp["lead_amp"] * fl
        s_t = l.s_unw + lead
        x, y, hx, hy = track.point(s_t)
        sway = mp["sway_amp"] * fs
        tx, ty = x - hy * sway, y + hx * sway
        tz = terr.height_at(tx, ty) + mp["hover"] + 0.025 * math.sin(3.1 * t + mp["ph3"])
        return tx, ty, tz

    def set_targets(t: float, enroll_phase=None):
        """Ground-truth world placement of targets (scene simulation sets object poses; control never reads this)."""
        for l in lanes:
            if enroll_phase is not None:
                ph = enroll_phase
                tx = x0 + 0.80 + 0.05 * math.sin(ph)
                ty = y0 + 0.10 * math.sin(ph)
                tz = 0.275 + 0.035 * math.sin(2 * ph)
                quat = quat_from_euler(ph, 0.30 * math.sin(ph), 0.22 * math.sin(ph + 0.6))
            else:
                tx, ty, tz = target_pose(l, t)
                mp = l.mpar
                quat = quat_from_euler(mp["spin_amp"] * math.sin(2 * math.pi * mp["spin_freq"] * t + mp["ph2"]),
                                       mp["ring_tilt"], 0.0)
            l._tpos = (l.slot[0] + tx, l.slot[1] + ty, tz)  # type: ignore[attr-defined]
            data.mocap_pos[mpid_t[l.idx]] = l._tpos  # type: ignore[attr-defined]
            data.mocap_quat[mpid_t[l.idx]] = quat

    # ── viewer camera ─────────────────────────────────────────────────────
    aspect = 1.55
    half_x = 3 * sx / 2 + 2.4
    half_y = 4 * sy / 2 + 1.6
    cam_dist = max(half_x / (0.4142 * aspect), half_y / 0.4142) * 1.16
    WIDE = dict(lookat=(0.0, -0.45, 0.02), distance=cam_dist, azimuth=90.0, elevation=-64.0)
    CLOSE = dict(lookat=(slots[0][0], slots[0][1], 0.10), distance=4.6, azimuth=90.0, elevation=-50.0)
    screens = {}

    def shoot(kind: str, name: str):
        if args.no_screens:
            return
        p = out / name
        try:
            if kind == "desk":
                w, h = _capture_desktop_py(p)
                log(f"SHOT {name}: desktop saved {w}x{h} -> {p}")
            else:
                ok, w, h, msg = _capture_window_py(p, "MuJoCo")
                log(f"SHOT {name}: PrintWindow ok={ok} size={w}x{h} {msg} -> {p}")
        except Exception as e:  # never crash the run on a screenshot hiccup
            log(f"SHOT {name}: FAILED {type(e).__name__}: {e}")

    cl = clamp  # noqa: E731

    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        def set_cam(dct):
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = list(dct["lookat"])
            viewer.cam.distance = dct["distance"]
            viewer.cam.azimuth = dct["azimuth"]
            viewer.cam.elevation = dct["elevation"]

        set_cam(WIDE)
        viewer.sync()
        log(f"REAL MuJoCo window opened (passive viewer, UI hidden), wide cam dist={cam_dist:.1f} az=90 elev=-64; grid 4x5 slots sx={sx:.2f} sy={sy:.2f}")
        renderer = mujoco.Renderer(model, height=CAM_H, width=CAM_W)
        # ---- per-lane render isolation (20 independent arena copies): each robot's onboard camera must see ONLY
        #      its own copy (ground plane + own lane terrain + own robot + own target/distractors), never the other
        #      19 copies that sit a few metres away on the shared ground plane.  Implemented with geom groups:
        #      group 4 = "other copies" (hidden for the onboard renderer only; the desktop viewer shows all groups).
        viewer.opt.geomgroup[:] = 1
        opt_iso = mujoco.MjvOption()
        opt_iso.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        _bname = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(model.nbody)]
        own_geoms = []
        for i in range(N_ENVS):
            pref = (f"lane{i:02d}", f"robot{i:02d}", f"r{i:02d}_", f"t{i:02d}", f"d{i:02d}_")
            own_geoms.append(np.array([g for g in range(model.ngeom)
                                       if int(model.geom_bodyid[g]) == 0 or _bname[int(model.geom_bodyid[g])].startswith(pref)],
                                      dtype=np.int64))
        model.geom_group[:] = 4
        model.geom_group[own_geoms[0]] = 0

        def render_lane(i: int):
            model.geom_group[:] = 4
            model.geom_group[own_geoms[i]] = 0
            renderer.update_scene(data, camera=cam_ids[i], scene_option=opt_iso)
            f = renderer.render().copy()
            model.geom_group[:] = 0
            return f

        # ════════════ PHASE L: observe / learn target appearance (embedding bank + colour signature) ════════════
        N_obs = args.obs_frames
        obs_crops = [[] for _ in range(N_ENVS)]
        obs_cols = [[] for _ in range(N_ENVS)]
        obs_cols_low = [[] for _ in range(N_ENVS)]
        t_enroll = time.time()
        for k in range(N_obs):
            ph = 2 * math.pi * k / N_obs
            set_targets(0.0, enroll_phase=ph)
            set_distractors(0.0)
            mujoco.mj_forward(model, data)
            if enc is not None:
                for l in lanes:
                    img = render_lane(l.idx)
                    pr = project_point(data.cam_xpos[cam_ids[l.idx]], data.cam_xmat[cam_ids[l.idx]], l._tpos,  # type: ignore[attr-defined]
                                       CAM_W, CAM_H, CAM_FOVY_DEG)
                    u, v, depth = pr
                    half = crop_half_px(l.spec.r, depth, CAM_FOVY_DEG, CAM_H, k=2.4)
                    obs_crops[l.idx].append(crop_resize(img, u, v, half))
                    obs_cols[l.idx].append(color_signature(img, u, v, half))
                    obs_cols_low[l.idx].append(color_signature(img, u, v, half, lo=True))
                    if k == 0 and l.idx == 0:
                        Image.fromarray(img).save(out / "learn_obs_lane00_frame.png")
            if k == 0:
                viewer.sync()
                shoot("win", "stage0_enroll_observe.png")
                screens["enroll_observe"] = str(out / "stage0_enroll_observe.png")
            viewer.sync()
            time.sleep(0.05)
        bank = colbank = proto = None
        colbank_np = None
        colbank_w = None
        colbank_low_w = None
        proto_stats = {}
        if enc is not None:
            with torch.no_grad():
                embs = []
                for l in lanes:
                    xb = to_tensor_batch(obs_crops[l.idx]).to(device)
                    e = torch.nn.functional.normalize(enc(xb), dim=1)            # [N_obs, D]
                    embs.append(e)
                bank = torch.stack(embs)                                          # [20, N_obs, D] unit-norm embeddings
                proto = torch.nn.functional.normalize(bank.mean(1), dim=1)        # mean prototype (summary only)
                colbank = torch.tensor(np.stack([np.stack(obs_cols[i]) for i in range(N_ENVS)]),
                                       device=device, dtype=torch.float32)        # [20, N_obs, 48]
                colbank_np = colbank.cpu().numpy()
                colbank_w = [colbank_np[i].max(axis=0) / max(1e-6, float(colbank_np[i].max())) for i in range(N_ENVS)]
                # low-saturation colour bank (same 12 frames, lo=True signature) -> weights for the colour-likelihood
                # segmentation only; the appearance scoring keeps the strict-signature bank above
                colbank_low_np = np.stack([np.stack(obs_cols_low[i]) for i in range(N_ENVS)])
                colbank_low_w = [colbank_low_np[i].max(axis=0) / max(1e-6, float(colbank_low_np[i].max())) for i in range(N_ENVS)]
                sim = proto @ proto.T
                off = sim[~torch.eye(N_ENVS, dtype=torch.bool, device=device)]
                # bank vs bank separation: each enrolled embedding scored against own bank (max over own frames) and
                # against the 19 other lanes' banks (max over all their frames)
                q_ = bank.reshape(N_ENVS * N_obs, -1)
                cb_ = torch.einsum("md,ind->min", q_, bank).max(2).values          # [240, 20]
                rows_ = torch.arange(N_ENVS * N_obs, device=device)
                ids_ = torch.arange(N_ENVS, device=device).repeat_interleave(N_obs)
                own_b = cb_[rows_, ids_]
                cb_other = cb_.clone()
                cb_other[rows_, ids_] = -9.0
                oth_b = cb_other.max(1).values
                proto_stats = {
                    "emb_dim": int(proto.shape[1]), "bank_shape": list(bank.shape), "color_dim": int(colbank.shape[2]),
                    "mean_inter_proto_cosine": round(float(off.mean()), 4), "max_inter_proto_cosine": round(float(off.max()), 4),
                    "min_inter_proto_cosine": round(float(off.min()), 4),
                    "bank_own_best_mean": round(float(own_b.mean()), 4), "bank_own_best_p05": round(float(torch.quantile(own_b, 0.05)), 4),
                    "bank_own_best_min": round(float(own_b.min()), 4),
                    "bank_other_best_mean": round(float(oth_b.mean()), 4), "bank_other_best_max": round(float(oth_b.max()), 4),
                    "bank_margin_mean": round(float((own_b - oth_b).mean()), 4),
                }
            row = np.concatenate(obs_crops[0], axis=1)
            Image.fromarray(row).resize((row.shape[1] * 2, row.shape[0] * 2), Image.NEAREST).save(out / "learn_obs_lane00.png")
            grid = np.zeros((4 * 64, 5 * 64, 3), dtype=np.uint8)
            for l in lanes:
                grid[(l.idx // 5) * 64:(l.idx // 5 + 1) * 64, (l.idx % 5) * 64:(l.idx % 5 + 1) * 64] = obs_crops[l.idx][0]
            Image.fromarray(grid).resize((5 * 128, 4 * 128), Image.NEAREST).save(out / "learn_obs_all_lanes.png")
            for l in lanes:
                row_b = np.concatenate(obs_crops[l.idx], axis=1)
                Image.fromarray(row_b).resize((row_b.shape[1] * 2, row_b.shape[0] * 2), Image.NEAREST).save(out / f"learn_bank_lane{l.idx:02d}.png")
        log(f"LEARN phase: {N_obs} onboard-camera frames per lane rendered (cam {CAM_W}x{CAM_H}); prototype_stats={proto_stats}; time={time.time() - t_enroll:.1f}s")

        # ════════════ PHASE T: appearance-driven tracking + loop driving ════════════
        dt = CONTROL_DT
        est_steps = int(cfg.laps * track.P / (cfg.v_nom * 0.80) / dt)
        max_steps = min(args.max_steps, int(est_steps * 1.6) + 100)
        log(f"TRACK phase: target {cfg.laps} laps ({cfg.laps * track.P:.1f} m nominal) per robot, est_steps={est_steps}, max_steps={max_steps}, rate={args.rate}x realtime, perception every {args.percept_every} steps ({args.percept_every * dt:.2f}s)")
        q_trace = []
        k = 0
        loop_t0 = time.time()
        mid_done = False
        end_done = False
        vis_montage_done = False
        terrain_classes = set()
        percept_ticks = 0
        detected_ticks = 0
        selected_target_ticks = 0
        cls_n = cls_ok = 0
        tick_recs = []
        save_tick_set = {int(x) for x in args.debug_save_ticks.split(',') if x.strip() != ''}

        def predict_px(l, t_now):
            """Proprioceptive prediction of where the previously seen target should appear now (NO GT, NO target state):
            last ACCEPTED pixel observation + change of world camera orientation (robot yaw/pitch + gimbal joints)."""
            o = l.vis["obs"]
            if o is None:
                return None, None
            q = qa[l.idx]
            psi = float(data.qpos[q["base_yaw"]]); bp = float(data.qpos[q["base_pitch"]])
            gy = float(data.qpos[q["gimbal_yaw"]]); gp = float(data.qpos[q["gimbal_pitch"]])
            d_yaw = (psi - o["psi"]) + (gy - o["gy"])        # world camera yaw change (CCW +)
            d_pitch = (gp - o["gp"]) + (bp - o["bp"])        # world camera down-tilt change
            dtm = t_now - o["t"]
            az = math.atan((CAM_W / 2.0 - o["u"]) / FX) - d_yaw + PRED_GAIN * clamp(l.vis["vyaw"], -RATE_CLAMP, RATE_CLAMP) * dtm
            # elevation above the optical axis INCREASES when the camera pitches down more (d_pitch = +d(cam down tilt));
            # the learned pitch_g estimate is the gimbal-down angle that centers the target, so d(el)/dt = -vpitch.
            el = math.atan((CAM_H / 2.0 - o["v"]) / FY) + d_pitch - PRED_GAIN * clamp(l.vis["vpitch"], -RATE_CLAMP, RATE_CLAMP) * dtm
            u_pred = CAM_W / 2.0 - FX * math.tan(clamp(az, -1.3, 1.3))
            v_pred = CAM_H / 2.0 - FY * math.tan(clamp(el, -1.3, 1.3))
            return u_pred, v_pred

        def prior_info(l):
            """LEGAL MOTION PRIOR (not GT pose): the target leads the robot along the same loop by ~lead0 at hover
            ~0.36 m.  Prior waypoint P = track.point(s_unw + lead0), z = terrain(P) + PRIOR_HOVER, projected with the
            robot's OWN onboard camera pose -> (u_pr, v_pr) and gimbal joints (yaw_pr, pitch_pr) that would centre it."""
            i = l.idx
            q = qa[i]
            cid_i = cam_ids[i]
            x = float(data.qpos[q["base_x"]]); y = float(data.qpos[q["base_y"]]); psi = float(data.qpos[q["base_yaw"]])
            gy = float(data.qpos[q["gimbal_yaw"]]); gp = float(data.qpos[q["gimbal_pitch"]])
            s_mod, _ = track.project(x, y)
            s_unw = s_mod + round((l.s_unw - s_mod) / track.P) * track.P
            px, py, hx, hy = track.point(s_unw + float(l.mpar["lead0"]))
            pz = terr.height_at(px, py) + PRIOR_HOVER
            P = np.array([l.slot[0] + px, l.slot[1] + py, pz], dtype=float)
            cam_p = np.asarray(data.cam_xpos[cid_i], dtype=float)
            cam_m = np.asarray(data.cam_xmat[cid_i], dtype=float).reshape(3, 3)
            pr = project_point(cam_p, cam_m, P, CAM_W, CAM_H, CAM_FOVY_DEG)
            if pr is not None and pr[2] < 40.0:
                u_pr, v_pr, _ = pr
                yaw_pr = gy - math.atan((u_pr - CAM_W / 2.0) / FX)
                pitch_pr = gp + math.atan((v_pr - CAM_H / 2.0) / FY)
            else:
                u_pr = v_pr = float("nan")
                dx = P[0] - (l.slot[0] + x); dy = P[1] - (l.slot[1] + y)
                az = math.atan2(dy, dx) - psi
                yaw_pr = math.atan2(math.sin(az), math.cos(az))
                ang_down = math.atan2(float(cam_p[2]) - pz, max(1e-6, math.hypot(dx, dy)))
                axis_down = math.asin(clamp(float(cam_m[2, 2]), -1.0, 1.0))
                pitch_pr = gp + (ang_down - axis_down)
            return u_pr, v_pr, yaw_pr, pitch_pr

        def perceive(kk, t_sim):
            """Onboard-camera perception tick -- APPEARANCE-DRIVEN, NO ground-truth target coordinates are used.
            Per lane: render own-copy 256x144 RGB -> saturated-blob candidates -> 64x64 crops + colour signatures ->
            AppearanceEncoder -> score against the 12-frame embedding bank + colour signature learned in the observe
            phase, gated by the proprioceptive predicted pixel -> pick the candidate that best matches THIS lane's
            learned appearance -> limited visual-servo update of the gimbal estimate (integrated in the control loop).
            GT (mocap target) is only used AFTERWARDS to score selection / classification correctness."""
            nonlocal detected_ticks, selected_target_ticks, cls_n, cls_ok, vis_montage_done, percept_ticks
            percept_ticks += 1
            dbg_on = (args.debug_tick0 and kk == 0) or (0 < args.debug_ticks and percept_ticks <= args.debug_ticks) or (percept_ticks in save_tick_set)
            frames = [render_lane(l.idx) for l in lanes]
            crops, cols, owners, row_of = [], [], [], {}
            preds = {}
            priors = {}
            for l in lanes:
                fr = frames[l.idx]
                pre = hsv_prepare(fr)          # ONE HSV pass per frame (mask + quantised bins)
                cs = detect_candidates(fr, pre=pre)
                for c in cs:
                    c["kind"] = "blob"
                    c["half"] = clamp(1.5 * max(c["bw"], c["bh"]), 8.0, 0.45 * min(CAM_W, CAM_H))
                    c["sig_half"] = 0.60 * max(c["bw"], c["bh"])
                try:
                    priors[l.idx] = prior_info(l)
                except Exception:
                    priors[l.idx] = (float("nan"), float("nan"), 0.0, 0.05)
                u_pr_, v_pr_ = priors[l.idx][0], priors[l.idx][1]
                prior_vis_ = (u_pr_ == u_pr_) and (v_pr_ == v_pr_)
                # LOW-SATURATION pass: far / occluded checker-or-striped targets get averaged down to a dim, low-saturation
                # patch that the strict saturated mask (v>0.42 & s>0.40) misses completely.  Second mask with v>0.27 &
                # s>0.10 (keeps the dim mauve target cube, excludes the ~0.24 dark ground so blobs do not flood);
                # candidates kept only inside the prior ellipse (when the prior is visible) and at most 10 per lane.
                pre_low = hsv_prepare(fr, v_min=0.24, s_min=0.10)
                cs_low = detect_candidates(fr, pre=pre_low, min_area=5.0, max_area_frac=0.04)
                if prior_vis_:
                    cs_low = [c for c in cs_low
                              if ((c["cx"] - u_pr_) / 85.0) ** 2 + ((c["cy"] - v_pr_) / 48.0) ** 2 <= 1.0]
                    cs_low.sort(key=lambda c: ((c["cx"] - u_pr_) / 85.0) ** 2 + ((c["cy"] - v_pr_) / 48.0) ** 2)
                cs_low = cs_low[:10]
                for c in cs_low:
                    c["kind"] = "bloblow"
                    c["half"] = clamp(1.5 * max(c["bw"], c["bh"]), 8.0, 45.0)
                    c["sig_half"] = 0.60 * max(c["bw"], c["bh"])
                cs.extend(cs_low)
                # colour-likelihood split: ALWAYS ON (one extra scipy label per frame).  It runs on the LOW-SAT
                # pre_low (v>0.24 & s>0.10): the likelihood weighting itself suppresses ground/background (their bins
                # carry ~0 weight in the learned bank) while dim low-saturation targets (mauve cube, dark-cyan sliver)
                # still enter the map -- this is the pass that actually splits fused targets from clutter.
                need_clike = True
                if args.debug_tick0 and l.idx == 11:
                    np.savez(out / "debug_clike_lane11.npz", m=pre_low[0], bins=pre_low[1], w=colbank_w[l.idx])
                if need_clike and colbank_w is not None:
                    # target-colour-likelihood components from the lane's learned colour-signature bank: splits a
                    # target fused with differently coloured clutter into its own target-coloured blob
                    _cbw = colbank_low_w[l.idx] if colbank_low_w is not None else colbank_w[l.idx]
                    for _pre_c, _kd, _pf in ((pre, "clike", PEAK_FRAC), (pre_low, "clikeL", PEAK_FRAC), (pre_low, "clikeL2", 0.65)):
                        for c in colour_likelihood_candidates(fr, _cbw, pre=_pre_c, min_area=3.0, max_area_frac=0.05, peak_frac=_pf):
                            c["kind"] = _kd
                            c["half"] = clamp(1.8 * c["r_eq"], 7.0, 45.0)
                            c["sig_half"] = max(3.0, 1.1 * c["r_eq"])   # small fragments: keep the signature inside the fragment
                            cs.append(c)
                # ---- candidate pruning (pure speed, no effect on what the gate could accept): drop duplicates and
                # candidates whose prior-gate is already below any acceptable bar (gate_prior < 0.30 can never pass
                # ok_gate >= GATE_PRIOR_LOCK 0.35 / GATE_PRIOR_ACQ 0.45)
                _kept = []
                for c in cs:
                    if prior_vis_ and math.exp(-0.5 * (((c["cx"] - u_pr_) / PRIOR_SIG_U) ** 2
                                                         + ((c["cy"] - v_pr_) / PRIOR_SIG_V) ** 2)) < 0.30:
                        continue
                    _pr = lambda q: 0 if str(q.get("kind", "")).startswith("clike") else (1 if q.get("kind") == "blob" else 2)
                    _dup_i = -1
                    for _ki, k_ in enumerate(_kept):
                        if abs(k_["cx"] - c["cx"]) < 2.5 and abs(k_["cy"] - c["cy"]) < 2.5 \
                                and 0.6 < (k_["area"] / max(c["area"], 1e-6)) < 1.6:
                            _dup_i = _ki
                            break
                    if _dup_i < 0:
                        _kept.append(c)
                    elif _pr(c) < _pr(_kept[_dup_i]):
                        _kept[_dup_i] = c          # keep the higher-priority kind (colour-likelihood > blob > bloblow)
                cs = _kept
                l._cands = cs  # type: ignore[attr-defined]
                l.cands_n.append(len(cs))
                preds[l.idx] = predict_px(l, t_sim)
                for ci, c in enumerate(cs):
                    crops.append(crop_resize(fr, c["cx"], c["cy"], c["half"]))
                    cols.append(color_signature(fr, c["cx"], c["cy"], c["sig_half"]))
                    row_of[(l.idx, ci)] = len(owners)
                    owners.append((l.idx, ci))
            M = len(crops)
            cb_best = cb_top3 = col_best = None
            sc20 = None
            if enc is not None and M > 0:
                with torch.no_grad():
                    e = torch.nn.functional.normalize(enc(to_tensor_batch(crops).to(device)), dim=1)   # [M, D]
                    ec = torch.tensor(np.stack(cols), device=device, dtype=torch.float32)              # [M, C]
                    cb = torch.einsum("md,ind->min", e, bank)                                           # [M, 20, K]
                    kk3 = min(3, cb.shape[2])
                    cb_s = torch.sort(cb, dim=2, descending=True).values
                    cb_best = cb_s[:, :, 0].cpu().numpy()                                               # [M, 20]
                    cb_top3 = cb_s[:, :, :kk3].mean(2).cpu().numpy()                                    # [M, 20]
                    col_best = torch.einsum("mc,inc->min", ec, colbank).max(2).values.cpu().numpy()     # [M, 20]
                    sc20 = 0.50 * cb_best + 0.25 * cb_top3 + 0.25 * col_best                            # [M, 20]
            det_now = sel_now = cls_now = cls_ok_now = 0
            dbg_lanes = []
            for l in lanes:
                i = l.idx
                vs = l.vis
                cs = l._cands  # type: ignore[attr-defined]
                cid = cam_ids[i]
                q = qa[i]
                gy = float(data.qpos[q["gimbal_yaw"]]); gp = float(data.qpos[q["gimbal_pitch"]])
                psi = float(data.qpos[q["base_yaw"]]); bp = float(data.qpos[q["base_pitch"]])
                up, vp = preds[i]
                u_pr, v_pr, yaw_pr, pitch_pr = priors[i]
                prior_ok = (u_pr == u_pr) and (v_pr == v_pr)
                have_cont = (up is not None) and (vs["lost"] <= LOST_HOLD_TICKS)
                have_pred = have_cont or prior_ok
                sigma = 14.0 + 10.0 * float(min(vs["lost"], 12))
                best_c = None
                best_ci = None
                best_row = None
                best_rec = None
                dbg_c = []
                proj_gt_d = None
                if dbg_on:
                    proj_gt_d = project_point(data.cam_xpos[cid], data.cam_xmat[cid], data.mocap_pos[mpid_t[i]], CAM_W, CAM_H, CAM_FOVY_DEG)
                for ci, c in enumerate(cs):
                    if sc20 is None or (i, ci) not in row_of:
                        continue
                    rj = row_of[(i, ci)]
                    c_b = float(cb_best[rj, i]); c_t3 = float(cb_top3[rj, i]); c_col = float(col_best[rj, i])
                    row_sc = sc20[rj]
                    own_sc = float(row_sc[i])
                    oth_sc = float(np.max(np.delete(row_sc, i)))
                    margin = own_sc - oth_sc
                    dpx = math.hypot(c["cx"] - up, c["cy"] - vp) if up is not None else None
                    gate_cont = math.exp(-0.5 * (dpx / sigma) ** 2) if have_cont else 0.0
                    if prior_ok:
                        gate_prior = math.exp(-0.5 * (((c["cx"] - u_pr) / PRIOR_SIG_U) ** 2
                                                      + ((c["cy"] - v_pr) / PRIOR_SIG_V) ** 2))
                    else:
                        gate_prior = 0.0
                    # prior x continuity: continuity can only CONDITION the prior (never override a bad prior) --
                    # a candidate that drifted away from the track-ahead prior loses its gate within 1-2 ticks
                    gate = gate_prior * (0.55 + 0.45 * gate_cont)
                    score = 0.25 * c_b + 0.10 * c_t3 + 0.40 * c_col + 0.10 * margin + PRIOR_W * gate
                    gp_need = GATE_PRIOR_LOCK if (vs["has"] and vs["lost"] == 0) else GATE_PRIOR_ACQ
                    ok_gate = (gate_prior >= gp_need) and ((not have_pred) or (gate >= GATE_MIN))
                    # appearance evidence: strong (encoder or colour-dominant) OR continuity (near the predicted
                    # pixel with moderate colour/shape agreement -- keeps a track alive when the encoder response
                    # dips for an instant, while a far-away blob can never be acquired on weak evidence)
                    appr_strong = (c_b >= COS_ACCEPT) or (c_col >= COL_ACCEPT and c_b >= COS_WEAK)
                    appr_near = have_pred and (gate >= GATE_NEAR) and (c_col >= COL_NEAR) and (c_b >= COS_NEAR)   # legality bar: colour>=0.80 and cos>=-0.05
                    # prior-exact: the legal prior waypoint sits right on the blob (gate_prior>=0.90); a target fused with a
                    # same-coloured neighbour can have its colour signature diluted, so accept diluted colour + weak shape
                    appr_prior = (gate_prior >= 0.90) and (c_col >= 0.60) and (c_b >= 0.10)
                    accept = ok_gate and (appr_strong or appr_near or appr_prior)
                    if dbg_on and proj_gt_d is not None:
                        dbg_c.append({"cx": round(c["cx"], 1), "cy": round(c["cy"], 1), "bw": c["bw"], "bh": c["bh"], "area": c["area"],
                                      "kind": c.get("kind", "blob"), "half": round(float(c["half"]), 1),
                                      "cos_best": round(c_b, 3), "cos_top3": round(c_t3, 3), "col": round(c_col, 3),
                                      "own_sc": round(own_sc, 3), "other_sc": round(oth_sc, 3), "margin": round(margin, 3),
                                      "gate": round(gate, 3), "gate_prior": round(gate_prior, 3), "gate_cont": round(gate_cont, 3),
                                      "score": round(score, 3),
                                      "d_gt": round(math.hypot(c["cx"] - proj_gt_d[0], c["cy"] - proj_gt_d[1]), 1)})
                    if accept and (best_rec is None or score > best_rec["score"]):
                        best_c, best_ci, best_row = c, ci, rj
                        best_rec = {"ci": ci, "row": rj, "cos_best": c_b, "cos_top3": c_t3, "col": c_col,
                                    "own_sc": own_sc, "margin": margin, "gate": gate, "gate_prior": gate_prior,
                                    "gate_cont": gate_cont, "score": score}
                commit_ok = False
                if best_c is not None:
                    det_now += 1
                    detected_ticks += 1
                    c = best_c
                    g_pr = best_rec["gate_prior"]
                    off_prior = bool(prior_ok) and ((abs(c["cx"] - u_pr) > 0.5 * CAM_W) or (abs(c["cy"] - v_pr) > 0.5 * CAM_H))
                    weak_far = (g_pr < 0.40) and ((best_rec["cos_best"] < 0.25) or (best_rec["col"] < 0.85))
                    legit = not (off_prior or weak_far)
                    locked_now = bool(vs["has"]) and (vs["lost"] == 0)
                    if locked_now and legit:
                        commit_ok = True
                        vs["pend"] = None
                        vs["bad"] = 0
                    else:
                        # (re)acquisition: TWO consecutive percept ticks must pick the same nearby blob
                        pd = vs.get("pend")
                        if (pd is not None and math.hypot(c["cx"] - pd["cx"], c["cy"] - pd["cy"]) <= PEND_RADIUS
                                and ((best_rec["cos_best"] >= 0.30) or (best_rec["col"] >= 0.90))):
                            commit_ok = True
                            vs["pend"] = None
                            vs["bad"] = 0
                        else:
                            vs["pend"] = {"cx": c["cx"], "cy": c["cy"]}
                            if locked_now:
                                vs["bad"] = int(vs.get("bad", 0)) + 1
                                if vs["bad"] >= 2:
                                    # two illegal fixations in a row while locked -> drop the lock, re-acquire
                                    vs.update(has=False, obs=None, lost=LOST_HOLD_TICKS + 1, pend=None, bad=0, search_t=0.0)
                    if not commit_ok:
                        vs["lost"] = min(vs["lost"] + 1, 999)
                if best_c is not None and commit_ok:
                        du = c["cx"] - CAM_W / 2.0
                        dv = c["cy"] - CAM_H / 2.0
                        # visual error -> absolute gimbal joint that would center this candidate (pitch joint + = down)
                        yaw_g_new = gy - math.atan(du / FX)
                        pitch_g_new = gp + math.atan(dv / FY)
                        if vs["has"] and vs["obs"] is not None and (t_sim - vs["t"]) > 1e-6 and vs["lost"] <= LOST_HOLD_TICKS:
                            dtm = min(t_sim - vs["t"], 0.4)
                            o_ = vs["obs"]
                            # alpha-beta filter on the gimbal-centered target angles (robot-base frame).  Proprioceptive
                            # base-rotation compensation is applied to the prediction (not to the rate); the per-fixation
                            # correction is clamped to +-8 deg so one wrong candidate cannot throw the gimbal.
                            yaw_pred = vs["yaw_g"] - (psi - o_["psi"]) + vs["vyaw"] * dtm
                            pitch_pred = vs["pitch_g"] - (bp - o_["bp"]) + vs["vpitch"] * dtm
                            r_y = clamp(yaw_g_new - yaw_pred, -MAX_FIX_STEP, MAX_FIX_STEP)
                            r_p = clamp(pitch_g_new - pitch_pred, -MAX_FIX_STEP, MAX_FIX_STEP)
                            vs["yaw_g"] = yaw_pred + AB_ALPHA * r_y
                            vs["pitch_g"] = pitch_pred + AB_ALPHA * r_p
                            vs["vyaw"] = clamp(vs["vyaw"] + (AB_BETA / max(dtm, 0.05)) * r_y, -RATE_CLAMP, RATE_CLAMP)
                            vs["vpitch"] = clamp(vs["vpitch"] + (AB_BETA / max(dtm, 0.05)) * r_p, -RATE_CLAMP, RATE_CLAMP)
                        else:
                            vs.update(yaw_g=yaw_g_new, pitch_g=pitch_g_new, vyaw=0.0, vpitch=0.0)
                        vs.update(has=True, t=t_sim, lost=0, search_t=0.0, u=c["cx"], v=c["cy"],
                                  obs={"t": t_sim, "u": c["cx"], "v": c["cy"], "gy": gy, "gp": gp, "psi": psi, "bp": bp})
                        l.own_cos.append(best_rec["cos_best"])
                        # ---- evaluation only: is the selected candidate the true target? ----
                        proj_gt = project_point(data.cam_xpos[cid], data.cam_xmat[cid], data.mocap_pos[mpid_t[i]], CAM_W, CAM_H, CAM_FOVY_DEG)
                        ok = False
                        if proj_gt is not None:
                            u_g, v_g, d_g = proj_gt
                            gt_pr = (l.spec.r / max(d_g, 0.1)) / TY * (CAM_H / 2.0)
                            tol = max(7.0, 1.3 * gt_pr)
                            if 0 <= u_g < CAM_W and 0 <= v_g < CAM_H:
                                e_px = math.hypot(c["cx"] - u_g, c["cy"] - v_g)
                                l.centroid_err.append(e_px)
                                ok = e_px <= tol
                        l.sel_n += 1
                        if ok:
                            sel_now += 1
                            selected_target_ticks += 1
                            l.sel_ok += 1
                        # ---- 20-way identification of the selected crop (bank + colour signature over all 20 lanes) ----
                        row_score = sc20[best_row]
                        pred = int(np.argmax(row_score))
                        cls_n += 1
                        l.queries += 1
                        cls_now += 1
                        if pred == i:
                            cls_ok += 1
                            cls_ok_now += 1
                            l.correct += 1
                        l.q_records.append((kk, pred, int(pred == i)))
                        l.cos_true.append(float(cb_best[best_row, i]))
                        other = np.delete(row_score, i)
                        l.cos_best_other.append(float(other.max()))
                        if dbg_on:
                            dbg_lanes.append({"idx": i, "shape": l.spec.shape, "texture": l.spec.texture, "r": l.spec.r,
                                              "color1": [round(v_, 3) for v_ in l.spec.color1], "color2": [round(v_, 3) for v_ in l.spec.color2],
                                              "gt_px": [round(v_, 1) for v_ in proj_gt_d] if proj_gt_d else None,
                                              "pred": [round(up, 1), round(vp, 1)] if up is not None else None,
                                              "lost_before": int(vs["lost"]) if False else None, "have_pred": bool(have_pred),
                                              "chosen": best_rec["ci"], "chosen_is_gt": bool(ok), "rec": {k_: round(v_, 3) for k_, v_ in best_rec.items()},
                                              "cands": dbg_c})
                        if l.idx == 0 and not args.no_screens and (kk >= est_steps // 2) and not vis_montage_done:
                            im = Image.fromarray(frames[0]).resize((CAM_W * 2, CAM_H * 2), Image.NEAREST)
                            from PIL import ImageDraw
                            dr = ImageDraw.Draw(im)
                            x0b, y0b, x1b, y1b = c["bbox"]
                            dr.rectangle([x0b * 2 - 2, y0b * 2 - 2, x1b * 2 + 2, y1b * 2 + 2], outline=(255, 60, 60), width=2)
                            im.save(out / "vision_lane00_selected_candidate_mid.png")
                else:
                    if best_c is None:
                        vs["lost"] = min(vs["lost"] + 1, 999)
                    if dbg_on:
                        dbg_lanes.append({"idx": i, "shape": l.spec.shape, "texture": l.spec.texture, "r": l.spec.r,
                                          "color1": [round(v_, 3) for v_ in l.spec.color1], "color2": [round(v_, 3) for v_ in l.spec.color2],
                                          "gt_px": [round(v_, 1) for v_ in proj_gt_d] if proj_gt_d else None,
                                          "pred": [round(up, 1), round(vp, 1)] if up is not None else None,
                                          "have_pred": bool(have_pred),
                                          "chosen": None, "chosen_is_gt": False, "rec": None, "cands": dbg_c})
            if crops and not args.no_screens and (kk >= est_steps // 2) and not vis_montage_done:
                vis_montage_done = True
                g = np.zeros((4 * CAM_H, 5 * CAM_W, 3), dtype=np.uint8)
                for l in lanes:
                    g[(l.idx // 5) * CAM_H:(l.idx // 5 + 1) * CAM_H, (l.idx % 5) * CAM_W:(l.idx % 5 + 1) * CAM_W] = frames[l.idx]
                Image.fromarray(g).save(out / "onboard_frames_mid_all_lanes.png")
            if dbg_on:
                tick_recs.append({"tick": percept_ticks, "k": kk, "t": round(t_sim, 3), "lanes": dbg_lanes})
            if percept_ticks in save_tick_set:
                for l in lanes:
                    Image.fromarray(frames[l.idx]).save(out / f"dbg_tick{percept_ticks:04d}_lane{l.idx:02d}.png")
            if args.debug_ticks > 0 and percept_ticks <= args.debug_ticks:
                (out / "debug_ticks.json").write_text(json.dumps(tick_recs), encoding="utf-8")
            if args.debug_tick0 and kk == 0:
                (out / "debug_tick0.json").write_text(json.dumps({"lanes": dbg_lanes}, indent=1), encoding="utf-8")
                for l in lanes:
                    Image.fromarray(frames[l.idx]).save(out / f"debug_tick0_lane{l.idx:02d}.png")
                    rr = [j for j, (li_, _) in enumerate(owners) if li_ == l.idx]
                    if rr:
                        Image.fromarray(np.concatenate([crops[j] for j in rr], axis=1)).save(out / f"debug_tick0_crops_lane{l.idx:02d}.png")
                n_ok = sum(1 for d in dbg_lanes if d["chosen_is_gt"])
                log(f"DEBUG tick0: detected={det_now}/20 selected_is_target={n_ok} cls20_correct={cls_ok_now} -> debug_tick0.json")
            q_trace.append({"step": kk, "lanes_with_any": len({li for li, _ in owners}), "detected": det_now,
                            "selected_is_target": sel_now, "cls_queries": cls_now, "cls_correct": cls_ok_now})

        while True:
            t_sim = k * dt
            set_targets(t_sim)
            set_distractors(t_sim)
            # ---- control (chassis: loop pure-pursuit; gimbal: vision-driven estimate only) ----
            for l in lanes:
                i = l.idx
                q = qa[i]
                x = float(data.qpos[q["base_x"]]); y = float(data.qpos[q["base_y"]]); psi = float(data.qpos[q["base_yaw"]])
                ts = terr.eval(x, y)
                s_mod, delta = track.project(x, y)
                s_unw = s_mod + round((l.s_unw - s_mod) / track.P) * track.P
                l.s_unw = s_unw
                Ld = 0.38 + 0.45 * cfg.v_nom
                wx, wy, _, _ = track.point(s_mod + Ld)
                ex, ey = wx - x, wy - y
                dwp = math.hypot(ex, ey) + 1e-9
                dx_b = math.cos(psi) * ex + math.sin(psi) * ey
                dy_b = -math.sin(psi) * ex + math.cos(psi) * ey
                alpha = math.atan2(dy_b, dx_b)
                wz = cl(2.2 * alpha, -1.5, 1.5)
                slope_fwd = ts.slope_x * math.cos(psi) + ts.slope_y * math.sin(psi)
                v = cfg.v_nom * ts.speed * (1.0 - cl(slope_fwd, 0.0, 0.6) * 0.8) * max(0.35, 1.0 - 0.45 * abs(alpha))
                vxw = v * ex / dwp
                vyw = v * ey / dwp
                # S6-v2: track the two-exit start lane and analytic alternating slalom reference laterally while
                # keeping the body aligned to the loop tangent (Mecanum-style crabbing -> stable camera).
                dref = lane_delta_ref(cfg, track, s_mod, l)
                if dref is not None:
                    df = lane_delta_ref(cfg, track, s_mod + 0.05, l)
                    db = lane_delta_ref(cfg, track, s_mod - 0.05, l)
                    df = dref if df is None else df
                    db = dref if db is None else db
                    dd_ds = (df - db) / 0.10
                    v_fwd = min(v, 0.34, 0.28 / max(0.55, abs(dd_ds)))
                    v_lat = cl(dd_ds * v_fwd + 4.0 * (dref - delta), -0.40, 0.40)
                    _, _, hx_s, hy_s = track.point(s_mod)
                    vxw = hx_s * v_fwd - hy_s * v_lat
                    vyw = hy_s * v_fwd + hx_s * v_lat
                if ts.ice:
                    wz *= 0.55
                if ts.rough_A > 0.0:
                    sig = 0.40 * ts.rough_A
                    vxw += float(np.random.default_rng(l.idx * 100000 + k).normal(0.0, sig))
                    vyw += float(np.random.default_rng(l.idx * 100000 + k + 7).normal(0.0, sig))
                    wz += float(np.random.default_rng(l.idx * 100000 + k + 13).normal(0.0, 0.6 * sig))
                parked = two_exit and (t_sim < l.launch_time - 1e-9)
                if parked:
                    vxw = 0.0
                    vyw = 0.0
                    wz = 0.0
                data.ctrl[ca[i]["bx"]] = cl(vxw, -0.36, 0.50)
                data.ctrl[ca[i]["by"]] = cl(vyw, -0.40, 0.40)
                data.ctrl[ca[i]["byaw"]] = wz
                data.qvel[qv[i]["base_z"]] = 0.0
                data.qvel[qv[i]["base_pitch"]] = 0.0
                data.qvel[qv[i]["base_roll"]] = 0.0
                # ---- gimbal: LIMITED PROPORTIONAL VISUAL SERVO driven by the learned-appearance estimate (l.vis) ----
                vs = l.vis
                psi_b = float(data.qpos[q["base_yaw"]]); bp_b = float(data.qpos[q["base_pitch"]])
                if vs["has"] and vs["lost"] <= LOST_HOLD_TICKS and vs["obs"] is not None:
                    dtm = t_sim - vs["t"]
                    # target gimbal joint in the robot-base frame: learned estimate + base-rotation compensation
                    # (proprioception only) + drift rate predicted from successive visual fixations
                    yaw_tgt = vs["yaw_g"] - (psi_b - vs["obs"]["psi"]) + PRED_GAIN * clamp(vs["vyaw"], -RATE_CLAMP, RATE_CLAMP) * dtm
                    pitch_tgt = vs["pitch_g"] - (bp_b - vs["obs"]["bp"]) + PRED_GAIN * clamp(vs["vpitch"], -RATE_CLAMP, RATE_CLAMP) * dtm
                else:
                    # WIDE search around the last visually seen target direction (yaw_g / pitch_g); if nothing is
                    # found for a while, widen further and sweep the full pitch range as well.
                    vs["search_t"] += dt
                    # PRIOR-DRIVEN search: sweep around the prior waypoint expressed in gimbal joints -> the search
                    # centre follows the lane ahead through corners (no stale last-seen yaw, no GT)
                    try:
                        _, _, yaw_pr, pitch_pr = prior_info(l)
                    except Exception:
                        yaw_pr = vs["yaw_g"] if vs["has"] else 0.0
                        pitch_pr = vs["pitch_g"] if vs["has"] else 0.05
                    if vs["lost"] <= LOST_HOLD_TICKS + 10:
                        yaw_tgt = yaw_pr + 0.45 * math.sin(1.6 * vs["search_t"])
                        pitch_tgt = pitch_pr + 0.18 * math.sin(1.3 * vs["search_t"])
                    else:
                        yaw_tgt = yaw_pr + 0.80 * math.sin(1.1 * vs["search_t"])
                        pitch_tgt = pitch_pr + 0.26 * math.sin(1.4 * vs["search_t"])
                yaw_tgt = cl(yaw_tgt, -GIMBAL_YAW_LIMIT, GIMBAL_YAW_LIMIT)
                pitch_tgt = cl(pitch_tgt, GIMBAL_PITCH_LIMIT[0], GIMBAL_PITCH_LIMIT[1])
                gyaw_now = float(data.qpos[q["gimbal_yaw"]])
                gpitch_now = float(data.qpos[q["gimbal_pitch"]])
                # proportional visual servo (rate-limited) + lead compensation for the soft inner position servo
                yaw_lead = cl(yaw_tgt + SERVO_LEAD * cl(yaw_tgt - gyaw_now, -0.5, 0.5), -GIMBAL_YAW_LIMIT, GIMBAL_YAW_LIMIT)
                pitch_lead = cl(pitch_tgt + SERVO_LEAD * cl(pitch_tgt - gpitch_now, -0.5, 0.5),
                                GIMBAL_PITCH_LIMIT[0], GIMBAL_PITCH_LIMIT[1])
                l.gyaw_cmd += cl(SERVO_GAIN * (yaw_lead - l.gyaw_cmd), -SERVO_STEP, SERVO_STEP)
                l.gpitch_cmd += cl(SERVO_GAIN * (pitch_lead - l.gpitch_cmd), -0.7 * SERVO_STEP, 0.7 * SERVO_STEP)
                l.gyaw_cmd = cl(l.gyaw_cmd, -GIMBAL_YAW_LIMIT, GIMBAL_YAW_LIMIT)
                l.gpitch_cmd = cl(l.gpitch_cmd, GIMBAL_PITCH_LIMIT[0], GIMBAL_PITCH_LIMIT[1])
                data.ctrl[ca[i]["gyaw"]] = l.gyaw_cmd
                data.ctrl[ca[i]["gpitch"]] = l.gpitch_cmd
                l.last_cmd = {"v": v, "wz": wz, "ts": ts}

            # ---- physics ----
            for _ in range(DECIMATION):
                mujoco.mj_step(model, data)

            # ---- post-step: terrain carrier (z / pitch / roll / collide / ice drift) ----
            for l in lanes:
                i = l.idx
                q = qa[i]; vq = qv[i]
                x = float(data.qpos[q["base_x"]]); y = float(data.qpos[q["base_y"]]); psi = float(data.qpos[q["base_yaw"]])
                x2, y2, wall, pil = terr.collide(x, y)
                if wall:
                    l.wall_hits += 1
                if pil:
                    l.pillar_hits += 1
                    if k - l.pillar_event_last_step >= PILLAR_EVENT_COOLDOWN_STEPS:
                        l.pillar_events += 1
                        l.pillar_event_last_step = k
                        if getattr(terr, "last_pillar_key", None) is not None:
                            _side, _seg, _pi = terr.last_pillar_key
                            _key = f"{_side}:{_seg}:{_pi}"
                            l.pillar_events_by_key[_key] = l.pillar_events_by_key.get(_key, 0) + 1
                if wall or pil:
                    data.qpos[q["base_x"]] = x2; data.qpos[q["base_y"]] = y2
                    data.qvel[vq["base_x"]] = 0.0; data.qvel[vq["base_y"]] = 0.0
                    x, y = x2, y2
                ts = terr.eval(x, y)
                if ts.ice:
                    l.ice_steps += 1
                    wr = np.random.default_rng(l.idx * 777 + k)
                    drift = -l.last_cmd["wz"] * l.last_cmd["v"] * 0.55 * dt
                    drift += float(wr.normal(0.0, 0.012))
                    x += -math.sin(psi) * drift; y += math.cos(psi) * drift
                    data.qpos[q["base_x"]] = x; data.qpos[q["base_y"]] = y
                zt = ts.height
                l.z_cmd += cl(zt - l.z_cmd, -0.032, 0.032)
                slope_fwd = ts.slope_x * math.cos(psi) + ts.slope_y * math.sin(psi)
                slope_lat = -math.sin(psi) * ts.slope_x + math.cos(psi) * ts.slope_y
                l.pitch_cmd += cl(-math.atan(slope_fwd) - l.pitch_cmd, -0.12, 0.12)
                l.roll_cmd += cl(math.atan(slope_lat) - l.roll_cmd, -0.10, 0.10)
                data.qpos[q["base_z"]] = l.z_cmd
                data.qpos[q["base_pitch"]] = l.pitch_cmd
                data.qpos[q["base_roll"]] = l.roll_cmd
                data.qvel[vq["base_z"]] = 0.0; data.qvel[vq["base_pitch"]] = 0.0; data.qvel[vq["base_roll"]] = 0.0
                kind = ts.kind if ts.on_track else "off_track"
                if ts.on_track and ts.kind in ("ramp", "stairs", "rough", "ice", "narrow", "pillars", "platform"):
                    terrain_classes.add(ts.kind)
                l.terr_steps[kind] = l.terr_steps.get(kind, 0) + 1
                if kind != l.prev_kind:
                    if l.prev_kind not in ("flat", "off_track"):
                        l.terr_passes[l.prev_kind] = l.terr_passes.get(l.prev_kind, 0) + 1
                    l.prev_kind = kind
                if kind == "ramp" and slope_fwd > 0.04:
                    l.ramp_climb_steps += 1
                if not ts.on_track:
                    l.off_track += 1
                s_mod, delta = track.project(x, y)
                l.max_abs_delta = max(l.max_abs_delta, abs(delta))
                if l.prev_xy is not None:
                    l.mileage += math.hypot(x - l.prev_xy[0], y - l.prev_xy[1])
                l.prev_xy = (x, y)
                l.laps = l.s_unw / track.P
                l.xs.append(x); l.ys.append(y); l.ss.append(l.s_unw)

            mujoco.mj_forward(model, data)

            # ---- evaluation metrics (ground truth target pose, NOT used for control) ----
            for l in lanes:
                i = l.idx
                cid = cam_ids[i]
                cpos = data.cam_xpos[cid]; cmat = data.cam_xmat[cid].reshape(3, 3)
                fwd = -cmat[:, 2]
                tpos = data.mocap_pos[mpid_t[i]]
                tv = tpos - cpos
                dist = float(np.linalg.norm(tv))
                tvu = tv / max(dist, 1e-9)
                comp = math.degrees(math.acos(clamp(float(np.dot(fwd, tvu)), -1.0, 1.0)))
                fh = fwd[:2] / max(float(np.linalg.norm(fwd[:2])), 1e-9)
                th = tv[:2] / max(float(np.linalg.norm(tv[:2])), 1e-9)
                yaw_err = math.degrees(math.atan2(fh[0] * th[1] - fh[1] * th[0], float(np.dot(fh, th))))
                el_t = math.degrees(math.asin(clamp(float(tvu[2]), -1.0, 1.0)))
                el_f = math.degrees(math.asin(clamp(float(fwd[2]), -1.0, 1.0)))
                pitch_err = el_t - el_f
                proj = project_point(cpos, cmat, tpos, CAM_W, CAM_H, CAM_FOVY_DEG)
                in_view = proj is not None and 0.0 <= proj[0] < CAM_W and 0.0 <= proj[1] < CAM_H and proj[2] > 0.2
                l.err_comp.append(comp); l.err_yaw.append(yaw_err); l.err_pitch.append(pitch_err)
                l.in_view.append(in_view); l.locked.append(bool(comp < 5.0 and in_view)); l.tdist.append(dist)
                # debug traces only (never read by the controller)
                qq = qa[i]
                gy_s = float(data.qpos[qq["gimbal_yaw"]]); psi_s = float(data.qpos[qq["base_yaw"]])
                tbx = math.cos(psi_s) * tv[0] + math.sin(psi_s) * tv[1]
                tby = -math.sin(psi_s) * tv[0] + math.cos(psi_s) * tv[1]
                l.d_gy.append(gy_s); l.d_gp.append(float(data.qpos[qq["gimbal_pitch"]])); l.d_psi.append(psi_s)
                l.d_tb.append(math.atan2(tby, tbx)); l.d_cmd.append(l.gyaw_cmd); l.d_lost.append(l.vis["lost"])
                _tk = t_sim - l.vis["t"]
                l.d_est.append((l.vis["yaw_g"] - (psi_s - l.vis["obs"]["psi"]) + PRED_GAIN * l.vis["vyaw"] * max(0.0, _tk))
                               if (l.vis["obs"] is not None and l.vis["lost"] <= LOST_HOLD_TICKS) else float("nan"))

            # ---- onboard-camera perception tick (appearance-driven detection + classification) ----
            if enc is not None and (k % args.percept_every == 0):
                perceive(k, t_sim)

            # ---- stage screenshots ----
            if k == 10 and not args.no_screens:
                viewer.sync(); time.sleep(0.15); viewer.sync()
                shoot("win", "stage1_start.png"); screens["start"] = str(out / "stage1_start.png")
            if (not mid_done) and k >= est_steps // 2 and not args.no_screens:
                mid_done = True
                viewer.sync(); time.sleep(0.1); viewer.sync()
                shoot("win", "stage2_mid.png"); screens["mid"] = str(out / "stage2_mid.png")
                shoot("desk", "stage2_mid_desktop.png"); screens["mid_desktop"] = str(out / "stage2_mid_desktop.png")
                set_cam(CLOSE); viewer.sync(); time.sleep(0.15); viewer.sync()
                shoot("win", "stage2_mid_closeup_lane0.png"); screens["mid_closeup"] = str(out / "stage2_mid_closeup_lane0.png")
                set_cam(WIDE); viewer.sync(); viewer.sync()

            # ---- pacing / viewer sync ----
            viewer.sync()
            lag = (k + 1) * dt / args.rate - (time.time() - loop_t0)
            if lag > 0:
                time.sleep(min(lag, 0.05))
                if lag > 0.05:
                    time.sleep(lag - 0.05)

            if k % 200 == 0:
                mc = float(np.mean([np.mean(l.err_comp[-100:]) for l in lanes]))
                ml = min(l.laps for l in lanes)
                acc = cls_ok / max(1, cls_n)
                sel = selected_target_ticks / max(1, detected_ticks)
                log(f"step {k}/{max_steps} t={t_sim:.1f}s laps(min)={ml:.2f}/{cfg.laps} comp_err(last100)={mc:.2f}deg "
                    f"vis: det={detected_ticks}/{percept_ticks * N_ENVS} sel_acc={sel:.3f} cls20_acc={acc:.3f} ({cls_n}q) wall={time.time() - loop_t0:.1f}s")

            min_laps = min(l.laps for l in lanes)
            if (min_laps >= cfg.laps or k >= max_steps - 1) and not end_done:
                end_done = True
                if not args.no_screens:
                    viewer.sync(); time.sleep(0.15); viewer.sync()
                    shoot("win", "stage3_end.png"); screens["end"] = str(out / "stage3_end.png")
                    set_cam(CLOSE); viewer.sync(); time.sleep(0.15); viewer.sync()
                    shoot("win", "stage3_end_closeup_lane0.png"); screens["end_closeup"] = str(out / "stage3_end_closeup_lane0.png")
                    set_cam(WIDE); viewer.sync()
                log(f"STOP at step {k}: min_laps={min_laps:.3f} ({'laps reached' if min_laps >= cfg.laps else 'max_steps'})")
                break
            k += 1

        control_steps = k + 1
        wall_time = time.time() - t_start
        sim_time = control_steps * dt
        renderer.close()

    # ── aggregate metrics ───────────────────────────────────────────────────
    per_lane = []
    for l in lanes:
        ec = np.array(l.err_comp); ey = np.array(l.err_yaw); ep = np.array(l.err_pitch)
        per_lane.append({
            "idx": l.idx, "slot": [round(l.slot[0], 3), round(l.slot[1], 3)],
            "launch_time_s": round(l.launch_time, 2),
            "exit_side": ("left" if l.exit_delta > 0 else ("right" if l.exit_delta < 0 else "centre")),
            "target": l.spec.describe(), "motion_pattern": l.pattern, "target_motion": {k_: round(v_, 3) for k_, v_ in l.mpar.items()},
            "distractors": [{"mode": d["mode"], **d["spec"].describe()} for d in l.drt],
            "mileage_m": round(l.mileage, 2), "laps": round(l.laps, 3), "time_s": round(sim_time, 2),
            "comp_err_mean_deg": round(float(ec.mean()), 3), "comp_err_p95_deg": round(pct(ec, 95), 3),
            "comp_err_max_deg": round(float(ec.max()), 3), "comp_err_median_deg": round(float(np.median(ec)), 3),
            "yaw_err_mean_deg": round(float(ey.mean()), 3), "yaw_err_abs_p95_deg": round(pct(np.abs(ey), 95), 3),
            "pitch_err_mean_deg": round(float(ep.mean()), 3), "pitch_err_abs_mean_deg": round(float(np.abs(ep).mean()), 3),
            "lock_rate": round(float(np.mean(l.locked)), 4), "in_view_rate": round(float(np.mean(l.in_view)), 4),
            "target_dist_mean_m": round(float(np.mean(l.tdist)), 3), "target_dist_min_m": round(float(np.min(l.tdist)), 3),
            "target_dist_max_m": round(float(np.max(l.tdist)), 3),
            "terrain_steps": l.terr_steps, "terrain_passes": l.terr_passes,
            "ramp_climb_steps": l.ramp_climb_steps, "ice_steps": l.ice_steps,
            "wall_hits": l.wall_hits, "pillar_hits": l.pillar_hits, "pillar_events": l.pillar_events,
            "pillar_events_by_key": l.pillar_events_by_key, "off_track_steps": l.off_track,
            "max_abs_lateral_dev_m": round(l.max_abs_delta, 3),
            "vision": {"candidates_total": int(sum(l.cands_n)), "cands_per_tick_mean": round(float(np.mean(l.cands_n)) if l.cands_n else 0.0, 2),
                       "selected": l.sel_n, "selected_is_target": l.sel_ok,
                       "selection_acc": round(l.sel_ok / l.sel_n, 4) if l.sel_n else None,
                       "own_cos_mean": round(float(np.mean(l.own_cos)), 4) if l.own_cos else None,
                       "centroid_err_px_mean": round(float(np.mean(l.centroid_err)), 2) if l.centroid_err else None},
            "cls20_queries": l.queries, "cls20_correct": l.correct,
            "cls20_acc": round(l.correct / l.queries, 4) if l.queries else None,
            "cls20_cos_true_mean": round(float(np.mean(l.cos_true)), 4) if l.cos_true else None,
            "cls20_cos_best_other_mean": round(float(np.mean(l.cos_best_other)), 4) if l.cos_best_other else None,
        })
    all_comp = np.concatenate([np.array(l.err_comp) for l in lanes])
    all_locked = np.concatenate([np.array(l.locked) for l in lanes])
    all_inview = np.concatenate([np.array(l.in_view) for l in lanes])
    all_yaw = np.abs(np.concatenate([np.array(l.err_yaw) for l in lanes]))
    all_pitch = np.abs(np.concatenate([np.array(l.err_pitch) for l in lanes]))
    lane_means = [p["comp_err_mean_deg"] for p in per_lane]
    tq = sum(l.queries for l in lanes); tc = sum(l.correct for l in lanes)
    terr_passes, terr_steps_total = {}, {}
    for l in lanes:
        for kk, vv in l.terr_passes.items():
            terr_passes[kk] = terr_passes.get(kk, 0) + vv
        for kk, vv in l.terr_steps.items():
            terr_steps_total[kk] = terr_steps_total.get(kk, 0) + vv
    per_shape = {}
    for l in lanes:
        a = per_shape.setdefault(l.spec.shape, {"queries": 0, "correct": 0})
        a["queries"] += l.queries; a["correct"] += l.correct
    for s, a in per_shape.items():
        a["acc"] = round(a["correct"] / a["queries"], 4) if a["queries"] else None
    shape_counts = {s: sum(1 for l in lanes if l.spec.shape == s) for s in SHAPES}
    tex_counts, pat_counts = {}, {}
    for l in lanes:
        tex_counts[l.spec.texture] = tex_counts.get(l.spec.texture, 0) + 1
        pat_counts[l.pattern] = pat_counts.get(l.pattern, 0) + 1
    own_coses = [c for l in lanes for c in l.own_cos]
    cerr = [c for l in lanes for c in l.centroid_err]
    agg = {
        "n_envs": N_ENVS,
        "two_exit_start": two_exit,
        "launch_stagger_s": round(launch_stagger_s, 3),
        "exit_delta_m": round(exit_delta_m, 3),
        "follower_objects_per_robot": 1,
        "follower_objects_total": N_ENVS,
        "distractors_total": sum(len(l.drt) for l in lanes),
        "mileage_total_m": round(sum(p["mileage_m"] for p in per_lane), 2),
        "mileage_mean_m": round(float(np.mean([p["mileage_m"] for p in per_lane])), 2),
        "mileage_min_m": round(float(np.min([p["mileage_m"] for p in per_lane])), 2),
        "mileage_max_m": round(float(np.max([p["mileage_m"] for p in per_lane])), 2),
        "laps_min": round(min(p["laps"] for p in per_lane), 3), "laps_mean": round(float(np.mean([p["laps"] for p in per_lane])), 3),
        "comp_err_mean_deg": round(float(all_comp.mean()), 3), "comp_err_median_deg": round(float(np.median(all_comp)), 3),
        "comp_err_p95_deg": round(pct(all_comp, 95), 3), "comp_err_max_deg": round(float(all_comp.max()), 3),
        "yaw_err_abs_mean_deg": round(float(all_yaw.mean()), 3), "yaw_err_abs_p95_deg": round(pct(all_yaw, 95), 3),
        "pitch_err_abs_mean_deg": round(float(all_pitch.mean()), 3), "pitch_err_abs_p95_deg": round(pct(all_pitch, 95), 3),
        "lock_rate_mean": round(float(all_locked.mean()), 4), "in_view_rate_mean": round(float(all_inview.mean()), 4),
        "lane_mean_comp_best": round(float(np.min(lane_means)), 3), "lane_mean_comp_worst": round(float(np.max(lane_means)), 3),
        "off_track_steps_total": sum(p["off_track_steps"] for p in per_lane),
        "wall_hits_total": sum(p["wall_hits"] for p in per_lane), "pillar_hits_total": sum(p["pillar_hits"] for p in per_lane),
        "pillar_events_total": sum(p["pillar_events"] for p in per_lane),
        "pillar_events_mean_per_lane": round(float(np.mean([p["pillar_events"] for p in per_lane])), 2),
        "pillar_events_cooldown_steps": PILLAR_EVENT_COOLDOWN_STEPS,
        "pillar_contacts_per_event": round(sum(p["pillar_hits"] for p in per_lane) / max(1, sum(p["pillar_events"] for p in per_lane)), 2),
        "terrain_classes_present": sorted(terrain_classes), "terrain_classes_count": len(terrain_classes),
        "terrain_steps_total": terr_steps_total, "terrain_passes_total": terr_passes,
        "sim_time_s": round(sim_time, 2), "control_steps": control_steps, "wall_time_s": round(wall_time, 1),
        "realtime_factor": round(sim_time / max(1e-6, wall_time), 3),
    }
    cls = {"queries_total": tq, "correct_total": tc, "top1_acc": round(tc / tq, 4) if tq else None,
           "chance_20way": 0.05, "per_shape": per_shape, "trace": q_trace}
    sel = {"percept_ticks": percept_ticks, "lane_ticks": percept_ticks * N_ENVS,
           "detected": detected_ticks, "detection_rate": round(detected_ticks / max(1, percept_ticks * N_ENVS), 4),
           "selected_is_target": selected_target_ticks,
           "selection_acc": round(selected_target_ticks / max(1, detected_ticks), 4),
           "own_cos_mean": round(float(np.mean(own_coses)), 4) if own_coses else None,
           "own_cos_p05": round(pct(own_coses, 5), 4) if own_coses else None,
           "centroid_err_px_mean": round(float(np.mean(cerr)), 2) if cerr else None,
           "cos_accept_threshold": COS_ACCEPT, "color_accept_threshold": COL_ACCEPT, "cos_weak_floor": COS_WEAK, "color_near": COL_NEAR, "cos_near": COS_NEAR, "gate_near": GATE_NEAR,
           "gate_min": GATE_MIN, "gate_prior_lock": GATE_PRIOR_LOCK, "gate_prior_acq": GATE_PRIOR_ACQ,
                   "gate_rule": "gate_prior*(0.55+0.45*gate_cont)", "prior_sig_px": [PRIOR_SIG_U, PRIOR_SIG_V], "prior_hover_m": PRIOR_HOVER,
                   "pending_radius_px": PEND_RADIUS, "colour_likelihood_split": True, "prior_driven_search": True, "gate_min": GATE_MIN, "servo_step_rad": SERVO_STEP, "servo_gain": SERVO_GAIN, "servo_lead": SERVO_LEAD, "pred_gain": PRED_GAIN, "alpha_beta": [AB_ALPHA, AB_BETA], "max_fix_step_deg": 8.0, "rate_clamp": RATE_CLAMP,
           "perception_interval_steps": args.percept_every,
           "prototype": proto_stats,
           "note": "control loop reads ONLY rendered onboard pixels + learned embedding bank/colour signature + proprioception; GT target pose used only for scoring these metrics"}
    report = {
        "scene": {"id": cfg.sid, "key": cfg.key, "title": cfg.title, "difficulty_note": cfg.difficulty_note,
                  "track": {"type": "stadium loop", "L": cfg.L, "R": cfg.R, "lane_width": cfg.width,
                            "perimeter_m": round(track.P, 3), "laps_target": cfg.laps, "v_nominal_mps": cfg.v_nom},
                  "terrain_segments": {side: [{"kind": s.kind, "u0": s.u0, "u1": s.u1, **s.params} for s in segs]
                                       for side, segs in cfg.segments.items()},
                  "n_envs": N_ENVS, "n_distractors_per_lane": cfg.n_distractors, "distractor_modes": cfg.distractor_modes,
                  "two_exit_start": two_exit, "launch_stagger_s": round(launch_stagger_s, 3),
                  "exit_delta_m": round(exit_delta_m, 3),
                  "robot_model": {"asset": "robomaster_s1_v4_cad.xml",
                                  "official_envelope_mm": [320, 240, 270],
                                  "cad_envelope_measured_mm": {"with_antenna": [337.3, 228.6, 341.5],
                                                               "body_top_excl_antenna_z": 268.0},
                                  "collision_half_width_m": round(float(getattr(cfg, "robot_half_w_m", ROBOT_HALF_W_M)), 3)},
                  "collision_model": {"pillar_contact_inflation_m": PILLAR_CONTACT_INFLATION_M,
                                      "robot_half_w_m": round(float(getattr(cfg, "robot_half_w_m", ROBOT_HALF_W_M)), 3),
                                      "pillar_contact_rule": "centre-distance < visual_radius + 0.165 m -> push-out + zero horizontal velocity",
                                      "pillar_events_cooldown_s": round(PILLAR_EVENT_COOLDOWN_STEPS * CONTROL_DT, 2)},
                  "grid": {"cols": 4, "rows": 5, "spacing": [round(sx, 3), round(sy, 3)]},
                  "seed": args.seed},
        "harness_notes": [
            "Independent scene-test harness (tools/robomaster/world_track); v4 XML / build script / task code untouched.",
            "20 S1 copies are text-derived from assets/robomaster/robomaster_s1_v4_cad.xml at runtime with prefixed names; 3 extra kinematic-carrier joints (base_z slide, base_pitch, base_roll) let the robot follow the terrain height field.",
            "v4 S1 has no wheel-ground contact physics: terrain is a kinematic carrier (analytic height field -> base_z/pitch/roll; slope/rough/ice/narrow-wall/pillar effects scale or disturb the commanded velocity and push the base out of collisions).",
            "One MuJoCo model = 20 lanes (4x5 grid) with 20 robots, 20 terrain copies, 20 targets, distractors, 20 onboard cameras; real desktop window via mujoco.viewer.launch_passive (UI hidden), free camera framing all 20 lanes.",
            "Chassis navigation: pure-pursuit along the loop centreline + slope/terrain speed scaling (map-based, analytic expert controller, NOT an RL policy).",
            "S6-v2: each lane starts with two exit gates at the bottom start straight; 20 robots alternate left/right exits and launch sequentially at launch_stagger_s intervals, then run simultaneously; each robot has exactly 1 follower object and 0 distractors; terrain uses smooth sine-arched gentle ramps (no stairs/platform).",
            "TARGET TRACKING IS APPEARANCE-DRIVEN (no GT): every perception tick each robot renders its onboard camera -> bright/saturated blob candidates -> 64x64 crops -> AppearanceEncoder -> cosine vs its OWN learned prototype -> picks best candidate -> pixel offset -> gimbal yaw/pitch estimate with constant-velocity prediction + 540 deg/s rate limit + +-250 deg / -20..+35 deg limits; lost target -> hold estimate then sweep search. GT pose only scores metrics.",
            "Appearance learning: contrastively trained CNN (InfoNCE, real MuJoCo renders of the target library) -> per-lane prototype from 12 enrollment onboard-camera frames -> 20-way top-1 identification of selected crops during tracking.",
            "Onboard camera: same mount as tasks constants (gimbal_pitch_link, 120 deg diag FOV 16:9, 10 deg down); offscreen render 256x144 for tracking (S1 hardware stream is 640x360).",
        ],
        "encoder": {"path": args.encoder if enc is not None else None, "meta": enc_meta, "train_report": enc_train},
        "targets": [dict(lane=l.idx, pattern=l.pattern, **l.spec.describe()) for l in lanes],
        "target_sampling": {"shape_counts": shape_counts, "texture_counts": tex_counts, "motion_pattern_counts": pat_counts,
                            "size_range_m": list(cfg.r_range)},
        "learning_phase": {"obs_frames_per_lane": N_obs, "cam_res": [CAM_W, CAM_H], "prototype_stats": proto_stats,
                           "evidence": ["learn_obs_lane00_frame.png", "learn_obs_lane00.png", "learn_obs_all_lanes.png"]},
        "appearance_selection": sel,
        "classification": cls,
        "per_lane": per_lane,
        "aggregate": agg,
        "screenshots": screens,
        "artifacts": {"world_xml": str(xml_path), "report": str(out / "report.json"), "series": str(out / "metrics_series.npz")},
    }
    if proto is not None:
        np.savez(out / "prototypes.npz", proto=proto.cpu().numpy(), shapes=np.array([l.spec.shape for l in lanes]))
    np.savez_compressed(out / "metrics_series.npz",
                        comp=np.array([l.err_comp for l in lanes], dtype=np.float32),
                        yaw=np.array([l.err_yaw for l in lanes], dtype=np.float32),
                        pitch=np.array([l.err_pitch for l in lanes], dtype=np.float32),
                        locked=np.array([l.locked for l in lanes], dtype=np.float32),
                        in_view=np.array([l.in_view for l in lanes], dtype=np.float32),
                        xs=np.array([l.xs for l in lanes], dtype=np.float32),
                        ys=np.array([l.ys for l in lanes], dtype=np.float32),
                        dbg_gy=np.array([l.d_gy for l in lanes], dtype=np.float32),
                        dbg_gp=np.array([l.d_gp for l in lanes], dtype=np.float32),
                        dbg_psi=np.array([l.d_psi for l in lanes], dtype=np.float32),
                        dbg_tb=np.array([l.d_tb for l in lanes], dtype=np.float32),
                        dbg_cmd=np.array([l.d_cmd for l in lanes], dtype=np.float32),
                        dbg_est=np.array([l.d_est for l in lanes], dtype=np.float32),
                        dbg_lost=np.array([l.d_lost for l in lanes], dtype=np.float32))
    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    log(f"AGG mileage mean={agg['mileage_mean_m']}m min={agg['mileage_min_m']}m total={agg['mileage_total_m']}m laps(min/mean)={agg['laps_min']}/{agg['laps_mean']}")
    log(f"AGG track err: comp mean={agg['comp_err_mean_deg']} p95={agg['comp_err_p95_deg']} max={agg['comp_err_max_deg']} |yaw|mean={agg['yaw_err_abs_mean_deg']} |pitch|mean={agg['pitch_err_abs_mean_deg']} "
        f"lock_rate={agg['lock_rate_mean']} in_view={agg['in_view_rate_mean']} worst_lane_mean={agg['lane_mean_comp_worst']}")
    log(f"AGG terrain classes={agg['terrain_classes_present']} passes={agg['terrain_passes_total']} wall_hits={agg['wall_hits_total']} pillar_hits={agg['pillar_hits_total']} pillar_events={agg['pillar_events_total']} off_track={agg['off_track_steps_total']}")
    log(f"AGG appearance: det_rate={sel['detection_rate']} selection_acc={sel['selection_acc']} own_cos_mean={sel['own_cos_mean']} | 20-way cls top1={cls['top1_acc']} on {tq} queries | per-shape={json.dumps(per_shape)}")
    log(f"DONE scene {cfg.sid} wall={wall_time:.1f}s sim={sim_time:.1f}s -> {out}")
    (out / "run_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")


if __name__ == "__main__":
    main()