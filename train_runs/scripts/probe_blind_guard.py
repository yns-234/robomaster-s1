"""Blind-guard probe: calibrate the appearance visibility score, then measure the guard.

Two modes, same protocol as the formal long runs (scenes 5/7, 8 envs, 300 steps, seed 2026,
motor+camera+visual+sensor DR, bg DR, real FOV override 80.6 deg, one real MuJoCo window):

  --mode calib   rollout WITHOUT the guard. Collects (visibility score, sim-truth visible)
                 pairs, picks the threshold that maximises F1, and reports AUC /
                 precision / recall. This run is also the same-session baseline.
  --mode guard   rollout WITH the guard at --thresh (default: the calibrated threshold).
                 Reports the same metrics plus guard statistics (search steps, servo steps,
                 re-acquisition episodes).

The visibility score is `max over a 6x2 crop grid of cos(encoder(crop), prototype)`, i.e.
only what a real car can provide (an RGB frame + the enrolment prototype). Truth is the
target centre projected into the camera frame (sim only, never used at run time).

    & .venv-sim/Scripts/python.exe train_runs/scripts/probe_blind_guard.py --mode calib
    & .venv-sim/Scripts/python.exe train_runs/scripts/probe_blind_guard.py --mode guard
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import eval_sweep_v2 as EV
from deploy.s1_hal.appearance_visibility import MultiScaleVisibility
from deploy.s1_hal.blind_guard import ActionScaling, BlindGuard, BlindGuardConfig
from phys_scenes_v2 import CAM_H, CAM_W

VARIANT_KEYS = ("legacy", "s8", "s16", "s24", "multi", "top3")
from wt_encoder import project_point

TRAIN_RUNS = Path(r"D:\robomaster project\train_runs")
DEFAULT_STUDENT = TRAIN_RUNS / "student_v9_latency" / "student_best.pt"
DEFAULT_ENCODER = (TRAIN_RUNS.parent / "exports" / "robomaster_world_track"
                   / "appearance_encoder" / "encoder.pt")


def truth_visible(ln) -> tuple[bool, tuple[float, float] | None]:
    """Sim-only ground truth: is the target centre inside the camera frame?"""
    cam_pos = ln.data.cam_xpos[ln.cam_id]
    cam_mat = ln.data.cam_xmat[ln.cam_id].reshape(3, 3)
    tgt = ln.data.mocap_pos[ln.tgt_mid]
    fovy = float(ln.model.cam_fovy[ln.cam_id])
    uv = project_point(cam_pos, cam_mat, tgt, CAM_W, CAM_H, fovy)
    if uv is None:
        return False, None
    u, v, _d = uv
    return bool(0.0 <= u <= CAM_W and 0.0 <= v <= CAM_H), (float(u), float(v))


def truth_labels(ln) -> dict:
    """Permissive and strict sim-only ground truth for the visibility score.

    in_frame : target centre projects inside the camera frame. This is the label the first
               calibration used, and it is permissive: a target hidden behind a wall or only
               a few pixels wide still counts as "visible".
    strict   : in frame, >= 6 px from every border, and range <= 6 m. Reported as a
               secondary diagnostic only; the guard threshold is still picked on in_frame.
    """
    vis_true, uv = truth_visible(ln)
    cam_pos = ln.data.cam_xpos[ln.cam_id]
    tgt = ln.data.mocap_pos[ln.tgt_mid]
    rng = float(np.linalg.norm(tgt - cam_pos))
    strict = False
    if vis_true and uv is not None:
        u, v = uv
        margin = 6.0
        strict = bool(margin <= u <= CAM_W - margin and margin <= v <= CAM_H - margin
                      and rng <= 6.0)
    return {"in_frame": bool(vis_true), "uv": uv, "strict": strict, "range_m": rng}


def guard_table(scores: np.ndarray, truth: np.ndarray, thrs) -> list[dict]:
    """Operating points for the GUARD decision, where the positive class is BLIND.

    A false alarm costs speed (SEARCH caps vx at 0.15 m/s and zeroes vy/wz); a miss means
    the car keeps driving at up to 0.50 m/s with the target out of frame.
    """
    blind = ~truth
    n_blind = int(blind.sum())
    n_vis = int((~blind).sum())
    rows = []
    for t in thrs:
        pred_blind = scores < t
        hit = int(np.sum(pred_blind & blind))
        fa = int(np.sum(pred_blind & ~blind))
        rows.append({
            "thr": round(float(t), 3),
            "blind_recall": round(hit / max(n_blind, 1), 4),
            "blind_precision": round(hit / max(hit + fa, 1), 4),
            "false_alarm_rate": round(fa / max(n_vis, 1), 4),
            "flagged_frac": round((hit + fa) / max(len(scores), 1), 4),
        })
    return rows


def pick_guard_point(scores: np.ndarray, truth: np.ndarray, far_budget: float = 0.20) -> dict:
    """Highest blind recall whose false-alarm rate stays inside the budget."""
    rows = guard_table(scores, truth, np.arange(0.05, 0.96, 0.01))
    ok = [r for r in rows if r["false_alarm_rate"] <= far_budget]
    if ok:
        return max(ok, key=lambda r: (r["blind_recall"], -r["false_alarm_rate"]))
    return min(rows, key=lambda r: r["false_alarm_rate"])


def f1_stats(scores: np.ndarray, truth: np.ndarray, thr: float) -> dict:
    pred = scores >= thr
    tp = int(np.sum(pred & truth))
    fp = int(np.sum(pred & ~truth))
    fn = int(np.sum(~pred & truth))
    tn = int(np.sum(~pred & ~truth))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {"thr": round(float(thr), 3), "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "accuracy": round((tp + tn) / max(len(scores), 1), 4)}


def auc(scores: np.ndarray, truth: np.ndarray) -> float:
    """Rank-based AUC (ties averaged)."""
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    pos = truth.astype(bool)
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def rollout(scene_id: int, args, dev, encoder, student, vis, guard_cfg=None,
            variant_scores: dict | None = None) -> dict:
    motor = EV.MotorConfig(enable=True)
    camera = EV.CameraConfig(enable=True)
    env = EV.SceneV2VecEnv(scene_id=scene_id, num_envs=args.num_envs, seed=args.seed,
                           render_camera=True, motor=motor, camera=camera)
    env = EV.V._attach(env, 1)
    vdr = EV.VisualDR(EV.VisualDRConfig(enable=True, bg_random=args.bg_dr), seed=args.seed + 7)
    sdrs = [EV.SensorDR(EV.SensorDRConfig(enable=True), seed=args.seed + 100 + i)
            for i in range(env.num_envs)]
    ep_params = [vdr.sample_episode() for _ in env.lanes]
    if args.bg_mode:
        for p in ep_params:
            p["bg_mode"] = args.bg_mode

    def render_ln(i: int) -> np.ndarray:
        return vdr.render(env.lanes[i], ep_params[i]) if vdr else env.lanes[i].render_rgb()

    def prop_ln(i: int) -> np.ndarray:
        p = env.lanes[i].proprio_obs()
        return sdrs[i].apply(p) if sdrs else p

    def resample(i: int) -> None:
        if vdr:
            ep_params[i] = vdr.sample_episode()
        if sdrs:
            sdrs[i].reset_episode()

    scores: list[float] = []
    truths: list[bool] = []
    strict: list[bool] = []
    servo_uv_err: list[float] = []
    t0 = time.time()
    try:
        _obs = env.reset()
        if vdr:
            for ln in env.lanes:
                EV._restore_lights(ln.model)
        protos = [EV.T._enroll_proto(ln, encoder, dev) for ln in env.lanes]
        for i in range(env.num_envs):
            resample(i)

        guards = ([BlindGuard(guard_cfg, ActionScaling()) for _ in range(env.num_envs)]
                  if guard_cfg is not None else None)
        prog = np.zeros(env.num_envs, dtype=np.float64)
        errs: list[list[float]] = [[] for _ in range(env.num_envs)]
        tips = 0
        wall_hits = 0
        mode_counts = {"track": 0, "search": 0}
        episodes: list[int] = []
        cur_ep = [0] * env.num_envs
        prev_mode = ["track"] * env.num_envs

        with torch.no_grad():
            for _ in range(args.steps):
                rgbs = [render_ln(i) for i in range(env.num_envs)]
                imgs = np.stack([r.transpose(2, 0, 1) for r in rgbs], axis=0)
                props = np.stack([prop_ln(i) for i in range(env.num_envs)], axis=0)
                p_arr = np.stack(protos, axis=0)
                s_act = student(
                    torch.from_numpy(imgs).to(dev, dtype=torch.float32) / 255.0,
                    torch.from_numpy(p_arr).to(dev),
                    torch.from_numpy(props).to(dev),
                ).cpu().numpy()
                acts = s_act.copy()
                for i, ln in enumerate(env.lanes):
                    sv = vis.score_all(rgbs[i], protos[i])
                    score = float(sv[args.variant])
                    best_uv = sv["uv_by_tag"].get(args.variant, sv["uv"])
                    lab = truth_labels(ln)
                    _uv = lab["uv"]
                    vis_true = lab["in_frame"]
                    scores.append(score)
                    truths.append(bool(vis_true))
                    strict.append(bool(lab["strict"]))
                    if variant_scores is not None:
                        for k in VARIANT_KEYS:
                            variant_scores[k].append(float(sv[k]))
                    if guards is not None:
                        gyaw = float(ln.data.qpos[ln.gyaw_qadr])
                        gpitch = float(ln.data.qpos[ln.gpitch_qadr])
                        acts[i], ginfo = guards[i].step(
                            s_act[i], score, best_uv=best_uv, img_wh=(CAM_W, CAM_H),
                            fovy_deg=float(ln.model.cam_fovy[ln.cam_id]),
                            gimbal_yaw_rad=gyaw, gimbal_pitch_rad=gpitch)
                        mode_counts[ginfo["mode"]] += 1
                        if ginfo["mode"] == "search":
                            cur_ep[i] += 1
                            if ginfo["servo"] and _uv is not None:
                                servo_uv_err.append(math.hypot(best_uv[0] - _uv[0],
                                                               best_uv[1] - _uv[1]))
                        if prev_mode[i] == "search" and ginfo["mode"] == "track":
                            episodes.append(cur_ep[i])
                            cur_ep[i] = 0
                        prev_mode[i] = ginfo["mode"]
                _obs, _rew, dones, infos = env.step(acts)
                for i, inf in enumerate(infos):
                    prog[i] = max(prog[i], inf["progress_m"])
                    errs[i].append(inf["comp_err_deg"])
                    if inf["hit_wall"]:
                        wall_hits += 1
                    if inf["tipped"]:
                        tips += 1
                    if dones[i]:
                        protos[i] = EV.T._enroll_proto(env.lanes[i], encoder, dev)
                        resample(i)
                        if guards is not None:
                            guards[i].reset()
                            cur_ep[i] = 0
                            prev_mode[i] = "track"

        all_errs = np.concatenate([np.array(e) for e in errs])
        lane_means = np.array([np.mean(e) for e in errs])
        metrics = {
            "scene_id": scene_id,
            "num_envs": env.num_envs,
            "steps": args.steps,
            "progress_mean_m": round(float(prog.mean()), 3),
            "progress_min_m": round(float(prog.min()), 3),
            "err_mean_deg": round(float(all_errs.mean()), 3),
            "err_median_deg": round(float(np.median(all_errs)), 3),
            "err_p95_deg": round(float(np.percentile(all_errs, 95)), 3),
            "worst_env_err_deg": round(float(lane_means.max()), 3),
            "wall_hit_steps": int(wall_hits),
            "tip_events": int(tips),
            "wall_clock_s": round(time.time() - t0, 1),
        }
        if guards is not None:
            metrics["guard"] = {
                "mode_step_counts": mode_counts,
                "search_episodes": len(episodes),
                "mean_search_episode_steps": (round(float(np.mean(episodes)), 2)
                                              if episodes else None),
                "max_search_episode_steps": (int(max(episodes)) if episodes else None),
                "servo_steps": int(sum(g.servo_steps_total for g in guards)),
                "blind_steps": int(sum(g.blind_steps_total for g in guards)),
                "servo_uv_err_px_mean": (round(float(np.mean(servo_uv_err)), 2)
                                         if servo_uv_err else None),
            }
        metrics["shot"] = EV._grab_screenshot(scene_id, Path(args.shot_dir))
        return {"metrics": metrics, "scores": scores, "truths": truths, "strict": strict}
    finally:
        try:
            env.close()
        except Exception as exc:  # noqa: BLE001
            print(f"[blind] scene {scene_id} env.close() raised: {exc!r}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["calib", "guard"], default="calib")
    ap.add_argument("--scenes", type=int, nargs="+", default=[5, 7])
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--student-ckpt", default=str(DEFAULT_STUDENT))
    ap.add_argument("--encoder-ckpt", default=str(DEFAULT_ENCODER))
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bg-dr", action="store_true", default=True)
    ap.add_argument("--bg-mode", default=None)
    ap.add_argument("--thresh", type=float, default=None)
    ap.add_argument("--variant", default=None,
                    help="score variant: legacy|s8|s16|s24|multi|top3 "
                         "(guard mode defaults to the calibrated variant)")
    ap.add_argument("--far-budget", type=float, default=0.20,
                    help="max fraction of truly-visible frames the guard may flag as blind")
    ap.add_argument("--candidate-thresh", type=float, default=0.30)
    ap.add_argument("--shot-dir", default=str(TRAIN_RUNS / "preview"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    dev = torch.device(args.device)
    e_ckpt = torch.load(args.encoder_ckpt, map_location="cpu", weights_only=False)
    encoder = EV.AppearanceEncoder(emb_dim=int(e_ckpt.get("emb_dim", 32))).eval()
    encoder.load_state_dict(e_ckpt["state_dict"])
    s_ckpt = torch.load(args.student_ckpt, map_location="cpu", weights_only=False)
    student = EV.PhysVisionStudent(
        int(s_ckpt["proto_dim"]), int(s_ckpt["proprio_dim"]), int(s_ckpt["act_dim"])
    ).eval()
    student.load_state_dict(s_ckpt["state_dict"])
    encoder = encoder.to(dev)
    student = student.to(dev)
    calib_path = TRAIN_RUNS / "blind_guard_calib.json"
    calib = json.loads(calib_path.read_text(encoding="utf-8")) if calib_path.is_file() else {}

    variant = args.variant
    if variant is None:
        variant = str(calib.get("variant", "legacy")) if args.mode == "guard" else "legacy"
    if variant not in VARIANT_KEYS:
        raise SystemExit(f"unknown --variant {variant!r}; choose from {VARIANT_KEYS}")
    args.variant = variant

    thr = args.thresh
    if args.mode == "guard" and thr is None:
        thr = float(calib.get("best_threshold", 0.45))
        print(f"[blind] guard variant={variant} threshold={thr} "
              f"(calibration rule: {calib.get('selection_rule', 'n/a')})")
    elif args.mode == "guard":
        print(f"[blind] guard variant={variant} threshold={thr} (explicit)")

    # Guard mode on the legacy variant only needs the legacy grid -> much cheaper.
    if args.mode == "guard" and variant == "legacy":
        vis = MultiScaleVisibility(encoder, device=str(dev), half_px_list=(), stride_frac=())
    else:
        vis = MultiScaleVisibility(encoder, device=str(dev))

    guard_cfg = (BlindGuardConfig(score_thresh=float(thr),
                                  candidate_thresh=float(args.candidate_thresh))
                 if args.mode == "guard" else None)

    runs = []
    all_scores: list[float] = []
    all_truths: list[bool] = []
    all_strict: list[bool] = []
    variant_scores = {k: [] for k in VARIANT_KEYS} if args.mode == "calib" else None
    for sid in args.scenes:
        res = rollout(sid, args, dev, encoder, student, vis, guard_cfg, variant_scores)
        runs.append(res["metrics"])
        all_scores.extend(res["scores"])
        all_truths.extend(res["truths"])
        all_strict.extend(res["strict"])
        m = res["metrics"]
        print(f"[blind] scene {sid}: progress={m['progress_mean_m']} m "
              f"err_mean={m['err_mean_deg']} deg err_median={m['err_median_deg']} "
              f"wall_hits={m['wall_hit_steps']} ({m['wall_clock_s']} s)", flush=True)
        if "guard" in m:
            print(f"        guard: {m['guard']}", flush=True)

    scores = np.asarray(all_scores, dtype=np.float64)
    truths = np.asarray(all_truths, dtype=bool)
    strict = np.asarray(all_strict, dtype=bool)
    report: dict = {
        "generated_by": "probe_blind_guard.py",
        "mode": args.mode,
        "primary_variant": variant,
        "protocol": {"scenes": args.scenes, "num_envs": args.num_envs, "steps": args.steps,
                     "seed": args.seed, "motor_dr": True, "camera_dr": True, "visual_dr": True,
                     "sensor_dr": True, "bg_dr": bool(args.bg_dr)},
        "runs": runs,
        "visibility": {
            "n_samples": len(scores),
            "visible_frac": round(float(truths.mean()), 4),
            "strict_visible_frac": round(float(strict.mean()), 4),
            "score_mean_visible": round(float(scores[truths].mean()), 4) if truths.any() else None,
            "score_mean_blind": round(float(scores[~truths].mean()), 4) if (~truths).any() else None,
            "auc": round(auc(scores, truths), 4),
            "auc_strict": round(auc(scores, strict), 4),
            "guard_table": guard_table(scores, truths,
                                       (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)),
        },
    }
    if args.mode == "calib":
        variants_report: dict = {}
        for k in VARIANT_KEYS:
            s = np.asarray(variant_scores[k], dtype=np.float64)
            pt = pick_guard_point(s, truths, args.far_budget)
            variants_report[k] = {
                "auc_in_frame": round(auc(s, truths), 4),
                "auc_strict": round(auc(s, strict), 4),
                "score_mean_visible": round(float(s[truths].mean()), 4) if truths.any() else None,
                "score_mean_blind": round(float(s[~truths].mean()), 4) if (~truths).any() else None,
                "guard_point": pt,
                "guard_table": guard_table(s, truths,
                                           (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)),
            }
        best_k = max(VARIANT_KEYS,
                     key=lambda k: (variants_report[k]["guard_point"]["blind_recall"],
                                    variants_report[k]["auc_in_frame"]))
        rule = (f"max blind_recall subject to false_alarm_rate <= {args.far_budget}, "
                f"tie-break by AUC on the in_frame label")
        report["variants"] = variants_report
        report["selected_variant"] = best_k
        report["selection_rule"] = rule
        report["best_threshold"] = variants_report[best_k]["guard_point"]["thr"]
        np.savez(TRAIN_RUNS / "blind_guard_samples.npz",
                 **{f"score_{k}": np.asarray(variant_scores[k], dtype=np.float32)
                    for k in VARIANT_KEYS},
                 in_frame=truths, strict=strict)
        (TRAIN_RUNS / "blind_guard_variants.json").write_text(json.dumps({
            "generated_by": "probe_blind_guard.py --mode calib",
            "protocol": report["protocol"],
            "selection_rule": rule,
            "selected_variant": best_k,
            "best_threshold": report["best_threshold"],
            "n_samples": len(scores),
            "visible_frac": round(float(truths.mean()), 4),
            "strict_visible_frac": round(float(strict.mean()), 4),
            "variants": variants_report,
        }, indent=2), encoding="utf-8")
        calib_path.write_text(json.dumps({
            "variant": best_k,
            "best_threshold": report["best_threshold"],
            "selection_rule": rule,
            "guard_point": variants_report[best_k]["guard_point"],
            "auc": variants_report[best_k]["auc_in_frame"],
            "auc_strict": variants_report[best_k]["auc_strict"],
            "n_samples": len(scores),
            "visible_frac": round(float(truths.mean()), 4),
            "protocol": report["protocol"],
        }, indent=2), encoding="utf-8")
        print(f"[blind] selected variant={best_k} threshold={report['best_threshold']} "
              f"(blind_recall={variants_report[best_k]['guard_point']['blind_recall']}, "
              f"FAR={variants_report[best_k]['guard_point']['false_alarm_rate']})")
        for k in VARIANT_KEYS:
            v = variants_report[k]
            print(f"        {k:7s} auc={v['auc_in_frame']:.4f} auc_strict={v['auc_strict']:.4f} "
                  f"pt={v['guard_point']}", flush=True)
    else:
        report["guard_config"] = {
            "variant": variant,
            "score_thresh": float(thr),
            "candidate_thresh": float(args.candidate_thresh),
            "blind_steps": int(guard_cfg.blind_steps),
            "reacquire_steps": int(guard_cfg.reacquire_steps),
            "search_vx_cap": float(guard_cfg.search_vx_cap)}

    out = Path(args.out) if args.out else (
        TRAIN_RUNS / ("blind_guard_calib_run.json" if args.mode == "calib"
                      else "blind_guard_run.json"))
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[blind] wrote {out}")


if __name__ == "__main__":
    main()
