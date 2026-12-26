"""Train the AppearanceEncoder (InfoNCE contrastive) on real MuJoCo renders of the target library.

For each random target instance a single-lane S1 world is compiled (same onboard camera as the scene
runner), the target is placed in front of the robot camera at random distance / azimuth / elevation /
spin (plus 2 random background distractors), rendered at 320x180 and cropped to a 64x64 target-centred
window.  Positives = different views of the same instance.

Usage: .venv-sim\\Scripts\\python.exe tools\\robomaster\\world_track\\train_appearance_encoder.py --out <dir>
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import mujoco  # noqa: E402
from PIL import Image  # noqa: E402

from wt_common import CAM_FOVY_DEG, EXPORTS_ROOT, SHAPES, ObjSpec, StadiumTrack, sample_object  # noqa: E402
from wt_encoder import (AppearanceEncoder, crop_half_px, crop_resize, info_nce_loss,  # noqa: E402
                        project_point, quat_from_euler)
from wt_model import LaneSpec, build_world_xml  # noqa: E402
from wt_terrain import LaneTerrain  # noqa: E402

CAM_W, CAM_H = 320, 180


def render_instance(tag_idx: int, spec: ObjSpec, distractors: list[ObjSpec], rng, n_views: int):
    terr = LaneTerrain(StadiumTrack(2.2, 0.7, 0.78), {"bottom": [], "top": []})
    xml = build_world_xml(terr, [LaneSpec(idx=0, slot=(0.0, 0.0), target=spec, distractors=distractors)])
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "r00_front_camera")
    cpos = data.cam_xpos[cam_id].copy()
    cmat = data.cam_xmat[cam_id].reshape(3, 3).copy()
    fwd, right, up = -cmat[:, 2], cmat[:, 0], cmat[:, 1]
    tgt_mid = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "t00")]
    dist_mids = [model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"d00_{k}")]
                 for k in range(len(distractors))]
    renderer = mujoco.Renderer(model, height=CAM_H, width=CAM_W)
    out = []
    for v in range(n_views):
        d = float(rng.uniform(0.60, 2.6))
        az = float(rng.uniform(-0.48, 0.48))
        el = float(rng.uniform(-0.10, 0.28))
        direction = fwd * (math.cos(az) * math.cos(el)) + right * (math.sin(az) * math.cos(el)) + up * math.sin(el)
        p_t = cpos + d * direction
        # Keep the whole target above the floor plane so renders are never buried/empty.
        p_t[2] = max(float(p_t[2]), float(spec.r) + 0.03)
        data.mocap_pos[tgt_mid] = p_t
        data.mocap_quat[tgt_mid] = quat_from_euler(float(rng.uniform(0, 2 * math.pi)),
                                                   float(rng.uniform(-0.28, 0.28)), float(rng.uniform(-0.28, 0.28)))
        for k, mid in enumerate(dist_mids):
            d2 = float(rng.uniform(0.7, 2.4))
            az2 = az + float(rng.choice([-1, 1])) * float(rng.uniform(0.24, 0.62))
            el2 = float(rng.uniform(-0.28, 0.25))
            direction2 = fwd * (math.cos(az2) * math.cos(el2)) + right * (math.sin(az2) * math.cos(el2)) + up * math.sin(el2)
            p_d = cpos + d2 * direction2
            p_d[2] = max(float(p_d[2]), float(distractors[k].r) + 0.03)
            data.mocap_pos[mid] = p_d
            data.mocap_quat[mid] = quat_from_euler(float(rng.uniform(0, 2 * math.pi)), 0.0, 0.0)
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam_id)
        img = renderer.render()
        proj = project_point(data.cam_xpos[cam_id], data.cam_xmat[cam_id], p_t, CAM_W, CAM_H, CAM_FOVY_DEG)
        u, vv, depth = proj
        half = crop_half_px(spec.r, depth, CAM_FOVY_DEG, CAM_H, k=1.65) * float(rng.uniform(0.85, 1.25))  # tight target crop suppresses shared background bollards
        # matches both the GT-radius enrollment crop (2.4*pr) and the perception bbox-based crop (~1.5*diam)
        crop = crop_resize(img, u, vv, half)
        out.append((crop, dict(depth=round(depth, 3), az=round(az, 3), el=round(el, 3), half_px=round(half, 2))))
    renderer.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EXPORTS_ROOT / "robomaster_world_track" / "appearance_encoder"))
    ap.add_argument("--instances", type=int, default=168)
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=260)
    ap.add_argument("--emb-dim", type=int, default=32)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    # instances: guarantee all 7 shapes appear with equal-ish coverage; textures/colours/sizes random
    shapes = [SHAPES[i % len(SHAPES)] for i in range(args.instances)]
    rng.shuffle(shapes)
    specs = [sample_object(rng, shape=s, r_range=(0.075, 0.17)) for s in shapes]
    t0 = time.time()
    crops, labels, views_meta = [], [], []
    dist_pool = [sample_object(rng) for _ in range(args.instances * 2)]
    for i, spec in enumerate(specs):
        dist = [dist_pool[2 * i], dist_pool[2 * i + 1]]
        for crop, vm in render_instance(i, spec, dist, rng, args.views):
            crops.append(crop)
            labels.append(i)
            views_meta.append(vm)
        if (i + 1) % 14 == 0:
            print(f"[data] {i + 1}/{args.instances} instances, {len(crops)} crops, {time.time() - t0:.1f}s", flush=True)
    crops_arr = np.stack(crops)
    labels_arr = np.array(labels, dtype=np.int64)
    print(f"[data] crops={crops_arr.shape} labels={labels_arr.shape} time={time.time() - t0:.1f}s")
    # montage of samples
    cols, rows = 8, 4
    mont = np.zeros((rows * 64, cols * 64, 3), dtype=np.uint8)
    for k in range(cols * rows):
        mont[(k // cols) * 64:(k // cols + 1) * 64, (k % cols) * 64:(k % cols + 1) * 64] = crops_arr[k * 3 % len(crops_arr)]
    Image.fromarray(mont).save(out / "train_samples_montage.png")

    dev = torch.device(args.device)
    # split instances
    val_inst = [i for i in range(args.instances) if i % 7 == 6]
    train_inst = [i for i in range(args.instances) if i not in val_inst]
    idx_by_inst = {}
    for j, lb in enumerate(labels_arr):
        idx_by_inst.setdefault(int(lb), []).append(j)

    # Keep image bank as uint8 in CPU RAM (4x smaller than float32) to protect 8 GB VRAM.
    X_u8 = torch.from_numpy(crops_arr.transpose(0, 3, 1, 2).copy())
    enc = AppearanceEncoder(emb_dim=args.emb_dim).to(dev)
    opt = torch.optim.AdamW(enc.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)
    B = min(32, max(8, len(train_inst) // 2))
    steps_per_epoch = 12
    losses = []
    enc.train()
    for ep in range(args.epochs):
        ep_loss = 0.0
        for _ in range(steps_per_epoch):
            insts = rng.choice(train_inst, size=B, replace=False)
            idxs, lbs = [], []
            for b, ins in enumerate(insts):
                vv = rng.choice(idx_by_inst[int(ins)], size=2, replace=False)
                idxs.extend(vv.tolist())
                lbs.extend([b, b])
            xb = X_u8[idxs].to(dev, dtype=torch.float32) / 255.0
            # Augmentations: brightness jitter + horizontal flip + mild random border erasing
            # (teaches invariance against background bollards intruding into crop edges).
            gain = torch.empty(len(idxs), 1, 1, 1, device=dev).uniform_(0.80, 1.20)
            xb = (xb * gain).clamp(0, 1)
            flip = torch.rand(len(idxs), device=dev) < 0.5
            xb[flip] = torch.flip(xb[flip], dims=[3])
            if rng.random() < 0.5:
                # Mask a thin outer ring with random neutral grey so border bollards do not dominate.
                m = rng.integers(3, 9)
                fill = float(rng.uniform(0.05, 0.35))
                xb[:, :, :m, :] = fill
                xb[:, :, -m:, :] = fill
                xb[:, :, :, :m] = fill
                xb[:, :, :, -m:] = fill
            emb = enc(xb)
            loss = info_nce_loss(emb, torch.tensor(lbs, device=dev), temperature=0.08)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item()
        sched.step()
        losses.append(ep_loss / steps_per_epoch)
        if (ep + 1) % 30 == 0:
            print(f"[train] epoch {ep + 1}/{args.epochs} loss={losses[-1]:.4f}", flush=True)

    # validation: prototype from 4 views, query with other 4 views
    enc.eval()
    with torch.no_grad():
        def embed_idx(idxs):
            xb = X_u8[idxs].to(dev, dtype=torch.float32) / 255.0
            return enc(xb)

        def eval_split(insts, proto_views, query_views):
            protos, q_idxs, qlab = [], [], []
            for ins in insts:
                ii = idx_by_inst[int(ins)]
                p = embed_idx(ii[:proto_views]).mean(0)
                protos.append(torch.nn.functional.normalize(p, dim=0))
                for j in ii[proto_views:proto_views + query_views]:
                    q_idxs.append(j)
                    qlab.append(ins)
            P = torch.stack(protos)
            Q = embed_idx(q_idxs)
            sims = Q @ P.T
            pred = sims.argmax(1).cpu().numpy()
            correct = sum(1 for p, lbl in zip(pred, qlab) if insts[p] == lbl)
            return correct / max(len(qlab), 1), len(qlab)

        val_acc, val_n = eval_split(val_inst, 4, 4)
        train_acc, train_n = eval_split(train_inst[:28], 4, 4)
    print(f"[val] held-out {len(val_inst)}-way top1 acc = {val_acc:.4f} on {val_n} queries | train-subset {train_acc:.4f}")
    torch.save({"state_dict": enc.state_dict(), "emb_dim": args.emb_dim, "img": 64,
                "meta": {"instances": args.instances, "views": args.views, "epochs": args.epochs, "seed": args.seed,
                         "final_loss": losses[-1], "val_n_way": len(val_inst), "val_top1_acc": val_acc,
                         "train_subset_top1_acc": train_acc, "cam": [CAM_W, CAM_H],
                         "shapes": shapes}}, out / "encoder.pt")
    (out / "train_report.json").write_text(json.dumps({
        "instances": args.instances, "views_per_instance": args.views, "crops": int(len(crops_arr)),
        "epochs": args.epochs, "emb_dim": args.emb_dim, "loss_first": losses[0], "loss_last": losses[-1],
        "heldout_n_way": len(val_inst), "heldout_top1_acc": val_acc, "heldout_queries": val_n,
        "train_subset_top1_acc": train_acc, "chance": 1.0 / len(val_inst),
        "specs": [dict(s.describe(), instance=i) for i, s in enumerate(specs)],
        "time_s": round(time.time() - t0, 1)}, indent=1), encoding="utf-8")
    print(f"[done] saved {out / 'encoder.pt'} ({time.time() - t0:.1f}s total)")


if __name__ == "__main__":
    main()