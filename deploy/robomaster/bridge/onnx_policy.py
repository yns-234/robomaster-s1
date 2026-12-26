"""PC 桥接 ONNX 策略推理钩子（4a 低维 / 4b 视觉学生 / 云台跟踪学生）。

本模块只做**离线 CPU 推理封装**：onnxruntime CPU 单条前向，按 layout 契约把
归一化动作映射成物理量；自身不打开串口/网络/SDK，是否 ARM/连接真机由上层
SafetyGuard / Adapter 决定。

三类策略
────────
* ``LowDimOnnxHook``（4a 低维教师）：27 维观测按
  ``base_ang_vel(3) | obstacles(15) | goal(3) | corridor(3) | actions(3)`` 拼接；
  上一拍原始动作在钩子内记忆，首拍填 0。注意这些量在真机路线 A 上不可直接测量，
  仅用于离线回放或外部定位/感知模块喂入的观测。
* ``VisionOnnxHook``（4b 视觉学生）：输入 ``[3,54,96]`` RGB 图像（uint8 或
  [0,1] float，自动 resize），/255 归一化 NCHW；输出裁剪 [-1,1] 后按 layout
  映射成 body-frame 物理速度。
* ``GimbalOnnxHook``（Stage C 云台跟踪视觉学生）：输入 224×126 RGB + 6 维
  proprio（编码器角/角速度 + 上一拍动作），输出归一化绝对云台目标；自动做
  帧堆叠、角度限位与 540 deg/s 每拍步长限制，返回 ``GimbalTarget``。

映射契约（与 layout.json 一致）：
``body_cmd[i] = clip(raw_action[i] * scale[i], clip_after_scale[i])``。

用法（仓库根目录，`.venv-sim`）：

    python deploy/robomaster/bridge/onnx_policy.py --self-test \
        --lowdim-onnx   "exports/robomaster_sim2real/avoid_onnx/actor.onnx" \
        --lowdim-layout "exports/robomaster_sim2real/avoid_onnx/layout.json" \
        --vision-onnx   "exports/robomaster_sim2real_v2/vision_onnx/actor_vision.onnx" \
        --vision-layout "exports/robomaster_sim2real_v2/vision_onnx/layout_vision.json" \
        --gimbal-onnx   "exports/robomaster_sim2real_v3/gimbal_track_onnx_single/actor.onnx" \
        --gimbal-layout "exports/robomaster_sim2real_v3/gimbal_track_onnx_single/layout.json"
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sbus_link import BodyCommand

_ACTION_NAMES = ("vx", "vy", "wz")


def _map_action(raw: np.ndarray, layout: dict) -> BodyCommand:
    """raw[-1,1] -> BodyCommand 物理速度（按 layout scale/clip）。"""
    raw = np.clip(np.asarray(raw, dtype=np.float32).reshape(-1)[:3], -1.0, 1.0)
    scale = layout["action"]["scale"]
    clip = layout["action"]["clip_after_scale"]
    vals: dict[str, float] = {}
    for i, name in enumerate(_ACTION_NAMES):
        v = float(raw[i]) * float(scale[name])
        lo, hi = clip[name]
        vals[name] = min(max(v, float(lo)), float(hi))
    return BodyCommand(vx=vals["vx"], vy=vals["vy"], wz=vals["wz"],
                       speed=0.5, mode=0, enable=False, estop=False)


def _resize_rgb(arr: np.ndarray, height: int, width: int) -> np.ndarray:
    """把 HWC 图像双线性 resize 到 (height, width)；不依赖 cv2 也可工作。"""
    if arr.shape[0] == height and arr.shape[1] == width:
        return arr
    try:
        import cv2

        shrinking = arr.shape[0] > height or arr.shape[1] > width
        interp = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
        return cv2.resize(arr, (width, height), interpolation=interp)
    except Exception:
        # 最近邻兜底（保证无 cv2 环境下仍可离线自检）
        ys = np.linspace(0, arr.shape[0] - 1, height).round().astype(np.int32)
        xs = np.linspace(0, arr.shape[1] - 1, width).round().astype(np.int32)
        return arr[ys][:, xs]


def _to_rgb_hwc(image: Any) -> np.ndarray:
    """接受 HWC/CHW、uint8/[0,1] float，统一返回 HWC 图像数组。"""
    arr = np.asarray(image)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"[onnx-policy] 图像维度不识别：{arr.shape}（期望 HWC 且 3 通道 RGB）")
    return arr


class LowDimOnnxHook:
    """4a 低维 ONNX 策略钩子（离线/外部观测回放用）。"""

    def __init__(self, onnx_path: str, layout_path: str):
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        self.layout = json.loads(Path(layout_path).read_text(encoding="utf-8"))
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"[onnx-policy] 低维 ONNX 不存在：{self.onnx_path}")
        self._sess = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        self._iname = self._sess.get_inputs()[0].name
        self._last_action = np.zeros(3, dtype=np.float32)
        self._terms = [(t["name"], t["dim"], t["offset"]) for t in self.layout["observation"]["terms"]]

    def reset(self) -> None:
        self._last_action = np.zeros(3, dtype=np.float32)

    def infer(self, observation: dict[str, Any]) -> BodyCommand:
        vec = np.zeros(self.layout["observation"]["dim"], dtype=np.float32)
        for name, dim, offset in self._terms:
            if name == "actions":
                vec[offset:offset + dim] = self._last_action
                continue
            if name not in observation:
                raise KeyError(f"[onnx-policy] 低维观测缺少项 {name!r}（真机需由感知/定位补齐）")
            arr = np.asarray(observation[name], dtype=np.float32).reshape(-1)
            if arr.size != dim:
                raise ValueError(f"[onnx-policy] {name} 维数 {arr.size} != 契约 {dim}")
            vec[offset:offset + dim] = arr
        out = self._sess.run(None, {self._iname: vec.reshape(1, -1)})[0]
        raw = np.clip(np.asarray(out, dtype=np.float32).reshape(-1), -1.0, 1.0)
        self._last_action = raw.copy()
        return _map_action(raw, self.layout)


class VisionOnnxHook:
    """4b 视觉学生 ONNX 策略钩子（RGB 图像 -> 底盘三轴速度）。"""

    def __init__(self, onnx_path: str, layout_path: str):
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        self.layout = json.loads(Path(layout_path).read_text(encoding="utf-8"))
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"[onnx-policy] 视觉 ONNX 不存在：{self.onnx_path}")
        self._sess = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        self._iname = self._sess.get_inputs()[0].name
        shape = self.layout["observation"]["shape"]
        self._ch, self._h, self._w = shape[1], shape[2], shape[3]

    def reset(self) -> None:
        pass

    def _prepare(self, image: Any) -> np.ndarray:
        arr = _to_rgb_hwc(image)
        arr = _resize_rgb(arr, self._h, self._w)
        if arr.dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        else:
            arr = arr.astype(np.float32)
            if arr.max(initial=0.0) > 1.5:  # 0..255 float 兼容
                arr = arr / 255.0
            arr = np.clip(arr, 0.0, 1.0)
        nchw = np.transpose(arr, (2, 0, 1))[None, ...]
        if nchw.shape[1] != self._ch:
            raise ValueError(f"[onnx-policy] 图像通道 {nchw.shape[1]} != 契约 {self._ch}")
        return np.ascontiguousarray(nchw, dtype=np.float32)

    def infer(self, observation: dict[str, Any]) -> BodyCommand:
        if "image" not in observation or observation["image"] is None:
            raise KeyError("[onnx-policy] 视觉观测缺少 'image'（真机相机帧）")
        tensor = self._prepare(observation["image"])
        out = self._sess.run(None, {self._iname: tensor})[0]
        return _map_action(np.asarray(out, dtype=np.float32), self.layout)


@dataclass(frozen=True)
class GimbalTarget:
    """云台跟踪策略输出：归一化动作 + 限位/限速后的绝对关节目标（rad）。"""

    yaw_rad: float
    pitch_rad: float
    yaw_norm: float
    pitch_norm: float
    raw_yaw: float
    raw_pitch: float


class GimbalOnnxHook:
    """Stage C 云台跟踪视觉学生 ONNX 钩子。

    输入 observation:
      * ``image``: RGB HWC/CHW uint8 或 [0,1] float，自动 resize 到契约尺寸
      * ``gimbal_yaw_rad`` / ``gimbal_pitch_rad``: 当前云台关节角（仿真约定 pitch 正=向下）
      * ``gimbal_yaw_vel_rad_s`` / ``gimbal_pitch_vel_rad_s``（可选，默认 0）: 关节角速度
    输出 ``GimbalTarget``（已做关节限位与每拍步长限速）。
    """

    def __init__(self, onnx_path: str, layout_path: str):
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        self.layout = json.loads(Path(layout_path).read_text(encoding="utf-8"))
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"[onnx-policy] 云台 ONNX 不存在：{self.onnx_path}")
        self._sess = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        in_shapes = {i.name: i.shape for i in self._sess.get_inputs()}
        if "image" not in in_shapes or "proprio" not in in_shapes:
            raise ValueError(f"[onnx-policy] 云台 ONNX 输入名不符：{in_shapes}")
        img_shape = self.layout["inputs"]["image"]["shape"]
        self._ch, self._h, self._w = int(img_shape[1]), int(img_shape[2]), int(img_shape[3])
        if self._ch % 3 != 0:
            raise ValueError(f"[onnx-policy] 图像通道 {self._ch} 不是 3 的倍数")
        self.frame_stack = self._ch // 3
        self._frames: list[np.ndarray] = []
        norm = self.layout["normalization"]
        self._yaw_limit = float(norm["yaw_limit_rad"])
        self._pitch_lo, self._pitch_hi = (float(x) for x in norm["pitch_range_rad"])
        self._pitch_mid = float(norm["pitch_mid_rad"])
        self._pitch_half = float(norm["pitch_half_rad"])
        self._vel_norm = float(norm["vel_norm_rad_s"])
        self.max_step_rad = float(self.layout["action_to_target_rad"]["max_step_rad_per_control_step"])
        self._prev_action = np.zeros(2, dtype=np.float32)
        self._prev_target: tuple[float, float] | None = None

    def reset(self) -> None:
        self._frames.clear()
        self._prev_action = np.zeros(2, dtype=np.float32)
        self._prev_target = None

    def _prep_frame(self, image: Any) -> np.ndarray:
        arr = _to_rgb_hwc(image)
        arr = _resize_rgb(arr, self._h, self._w)
        if arr.dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        else:
            arr = arr.astype(np.float32)
            if arr.max(initial=0.0) > 1.5:
                arr = arr / 255.0
            arr = np.clip(arr, 0.0, 1.0)
        return np.transpose(arr, (2, 0, 1))

    def _stacked(self, image: Any) -> np.ndarray:
        frame = self._prep_frame(image)
        if not self._frames:
            self._frames = [frame.copy() for _ in range(self.frame_stack)]
        else:
            self._frames = [frame] + self._frames[:-1] if self.frame_stack > 1 else [frame]
        # 顺序：当前帧, 上一帧, ...（与训练 frame_stack 顺序一致）
        return np.ascontiguousarray(np.concatenate(self._frames, axis=0)[None, ...], dtype=np.float32)

    def _proprio(self, obs: dict[str, Any]) -> np.ndarray:
        yaw = float(obs.get("gimbal_yaw_rad", 0.0))
        pitch = float(obs.get("gimbal_pitch_rad", 0.0))
        vyaw = float(obs.get("gimbal_yaw_vel_rad_s", 0.0))
        vpitch = float(obs.get("gimbal_pitch_vel_rad_s", 0.0))
        return np.asarray([
            yaw / self._yaw_limit,
            (pitch - self._pitch_mid) / self._pitch_half,
            vyaw / self._vel_norm,
            vpitch / self._vel_norm,
            float(self._prev_action[0]),
            float(self._prev_action[1]),
        ], dtype=np.float32)[None, :]

    def infer(self, observation: dict[str, Any]) -> GimbalTarget:
        if observation.get("image") is None:
            raise KeyError("[onnx-policy] 云台观测缺少 'image'（真机相机帧）")
        img = self._stacked(observation["image"])
        pro = self._proprio(observation)
        out = self._sess.run(["action"], {"image": img, "proprio": pro})[0]
        raw = np.asarray(out, dtype=np.float32).reshape(-1)[:2]
        if not np.isfinite(raw).all():
            raise FloatingPointError(f"[onnx-policy] 云台动作非有限：{raw}")
        clipped = np.clip(raw, -1.0, 1.0)
        target_yaw = float(clipped[0]) * self._yaw_limit
        target_pitch = self._pitch_mid + float(clipped[1]) * self._pitch_half
        target_pitch = min(max(target_pitch, self._pitch_lo), self._pitch_hi)
        if self._prev_target is None:
            self._prev_target = (
                float(observation.get("gimbal_yaw_rad", 0.0)),
                min(max(float(observation.get("gimbal_pitch_rad", 0.0)), self._pitch_lo), self._pitch_hi),
            )
        py, pp = self._prev_target
        dy = min(max(target_yaw - py, -self.max_step_rad), self.max_step_rad)
        dp = min(max(target_pitch - pp, -self.max_step_rad), self.max_step_rad)
        cmd_yaw = min(max(py + dy, -self._yaw_limit), self._yaw_limit)
        cmd_pitch = min(max(pp + dp, self._pitch_lo), self._pitch_hi)
        self._prev_target = (cmd_yaw, cmd_pitch)
        self._prev_action = clipped.copy()
        return GimbalTarget(
            yaw_rad=cmd_yaw,
            pitch_rad=cmd_pitch,
            yaw_norm=float(clipped[0]),
            pitch_norm=float(clipped[1]),
            raw_yaw=float(raw[0]),
            raw_pitch=float(raw[1]),
        )


def build_policy_hook(policy_cfg: dict) -> Any:
    """按配置构造策略钩子；teleop 返回 None（桥接走键盘）。"""
    mode = policy_cfg.get("mode", "teleop")
    if mode == "teleop":
        return None
    if mode == "lowdim_onnx":
        c = policy_cfg["lowdim"]
        return LowDimOnnxHook(c["onnx_path"], c["layout_path"])
    if mode == "vision_onnx":
        c = policy_cfg["vision"]
        return VisionOnnxHook(c["onnx_path"], c["layout_path"])
    if mode == "gimbal_onnx":
        c = policy_cfg["gimbal"]
        return GimbalOnnxHook(c["onnx_path"], c["layout_path"])
    raise ValueError(f"[onnx-policy] 未知 policy.mode：{mode!r}")


def _self_test(lowdim: tuple[str, str] | None, vision: tuple[str, str] | None,
               gimbal: tuple[str, str] | None, n: int) -> None:
    rng = np.random.default_rng(0)
    if lowdim is not None:
        hook = LowDimOnnxHook(*lowdim)
        obs = {
            "base_ang_vel": rng.uniform(-0.5, 0.5, 3),
            "obstacles": rng.uniform(-1, 1, 15),
            "goal": rng.uniform(-1, 1, 3),
            "corridor": rng.uniform(-1, 1, 3),
        }
        for _ in range(n):
            cmd = hook.infer(obs)
        print(f"[self-test] lowdim OK -> vx={cmd.vx:+.3f} vy={cmd.vy:+.3f} wz={cmd.wz:+.3f}")
    if vision is not None:
        hook = VisionOnnxHook(*vision)
        img = rng.integers(0, 255, size=(54, 96, 3), dtype=np.uint8)
        for _ in range(n):
            cmd = hook.infer({"image": img})
        # 非契约分辨率也必须自动 resize 成功（真机 720p/360p 图传）
        hi = rng.integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)
        cmd_hi = hook.infer({"image": hi})
        print(f"[self-test] vision OK -> vx={cmd_hi.vx:+.3f} vy={cmd_hi.vy:+.3f} wz={cmd_hi.wz:+.3f} (1280x720 resized)")
    if gimbal is not None:
        hook = GimbalOnnxHook(*gimbal)
        img = rng.integers(0, 255, size=(360, 640, 3), dtype=np.uint8)
        for i in range(n):
            t = hook.infer({
                "image": img,
                "gimbal_yaw_rad": 0.1 * math.sin(i),
                "gimbal_pitch_rad": 0.05,
                "gimbal_yaw_vel_rad_s": 0.1,
                "gimbal_pitch_vel_rad_s": 0.0,
            })
        print(f"[self-test] gimbal OK -> yaw={math.degrees(t.yaw_rad):+.2f}deg pitch={math.degrees(t.pitch_rad):+.2f}deg (640x360 resized)")
    print("[self-test] 未打开串口/网络/SDK，未连接真机。")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true", help="离线 CPU 前向自检")
    ap.add_argument("--lowdim-onnx", default=None)
    ap.add_argument("--lowdim-layout", default=None)
    ap.add_argument("--vision-onnx", default=None)
    ap.add_argument("--vision-layout", default=None)
    ap.add_argument("--gimbal-onnx", default=None)
    ap.add_argument("--gimbal-layout", default=None)
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()

    if not args.self_test:
        ap.print_help()
        return
    lowdim = (args.lowdim_onnx, args.lowdim_layout) if args.lowdim_onnx else None
    vision = (args.vision_onnx, args.vision_layout) if args.vision_onnx else None
    gimbal = (args.gimbal_onnx, args.gimbal_layout) if args.gimbal_onnx else None
    if lowdim is None and vision is None and gimbal is None:
        raise SystemExit("[self-test] 至少提供一组 --lowdim-* / --vision-* / --gimbal-*")
    _self_test(lowdim, vision, gimbal, args.n)


if __name__ == "__main__":
    main()