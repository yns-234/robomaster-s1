"""Optional visual + sensor domain randomization for the real-physics S1 v5 pipeline.

Additive and reversible: nothing here changes default behaviour. The student trainer
opts in via ``--visual-dr`` / ``--sensor-dr``. Purpose: shrink the visual sim2real gap
(flat untextured terrain, black void background, single fixed light, noiseless camera)
and the proprio gap (noiseless encoders/IMU) identified in the realism audit.

Only numpy + Pillow + mujoco are required (all present in .venv-sim).
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from PIL import Image, ImageFilter


@dataclass
class VisualDRConfig:
    enable: bool = False
    exposure_range: tuple = (0.70, 1.45)      # multiplicative exposure
    wb_range: tuple = (0.85, 1.15)            # per-channel white-balance gain jitter
    gamma_range: tuple = (0.80, 1.25)         # display gamma
    noise_std_range: tuple = (0.0, 0.030)     # gaussian sensor noise, fraction of 255
    blur_sigma_range: tuple = (0.0, 1.20)     # gaussian blur sigma (px)
    vignette_range: tuple = (0.0, 0.35)       # corner darkening strength
    skybox: bool = True                       # replace black void with a sky gradient
    light_jitter: bool = True                 # randomize light intensity/colour/direction
    fog_range: tuple = (0.0, 0.25)            # haze density (depth cue)
    # Background randomization. The student was originally trained only on the sky
    # background this module paints; on any other background (a black void, a wall,
    # an indoor room) its aim error collapses. Real cameras see whatever is behind
    # the robot, so the background has to be part of the training domain.
    bg_random: bool = False                   # off by default: "sky" only (old behaviour)
    bg_modes: tuple = ("sky", "void", "gray", "solid", "gradient")


class VisualDR:
    """Per-episode photometric + lighting randomization, applied at render time."""

    def __init__(self, cfg: VisualDRConfig | None = None, seed: int = 0) -> None:
        self.cfg = cfg or VisualDRConfig()
        self.rng = np.random.default_rng(seed)
        self._vignette_cache: dict[tuple, np.ndarray] = {}

    def sample_episode(self) -> dict:
        c = self.cfg
        r = self.rng
        def u(ab):
            return float(r.uniform(ab[0], ab[1]))
        params = {
            "exposure": u(c.exposure_range),
            "wb": r.uniform(c.wb_range[0], c.wb_range[1], size=3).astype(np.float32),
            "gamma": u(c.gamma_range),
            "noise_std": u(c.noise_std_range) * 255.0,
            "blur_sigma": u(c.blur_sigma_range),
            "vignette": u(c.vignette_range),
            "fog": u(c.fog_range),
            "light_intensity": u((0.6, 1.15)),
            "light_tint": r.uniform(0.88, 1.08, size=3).astype(np.float32),
            "light_dir_jitter": r.normal(0.0, 0.18, size=3).astype(np.float32),
            "bg_mode": str(r.choice(c.bg_modes)) if c.bg_random else "sky",
            "bg_color": r.uniform(20.0, 235.0, size=3).astype(np.float32),
            "bg_color2": r.uniform(20.0, 235.0, size=3).astype(np.float32),
        }
        return params

    def _vignette_mask(self, h: int, w: int, strength: float) -> np.ndarray:
        key = (h, w, round(strength, 3))
        if key in self._vignette_cache:
            return self._vignette_cache[key]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        rr = np.sqrt(((xx - cx) / max(cx, 1)) ** 2 + ((yy - cy) / max(cy, 1)) ** 2)
        mask = 1.0 - strength * np.clip(rr - 0.35, 0.0, 1.0) ** 1.5
        mask = mask[..., None].astype(np.float32)
        self._vignette_cache[key] = mask
        return mask

    def apply_photometric(self, rgb_u8: np.ndarray, p: dict) -> np.ndarray:
        x = rgb_u8.astype(np.float32) / 255.0
        x = x * p["exposure"] * p["wb"][None, None, :]
        x = np.clip(x, 0.0, 1.0) ** p["gamma"]
        if p["vignette"] > 1e-3:
            x = x * self._vignette_mask(x.shape[0], x.shape[1], p["vignette"])
        if p["blur_sigma"] > 0.05:
            im = Image.fromarray(np.clip(x * 255.0, 0, 255).astype(np.uint8))
            im = im.filter(ImageFilter.GaussianBlur(radius=p["blur_sigma"]))
            x = np.asarray(im, dtype=np.float32) / 255.0
        if p["noise_std"] > 1e-3:
            x = x + self.rng.normal(0.0, p["noise_std"] / 255.0, size=x.shape).astype(np.float32)
        return np.clip(x * 255.0, 0, 255).astype(np.uint8)

    def randomize_lights(self, model: mujoco.MjModel, p: dict) -> None:
        if not self.cfg.light_jitter or model.nlight == 0:
            return
        base = np.array([0.9, 0.9, 0.9], dtype=np.float32)
        model.light_diffuse[:] = np.clip(base * p["light_intensity"] * p["light_tint"], 0, 1)
        model.light_ambient[:] = np.clip(0.12 * p["light_intensity"], 0, 1)
        d = np.array([0.0, 0.0, -1.0], dtype=np.float32) + p["light_dir_jitter"]
        d = d / max(np.linalg.norm(d), 1e-6)
        model.light_dir[:] = d

    def apply_background(self, rgb: np.ndarray, p: dict) -> np.ndarray:
        """Paint the border-connected background with the episode's background model.

        MuJoCo 3.11 dropped mjVIS_SKYBOX, so instead of a vis flag we detect the clear-color
        region connected to the image border (the true background) and composite a sky there.
        Interior dark geoms are untouched because they are not border-connected.

        ``p["bg_mode"]`` selects what the camera actually sees behind the robot:
        ``sky`` (gradient), ``void`` (the renderer default, no repaint), ``gray``,
        ``solid`` (one random colour) or ``gradient`` (two random colours).
        """
        mode = p.get("bg_mode", "sky")
        if not self.cfg.skybox or mode == "void":
            return rgb
        from collections import deque
        h, w, _ = rgb.shape
        clear = rgb[0:3, 0:3].reshape(-1, 3).astype(np.int32).mean(0)
        bg_color = np.all(np.abs(rgb.astype(np.int32) - clear[None, None, :]) <= 14, axis=-1)
        mask = np.zeros((h, w), dtype=bool)
        dq = deque()
        def seed(y, x):
            if bg_color[y, x] and not mask[y, x]:
                mask[y, x] = True
                dq.append((y, x))
        for x in range(w):
            seed(0, x)
            seed(h - 1, x)
        for y in range(h):
            seed(y, 0)
            seed(y, w - 1)
        while dq:
            y, x = dq.popleft()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and bg_color[ny, nx] and not mask[ny, nx]:
                    mask[ny, nx] = True
                    dq.append((ny, nx))
        if not mask.any():
            return rgb
        yy = np.linspace(0.0, 1.0, h)[:, None]
        if mode == "gray":
            top = np.array([128.0, 128.0, 128.0])
            horizon = top
        elif mode == "solid":
            top = np.asarray(p.get("bg_color", [128.0, 128.0, 128.0]), dtype=np.float32)
            horizon = top
        elif mode == "gradient":
            top = np.asarray(p.get("bg_color", [64.0, 104.0, 168.0]), dtype=np.float32)
            horizon = np.asarray(p.get("bg_color2", [176.0, 198.0, 224.0]), dtype=np.float32)
        else:
            top = np.array([64.0, 104.0, 168.0])
            horizon = np.array([176.0, 198.0, 224.0])
        grad = top[None, :] * (1 - yy) + horizon[None, :] * yy
        grad = grad * p.get("exposure", 1.0) * p.get("wb", np.ones(3))[None, :]
        grad = np.broadcast_to(grad[:, None, :], (h, w, 3))
        out = rgb.copy()
        out[mask] = np.clip(grad[mask], 0, 255).astype(np.uint8)
        return out

    # Backwards-compatible alias: the background used to be a plain sky.
    add_sky = apply_background

    def render(self, lane, p: dict, apply_camera: bool = True) -> np.ndarray:
        """Render the onboard camera with lighting DR + sky + optics + photometric post.

        Order matters and is the physical one: scene (lights, sky) -> optics/transport
        (lens distortion, rolling shutter, frame latency from ``lane.camera_model``) ->
        sensor/ISP (exposure, white balance, gamma, blur, noise, vignette).

        ``apply_camera`` exists because this method used to skip ``lane.camera_model``
        entirely, so every ``--visual-dr`` run silently trained and evaluated the student
        on a zero-latency, undistorted camera even when ``--camera-dr`` was requested
        (the 80-100 ms link latency in ``camera_model.py`` never reached the policy).
        Pass ``apply_camera=False`` only to reproduce pre-fix numbers.
        """
        self.randomize_lights(lane.model, p)
        if lane._renderer is None:
            raise RuntimeError("lane created without render_camera=True")
        lane._renderer.update_scene(lane.data, camera=lane.cam_id)
        rgb = lane._renderer.render().copy()
        rgb = self.apply_background(rgb, p)
        cam = getattr(lane, "camera_model", None)
        if apply_camera and cam is not None:
            rgb = cam.apply(rgb)
        return self.apply_photometric(rgb, p)


@dataclass
class SensorDRConfig:
    enable: bool = False
    gyro_noise: float = 0.02          # rad/s (already in clean proprio; extra bias below)
    gyro_bias_range: tuple = (-0.03, 0.03)   # persistent per-episode IMU bias
    encoder_quant_rad: float = 0.0015        # gimbal encoder quantization step
    tilt_noise: float = 0.010         # roll/pitch estimate noise (rad)
    proprio_delay_max: int = 1        # extra sensing lag (steps) on proprio


class SensorDR:
    """Make the deployable proprio observation realistically noisy/quantized/delayed."""

    def __init__(self, cfg: SensorDRConfig | None = None, seed: int = 0) -> None:
        self.cfg = cfg or SensorDRConfig()
        self.rng = np.random.default_rng(seed)
        self._bias = np.zeros(3, dtype=np.float32)
        self._buf: list[np.ndarray] = []

    def reset_episode(self) -> None:
        b = self.cfg.gyro_bias_range
        self._bias = self.rng.uniform(b[0], b[1], size=3).astype(np.float32)
        self._buf = []

    def apply(self, proprio: np.ndarray) -> np.ndarray:
        c = self.cfg
        x = proprio.astype(np.float32).copy()
        # proprio layout (phys_rl_env.proprio_obs): [gyaw, gpitch, gyaw_v, gpitch_v,
        #   gyro_x, gyro_y, gyro_z, roll, pitch, prev_a0, prev_a1, prev_a2]
        if c.encoder_quant_rad > 0:
            x[0] = round(x[0] / c.encoder_quant_rad) * c.encoder_quant_rad
            x[1] = round(x[1] / c.encoder_quant_rad) * c.encoder_quant_rad
        x[4:7] += self._bias + self.rng.normal(0.0, c.gyro_noise, size=3).astype(np.float32)
        x[7:9] += self.rng.normal(0.0, c.tilt_noise, size=2).astype(np.float32)
        if c.proprio_delay_max > 0:
            self._buf.append(x.copy())
            if len(self._buf) > c.proprio_delay_max + 1:
                self._buf.pop(0)
            lag = int(self.rng.integers(0, min(len(self._buf), c.proprio_delay_max + 1)))
            x = self._buf[len(self._buf) - 1 - lag]
        return x


__all__ = ["VisualDR", "VisualDRConfig", "SensorDR", "SensorDRConfig"]
