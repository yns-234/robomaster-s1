"""Appearance-based target visibility, deployable on the PC side of route A / B.

The policy itself has no "I cannot see the target" state, so the blind guard needs an
INDEPENDENT visibility signal. This module provides one that uses only what a real car
can provide (an RGB frame plus a prototype embedding):

    score = max over a coarse crop grid of cos(encoder(crop), prototype)

It reuses the contrastively trained AppearanceEncoder from the world_track line
(64x64 crop -> 32-d L2-normalised embedding), so the same prototype the policy was
enrolled with can be reused here. The threshold must be calibrated against a ground
truth (see train_runs/scripts/probe_blind_guard.py); the default in BlindGuardConfig is
a starting point, not a measured value.

Torch is imported lazily inside the class so the rest of the HAL package stays numpy-only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
_WT = _REPO / "tools" / "robomaster" / "world_track"
if _WT.is_dir() and str(_WT) not in sys.path:
    sys.path.insert(0, str(_WT))


class AppearanceVisibility:
    """Grid-crop cosine to a prototype embedding.

    Parameters
    ----------
    encoder : AppearanceEncoder (torch.nn.Module), already on `device`, eval mode.
    grid    : (nx, ny) crop centres; crops are `2*half_px` square.
    half_px : crop half-extent in pixels (enrolment uses 24 px on a 128x72 frame).
    """

    def __init__(self, encoder, device: str = "cpu", grid: tuple[int, int] = (6, 2),
                 half_px: float = 24.0) -> None:
        self.encoder = encoder
        self.device = device
        self.grid = (int(grid[0]), int(grid[1]))
        self.half_px = float(half_px)
        self._crop_resize = None
        self._to_tensor_batch = None

    def _helpers(self):
        if self._crop_resize is None:
            from wt_encoder import crop_resize, to_tensor_batch  # noqa: PLC0415
            self._crop_resize = crop_resize
            self._to_tensor_batch = to_tensor_batch
        return self._crop_resize, self._to_tensor_batch

    def centres(self, width: int, height: int) -> list[tuple[float, float]]:
        nx, ny = self.grid
        half = self.half_px
        xs = np.linspace(half, max(half, width - half), nx)
        ys = np.linspace(half, max(half, height - half), ny)
        return [(float(x), float(y)) for y in ys for x in xs]

    def score(self, rgb_u8: np.ndarray, proto: np.ndarray) -> tuple[float, tuple[float, float], np.ndarray]:
        """Return (best_cosine, (u, v) of best crop centre, full cosine map)."""
        import torch  # noqa: PLC0415

        crop_resize, to_tensor_batch = self._helpers()
        h, w = rgb_u8.shape[:2]
        cs = self.centres(w, h)
        crops = [crop_resize(rgb_u8, cx, cy, self.half_px) for cx, cy in cs]
        x = to_tensor_batch(crops).to(self.device)
        p = torch.as_tensor(np.asarray(proto, dtype=np.float32), device=self.device).reshape(-1)
        with torch.no_grad():
            emb = self.encoder(x)
            cos = (emb @ p).detach().cpu().numpy()
        i = int(np.argmax(cos))
        return float(cos[i]), cs[i], cos


class MultiScaleVisibility:
    """Multi-scale crop-grid cosine to a prototype, several aggregations in ONE batch.

    WHY: the coarse 6x2 / half-24 grid of `AppearanceVisibility` is a weak detector for a
    small or distant target (a 48 px crop on a 128x72 frame is mostly background), which
    showed up as AUC 0.632 on the v9 rollouts. This class scores every crop of every scale
    in a single encoder batch and returns several aggregations so they can be compared on
    the SAME frames:

      legacy        max over the original 6x2 / half-24 grid (reproduces AppearanceVisibility)
      s8/s16/s24    max over a dense grid at that crop half-extent
      multi         max over every crop, any scale
      top3          mean of the three best cosines over every crop

    Still real-car deployable: it needs only an RGB frame plus the enrolled prototype.
    """

    def __init__(self, encoder, device: str = "cpu",
                 half_px_list: tuple[float, ...] = (8.0, 16.0, 24.0),
                 stride_frac: tuple[float, ...] = (1.0, 0.5, 0.5),
                 legacy_grid: tuple[int, int] = (6, 2), legacy_half: float = 24.0,
                 topk: int = 3) -> None:
        self.encoder = encoder
        self.device = device
        self.half_px_list = tuple(float(h) for h in half_px_list)
        self.stride_frac = tuple(float(s) for s in stride_frac)
        if len(self.stride_frac) != len(self.half_px_list):
            raise ValueError("stride_frac must have one entry per half_px entry")
        self.legacy_grid = (int(legacy_grid[0]), int(legacy_grid[1]))
        self.legacy_half = float(legacy_half)
        self.topk = int(topk)
        self._crop_resize = None
        self._to_tensor_batch = None
        self._plan_cache: dict[tuple[int, int], list[tuple[float, float, float, str]]] = {}

    def _helpers(self):
        if self._crop_resize is None:
            from wt_encoder import crop_resize, to_tensor_batch  # noqa: PLC0415
            self._crop_resize = crop_resize
            self._to_tensor_batch = to_tensor_batch
        return self._crop_resize, self._to_tensor_batch

    @staticmethod
    def _tag(half: float) -> str:
        return f"s{int(round(half))}"

    def plan(self, width: int, height: int) -> list[tuple[float, float, float, str]]:
        key = (int(width), int(height))
        if key in self._plan_cache:
            return self._plan_cache[key]
        crops: list[tuple[float, float, float, str]] = []
        nx, ny = self.legacy_grid
        half = self.legacy_half
        xs = np.linspace(half, max(half, width - half), nx)
        ys = np.linspace(half, max(half, height - half), ny)
        for y in ys:
            for x in xs:
                crops.append((float(x), float(y), half, "legacy"))
        for h, sf in zip(self.half_px_list, self.stride_frac):
            step = max(4.0, h * sf)
            xs = np.arange(h, max(h, width - h) + 1e-6, step)
            ys = np.arange(h, max(h, height - h) + 1e-6, step)
            for y in ys:
                for x in xs:
                    crops.append((float(x), float(y), h, self._tag(h)))
        self._plan_cache[key] = crops
        return crops

    def score_all(self, rgb_u8: np.ndarray, proto: np.ndarray) -> dict:
        """Return every aggregation for one frame plus the best crop location per tag."""
        import torch  # noqa: PLC0415

        crop_resize, to_tensor_batch = self._helpers()
        h, w = rgb_u8.shape[:2]
        plan = self.plan(w, h)
        imgs = [crop_resize(rgb_u8, cx, cy, half) for cx, cy, half, _tag in plan]
        x = to_tensor_batch(imgs).to(self.device)
        p = torch.as_tensor(np.asarray(proto, dtype=np.float32), device=self.device).reshape(-1)
        with torch.no_grad():
            emb = self.encoder(x)
            cos = (emb @ p).detach().cpu().numpy()

        tags = [t for *_rest, t in plan]
        out: dict = {}
        uv_by_tag: dict[str, tuple[float, float]] = {}
        for tag in ["legacy"] + [self._tag(v) for v in self.half_px_list]:
            idx = [i for i, t in enumerate(tags) if t == tag]
            if not idx:
                continue
            j = idx[int(np.argmax(cos[idx]))]
            out[tag] = float(cos[j])
            uv_by_tag[tag] = (plan[j][0], plan[j][1])
        j = int(np.argmax(cos))
        out["multi"] = float(cos[j])
        k = min(self.topk, len(cos))
        out["top3"] = float(np.sort(cos)[-k:].mean())
        out["uv"] = (plan[j][0], plan[j][1])
        out["uv_by_tag"] = uv_by_tag
        out["half"] = plan[j][2]
        out["cos"] = cos
        return out


__all__ = ["AppearanceVisibility", "MultiScaleVisibility"]
