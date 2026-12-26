#!/usr/bin/env python3
"""Ray-parity "inside closed mesh" test on triangle soup (numpy only, no rtree).

`TriGrid.inside(points)` casts a +Z ray from every query point and counts
triangle crossings (Moeller-Trumbore with D=(0,0,1)); an odd count means the
point is inside the closed surface.  Triangles are bucketed in a uniform XY
grid so only triangles overlapping the point's cell are tested.
"""
from __future__ import annotations

import numpy as np


class TriGrid:
    def __init__(self, tris: np.ndarray, cell: float = 0.004):
        self.tris = np.asarray(tris, dtype=np.float64)          # (F,3,3)
        self.cell = float(cell)
        flat = self.tris.reshape(-1, 3)
        bmin, bmax = flat.min(axis=0), flat.max(axis=0)
        self.origin = bmin[:2] - self.cell
        self.nx = int(np.ceil((bmax[0] - self.origin[0]) / self.cell)) + 2
        self.ny = int(np.ceil((bmax[1] - self.origin[1]) / self.cell)) + 2
        buckets: dict[tuple[int, int], list[int]] = {}
        tmin = self.tris.min(axis=1)
        tmax = self.tris.max(axis=1)
        ix0 = np.floor((tmin[:, 0] - self.origin[0]) / self.cell).astype(int)
        ix1 = np.floor((tmax[:, 0] - self.origin[0]) / self.cell).astype(int)
        iy0 = np.floor((tmin[:, 1] - self.origin[1]) / self.cell).astype(int)
        iy1 = np.floor((tmax[:, 1] - self.origin[1]) / self.cell).astype(int)
        for f in range(len(self.tris)):
            for ix in range(ix0[f], ix1[f] + 1):
                for iy in range(iy0[f], iy1[f] + 1):
                    buckets.setdefault((ix, iy), []).append(f)
        self.buckets = {k: np.asarray(v, dtype=np.int64) for k, v in buckets.items()}

    def _cell(self, x: float, y: float) -> tuple[int, int]:
        return (int(np.floor((x - self.origin[0]) / self.cell)),
                int(np.floor((y - self.origin[1]) / self.cell)))

    def inside(self, points: np.ndarray) -> np.ndarray:
        """points (N,3) -> bool (N,) flags, True = inside the closed surface."""
        pts = np.asarray(points, dtype=np.float64)
        out = np.zeros(len(pts), dtype=bool)
        jit = 1e-7 * (np.arange(len(pts)) % 17 + 1)
        for i, p in enumerate(pts):
            x, y, z = p[0] + jit[i], p[1] - jit[i], p[2]
            cand = self.buckets.get(self._cell(x, y))
            if cand is None or len(cand) == 0:
                continue
            t = self.tris[cand]
            v0 = t[:, 0]
            e1 = t[:, 1] - v0
            e2 = t[:, 2] - v0
            det = -e1[:, 0] * e2[:, 1] + e1[:, 1] * e2[:, 0]   # e1 . (D x e2), D=(0,0,1)
            ok = np.abs(det) > 1e-14
            if not ok.any():
                continue
            inv = 1.0 / det[ok]
            e1o, e2o, v0o = e1[ok], e2[ok], v0[ok]
            tvec = np.array([x, y, z]) - v0o
            u = (-tvec[:, 0] * e2o[:, 1] + tvec[:, 1] * e2o[:, 0]) * inv
            qvec = np.cross(tvec, e1o)
            v = qvec[:, 2] * inv
            tt = (e2o * qvec).sum(axis=1) * inv
            hit = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (tt > 1e-12)
            out[i] = bool(np.count_nonzero(hit) % 2 == 1)
        return out
