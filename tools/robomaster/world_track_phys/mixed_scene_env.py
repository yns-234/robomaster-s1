"""Mixed-scene vector env: concatenate independent SceneV2VecEnv groups (additive).

Round-4 answer to the sweep finding that a single-scene policy does not fully
generalize to the hardest gauntlets (s4 gravel / s6 dynamic). Each scene keeps
its own physics copies; the trainer sees one flat vec env with the same
contract (.lanes / .num_envs / .reset / .step / .close / .proprio_obs).
"""
from __future__ import annotations

import numpy as np

from phys_scenes_v2 import SceneV2VecEnv
from motor_model import MotorConfig
from camera_model import CameraConfig


class MixedSceneVecEnv:
    def __init__(self, scene_ids, envs_per_scene: int, seed: int = 2026,
                 render_camera: bool = False,
                 motor: MotorConfig | None = None, camera: CameraConfig | None = None,
                 random_spawn: bool = False):
        self.scene_ids = list(scene_ids)
        self.random_spawn = random_spawn
        self._spawn_rng = np.random.default_rng(seed + 777)
        self.envs = [
            SceneV2VecEnv(scene_id=s, num_envs=envs_per_scene, seed=seed + 1000 * i,
                          render_camera=render_camera, motor=motor, camera=camera)
            for i, s in enumerate(self.scene_ids)
        ]
        self.lanes = [ln for e in self.envs for ln in e.lanes]
        self.num_envs = sum(e.num_envs for e in self.envs)
        self.obs_dim = 23
        self.proprio_dim = 12
        self.action_dim = 5

    def reset(self):
        obs = [e.reset() for e in self.envs]
        if self.random_spawn:
            # Cover the whole track (both curves) instead of always spawning at s~0.1:
            # long-horizon diagnosis showed curve sections were under-trained.
            obs = []
            for e in self.envs:
                rows = []
                for ln in e.lanes:
                    s0 = float(self._spawn_rng.uniform(0.05, ln.track.P - 0.05))
                    rows.append(ln.reset(spawn_s=s0))
                obs.append(np.stack(rows, axis=0))
        return np.concatenate(obs, axis=0)

    def step(self, actions):
        obs_l, rew_l, done_l, info_l = [], [], [], []
        off = 0
        for e in self.envs:
            a = actions[off:off + e.num_envs]
            off += e.num_envs
            o, r, d, i = e.step(a)
            obs_l.append(o)
            rew_l.append(r)
            done_l.append(d)
            info_l.extend(i)
        return (np.concatenate(obs_l, axis=0), np.concatenate(rew_l, axis=0),
                np.concatenate(done_l, axis=0), info_l)

    def proprio_obs(self):
        return np.concatenate([e.proprio_obs() for e in self.envs], axis=0)

    def close(self):
        for e in self.envs:
            e.close()