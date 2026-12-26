import pathlib

def patch(path, old, new, count=1):
    p = pathlib.Path(path); t = p.read_text(encoding='utf-8')
    assert t.count(old) == count, (path, t.count(old))
    p.write_text(t.replace(old, new), encoding='utf-8'); print('patched', path)

# A. gimbal_track.py: normalised velocity term
p = 'tasks/robomaster/gimbal_track/mdp/gimbal_track.py'
t = pathlib.Path(p).read_text(encoding='utf-8')
old = '''def gimbal_joint_vel(
    env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    iy, ip = _gimbal_indices(asset)
    jv = asset.data.joint_vel
    return torch.stack((jv[:, iy], jv[:, ip]), dim=-1)
'''
new = old + '''

#: Velocity normalisation for the student proprio: peak target yaw rate is
#: ~2.4 rad/s (amplitude ~60 deg, period ~2.6 s) so 2.5 rad/s maps the sweep
#: to roughly [-1, 1].  Real S1 encoders report gimbal rate, so this stays
#: deployable (no privileged information).
_VEL_NORM = 2.5


def gimbal_joint_vel_norm(
    env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """Normalised gimbal joint velocities ``[N, 2]`` in roughly [-1, 1]."""
    return gimbal_joint_vel(env, asset_cfg) / _VEL_NORM
'''
assert t.count(old) == 1
pathlib.Path(p).write_text(t.replace(old, new), encoding='utf-8'); print('patched', p)

# B. env_cfg.py
p = 'tasks/robomaster/gimbal_track/env_cfg.py'
patch(p, "    gimbal_joint_vel,\n", "    gimbal_joint_vel,\n    gimbal_joint_vel_norm,\n")
patch(p, '''        "proprio": ObservationGroupCfg(
            terms={"gimbal_joint_pos": ObservationTermCfg(func=gimbal_joint_pos_norm)},
            concatenate_terms=True,
            enable_corruption=False,
        ),''', '''        # v4-vel: the student also gets the gimbal joint-rate reading (real S1
        # encoder feedback is position+velocity).  Without it the memoryless
        # policy can only implement a P law with one control step of delay
        # (~A*omega*dt = 6.6 deg tracking lag); the teacher (which sees
        # joint_vel) leads the target at 2.1 deg.  Order: [pos_yaw, pos_pitch,
        # vel_yaw, vel_pitch]; old proprio_dim=2 checkpoints slice the first 2.
        "proprio": ObservationGroupCfg(
            terms={
                "gimbal_joint_pos": ObservationTermCfg(func=gimbal_joint_pos_norm),
                "gimbal_joint_vel": ObservationTermCfg(func=gimbal_joint_vel_norm),
            },
            concatenate_terms=True,
            enable_corruption=False,
        ),''')

# C. vision_models.py: residual add uses only the first action_dim dims of proprio
p = 'tools/robomaster/vision_models.py'
patch(p, '''        out = self.head(z)
        if self.residual_proprio and proprio is not None:
            out = out + proprio.reshape(out.shape[0], -1).to(out.dtype)
        return out''', '''        out = self.head(z)
        if self.residual_proprio and proprio is not None:
            # proprio may carry extra non-position channels after the first two
            # (e.g. [pos_yaw, pos_pitch, vel_yaw, vel_pitch]); the residual is
            # added to the joint-position target only.
            out = out + proprio.reshape(out.shape[0], -1)[:, : out.shape[1]].to(out.dtype)
        return out''')

# D. train script: clip proprio to the model's proprio_dim at the call sites
p = 'tools/robomaster/train_gimbal_track_distill.py'
patch(p, '''def _proprio(obs) -> torch.Tensor | None:
    try:
        if "proprio" in obs.keys():
            return obs["proprio"]
    except Exception:
        pass
    return None
''', '''def _proprio(obs) -> torch.Tensor | None:
    try:
        if "proprio" in obs.keys():
            return obs["proprio"]
    except Exception:
        pass
    return None


def _clip_proprio(prop: torch.Tensor | None, student) -> torch.Tensor | None:
    """Keep only the first ``student.proprio_dim`` channels of the env proprio.

    The env now exposes 4 channels [pos_yaw, pos_pitch, vel_yaw, vel_pitch];
    checkpoints trained with proprio_dim=2 keep using the first two.
    """
    if prop is None:
        return None
    d = int(getattr(student, "proprio_dim", 0) or 0)
    if d and prop.shape[-1] > d:
        return prop[..., :d]
    return prop
''')
patch(p, '                act = student.act(obs["actor"], _proprio(obs))',
      '                act = student.act(obs["actor"], _clip_proprio(_proprio(obs), student))')
patch(p, '''                teacher_act = teacher_forward(teacher, obs["teacher"])
                prop = _proprio(obs)''', '''                teacher_act = teacher_forward(teacher, obs["teacher"])
                prop = _clip_proprio(_proprio(obs), student)''')

# E. eval_gimbal_track.py: clip proprio to the policy's proprio_dim
p = 'tools/robomaster/eval_gimbal_track.py'
patch(p, '''                prop = obs["proprio"] if "proprio" in obs.keys() else None
                act = policy.act(obs["actor"], prop)''', '''                prop = obs["proprio"] if "proprio" in obs.keys() else None
                _pd = int(getattr(policy, "proprio_dim", 0) or 0)
                if prop is not None and _pd and prop.shape[-1] > _pd:
                    prop = prop[..., :_pd]
                act = policy.act(obs["actor"], prop)''')
print('ALL OK')