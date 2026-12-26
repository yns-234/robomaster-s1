"""Hyper-parameters for ``robomaster.vision_avoid`` (Batch 4b).

The actor is a CNN model over the on-board camera RGB (see ``env_cfg.py``); the
critic stays an MLP over the privileged low-dim observation.  This config backs
the optional PPO fine-tune stage after teacher-student distillation -- the
distillation entry point itself lives in ``tools/robomaster/train_vision_distill.py``
and does not consume this runner cfg.

CNN encoder (lightweight, ~10-20k conv params before the MLP head):
  Conv 3->16  k5 s2  -> Conv 16->32 k3 s2 -> Conv 32->32 k3 s2, ELU, flatten.
For the default 96x54 image the flattened CNN latent is 32*12*7 = 2688; the
MLP head maps it to the 3-d chassis velocity action.
"""

from __future__ import annotations

from mjlab.rl import RslRlOnPolicyRunnerCfg

from ..common.ppo import s1_ppo_baseline


#: CNN encoder config forwarded to ``rsl_rl.modules.CNN`` (flat dict applied to
#: every 2D observation group).
VISION_CNN_CFG: dict = {
    "output_channels": (16, 32, 32),
    "kernel_size": (5, 3, 3),
    "stride": (2, 2, 2),
    "padding": "zeros",
    "activation": "elu",
    "norm": "none",
    "max_pool": False,
    "global_pool": "none",
    "flatten": True,
}


def agent_cfg() -> RslRlOnPolicyRunnerCfg:
    """Build the PPO runner config for the 4b vision task.

    Actor: CNNModel over the camera RGB; critic: MLP over privileged low-dim.
    """
    cfg = s1_ppo_baseline(
        experiment_name="robomaster.vision_avoid",
        actor_hidden_dims=(256, 128, 64),
        critic_hidden_dims=(256, 128, 64),
        init_std=0.9,
        std_range=(0.35, 1.5),
        entropy_coef=0.03,
        learning_rate=1.0e-3,
        desired_kl=0.01,
        gamma=0.99,
        lam=0.95,
        num_learning_epochs=5,
        num_mini_batches=4,
        num_steps_per_env=24,
        # Vision distillation first; PPO fine-tune budget is kept conservative.
        max_iterations=400,
        save_interval=50,
    )
    cfg.actor.class_name = "CNNModel"
    cfg.actor.cnn_cfg = dict(VISION_CNN_CFG)
    return cfg


__all__ = ["VISION_CNN_CFG", "agent_cfg"]
