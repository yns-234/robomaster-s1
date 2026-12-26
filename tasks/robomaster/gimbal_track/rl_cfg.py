"""Hyper-parameters for ``robomaster.gimbal_track`` (Stage C teacher PPO)."""

from __future__ import annotations

from mjlab.rl import RslRlOnPolicyRunnerCfg

from ..common.ppo import s1_ppo_baseline


def agent_cfg() -> RslRlOnPolicyRunnerCfg:
    return s1_ppo_baseline(
        experiment_name="robomaster.gimbal_track",
        actor_hidden_dims=(128, 128, 64),
        critic_hidden_dims=(128, 128, 64),
        init_std=0.1,
        std_range=(0.03, 0.30),
        entropy_coef=0.005,
        learning_rate=5.0e-4,
        desired_kl=0.01,
        gamma=0.99,
        lam=0.95,
        num_learning_epochs=5,
        num_mini_batches=4,
        num_steps_per_env=24,
        max_iterations=300,
        save_interval=50,
    )
