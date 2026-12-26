"""Hyper-parameters for robomaster.flat."""

from __future__ import annotations

from mjlab.rl import RslRlOnPolicyRunnerCfg

from ..common.ppo import s1_ppo_baseline


def agent_cfg() -> RslRlOnPolicyRunnerCfg:
    """Build the rsl_rl PPO config for robomaster.flat."""
    return s1_ppo_baseline(
        experiment_name="robomaster.flat",
        actor_hidden_dims=(128, 128, 64),
        critic_hidden_dims=(128, 128, 64),
        init_std=0.8,
        entropy_coef=0.005,
        learning_rate=1.0e-3,
        desired_kl=0.01,
        gamma=0.99,
        lam=0.95,
        num_learning_epochs=5,
        num_mini_batches=4,
        num_steps_per_env=24,
        # Batch 2: raised from 400 to 600 iterations for the realistic env;
        # train with `--num_envs 16384` (16k parallel robots, ~2.65 s/iter on
        # the RTX 4060 Laptop 8 GB, ~26 min total).
        max_iterations=600,
        save_interval=50,
    )
