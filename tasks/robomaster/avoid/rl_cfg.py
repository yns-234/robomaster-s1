"""Hyper-parameters for robomaster.avoid (Batch 4a)."""

from __future__ import annotations

from mjlab.rl import RslRlOnPolicyRunnerCfg

from ..common.ppo import s1_ppo_baseline


def agent_cfg() -> RslRlOnPolicyRunnerCfg:
    """Build the rsl_rl PPO config for robomaster.avoid."""
    return s1_ppo_baseline(
        experiment_name="robomaster.avoid",
        actor_hidden_dims=(256, 128, 64),
        critic_hidden_dims=(256, 128, 64),
        init_std=0.9,
        # v2.4 anti-collapse: keep a floor on the exploration std so the policy
        # cannot become deterministic before it has found the zig-zag path
        # (previous run: std 0.93 -> 0.31 by iter 133, goal=0, all timeout).
        std_range=(0.35, 1.5),
        entropy_coef=0.03,
        learning_rate=1.0e-3,
        desired_kl=0.01,
        gamma=0.99,
        lam=0.95,
        num_learning_epochs=5,
        num_mini_batches=4,
        num_steps_per_env=24,
        # Batch 4a-v2: fenced slalom corridor is harder than the v1 scatter
        # field -> train 800 iterations (was 600) with 4096 parallel envs.
        max_iterations=800,
        save_interval=50,
    )