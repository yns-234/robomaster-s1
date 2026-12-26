"""Hyper-parameters for the Stage-B hard low-dim teacher (``robomaster.vision_avoid_hard``).

The teacher PPO run consumes the privileged low-dim vector (33-d actor / 36-d
critic); the vision CNN student is trained separately by
``tools/robomaster/train_vision_distill_hard.py``.  This runner config backs the
teacher PPO stage only.
"""

from __future__ import annotations

from mjlab.rl import RslRlOnPolicyRunnerCfg

from ..common.ppo import s1_ppo_baseline


def agent_cfg() -> RslRlOnPolicyRunnerCfg:
    """Build the rsl_rl PPO config for the hard-course low-dim teacher."""
    return s1_ppo_baseline(
        experiment_name="robomaster.vision_avoid_hard",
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
        # Longer, harder seven-obstacle course: budget 800 iterations; the run
        # continues / resumes until the hard eval thresholds are met.
        max_iterations=800,
        save_interval=50,
    )


__all__ = ["agent_cfg"]
