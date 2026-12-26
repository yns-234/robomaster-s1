"""Lightweight PPO baseline constructor for RoboMaster S1 tasks.

Separate from `tasks/jumper/common/ppo.py` so S1 tasks never pull in the
hexapod symmetry transform or mutate Jumper's defaults.
"""

from __future__ import annotations

from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)

S1_HIDDEN_DIMS = (128, 128, 64)


def s1_ppo_baseline(
    experiment_name: str,
    *,
    actor_hidden_dims: tuple[int, ...] = S1_HIDDEN_DIMS,
    critic_hidden_dims: tuple[int, ...] = S1_HIDDEN_DIMS,
    activation: str = "elu",
    obs_normalization: bool = True,
    init_std: float = 0.8,
    std_type: str = "scalar",
    std_range: tuple[float, float] = (1e-6, 1e6),
    entropy_coef: float = 0.005,
    learning_rate: float = 1.0e-3,
    schedule: str = "adaptive",
    desired_kl: float = 0.01,
    gamma: float = 0.99,
    lam: float = 0.95,
    clip_param: float = 0.2,
    value_loss_coef: float = 1.0,
    use_clipped_value_loss: bool = True,
    num_learning_epochs: int = 5,
    num_mini_batches: int = 4,
    max_grad_norm: float = 1.0,
    num_steps_per_env: int = 24,
    max_iterations: int = 400,
    save_interval: int = 50,
) -> RslRlOnPolicyRunnerCfg:
    """Build an rsl_rl PPO config for an S1 task (symmetry disabled)."""
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=tuple(actor_hidden_dims),
            activation=activation,
            obs_normalization=obs_normalization,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": init_std,
                "std_type": std_type,
                "std_range": tuple(std_range),
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=tuple(critic_hidden_dims),
            activation=activation,
            obs_normalization=obs_normalization,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=value_loss_coef,
            use_clipped_value_loss=use_clipped_value_loss,
            clip_param=clip_param,
            entropy_coef=entropy_coef,
            num_learning_epochs=num_learning_epochs,
            num_mini_batches=num_mini_batches,
            learning_rate=learning_rate,
            schedule=schedule,
            gamma=gamma,
            lam=lam,
            desired_kl=desired_kl,
            max_grad_norm=max_grad_norm,
            symmetry_cfg=None,
        ),
        experiment_name=experiment_name,
        save_interval=save_interval,
        num_steps_per_env=num_steps_per_env,
        max_iterations=max_iterations,
    )


__all__ = ["S1_HIDDEN_DIMS", "s1_ppo_baseline"]
