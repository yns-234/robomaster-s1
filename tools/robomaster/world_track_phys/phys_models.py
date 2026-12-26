"""Neural network models for real-physics teacher PPO and deployable vision student."""

from __future__ import annotations

import torch
import torch.nn as nn


class RunningNorm(nn.Module):
    """Online mean/std normalizer frozen during inference and baked into ONNX."""

    def __init__(self, dim: int, clip: float = 5.0) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip = clip

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        b_mean = x.mean(dim=0)
        b_var = x.var(dim=0, unbiased=False)
        b_count = float(x.shape[0])
        delta = b_mean - self.mean
        tot = self.count + b_count
        self.mean.copy_(self.mean + delta * (b_count / tot))
        m_a = self.var * self.count
        m_b = b_var * b_count
        m2 = m_a + m_b + delta.pow(2) * (self.count * b_count / tot)
        self.var.copy_(m2 / tot)
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        std = torch.sqrt(self.var.clamp(min=1e-6))
        return ((x - self.mean) / std).clamp(-self.clip, self.clip)


class PhysTeacherActorCritic(nn.Module):
    """Privileged-state PPO actor-critic for real-physics S1 v5."""

    def __init__(self, obs_dim: int = 23, act_dim: int = 5, hidden: tuple[int, ...] = (128, 128, 64)) -> None:
        super().__init__()
        self.obs_norm = RunningNorm(obs_dim)
        layers_a: list[nn.Module] = []
        d = obs_dim
        for h in hidden:
            layers_a.extend([nn.Linear(d, h), nn.ELU()])
            d = h
        layers_a.append(nn.Linear(d, act_dim))
        self.actor_net = nn.Sequential(*layers_a)

        layers_c: list[nn.Module] = []
        d = obs_dim
        for h in hidden:
            layers_c.extend([nn.Linear(d, h), nn.ELU()])
            d = h
        layers_c.append(nn.Linear(d, 1))
        self.critic_net = nn.Sequential(*layers_c)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor_net(self.obs_norm(obs)))

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        x = self.obs_norm(obs)
        mean = torch.tanh(self.actor_net(x))
        std = self.log_std.exp().clamp(0.05, 1.0)
        dist = torch.distributions.Normal(mean, std)
        if action is None:
            action = dist.sample().clamp(-1.0, 1.0)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic_net(x).squeeze(-1)
        return action, log_prob, entropy, value


class PhysTeacherExportWrapper(nn.Module):
    """ONNX-exportable deterministic teacher actor `[obs] -> [action]`."""

    def __init__(self, ac: PhysTeacherActorCritic) -> None:
        super().__init__()
        self.obs_norm = ac.obs_norm
        self.actor_net = ac.actor_net

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor_net(self.obs_norm(obs)))


class PhysVisionStudent(nn.Module):
    """Deployable vision-conditioned policy for real S1.

    Inputs (zero privileged info):
      - `img`     : [B, 3, 72, 128] float32 in [0, 1] (onboard camera RGB)
      - `proto`   : [B, 32] L2-normalized target prototype from AppearanceEncoder
      - `proprio` : [B, 12] gimbal encoder pos/vel + IMU gyro/tilt + prev chassis act
    Output:
      - `action`  : [B, 5] in [-1, 1]
    """

    def __init__(self, proto_dim: int = 32, proprio_dim: int = 12, act_dim: int = 5) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.ReLU(inplace=True),   # 36x64
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(inplace=True),  # 18x32
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.ReLU(inplace=True),  # 9x16
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.ReLU(inplace=True),  # 5x8
        )
        # Spatial feature -> appearance-modulated spatial attention pooling (keypoint-like).
        self.proto_proj = nn.Linear(proto_dim, 64)
        self.spatial_pool = nn.Sequential(nn.AdaptiveAvgPool2d((3, 5)), nn.Flatten())  # 64*15=960 -> compact
        self.feat_fc = nn.Sequential(nn.Linear(64 * 15, 128), nn.ELU())
        self.head = nn.Sequential(
            nn.Linear(128 + proto_dim + proprio_dim, 128), nn.ELU(),
            nn.Linear(128, 64), nn.ELU(),
            nn.Linear(64, act_dim),
        )

    def forward(self, img: torch.Tensor, proto: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        fmap = self.cnn(img)
        gate = torch.sigmoid(self.proto_proj(proto)).unsqueeze(-1).unsqueeze(-1)
        fmap = fmap * (0.5 + gate)
        vis = self.feat_fc(self.spatial_pool(fmap))
        h = torch.cat([vis, proto, proprio], dim=-1)
        return torch.tanh(self.head(h))


__all__ = [
    "PhysTeacherActorCritic",
    "PhysTeacherExportWrapper",
    "PhysVisionStudent",
    "RunningNorm",
]
