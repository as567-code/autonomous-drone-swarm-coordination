"""
Neural network architectures for Multi-Agent PPO (MAPPO).

PolicyNetwork (actor): per-agent, maps local observation -> action distribution
ValueNetwork (critic): centralized, maps global state -> scalar value estimate
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal


def _build_mlp(
    input_dim: int,
    hidden_dims: list[int],
    output_dim: int,
    activation: type[nn.Module] = nn.Tanh,
    output_activation: type[nn.Module] | None = None,
    use_layer_norm: bool = True,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = input_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        if use_layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(activation())
        prev = h
    layers.append(nn.Linear(prev, output_dim))
    if output_activation is not None:
        layers.append(output_activation())
    return nn.Sequential(*layers)


class PolicyNetwork(nn.Module):
    """
    Gaussian policy that outputs mean and log_std for continuous actions.

    Observation: [position(3), velocity(3), relative_neighbors(k*3),
                  mission_state(m), battery(1), ...] -> dim = obs_dim
    Action: [dvx, dvy, dvz] (velocity delta commands in NED frame)
    """

    def __init__(
        self,
        obs_dim: int = 64,
        action_dim: int = 3,
        hidden_dims: list[int] | None = None,
        log_std_init: float = -0.5,
    ):
        super().__init__()
        hidden_dims = hidden_dims or [256, 256, 128]
        self.mean_net = _build_mlp(obs_dim, hidden_dims, action_dim, activation=nn.Tanh)
        self.log_std = nn.Parameter(torch.full((action_dim,), log_std_init))

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.mean_net(obs)
        std = self.log_std.exp().expand_as(mean)
        return mean, std

    def get_distribution(self, obs: torch.Tensor) -> Normal:
        mean, std = self.forward(obs)
        return Normal(mean, std)

    def get_action(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dist = self.get_distribution(obs)
        if deterministic:
            action = dist.mean
        else:
            action = dist.rsample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dist = self.get_distribution(obs)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy


class ValueNetwork(nn.Module):
    """
    Centralized value function.

    In CTDE, the critic sees global state (all agent observations concatenated)
    during training but is not used at execution time.
    """

    def __init__(
        self,
        state_dim: int = 1280,
        hidden_dims: list[int] | None = None,
    ):
        super().__init__()
        hidden_dims = hidden_dims or [512, 256]
        self.value_net = _build_mlp(state_dim, hidden_dims, 1, activation=nn.Tanh)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.value_net(state).squeeze(-1)
