"""
ExperienceBuffer: per-agent rollout storage for on-policy MAPPO training.

Stores trajectories (obs, actions, log_probs, rewards, dones, values)
and computes GAE advantages for PPO updates.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class RolloutData:
    """A single training batch extracted from the buffer."""
    observations: torch.Tensor
    global_states: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor
    values: torch.Tensor


class ExperienceBuffer:
    """
    Fixed-length rollout buffer for multi-agent trajectories.

    Shape convention:
    - observations:  (rollout_length, num_agents, obs_dim)
    - global_states: (rollout_length, global_state_dim)
    - actions:       (rollout_length, num_agents, action_dim)
    - log_probs:     (rollout_length, num_agents)
    - rewards:       (rollout_length, num_agents)
    - dones:         (rollout_length, num_agents)
    - values:        (rollout_length, num_agents)
    """

    def __init__(
        self,
        rollout_length: int,
        num_agents: int,
        obs_dim: int,
        action_dim: int,
        global_state_dim: int,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        device: str = "cpu",
    ):
        self.rollout_length = rollout_length
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.global_state_dim = global_state_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.device = torch.device(device)

        self._ptr = 0
        self._full = False

        self.observations = torch.zeros(rollout_length, num_agents, obs_dim, device=self.device)
        self.global_states = torch.zeros(rollout_length, global_state_dim, device=self.device)
        self.actions = torch.zeros(rollout_length, num_agents, action_dim, device=self.device)
        self.log_probs = torch.zeros(rollout_length, num_agents, device=self.device)
        self.rewards = torch.zeros(rollout_length, num_agents, device=self.device)
        self.dones = torch.zeros(rollout_length, num_agents, device=self.device)
        self.values = torch.zeros(rollout_length, num_agents, device=self.device)

        self.returns = torch.zeros(rollout_length, num_agents, device=self.device)
        self.advantages = torch.zeros(rollout_length, num_agents, device=self.device)

    def insert(
        self,
        obs: torch.Tensor,
        global_state: torch.Tensor,
        actions: torch.Tensor,
        log_probs: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        idx = self._ptr % self.rollout_length
        self.observations[idx] = obs
        self.global_states[idx] = global_state
        self.actions[idx] = actions
        self.log_probs[idx] = log_probs
        self.rewards[idx] = rewards
        self.dones[idx] = dones
        self.values[idx] = values
        self._ptr += 1
        if self._ptr >= self.rollout_length:
            self._full = True

    def compute_returns_and_advantages(
        self, last_values: torch.Tensor
    ) -> None:
        """Compute GAE-Lambda advantages and discounted returns."""
        gae = torch.zeros(self.num_agents, device=self.device)
        length = min(self._ptr, self.rollout_length)

        for t in reversed(range(length)):
            if t == length - 1:
                next_values = last_values
                next_non_terminal = 1.0 - self.dones[t]
            else:
                next_values = self.values[t + 1]
                next_non_terminal = 1.0 - self.dones[t]

            delta = (
                self.rewards[t]
                + self.gamma * next_values * next_non_terminal
                - self.values[t]
            )
            gae = delta + self.gamma * self.gae_lambda * next_non_terminal * gae
            self.advantages[t] = gae
            self.returns[t] = gae + self.values[t]

    def get_batches(
        self, batch_size: int, normalize_advantages: bool = True
    ) -> list[RolloutData]:
        """Yield shuffled mini-batches for PPO update epochs."""
        length = min(self._ptr, self.rollout_length)
        total = length * self.num_agents

        obs_flat = self.observations[:length].reshape(total, self.obs_dim)
        gs_flat = self.global_states[:length].unsqueeze(1).expand(
            -1, self.num_agents, -1
        ).reshape(total, self.global_state_dim)
        act_flat = self.actions[:length].reshape(total, self.action_dim)
        lp_flat = self.log_probs[:length].reshape(total)
        ret_flat = self.returns[:length].reshape(total)
        adv_flat = self.advantages[:length].reshape(total)
        val_flat = self.values[:length].reshape(total)

        if normalize_advantages:
            adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)

        indices = torch.randperm(total, device=self.device)
        batches: list[RolloutData] = []
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            idx = indices[start:end]
            batches.append(RolloutData(
                observations=obs_flat[idx],
                global_states=gs_flat[idx],
                actions=act_flat[idx],
                log_probs=lp_flat[idx],
                returns=ret_flat[idx],
                advantages=adv_flat[idx],
                values=val_flat[idx],
            ))
        return batches

    def reset(self) -> None:
        self._ptr = 0
        self._full = False
