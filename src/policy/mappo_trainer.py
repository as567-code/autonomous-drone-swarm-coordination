"""
MAPPOTrainer: Multi-Agent PPO with Centralized Training, Decentralized Execution.

Implements:
- Clipped PPO objective for the policy
- Clipped value function loss for the critic
- Entropy bonus for exploration
- GAE advantage estimation
- Checkpoint save/load
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from torch.optim import Adam

from src.policy.experience_buffer import ExperienceBuffer
from src.policy.networks import PolicyNetwork, ValueNetwork

logger = logging.getLogger(__name__)


@dataclass
class TrainingMetrics:
    epoch: int = 0
    policy_loss: float = 0.0
    value_loss: float = 0.0
    entropy: float = 0.0
    approx_kl: float = 0.0
    clip_fraction: float = 0.0
    total_loss: float = 0.0


class MAPPOTrainer:
    """
    MAPPO training loop with centralized critic and decentralised actor.
    """

    def __init__(
        self,
        policy: PolicyNetwork,
        value_net: ValueNetwork,
        config: dict[str, Any],
        device: str = "cpu",
    ):
        self.policy = policy.to(device)
        self.value_net = value_net.to(device)
        self.device = torch.device(device)

        cfg = config.get("policy", {})
        self.lr = cfg.get("learning_rate", 3e-4)
        self.clip_epsilon = cfg.get("clip_epsilon", 0.2)
        self.entropy_coeff = cfg.get("entropy_coeff", 0.01)
        self.value_loss_coeff = cfg.get("value_loss_coeff", 0.5)
        self.max_grad_norm = cfg.get("max_grad_norm", 0.5)
        self.num_epochs = cfg.get("num_epochs", 10)
        self.batch_size = cfg.get("batch_size", 512)

        self.policy_optimizer = Adam(self.policy.parameters(), lr=self.lr, eps=1e-5)
        self.value_optimizer = Adam(self.value_net.parameters(), lr=self.lr, eps=1e-5)

        self._total_updates = 0
        self._metrics_history: list[TrainingMetrics] = []

    def update(self, buffer: ExperienceBuffer) -> TrainingMetrics:
        """Run num_epochs of PPO updates on the buffer data."""
        aggregate = TrainingMetrics()
        num_batches = 0

        for epoch in range(self.num_epochs):
            batches = buffer.get_batches(self.batch_size)
            for batch in batches:
                metrics = self._update_step(batch)
                aggregate.policy_loss += metrics.policy_loss
                aggregate.value_loss += metrics.value_loss
                aggregate.entropy += metrics.entropy
                aggregate.approx_kl += metrics.approx_kl
                aggregate.clip_fraction += metrics.clip_fraction
                aggregate.total_loss += metrics.total_loss
                num_batches += 1

        if num_batches > 0:
            for field_name in ("policy_loss", "value_loss", "entropy",
                              "approx_kl", "clip_fraction", "total_loss"):
                setattr(aggregate, field_name,
                        getattr(aggregate, field_name) / num_batches)

        self._total_updates += 1
        aggregate.epoch = self._total_updates
        self._metrics_history.append(aggregate)
        return aggregate

    def _update_step(self, batch) -> TrainingMetrics:
        obs = batch.observations.to(self.device)
        global_states = batch.global_states.to(self.device)
        actions = batch.actions.to(self.device)
        old_log_probs = batch.log_probs.to(self.device)
        returns = batch.returns.to(self.device)
        advantages = batch.advantages.to(self.device)
        old_values = batch.values.to(self.device)

        new_log_probs, entropy = self.policy.evaluate_actions(obs, actions)
        ratio = torch.exp(new_log_probs - old_log_probs)

        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        new_values = self.value_net(global_states)
        value_clipped = old_values + torch.clamp(
            new_values - old_values, -self.clip_epsilon, self.clip_epsilon
        )
        value_loss1 = (new_values - returns) ** 2
        value_loss2 = (value_clipped - returns) ** 2
        value_loss = 0.5 * torch.max(value_loss1, value_loss2).mean()

        entropy_loss = -entropy.mean()

        total_loss = (
            policy_loss
            + self.value_loss_coeff * value_loss
            + self.entropy_coeff * entropy_loss
        )

        self.policy_optimizer.zero_grad()
        self.value_optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
        nn.utils.clip_grad_norm_(self.value_net.parameters(), self.max_grad_norm)
        self.policy_optimizer.step()
        self.value_optimizer.step()

        with torch.no_grad():
            approx_kl = ((ratio - 1) - ratio.log()).mean().item()
            clip_frac = ((ratio - 1.0).abs() > self.clip_epsilon).float().mean().item()

        return TrainingMetrics(
            policy_loss=policy_loss.item(),
            value_loss=value_loss.item(),
            entropy=-entropy_loss.item(),
            approx_kl=approx_kl,
            clip_fraction=clip_frac,
            total_loss=total_loss.item(),
        )

    def save_checkpoint(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "policy_state_dict": self.policy.state_dict(),
            "value_net_state_dict": self.value_net.state_dict(),
            "policy_optimizer": self.policy_optimizer.state_dict(),
            "value_optimizer": self.value_optimizer.state_dict(),
            "total_updates": self._total_updates,
        }, path)
        logger.info("Checkpoint saved: %s", path)

    def load_checkpoint(self, path: str | Path) -> None:
        path = Path(path)
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.value_net.load_state_dict(checkpoint["value_net_state_dict"])
        self.policy_optimizer.load_state_dict(checkpoint["policy_optimizer"])
        self.value_optimizer.load_state_dict(checkpoint["value_optimizer"])
        self._total_updates = checkpoint.get("total_updates", 0)
        logger.info("Checkpoint loaded: %s (update %d)", path, self._total_updates)

    @property
    def metrics_history(self) -> list[TrainingMetrics]:
        return list(self._metrics_history)
