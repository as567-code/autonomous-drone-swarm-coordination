#!/usr/bin/env python3
"""
Train a MAPPO policy for swarm coordination using simulated rollouts.

Usage:
    python -m scripts.train_policy --config config/swarm_config.yaml --episodes 1000
    python -m scripts.train_policy --checkpoint checkpoints/latest.pt --resume
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import torch
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MAPPO Policy Trainer")
    p.add_argument("--config", default="config/swarm_config.yaml")
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--checkpoint", default=None, help="Resume from checkpoint")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    p.add_argument("--save-interval", type=int, default=50)
    p.add_argument("--log-interval", type=int, default=10)
    return p.parse_args()


class SimpleSwarmEnv:
    """
    Lightweight vectorized environment for training MAPPO without SITL.

    Simulates N agents navigating to random waypoints in 2D+altitude,
    with reward for progress and penalties for collisions.
    """

    def __init__(self, num_agents: int = 20, obs_dim: int = 64,
                 action_dim: int = 3, dt: float = 0.1, max_steps: int = 200):
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.dt = dt
        self.max_steps = max_steps
        self._step = 0
        self._positions = np.zeros((num_agents, 3))
        self._targets = np.zeros((num_agents, 3))
        self._velocities = np.zeros((num_agents, 3))

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        self._step = 0
        self._positions = np.random.uniform(-100, 100, (self.num_agents, 3))
        self._positions[:, 2] = np.random.uniform(20, 50, self.num_agents)
        self._targets = np.random.uniform(-200, 200, (self.num_agents, 3))
        self._targets[:, 2] = np.random.uniform(20, 50, self.num_agents)
        self._velocities = np.zeros((self.num_agents, 3))
        obs = self._get_obs()
        global_state = self._get_global_state()
        return obs, global_state

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
        self._velocities = np.clip(actions * 15.0, -15, 15)
        self._positions += self._velocities * self.dt
        self._step += 1

        obs = self._get_obs()
        global_state = self._get_global_state()
        rewards = self._compute_rewards()
        dones = np.full(self.num_agents, self._step >= self.max_steps, dtype=np.float32)
        info = {"step": self._step}
        return obs, global_state, rewards, dones, info

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros((self.num_agents, self.obs_dim), dtype=np.float32)
        for i in range(self.num_agents):
            obs[i, 0:3] = self._positions[i] / 200.0
            obs[i, 3:6] = self._velocities[i] / 15.0
            obs[i, 6:9] = (self._targets[i] - self._positions[i]) / 200.0
            obs[i, 9] = 1.0 - self._step / self.max_steps
            nb_idx = 12
            for j in range(min(self.num_agents - 1, 17)):
                other = (i + j + 1) % self.num_agents
                if nb_idx + 2 < self.obs_dim:
                    obs[i, nb_idx:nb_idx + 3] = (
                        self._positions[other] - self._positions[i]
                    ) / 200.0
                    nb_idx += 3
        return obs

    def _get_global_state(self) -> np.ndarray:
        return self._get_obs().flatten()

    def _compute_rewards(self) -> np.ndarray:
        rewards = np.zeros(self.num_agents, dtype=np.float32)
        for i in range(self.num_agents):
            dist = np.linalg.norm(self._targets[i] - self._positions[i])
            rewards[i] = -dist / 200.0

            for j in range(self.num_agents):
                if i != j:
                    sep = np.linalg.norm(self._positions[j] - self._positions[i])
                    if sep < 5.0:
                        rewards[i] -= 2.0
                    elif sep < 10.0:
                        rewards[i] -= 0.5

            if dist < 5.0:
                rewards[i] += 5.0

        return rewards


def train(args: argparse.Namespace) -> None:
    config_path = Path(args.config)
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
    else:
        config = {}

    policy_cfg = config.get("policy", {})
    num_agents = config.get("swarm", {}).get("num_agents", 20)
    obs_dim = policy_cfg.get("obs_dim", 64)
    action_dim = policy_cfg.get("action_dim", 3)
    rollout_length = policy_cfg.get("rollout_length", 128)
    global_state_dim = obs_dim * num_agents

    from src.policy.experience_buffer import ExperienceBuffer
    from src.policy.mappo_trainer import MAPPOTrainer
    from src.policy.networks import PolicyNetwork, ValueNetwork

    device = args.device
    policy = PolicyNetwork(obs_dim=obs_dim, action_dim=action_dim,
                          hidden_dims=policy_cfg.get("hidden_dims", [256, 256, 128]))
    value_net = ValueNetwork(state_dim=global_state_dim,
                            hidden_dims=[512, 256])
    trainer = MAPPOTrainer(policy, value_net, config, device=device)

    if args.checkpoint:
        trainer.load_checkpoint(args.checkpoint)

    buffer = ExperienceBuffer(
        rollout_length=rollout_length,
        num_agents=num_agents,
        obs_dim=obs_dim,
        action_dim=action_dim,
        global_state_dim=global_state_dim,
        gamma=policy_cfg.get("gamma", 0.99),
        gae_lambda=policy_cfg.get("gae_lambda", 0.95),
        device=device,
    )

    env = SimpleSwarmEnv(num_agents=num_agents, obs_dim=obs_dim, action_dim=action_dim)
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Training MAPPO: %d agents, obs=%d, act=%d, device=%s",
                num_agents, obs_dim, action_dim, device)

    total_rewards = []

    for episode in range(1, args.episodes + 1):
        obs_np, gs_np = env.reset()
        buffer.reset()
        ep_reward = 0.0

        for step in range(rollout_length):
            obs_t = torch.tensor(obs_np, dtype=torch.float32, device=device)
            gs_t = torch.tensor(gs_np, dtype=torch.float32, device=device)

            with torch.no_grad():
                actions_t, log_probs_t = policy.get_action(obs_t)
                values_t = value_net(gs_t.unsqueeze(0)).expand(num_agents)

            actions_np = actions_t.cpu().numpy()
            obs_np, gs_np, rewards_np, dones_np, _ = env.step(actions_np)

            buffer.insert(
                obs=obs_t,
                global_state=gs_t,
                actions=actions_t,
                log_probs=log_probs_t,
                rewards=torch.tensor(rewards_np, dtype=torch.float32, device=device),
                dones=torch.tensor(dones_np, dtype=torch.float32, device=device),
                values=values_t,
            )
            ep_reward += rewards_np.mean()

        with torch.no_grad():
            last_gs = torch.tensor(gs_np, dtype=torch.float32, device=device)
            last_values = value_net(last_gs.unsqueeze(0)).expand(num_agents)

        buffer.compute_returns_and_advantages(last_values)
        metrics = trainer.update(buffer)
        total_rewards.append(ep_reward)

        if episode % args.log_interval == 0:
            avg_r = np.mean(total_rewards[-args.log_interval:])
            logger.info(
                "Episode %d/%d | Reward: %.2f | Policy Loss: %.4f | "
                "Value Loss: %.4f | Entropy: %.4f | KL: %.4f",
                episode, args.episodes, avg_r,
                metrics.policy_loss, metrics.value_loss,
                metrics.entropy, metrics.approx_kl,
            )

        if episode % args.save_interval == 0:
            path = ckpt_dir / f"mappo_ep{episode}.pt"
            trainer.save_checkpoint(path)

    final_path = ckpt_dir / "mappo_final.pt"
    trainer.save_checkpoint(final_path)
    logger.info("Training complete. Final checkpoint: %s", final_path)


if __name__ == "__main__":
    train(parse_args())
