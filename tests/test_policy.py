"""Tests for PyTorch policy networks, experience buffer, and MAPPO trainer."""

from __future__ import annotations

import pytest
import torch

from src.policy.networks import PolicyNetwork, ValueNetwork
from src.policy.experience_buffer import ExperienceBuffer
from src.policy.mappo_trainer import MAPPOTrainer


class TestPolicyNetwork:
    def test_output_shape(self):
        net = PolicyNetwork(obs_dim=64, action_dim=3)
        obs = torch.randn(8, 64)
        mean, std = net(obs)
        assert mean.shape == (8, 3)
        assert std.shape == (8, 3)

    def test_get_action(self):
        net = PolicyNetwork(obs_dim=64, action_dim=3)
        obs = torch.randn(4, 64)
        action, log_prob = net.get_action(obs)
        assert action.shape == (4, 3)
        assert log_prob.shape == (4,)

    def test_deterministic_action(self):
        net = PolicyNetwork(obs_dim=64, action_dim=3)
        obs = torch.randn(1, 64)
        a1, _ = net.get_action(obs, deterministic=True)
        a2, _ = net.get_action(obs, deterministic=True)
        assert torch.allclose(a1, a2)

    def test_evaluate_actions(self):
        net = PolicyNetwork(obs_dim=64, action_dim=3)
        obs = torch.randn(8, 64)
        actions = torch.randn(8, 3)
        log_probs, entropy = net.evaluate_actions(obs, actions)
        assert log_probs.shape == (8,)
        assert entropy.shape == (8,)
        assert (entropy > 0).all()


class TestValueNetwork:
    def test_output_shape(self):
        net = ValueNetwork(state_dim=1280)
        state = torch.randn(4, 1280)
        values = net(state)
        assert values.shape == (4,)


class TestExperienceBuffer:
    def test_insert_and_reset(self):
        buf = ExperienceBuffer(
            rollout_length=10, num_agents=5, obs_dim=64,
            action_dim=3, global_state_dim=320,
        )
        for _ in range(10):
            buf.insert(
                obs=torch.randn(5, 64),
                global_state=torch.randn(320),
                actions=torch.randn(5, 3),
                log_probs=torch.randn(5),
                rewards=torch.randn(5),
                dones=torch.zeros(5),
                values=torch.randn(5),
            )
        assert buf._full is True
        buf.reset()
        assert buf._ptr == 0
        assert buf._full is False

    def test_gae_computation(self):
        buf = ExperienceBuffer(
            rollout_length=5, num_agents=2, obs_dim=8,
            action_dim=2, global_state_dim=16,
        )
        for _ in range(5):
            buf.insert(
                obs=torch.randn(2, 8),
                global_state=torch.randn(16),
                actions=torch.randn(2, 2),
                log_probs=torch.randn(2),
                rewards=torch.ones(2),
                dones=torch.zeros(2),
                values=torch.zeros(2),
            )
        buf.compute_returns_and_advantages(torch.zeros(2))
        assert buf.advantages.abs().sum() > 0
        assert buf.returns.abs().sum() > 0

    def test_batch_generation(self):
        buf = ExperienceBuffer(
            rollout_length=10, num_agents=4, obs_dim=16,
            action_dim=2, global_state_dim=64,
        )
        for _ in range(10):
            buf.insert(
                obs=torch.randn(4, 16),
                global_state=torch.randn(64),
                actions=torch.randn(4, 2),
                log_probs=torch.randn(4),
                rewards=torch.randn(4),
                dones=torch.zeros(4),
                values=torch.randn(4),
            )
        buf.compute_returns_and_advantages(torch.zeros(4))
        batches = buf.get_batches(batch_size=8)
        assert len(batches) > 0
        assert batches[0].observations.shape[1] == 16


class TestMAPPOTrainer:
    def test_single_update(self):
        obs_dim, action_dim, num_agents = 16, 2, 4
        global_state_dim = obs_dim * num_agents
        policy = PolicyNetwork(obs_dim=obs_dim, action_dim=action_dim,
                             hidden_dims=[32, 32])
        value_net = ValueNetwork(state_dim=global_state_dim, hidden_dims=[32])
        config = {"policy": {"num_epochs": 2, "batch_size": 8}}
        trainer = MAPPOTrainer(policy, value_net, config)

        buf = ExperienceBuffer(
            rollout_length=10, num_agents=num_agents, obs_dim=obs_dim,
            action_dim=action_dim, global_state_dim=global_state_dim,
        )
        for _ in range(10):
            obs = torch.randn(num_agents, obs_dim)
            gs = torch.randn(global_state_dim)
            with torch.no_grad():
                actions, lp = policy.get_action(obs)
                vals = value_net(gs.unsqueeze(0)).expand(num_agents)
            buf.insert(obs, gs, actions, lp, torch.randn(num_agents),
                      torch.zeros(num_agents), vals)

        buf.compute_returns_and_advantages(torch.zeros(num_agents))
        metrics = trainer.update(buf)
        assert metrics.epoch == 1
        assert metrics.policy_loss != 0
