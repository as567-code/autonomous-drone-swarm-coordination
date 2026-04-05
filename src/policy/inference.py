"""
PolicyInference: lightweight wrapper for running a trained policy at execution time.

Falls back to rule-based waypoint-following if no trained weights are available.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from src.core.drone_agent import DroneAgent, Position, Velocity
from src.policy.networks import PolicyNetwork

logger = logging.getLogger(__name__)


class PolicyInference:
    """
    Runs per-agent policy inference at the coordination tick rate.
    Outputs NED velocity commands for each drone.
    """

    def __init__(
        self,
        obs_dim: int = 64,
        action_dim: int = 3,
        hidden_dims: list[int] | None = None,
        max_speed: float = 15.0,
        device: str = "cpu",
    ):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.max_speed = max_speed
        self.device = torch.device(device)

        self.policy = PolicyNetwork(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_dims=hidden_dims or [256, 256, 128],
        ).to(self.device)
        self.policy.train(False)
        self._weights_loaded = False

    def load_weights(self, path: str | Path) -> bool:
        path = Path(path)
        if not path.exists():
            logger.warning("Policy weights not found: %s", path)
            return False
        try:
            checkpoint = torch.load(path, map_location=self.device, weights_only=True)
            if "policy_state_dict" in checkpoint:
                self.policy.load_state_dict(checkpoint["policy_state_dict"])
            else:
                self.policy.load_state_dict(checkpoint)
            self._weights_loaded = True
            logger.info("Policy weights loaded from %s", path)
            return True
        except Exception:
            logger.exception("Failed to load policy weights")
            return False

    @torch.no_grad()
    def get_action(
        self,
        agent: DroneAgent,
        neighbors: list[DroneAgent],
        target_waypoint: Optional[Position] = None,
    ) -> tuple[float, float, float]:
        """
        Compute velocity command (vx, vy, vz) in NED frame for the given agent.
        Falls back to rule-based if policy weights aren't loaded.
        """
        if not self._weights_loaded:
            return self._rule_based_action(agent, target_waypoint)

        obs = self._build_observation(agent, neighbors, target_waypoint)
        obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        action, _ = self.policy.get_action(obs_tensor, deterministic=True)
        action = action.squeeze(0).cpu().numpy()

        vx = float(np.clip(action[0], -1, 1) * self.max_speed)
        vy = float(np.clip(action[1], -1, 1) * self.max_speed)
        vz = float(np.clip(action[2], -1, 1) * self.max_speed * 0.5)
        return vx, vy, vz

    def _build_observation(
        self,
        agent: DroneAgent,
        neighbors: list[DroneAgent],
        target_wp: Optional[Position],
    ) -> np.ndarray:
        obs = np.zeros(self.obs_dim, dtype=np.float32)

        pos = agent.telemetry.position
        vel = agent.telemetry.velocity
        obs[0] = pos.lat
        obs[1] = pos.lon
        obs[2] = pos.relative_alt / 120.0
        obs[3] = vel.vx / self.max_speed
        obs[4] = vel.vy / self.max_speed
        obs[5] = vel.vz / self.max_speed

        if target_wp:
            obs[6] = (target_wp.lat - pos.lat) * 111_320 / 500.0
            obs[7] = (target_wp.lon - pos.lon) * 111_320 * math.cos(math.radians(pos.lat)) / 500.0
            obs[8] = (target_wp.alt - pos.alt) / 120.0

        obs[9] = agent.telemetry.battery_pct / 100.0
        obs[10] = agent.mission_progress
        obs[11] = agent.telemetry.heading_deg / 360.0

        max_neighbors = min(len(neighbors), 17)
        for i in range(max_neighbors):
            n = neighbors[i]
            base = 12 + i * 3
            if base + 2 < self.obs_dim:
                obs[base] = (n.telemetry.position.lat - pos.lat) * 111_320 / 500.0
                obs[base + 1] = (n.telemetry.position.lon - pos.lon) * 111_320 * math.cos(math.radians(pos.lat)) / 500.0
                obs[base + 2] = (n.telemetry.position.alt - pos.alt) / 120.0

        return obs

    @staticmethod
    def _rule_based_action(
        agent: DroneAgent,
        target_wp: Optional[Position],
        max_speed: float = 10.0,
        arrival_radius: float = 2.0,
    ) -> tuple[float, float, float]:
        """Simple proportional controller toward the target waypoint."""
        if target_wp is None:
            return 0.0, 0.0, 0.0

        pos = agent.telemetry.position
        dn = (target_wp.lat - pos.lat) * 111_320
        de = (target_wp.lon - pos.lon) * 111_320 * math.cos(math.radians(pos.lat))
        dd = target_wp.alt - pos.alt

        horiz_dist = math.sqrt(dn**2 + de**2)
        if horiz_dist < arrival_radius and abs(dd) < arrival_radius:
            return 0.0, 0.0, 0.0

        total_dist = math.sqrt(dn**2 + de**2 + dd**2)
        speed = min(max_speed, total_dist * 0.5)

        if total_dist > 0:
            vx = speed * dn / total_dist
            vy = speed * de / total_dist
            vz = speed * dd / total_dist
        else:
            vx = vy = vz = 0.0

        return vx, vy, vz
