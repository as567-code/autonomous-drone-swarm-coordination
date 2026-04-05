"""
CollisionAvoidance: reactive collision avoidance using artificial potential fields.

Generates repulsive velocity corrections that override policy commands
when drones get dangerously close to each other.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Optional

from src.core.drone_agent import DroneAgent, Position

logger = logging.getLogger(__name__)


@dataclass
class AvoidanceCommand:
    system_id: int
    dvx: float
    dvy: float
    dvz: float
    urgency: float  # 0.0 - 1.0


class CollisionAvoidance:
    """
    Potential-field-based reactive collision avoidance.

    Generates repulsive vectors when agents come within the avoidance
    radius. Force strength increases inversely with distance squared.
    """

    def __init__(
        self,
        avoidance_radius_m: float = 8.0,
        min_separation_m: float = 5.0,
        repulsion_gain: float = 2.0,
        max_correction_speed: float = 5.0,
        vertical_weight: float = 0.5,
    ):
        self.avoidance_radius = avoidance_radius_m
        self.min_separation = min_separation_m
        self.repulsion_gain = repulsion_gain
        self.max_correction = max_correction_speed
        self.vertical_weight = vertical_weight

    def check(
        self,
        agents: dict[int, DroneAgent],
        telemetry: Any = None,
    ) -> list[dict[str, Any]]:
        """
        Interface for SwarmCoordinator safety checks.
        Returns violation dicts for agents requiring emergency action.
        """
        violations = []
        agent_list = list(agents.values())
        for i, a in enumerate(agent_list):
            for j in range(i + 1, len(agent_list)):
                b = agent_list[j]
                dist = a.telemetry.position.distance_to(b.telemetry.position)
                if dist < self.min_separation:
                    violations.append({
                        "system_id": a.system_id,
                        "type": "separation_violation",
                        "other_id": b.system_id,
                        "distance_m": dist,
                        "action": "avoid",
                    })
        return violations

    def compute_avoidance(
        self,
        agent: DroneAgent,
        others: list[DroneAgent],
    ) -> Optional[AvoidanceCommand]:
        """
        Compute repulsive velocity correction for one agent.
        Returns None if no correction needed.
        """
        total_fx, total_fy, total_fz = 0.0, 0.0, 0.0
        max_urgency = 0.0

        pos = agent.telemetry.position
        for other in others:
            if other.system_id == agent.system_id:
                continue

            opos = other.telemetry.position
            dist = pos.distance_to(opos)

            if dist >= self.avoidance_radius or dist < 0.01:
                continue

            urgency = 1.0 - (dist / self.avoidance_radius)
            max_urgency = max(max_urgency, urgency)

            dn = (pos.lat - opos.lat) * 111_320
            de = (pos.lon - opos.lon) * 111_320 * math.cos(math.radians(pos.lat))
            dd = pos.alt - opos.alt

            norm = math.sqrt(dn**2 + de**2 + dd**2)
            if norm < 0.01:
                dn, de, dd = 1.0, 0.0, 0.5
                norm = math.sqrt(dn**2 + de**2 + dd**2)

            force_mag = self.repulsion_gain / (dist * dist)
            total_fx += force_mag * dn / norm
            total_fy += force_mag * de / norm
            total_fz += force_mag * dd / norm * self.vertical_weight

        if max_urgency < 0.01:
            return None

        magnitude = math.sqrt(total_fx**2 + total_fy**2 + total_fz**2)
        if magnitude > self.max_correction:
            scale = self.max_correction / magnitude
            total_fx *= scale
            total_fy *= scale
            total_fz *= scale

        return AvoidanceCommand(
            system_id=agent.system_id,
            dvx=total_fx, dvy=total_fy, dvz=total_fz,
            urgency=max_urgency,
        )

    def compute_all_avoidance(
        self, agents: dict[int, DroneAgent]
    ) -> dict[int, AvoidanceCommand]:
        """Compute avoidance commands for all agents."""
        agent_list = list(agents.values())
        commands: dict[int, AvoidanceCommand] = {}
        for agent in agent_list:
            cmd = self.compute_avoidance(agent, agent_list)
            if cmd is not None:
                commands[agent.system_id] = cmd
        return commands
