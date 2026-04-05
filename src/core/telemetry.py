"""
TelemetryAggregator: collects and exposes real-time telemetry across the swarm.

Subscribes to MAVLink messages and routes updates to corresponding DroneAgents,
while maintaining a swarm-wide telemetry snapshot for the dashboard and safety systems.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.comms.mavlink_bridge import MAVLinkBridge, MAVLinkMessage
    from src.core.drone_agent import DroneAgent

logger = logging.getLogger(__name__)


@dataclass
class SwarmTelemetry:
    """Aggregate snapshot of swarm-wide telemetry."""
    num_agents: int = 0
    num_alive: int = 0
    num_armed: int = 0
    num_navigating: int = 0
    avg_battery_pct: float = 100.0
    min_battery_pct: float = 100.0
    min_separation_m: float = float("inf")
    mission_completion_pct: float = 0.0
    active_faults: int = 0
    timestamp: float = field(default_factory=time.time)


class TelemetryAggregator:
    """
    Central telemetry collector.

    Hooks into the MAVLink bridge to capture GLOBAL_POSITION_INT,
    SYS_STATUS, GPS_RAW_INT, and HEARTBEAT messages, then dispatches
    updates to the relevant DroneAgent.
    """

    SUBSCRIBED_TYPES = frozenset([
        "GLOBAL_POSITION_INT",
        "SYS_STATUS",
        "GPS_RAW_INT",
        "HEARTBEAT",
    ])

    def __init__(self, bridge: MAVLinkBridge, agents: dict[int, DroneAgent]):
        self._bridge = bridge
        self._agents = agents
        self._snapshot = SwarmTelemetry()
        self._message_count = 0

    @property
    def snapshot(self) -> SwarmTelemetry:
        return self._snapshot

    def start(self) -> None:
        for msg_type in self.SUBSCRIBED_TYPES:
            self._bridge.on_message(msg_type, self._on_message)
        logger.info("TelemetryAggregator started for %d agents", len(self._agents))

    def _on_message(self, msg: MAVLinkMessage) -> None:
        agent = self._agents.get(msg.system_id)
        if agent is None:
            return
        agent.update_telemetry_from_message(msg.msg_type, msg.payload)
        self._message_count += 1

    def compute_snapshot(self) -> SwarmTelemetry:
        agents = list(self._agents.values())
        n = len(agents)
        if n == 0:
            return SwarmTelemetry()

        batteries = [a.telemetry.battery_pct for a in agents]
        alive_count = sum(
            1 for sid in self._agents
            if self._bridge.get_connection(sid).health.is_alive
        )
        armed_count = sum(1 for a in agents if a.telemetry.armed)
        nav_count = sum(
            1 for a in agents
            if a.state.value == "NAVIGATING"
        )
        mission_sum = sum(a.mission_progress for a in agents)

        min_sep = float("inf")
        for i in range(n):
            for j in range(i + 1, n):
                d = agents[i].telemetry.position.distance_to(
                    agents[j].telemetry.position
                )
                if d < min_sep:
                    min_sep = d

        self._snapshot = SwarmTelemetry(
            num_agents=n,
            num_alive=alive_count,
            num_armed=armed_count,
            num_navigating=nav_count,
            avg_battery_pct=sum(batteries) / n if n else 0,
            min_battery_pct=min(batteries) if batteries else 0,
            min_separation_m=min_sep if min_sep != float("inf") else 0.0,
            mission_completion_pct=(mission_sum / n) * 100 if n else 0,
            timestamp=time.time(),
        )
        return self._snapshot

    def get_separation_matrix(self) -> dict[tuple[int, int], float]:
        """Return pairwise distances between all agents."""
        agents = list(self._agents.values())
        matrix: dict[tuple[int, int], float] = {}
        for i in range(len(agents)):
            for j in range(i + 1, len(agents)):
                d = agents[i].telemetry.position.distance_to(
                    agents[j].telemetry.position
                )
                matrix[(agents[i].system_id, agents[j].system_id)] = d
        return matrix
