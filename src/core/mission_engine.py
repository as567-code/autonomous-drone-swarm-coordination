"""
MissionEngine: loads YAML scenario definitions and converts them into
executable mission plans distributed across the swarm.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

from src.core.drone_agent import Position

logger = logging.getLogger(__name__)


@dataclass
class MissionWaypoint:
    position: Position
    hold_time_s: float = 0.0
    speed_ms: Optional[float] = None
    action: str = "navigate"


@dataclass
class MissionPlan:
    name: str
    description: str = ""
    waypoints_per_agent: dict[int, list[MissionWaypoint]] = field(default_factory=dict)
    global_waypoints: list[MissionWaypoint] = field(default_factory=list)
    success_criteria: dict[str, Any] = field(default_factory=dict)
    timeout_s: float = 300.0
    formation: Optional[str] = None


@dataclass
class ScenarioDefinition:
    name: str
    description: str = ""
    mission: MissionPlan = field(default_factory=lambda: MissionPlan(name="default"))
    fault_profile: Optional[str] = None
    fault_events: list[dict[str, Any]] = field(default_factory=list)
    num_agents: int = 20
    environment: dict[str, Any] = field(default_factory=dict)


class MissionEngine:
    """Loads scenarios from YAML and produces MissionPlans."""

    def __init__(self, scenarios_dir: str | Path, config: dict[str, Any] | None = None):
        self.scenarios_dir = Path(scenarios_dir)
        self.config = config or {}
        self._scenarios: dict[str, ScenarioDefinition] = {}

    def load_all(self) -> dict[str, ScenarioDefinition]:
        if not self.scenarios_dir.exists():
            logger.warning("Scenarios directory not found: %s", self.scenarios_dir)
            return {}
        for path in sorted(self.scenarios_dir.glob("*.yaml")):
            try:
                scenario = self._load_scenario(path)
                self._scenarios[scenario.name] = scenario
            except Exception:
                logger.exception("Failed to load scenario: %s", path)
        logger.info("Loaded %d scenarios", len(self._scenarios))
        return dict(self._scenarios)

    def get_scenario(self, name: str) -> ScenarioDefinition:
        if name not in self._scenarios:
            raise KeyError(f"Scenario not found: {name}")
        return self._scenarios[name]

    def list_scenarios(self) -> list[str]:
        return list(self._scenarios.keys())

    def _load_scenario(self, path: Path) -> ScenarioDefinition:
        with open(path) as f:
            data = yaml.safe_load(f)

        mission_data = data.get("mission", {})
        waypoints = []
        for wp_data in mission_data.get("waypoints", []):
            waypoints.append(MissionWaypoint(
                position=Position(
                    lat=wp_data["lat"],
                    lon=wp_data["lon"],
                    alt=wp_data.get("alt", 30.0),
                ),
                hold_time_s=wp_data.get("hold_time_s", 0),
                speed_ms=wp_data.get("speed_ms"),
                action=wp_data.get("action", "navigate"),
            ))

        mission = MissionPlan(
            name=data.get("name", path.stem),
            description=mission_data.get("description", ""),
            global_waypoints=waypoints,
            success_criteria=data.get("success_criteria", {}),
            timeout_s=data.get("timeout_s", 300.0),
            formation=mission_data.get("formation"),
        )

        return ScenarioDefinition(
            name=data.get("name", path.stem),
            description=data.get("description", ""),
            mission=mission,
            fault_profile=data.get("fault_profile"),
            fault_events=data.get("fault_events", []),
            num_agents=data.get("num_agents", 20),
            environment=data.get("environment", {}),
        )

    def distribute_waypoints(
        self,
        plan: MissionPlan,
        agent_ids: list[int],
    ) -> dict[int, list[Position]]:
        """
        Distribute global waypoints to agents. Strategies:
        - 'all': every agent visits every waypoint
        - 'partition': waypoints split evenly among agents
        - 'formation': all follow leader route with offsets (handled externally)
        """
        strategy = plan.success_criteria.get("distribution", "all")
        wps = [mw.position for mw in plan.global_waypoints]

        if strategy == "partition":
            result: dict[int, list[Position]] = {}
            n = len(agent_ids)
            for i, aid in enumerate(agent_ids):
                result[aid] = wps[i::n]
            return result

        return {aid: list(wps) for aid in agent_ids}
