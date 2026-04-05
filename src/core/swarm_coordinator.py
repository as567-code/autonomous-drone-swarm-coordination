"""
SwarmCoordinator: top-level orchestrator that manages the full lifecycle
of a drone swarm -- from connection setup through mission execution to shutdown.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from src.comms.mavlink_bridge import MAVLinkBridge
from src.core.drone_agent import DroneAgent, DroneState, Position
from src.core.mission_engine import MissionEngine, MissionPlan, ScenarioDefinition
from src.core.telemetry import SwarmTelemetry, TelemetryAggregator

logger = logging.getLogger(__name__)


@dataclass
class MissionResult:
    scenario_name: str
    num_agents: int
    completion_rate: float
    total_time_s: float
    waypoints_reached: int
    waypoints_total: int
    min_separation_m: float
    emergency_count: int
    faults_injected: int
    per_agent: dict[int, float] = field(default_factory=dict)
    success: bool = False


class SwarmCoordinator:
    """
    Manages the full swarm: creates agents, hooks telemetry, runs the
    coordination tick loop, and orchestrates mission execution.
    """

    def __init__(
        self,
        config: dict[str, Any],
        bridge: Optional[MAVLinkBridge] = None,
    ):
        self.config = config
        swarm_cfg = config.get("swarm", {})
        mav_cfg = config.get("mavlink", {})

        self.num_agents: int = swarm_cfg.get("num_agents", 20)
        self.tick_rate: float = swarm_cfg.get("coordination_rate_hz", 10)

        self._bridge = bridge or MAVLinkBridge(
            num_agents=self.num_agents,
            base_port=mav_cfg.get("base_port", 14550),
            port_stride=mav_cfg.get("port_stride", 10),
            heartbeat_timeout=mav_cfg.get("heartbeat_timeout_s", 5.0),
        )

        self._agents: dict[int, DroneAgent] = {}
        self._telemetry: Optional[TelemetryAggregator] = None
        self._running = False
        self._tick_task: Optional[asyncio.Task] = None
        self._mission_engine: Optional[MissionEngine] = None
        self._fault_injector: Any = None
        self._safety_systems: list[Any] = []
        self._emergency_count = 0

    @property
    def agents(self) -> dict[int, DroneAgent]:
        return dict(self._agents)

    @property
    def bridge(self) -> MAVLinkBridge:
        return self._bridge

    @property
    def telemetry(self) -> Optional[TelemetryAggregator]:
        return self._telemetry

    def set_mission_engine(self, engine: MissionEngine) -> None:
        self._mission_engine = engine

    def set_fault_injector(self, injector: Any) -> None:
        self._fault_injector = injector

    def add_safety_system(self, system: Any) -> None:
        self._safety_systems.append(system)

    async def initialize(self) -> None:
        logger.info("Initializing swarm with %d agents...", self.num_agents)
        for i in range(self.num_agents):
            system_id = i + 1
            agent = DroneAgent(system_id=system_id, bridge=self._bridge)
            self._agents[system_id] = agent

        self._telemetry = TelemetryAggregator(self._bridge, self._agents)
        self._telemetry.start()

        await self._bridge.connect_all()
        logger.info("Swarm initialized: %d agents connected", len(self._agents))

    async def wait_for_ready(self, timeout: float = 30.0) -> bool:
        return await self._bridge.wait_for_all_heartbeats(timeout=timeout)

    async def arm_all(self) -> dict[int, bool]:
        results = {}
        tasks = {
            sid: asyncio.create_task(agent.arm())
            for sid, agent in self._agents.items()
        }
        for sid, task in tasks.items():
            results[sid] = await task
        return results

    async def takeoff_all(self, altitude: float = 30.0) -> dict[int, bool]:
        results = {}
        tasks = {
            sid: asyncio.create_task(agent.takeoff(altitude))
            for sid, agent in self._agents.items()
        }
        for sid, task in tasks.items():
            results[sid] = await task
        return results

    async def land_all(self) -> dict[int, bool]:
        results = {}
        tasks = {
            sid: asyncio.create_task(agent.land())
            for sid, agent in self._agents.items()
        }
        for sid, task in tasks.items():
            results[sid] = await task
        return results

    async def emergency_rtl_all(self) -> None:
        logger.critical("EMERGENCY RTL: recalling all drones")
        self._emergency_count += 1
        tasks = [agent.emergency_rtl() for agent in self._agents.values()]
        await asyncio.gather(*tasks)

    async def execute_scenario(self, scenario: ScenarioDefinition) -> MissionResult:
        """Run a complete scenario from arm through mission to landing."""
        logger.info("Executing scenario: %s (%d agents)", scenario.name, scenario.num_agents)
        start_time = time.time()

        if self._fault_injector and scenario.fault_events:
            self._fault_injector.load_events(scenario.fault_events)
            self._fault_injector.start()

        arm_results = await self.arm_all()
        armed_count = sum(1 for v in arm_results.values() if v)
        logger.info("Armed %d/%d drones", armed_count, len(arm_results))

        alt = self.config.get("navigation", {}).get("default_altitude_m", 30.0)
        await self.takeoff_all(altitude=alt)

        agent_ids = list(self._agents.keys())
        if self._mission_engine:
            wp_map = self._mission_engine.distribute_waypoints(
                scenario.mission, agent_ids
            )
        else:
            wps = [mw.position for mw in scenario.mission.global_waypoints]
            wp_map = {aid: list(wps) for aid in agent_ids}

        self._running = True
        self._tick_task = asyncio.create_task(self._coordination_loop())

        mission_tasks = {
            sid: asyncio.create_task(
                self._agents[sid].execute_mission(wp_map.get(sid, []))
            )
            for sid in agent_ids
        }

        per_agent: dict[int, float] = {}
        wp_reached = 0
        wp_total = 0
        for sid, task in mission_tasks.items():
            try:
                completion = await asyncio.wait_for(
                    task, timeout=scenario.mission.timeout_s
                )
            except asyncio.TimeoutError:
                completion = self._agents[sid].mission_progress
            per_agent[sid] = completion
            wp_count = len(wp_map.get(sid, []))
            wp_reached += int(completion * wp_count)
            wp_total += wp_count

        self._running = False
        if self._tick_task:
            self._tick_task.cancel()

        await self.land_all()

        if self._fault_injector:
            self._fault_injector.stop()

        total_time = time.time() - start_time
        completion_rate = sum(per_agent.values()) / len(per_agent) if per_agent else 0
        snap = self._telemetry.compute_snapshot() if self._telemetry else SwarmTelemetry()

        criteria = scenario.mission.success_criteria
        min_completion = criteria.get("min_completion_rate", 0.9)
        success = completion_rate >= min_completion

        result = MissionResult(
            scenario_name=scenario.name,
            num_agents=len(agent_ids),
            completion_rate=completion_rate,
            total_time_s=total_time,
            waypoints_reached=wp_reached,
            waypoints_total=wp_total,
            min_separation_m=snap.min_separation_m,
            emergency_count=self._emergency_count,
            faults_injected=len(scenario.fault_events),
            per_agent=per_agent,
            success=success,
        )
        logger.info(
            "Scenario '%s' complete: %.1f%% completion, %s",
            scenario.name, completion_rate * 100,
            "PASS" if success else "FAIL",
        )
        return result

    async def _coordination_loop(self) -> None:
        interval = 1.0 / self.tick_rate
        while self._running:
            tick_start = time.time()
            try:
                if self._telemetry:
                    self._telemetry.compute_snapshot()

                for system in self._safety_systems:
                    if hasattr(system, "check"):
                        violations = system.check(self._agents, self._telemetry)
                        if violations:
                            await self._handle_safety_violations(violations)

            except Exception:
                logger.exception("Coordination tick error")

            elapsed = time.time() - tick_start
            sleep_time = max(0, interval - elapsed)
            await asyncio.sleep(sleep_time)

    async def _handle_safety_violations(self, violations: list) -> None:
        for v in violations:
            agent = self._agents.get(v.get("system_id"))
            if agent and v.get("action") == "emergency_rtl":
                await agent.emergency_rtl()
                self._emergency_count += 1

    async def shutdown(self) -> None:
        self._running = False
        if self._tick_task:
            self._tick_task.cancel()
        await self._bridge.disconnect_all()
        logger.info("Swarm coordinator shutdown complete")
