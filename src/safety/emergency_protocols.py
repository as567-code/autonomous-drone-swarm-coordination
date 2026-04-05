"""
EmergencyProtocol: escalation ladder for handling drone emergencies.

Severity levels trigger progressively aggressive responses:
  LOW    -> hover in place
  MEDIUM -> return to launch (RTL)
  HIGH   -> immediate landing
  CRITICAL -> kill motors (last resort)
"""

from __future__ import annotations

import asyncio
import enum
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from src.core.drone_agent import DroneAgent, DroneState

logger = logging.getLogger(__name__)


class Severity(enum.IntEnum):
    NONE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


@dataclass
class EmergencyEvent:
    system_id: int
    severity: Severity
    reason: str
    timestamp: float = field(default_factory=time.time)
    resolved: bool = False


class EmergencyProtocol:
    """
    Manages emergency response escalation for the swarm.

    Each drone independently tracks its emergency severity and
    escalates if the situation isn't resolved within the timeout.
    """

    def __init__(
        self,
        escalation_timeout_s: float = 10.0,
        emergency_battery_pct: float = 15.0,
        critical_battery_pct: float = 5.0,
    ):
        self.escalation_timeout = escalation_timeout_s
        self.emergency_battery_pct = emergency_battery_pct
        self.critical_battery_pct = critical_battery_pct

        self._events: list[EmergencyEvent] = []
        self._agent_severity: dict[int, Severity] = {}
        self._escalation_timers: dict[int, float] = {}

    @property
    def events(self) -> list[EmergencyEvent]:
        return list(self._events)

    @property
    def active_emergencies(self) -> dict[int, Severity]:
        return {sid: sev for sid, sev in self._agent_severity.items() if sev > Severity.NONE}

    def check(
        self,
        agents: dict[int, DroneAgent],
        telemetry: Any = None,
    ) -> list[dict[str, Any]]:
        """
        Evaluate all agents for emergency conditions.
        Returns list of violation dicts for the SwarmCoordinator.
        """
        violations: list[dict[str, Any]] = []
        for sid, agent in agents.items():
            severity = self._assess_severity(agent)
            if severity > Severity.NONE:
                action = self._get_action(severity)
                prev_severity = self._agent_severity.get(sid, Severity.NONE)

                if severity > prev_severity:
                    self._record_event(sid, severity, self._get_reason(agent, severity))
                    self._escalation_timers[sid] = time.time()

                elif sid in self._escalation_timers:
                    elapsed = time.time() - self._escalation_timers[sid]
                    if elapsed > self.escalation_timeout:
                        severity = Severity(min(severity + 1, Severity.CRITICAL))
                        action = self._get_action(severity)
                        self._record_event(sid, severity, "escalation_timeout")
                        self._escalation_timers[sid] = time.time()

                self._agent_severity[sid] = severity
                violations.append({
                    "system_id": sid,
                    "severity": severity,
                    "action": action,
                    "reason": self._get_reason(agent, severity),
                })
            else:
                if self._agent_severity.get(sid, Severity.NONE) > Severity.NONE:
                    self._agent_severity[sid] = Severity.NONE
                    self._escalation_timers.pop(sid, None)

        return violations

    def _assess_severity(self, agent: DroneAgent) -> Severity:
        batt = agent.telemetry.battery_pct

        if agent.state == DroneState.EMERGENCY:
            return Severity.HIGH

        if batt >= 0 and batt < self.critical_battery_pct:
            return Severity.CRITICAL

        if batt >= 0 and batt < self.emergency_battery_pct:
            return Severity.HIGH

        if agent.telemetry.gps_fix_type < 2 and agent.telemetry.armed:
            return Severity.MEDIUM

        conn_health = hasattr(agent, '_bridge')
        if conn_health:
            try:
                health = agent._bridge.get_health(agent.system_id)
                if not health.is_alive and agent.telemetry.armed:
                    return Severity.MEDIUM
            except (KeyError, AttributeError):
                pass

        return Severity.NONE

    @staticmethod
    def _get_action(severity: Severity) -> str:
        return {
            Severity.NONE: "none",
            Severity.LOW: "hover",
            Severity.MEDIUM: "emergency_rtl",
            Severity.HIGH: "land",
            Severity.CRITICAL: "kill",
        }.get(severity, "emergency_rtl")

    @staticmethod
    def _get_reason(agent: DroneAgent, severity: Severity) -> str:
        if agent.telemetry.battery_pct < 5:
            return "critical_battery"
        if agent.telemetry.battery_pct < 15:
            return "low_battery"
        if agent.telemetry.gps_fix_type < 2:
            return "gps_loss"
        if agent.state == DroneState.EMERGENCY:
            return "agent_emergency_state"
        return "unknown"

    def _record_event(self, system_id: int, severity: Severity, reason: str) -> None:
        event = EmergencyEvent(
            system_id=system_id, severity=severity, reason=reason
        )
        self._events.append(event)
        logger.warning(
            "EMERGENCY [drone %d]: severity=%s reason=%s",
            system_id, severity.name, reason,
        )

    async def execute_action(self, agent: DroneAgent, action: str) -> None:
        if action == "hover":
            await agent.hover()
        elif action == "emergency_rtl":
            await agent.emergency_rtl()
        elif action == "land":
            await agent.land()
        elif action == "kill":
            logger.critical("KILL SWITCH for drone %d", agent.system_id)
            agent.state = DroneState.EMERGENCY
            from pymavlink import mavutil
            agent._conn.send_command_long(
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                param1=0, param2=21196,
            )
