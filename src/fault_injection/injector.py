"""
FaultInjector: orchestrates fault injection from YAML profiles.

Supports deterministic (timed), stochastic (probability-based),
and cascading fault injection patterns.
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Any, Optional

import yaml

from src.fault_injection.fault_models import (
    FAULT_REGISTRY,
    BaseFault,
    FaultEvent,
    FaultSeverity,
)

logger = logging.getLogger(__name__)


class FaultInjector:
    """
    Loads fault profiles and applies faults at scheduled times.

    Integrates with MAVLinkBridge (message-level interception) and
    DroneAgent (state-level corruption).
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        profiles_dir: str | Path = "config/fault_profiles",
    ):
        self.config = config or {}
        self.profiles_dir = Path(profiles_dir)
        self.seed = self.config.get("fault_injection", {}).get("seed", 42)
        self.enabled = self.config.get("fault_injection", {}).get("enabled", False)

        self._events: list[FaultEvent] = []
        self._active_faults: dict[str, list[BaseFault]] = {}
        self._running = False
        self._start_time = 0.0
        self._task: Optional[asyncio.Task] = None
        self._injected_count = 0

    @property
    def active_fault_count(self) -> int:
        return sum(
            1 for faults in self._active_faults.values()
            for f in faults if f.is_active
        )

    @property
    def injected_count(self) -> int:
        return self._injected_count

    def load_profile(self, name: str) -> list[FaultEvent]:
        """Load a fault profile YAML and convert to FaultEvents."""
        path = self.profiles_dir / f"{name}.yaml"
        if not path.exists():
            logger.warning("Fault profile not found: %s", path)
            return []

        with open(path) as f:
            data = yaml.safe_load(f)

        events = []
        for evt_data in data.get("events", []):
            event = FaultEvent(
                fault_type=evt_data["type"],
                trigger_time_s=evt_data.get("trigger_time_s", 0),
                duration_s=evt_data.get("duration_s", -1),
                target_agents=evt_data.get("target_agents", []),
                params=evt_data.get("params", {}),
                severity=FaultSeverity(evt_data.get("severity", "medium")),
            )
            events.append(event)

        self._events.extend(events)
        logger.info("Loaded %d fault events from profile '%s'", len(events), name)
        return events

    def load_events(self, events: list[dict[str, Any]]) -> None:
        """Load fault events from inline scenario definitions."""
        for evt_data in events:
            event = FaultEvent(
                fault_type=evt_data.get("type", "comms"),
                trigger_time_s=evt_data.get("trigger_time_s", 0),
                duration_s=evt_data.get("duration_s", -1),
                target_agents=evt_data.get("target_agents", []),
                params=evt_data.get("params", {}),
                severity=FaultSeverity(evt_data.get("severity", "medium")),
            )
            self._events.append(event)
        logger.info("Loaded %d inline fault events", len(events))

    def start(self) -> None:
        self._running = True
        self._start_time = time.time()
        self._events.sort(key=lambda e: e.trigger_time_s)
        self._task = asyncio.ensure_future(self._injection_loop())
        logger.info("FaultInjector started with %d scheduled events", len(self._events))

    def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
        for faults in self._active_faults.values():
            for f in faults:
                f.deactivate()
        self._active_faults.clear()
        logger.info("FaultInjector stopped (injected %d faults)", self._injected_count)

    async def _injection_loop(self) -> None:
        pending = list(self._events)
        while self._running and pending:
            elapsed = time.time() - self._start_time
            to_inject = [e for e in pending if e.trigger_time_s <= elapsed]
            for event in to_inject:
                self._inject_fault(event)
                pending.remove(event)
            await asyncio.sleep(0.1)

    def _inject_fault(self, event: FaultEvent) -> None:
        fault_cls = FAULT_REGISTRY.get(event.fault_type)
        if fault_cls is None:
            logger.error("Unknown fault type: %s", event.fault_type)
            return

        fault = fault_cls(params=event.params, seed=self.seed)
        fault.activate(duration_s=event.duration_s)

        key = f"{event.fault_type}_{self._injected_count}"
        self._active_faults.setdefault(key, []).append(fault)
        self._injected_count += 1

        targets = event.target_agents or ["all"]
        logger.warning(
            "FAULT INJECTED: %s (severity=%s, duration=%.1fs, targets=%s)",
            event.fault_type, event.severity.value, event.duration_s, targets,
        )

    def intercept_message(
        self, system_id: int, msg_type: str, payload: dict[str, Any]
    ) -> Optional[dict[str, Any]]:
        """
        Apply active faults to an incoming MAVLink message.
        Returns modified payload, or None if message should be dropped.
        """
        if not self._running:
            return payload

        result = dict(payload)
        for faults in self._active_faults.values():
            for fault in faults:
                if not fault.is_active:
                    continue
                result = fault.apply(result)
                if not result:
                    return None
        return result

    def get_status(self) -> dict[str, Any]:
        return {
            "running": self._running,
            "events_total": len(self._events),
            "injected_count": self._injected_count,
            "active_faults": self.active_fault_count,
            "elapsed_s": time.time() - self._start_time if self._running else 0,
        }
