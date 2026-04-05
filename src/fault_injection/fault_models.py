"""
Fault models for configurable fault injection into the drone swarm.

Each model defines how a specific subsystem can be degraded:
communications, motors, GPS, battery, and sensors.
"""

from __future__ import annotations

import math
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class FaultSeverity(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class FaultEvent:
    """Scheduled fault to be injected at a specific time."""
    fault_type: str
    trigger_time_s: float
    duration_s: float = -1.0  # -1 = permanent
    target_agents: list[int] = field(default_factory=list)  # empty = all
    params: dict[str, Any] = field(default_factory=dict)
    severity: FaultSeverity = FaultSeverity.MEDIUM


class BaseFault(ABC):
    """Base class for all fault models."""

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42):
        self.params = params or {}
        self._rng = random.Random(seed)
        self._active = False
        self._start_time = 0.0
        self._duration = -1.0

    @property
    def is_active(self) -> bool:
        if not self._active:
            return False
        if self._duration > 0:
            return (time.time() - self._start_time) < self._duration
        return True

    def activate(self, duration_s: float = -1.0) -> None:
        self._active = True
        self._start_time = time.time()
        self._duration = duration_s

    def deactivate(self) -> None:
        self._active = False

    @abstractmethod
    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        """Apply the fault to the given data and return modified version."""
        ...


class CommsFault(BaseFault):
    """
    Communication fault: packet loss, latency injection, or complete blackout.

    Params:
        packet_loss_pct: 0-100, probability of dropping a message
        latency_ms: additional latency to inject
        blackout: if True, drop all messages
    """

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        if not self.is_active:
            return data

        if self.params.get("blackout", False):
            return {}

        loss_pct = self.params.get("packet_loss_pct", 0)
        if loss_pct > 0 and self._rng.uniform(0, 100) < loss_pct:
            return {}

        latency = self.params.get("latency_ms", 0)
        if latency > 0:
            data["_injected_latency_ms"] = latency

        return data

    def should_drop_message(self) -> bool:
        if not self.is_active:
            return False
        if self.params.get("blackout", False):
            return True
        loss_pct = self.params.get("packet_loss_pct", 0)
        return self._rng.uniform(0, 100) < loss_pct


class MotorFault(BaseFault):
    """
    Motor fault: degraded thrust or complete motor failure.

    Params:
        motor_id: which motor (0-3 for quadcopter), -1 = random
        thrust_reduction_pct: 0-100, thrust reduction
        complete_failure: if True, motor output = 0
    """

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        if not self.is_active:
            return data

        motor_id = self.params.get("motor_id", -1)
        if motor_id == -1:
            motor_id = self._rng.randint(0, 3)

        if self.params.get("complete_failure", False):
            data[f"motor_{motor_id}_thrust_pct"] = 0.0
        else:
            reduction = self.params.get("thrust_reduction_pct", 50)
            current = data.get(f"motor_{motor_id}_thrust_pct", 100.0)
            data[f"motor_{motor_id}_thrust_pct"] = max(0, current * (1 - reduction / 100))

        data["_motor_fault"] = {"motor_id": motor_id, "params": self.params}
        return data


class GPSFault(BaseFault):
    """
    GPS fault: drift, denial, or spoofing.

    Params:
        mode: "drift" | "denial" | "spoofing"
        drift_rate_mps: drift speed in m/s (for drift mode)
        offset_lat: spoofing offset in degrees
        offset_lon: spoofing offset in degrees
    """

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        if not self.is_active:
            return data

        mode = self.params.get("mode", "denial")

        if mode == "denial":
            data["gps_fix_type"] = 0
            data["gps_satellites"] = 0
            return data

        if mode == "drift":
            elapsed = time.time() - self._start_time
            rate = self.params.get("drift_rate_mps", 1.0)
            angle = self._rng.uniform(0, 2 * math.pi)
            drift_m = rate * elapsed
            data["lat"] = data.get("lat", 0) + drift_m * math.cos(angle) / 111_320
            data["lon"] = data.get("lon", 0) + drift_m * math.sin(angle) / 111_320

        elif mode == "spoofing":
            data["lat"] = data.get("lat", 0) + self.params.get("offset_lat", 0.001)
            data["lon"] = data.get("lon", 0) + self.params.get("offset_lon", 0.001)

        data["_gps_fault"] = {"mode": mode}
        return data


class BatteryFault(BaseFault):
    """
    Battery fault: accelerated drain or sudden voltage drop.

    Params:
        drain_rate_multiplier: how much faster battery drains (e.g., 5.0 = 5x)
        voltage_drop_v: sudden voltage reduction
        min_pct: floor for battery percentage
    """

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        if not self.is_active:
            return data

        if "battery_remaining" in data:
            multiplier = self.params.get("drain_rate_multiplier", 3.0)
            elapsed = time.time() - self._start_time
            drain = elapsed * multiplier * 0.5
            current = data["battery_remaining"]
            floor = self.params.get("min_pct", 0)
            data["battery_remaining"] = max(floor, current - drain)

        voltage_drop = self.params.get("voltage_drop_v", 0)
        if voltage_drop > 0 and "voltage_battery" in data:
            data["voltage_battery"] = max(0, data["voltage_battery"] - voltage_drop * 1000)

        data["_battery_fault"] = True
        return data


class SensorFault(BaseFault):
    """
    Sensor fault: IMU noise injection or barometer offset.

    Params:
        imu_noise_std: standard deviation of noise added to accelerometer
        baro_offset_m: barometer altitude offset in metres
        gyro_noise_std: standard deviation of gyroscope noise
    """

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        if not self.is_active:
            return data

        imu_noise = self.params.get("imu_noise_std", 0)
        if imu_noise > 0:
            for axis in ("xacc", "yacc", "zacc"):
                if axis in data:
                    data[axis] += self._rng.gauss(0, imu_noise)

        gyro_noise = self.params.get("gyro_noise_std", 0)
        if gyro_noise > 0:
            for axis in ("xgyro", "ygyro", "zgyro"):
                if axis in data:
                    data[axis] += self._rng.gauss(0, gyro_noise)

        baro_offset = self.params.get("baro_offset_m", 0)
        if baro_offset != 0 and "alt" in data:
            data["alt"] += baro_offset * 1000

        data["_sensor_fault"] = True
        return data


FAULT_REGISTRY: dict[str, type[BaseFault]] = {
    "comms": CommsFault,
    "motor": MotorFault,
    "gps": GPSFault,
    "battery": BatteryFault,
    "sensor": SensorFault,
}
