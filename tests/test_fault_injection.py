"""Tests for fault injection models and injector."""

from __future__ import annotations

import time

import pytest

from src.fault_injection.fault_models import (
    FAULT_REGISTRY,
    BatteryFault,
    CommsFault,
    GPSFault,
    MotorFault,
    SensorFault,
)
from src.fault_injection.injector import FaultInjector


class TestCommsFault:
    def test_inactive_passthrough(self):
        fault = CommsFault(params={"packet_loss_pct": 100})
        data = {"msg": "test"}
        assert fault.apply(data) == data

    def test_blackout_drops_all(self):
        fault = CommsFault(params={"blackout": True})
        fault.activate()
        result = fault.apply({"msg": "test"})
        assert result == {}

    def test_packet_loss_probabilistic(self):
        fault = CommsFault(params={"packet_loss_pct": 100}, seed=42)
        fault.activate()
        result = fault.apply({"msg": "test"})
        assert result == {}

    def test_latency_injection(self):
        fault = CommsFault(params={"latency_ms": 500})
        fault.activate()
        result = fault.apply({"msg": "test"})
        assert result.get("_injected_latency_ms") == 500

    def test_should_drop_message(self):
        fault = CommsFault(params={"blackout": True})
        assert not fault.should_drop_message()
        fault.activate()
        assert fault.should_drop_message()


class TestMotorFault:
    def test_complete_failure(self):
        fault = MotorFault(params={"motor_id": 2, "complete_failure": True})
        fault.activate()
        data = {"motor_2_thrust_pct": 100.0}
        result = fault.apply(data)
        assert result["motor_2_thrust_pct"] == 0.0

    def test_partial_degradation(self):
        fault = MotorFault(params={"motor_id": 1, "thrust_reduction_pct": 50})
        fault.activate()
        data = {"motor_1_thrust_pct": 100.0}
        result = fault.apply(data)
        assert result["motor_1_thrust_pct"] == pytest.approx(50.0)


class TestGPSFault:
    def test_denial(self):
        fault = GPSFault(params={"mode": "denial"})
        fault.activate()
        data = {"gps_fix_type": 3, "gps_satellites": 12, "lat": -35.0}
        result = fault.apply(data)
        assert result["gps_fix_type"] == 0
        assert result["gps_satellites"] == 0

    def test_spoofing(self):
        fault = GPSFault(params={"mode": "spoofing", "offset_lat": 0.01, "offset_lon": -0.01})
        fault.activate()
        data = {"lat": -35.0, "lon": 149.0}
        result = fault.apply(data)
        assert result["lat"] == pytest.approx(-34.99, abs=0.001)
        assert result["lon"] == pytest.approx(148.99, abs=0.001)


class TestBatteryFault:
    def test_drain_applied(self):
        fault = BatteryFault(params={"drain_rate_multiplier": 10.0})
        fault.activate()
        time.sleep(0.1)
        data = {"battery_remaining": 80.0}
        result = fault.apply(data)
        assert result["battery_remaining"] < 80.0

    def test_voltage_drop(self):
        fault = BatteryFault(params={"voltage_drop_v": 2.0})
        fault.activate()
        data = {"voltage_battery": 12000}
        result = fault.apply(data)
        assert result["voltage_battery"] == 10000


class TestSensorFault:
    def test_baro_offset(self):
        fault = SensorFault(params={"baro_offset_m": 10.0})
        fault.activate()
        data = {"alt": 30000}
        result = fault.apply(data)
        assert result["alt"] == 40000

    def test_imu_noise(self):
        fault = SensorFault(params={"imu_noise_std": 5.0}, seed=42)
        fault.activate()
        data = {"xacc": 0.0, "yacc": 0.0, "zacc": -9.81}
        result = fault.apply(data)
        assert result["xacc"] != 0.0


class TestFaultRegistry:
    def test_all_types_registered(self):
        assert "comms" in FAULT_REGISTRY
        assert "motor" in FAULT_REGISTRY
        assert "gps" in FAULT_REGISTRY
        assert "battery" in FAULT_REGISTRY
        assert "sensor" in FAULT_REGISTRY


class TestFaultInjector:
    def test_load_inline_events(self):
        injector = FaultInjector()
        injector.load_events([
            {"type": "comms", "trigger_time_s": 10, "params": {"packet_loss_pct": 50}},
            {"type": "motor", "trigger_time_s": 20, "params": {"motor_id": 1}},
        ])
        assert len(injector._events) == 2

    def test_intercept_when_not_running(self):
        injector = FaultInjector()
        result = injector.intercept_message(1, "HEARTBEAT", {"type": 2})
        assert result == {"type": 2}

    def test_status(self):
        injector = FaultInjector()
        status = injector.get_status()
        assert status["running"] is False
        assert status["injected_count"] == 0
