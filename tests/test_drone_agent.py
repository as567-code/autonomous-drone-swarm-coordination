"""Tests for DroneAgent state machine and telemetry processing."""

from __future__ import annotations

import math
from unittest.mock import MagicMock, AsyncMock

import pytest

from src.core.drone_agent import DroneAgent, DroneState, DroneTelemetry, Position, Velocity


class TestPosition:
    def test_distance_to_same_point(self):
        p = Position(lat=-35.363, lon=149.165, alt=30.0)
        assert p.distance_to(p) == pytest.approx(0.0, abs=0.1)

    def test_distance_to_nearby(self):
        p1 = Position(lat=-35.363, lon=149.165, alt=30.0)
        p2 = Position(lat=-35.364, lon=149.165, alt=30.0)
        d = p1.distance_to(p2)
        assert 100 < d < 120

    def test_distance_includes_altitude(self):
        p1 = Position(lat=-35.363, lon=149.165, alt=0.0)
        p2 = Position(lat=-35.363, lon=149.165, alt=100.0)
        d = p1.distance_to(p2)
        assert d == pytest.approx(100.0, abs=1.0)

    def test_to_e7(self):
        p = Position(lat=-35.3632620, lon=149.1652370)
        lat_e7, lon_e7 = p.to_e7()
        assert lat_e7 == -353632620
        assert lon_e7 == 1491652370


class TestVelocity:
    def test_speed_zero(self):
        v = Velocity()
        assert v.speed == 0.0

    def test_speed_calculation(self):
        v = Velocity(vx=3.0, vy=4.0, vz=0.0)
        assert v.speed == pytest.approx(5.0)


class TestDroneState:
    def test_valid_transition_idle_to_arming(self):
        bridge = MagicMock()
        bridge.get_connection.return_value = MagicMock()
        agent = DroneAgent(system_id=1, bridge=bridge)
        assert agent.state == DroneState.IDLE
        agent._transition(DroneState.ARMING)
        assert agent.state == DroneState.ARMING

    def test_invalid_transition_raises(self):
        bridge = MagicMock()
        agent = DroneAgent(system_id=1, bridge=bridge)
        with pytest.raises(ValueError, match="Invalid transition"):
            agent._transition(DroneState.NAVIGATING)

    def test_emergency_always_reachable(self):
        bridge = MagicMock()
        agent = DroneAgent(system_id=1, bridge=bridge)
        for state in DroneState:
            if state == DroneState.EMERGENCY:
                continue
            agent.state = state
            agent._state_enter_time = 0
            agent._transition(DroneState.EMERGENCY)
            assert agent.state == DroneState.EMERGENCY


class TestTelemetryUpdate:
    def test_global_position_int(self):
        bridge = MagicMock()
        agent = DroneAgent(system_id=1, bridge=bridge)
        agent.update_telemetry_from_message("GLOBAL_POSITION_INT", {
            "lat": -353630000,
            "lon": 1491650000,
            "alt": 30000,
            "relative_alt": 25000,
            "vx": 500,
            "vy": -300,
            "vz": 100,
            "hdg": 18000,
        })
        t = agent.telemetry
        assert t.position.lat == pytest.approx(-35.363, abs=0.001)
        assert t.position.lon == pytest.approx(149.165, abs=0.001)
        assert t.position.alt == pytest.approx(30.0, abs=0.1)
        assert t.velocity.vx == pytest.approx(5.0, abs=0.1)
        assert t.heading_deg == pytest.approx(180.0, abs=0.1)

    def test_sys_status(self):
        bridge = MagicMock()
        agent = DroneAgent(system_id=1, bridge=bridge)
        agent.update_telemetry_from_message("SYS_STATUS", {
            "battery_remaining": 75,
            "voltage_battery": 12400,
        })
        assert agent.telemetry.battery_pct == 75
        assert agent.telemetry.battery_voltage == pytest.approx(12.4, abs=0.1)

    def test_flight_mode_decode(self):
        assert DroneAgent._decode_flight_mode(4) == "GUIDED"
        assert DroneAgent._decode_flight_mode(6) == "RTL"
        assert DroneAgent._decode_flight_mode(999) == "MODE_999"

    def test_mission_progress_empty(self):
        bridge = MagicMock()
        agent = DroneAgent(system_id=1, bridge=bridge)
        assert agent.mission_progress == 0.0

    def test_mission_progress_partial(self):
        bridge = MagicMock()
        agent = DroneAgent(system_id=1, bridge=bridge)
        agent.mission_waypoints = [Position(), Position(), Position(), Position()]
        agent.current_waypoint_idx = 2
        assert agent.mission_progress == pytest.approx(0.5)
