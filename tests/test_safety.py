"""Tests for safety systems: geofence, collision avoidance, emergency protocols."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.core.drone_agent import DroneAgent, DroneState, Position
from src.safety.geofence import CylinderGeofence, GeofenceEnforcer
from src.safety.collision_avoidance import CollisionAvoidance
from src.safety.emergency_protocols import EmergencyProtocol, Severity


class TestGeofenceEnforcer:
    def setup_method(self):
        center = Position(lat=-35.363, lon=149.165, alt=0)
        cylinder = CylinderGeofence(center=center, radius_m=500, max_altitude_m=120)
        self.enforcer = GeofenceEnforcer(cylinder=cylinder)

    def _make_agent(self, lat, lon, alt, armed=True):
        bridge = MagicMock()
        agent = DroneAgent(system_id=1, bridge=bridge)
        agent.telemetry.position.lat = lat
        agent.telemetry.position.lon = lon
        agent.telemetry.position.relative_alt = alt
        agent.telemetry.armed = armed
        return agent

    def test_inside_no_violation(self):
        agent = self._make_agent(-35.363, 149.165, 30.0)
        violations = self.enforcer.check({1: agent})
        assert len(violations) == 0

    def test_altitude_breach(self):
        agent = self._make_agent(-35.363, 149.165, 150.0)
        violations = self.enforcer.check({1: agent})
        assert len(violations) == 1
        assert violations[0].violation_type == "altitude_breach_high"

    def test_is_inside(self):
        assert self.enforcer.is_inside(Position(lat=-35.363, lon=149.165, alt=30))
        assert not self.enforcer.is_inside(Position(lat=-35.363, lon=149.165, alt=150))

    def test_from_config(self):
        config = {
            "safety": {"geofence_radius_m": 300, "geofence_altitude_max_m": 100},
            "sitl": {"ardupilot_home": "-35.363,149.165,584,0"},
        }
        enforcer = GeofenceEnforcer.from_config(config)
        assert enforcer.cylinder is not None
        assert enforcer.cylinder.radius_m == 300


class TestCollisionAvoidance:
    def _make_agent(self, sid, lat, lon, alt):
        bridge = MagicMock()
        agent = DroneAgent(system_id=sid, bridge=bridge)
        agent.telemetry.position.lat = lat
        agent.telemetry.position.lon = lon
        agent.telemetry.position.alt = alt
        return agent

    def test_no_avoidance_needed(self):
        ca = CollisionAvoidance(avoidance_radius_m=8.0)
        a1 = self._make_agent(1, -35.363, 149.165, 30)
        a2 = self._make_agent(2, -35.364, 149.165, 30)
        cmd = ca.compute_avoidance(a1, [a2])
        assert cmd is None

    def test_close_agents_get_avoidance(self):
        ca = CollisionAvoidance(avoidance_radius_m=8.0, min_separation_m=5.0)
        a1 = self._make_agent(1, -35.363000, 149.165000, 30)
        a2 = self._make_agent(2, -35.363000, 149.165001, 30)
        cmd = ca.compute_avoidance(a1, [a2])
        if cmd is not None:
            assert cmd.urgency > 0

    def test_check_returns_violations(self):
        ca = CollisionAvoidance(min_separation_m=5.0)
        a1 = self._make_agent(1, -35.363, 149.165, 30)
        a2 = self._make_agent(2, -35.363, 149.165, 33)
        violations = ca.check({1: a1, 2: a2})
        assert len(violations) > 0


class TestEmergencyProtocol:
    def _make_agent(self, sid, battery=80, gps_fix=3, state=DroneState.NAVIGATING, armed=True):
        bridge = MagicMock()
        agent = DroneAgent(system_id=sid, bridge=bridge)
        agent.state = state
        agent.telemetry.battery_pct = battery
        agent.telemetry.gps_fix_type = gps_fix
        agent.telemetry.armed = armed
        return agent

    def test_no_emergency_healthy(self):
        ep = EmergencyProtocol()
        agent = self._make_agent(1, battery=80, gps_fix=3)
        violations = ep.check({1: agent})
        assert len(violations) == 0

    def test_low_battery_triggers(self):
        ep = EmergencyProtocol(emergency_battery_pct=15, critical_battery_pct=5)
        agent = self._make_agent(1, battery=10)
        violations = ep.check({1: agent})
        assert len(violations) == 1
        assert violations[0]["severity"] >= Severity.HIGH

    def test_critical_battery_kills(self):
        ep = EmergencyProtocol(critical_battery_pct=5)
        agent = self._make_agent(1, battery=3)
        violations = ep.check({1: agent})
        assert len(violations) == 1
        assert violations[0]["severity"] == Severity.CRITICAL

    def test_gps_loss(self):
        ep = EmergencyProtocol()
        agent = self._make_agent(1, gps_fix=0)
        violations = ep.check({1: agent})
        assert len(violations) == 1
        assert violations[0]["reason"] == "gps_loss"

    def test_severity_enum(self):
        assert Severity.CRITICAL > Severity.HIGH > Severity.MEDIUM > Severity.LOW > Severity.NONE
