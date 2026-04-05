"""
GeofenceEnforcer: configurable polygon/cylinder geofence with
automatic RTL or LAND enforcement on breach.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional

from src.core.drone_agent import DroneAgent, Position

logger = logging.getLogger(__name__)

try:
    from shapely.geometry import Point, Polygon
    _SHAPELY_AVAILABLE = True
except ImportError:
    _SHAPELY_AVAILABLE = False


@dataclass
class CylinderGeofence:
    center: Position
    radius_m: float = 500.0
    max_altitude_m: float = 120.0
    min_altitude_m: float = 0.0


@dataclass
class PolygonGeofence:
    vertices: list[tuple[float, float]] = field(default_factory=list)
    max_altitude_m: float = 120.0
    min_altitude_m: float = 0.0


@dataclass
class GeofenceViolation:
    system_id: int
    violation_type: str
    distance_m: float = 0.0
    position: Optional[Position] = None
    action: str = "emergency_rtl"


class GeofenceEnforcer:
    """
    Monitors agent positions against configured geofence boundaries.
    Returns violations that the SwarmCoordinator acts on.
    """

    def __init__(
        self,
        cylinder: Optional[CylinderGeofence] = None,
        polygon: Optional[PolygonGeofence] = None,
        breach_action: str = "emergency_rtl",
        warning_margin_m: float = 20.0,
    ):
        self.cylinder = cylinder
        self.polygon = polygon
        self.breach_action = breach_action
        self.warning_margin = warning_margin_m
        self._shapely_poly: Any = None

        if polygon and _SHAPELY_AVAILABLE and polygon.vertices:
            self._shapely_poly = Polygon(polygon.vertices)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> GeofenceEnforcer:
        safety = config.get("safety", {})
        sitl = config.get("sitl", {})
        home_parts = sitl.get("ardupilot_home", "-35.363262,149.165237,584,0").split(",")
        center = Position(lat=float(home_parts[0]), lon=float(home_parts[1]))

        cylinder = CylinderGeofence(
            center=center,
            radius_m=safety.get("geofence_radius_m", 500.0),
            max_altitude_m=safety.get("geofence_altitude_max_m", 120.0),
        )
        return cls(cylinder=cylinder)

    def check(
        self,
        agents: dict[int, DroneAgent],
        telemetry: Any = None,
    ) -> list[GeofenceViolation]:
        violations: list[GeofenceViolation] = []
        for sid, agent in agents.items():
            v = self._check_agent(agent)
            if v:
                violations.append(v)
        return violations

    def _check_agent(self, agent: DroneAgent) -> Optional[GeofenceViolation]:
        pos = agent.telemetry.position

        if self.cylinder:
            horiz_dist = pos.distance_to(Position(
                lat=self.cylinder.center.lat,
                lon=self.cylinder.center.lon,
                alt=pos.alt,
            ))
            if horiz_dist > self.cylinder.radius_m:
                return GeofenceViolation(
                    system_id=agent.system_id,
                    violation_type="horizontal_breach",
                    distance_m=horiz_dist - self.cylinder.radius_m,
                    position=pos,
                    action=self.breach_action,
                )
            if pos.relative_alt > self.cylinder.max_altitude_m:
                return GeofenceViolation(
                    system_id=agent.system_id,
                    violation_type="altitude_breach_high",
                    distance_m=pos.relative_alt - self.cylinder.max_altitude_m,
                    position=pos,
                    action=self.breach_action,
                )
            if pos.relative_alt < self.cylinder.min_altitude_m and agent.telemetry.armed:
                return GeofenceViolation(
                    system_id=agent.system_id,
                    violation_type="altitude_breach_low",
                    distance_m=self.cylinder.min_altitude_m - pos.relative_alt,
                    position=pos,
                    action=self.breach_action,
                )

        if self._shapely_poly and _SHAPELY_AVAILABLE:
            point = Point(pos.lat, pos.lon)
            if not self._shapely_poly.contains(point):
                return GeofenceViolation(
                    system_id=agent.system_id,
                    violation_type="polygon_breach",
                    distance_m=self._shapely_poly.exterior.distance(point) * 111_320,
                    position=pos,
                    action=self.breach_action,
                )

        return None

    def is_inside(self, position: Position) -> bool:
        """Check if a position is inside all configured geofences."""
        if self.cylinder:
            horiz_dist = position.distance_to(Position(
                lat=self.cylinder.center.lat,
                lon=self.cylinder.center.lon,
                alt=position.alt,
            ))
            if horiz_dist > self.cylinder.radius_m:
                return False
            if position.alt > self.cylinder.max_altitude_m:
                return False
        if self._shapely_poly and _SHAPELY_AVAILABLE:
            if not self._shapely_poly.contains(Point(position.lat, position.lon)):
                return False
        return True
