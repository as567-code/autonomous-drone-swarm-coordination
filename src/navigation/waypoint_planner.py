"""
WaypointPlanner: generates waypoint sequences for various mission patterns
(sequential, grid-search, fan-out, formation-based).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from src.core.drone_agent import Position


class MissionPattern(Enum):
    SEQUENTIAL = "sequential"
    GRID_SEARCH = "grid_search"
    FAN_OUT = "fan_out"
    PERIMETER = "perimeter"
    LAWNMOWER = "lawnmower"


@dataclass
class WaypointPlanRequest:
    pattern: MissionPattern
    center: Position
    area_width_m: float = 200.0
    area_height_m: float = 200.0
    altitude_m: float = 30.0
    spacing_m: float = 20.0
    num_agents: int = 1
    perimeter_points: int = 8


class WaypointPlanner:
    """Generates waypoint lists from high-level mission pattern requests."""

    EARTH_RADIUS = 6_371_000.0

    def plan(self, request: WaypointPlanRequest) -> list[list[Position]]:
        """
        Returns a list-of-lists: one waypoint sequence per agent.
        """
        dispatch = {
            MissionPattern.SEQUENTIAL: self._plan_sequential,
            MissionPattern.GRID_SEARCH: self._plan_grid_search,
            MissionPattern.FAN_OUT: self._plan_fan_out,
            MissionPattern.PERIMETER: self._plan_perimeter,
            MissionPattern.LAWNMOWER: self._plan_lawnmower,
        }
        handler = dispatch.get(request.pattern, self._plan_sequential)
        return handler(request)

    def _plan_sequential(self, req: WaypointPlanRequest) -> list[list[Position]]:
        """All agents share the same waypoint list."""
        waypoints = self._grid_points(req.center, req.area_width_m, req.area_height_m,
                                       req.spacing_m, req.altitude_m)
        return [waypoints for _ in range(req.num_agents)]

    def _plan_grid_search(self, req: WaypointPlanRequest) -> list[list[Position]]:
        """Partition a rectangular area into strips, one per agent."""
        all_rows = self._lawnmower_rows(
            req.center, req.area_width_m, req.area_height_m,
            req.spacing_m, req.altitude_m,
        )
        n = max(1, req.num_agents)
        result: list[list[Position]] = [[] for _ in range(n)]
        for i, row in enumerate(all_rows):
            result[i % n].extend(row)
        return result

    def _plan_fan_out(self, req: WaypointPlanRequest) -> list[list[Position]]:
        """Agents fan out radially from center."""
        result: list[list[Position]] = []
        for i in range(req.num_agents):
            angle = 2 * math.pi * i / req.num_agents
            pts: list[Position] = []
            for dist in range(int(req.spacing_m), int(req.area_width_m / 2) + 1, int(req.spacing_m)):
                pt = self._offset_position(req.center, dist, angle)
                pts.append(Position(lat=pt.lat, lon=pt.lon, alt=req.altitude_m))
            result.append(pts)
        return result

    def _plan_perimeter(self, req: WaypointPlanRequest) -> list[list[Position]]:
        """Generate a polygon perimeter; all agents loop it."""
        pts: list[Position] = []
        n = req.perimeter_points
        radius = min(req.area_width_m, req.area_height_m) / 2
        for i in range(n):
            angle = 2 * math.pi * i / n
            pt = self._offset_position(req.center, radius, angle)
            pts.append(Position(lat=pt.lat, lon=pt.lon, alt=req.altitude_m))
        pts.append(pts[0])  # close the loop
        return [pts for _ in range(req.num_agents)]

    def _plan_lawnmower(self, req: WaypointPlanRequest) -> list[list[Position]]:
        """Classic lawnmower pattern for area coverage."""
        rows = self._lawnmower_rows(
            req.center, req.area_width_m, req.area_height_m,
            req.spacing_m, req.altitude_m,
        )
        flat: list[Position] = []
        for row in rows:
            flat.extend(row)
        n = max(1, req.num_agents)
        result: list[list[Position]] = [[] for _ in range(n)]
        for i, wp in enumerate(flat):
            result[i % n].append(wp)
        return result

    def _grid_points(
        self, center: Position, width: float, height: float,
        spacing: float, alt: float,
    ) -> list[Position]:
        points: list[Position] = []
        half_w, half_h = width / 2, height / 2
        y = -half_h
        while y <= half_h:
            x = -half_w
            while x <= half_w:
                pt = self._offset_position(center, math.sqrt(x**2 + y**2),
                                           math.atan2(x, y))
                points.append(Position(lat=pt.lat, lon=pt.lon, alt=alt))
                x += spacing
            y += spacing
        return points

    def _lawnmower_rows(
        self, center: Position, width: float, height: float,
        spacing: float, alt: float,
    ) -> list[list[Position]]:
        rows: list[list[Position]] = []
        half_w, half_h = width / 2, height / 2
        y = -half_h
        forward = True
        while y <= half_h:
            row: list[Position] = []
            x_range = range(int(-half_w), int(half_w) + 1, int(spacing))
            if not forward:
                x_range = reversed(list(x_range))
            for x in x_range:
                dist = math.sqrt(x**2 + y**2)
                angle = math.atan2(x, y)
                pt = self._offset_position(center, dist, angle)
                row.append(Position(lat=pt.lat, lon=pt.lon, alt=alt))
            rows.append(row)
            y += spacing
            forward = not forward
        return rows

    @staticmethod
    def _offset_position(origin: Position, distance_m: float, bearing_rad: float) -> Position:
        """Offset a GPS position by distance and bearing."""
        R = WaypointPlanner.EARTH_RADIUS
        lat1 = math.radians(origin.lat)
        lon1 = math.radians(origin.lon)

        lat2 = math.asin(
            math.sin(lat1) * math.cos(distance_m / R)
            + math.cos(lat1) * math.sin(distance_m / R) * math.cos(bearing_rad)
        )
        lon2 = lon1 + math.atan2(
            math.sin(bearing_rad) * math.sin(distance_m / R) * math.cos(lat1),
            math.cos(distance_m / R) - math.sin(lat1) * math.sin(lat2),
        )
        return Position(lat=math.degrees(lat2), lon=math.degrees(lon2))
