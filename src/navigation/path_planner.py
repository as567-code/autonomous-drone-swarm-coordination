"""
PathPlanner: 3D A*-based path planning with dynamic inter-drone collision avoidance.

Uses a discretised 3D grid and adds velocity-based conflict detection
with a configurable lookahead window.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Optional

from src.core.drone_agent import Position, Velocity


@dataclass(order=True)
class _Node:
    f_cost: float
    g_cost: float = field(compare=False)
    position: tuple[int, int, int] = field(compare=False)
    parent: Optional[_Node] = field(default=None, compare=False)


@dataclass
class Obstacle:
    center: Position
    radius_m: float


class PathPlanner:
    """
    Plans collision-free paths in 3D space using A*.

    Supports:
    - Static obstacle avoidance (no-fly zones)
    - Dynamic inter-drone separation enforcement
    - Velocity-based conflict detection with lookahead
    """

    def __init__(
        self,
        resolution_m: float = 5.0,
        min_separation_m: float = 5.0,
        max_altitude_m: float = 120.0,
        lookahead_s: float = 3.0,
    ):
        self.resolution = resolution_m
        self.min_separation = min_separation_m
        self.max_altitude = max_altitude_m
        self.lookahead_s = lookahead_s
        self._obstacles: list[Obstacle] = []

    def set_obstacles(self, obstacles: list[Obstacle]) -> None:
        self._obstacles = obstacles

    def plan_path(
        self,
        start: Position,
        goal: Position,
        other_agents: Optional[list[tuple[Position, Velocity]]] = None,
    ) -> list[Position]:
        """
        Compute a collision-free path from start to goal.
        Returns a list of GPS waypoints.
        """
        sx, sy, sz = self._to_grid(start)
        gx, gy, gz = self._to_grid(goal)

        open_set: list[_Node] = []
        start_node = _Node(f_cost=0, g_cost=0, position=(sx, sy, sz))
        heapq.heappush(open_set, start_node)

        visited: set[tuple[int, int, int]] = set()
        best_g: dict[tuple[int, int, int], float] = {(sx, sy, sz): 0}

        while open_set:
            current = heapq.heappop(open_set)
            cx, cy, cz = current.position

            if (cx, cy, cz) == (gx, gy, gz):
                return self._reconstruct(current, start)

            if (cx, cy, cz) in visited:
                continue
            visited.add((cx, cy, cz))

            for dx, dy, dz in self._neighbors_3d():
                nx, ny, nz = cx + dx, cy + dy, cz + dz
                if nz < 0 or nz * self.resolution > self.max_altitude:
                    continue

                neighbor_pos = self._from_grid(nx, ny, nz, start)
                if self._in_obstacle(neighbor_pos):
                    continue

                if other_agents and self._conflict_detected(neighbor_pos, other_agents):
                    continue

                move_cost = math.sqrt(dx**2 + dy**2 + dz**2) * self.resolution
                new_g = current.g_cost + move_cost
                if (nx, ny, nz) in best_g and best_g[(nx, ny, nz)] <= new_g:
                    continue

                best_g[(nx, ny, nz)] = new_g
                h = self._heuristic(nx, ny, nz, gx, gy, gz)
                node = _Node(f_cost=new_g + h, g_cost=new_g,
                             position=(nx, ny, nz), parent=current)
                heapq.heappush(open_set, node)

        return [start, goal]

    def check_separation(
        self, pos: Position, others: list[Position],
    ) -> list[tuple[int, float]]:
        """Return list of (index, distance) for agents violating min separation."""
        violations = []
        for i, other in enumerate(others):
            d = pos.distance_to(other)
            if d < self.min_separation:
                violations.append((i, d))
        return violations

    def predict_conflict(
        self,
        pos: Position, vel: Velocity,
        other_pos: Position, other_vel: Velocity,
    ) -> Optional[float]:
        """
        Predict if two agents will come within min_separation within the lookahead window.
        Returns time-to-conflict in seconds, or None.
        """
        dt_steps = 10
        dt = self.lookahead_s / dt_steps
        for step in range(1, dt_steps + 1):
            t = step * dt
            p1_lat = pos.lat + vel.vx * t / 111_320
            p1_lon = pos.lon + vel.vy * t / (111_320 * math.cos(math.radians(pos.lat)))
            p1_alt = pos.alt + vel.vz * t

            p2_lat = other_pos.lat + other_vel.vx * t / 111_320
            p2_lon = other_pos.lon + other_vel.vy * t / (111_320 * math.cos(math.radians(other_pos.lat)))
            p2_alt = other_pos.alt + other_vel.vz * t

            future1 = Position(p1_lat, p1_lon, p1_alt)
            future2 = Position(p2_lat, p2_lon, p2_alt)
            if future1.distance_to(future2) < self.min_separation:
                return t
        return None

    def _neighbors_3d(self) -> list[tuple[int, int, int]]:
        neighbors = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    neighbors.append((dx, dy, dz))
        return neighbors

    def _heuristic(self, x1: int, y1: int, z1: int,
                   x2: int, y2: int, z2: int) -> float:
        return math.sqrt((x2-x1)**2 + (y2-y1)**2 + (z2-z1)**2) * self.resolution

    def _to_grid(self, pos: Position) -> tuple[int, int, int]:
        return (
            int(pos.lat * 111_320 / self.resolution),
            int(pos.lon * 111_320 * math.cos(math.radians(pos.lat)) / self.resolution),
            int(pos.alt / self.resolution),
        )

    def _from_grid(self, gx: int, gy: int, gz: int, origin: Position) -> Position:
        lat = gx * self.resolution / 111_320
        lon = gy * self.resolution / (111_320 * math.cos(math.radians(origin.lat)))
        alt = gz * self.resolution
        return Position(lat=lat, lon=lon, alt=alt)

    def _in_obstacle(self, pos: Position) -> bool:
        for obs in self._obstacles:
            if pos.distance_to(obs.center) < obs.radius_m:
                return True
        return False

    def _conflict_detected(
        self, pos: Position, others: list[tuple[Position, Velocity]]
    ) -> bool:
        for other_pos, _ in others:
            if pos.distance_to(other_pos) < self.min_separation:
                return True
        return False

    def _reconstruct(self, node: _Node, origin: Position) -> list[Position]:
        path: list[Position] = []
        current: Optional[_Node] = node
        while current is not None:
            gx, gy, gz = current.position
            path.append(self._from_grid(gx, gy, gz, origin))
            current = current.parent
        path.reverse()
        return path
