"""
FormationController: manages formation flying with predefined patterns
and dynamic leader-follower offset computation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from src.core.drone_agent import Position


class FormationType(Enum):
    V_SHAPE = "v_shape"
    LINE = "line"
    GRID = "grid"
    CIRCLE = "circle"
    DIAMOND = "diamond"
    CUSTOM = "custom"


@dataclass
class FormationSlot:
    agent_id: int
    offset_north_m: float
    offset_east_m: float
    offset_down_m: float = 0.0


class FormationController:
    """
    Computes and maintains formation positions relative to a leader.
    """

    def __init__(
        self,
        formation_type: FormationType = FormationType.V_SHAPE,
        spacing_m: float = 10.0,
        custom_offsets: Optional[list[tuple[float, float, float]]] = None,
    ):
        self.formation_type = formation_type
        self.spacing = spacing_m
        self._custom_offsets = custom_offsets or []
        self._slots: list[FormationSlot] = []
        self._leader_id: Optional[int] = None

    @property
    def slots(self) -> list[FormationSlot]:
        return list(self._slots)

    def assign_formation(
        self, agent_ids: list[int], leader_id: Optional[int] = None
    ) -> list[FormationSlot]:
        """Assign formation slots to agents. First agent is leader by default."""
        self._leader_id = leader_id or agent_ids[0]
        followers = [aid for aid in agent_ids if aid != self._leader_id]
        n = len(followers)

        dispatch = {
            FormationType.V_SHAPE: self._v_shape_offsets,
            FormationType.LINE: self._line_offsets,
            FormationType.GRID: self._grid_offsets,
            FormationType.CIRCLE: self._circle_offsets,
            FormationType.DIAMOND: self._diamond_offsets,
            FormationType.CUSTOM: self._custom_formation_offsets,
        }
        offsets = dispatch[self.formation_type](n)

        self._slots = [FormationSlot(agent_id=self._leader_id,
                                     offset_north_m=0, offset_east_m=0)]
        for i, fid in enumerate(followers):
            if i < len(offsets):
                dn, de, dd = offsets[i]
            else:
                dn, de, dd = (-self.spacing * (i + 1), 0, 0)
            self._slots.append(FormationSlot(
                agent_id=fid, offset_north_m=dn, offset_east_m=de, offset_down_m=dd
            ))
        return list(self._slots)

    def compute_target_positions(
        self, leader_pos: Position, leader_heading_deg: float
    ) -> dict[int, Position]:
        """Given leader position and heading, compute target position for each slot."""
        heading_rad = math.radians(leader_heading_deg)
        targets: dict[int, Position] = {}
        for slot in self._slots:
            rotated_n = (
                slot.offset_north_m * math.cos(heading_rad)
                - slot.offset_east_m * math.sin(heading_rad)
            )
            rotated_e = (
                slot.offset_north_m * math.sin(heading_rad)
                + slot.offset_east_m * math.cos(heading_rad)
            )
            target_lat = leader_pos.lat + rotated_n / 111_320
            cos_lat = math.cos(math.radians(leader_pos.lat))
            target_lon = leader_pos.lon + rotated_e / (111_320 * cos_lat)
            target_alt = leader_pos.alt - slot.offset_down_m

            targets[slot.agent_id] = Position(
                lat=target_lat, lon=target_lon, alt=target_alt
            )
        return targets

    def _v_shape_offsets(self, n: int) -> list[tuple[float, float, float]]:
        offsets: list[tuple[float, float, float]] = []
        for i in range(n):
            row = (i // 2) + 1
            side = 1 if i % 2 == 0 else -1
            offsets.append((
                -row * self.spacing * 0.7,
                side * row * self.spacing * 0.7,
                0.0,
            ))
        return offsets

    def _line_offsets(self, n: int) -> list[tuple[float, float, float]]:
        return [(-self.spacing * (i + 1), 0, 0) for i in range(n)]

    def _grid_offsets(self, n: int) -> list[tuple[float, float, float]]:
        cols = max(1, int(math.ceil(math.sqrt(n))))
        offsets: list[tuple[float, float, float]] = []
        for i in range(n):
            row = i // cols
            col = i % cols
            offsets.append((
                -self.spacing * (row + 1),
                self.spacing * (col - cols // 2),
                0.0,
            ))
        return offsets

    def _circle_offsets(self, n: int) -> list[tuple[float, float, float]]:
        radius = self.spacing * max(1, n) / (2 * math.pi)
        offsets: list[tuple[float, float, float]] = []
        for i in range(n):
            angle = 2 * math.pi * i / n
            offsets.append((
                radius * math.cos(angle),
                radius * math.sin(angle),
                0.0,
            ))
        return offsets

    def _diamond_offsets(self, n: int) -> list[tuple[float, float, float]]:
        offsets: list[tuple[float, float, float]] = []
        for i in range(n):
            ring = (i // 4) + 1
            quadrant = i % 4
            angles = [0, math.pi / 2, math.pi, 3 * math.pi / 2]
            angle = angles[quadrant]
            dist = ring * self.spacing
            offsets.append((
                dist * math.cos(angle),
                dist * math.sin(angle),
                0.0,
            ))
        return offsets

    def _custom_formation_offsets(self, n: int) -> list[tuple[float, float, float]]:
        if self._custom_offsets:
            return self._custom_offsets[:n]
        return self._grid_offsets(n)
