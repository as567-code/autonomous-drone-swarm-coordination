"""
DroneAgent: finite-state-machine abstraction for a single drone in the swarm.

Each agent wraps a MAVLinkConnection and exposes high-level commands
(arm, takeoff, goto, land, RTL) while maintaining telemetry state.
"""

from __future__ import annotations

import asyncio
import enum
import logging
import math
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from pymavlink import mavutil

if TYPE_CHECKING:
    from src.comms.mavlink_bridge import MAVLinkBridge, MAVLinkConnection

logger = logging.getLogger(__name__)


class DroneState(enum.Enum):
    IDLE = "IDLE"
    ARMING = "ARMING"
    ARMED = "ARMED"
    TAKING_OFF = "TAKING_OFF"
    NAVIGATING = "NAVIGATING"
    HOVERING = "HOVERING"
    LANDING = "LANDING"
    LANDED = "LANDED"
    EMERGENCY = "EMERGENCY"


@dataclass
class Position:
    lat: float = 0.0
    lon: float = 0.0
    alt: float = 0.0
    relative_alt: float = 0.0

    def distance_to(self, other: Position) -> float:
        """Haversine distance in metres (horizontal) + altitude delta."""
        R = 6_371_000
        dlat = math.radians(other.lat - self.lat)
        dlon = math.radians(other.lon - self.lon)
        a = (
            math.sin(dlat / 2) ** 2
            + math.cos(math.radians(self.lat))
            * math.cos(math.radians(other.lat))
            * math.sin(dlon / 2) ** 2
        )
        horiz = 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        vert = abs(other.alt - self.alt)
        return math.sqrt(horiz**2 + vert**2)

    def to_e7(self) -> tuple[int, int]:
        return int(self.lat * 1e7), int(self.lon * 1e7)


@dataclass
class Velocity:
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0

    @property
    def speed(self) -> float:
        return math.sqrt(self.vx**2 + self.vy**2 + self.vz**2)


@dataclass
class DroneTelemetry:
    position: Position = field(default_factory=Position)
    velocity: Velocity = field(default_factory=Velocity)
    heading_deg: float = 0.0
    battery_pct: float = 100.0
    battery_voltage: float = 12.6
    gps_fix_type: int = 0
    gps_satellites: int = 0
    armed: bool = False
    flight_mode: str = "STABILIZE"
    last_update: float = 0.0


class DroneAgent:
    """
    High-level controller for one drone, backed by a MAVLink connection.

    Manages state transitions, dispatches MAVLink commands, and keeps
    telemetry up to date from incoming messages.
    """

    VALID_TRANSITIONS: dict[DroneState, set[DroneState]] = {
        DroneState.IDLE: {DroneState.ARMING, DroneState.EMERGENCY},
        DroneState.ARMING: {DroneState.ARMED, DroneState.IDLE, DroneState.EMERGENCY},
        DroneState.ARMED: {DroneState.TAKING_OFF, DroneState.IDLE, DroneState.EMERGENCY},
        DroneState.TAKING_OFF: {DroneState.HOVERING, DroneState.NAVIGATING, DroneState.EMERGENCY},
        DroneState.NAVIGATING: {DroneState.HOVERING, DroneState.LANDING, DroneState.EMERGENCY},
        DroneState.HOVERING: {DroneState.NAVIGATING, DroneState.LANDING, DroneState.EMERGENCY},
        DroneState.LANDING: {DroneState.LANDED, DroneState.EMERGENCY},
        DroneState.LANDED: {DroneState.IDLE, DroneState.EMERGENCY},
        DroneState.EMERGENCY: {DroneState.IDLE, DroneState.LANDED},
    }

    def __init__(
        self,
        system_id: int,
        bridge: MAVLinkBridge,
        home_position: Optional[Position] = None,
    ):
        self.system_id = system_id
        self._bridge = bridge
        self.state = DroneState.IDLE
        self.telemetry = DroneTelemetry()
        self.home_position = home_position or Position()
        self.mission_waypoints: list[Position] = []
        self.current_waypoint_idx: int = 0
        self.target_altitude: float = 30.0
        self._state_enter_time: float = time.time()

    @property
    def _conn(self) -> MAVLinkConnection:
        return self._bridge.get_connection(self.system_id)

    def _transition(self, new_state: DroneState) -> None:
        if new_state not in self.VALID_TRANSITIONS.get(self.state, set()):
            raise ValueError(
                f"Invalid transition {self.state.value} -> {new_state.value} "
                f"for drone {self.system_id}"
            )
        logger.info(
            "Drone %d: %s -> %s", self.system_id, self.state.value, new_state.value
        )
        self.state = new_state
        self._state_enter_time = time.time()

    def update_telemetry_from_message(self, msg_type: str, payload: dict) -> None:
        """Update internal telemetry from a decoded MAVLink message dict."""
        now = time.time()
        if msg_type == "GLOBAL_POSITION_INT":
            self.telemetry.position.lat = payload.get("lat", 0) / 1e7
            self.telemetry.position.lon = payload.get("lon", 0) / 1e7
            self.telemetry.position.alt = payload.get("alt", 0) / 1000.0
            self.telemetry.position.relative_alt = payload.get("relative_alt", 0) / 1000.0
            self.telemetry.velocity.vx = payload.get("vx", 0) / 100.0
            self.telemetry.velocity.vy = payload.get("vy", 0) / 100.0
            self.telemetry.velocity.vz = payload.get("vz", 0) / 100.0
            self.telemetry.heading_deg = payload.get("hdg", 0) / 100.0
            self.telemetry.last_update = now

        elif msg_type == "SYS_STATUS":
            self.telemetry.battery_pct = payload.get("battery_remaining", -1)
            self.telemetry.battery_voltage = payload.get("voltage_battery", 0) / 1000.0

        elif msg_type == "GPS_RAW_INT":
            self.telemetry.gps_fix_type = payload.get("fix_type", 0)
            self.telemetry.gps_satellites = payload.get("satellites_visible", 0)

        elif msg_type == "HEARTBEAT":
            base_mode = payload.get("base_mode", 0)
            self.telemetry.armed = bool(base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
            custom_mode = payload.get("custom_mode", 0)
            self.telemetry.flight_mode = self._decode_flight_mode(custom_mode)

    @staticmethod
    def _decode_flight_mode(custom_mode: int) -> str:
        mode_map = {
            0: "STABILIZE", 2: "ALT_HOLD", 3: "AUTO",
            4: "GUIDED", 5: "LOITER", 6: "RTL",
            9: "LAND", 16: "POSHOLD",
        }
        return mode_map.get(custom_mode, f"MODE_{custom_mode}")

    async def arm(self) -> bool:
        self._transition(DroneState.ARMING)
        self._conn.send_command_long(
            mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, param1=1
        )
        if await self._wait_for_armed(timeout=10.0):
            self._transition(DroneState.ARMED)
            return True
        self._transition(DroneState.IDLE)
        return False

    async def takeoff(self, altitude: float = 30.0) -> bool:
        if self.state != DroneState.ARMED:
            logger.warning("Drone %d: cannot takeoff from state %s", self.system_id, self.state)
            return False
        self.target_altitude = altitude
        self._set_mode("GUIDED")
        await asyncio.sleep(0.5)
        self._transition(DroneState.TAKING_OFF)
        self._conn.send_command_long(
            mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
            param7=altitude,
        )
        if await self._wait_for_altitude(altitude * 0.9, timeout=30.0):
            self._transition(DroneState.HOVERING)
            return True
        return False

    async def goto_waypoint(self, waypoint: Position) -> None:
        if self.state not in (DroneState.HOVERING, DroneState.NAVIGATING):
            logger.warning("Drone %d: cannot navigate from state %s", self.system_id, self.state)
            return
        if self.state != DroneState.NAVIGATING:
            self._transition(DroneState.NAVIGATING)
        lat_e7, lon_e7 = waypoint.to_e7()
        self._conn.send_set_position_target_global_int(
            lat_e7=lat_e7, lon_e7=lon_e7, alt=waypoint.alt,
        )

    async def goto_velocity(self, vx: float, vy: float, vz: float) -> None:
        """Send velocity commands in NED frame (used by policy network)."""
        if self.state not in (DroneState.HOVERING, DroneState.NAVIGATING):
            return
        if self.state != DroneState.NAVIGATING:
            self._transition(DroneState.NAVIGATING)
        if self._conn._conn is None:
            return
        type_mask = 0b0000_1111_1100_0111  # velocity only
        self._conn._conn.mav.set_position_target_global_int_send(
            0, self.system_id, 0, 6, type_mask,
            0, 0, 0, vx, vy, vz, 0, 0, 0, 0, 0,
        )

    async def land(self) -> bool:
        if self.state in (DroneState.IDLE, DroneState.LANDED, DroneState.LANDING):
            return True
        self._transition(DroneState.LANDING)
        self._set_mode("LAND")
        if await self._wait_for_disarmed(timeout=60.0):
            self._transition(DroneState.LANDED)
            return True
        return False

    async def emergency_rtl(self) -> None:
        logger.warning("Drone %d: EMERGENCY RTL triggered", self.system_id)
        self.state = DroneState.EMERGENCY
        self._state_enter_time = time.time()
        self._set_mode("RTL")

    async def hover(self) -> None:
        if self.state == DroneState.NAVIGATING:
            self._transition(DroneState.HOVERING)
            self._set_mode("LOITER")

    def _set_mode(self, mode: str) -> None:
        mode_map = {
            "STABILIZE": 0, "ALT_HOLD": 2, "AUTO": 3,
            "GUIDED": 4, "LOITER": 5, "RTL": 6,
            "LAND": 9, "POSHOLD": 16,
        }
        mode_id = mode_map.get(mode)
        if mode_id is None:
            raise ValueError(f"Unknown mode: {mode}")
        self._conn.send_command_long(
            mavutil.mavlink.MAV_CMD_DO_SET_MODE,
            param1=mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
            param2=float(mode_id),
        )

    async def execute_mission(self, waypoints: list[Position]) -> float:
        """
        Execute a full waypoint mission. Returns fraction completed (0.0 - 1.0).
        """
        self.mission_waypoints = waypoints
        self.current_waypoint_idx = 0

        for i, wp in enumerate(waypoints):
            self.current_waypoint_idx = i
            await self.goto_waypoint(wp)
            if not await self._wait_for_waypoint_reached(wp, timeout=60.0):
                logger.warning(
                    "Drone %d: failed to reach waypoint %d", self.system_id, i
                )
                return i / len(waypoints) if waypoints else 0.0
            if self.state == DroneState.EMERGENCY:
                return i / len(waypoints)

        return 1.0

    @property
    def mission_progress(self) -> float:
        if not self.mission_waypoints:
            return 0.0
        return self.current_waypoint_idx / len(self.mission_waypoints)

    async def _wait_for_armed(self, timeout: float = 10.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.telemetry.armed:
                return True
            await asyncio.sleep(0.2)
        return False

    async def _wait_for_altitude(self, target_alt: float, timeout: float = 30.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.telemetry.position.relative_alt >= target_alt:
                return True
            await asyncio.sleep(0.5)
        return False

    async def _wait_for_disarmed(self, timeout: float = 60.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if not self.telemetry.armed:
                return True
            await asyncio.sleep(0.5)
        return False

    async def _wait_for_waypoint_reached(
        self, wp: Position, timeout: float = 60.0, radius: float = 2.0
    ) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.state == DroneState.EMERGENCY:
                return False
            dist = self.telemetry.position.distance_to(wp)
            if dist < radius:
                return True
            await asyncio.sleep(0.5)
        return False

    def __repr__(self) -> str:
        return (
            f"DroneAgent(id={self.system_id}, state={self.state.value}, "
            f"pos=({self.telemetry.position.lat:.6f},{self.telemetry.position.lon:.6f},"
            f"{self.telemetry.position.relative_alt:.1f}m), "
            f"batt={self.telemetry.battery_pct}%)"
        )
