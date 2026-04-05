"""
MAVLink communication bridge managing async connections to multiple SITL instances.

Each drone agent communicates through a dedicated MAVLinkConnection that handles
heartbeat monitoring, command dispatch, and telemetry collection over UDP.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from pymavlink import mavutil

logger = logging.getLogger(__name__)


@dataclass
class MAVLinkMessage:
    """Wrapper around a raw MAVLink message with reception metadata."""
    system_id: int
    msg_type: str
    payload: dict[str, Any]
    timestamp: float = field(default_factory=time.time)


@dataclass
class ConnectionHealth:
    last_heartbeat: float = 0.0
    heartbeats_received: int = 0
    messages_sent: int = 0
    messages_received: int = 0
    is_alive: bool = False
    latency_ms: float = 0.0


class MAVLinkConnection:
    """Manages a single MAVLink UDP connection to one SITL instance."""

    def __init__(
        self,
        system_id: int,
        connection_string: str,
        heartbeat_timeout: float = 5.0,
        source_system: int = 255,
        source_component: int = 0,
    ):
        self.system_id = system_id
        self.connection_string = connection_string
        self.heartbeat_timeout = heartbeat_timeout
        self.source_system = source_system
        self.source_component = source_component

        self._conn: Optional[mavutil.mavfile] = None
        self._health = ConnectionHealth()
        self._rx_queue: asyncio.Queue[MAVLinkMessage] = asyncio.Queue(maxsize=256)
        self._running = False
        self._callbacks: dict[str, list[Callable]] = {}

    @property
    def health(self) -> ConnectionHealth:
        return self._health

    @property
    def is_connected(self) -> bool:
        return self._conn is not None and self._health.is_alive

    def connect(self) -> None:
        logger.info("Connecting to %s (sysid=%d)", self.connection_string, self.system_id)
        self._conn = mavutil.mavlink_connection(
            self.connection_string,
            source_system=self.source_system,
            source_component=self.source_component,
        )
        self._running = True

    def disconnect(self) -> None:
        self._running = False
        if self._conn:
            self._conn.close()
            self._conn = None
        self._health.is_alive = False
        logger.info("Disconnected sysid=%d", self.system_id)

    def on_message(self, msg_type: str, callback: Callable[[MAVLinkMessage], Any]) -> None:
        self._callbacks.setdefault(msg_type, []).append(callback)

    async def recv_loop(self) -> None:
        """Continuously receive messages in a non-blocking async loop."""
        loop = asyncio.get_event_loop()
        while self._running:
            try:
                msg = await loop.run_in_executor(None, self._blocking_recv)
                if msg is None:
                    await asyncio.sleep(0.001)
                    continue

                wrapped = MAVLinkMessage(
                    system_id=msg.get_srcSystem(),
                    msg_type=msg.get_type(),
                    payload=msg.to_dict(),
                    timestamp=time.time(),
                )

                if wrapped.msg_type == "HEARTBEAT":
                    self._health.last_heartbeat = time.time()
                    self._health.heartbeats_received += 1
                    self._health.is_alive = True

                self._health.messages_received += 1

                for cb in self._callbacks.get(wrapped.msg_type, []):
                    try:
                        cb(wrapped)
                    except Exception:
                        logger.exception("Callback error for %s", wrapped.msg_type)

                try:
                    self._rx_queue.put_nowait(wrapped)
                except asyncio.QueueFull:
                    self._rx_queue.get_nowait()
                    self._rx_queue.put_nowait(wrapped)

            except Exception:
                if self._running:
                    logger.exception("Recv error on sysid=%d", self.system_id)
                    await asyncio.sleep(0.1)

    def _blocking_recv(self) -> Any:
        if self._conn is None:
            return None
        return self._conn.recv_match(blocking=True, timeout=0.05)

    async def heartbeat_watchdog(self) -> None:
        while self._running:
            await asyncio.sleep(1.0)
            if self._health.last_heartbeat > 0:
                elapsed = time.time() - self._health.last_heartbeat
                if elapsed > self.heartbeat_timeout:
                    self._health.is_alive = False
                    logger.warning("Heartbeat timeout sysid=%d (%.1fs)", self.system_id, elapsed)

    def send_command_long(
        self,
        command: int,
        param1: float = 0, param2: float = 0, param3: float = 0,
        param4: float = 0, param5: float = 0, param6: float = 0,
        param7: float = 0,
        target_system: Optional[int] = None,
        target_component: int = 0,
    ) -> None:
        if self._conn is None:
            raise ConnectionError(f"Not connected to sysid={self.system_id}")
        self._conn.mav.command_long_send(
            target_system or self.system_id,
            target_component,
            command, 0,
            param1, param2, param3, param4, param5, param6, param7,
        )
        self._health.messages_sent += 1

    def send_set_position_target_global_int(
        self,
        lat_e7: int, lon_e7: int, alt: float,
        vx: float = 0, vy: float = 0, vz: float = 0,
        type_mask: int = 0b0000_1111_1111_1000,
        coordinate_frame: int = 6,
    ) -> None:
        """Send SET_POSITION_TARGET_GLOBAL_INT for guided-mode waypoint navigation."""
        if self._conn is None:
            raise ConnectionError(f"Not connected to sysid={self.system_id}")
        self._conn.mav.set_position_target_global_int_send(
            0,
            self.system_id, 0,
            coordinate_frame,
            type_mask,
            lat_e7, lon_e7, alt,
            vx, vy, vz,
            0, 0, 0,
            0, 0,
        )
        self._health.messages_sent += 1

    def send_mission_item_int(
        self,
        seq: int,
        frame: int,
        command: int,
        lat_e7: int, lon_e7: int, alt: float,
        param1: float = 0, param2: float = 0,
        param3: float = 0, param4: float = 0,
        current: int = 0, autocontinue: int = 1,
        mission_type: int = 0,
    ) -> None:
        if self._conn is None:
            raise ConnectionError(f"Not connected to sysid={self.system_id}")
        self._conn.mav.mission_item_int_send(
            self.system_id, 0,
            seq, frame, command,
            current, autocontinue,
            param1, param2, param3, param4,
            lat_e7, lon_e7, alt,
            mission_type,
        )
        self._health.messages_sent += 1

    async def get_message(self, timeout: float = 1.0) -> Optional[MAVLinkMessage]:
        try:
            return await asyncio.wait_for(self._rx_queue.get(), timeout=timeout)
        except asyncio.TimeoutError:
            return None


class MAVLinkBridge:
    """
    Manages a pool of MAVLinkConnections for an entire drone swarm.

    Provides centralized connection lifecycle management, message routing,
    and health monitoring across all SITL instances.
    """

    def __init__(
        self,
        num_agents: int,
        base_port: int = 14550,
        port_stride: int = 10,
        heartbeat_timeout: float = 5.0,
        protocol: str = "udp",
        host: str = "127.0.0.1",
    ):
        self.num_agents = num_agents
        self.base_port = base_port
        self.port_stride = port_stride
        self.heartbeat_timeout = heartbeat_timeout
        self.protocol = protocol
        self.host = host

        self._connections: dict[int, MAVLinkConnection] = {}
        self._tasks: list[asyncio.Task] = []
        self._global_callbacks: dict[str, list[Callable]] = {}
        self._fault_hooks: list[Callable[[int, MAVLinkMessage], Optional[MAVLinkMessage]]] = []

    def _connection_string(self, instance_id: int) -> str:
        port = self.base_port + instance_id * self.port_stride
        return f"{self.protocol}:{self.host}:{port}"

    @property
    def connections(self) -> dict[int, MAVLinkConnection]:
        return dict(self._connections)

    def get_connection(self, system_id: int) -> MAVLinkConnection:
        if system_id not in self._connections:
            raise KeyError(f"No connection for sysid={system_id}")
        return self._connections[system_id]

    def get_health(self, system_id: int) -> ConnectionHealth:
        return self.get_connection(system_id).health

    def get_all_health(self) -> dict[int, ConnectionHealth]:
        return {sid: c.health for sid, c in self._connections.items()}

    def register_fault_hook(
        self, hook: Callable[[int, MAVLinkMessage], Optional[MAVLinkMessage]]
    ) -> None:
        """Register a hook that can intercept/modify/drop messages for fault injection."""
        self._fault_hooks.append(hook)

    def on_message(self, msg_type: str, callback: Callable[[MAVLinkMessage], Any]) -> None:
        self._global_callbacks.setdefault(msg_type, []).append(callback)

    async def connect_all(self) -> None:
        logger.info("Connecting to %d SITL instances...", self.num_agents)
        for i in range(self.num_agents):
            system_id = i + 1
            conn_str = self._connection_string(i)
            conn = MAVLinkConnection(
                system_id=system_id,
                connection_string=conn_str,
                heartbeat_timeout=self.heartbeat_timeout,
            )
            for msg_type, cbs in self._global_callbacks.items():
                for cb in cbs:
                    conn.on_message(msg_type, cb)
            conn.connect()
            self._connections[system_id] = conn
            self._tasks.append(asyncio.create_task(conn.recv_loop()))
            self._tasks.append(asyncio.create_task(conn.heartbeat_watchdog()))

        logger.info("All %d connections established", self.num_agents)

    async def disconnect_all(self) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        for conn in self._connections.values():
            conn.disconnect()
        self._connections.clear()
        logger.info("All connections closed")

    def send_command(
        self, system_id: int, command: int, **params: float
    ) -> None:
        conn = self.get_connection(system_id)
        conn.send_command_long(
            command,
            param1=params.get("param1", 0),
            param2=params.get("param2", 0),
            param3=params.get("param3", 0),
            param4=params.get("param4", 0),
            param5=params.get("param5", 0),
            param6=params.get("param6", 0),
            param7=params.get("param7", 0),
        )

    def broadcast_command(self, command: int, **params: float) -> None:
        for system_id in self._connections:
            self.send_command(system_id, command, **params)

    async def wait_for_all_heartbeats(self, timeout: float = 30.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            all_alive = all(c.health.is_alive for c in self._connections.values())
            if all_alive:
                return True
            await asyncio.sleep(0.5)
        dead = [sid for sid, c in self._connections.items() if not c.health.is_alive]
        logger.error("Heartbeat timeout for sysids: %s", dead)
        return False
