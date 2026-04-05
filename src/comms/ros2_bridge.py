"""
ROS2Bridge: optional overlay that maps the internal swarm state to ROS2 topics.

When ROS2 (rclpy) is available, creates publishers and subscribers for each
drone agent so the swarm integrates with the ROS2 ecosystem (rviz, rosbag, nav2).
If rclpy is not installed, the bridge operates as a no-op.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from src.core.drone_agent import DroneAgent

logger = logging.getLogger(__name__)

_rclpy_available = False
try:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import PoseStamped, Twist
    from std_msgs.msg import String, Float32
    _rclpy_available = True
except ImportError:
    pass


class ROS2Bridge:
    """
    Bridges the swarm's internal state to ROS2 topics.

    Per-drone topics (namespaced /drone_{id}/):
      - pose      (PoseStamped): current position
      - telemetry (String/JSON): full telemetry blob
      - cmd_vel   (Twist): velocity commands (subscriber)

    Swarm-level topics:
      - /swarm/status (String/JSON): aggregate swarm status
      - /swarm/mission (String/JSON): mission commands
    """

    def __init__(self, num_agents: int = 20, node_name: str = "swarm_bridge"):
        self.num_agents = num_agents
        self._node_name = node_name
        self._node: Any = None
        self._pose_pubs: dict[int, Any] = {}
        self._telem_pubs: dict[int, Any] = {}
        self._cmd_subs: dict[int, Any] = {}
        self._status_pub: Any = None
        self._cmd_callbacks: dict[int, list] = {}
        self._active = False

    @property
    def is_available(self) -> bool:
        return _rclpy_available

    def initialize(self) -> bool:
        if not _rclpy_available:
            logger.warning("rclpy not available; ROS2Bridge running as no-op")
            return False

        try:
            rclpy.init()
        except RuntimeError:
            pass

        self._node = Node(self._node_name)

        for i in range(self.num_agents):
            sid = i + 1
            ns = f"drone_{sid}"
            self._pose_pubs[sid] = self._node.create_publisher(
                PoseStamped, f"/{ns}/pose", 10
            )
            self._telem_pubs[sid] = self._node.create_publisher(
                String, f"/{ns}/telemetry", 10
            )
            self._cmd_subs[sid] = self._node.create_subscription(
                Twist, f"/{ns}/cmd_vel",
                lambda msg, s=sid: self._on_cmd_vel(s, msg), 10
            )

        self._status_pub = self._node.create_publisher(String, "/swarm/status", 10)
        self._active = True
        logger.info("ROS2Bridge initialized with %d drone topics", self.num_agents)
        return True

    def publish_pose(self, agent: DroneAgent) -> None:
        if not self._active:
            return
        pub = self._pose_pubs.get(agent.system_id)
        if pub is None:
            return
        msg = PoseStamped()
        msg.header.frame_id = "map"
        msg.pose.position.x = agent.telemetry.position.lon
        msg.pose.position.y = agent.telemetry.position.lat
        msg.pose.position.z = agent.telemetry.position.relative_alt
        pub.publish(msg)

    def publish_telemetry(self, agent: DroneAgent) -> None:
        if not self._active:
            return
        pub = self._telem_pubs.get(agent.system_id)
        if pub is None:
            return
        import json
        data = {
            "system_id": agent.system_id,
            "state": agent.state.value,
            "lat": agent.telemetry.position.lat,
            "lon": agent.telemetry.position.lon,
            "alt": agent.telemetry.position.relative_alt,
            "battery_pct": agent.telemetry.battery_pct,
            "speed": agent.telemetry.velocity.speed,
            "mode": agent.telemetry.flight_mode,
            "mission_progress": agent.mission_progress,
        }
        msg = String()
        msg.data = json.dumps(data)
        pub.publish(msg)

    def publish_swarm_status(self, status_json: str) -> None:
        if not self._active or self._status_pub is None:
            return
        msg = String()
        msg.data = status_json
        self._status_pub.publish(msg)

    def on_cmd_vel(self, system_id: int, callback) -> None:
        self._cmd_callbacks.setdefault(system_id, []).append(callback)

    def _on_cmd_vel(self, system_id: int, msg: Any) -> None:
        for cb in self._cmd_callbacks.get(system_id, []):
            cb(msg.linear.x, msg.linear.y, msg.linear.z)

    def spin_once(self, timeout_sec: float = 0.01) -> None:
        if self._active and self._node:
            rclpy.spin_once(self._node, timeout_sec=timeout_sec)

    def shutdown(self) -> None:
        if self._active and self._node:
            self._node.destroy_node()
            try:
                rclpy.shutdown()
            except Exception:
                pass
            self._active = False
