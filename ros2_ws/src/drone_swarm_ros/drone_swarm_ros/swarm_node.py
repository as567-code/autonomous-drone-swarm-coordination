"""
SwarmNode: ROS2 node that acts as the central swarm coordinator,
publishing aggregate status and relaying mission commands.
"""

import json

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class SwarmNode(Node):

    def __init__(self):
        super().__init__("swarm_node")
        self.declare_parameter("num_drones", 20)
        self.declare_parameter("tick_rate_hz", 2.0)

        self._num_drones = self.get_parameter("num_drones").value
        self._tick_rate = self.get_parameter("tick_rate_hz").value

        self._status_pub = self.create_publisher(String, "/swarm/status", 10)
        self._mission_sub = self.create_subscription(
            String, "/swarm/mission", self._on_mission, 10
        )

        self._drone_telem: dict[int, dict] = {}
        self._telem_subs = []
        for i in range(self._num_drones):
            sid = i + 1
            sub = self.create_subscription(
                String, f"/drone_{sid}/telemetry",
                lambda msg, s=sid: self._on_telemetry(s, msg), 10
            )
            self._telem_subs.append(sub)

        period = 1.0 / self._tick_rate
        self._timer = self.create_timer(period, self._publish_status)
        self.get_logger().info(f"SwarmNode started: {self._num_drones} drones, {self._tick_rate}Hz")

    def _on_telemetry(self, system_id: int, msg: String) -> None:
        try:
            self._drone_telem[system_id] = json.loads(msg.data)
        except json.JSONDecodeError:
            pass

    def _on_mission(self, msg: String) -> None:
        self.get_logger().info(f"Mission command received: {msg.data[:100]}")

    def _publish_status(self) -> None:
        n = len(self._drone_telem)
        if n == 0:
            return
        batteries = [t.get("battery_pct", 0) for t in self._drone_telem.values()]
        status = {
            "num_active": n,
            "num_total": self._num_drones,
            "avg_battery": sum(batteries) / n if n else 0,
            "min_battery": min(batteries) if batteries else 0,
            "agents": {str(k): v for k, v in self._drone_telem.items()},
        }
        msg = String()
        msg.data = json.dumps(status)
        self._status_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = SwarmNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
