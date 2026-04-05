"""
TelemetryNode: aggregates telemetry from all drone nodes into a unified
stream for logging, visualization, and external consumers.
"""

import json

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class TelemetryNode(Node):

    def __init__(self):
        super().__init__("telemetry_node")
        self.declare_parameter("num_drones", 20)
        self.declare_parameter("output_rate_hz", 2.0)

        self._num_drones = self.get_parameter("num_drones").value
        self._rate = self.get_parameter("output_rate_hz").value

        self._aggregated_pub = self.create_publisher(
            String, "/swarm/telemetry_aggregate", 10
        )
        self._latest: dict[int, dict] = {}
        self._subs = []

        for i in range(self._num_drones):
            sid = i + 1
            sub = self.create_subscription(
                String, f"/drone_{sid}/telemetry",
                lambda msg, s=sid: self._on_telem(s, msg), 10
            )
            self._subs.append(sub)

        self._timer = self.create_timer(1.0 / self._rate, self._publish_aggregate)
        self.get_logger().info(
            f"TelemetryNode: aggregating {self._num_drones} drones at {self._rate}Hz"
        )

    def _on_telem(self, system_id: int, msg: String) -> None:
        try:
            self._latest[system_id] = json.loads(msg.data)
        except json.JSONDecodeError:
            pass

    def _publish_aggregate(self) -> None:
        if not self._latest:
            return
        aggregate = {
            "num_reporting": len(self._latest),
            "drones": {str(k): v for k, v in self._latest.items()},
        }
        msg = String()
        msg.data = json.dumps(aggregate)
        self._aggregated_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = TelemetryNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
