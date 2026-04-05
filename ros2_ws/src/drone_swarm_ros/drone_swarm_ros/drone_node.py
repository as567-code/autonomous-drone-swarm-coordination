"""
DroneNode: per-drone ROS2 node that publishes pose and telemetry
and accepts velocity commands from external planners.
"""

import json

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Twist
from std_msgs.msg import String


class DroneNode(Node):

    def __init__(self):
        super().__init__("drone_node")
        self.declare_parameter("system_id", 1)
        self.declare_parameter("publish_rate_hz", 4.0)

        self._system_id = self.get_parameter("system_id").value
        self._rate = self.get_parameter("publish_rate_hz").value
        ns = f"drone_{self._system_id}"

        self._pose_pub = self.create_publisher(PoseStamped, f"/{ns}/pose", 10)
        self._telem_pub = self.create_publisher(String, f"/{ns}/telemetry", 10)
        self._cmd_sub = self.create_subscription(
            Twist, f"/{ns}/cmd_vel", self._on_cmd_vel, 10
        )

        self._telemetry_data: dict = {}
        self._last_cmd: tuple[float, float, float] = (0.0, 0.0, 0.0)

        self._timer = self.create_timer(1.0 / self._rate, self._tick)
        self.get_logger().info(f"DroneNode {self._system_id} started")

    def update_telemetry(self, data: dict) -> None:
        self._telemetry_data = data

    def _on_cmd_vel(self, msg: Twist) -> None:
        self._last_cmd = (msg.linear.x, msg.linear.y, msg.linear.z)

    def _tick(self) -> None:
        if not self._telemetry_data:
            return

        pose = PoseStamped()
        pose.header.frame_id = "map"
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = self._telemetry_data.get("lon", 0.0)
        pose.pose.position.y = self._telemetry_data.get("lat", 0.0)
        pose.pose.position.z = self._telemetry_data.get("alt", 0.0)
        self._pose_pub.publish(pose)

        telem_msg = String()
        telem_msg.data = json.dumps(self._telemetry_data)
        self._telem_pub.publish(telem_msg)


def main(args=None):
    rclpy.init(args=args)
    node = DroneNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
