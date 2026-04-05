"""
Parametric ROS2 launch file for the drone swarm.

Usage:
  ros2 launch drone_swarm_ros swarm_launch.py num_drones:=20
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    num_drones_arg = DeclareLaunchArgument(
        "num_drones", default_value="20",
        description="Number of drones in the swarm"
    )
    tick_rate_arg = DeclareLaunchArgument(
        "tick_rate_hz", default_value="2.0",
        description="Swarm status publish rate"
    )

    num_drones = int(LaunchConfiguration("num_drones").perform(None) or "20")

    swarm_node = Node(
        package="drone_swarm_ros",
        executable="swarm_node",
        name="swarm_node",
        parameters=[{
            "num_drones": num_drones,
            "tick_rate_hz": LaunchConfiguration("tick_rate_hz"),
        }],
        output="screen",
    )

    telemetry_node = Node(
        package="drone_swarm_ros",
        executable="telemetry_node",
        name="telemetry_node",
        parameters=[{"num_drones": num_drones}],
        output="screen",
    )

    drone_nodes = []
    for i in range(num_drones):
        sid = i + 1
        drone_nodes.append(Node(
            package="drone_swarm_ros",
            executable="drone_node",
            name=f"drone_node_{sid}",
            namespace=f"drone_{sid}",
            parameters=[{
                "system_id": sid,
                "publish_rate_hz": 4.0,
            }],
            output="screen",
        ))

    return LaunchDescription([
        num_drones_arg,
        tick_rate_arg,
        swarm_node,
        telemetry_node,
        GroupAction(actions=drone_nodes),
    ])
