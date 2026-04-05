from setuptools import setup

package_name = "drone_swarm_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/swarm_launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={
        "console_scripts": [
            "swarm_node = drone_swarm_ros.swarm_node:main",
            "drone_node = drone_swarm_ros.drone_node:main",
            "telemetry_node = drone_swarm_ros.telemetry_node:main",
        ],
    },
)
