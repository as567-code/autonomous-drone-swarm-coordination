#!/usr/bin/env python3
"""
Main entry point: launches SITL instances, initializes the swarm coordinator,
and runs the telemetry dashboard.

Usage:
    python -m scripts.run_swarm --config config/swarm_config.yaml --scenario area_search
    python -m scripts.run_swarm --no-sitl --num-agents 5
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Drone Swarm Coordinator")
    p.add_argument("--config", default="config/swarm_config.yaml", help="Config YAML path")
    p.add_argument("--scenario", default=None, help="Scenario to run (omit for interactive)")
    p.add_argument("--num-agents", type=int, default=None, help="Override agent count")
    p.add_argument("--no-sitl", action="store_true", help="Skip SITL launch")
    p.add_argument("--no-dashboard", action="store_true", help="Skip TUI dashboard")
    p.add_argument("--altitude", type=float, default=None, help="Override takeoff altitude")
    return p.parse_args()


async def main() -> None:
    args = parse_args()

    config_path = Path(args.config)
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
    else:
        logger.warning("Config not found at %s, using defaults", config_path)
        config = {}

    if args.num_agents:
        config.setdefault("swarm", {})["num_agents"] = args.num_agents

    from src.core.mission_engine import MissionEngine
    from src.core.swarm_coordinator import SwarmCoordinator
    from src.safety.collision_avoidance import CollisionAvoidance
    from src.safety.emergency_protocols import EmergencyProtocol
    from src.safety.geofence import GeofenceEnforcer

    sitl_launcher = None
    if not args.no_sitl:
        from sitl.launcher import SITLLauncher
        sitl_cfg = config.get("sitl", {})
        mav_cfg = config.get("mavlink", {})
        num = config.get("swarm", {}).get("num_agents", 20)
        sitl_launcher = SITLLauncher(
            num_instances=num,
            base_port=mav_cfg.get("base_port", 14550),
            port_stride=mav_cfg.get("port_stride", 10),
            vehicle_type=sitl_cfg.get("vehicle_type", "ArduCopter"),
            home=sitl_cfg.get("ardupilot_home", "-35.363262,149.165237,584,0"),
            speedup=sitl_cfg.get("speedup", 1),
        )
        logger.info("Launching SITL instances...")
        await sitl_launcher.launch_all()
        await asyncio.sleep(sitl_cfg.get("startup_delay_s", 3.0))

    coordinator = SwarmCoordinator(config)
    mission_engine = MissionEngine("config/scenarios", config)
    coordinator.set_mission_engine(mission_engine)

    geofence = GeofenceEnforcer.from_config(config)
    collision = CollisionAvoidance(
        avoidance_radius_m=config.get("safety", {}).get("collision_avoidance_radius_m", 8.0),
        min_separation_m=config.get("navigation", {}).get("min_separation_m", 5.0),
    )
    emergency = EmergencyProtocol(
        emergency_battery_pct=config.get("safety", {}).get("emergency_battery_pct", 15.0),
        critical_battery_pct=config.get("safety", {}).get("critical_battery_pct", 5.0),
    )
    coordinator.add_safety_system(geofence)
    coordinator.add_safety_system(collision)
    coordinator.add_safety_system(emergency)

    await coordinator.initialize()
    logger.info("Waiting for all heartbeats...")
    ready = await coordinator.wait_for_ready(timeout=30.0)
    if not ready:
        logger.warning("Not all agents ready; proceeding anyway")

    dashboard_task = None
    if not args.no_dashboard:
        from dashboard.telemetry_dashboard import TelemetryDashboard
        dashboard = TelemetryDashboard(coordinator)
        dashboard_task = asyncio.create_task(dashboard.run())

    if args.scenario:
        mission_engine.load_all()
        scenario = mission_engine.get_scenario(args.scenario)
        result = await coordinator.execute_scenario(scenario)
        logger.info(
            "Scenario '%s': %.1f%% completion (%s)",
            result.scenario_name,
            result.completion_rate * 100,
            "PASS" if result.success else "FAIL",
        )
    else:
        logger.info("No scenario specified. Swarm is ready for commands.")
        alt = args.altitude or config.get("navigation", {}).get("default_altitude_m", 30.0)
        await coordinator.arm_all()
        await coordinator.takeoff_all(altitude=alt)
        logger.info("Swarm airborne. Press Ctrl+C to land and exit.")
        try:
            while True:
                await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            pass

    if dashboard_task:
        dashboard_task.cancel()

    await coordinator.land_all()
    await coordinator.shutdown()

    if sitl_launcher:
        await sitl_launcher.shutdown_all()

    logger.info("Swarm shutdown complete.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
