# Autonomous Drone Swarm Coordination System

Distributed coordination system for 20+ concurrent drone agents with autonomous waypoint navigation, real-time telemetry via MAVLink, PyTorch MAPPO policy learning, and configurable fault injection across 15+ simulated scenarios.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Orchestration Layer                          │
│  ┌──────────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │ SwarmCoordinator │  │ MissionEngine│  │  FaultInjector   │  │
│  └────────┬─────────┘  └──────┬───────┘  └────────┬─────────┘  │
├───────────┼──────────────────┼──────────────────┼──────────────┤
│           │      Agent Layer (x20+)             │              │
│  ┌────────▼─────────┐  ┌──────▼───────┐  ┌─────▼──────────┐   │
│  │   DroneAgent     │  │  Navigation  │  │ PolicyInference│   │
│  │  (state machine) │  │  Controller  │  │   (MAPPO)      │   │
│  └────────┬─────────┘  └──────────────┘  └────────────────┘   │
├───────────┼────────────────────────────────────────────────────┤
│           │         Communication Layer                        │
│  ┌────────▼─────────┐  ┌──────────────┐  ┌────────────────┐   │
│  │  MAVLinkBridge   │  │  ROS2Bridge  │  │   Telemetry    │   │
│  │  (pymavlink)     │  │  (optional)  │  │  Aggregator    │   │
│  └────────┬─────────┘  └──────────────┘  └────────────────┘   │
├───────────┼────────────────────────────────────────────────────┤
│           │          SITL Simulation Layer                      │
│  ┌────────▼─────────┐  ┌──────────────┐  ┌────────────────┐   │
│  │  SITLLauncher    │  │ TestHarness  │  │ ScenarioRunner │   │
│  │  (20 instances)  │  │  (metrics)   │  │  (15+ YAML)    │   │
│  └──────────────────┘  └──────────────┘  └────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

## Quick Start

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Train a Policy (no SITL required)

```bash
python -m scripts.train_policy --episodes 500 --device cpu
```

### Run a Scenario (with SITL)

```bash
# Start 20 SITL instances, run area_search scenario
python -m scripts.run_swarm --scenario area_search

# Without SITL (coordinator only, for development)
python -m scripts.run_scenario --scenario area_search --no-sitl
```

### Run All Benchmarks

```bash
python -m scripts.benchmark --no-sitl --report-dir reports
```

### Docker-based SITL

```bash
docker-compose up -d          # Launch 20 SITL instances
python -m scripts.run_swarm --no-sitl --scenario perimeter_patrol
docker-compose down
```

## Project Structure

```
├── config/
│   ├── swarm_config.yaml           # Global configuration
│   ├── scenarios/                  # 15 mission scenario definitions
│   └── fault_profiles/             # Fault injection profiles
├── src/
│   ├── core/                       # DroneAgent, SwarmCoordinator, MissionEngine
│   ├── comms/                      # MAVLinkBridge, ROS2Bridge
│   ├── navigation/                 # WaypointPlanner, PathPlanner, FormationController
│   ├── policy/                     # PolicyNetwork, ValueNetwork, MAPPOTrainer
│   ├── safety/                     # GeofenceEnforcer, CollisionAvoidance, Emergency
│   └── fault_injection/            # FaultModels, FaultInjector
├── ros2_ws/                        # ROS2 package (SwarmNode, DroneNode, etc.)
├── sitl/                           # SITLLauncher, TestHarness, ScenarioRunner
├── dashboard/                      # Rich TUI telemetry dashboard
├── scripts/                        # Entry points
├── tests/                          # Unit + integration tests
├── Dockerfile.sitl                 # ArduPilot SITL container
└── docker-compose.yml              # 20-instance SITL orchestration
```

## Key Components

### MAVLink Communication (`src/comms/mavlink_bridge.py`)

Async connection pool managing 20+ `pymavlink` UDP connections. Each drone gets a dedicated `MAVLinkConnection` with heartbeat monitoring, message queuing, and fault-injection hooks.

### Drone Agent (`src/core/drone_agent.py`)

Finite state machine: `IDLE -> ARMING -> ARMED -> TAKING_OFF -> NAVIGATING -> HOVERING -> LANDING -> LANDED -> EMERGENCY`. High-level methods (`arm()`, `takeoff()`, `goto_waypoint()`, `land()`, `emergency_rtl()`) wrap MAVLink commands.

### MAPPO Policy (`src/policy/`)

Multi-Agent PPO with Centralized Training, Decentralized Execution (CTDE). PolicyNetwork outputs Gaussian velocity commands; ValueNetwork uses global state. Includes `SimpleSwarmEnv` for training without SITL.

### Fault Injection (`src/fault_injection/`)

Five fault models (comms, motor, GPS, battery, sensor) loaded from YAML profiles. Supports timed, stochastic, and cascading injection patterns.

### Safety Systems (`src/safety/`)

- **Geofence**: cylinder/polygon boundary enforcement with automatic RTL
- **Collision Avoidance**: potential-field repulsion with configurable radius
- **Emergency Protocol**: severity-based escalation (hover -> RTL -> land -> kill)

### SITL Test Harness (`sitl/`)

Validates: actuator response (<100ms), comms latency (<50ms), emergency protocol (<2s), mission completion (>91%). Generates HTML/JSON reports per scenario.

## Scenarios (15)

| # | Scenario | Description | Min Completion |
|---|----------|-------------|----------------|
| 1 | area_search | Grid coverage of 400m x 400m | 91% |
| 2 | perimeter_patrol | Continuous boundary patrol | 95% |
| 3 | delivery_multi | Multi-point delivery routes | 90% |
| 4 | formation_transit | V-formation long-range transit | 91% |
| 5 | leader_loss | Leader fails mid-formation | 85% |
| 6 | comms_degraded | 50% packet loss | 85% |
| 7 | gps_denial_zone | GPS blackout on 5 drones | 80% |
| 8 | motor_failure_single | Motor failure on 1 drone | 90% |
| 9 | battery_critical | Accelerated drain on 3 drones | 85% |
| 10 | mass_rtl | Emergency swarm recall | 50% |
| 11 | dynamic_retasking | Mid-mission waypoint changes | 88% |
| 12 | obstacle_field | Navigate no-fly zones | 90% |
| 13 | cascading_failure | GPS + comms + motor faults | 75% |
| 14 | high_wind | 15 m/s sustained wind | 85% |
| 15 | contested_airspace | GPS spoofing + sensor faults | 75% |

## Testing

```bash
pytest tests/ -v --tb=short
```

## Configuration

Edit `config/swarm_config.yaml` to adjust:
- Agent count, coordination rate, telemetry rate
- MAVLink port allocation and timeouts
- Navigation parameters (altitude, separation, speed)
- Policy hyperparameters (learning rate, clip epsilon, GAE lambda)
- Safety thresholds (geofence, battery, collision)
- SITL vehicle type, home location, speedup

## Technology Stack

- **Python 3.10+** with asyncio for concurrent agent management
- **pymavlink** for MAVLink protocol communication
- **PyTorch** for MAPPO policy and value networks
- **ArduPilot SITL** for multi-vehicle simulation
- **ROS2** (optional) for inter-process communication and tooling
- **Rich** for terminal UI dashboard
- **Docker** for containerized SITL instances
