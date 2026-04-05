"""
SITLLauncher: manages multiple ArduPilot SITL instances for swarm simulation.

Supports both native subprocess-based and Docker-based SITL launches,
with per-instance port allocation, process monitoring, and graceful shutdown.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class SITLInstance:
    instance_id: int
    system_id: int
    port: int
    process: Optional[subprocess.Popen] = None
    container_id: Optional[str] = None
    work_dir: str = ""
    started_at: float = 0.0
    healthy: bool = False


class SITLLauncher:
    """
    Launches and manages N ArduPilot SITL instances.

    Each instance runs sim_vehicle.py with a unique --sysid, --instance,
    and --use-dir, communicating on a dedicated UDP port.
    """

    def __init__(
        self,
        num_instances: int = 20,
        base_port: int = 14550,
        port_stride: int = 10,
        vehicle_type: str = "ArduCopter",
        home: str = "-35.363262,149.165237,584,0",
        speedup: int = 1,
        ardupilot_path: Optional[str] = None,
        use_docker: bool = False,
        docker_image: str = "orthuk/ardupilot-sitl",
        work_dir_prefix: str = "drone",
        startup_delay_s: float = 3.0,
    ):
        self.num_instances = num_instances
        self.base_port = base_port
        self.port_stride = port_stride
        self.vehicle_type = vehicle_type
        self.home = home
        self.speedup = speedup
        self.ardupilot_path = ardupilot_path or os.environ.get(
            "ARDUPILOT_HOME", "/opt/ardupilot"
        )
        self.use_docker = use_docker
        self.docker_image = docker_image
        self.work_dir_prefix = work_dir_prefix
        self.startup_delay = startup_delay_s

        self._instances: dict[int, SITLInstance] = {}
        self._base_work_dir = Path("sitl_workdirs")

    @property
    def instances(self) -> dict[int, SITLInstance]:
        return dict(self._instances)

    def _port_for(self, instance_id: int) -> int:
        return self.base_port + instance_id * self.port_stride

    async def launch_all(self) -> dict[int, bool]:
        self._base_work_dir.mkdir(parents=True, exist_ok=True)
        results: dict[int, bool] = {}

        for i in range(self.num_instances):
            try:
                instance = await self._launch_one(i)
                self._instances[instance.system_id] = instance
                results[instance.system_id] = True
                logger.info(
                    "SITL instance %d (sysid=%d) launched on port %d",
                    i, instance.system_id, instance.port,
                )
            except Exception:
                logger.exception("Failed to launch SITL instance %d", i)
                results[i + 1] = False

            if self.startup_delay > 0 and i < self.num_instances - 1:
                await asyncio.sleep(self.startup_delay)

        alive = sum(1 for v in results.values() if v)
        logger.info("SITL launch complete: %d/%d instances running", alive, self.num_instances)
        return results

    async def _launch_one(self, instance_id: int) -> SITLInstance:
        system_id = instance_id + 1
        port = self._port_for(instance_id)
        work_dir = self._base_work_dir / f"{self.work_dir_prefix}_{instance_id}"
        work_dir.mkdir(parents=True, exist_ok=True)

        if self.use_docker:
            return await self._launch_docker(instance_id, system_id, port, str(work_dir))
        return await self._launch_native(instance_id, system_id, port, str(work_dir))

    async def _launch_native(
        self, instance_id: int, system_id: int, port: int, work_dir: str
    ) -> SITLInstance:
        sim_vehicle = os.path.join(self.ardupilot_path, "Tools", "autotest", "sim_vehicle.py")
        cmd = [
            "python3", sim_vehicle,
            "-v", self.vehicle_type,
            "-I", str(instance_id),
            "--sysid", str(system_id),
            f"--out=udp:127.0.0.1:{port}",
            f"--use-dir={work_dir}",
            f"--speedup={self.speedup}",
            f"--custom-location={self.home}",
            "--no-mavproxy",
            "--daemon",
        ]
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            preexec_fn=os.setsid,
        )
        return SITLInstance(
            instance_id=instance_id,
            system_id=system_id,
            port=port,
            process=process,
            work_dir=work_dir,
            started_at=time.time(),
            healthy=True,
        )

    async def _launch_docker(
        self, instance_id: int, system_id: int, port: int, work_dir: str
    ) -> SITLInstance:
        container_name = f"sitl_{self.work_dir_prefix}_{instance_id}"
        cmd = [
            "docker", "run", "-d",
            "--name", container_name,
            "-p", f"{port}:{port}/udp",
            self.docker_image,
            "./Tools/autotest/sim_vehicle.py",
            "-v", self.vehicle_type,
            "-I", str(instance_id),
            "--sysid", str(system_id),
            f"--out=udp:host.docker.internal:{port}",
            f"--speedup={self.speedup}",
            "--no-mavproxy",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        container_id = result.stdout.strip()[:12]
        return SITLInstance(
            instance_id=instance_id,
            system_id=system_id,
            port=port,
            container_id=container_id,
            work_dir=work_dir,
            started_at=time.time(),
            healthy=True,
        )

    async def shutdown_all(self) -> None:
        logger.info("Shutting down %d SITL instances...", len(self._instances))
        for inst in self._instances.values():
            try:
                if inst.process and inst.process.poll() is None:
                    os.killpg(os.getpgid(inst.process.pid), signal.SIGTERM)
                    inst.process.wait(timeout=10)
                elif inst.container_id:
                    subprocess.run(
                        ["docker", "rm", "-f", inst.container_id],
                        capture_output=True, check=False,
                    )
                inst.healthy = False
            except Exception:
                logger.exception(
                    "Error shutting down instance %d", inst.instance_id
                )
        self._instances.clear()
        logger.info("All SITL instances shut down")

    def check_health(self) -> dict[int, bool]:
        health: dict[int, bool] = {}
        for sid, inst in self._instances.items():
            if inst.process:
                alive = inst.process.poll() is None
                inst.healthy = alive
                health[sid] = alive
            elif inst.container_id:
                result = subprocess.run(
                    ["docker", "inspect", "-f", "{{.State.Running}}", inst.container_id],
                    capture_output=True, text=True, check=False,
                )
                alive = result.stdout.strip() == "true"
                inst.healthy = alive
                health[sid] = alive
            else:
                health[sid] = False
        return health

    async def restart_instance(self, system_id: int) -> bool:
        inst = self._instances.get(system_id)
        if inst is None:
            return False
        if inst.process and inst.process.poll() is None:
            os.killpg(os.getpgid(inst.process.pid), signal.SIGTERM)
            inst.process.wait(timeout=5)
        try:
            new_inst = await self._launch_one(inst.instance_id)
            self._instances[system_id] = new_inst
            return True
        except Exception:
            logger.exception("Failed to restart instance %d", system_id)
            return False
