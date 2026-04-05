"""
Real-time telemetry dashboard using Rich TUI.

Displays per-drone status (position, battery, mode, mission progress)
and swarm-level aggregates (completion %, faults, separation matrix).
Refreshes at 2Hz.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any, Optional

from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

if TYPE_CHECKING:
    from src.core.drone_agent import DroneAgent
    from src.core.swarm_coordinator import SwarmCoordinator
    from src.core.telemetry import SwarmTelemetry
    from src.fault_injection.injector import FaultInjector


def _battery_color(pct: float) -> str:
    if pct > 50:
        return "green"
    if pct > 25:
        return "yellow"
    if pct > 10:
        return "red"
    return "bold red"


def _state_color(state: str) -> str:
    colors = {
        "IDLE": "dim",
        "ARMING": "yellow",
        "ARMED": "cyan",
        "TAKING_OFF": "blue",
        "NAVIGATING": "green",
        "HOVERING": "magenta",
        "LANDING": "yellow",
        "LANDED": "dim",
        "EMERGENCY": "bold red",
    }
    return colors.get(state, "white")


class TelemetryDashboard:
    """Rich TUI dashboard for real-time swarm monitoring."""

    def __init__(self, coordinator: SwarmCoordinator, refresh_rate: float = 2.0):
        self._coord = coordinator
        self._refresh_rate = refresh_rate
        self._console = Console()
        self._running = False
        self._start_time = time.time()
        self._fault_injector: Optional[FaultInjector] = None

    def set_fault_injector(self, injector: FaultInjector) -> None:
        self._fault_injector = injector

    def _build_drone_table(self) -> Table:
        table = Table(
            title="Drone Fleet Status",
            show_header=True,
            header_style="bold cyan",
            border_style="bright_blue",
            expand=True,
        )
        table.add_column("ID", style="bold", width=4, justify="right")
        table.add_column("State", width=12)
        table.add_column("Mode", width=10)
        table.add_column("Lat", width=12)
        table.add_column("Lon", width=12)
        table.add_column("Alt(m)", width=8, justify="right")
        table.add_column("Spd(m/s)", width=9, justify="right")
        table.add_column("Batt%", width=7, justify="right")
        table.add_column("GPS", width=5, justify="center")
        table.add_column("Mission", width=8, justify="right")
        table.add_column("Link", width=5, justify="center")

        agents = self._coord.agents
        for sid in sorted(agents.keys()):
            agent = agents[sid]
            t = agent.telemetry
            state_str = Text(agent.state.value, style=_state_color(agent.state.value))
            batt_str = Text(f"{t.battery_pct:.0f}%", style=_battery_color(t.battery_pct))
            gps_str = Text(
                f"{t.gps_satellites}",
                style="green" if t.gps_fix_type >= 3 else "red",
            )
            link = "dim"
            try:
                health = self._coord.bridge.get_health(sid)
                link = "green" if health.is_alive else "red"
            except KeyError:
                pass
            link_str = Text("OK" if link == "green" else "X", style=link)
            progress = f"{agent.mission_progress * 100:.0f}%"

            table.add_row(
                str(sid), state_str, t.flight_mode,
                f"{t.position.lat:.6f}", f"{t.position.lon:.6f}",
                f"{t.position.relative_alt:.1f}",
                f"{t.velocity.speed:.1f}",
                batt_str, gps_str, progress, link_str,
            )
        return table

    def _build_swarm_panel(self) -> Panel:
        snap = (
            self._coord.telemetry.compute_snapshot()
            if self._coord.telemetry else None
        )
        elapsed = time.time() - self._start_time

        lines = []
        if snap:
            lines.append(f"Agents: [bold]{snap.num_alive}[/]/{snap.num_agents} alive")
            lines.append(f"Armed: [bold]{snap.num_armed}[/] | Navigating: [bold]{snap.num_navigating}[/]")
            lines.append(f"Avg Battery: [bold]{snap.avg_battery_pct:.0f}%[/] | Min: [{_battery_color(snap.min_battery_pct)}]{snap.min_battery_pct:.0f}%[/]")
            lines.append(f"Min Separation: [bold]{snap.min_separation_m:.1f}m[/]")
            lines.append(f"Mission Completion: [bold]{snap.mission_completion_pct:.1f}%[/]")
        else:
            lines.append("[dim]Telemetry unavailable[/]")

        lines.append(f"Elapsed: [bold]{elapsed:.0f}s[/]")

        if self._fault_injector:
            fi_status = self._fault_injector.get_status()
            lines.append(f"Faults: [bold]{fi_status['active_faults']}[/] active | {fi_status['injected_count']} injected")

        content = "\n".join(lines)
        return Panel(content, title="Swarm Overview", border_style="green")

    def _build_layout(self) -> Layout:
        layout = Layout()
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="body"),
        )
        layout["body"].split_row(
            Layout(name="drones", ratio=3),
            Layout(name="overview", ratio=1),
        )

        header_text = Text(
            " DRONE SWARM COORDINATION SYSTEM ",
            style="bold white on blue", justify="center",
        )
        layout["header"].update(Panel(header_text, style="blue"))
        layout["drones"].update(self._build_drone_table())
        layout["overview"].update(self._build_swarm_panel())
        return layout

    async def run(self) -> None:
        self._running = True
        self._start_time = time.time()

        with Live(
            self._build_layout(),
            console=self._console,
            refresh_per_second=self._refresh_rate,
            screen=True,
        ) as live:
            while self._running:
                live.update(self._build_layout())
                await asyncio.sleep(1.0 / self._refresh_rate)

    def stop(self) -> None:
        self._running = False
