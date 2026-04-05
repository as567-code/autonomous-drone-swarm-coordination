#!/usr/bin/env python3
"""
Execute a single scenario and produce a test report.

Usage:
    python -m scripts.run_scenario --scenario area_search
    python -m scripts.run_scenario --scenario cascading_failure --no-sitl
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run a single scenario")
    p.add_argument("--scenario", required=True, help="Scenario name")
    p.add_argument("--config", default="config/swarm_config.yaml")
    p.add_argument("--no-sitl", action="store_true")
    p.add_argument("--report-dir", default="reports")
    return p.parse_args()


async def main() -> None:
    args = parse_args()

    config_path = Path(args.config)
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
    else:
        config = {}

    from sitl.scenario_runner import ScenarioRunner

    runner = ScenarioRunner(
        config=config,
        scenarios_dir="config/scenarios",
        report_dir=args.report_dir,
    )

    result = await runner.run_scenario(
        args.scenario, use_sitl=not args.no_sitl
    )

    if result.error:
        logger.error("Scenario failed: %s", result.error)
    elif result.harness_report:
        r = result.harness_report
        status = "PASS" if r.overall_pass else "FAIL"
        logger.info("=" * 50)
        logger.info("Scenario: %s", result.scenario_name)
        logger.info("Result: %s", status)
        logger.info("Completion: %.1f%%", r.mission_completion_rate * 100)
        logger.info("Duration: %.1fs", r.duration_s)
        logger.info("Tests: %d/%d passed", r.pass_count, len(r.test_results))
        for tr in r.test_results:
            mark = "PASS" if tr.passed else "FAIL"
            logger.info("  %s: %.4f %s (target: %.4f) [%s]",
                       tr.metric_name, tr.measured, tr.unit, tr.target, mark)
        logger.info("=" * 50)


if __name__ == "__main__":
    asyncio.run(main())
