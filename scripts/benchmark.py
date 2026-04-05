#!/usr/bin/env python3
"""
Run all scenarios and generate an aggregate benchmark report.

Usage:
    python -m scripts.benchmark --config config/swarm_config.yaml
    python -m scripts.benchmark --no-sitl --report-dir reports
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
    p = argparse.ArgumentParser(description="Benchmark all scenarios")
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

    results = await runner.run_all(use_sitl=not args.no_sitl)

    logger.info("=" * 60)
    logger.info("BENCHMARK SUMMARY")
    logger.info("=" * 60)

    total = len(results)
    passed = 0
    failed = 0
    errors = 0

    for r in results:
        if r.error:
            errors += 1
            logger.info("  %-30s ERROR: %s", r.scenario_name, r.error)
        elif r.harness_report:
            if r.harness_report.overall_pass:
                passed += 1
                logger.info(
                    "  %-30s PASS  (%.0f%% completion, %.1fs)",
                    r.scenario_name,
                    r.harness_report.mission_completion_rate * 100,
                    r.duration_s,
                )
            else:
                failed += 1
                logger.info(
                    "  %-30s FAIL  (%.0f%% completion, %.1fs)",
                    r.scenario_name,
                    r.harness_report.mission_completion_rate * 100,
                    r.duration_s,
                )

    logger.info("-" * 60)
    logger.info(
        "Total: %d | Passed: %d | Failed: %d | Errors: %d",
        total, passed, failed, errors,
    )
    logger.info("Reports written to: %s", args.report_dir)
    logger.info("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
