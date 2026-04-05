"""
SITLTestHarness: end-to-end test orchestrator that launches SITL instances,
runs scenarios, validates metrics, and generates reports.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class MetricThreshold:
    name: str
    target: float
    comparison: str = "gte"
    unit: str = ""


@dataclass
class TestResult:
    metric_name: str
    measured: float
    target: float
    passed: bool
    unit: str = ""


@dataclass
class HarnessReport:
    scenario_name: str
    timestamp: float = field(default_factory=time.time)
    duration_s: float = 0.0
    test_results: list[TestResult] = field(default_factory=list)
    overall_pass: bool = False
    mission_completion_rate: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def pass_count(self) -> int:
        return sum(1 for r in self.test_results if r.passed)

    @property
    def fail_count(self) -> int:
        return sum(1 for r in self.test_results if not r.passed)


DEFAULT_THRESHOLDS = [
    MetricThreshold("mission_completion_rate", 0.91, "gte", "%"),
    MetricThreshold("actuator_response_ms", 100.0, "lte", "ms"),
    MetricThreshold("comms_round_trip_ms", 50.0, "lte", "ms"),
    MetricThreshold("emergency_protocol_s", 2.0, "lte", "s"),
    MetricThreshold("min_separation_m", 5.0, "gte", "m"),
    MetricThreshold("battery_at_landing_pct", 10.0, "gte", "%"),
]


class SITLTestHarness:
    """
    Validates scenario results against configurable metric thresholds
    and generates HTML/JSON reports.
    """

    def __init__(
        self,
        thresholds: list[MetricThreshold] | None = None,
        report_dir: str | Path = "reports",
        seed: int = 42,
    ):
        self.thresholds = thresholds or list(DEFAULT_THRESHOLDS)
        self.report_dir = Path(report_dir)
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self.seed = seed
        self._reports: list[HarnessReport] = []

    def validate_scenario(
        self,
        scenario_name: str,
        metrics: dict[str, float],
        duration_s: float = 0.0,
    ) -> HarnessReport:
        """
        Check measured metrics against thresholds and produce a report.
        """
        results: list[TestResult] = []
        for threshold in self.thresholds:
            measured = metrics.get(threshold.name, 0.0)
            passed = self._check_threshold(measured, threshold.target, threshold.comparison)
            results.append(TestResult(
                metric_name=threshold.name,
                measured=measured,
                target=threshold.target,
                passed=passed,
                unit=threshold.unit,
            ))

        overall = all(r.passed for r in results)
        report = HarnessReport(
            scenario_name=scenario_name,
            duration_s=duration_s,
            test_results=results,
            overall_pass=overall,
            mission_completion_rate=metrics.get("mission_completion_rate", 0.0),
            details=metrics,
        )
        self._reports.append(report)
        return report

    @staticmethod
    def _check_threshold(measured: float, target: float, comparison: str) -> bool:
        if comparison == "gte":
            return measured >= target
        elif comparison == "lte":
            return measured <= target
        elif comparison == "eq":
            return abs(measured - target) < 1e-6
        return False

    def generate_json_report(self, report: HarnessReport) -> Path:
        path = self.report_dir / f"{report.scenario_name}_{int(report.timestamp)}.json"
        data = {
            "scenario": report.scenario_name,
            "timestamp": report.timestamp,
            "duration_s": report.duration_s,
            "overall_pass": report.overall_pass,
            "mission_completion_rate": report.mission_completion_rate,
            "results": [
                {
                    "metric": r.metric_name,
                    "measured": r.measured,
                    "target": r.target,
                    "unit": r.unit,
                    "passed": r.passed,
                }
                for r in report.test_results
            ],
            "details": report.details,
        }
        path.write_text(json.dumps(data, indent=2))
        return path

    def generate_html_report(self, report: HarnessReport) -> Path:
        path = self.report_dir / f"{report.scenario_name}_{int(report.timestamp)}.html"
        status = "PASS" if report.overall_pass else "FAIL"
        status_color = "#2ecc71" if report.overall_pass else "#e74c3c"

        rows = ""
        for r in report.test_results:
            color = "#2ecc71" if r.passed else "#e74c3c"
            rows += f"""<tr>
                <td>{r.metric_name}</td>
                <td>{r.measured:.4f} {r.unit}</td>
                <td>{r.target:.4f} {r.unit}</td>
                <td style="color:{color};font-weight:bold">{"PASS" if r.passed else "FAIL"}</td>
            </tr>"""

        html = f"""<!DOCTYPE html>
<html><head><title>SITL Test Report: {report.scenario_name}</title>
<style>
body {{ font-family: system-ui, sans-serif; max-width: 900px; margin: 40px auto; padding: 20px; }}
h1 {{ border-bottom: 2px solid {status_color}; padding-bottom: 10px; }}
table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
th, td {{ padding: 10px; text-align: left; border-bottom: 1px solid #ddd; }}
th {{ background: #f5f5f5; }}
.status {{ font-size: 1.4em; color: {status_color}; font-weight: bold; }}
.meta {{ color: #666; font-size: 0.9em; }}
</style></head>
<body>
<h1>SITL Test Report: {report.scenario_name}</h1>
<p class="status">Overall: {status}</p>
<p class="meta">Duration: {report.duration_s:.1f}s | Completion: {report.mission_completion_rate*100:.1f}%
 | Seed: {self.seed} | {report.pass_count}/{len(report.test_results)} passed</p>
<table><tr><th>Metric</th><th>Measured</th><th>Target</th><th>Result</th></tr>
{rows}
</table></body></html>"""
        path.write_text(html)
        return path

    def generate_aggregate_report(self) -> Path:
        path = self.report_dir / f"aggregate_{int(time.time())}.html"
        total = len(self._reports)
        passed = sum(1 for r in self._reports if r.overall_pass)
        avg_completion = (
            sum(r.mission_completion_rate for r in self._reports) / total
            if total > 0 else 0
        )

        rows = ""
        for r in self._reports:
            color = "#2ecc71" if r.overall_pass else "#e74c3c"
            rows += f"""<tr>
                <td>{r.scenario_name}</td>
                <td>{r.mission_completion_rate*100:.1f}%</td>
                <td>{r.duration_s:.1f}s</td>
                <td>{r.pass_count}/{len(r.test_results)}</td>
                <td style="color:{color};font-weight:bold">{"PASS" if r.overall_pass else "FAIL"}</td>
            </tr>"""

        html = f"""<!DOCTYPE html>
<html><head><title>Aggregate Test Report</title>
<style>
body {{ font-family: system-ui, sans-serif; max-width: 900px; margin: 40px auto; padding: 20px; }}
table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
th, td {{ padding: 10px; text-align: left; border-bottom: 1px solid #ddd; }}
th {{ background: #f5f5f5; }}
.summary {{ font-size: 1.2em; margin: 20px 0; }}
</style></head>
<body>
<h1>Aggregate SITL Test Report</h1>
<p class="summary">{passed}/{total} scenarios passed | Avg completion: {avg_completion*100:.1f}%</p>
<table><tr><th>Scenario</th><th>Completion</th><th>Duration</th><th>Tests</th><th>Result</th></tr>
{rows}
</table></body></html>"""
        path.write_text(html)
        return path
