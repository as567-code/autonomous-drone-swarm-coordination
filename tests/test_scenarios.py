"""Tests for scenario loading and mission engine."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.core.drone_agent import Position
from src.core.mission_engine import MissionEngine, MissionPlan, MissionWaypoint


class TestMissionEngine:
    def test_load_all_scenarios(self):
        engine = MissionEngine("config/scenarios")
        scenarios = engine.load_all()
        assert len(scenarios) >= 15

    def test_get_scenario_by_name(self):
        engine = MissionEngine("config/scenarios")
        engine.load_all()
        scenario = engine.get_scenario("area_search")
        assert scenario.name == "area_search"
        assert scenario.num_agents == 20
        assert len(scenario.mission.global_waypoints) > 0

    def test_get_missing_scenario_raises(self):
        engine = MissionEngine("config/scenarios")
        engine.load_all()
        with pytest.raises(KeyError):
            engine.get_scenario("nonexistent_scenario")

    def test_list_scenarios(self):
        engine = MissionEngine("config/scenarios")
        engine.load_all()
        names = engine.list_scenarios()
        assert "area_search" in names
        assert "cascading_failure" in names

    def test_distribute_waypoints_all(self):
        engine = MissionEngine("config/scenarios")
        plan = MissionPlan(
            name="test",
            global_waypoints=[
                MissionWaypoint(position=Position(0, 0, 30)),
                MissionWaypoint(position=Position(1, 1, 30)),
            ],
            success_criteria={"distribution": "all"},
        )
        result = engine.distribute_waypoints(plan, [1, 2, 3])
        assert len(result) == 3
        assert all(len(wps) == 2 for wps in result.values())

    def test_distribute_waypoints_partition(self):
        engine = MissionEngine("config/scenarios")
        plan = MissionPlan(
            name="test",
            global_waypoints=[
                MissionWaypoint(position=Position(i, i, 30))
                for i in range(6)
            ],
            success_criteria={"distribution": "partition"},
        )
        result = engine.distribute_waypoints(plan, [1, 2, 3])
        assert len(result) == 3
        total = sum(len(wps) for wps in result.values())
        assert total == 6


class TestScenarioYAMLValidity:
    """Verify all scenario YAML files are well-formed."""

    def test_all_yamls_parse(self):
        scenarios_dir = Path("config/scenarios")
        for path in scenarios_dir.glob("*.yaml"):
            with open(path) as f:
                data = yaml.safe_load(f)
            assert "name" in data, f"Missing 'name' in {path}"
            assert "mission" in data, f"Missing 'mission' in {path}"
            assert "success_criteria" in data, f"Missing 'success_criteria' in {path}"

    def test_all_have_waypoints(self):
        scenarios_dir = Path("config/scenarios")
        for path in scenarios_dir.glob("*.yaml"):
            with open(path) as f:
                data = yaml.safe_load(f)
            waypoints = data.get("mission", {}).get("waypoints", [])
            assert len(waypoints) > 0, f"No waypoints in {path}"

    def test_all_have_completion_criteria(self):
        scenarios_dir = Path("config/scenarios")
        for path in scenarios_dir.glob("*.yaml"):
            with open(path) as f:
                data = yaml.safe_load(f)
            criteria = data.get("success_criteria", {})
            assert "min_completion_rate" in criteria, f"Missing min_completion_rate in {path}"
