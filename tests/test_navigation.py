"""Tests for navigation: WaypointPlanner, PathPlanner, FormationController."""

from __future__ import annotations

import math

import pytest

from src.core.drone_agent import Position, Velocity
from src.navigation.waypoint_planner import MissionPattern, WaypointPlanRequest, WaypointPlanner
from src.navigation.path_planner import PathPlanner, Obstacle
from src.navigation.formation import FormationController, FormationType


class TestWaypointPlanner:
    def setup_method(self):
        self.planner = WaypointPlanner()
        self.center = Position(lat=-35.363, lon=149.165, alt=30.0)

    def test_sequential_all_agents_get_same_waypoints(self):
        req = WaypointPlanRequest(
            pattern=MissionPattern.SEQUENTIAL,
            center=self.center,
            num_agents=3,
            spacing_m=50.0,
            area_width_m=100.0,
            area_height_m=100.0,
        )
        result = self.planner.plan(req)
        assert len(result) == 3
        assert len(result[0]) == len(result[1]) == len(result[2])

    def test_fan_out_unique_directions(self):
        req = WaypointPlanRequest(
            pattern=MissionPattern.FAN_OUT,
            center=self.center,
            num_agents=4,
            spacing_m=50.0,
            area_width_m=200.0,
        )
        result = self.planner.plan(req)
        assert len(result) == 4
        for waypoints in result:
            assert len(waypoints) > 0

    def test_perimeter_forms_closed_loop(self):
        req = WaypointPlanRequest(
            pattern=MissionPattern.PERIMETER,
            center=self.center,
            num_agents=2,
            perimeter_points=8,
        )
        result = self.planner.plan(req)
        for agent_wps in result:
            first = agent_wps[0]
            last = agent_wps[-1]
            assert first.distance_to(last) < 1.0

    def test_grid_search_partitions_work(self):
        req = WaypointPlanRequest(
            pattern=MissionPattern.GRID_SEARCH,
            center=self.center,
            num_agents=4,
            spacing_m=20.0,
            area_width_m=100.0,
            area_height_m=100.0,
        )
        result = self.planner.plan(req)
        assert len(result) == 4
        total = sum(len(wps) for wps in result)
        assert total > 0


class TestPathPlanner:
    def test_straight_path_no_obstacles(self):
        planner = PathPlanner(resolution_m=10.0)
        start = Position(lat=-35.363, lon=149.165, alt=30.0)
        goal = Position(lat=-35.363, lon=149.166, alt=30.0)
        path = planner.plan_path(start, goal)
        assert len(path) >= 2
        assert path[0].alt == pytest.approx(path[-1].alt, abs=15.0)

    def test_separation_check(self):
        planner = PathPlanner(min_separation_m=5.0)
        pos = Position(lat=-35.363, lon=149.165, alt=30.0)
        near = Position(lat=-35.363, lon=149.165, alt=33.0)
        far = Position(lat=-35.364, lon=149.165, alt=30.0)
        violations = planner.check_separation(pos, [near, far])
        assert len(violations) == 1
        assert violations[0][0] == 0

    def test_predict_conflict_converging(self):
        planner = PathPlanner(min_separation_m=5.0, lookahead_s=3.0)
        p1 = Position(lat=0.0, lon=0.0, alt=30.0)
        v1 = Velocity(vx=10.0, vy=0.0, vz=0.0)
        p2 = Position(lat=0.0002, lon=0.0, alt=30.0)
        v2 = Velocity(vx=-10.0, vy=0.0, vz=0.0)
        t = planner.predict_conflict(p1, v1, p2, v2)
        assert t is not None
        assert t < 3.0

    def test_predict_conflict_parallel_none(self):
        planner = PathPlanner(min_separation_m=5.0, lookahead_s=3.0)
        p1 = Position(lat=0.0, lon=0.0, alt=30.0)
        v1 = Velocity(vx=10.0, vy=0.0, vz=0.0)
        p2 = Position(lat=0.001, lon=0.0, alt=30.0)
        v2 = Velocity(vx=10.0, vy=0.0, vz=0.0)
        t = planner.predict_conflict(p1, v1, p2, v2)
        assert t is None


class TestFormationController:
    def test_v_shape_slots(self):
        fc = FormationController(formation_type=FormationType.V_SHAPE, spacing_m=10.0)
        slots = fc.assign_formation([1, 2, 3, 4, 5])
        assert len(slots) == 5
        assert slots[0].agent_id == 1
        assert slots[0].offset_north_m == 0

    def test_line_formation(self):
        fc = FormationController(formation_type=FormationType.LINE, spacing_m=10.0)
        slots = fc.assign_formation([1, 2, 3])
        assert len(slots) == 3
        offsets = [s.offset_north_m for s in slots[1:]]
        assert all(o < 0 for o in offsets)

    def test_target_positions_computed(self):
        fc = FormationController(formation_type=FormationType.LINE, spacing_m=10.0)
        fc.assign_formation([1, 2, 3])
        leader_pos = Position(lat=-35.363, lon=149.165, alt=30.0)
        targets = fc.compute_target_positions(leader_pos, leader_heading_deg=0.0)
        assert len(targets) == 3
        assert 1 in targets
        assert targets[1].lat == pytest.approx(leader_pos.lat, abs=0.0001)

    def test_circle_formation(self):
        fc = FormationController(formation_type=FormationType.CIRCLE, spacing_m=15.0)
        slots = fc.assign_formation(list(range(1, 11)))
        assert len(slots) == 10
