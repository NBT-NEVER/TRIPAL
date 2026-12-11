# _*_coding:UTF-8_*_
"""
开发者: NBT
开发时间: 2026-11-11
文件名: test_map_integrity.py
功能说明: 回归验证地图阻断真值、人员任务覆盖与平滑航迹
版本号：2.0
"""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from config import CITY_TRAINING_COUNT, build_config
from src.models import Point, RoadEdge
from src.planning import AirPathPlanner, RoadNetwork, point_to_segment_distance
from src.problem_model import segment_coverage_tasks
from src.scenario import load_scenario
from src.scenario_factory import _distance_to_segment, _ensure_map_tasks, city_training_paths, scenario_paths, test_scenario_paths as load_test_paths
from src.simulation import SearchRescueSimulation
from src.visualization import save_map_only, save_scenario_overview


class MapIntegrityTests(unittest.TestCase):
    """验证环境真值一致，规划只使用已发现且共享的阻断集合。"""

    def test_new_city_maps_are_distinct_and_have_terrain(self):
        paths = load_test_paths()
        self.assertEqual(len(paths), 20)
        self.assertEqual(len({p.name for p in paths}), 20)
        self.assertFalse({p.name for p in paths} & {p.name for p in city_training_paths()})
        for path in paths:
            scenario = load_scenario(path, 500.0)
            self.assertTrue((path.parent / scenario.terrain_file).is_file(), path)

    def test_road_grade_changes_sign_in_reverse(self):
        points = {"A": Point(0, 0), "B": Point(1, 0)}
        edge = RoadEdge("A", "B", 1.0, slope_percent=3.0, local_slope_percent=(-2.0, 8.0))
        road = RoadNetwork(points, [edge])
        forward = road.edge_profile("A", "B")
        reverse = road.edge_profile("B", "A")
        self.assertEqual(forward["slope_percent"], 3.0)
        self.assertEqual(reverse["slope_percent"], -3.0)
        self.assertEqual(reverse["min_slope_percent"], -8.0)
        self.assertEqual(reverse["max_slope_percent"], 2.0)
        self.assertEqual(forward["route_cost"], reverse["route_cost"])

    def test_city_training_maps_retain_map_and_detection_interfaces(self):
        paths = city_training_paths()
        self.assertEqual(len(paths), CITY_TRAINING_COUNT)
        originals = scenario_paths()
        self.assertEqual(len(originals), 10)
        self.assertFalse(set(paths) & set(originals))
        templates = {path.name for path in originals}
        seeds = set()
        for path in paths:
            with self.subTest(map=path.name):
                raw = json.loads(path.read_text(encoding="utf-8"))
                provenance = raw["source"]
                self.assertIn(provenance["baseline_file"], templates)
                self.assertNotIn(provenance["scenario_seed"], seeds)
                seeds.add(provenance["scenario_seed"])
                scenario = load_scenario(path, 500.0)
                self.assertEqual(len(scenario.victims), 12)
                self.assertEqual([len(scenario.uavs), len(scenario.ugvs)], [4, 2])
                road = RoadNetwork(scenario.nodes, scenario.edges)
                for edge in scenario.blocked_edges:
                    road.discover_blocked(edge)
                self.assertTrue(all(road.shortest_path(*edge) for edge in scenario.blocked_edges))
                with np.load(path.parent / scenario.terrain_file) as terrain:
                    x, y, height = terrain["x_km"], terrain["y_km"], terrain["elevation_m"]
                    self.assertEqual(height.shape, (len(y), len(x)))
                    self.assertTrue(np.isfinite(height).all())
                    self.assertTrue(np.allclose(np.diff(x), .025, atol=5e-6))
                    self.assertTrue(np.allclose(np.diff(y), .025, atol=5e-6))
                config = build_config()
                planner = AirPathPlanner(scenario.no_fly_zones, config.no_fly_clearance_km)
                cells = segment_coverage_tasks(scenario.cells, config.coverage_segment_max_km)
                missions = [cell.inspection_path() for cell in cells if cell.is_coverage or cell.is_point_search]
                for position in scenario.victims.values():
                    self.assertTrue(any(min((point_to_segment_distance(position, a, b)
                                             for a, b in zip(points, points[1:])),
                                            default=position.distance_to(points[0]))
                                         <= config.victim_detection_radius_km for points in missions))
                for points in missions:
                    plan = planner.plan_flight(scenario.uavs[0].position, points, points[-1], land=False)
                    self.assertTrue(all(planner._segment_clear(a, b) for a, b in zip(plan.full_path, plan.full_path[1:])))

    def test_fixed_blockages_and_routes_for_all_maps(self):
        """固定真值不依赖种子，初始严格未知，发现后道路规划避开已知断路。"""
        for path in scenario_paths():
            raw = json.loads(path.read_text(encoding="utf-8"))
            scenario = load_scenario(path, 500.0)
            declared = {tuple(edge) for edge in raw["blocked_edges"]}
            self.assertEqual(declared, scenario.blocked_edges)
            road = RoadNetwork(scenario.nodes, scenario.edges)
            self.assertEqual(set(), road.known_blocked)
            self.assertFalse(any(edge.blocked for edge in road.edges.values()))
            simulation = object.__new__(SearchRescueSimulation)
            simulation.scenario = scenario
            for seed in (1, 20260818, 20260819):
                simulation.config = build_config(random_seed=seed)
                self.assertEqual(simulation._load_blocked_edges(), declared)
            for edge in declared:
                road.discover_blocked(edge)
            self.assertEqual(declared, road.known_blocked)
            for first, second in declared:
                route = road.shortest_path(first, second)
                self.assertGreater(len(route), 2, path.name)
                self.assertFalse({tuple(sorted(pair)) for pair in zip(route[:-1], route[1:])} & declared)

    def test_conflicting_map_truth_is_rejected(self):
        """禁止加载器或数据整理程序静默修正冲突断路。"""
        raw = json.loads(scenario_paths()[0].read_text(encoding="utf-8"))
        raw["blocked_edges"] = []
        with self.assertRaises(ValueError):
            _ensure_map_tasks(raw)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "conflict.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_scenario(path, 500.0)

    def test_victims_have_effective_tasks_and_flight_is_clear(self):
        """人员有可检测任务，平滑后实际航迹逐段不穿禁飞区。"""
        for path in scenario_paths():
            scenario = load_scenario(path, 500.0)
            planner = AirPathPlanner(scenario.no_fly_zones, build_config().no_fly_clearance_km)
            mission_paths = []
            for cell in scenario.cells:
                mission = planner.plan_flight(scenario.uavs[0].position, cell.inspection_path(), scenario.uavs[0].position).mission_path
                self.assertTrue(all(planner._segment_clear(a, b) for a, b in zip(mission[:-1], mission[1:])), (path.name, cell.cell_id))
                if cell.is_coverage or cell.is_point_search:
                    mission_paths.append(mission)
                if cell.is_coverage:
                    points = cell.inspection_path()
                    turns = []
                    for a, b, c in zip(points[:-2], points[1:-1], points[2:]):
                        u, v = (b.x-a.x, b.y-a.y), (c.x-b.x, c.y-b.y)
                        divisor = math.hypot(*u) * math.hypot(*v)
                        if divisor > 1e-12:
                            turns.append(math.degrees(math.acos(max(-1., min(1., (u[0]*v[0]+u[1]*v[1])/divisor)))))
                    self.assertLessEqual(max(turns, default=0), 15.0001)
            for victim in scenario.victims.values():
                distances = [min((_distance_to_segment(victim, a, b) for a, b in zip(mission[:-1], mission[1:])), default=victim.distance_to(mission[0])) for mission in mission_paths]
                self.assertLessEqual(min(distances), build_config().victim_detection_radius_km, path.name)

    def test_map_legends_are_outside_and_truth_cannot_be_overridden(self):
        """两类地图的图例与地图轴不相交，断路不可由调用者替换。"""
        scenario = load_scenario(scenario_paths()[0], 500.0)
        def inspect(figure, output):
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            axis = figure.axes[0]
            self.assertFalse(axis.get_window_extent(renderer).overlaps(axis.get_legend().get_window_extent(renderer)))
            markers = [collection for collection in axis.collections if len(collection.get_offsets()) == 1 and len(collection.get_paths()) == 1]
            self.assertGreaterEqual(len(markers), len(scenario.blocked_edges))
        with TemporaryDirectory() as folder, patch("src.visualization._save_figure_safely", side_effect=inspect):
            for function in (save_map_only, save_scenario_overview):
                function(scenario, Path(folder) / "map.png")
                with self.assertRaises(ValueError):
                    function(scenario, Path(folder) / "wrong.png", blocked_edges=set())


if __name__ == "__main__":
    unittest.main()
