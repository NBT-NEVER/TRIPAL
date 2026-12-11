# _*_coding:UTF-8_*_
"""
开发者: NBT
开发时间: 2026-11-12
文件名: test_output_management.py
功能说明: 验证批量仿真旧产物清理范围和路径边界
版本号：2.0
"""

from __future__ import annotations

import tempfile
import unittest
import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from src import benchmark
from config import EXECUTION_PROTOCOL, build_config
from src.visualization import _energy_at_time, _motion_intervals, _ugv_energy_histories, _visible_trajectory_at_time
from src.visualization import _save_path_comparison, _save_ugv_paths, _configure_fonts
from src.models import Point, RoadEdge, UGVState


class OutputManagementTests(unittest.TestCase):
    """功能：验证批量输出清理只作用于配置指定的 out 子路径。
    参数：由 unittest 框架构造。
    返回：测试用例对象。
    调用位置：python -m unittest。
    """

    def test_resume_reuses_saved_simulation_and_rejects_different_config(self):
        """功能：断点续跑复用已落盘仿真，配置变化时拒绝混合批次。
        参数：无。
        返回：验证不重复执行及配置校验。
        调用位置：批量输出回归测试。
        """
        config = build_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "03_example.json"
            result = {"simulation_config": asdict(config), "blocked_edges": [], "execution_protocol": EXECUTION_PROTOCOL}
            path.write_text(json.dumps(result), encoding="utf-8")
            with (
                patch.object(benchmark, "BATCH_SCENARIO_RESULT_DIR", root),
                patch.object(benchmark, "BATCH_MAP_VIZ_DIR", root),
                patch.object(benchmark, "SearchRescueSimulation") as simulation,
                patch.object(benchmark, "ScenarioProvider"),
                patch.object(benchmark, "segment_coverage_tasks"),
                patch.object(benchmark, "save_test_visualizations") as plots,
                patch.object(benchmark, "save_map_only"),
                patch.object(benchmark, "_result_row", return_value={}),
            ):
                benchmark._run_benchmark_scenario(config, path, 3, False, False, resume=True)
                simulation.assert_not_called()
                plots.assert_called_once()
                with self.assertRaises(ValueError):
                    benchmark._run_benchmark_scenario(build_config(confidence=.99), path, 3, False, False, resume=True)

    def test_path_chart_uses_current_fleet_and_road_arc_length(self):
        """功能：路径图只展示两车四机，车辆采用实际道路弧长。
        参数：无。
        返回：验证坐标标签和绘图数据。
        调用位置：结果可视化回归测试。
        """
        scenario = SimpleNamespace(nodes={"A": Point(0, 0), "B": Point(1, 0)}, edges=[RoadEdge("A", "B", 3)], ugvs=[UGVState("UGV-1", "A"), UGVState("UGV-2", "B")])
        result = {"ugv_routes": {"UGV-1": ["A", "B"], "UGV-2": ["B", "A"]}, "uav_paths": {f"UAV-{i}": [[0, 0], [1, 0]] for i in range(1, 5)}}
        _configure_fonts()
        with patch("src.visualization._save_figure_safely") as save:
            _save_path_comparison(scenario, result, Path("unused.png"))
        axis = save.call_args.args[0].axes[0]
        self.assertEqual([label.get_text() for label in axis.get_xticklabels()], ["UGV-1", "UGV-2", "UAV-1", "UAV-2", "UAV-3", "UAV-4"])
        self.assertEqual([bar.get_height() for bar in axis.patches], [3, 3, 1, 1, 1, 1])

    def test_path_rendering_uses_saved_routes_after_resume(self):
        """功能：从JSON补图时读取真实行驶路径，避免误用重载场景的初始路线。
        参数：无。
        返回：验证车辆轨迹终点。
        调用位置：断点绘图回归测试。
        """
        scenario = SimpleNamespace(nodes={"A": Point(0, 0), "B": Point(1, 0)}, edges=[RoadEdge("A", "B", 3)], ugvs=[UGVState("UGV-1", "A")])
        result = {"ugv_routes": {"UGV-1": ["A", "B"]}, "hidden_obstacles": []}
        with (
            patch("src.visualization._draw_static_scene"),
            patch("src.visualization._add_scene_legend"),
            patch("src.visualization._save_figure_safely") as save,
        ):
            _save_ugv_paths(scenario, result, Path("unused.png"))
        self.assertEqual(list(save.call_args.args[0].axes[0].lines[0].get_xdata()), [0, 1])

    def test_cleanup_removes_only_configured_outputs(self) -> None:
        """功能：验证旧文件和可再生目录被删除，报告文件保持不变。
        参数：无。
        返回：无。
        调用位置：unittest 测试发现流程。
        """

        with tempfile.TemporaryDirectory() as temporary_dir:
            output_root = Path(temporary_dir) / "out"
            output_root.mkdir()
            stale_file = output_root / "stale.png"
            stale_file.write_bytes(b"old")
            stale_dir = output_root / "batch" / "scenario_results"
            stale_dir.mkdir(parents=True)
            (stale_dir / "old.json").write_text("{}", encoding="utf-8")
            report = output_root / "outreadme.md"
            report.write_text("保留", encoding="utf-8")

            with (
                patch.object(benchmark, "OUT_DIR", output_root),
                patch.object(benchmark, "SINGLE_SCENARIO_OUTPUT_FILES", (stale_file,)),
                patch.object(benchmark, "LEGACY_ROOT_OUTPUT_FILES", ()),
                patch.object(benchmark, "BATCH_OUTPUT_FILES", ()),
                patch.object(benchmark, "BATCH_OUTPUT_DIRS", (stale_dir,)),
                patch.object(benchmark, "ensure_directories"),
            ):
                benchmark._clear_previous_benchmark_outputs()

            self.assertFalse(stale_file.exists())
            self.assertFalse(stale_dir.exists())
            self.assertEqual(report.read_text(encoding="utf-8"), "保留")

    def test_cleanup_rejects_path_outside_output_root(self) -> None:
        """功能：验证清理器拒绝删除 out 目录外的目标。
        参数：无。
        返回：无。
        调用位置：unittest 测试发现流程。
        """

        with tempfile.TemporaryDirectory() as temporary_dir:
            temporary_root = Path(temporary_dir)
            output_root = temporary_root / "out"
            output_root.mkdir()
            outside_file = temporary_root / "outside.txt"
            outside_file.write_text("保留", encoding="utf-8")

            with (
                patch.object(benchmark, "OUT_DIR", output_root),
                patch.object(benchmark, "SINGLE_SCENARIO_OUTPUT_FILES", (outside_file,)),
                patch.object(benchmark, "LEGACY_ROOT_OUTPUT_FILES", ()),
                patch.object(benchmark, "BATCH_OUTPUT_FILES", ()),
                patch.object(benchmark, "BATCH_OUTPUT_DIRS", ()),
                patch.object(benchmark, "ensure_directories"),
            ):
                with self.assertRaises(ValueError):
                    benchmark._clear_previous_benchmark_outputs()

            self.assertEqual(outside_file.read_text(encoding="utf-8"), "保留")

    def test_uav_energy_lookup_linearly_interpolates_between_samples(self) -> None:
        """功能：验证动图按相邻采样点线性插值显示指定时刻的UAV剩余电量。
        参数：无。
        返回：无。
        调用位置：unittest 测试发现流程。
        """

        history = [[0.0, 300.0], [12.5, 240.0], [20.0, 300.0]]
        self.assertEqual(_energy_at_time(history, 0.0), 300.0)
        self.assertAlmostEqual(_energy_at_time(history, 19.9), 299.2, places=6)
        self.assertEqual(_energy_at_time(history, 20.0), 300.0)

    def test_ugv_energy_history_accumulates_actual_energy_by_vehicle(self) -> None:
        """功能：验证UGV能量图按车辆和时间累计实际道路耗能。
        参数：无。
        返回：无。
        调用位置：unittest 测试发现流程。
        """

        result = {
            "events": [
                {"event": "ugv_move", "actor": "UGV-2", "time_min": 3.0, "actual_energy_wh": 5.0},
                {"event": "ugv_move", "actor": "UGV-1", "time_min": 1.0, "actual_energy_wh": 2.0},
                {"event": "ugv_move", "actor": "UGV-1", "time_min": 4.0, "actual_energy_wh": 3.5},
            ]
        }
        histories = _ugv_energy_histories(result)
        self.assertEqual(histories["UGV-1"], [(0.0, 0.0), (1.0, 2.0), (4.0, 5.5)])
        self.assertEqual(histories["UGV-2"], [(0.0, 0.0), (3.0, 5.0)])

    def test_motion_interpolation_stops_during_wait_and_follows_real_time(self) -> None:
        """功能：验证动态轨迹按事件时间移动，等待阶段保持位置不变。
        参数：无。
        返回：无。
        调用位置：unittest 测试发现流程。
        """

        result = {
            "uav_speed_kmh": 36.0,
            "events": [
                {"event": "uav_search", "actor": "UAV-1", "time_min": 12.0, "distance_km": 6.0, "inspection_delay_min": 2.0},
                {"event": "uav_charge", "actor": "UAV-1", "time_min": 20.0, "charge_minutes": 8.0},
                {"event": "uav_search", "actor": "UAV-1", "time_min": 32.0, "distance_km": 6.0, "inspection_delay_min": 0.0},
            ],
        }
        points = [(0.0, 0.0), (6.0, 0.0), (12.0, 0.0)]
        intervals = _motion_intervals(result, "UAV-1", "UAV", 12.0)
        before_wait = _visible_trajectory_at_time(points, intervals, 5.0)[-1]
        during_charge = _visible_trajectory_at_time(points, intervals, 16.0)[-1]
        after_charge = _visible_trajectory_at_time(points, intervals, 21.0)[-1]
        self.assertNotEqual(before_wait, during_charge)
        self.assertEqual(during_charge, after_charge)


if __name__ == "__main__":
    unittest.main()
