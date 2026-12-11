# _*_coding:UTF-8_*_
"""
开发者: NBT
开发时间: 2026-11-11
文件名: test_comparison.py
功能说明: 验证搜索顺序、可行修复、TCN因果批量推理和真实安全指标
版本号：2.0
"""
import unittest
import os
import subprocess
import sys
import json
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from config import PROJECT_ROOT, build_config

# 先固定 2.0 的模块来源，再导入同级的兼容比较算法。
from src.energy_prediction_adapter import EnergyPredictionAdapter
from src.scenario import load_scenario
from src.scenario_factory import scenario_paths
from src import scheduler

sys.path.insert(0, str(PROJECT_ROOT.parent))
from compare.algorithms import CandidateAllocator, algorithm_suite
from compare.run_comparison import _metrics
legacy_root = str(PROJECT_ROOT.parent / "1.1")
if legacy_root in sys.path:
    sys.path.remove(legacy_root)


class ComparisonTests(unittest.TestCase):
    """功能：检查正式实验中会改变结论的关键行为。"""

    @classmethod
    def setUpClass(cls):
        """功能：加载本地模型和实际场景。
        参数：测试类。
        返回：无。
        调用位置：unittest。
        """
        torch.set_num_threads(1)
        cls.adapter = EnergyPredictionAdapter(build_config(energy_model_device="cpu"))
        cls.scenario = load_scenario(scenario_paths()[0], 500.0)

    def test_batch_equals_scalar_and_has_prefix_causality(self):
        """功能：验证批量推理等价及未来风隔离。
        参数：无。
        返回：无。
        调用位置：unittest。
        """
        n = 31
        headings = np.linspace(0, 90, n)
        turns = np.r_[0, np.diff(headings)]
        winds, directions = np.linspace(1, 10, n), np.linspace(0, 80, n)
        for model_id in ("UAV-1", "UAV-2", "UAV-3", "UAV-4"):
            powers = self.adapter.predict_power_series(headings, turns, winds, directions, model_id, speed_mps=10)
            scalar = [self.adapter.predict_power_w(10, 0, winds[i], directions[i], headings[i], turns[i], 250, f"scalar-test-{model_id}", model_id) for i in range(n)]
            np.testing.assert_allclose(powers, scalar, rtol=1e-5, atol=0.002)
            future = winds.copy()
            future[15:] = 30
            changed = self.adapter.predict_power_series(headings, turns, future, directions, model_id, speed_mps=10)
            np.testing.assert_allclose(powers[:15], changed[:15], rtol=1e-5, atol=0.002)

    def test_long_power_series_matches_scalar_across_chunks(self):
        """功能：验证超过512秒的网络分块边界与逐秒因果推理一致。
        参数：无。
        返回：验证长序列功率及缓存上限。
        调用位置：内存占用修复回归测试。
        """
        n = 4601
        headings = np.linspace(0, 270, n)
        turns = np.r_[0, np.diff(headings)]
        winds, directions = np.linspace(1, 10, n), np.linspace(0, 80, n)
        powers = self.adapter.predict_power_series(headings, turns, winds, directions, "UAV-1", speed_mps=10)
        scalar = [self.adapter.predict_power_w(10, 0, winds[i], directions[i], headings[i], turns[i], 250, "chunk-scalar-test", "UAV-1") for i in range(n)]
        np.testing.assert_allclose(powers, scalar, rtol=1e-5, atol=.002)
        self.assertLessEqual(len(self.adapter._series_power_cache), 4096)

    def test_search_order_is_preserved(self):
        """功能：验证GA/ACO构造排序不会被贪心覆盖。
        参数：无。
        返回：无。
        调用位置：unittest。
        """
        a, b = self.scenario.cells[:2]
        candidates = [(1.0, "u", "g", a), (2.0, "u", "g", b)]
        self.assertEqual(CandidateAllocator._greedy(candidates, 1)["u"][1], a)
        self.assertEqual(CandidateAllocator._greedy(candidates[::-1], 1)["u"][1], b)

    def test_repeated_offline_windows_preserve_predictions(self):
        """功能：验证相邻窗口去重不改变离线功率。
        参数：无。
        返回：无。
        调用位置：unittest。
        """
        adapter = self.adapter
        bundle = adapter._load_bundle("uav1")
        for distance in (5, 20, 50):
            features = adapter._feature_sequence(distance, 1.0, bundle)
            scaler = bundle["scaler"]
            values = (features - np.asarray(scaler["x_mean"], np.float32)) / np.asarray(scaler["x_std"], np.float32)
            size = bundle["window_steps"]
            padded = np.concatenate([np.repeat(values[:1], size - 1, axis=0), values])
            windows = np.lib.stride_tricks.sliding_window_view(padded, size, axis=0).transpose(0, 2, 1)
            with torch.inference_mode():
                power = bundle["model"](torch.from_numpy(windows.copy())).numpy()
            expected = np.maximum(power * scaler["y_std"] + scaler["y_mean"], 0)
            np.testing.assert_allclose(adapter._predict_power(features, bundle), expected, rtol=1e-6, atol=.001)

    def test_repair_discards_infeasible_assignments(self):
        """功能：验证交换后不可行三元组被剔除。
        参数：无。
        返回：无。
        调用位置：unittest。
        """
        a, b = self.scenario.cells[:2]
        allocator = CandidateAllocator("test")
        candidates = [(1.0, "u1", "g", a), (2.0, "u2", "g", b)]
        repaired = allocator._repair({"u1": ("g", b), "u2": ("g", a)}, candidates, 2)
        self.assertEqual(repaired, {"u1": ("g", a), "u2": ("g", b)})

    def test_every_allocator_returns_unique_feasible_assignments(self):
        """功能：验证十算法输出满足候选约束。
        参数：无。
        返回：无。
        调用位置：unittest。
        """
        from src.scheduler import GreedyTaskAllocator
        from types import SimpleNamespace
        cells, uavs, ugvs = self.scenario.cells[:8], self.scenario.uavs, self.scenario.ugvs
        candidates = sorted([(float((i * 7 + j * 3) % 13), u.uav_id, ugvs[j % len(ugvs)].ugv_id, c) for i, u in enumerate(uavs) for j, c in enumerate(cells) if (i + j) % 4 != 0])
        feasible = {(u, g, c.cell_id) for _, u, g, c in candidates}
        scheduler = SimpleNamespace(config=build_config(), evaluation_network=SimpleNamespace(records=[]))
        with patch.object(GreedyTaskAllocator, "candidate_table", return_value=candidates):
            for spec in algorithm_suite():
                result = spec.factory(19).allocate(scheduler, uavs, ugvs, cells)
                self.assertEqual(len(result), len({c.cell_id for _, c in result.values()}), spec.name)
                self.assertTrue(all((u, g, c.cell_id) in feasible for u, (g, c) in result.items()), spec.name)

    def test_raw_violation_prevents_strict_success_after_clipping(self):
        """功能：验证电量裁剪不能获得严格成功。
        参数：无。
        返回：无。
        调用位置：unittest。
        """
        trace = dict(event="uav_energy_trace", wind_trace=[], energy_limited=True, raw_reserve_margin_wh=-20.0, raw_actual_energy_wh=430.0, planned_upper_wh=400.0, dynamic_wind_energy_wh=377.2, battery_before_wh=500.0, offline_initial_energy_wh=390.0)
        result = dict(events=[trace], uav_paths={}, scenario="test", seed=1, all_search_tasks_completed=True, coverage_ratio=1.0, victims_found=["v"], victim_count=1, all_victims_found=True, minimum_uav_energy_wh=122.8, uav_reserve_wh=90.0, mission_time_min=1.0, safety_reserve_satisfied=True, planning_cpu_ms=1.0, stop_reason="all_search_tasks_completed", round_metrics=[])
        row = _metrics(result, 1.0)
        self.assertTrue(row["task_completion"])
        self.assertFalse(row["strict_success"])
        self.assertEqual(row["raw_actual_reserve_violations"], 1)
        self.assertEqual(row["uav_energy_raw_wh"], 430.0)

    def test_genetic_search_reproduces_across_process_hash_seeds(self):
        """功能：验证跨进程哈希种子不改变GA。
        参数：无。
        返回：无。
        调用位置：unittest。
        """
        code = '''
import json
from unittest.mock import patch
from types import SimpleNamespace
from config import build_config
from compare.algorithms import GeneticAllocator
from src.scheduler import GreedyTaskAllocator
from src.scenario import load_scenario
from src.scenario_factory import scenario_paths
s = load_scenario(scenario_paths()[0], 500)
cells = s.cells[:8]
table = sorted([(float((i*7+j*3)%13), u.uav_id, s.ugvs[j%len(s.ugvs)].ugv_id, c) for i,u in enumerate(s.uavs) for j,c in enumerate(cells) if (i+j)%4 != 0])
ctx = SimpleNamespace(config=build_config(), evaluation_network=SimpleNamespace(records=[]))
with patch.object(GreedyTaskAllocator, "candidate_table", return_value=table):
    result = GeneticAllocator("GA", 19).allocate(ctx, s.uavs, s.ugvs, cells)
print(json.dumps({u: [g,c.cell_id] for u,(g,c) in result.items()}, sort_keys=True))
'''
        values = []
        for seed in ("1", "98765"):
            package_paths = os.pathsep.join((str(PROJECT_ROOT), str(PROJECT_ROOT.parent), os.environ.get("PYTHONPATH", "")))
            completed = subprocess.run([sys.executable, "-B", "-c", code], env={**os.environ, "PYTHONPATH": package_paths, "PYTHONHASHSEED": seed, "PYTHONIOENCODING": "utf-8"}, check=True, capture_output=True, encoding="utf-8")
            values.append(completed.stdout)
        self.assertEqual(values[0], values[1])

    def test_analysis_rejects_incomplete_matrix(self):
        """功能：验证缺失实例不能生成正式汇总。
        参数：无。
        返回：无。
        调用位置：unittest。
        """
        from compare.analyze_results import analyze
        manifest = dict(algorithms=["RH-CN-ALNS", "Standard-ALNS"], scenarios=["map.json"], seeds=[1], hashes={})
        manifest["run_id"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
        with patch.object(Path, "read_text", return_value=json.dumps(manifest)), patch.object(Path, "glob", return_value=[]):
            with self.assertRaisesRegex(ValueError, "批次不完整"):
                analyze(Path("unused"))

    def test_analysis_rejects_tampered_manifest(self):
        """功能：验证清单内容和指纹不一致时拒绝分析。
        参数：无。
        返回：无。
        调用位置：unittest。
        """
        from compare.analyze_results import analyze
        with patch.object(Path, "read_text", return_value=json.dumps({"run_id": "invalid"})):
            with self.assertRaisesRegex(ValueError, "指纹不一致"):
                analyze(Path("unused"))


if __name__ == "__main__":
    unittest.main()
