# _*_coding:UTF-8_*_
"""
开发者: NBT
开发时间: 2026-11-10
文件名: test_system.py
功能说明: 验证道路重规划、禁飞区绕行、能量约束和完整协同搜索流程
版本号：2.0
"""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from config import ENERGY_MODEL_ROOT, SCENARIO_FILE, build_config
from src.models import EnergyEstimate, Point, RoadEdge, SearchCell, UAVState, UGVState, UAVTaskPlan
from src.planning import AirPathPlanner, EnergyEstimator, RoadNetwork
from src.problem_model import selected_objectives
from src.scenario import load_scenario
from src.scenario_factory import scenario_paths
from src.scheduler import ThreeLayerScheduler
from src.simulation import SearchRescueSimulation


ENERGY_RUNTIME_AVAILABLE = all(
    path.exists()
    for path in (
        ENERGY_MODEL_ROOT / "uav" / "uav1" / "best_planning_tcn_4.1.pt",
        ENERGY_MODEL_ROOT / "uav" / "uav1" / "planning_scaler_4.1.json",
        ENERGY_MODEL_ROOT / "uav" / "uav1" / "uncertainty_model_4.1.json",
        ENERGY_MODEL_ROOT / "ugv" / "vehicle_tcn_5.0.pt",
    )
)


class StructuralEnergyEstimator:
    """功能：为调度结构测试提供不依赖外部权重的固定能耗估计。
    参数：无。
    返回：可调用的测试能耗评估器。
    调用位置：四类任务统一染色体和动态分配测试。
    """

    z_score = 2.33

    def estimate(self, flight_distance_km: float, search_duration_min: float, model_id: str | None = None) -> EnergyEstimate:
        """功能：返回结构测试使用的安全能耗上界。
        参数：flight_distance_km 为航程，search_duration_min 为任务时长。
        返回：固定的能耗估计对象。
        调用位置：ThreeLayerScheduler 结构回归测试。
        """

        return EnergyEstimate(10.0, 1.0, 15.0 + 0.1 * flight_distance_km + 0.1 * search_duration_min)

    def estimate_path(self, points: tuple | list, search_duration_min: float, model_id: str | None = None) -> EnergyEstimate:
        """功能：返回结构测试的路径能耗估计。
        参数：points 为航迹点，search_duration_min 为附加任务时间。
        返回：固定安全能耗上界。
        调用位置：调度候选筛选测试。
        """

        distance = sum(first.distance_to(second) for first, second in zip(points[:-1], points[1:]))
        return self.estimate(distance, search_duration_min, model_id)


class PlanningTests(unittest.TestCase):
    """功能：组织规划和系统级自动化测试。
    参数：由 unittest 框架构造。
    返回：测试用例对象。
    调用位置：python -m unittest。
    """

    @classmethod
    def setUpClass(cls) -> None:
        """功能：为规划测试统一加载场景和配置。
        参数：cls 为当前测试类。
        返回：无。
        调用位置：unittest 在本类测试前自动调用。
        """

        cls.config = build_config()  # 全部测试共用的默认仿真配置。
        scenario_paths()  # 测试前生成 1.1 场景套件，保证独立运行时默认场景存在。
        cls.scenario = load_scenario(SCENARIO_FILE, cls.config.uav_battery_wh)  # 全部测试共用的默认场景。

    def test_bidirectional_replan_avoids_blocked_edge(self) -> None:
        """功能：验证新增道路障碍后路径不再包含阻断边。
        参数：无。
        返回：无。
        调用位置：unittest 测试发现流程。
        """

        road = RoadNetwork(self.scenario.nodes, self.scenario.edges)  # 当前测试独立使用的道路网络。
        start, goal = next(iter(self.scenario.nodes)), list(self.scenario.nodes)[-1]  # 路径查询的首尾道路节点。
        initial = road.shortest_path(start, goal)  # 障碍发现前的初始最短路径。
        self.assertGreaterEqual(len(initial), 2)
        blocked = tuple(sorted((initial[0], initial[1])))  # 人为阻断初始路径的第一条无向边。
        road.discover_blocked(blocked)
        repaired = road.shortest_path(start, goal)  # 加入阻断知识后重新规划的路径。
        repaired_edges = {tuple(sorted(edge)) for edge in zip(repaired[:-1], repaired[1:])}  # 重规划路径包含的无向边集合。
        self.assertNotIn(blocked, repaired_edges)

    def test_air_path_stays_outside_no_fly_zones(self) -> None:
        """功能：验证可见图航迹绕开两个禁飞区内部。
        参数：无。
        返回：无。
        调用位置：unittest 测试发现流程。
        """

        planner = AirPathPlanner(self.scenario.no_fly_zones, self.config.no_fly_clearance_km)  # 使用默认禁飞区的空中规划器。
        node_ids = list(self.scenario.nodes)  # 保持场景输入顺序的道路节点编号。
        route = planner.plan(self.scenario.nodes[node_ids[1]], self.scenario.nodes[node_ids[-2]])  # 待验证的安全航迹。
        for start, end in zip(route[:-1], route[1:]):
            for index in range(101):
                ratio = index / 100  # 当前航段测试点的归一化插值比例。
                x = start.x + ratio * (end.x - start.x)  # 测试点横坐标，单位 km。
                y = start.y + ratio * (end.y - start.y)  # 测试点纵坐标，单位 km。
                self.assertFalse(any(zone.contains(type(start)(x, y), strict=True) for zone in self.scenario.no_fly_zones))

    @unittest.skipUnless(ENERGY_RUNTIME_AVAILABLE, "缺少 Energy-prediction 4.1 权重或校准文件")
    def test_energy_upper_bound_exceeds_mean(self) -> None:
        """功能：验证 95% 置信能耗上界与10km/h下的短程可行性。
        参数：无。
        返回：无。
        调用位置：unittest 测试发现流程。
        """

        estimator = EnergyEstimator(self.config)  # 默认置信度下的能量评估器。
        estimate = estimator.estimate(2.0, self.config.search_duration_min)  # 10km/h 下的2km测试航程。
        self.assertGreater(estimate.upper_wh, estimate.mean_wh)
        self.assertLess(estimate.upper_wh, self.config.uav_battery_wh - self.config.uav_reserve_wh)

    @unittest.skipUnless(ENERGY_RUNTIME_AVAILABLE, "缺少项目内置 4.1/5.0 权重或校准文件")
    def test_local_energy_models_predict_finite_positive_power(self) -> None:
        """功能：验证项目内置 UAV 和 UGV TCN 能够独立完成推理。
        参数：无。
        返回：无。
        调用位置：本地模型部署回归测试。
        """

        estimator = EnergyEstimator(build_config(energy_model_device="cpu"))
        for model_id in ("UAV-1", "UAV-2", "UAV-3", "UAV-4"):
            power = estimator.predict_uav_power_w(10.0, 0.0, 5.0, 45.0, 90.0, 0.0, 250.0, f"test-{model_id}", model_id)
            self.assertTrue(math.isfinite(power))
            self.assertGreater(power, 0.0)

        from src.energy_prediction_vehicle_adapter import VehicleEnergyPredictor

        vehicle = VehicleEnergyPredictor("cpu")
        reading = vehicle.predict_second("UGV-test", 15.0, 0.0, 3.0)
        self.assertTrue(math.isfinite(reading["power_mean_w"]))
        self.assertGreater(reading["power_mean_w"], 0.0)

    @unittest.skipUnless(ENERGY_RUNTIME_AVAILABLE, "缺少 Energy-prediction 4.1 权重或校准文件")
    def test_confidence_changes_energy_upper_bound(self) -> None:
        """功能：验证同一航程提高置信度会扩大能耗上界，能耗均值保持一致。
        参数：无。
        返回：无。
        调用位置：unittest 置信约束回归测试。
        """

        low = EnergyEstimator(build_config(confidence=0.80)).estimate(8.0, self.config.search_duration_min)  # 80% 置信能耗估计。
        high = EnergyEstimator(build_config(confidence=0.99)).estimate(8.0, self.config.search_duration_min)  # 99% 置信能耗估计。
        self.assertAlmostEqual(high.mean_wh, low.mean_wh)
        self.assertGreater(high.upper_wh, low.upper_wh)

    def test_scenario_suite_has_ten_irregular_maps(self) -> None:
        """功能：验证十类场景文件和多边形禁飞区已生成。
        参数：无。
        返回：无。
        调用位置：unittest 场景数据回归测试。
        """

        self.assertEqual(len(scenario_paths()), 10)
        self.assertGreaterEqual(len(self.scenario.no_fly_zones), 5)
        self.assertGreaterEqual(len({round(edge.length_km, 4) for edge in self.scenario.edges}), 2)
        self.assertGreaterEqual(len(self.scenario.victims), 8)

    def test_random_curve_roads_include_geometry_elevation_and_slope(self) -> None:
        """功能：验证随机曲线道路包含曲线点列、海拔和局部坡度。
        参数：无。
        返回：无。
        调用位置：unittest 场景拓扑回归测试。
        """

        curved_edges = [edge for edge in self.scenario.edges if len(edge.geometry_km) >= 3]
        self.assertGreaterEqual(len(curved_edges), max(1, len(self.scenario.edges) // 2))
        self.assertTrue(any(not (math.isclose(edge.geometry_km[0][0], edge.geometry_km[-1][0]) or math.isclose(edge.geometry_km[0][1], edge.geometry_km[-1][1])) for edge in curved_edges))
        self.assertTrue(any(len(edge.elevation_m) == len(edge.geometry_km) and len(edge.local_slope_percent) == len(edge.geometry_km) - 1 for edge in curved_edges))

    @unittest.skipUnless(ENERGY_RUNTIME_AVAILABLE, "缺少本项目内4.1权重或校准文件")
    def test_hidden_obstacles_preserve_road_connectivity(self) -> None:
        """功能：验证随机阻断不会使移动充电道路网络物理断开。
        参数：无。
        返回：无。
        调用位置：unittest 场景可解性回归测试。
        """

        for index, path in enumerate(scenario_paths(), start=1):
            simulation = SearchRescueSimulation(build_config(random_seed=20260818 + index, max_rounds=1), path)  # 当前地图对应的确定性仿真对象。
            self.assertTrue(simulation._road_remains_connected(simulation.hidden_obstacles), path.name)

    @unittest.skipUnless(ENERGY_RUNTIME_AVAILABLE, "缺少 Energy-prediction 4.1 权重或校准文件")
    def test_all_scenarios_find_every_victim_safely(self) -> None:
        """功能：验证十张地图均能在安全储备约束下发现全部人员。
        参数：无。
        返回：无。
        调用位置：unittest 多地图任务优先级回归测试。
        """

        for index, path in enumerate(scenario_paths(), start=1):
            simulation = SearchRescueSimulation(build_config(random_seed=20260818 + index), path)  # 当前地图的完整仿真对象。
            result = simulation.run()  # 当前地图的最终安全与搜救结果。
            self.assertTrue(result["all_search_tasks_completed"], path.name)
            self.assertEqual(result["remaining_search_cells"], [], path.name)
            self.assertTrue(result["safety_reserve_satisfied"], path.name)
            self.assertGreaterEqual(result["minimum_uav_energy_wh"], self.config.uav_reserve_wh, path.name)
            self.assertEqual(len(result["victims_found"]), len(simulation.scenario.victims), path.name)
            self.assertTrue(result["all_victims_found"], path.name)
            self.assertEqual({tuple(edge) for edge in result["blocked_edges"]}, simulation.scenario.blocked_edges)
            for route in result["ugv_routes"].values():
                self.assertFalse({tuple(sorted(pair)) for pair in zip(route[:-1], route[1:])} & simulation.scenario.blocked_edges, path.name)

    @unittest.skipUnless(ENERGY_RUNTIME_AVAILABLE, "缺少 Energy-prediction 4.1 权重或校准文件")
    def test_complete_simulation_preserves_energy(self) -> None:
        """功能：验证完整基准仿真发现人员且 UAV 电量不越过储备。
        参数：无。
        返回：无。
        调用位置：unittest 测试发现流程。
        """

        simulation = SearchRescueSimulation(self.config)  # 默认场景的完整仿真对象。
        result = simulation.run()  # 包含能量、人员、事件和评价网络的最终结果。
        minimum_energy = min(value for history in result["uav_energy_history"].values() for _, value in history)  # 所有 UAV 历史最低电量，单位 Wh。
        self.assertTrue(result["all_search_tasks_completed"])
        self.assertEqual(result["remaining_search_cells"], [])
        self.assertTrue(result["safety_reserve_satisfied"])
        self.assertGreaterEqual(minimum_energy, self.config.uav_reserve_wh)
        self.assertLessEqual(len(result["victims_found"]), len(simulation.scenario.victims))
        discovered = {tuple(edge) for edge in result["discovered_obstacles"]}  # 执行过程中实际识别的阻断边。
        hidden = {tuple(edge) for edge in result["hidden_obstacles"]}  # 仿真环境中的阻断边真值。
        self.assertTrue(discovered.issubset(hidden))
        records = result["evaluation_network"]["records"]  # 全部候选汇合点的评价记录。
        self.assertTrue(all(record["score"] is None or math.isfinite(record["score"]) for record in records))
        task_types = {event.get("task_type") for event in result["events"] if event.get("event") == "uav_search"}  # 实际执行过的搜索任务类型集合。
        self.assertIn("coverage", task_types)
        self.assertIn("point_search", task_types)
        delays = [event["inspection_delay_min"] for event in result["events"] if event.get("event") == "uav_search"]  # 每次搜索的附加检查时间，单位 min。
        self.assertTrue(any(delay > 0 for delay in delays))
        self.assertTrue(any(delay == 0 for delay in delays))
        search_count = sum(event.get("event") == "uav_search" for event in result["events"])
        charge_events = [event for event in result["events"] if event.get("event") == "uav_charge"]
        self.assertLess(len(charge_events), search_count)
        self.assertTrue(all(event.get("reason") == "reposition_only" for event in charge_events))

    def test_coverage_and_point_search_paths_are_distinct(self) -> None:
        """功能：验证区域任务使用牛耕地航迹而检查点仅访问中心并延迟。
        参数：无。
        返回：无。
        调用位置：unittest 检查任务类型回归测试。
        """

        coverage = next(cell for cell in self.scenario.cells if cell.is_coverage)  # 场景中的首个区域覆盖任务。
        checkpoint = next(cell for cell in self.scenario.cells if cell.is_point_search)  # 场景中的首个任务点搜索任务。
        self.assertGreaterEqual(len(coverage.inspection_path()), 4)
        self.assertEqual(coverage.check_delay_min, 0.0)
        self.assertEqual(checkpoint.inspection_path(), (checkpoint.center,))
        self.assertGreater(checkpoint.check_delay_min, 0.0)

    def test_1_1_models_four_tasks_and_unbound_uavs(self) -> None:
        """功能：验证 1.1 场景包含三类搜索任务且 UAV 不固定绑定 UGV。
        参数：无。
        返回：无。
        调用位置：unittest 统一任务建模回归测试。
        """

        task_types = {cell.canonical_task_type for cell in self.scenario.cells}
        self.assertTrue({"road_inspection", "point_search", "coverage"}.issubset(task_types))
        self.assertTrue(all(uav.host_ugv_id is None for uav in self.scenario.uavs))
        self.assertTrue(all(math.isfinite(edge.slope_percent) and math.isfinite(edge.turn_angle_deg) for edge in self.scenario.edges))

    def test_normal_task_chromosome_does_not_force_charge(self) -> None:
        """功能：验证普通搜索任务不会自动追加充电汇合动作。
        参数：无。
        返回：无。
        调用位置：unittest 染色体契约回归测试。
        """

        road = RoadNetwork(self.scenario.nodes, self.scenario.edges)
        air = AirPathPlanner(self.scenario.no_fly_zones, self.config.no_fly_clearance_km)
        scheduler = ThreeLayerScheduler(road, air, StructuralEnergyEstimator(), self.config)
        selected = (
            next(cell for cell in self.scenario.cells if cell.is_road_inspection),
            next(cell for cell in self.scenario.cells if cell.is_point_search),
            next(cell for cell in self.scenario.cells if cell.is_coverage),
        )
        plans = tuple(
            UAVTaskPlan(
                f"UAV-{index}",
                cell,
                cell.inspection_path(),
                (cell.center,),
                (cell.center,),
                "N01",
                EnergyEstimate(10.0, 1.0, 15.0),
                1.0,
                0.0,
            )
            for index, cell in enumerate(selected, start=1)
        )
        chromosome = scheduler._build_chromosome(1, "UGV-2", plans)
        task_types = {gene.task_type for gene in chromosome.genes}
        self.assertEqual(task_types, {"road_inspection", "point_search", "coverage"})
        self.assertEqual(len(chromosome.genes), len(plans))
        self.assertTrue(all(gene.ugv_id == "UGV-2" for gene in chromosome.genes))
        self.assertEqual(next(gene for gene in chromosome.genes if gene.task_type == "road_inspection").action, "assist")

    def test_greedy_allocator_selects_service_ugv_per_round(self) -> None:
        """功能：验证默认贪心分配器通过当前轮次选择服务 UGV。
        参数：无。
        返回：无。
        调用位置：unittest 动态 UAV-UGV 分配回归测试。
        """

        road = RoadNetwork(self.scenario.nodes, self.scenario.edges)
        air = AirPathPlanner(self.scenario.no_fly_zones, self.config.no_fly_clearance_km)
        scheduler = ThreeLayerScheduler(road, air, StructuralEnergyEstimator(), self.config)
        cells = [
            next(cell for cell in self.scenario.cells if cell.is_road_inspection),
            next(cell for cell in self.scenario.cells if cell.is_point_search),
            next(cell for cell in self.scenario.cells if cell.is_coverage),
        ]
        plans = scheduler.plan_round(1, self.scenario.uavs, self.scenario.ugvs, cells)
        self.assertTrue(plans)
        self.assertTrue(all(plan.ugv_id in {ugv.ugv_id for ugv in self.scenario.ugvs} for plan in plans))
        self.assertTrue(all(task.flight_plan is not None for plan in plans for task in plan.tasks))
        self.assertTrue(all(uav.host_ugv_id is None for uav in self.scenario.uavs))

    def test_ugv_returns_to_previous_vertex_and_replans_after_road_damage(self) -> None:
        """功能：验证 UGV 遇到损坏边后停在上一个顶点并修复路线。
        参数：无。
        返回：无。
        调用位置：unittest 断路在线修复回归测试。
        """

        road = RoadNetwork(self.scenario.nodes, self.scenario.edges)
        initial = road.shortest_path(next(iter(self.scenario.nodes)), list(self.scenario.nodes)[-1])
        self.assertGreaterEqual(len(initial), 2)
        blocked = tuple(sorted((initial[0], initial[1])))
        simulation = object.__new__(SearchRescueSimulation)
        simulation.road = road
        simulation.scenario = self.scenario
        simulation.config = self.config
        simulation.hidden_obstacles = {blocked}
        simulation.events = []
        simulation.progress_callback = None
        ugv = UGVState("UGV-test", initial[0], route_history=[initial[0]])
        actual_node, _ = simulation._move_ugv(ugv, initial[-1])
        self.assertEqual(actual_node, initial[-1])
        self.assertIn(blocked, road.known_blocked)
        repair_events = [event for event in simulation.events if event["event"] == "road_repair_replan"]
        self.assertEqual(len(repair_events), 1)
        self.assertEqual(repair_events[0]["returned_to_node"], initial[0])

    def test_flight_plan_contains_preflight_takeoff_mission_return_landing(self) -> None:
        """功能：验证 UAV 路径规划器输出完整飞行阶段。
        参数：无。
        返回：无。
        调用位置：unittest 空中路径规划器回归测试。
        """

        planner = AirPathPlanner(self.scenario.no_fly_zones, self.config.no_fly_clearance_km)
        cell = next(cell for cell in self.scenario.cells if cell.is_coverage)
        start = self.scenario.nodes[next(iter(self.scenario.nodes))]
        rendezvous = self.scenario.nodes[list(self.scenario.nodes)[-1]]
        flight = planner.plan_flight(start, cell.inspection_path(), rendezvous)
        self.assertTrue(flight.preflight_check_passed)
        self.assertTrue(flight.motor_check_passed)
        self.assertTrue(flight.takeoff_path)
        self.assertTrue(flight.outbound_path)
        self.assertTrue(flight.mission_path)
        self.assertTrue(flight.return_path)
        self.assertTrue(flight.landing_path)
        self.assertGreaterEqual(len(flight.full_path), len(flight.mission_path))


class OnDemandChargingTests(unittest.TestCase):
    """功能：验证连续搜索、独立转场预算及按需补能。
    参数：无，使用无禁飞区的最小道路场景。
    返回：回归测试结果。
    调用位置：unittest 测试发现流程。
    """

    def setUp(self) -> None:
        """功能：构造不依赖模型权重的最小调度和执行环境。
        参数：无。
        返回：无。
        调用位置：每项按需补能测试前。
        """

        self.config = build_config(allocation_candidate_task_limit=1)
        self.nodes = {"A": Point(0, 0), "B": Point(2, 0)}
        self.road = RoadNetwork(self.nodes, [RoadEdge("A", "B", 2)])
        self.air = AirPathPlanner([], 0)
        self.scheduler = ThreeLayerScheduler(self.road, self.air, StructuralEnergyEstimator(), self.config)
        self.uav = UAVState("UAV-1", self.nodes["A"], 300, energy_history=[(0, 300)], landed_on_ugv_id="UGV-1")
        self.ugv = UGVState("UGV-1", "A", route_history=["A"])
        self.cell = SearchCell("C1", Point(1, 1), 1, "point_search")
        self.simulation = object.__new__(SearchRescueSimulation)
        self.simulation.scenario = SimpleNamespace(uavs=[self.uav], ugvs=[self.ugv], nodes=self.nodes)
        self.simulation.config = self.config
        self.simulation.air = self.air
        self.simulation.events = []
        self.simulation.progress_callback = None
        self.simulation.path_history = {self.uav.uav_id: [self.uav.position]}
        self.simulation._move_ugv = Mock(return_value=("A", 0))
        self.simulation._discover_by_uav = Mock()
        self.simulation._search_cell = Mock()
        self.simulation._simulate_uav_energy = Mock(return_value=(12, 12, []))

    def test_searches_continue_without_return_or_charge(self) -> None:
        """功能：验证连续两项任务末点接续且车辆前置不触发降落或充电。
        参数：无。
        返回：无。
        调用位置：unittest 按需补能测试。
        """

        for index in range(2):
            cell = SearchCell(f"C{index}", Point(1 + index, 1), 1, "point_search")
            plan = self.scheduler.plan_round(index + 1, [self.uav], [self.ugv], [cell])[0]
            self.assertFalse(plan.tasks[0].reposition_only)
            self.assertEqual(plan.tasks[0].flight_plan.full_path[0], self.uav.position)
            self.simulation._execute_group(plan)
            self.assertEqual(self.uav.position, cell.center)
        self.assertEqual(self.uav.battery_wh, 276)
        self.assertTrue(self.uav.airborne)
        self.assertIsNone(self.uav.landed_on_ugv_id)
        self.assertFalse(any(event["event"] == "uav_reposition" for event in self.simulation.events))
        self.assertFalse(any(event["event"] in {"uav_charge", "charge_rendezvous"} for event in self.simulation.events))
        self.assertFalse(any(event["event"] == "uav_landing" for event in self.simulation.events))

    def test_budget_boundary_includes_escape_and_90_wh(self) -> None:
        """功能：验证预算等于剩余可用电量时允许任务，少一点即拒绝。
        参数：无。
        返回：无。
        调用位置：unittest 安全储备边界测试。
        """

        mission = self.scheduler._mission_path(self.cell)
        flight, budget = self.scheduler._task_with_escape_budget(self.uav, self.cell, mission, "A", self.ugv)
        task_energy = self.scheduler.energy.estimate_path(flight.full_path, self.scheduler._task_duration(self.cell, self.uav, land=False))
        self.assertGreater(budget.upper_wh, task_energy.upper_wh)
        self.uav.battery_wh = 90 + budget.upper_wh + 1e-8
        self.assertIsNotNone(self.scheduler._evaluate_group_node(1, self.ugv, [self.uav], {self.uav.uav_id: self.cell}, "A"))
        self.uav.battery_wh -= 1e-6
        self.assertIsNone(self.scheduler._evaluate_group_node(1, self.ugv, [self.uav], {self.uav.uav_id: self.cell}, "A"))

    def test_low_energy_charges_at_current_ugv_node(self) -> None:
        """功能：验证无法安全搜索时允许原地会合补能而不登记覆盖。
        参数：无。
        返回：无。
        调用位置：unittest 低电量补能测试。
        """

        self.uav.battery_wh = 110
        plan = self.scheduler.plan_round(1, [self.uav], [self.ugv], [self.cell])[0]
        self.assertTrue(plan.tasks[0].reposition_only)
        self.assertEqual(plan.rendezvous_node, "A")
        self.assertEqual(plan.chromosome.genes[0].action, "charge")
        self.assertIn(self.cell.cell_id, {gene.task_id for gene in plan.chromosome.genes})
        self.simulation._execute_group(plan)
        self.assertGreater(self.uav.battery_wh, 110)
        self.assertLess(self.uav.battery_wh, 300)
        self.assertFalse(self.uav.airborne)
        self.assertEqual(self.uav.landed_on_ugv_id, "UGV-1")
        self.simulation._search_cell.assert_not_called()
        self.assertEqual(sum(event["event"] == "uav_charge" for event in self.simulation.events), 1)

    def test_vehicle_wait_is_hovering_and_consumes_energy(self) -> None:
        """功能：验证UAV先到会合点时保持悬停，并把等待时间和能耗写入日志。
        参数：无。
        返回：无。
        调用位置：unittest车辆回收等待测试。
        """

        self.uav.airborne = True
        self.uav.landed_on_ugv_id = None
        self.uav.battery_wh = 140
        self.ugv.available_time_min = 12
        self.ugv.node_arrival_time_min = 12
        plan = self.scheduler._build_reposition_plan(1, self.ugv, [self.uav], [self.cell])
        self.assertIsNotNone(plan)
        self.assertGreater(plan.tasks[0].hover_wait_min, 0)
        self.simulation._move_ugv = Mock(return_value=(plan.rendezvous_node, plan.ugv_arrival_time_min))
        self.simulation._simulate_uav_energy = Mock(side_effect=[(8, 8, []), (3, 3, [])])
        self.simulation._execute_group(plan)
        hover = next(event for event in self.simulation.events if event["event"] == "uav_hover_wait")
        self.assertGreater(hover["wait_minutes"], 0)
        self.assertEqual(hover["actual_energy_wh"], 3)
        self.assertTrue(any(event["event"] == "uav_landing" and event["on_vehicle"] for event in self.simulation.events))

    def test_default_energy_confidence_and_ground_speed(self) -> None:
        """功能：验证当前版本的300 Wh容量、0.95置信度和20 km/h车速默认值。
        参数：无。
        返回：无。
        调用位置：unittest配置回归测试。
        """

        config = build_config()
        self.assertEqual(config.uav_battery_wh, 300)
        self.assertEqual(tuple(config.uav_capacity_wh(f"UAV-{i}") for i in range(1, 5)), (300, 400, 400, 300))
        self.assertEqual(config.uav_reserve_wh, 90)
        self.assertEqual(config.confidence, 0.95)
        self.assertEqual(config.ugv_speed_kmh, 20)
        self.assertEqual(config.uav_energy_consumption_factor, 1.08)

    def test_scenario_loads_per_platform_battery_capacities(self) -> None:
        """功能：按平台编号加载不同的初始电量和历史起点。
        参数：无。
        返回：检查四机满电状态与能量历史一致。
        调用位置：差异化容量场景加载回归测试。
        """
        capacities = {f"UAV-{i}": value for i, value in enumerate((300, 400, 400, 300), start=1)}
        loaded = load_scenario(SCENARIO_FILE, capacities)
        self.assertEqual({u.uav_id: u.battery_wh for u in loaded.uavs}, capacities)
        self.assertTrue(all(u.energy_history == [(0.0, capacities[u.uav_id])] for u in loaded.uavs))

    def test_task_balance_prefers_less_used_feasible_uav(self) -> None:
        """功能：验证相同任务可行时优先选择累计任务更少的UAV。
        参数：无。
        返回：无。
        调用位置：unittest负载均衡回归测试。
        """

        self.scheduler.config = build_config(task_balance_weight=6, objective_weights=(("mission_completion_time_min", 1), ("uav_charge_count", 1)))
        self.scheduler.objectives = selected_objectives(self.scheduler.config)
        busy = UAVState("UAV-busy", self.nodes["A"], 300, energy_history=[(0, 300)], landed_on_ugv_id="UGV-1", search_task_count=4)
        idle = UAVState("UAV-idle", self.nodes["A"], 300, energy_history=[(0, 300)], landed_on_ugv_id="UGV-1", search_task_count=0)
        allocator = self.scheduler.allocator
        assignment = allocator.allocate(self.scheduler, [busy, idle], [self.ugv], [self.cell])
        self.assertEqual(set(assignment), {"UAV-idle"})

    def test_alns_load_order_overrides_small_route_advantage(self) -> None:
        """功能：验证ALNS初始和修复阶段不会因小幅路线优势继续偏向高负载UAV。
        参数：无。
        返回：无。
        调用位置：unittest负载均衡回归测试。
        """

        self.scheduler.config = build_config(task_balance_weight=6, objective_weights=(("mission_completion_time_min", 1), ("uav_charge_count", 1)))
        self.scheduler.objectives = selected_objectives(self.scheduler.config)
        busy = UAVState("UAV-busy", self.nodes["A"], 300, energy_history=[(0, 300)], landed_on_ugv_id="UGV-1", search_task_count=5)
        idle = UAVState("UAV-idle", self.nodes["A"], 300, energy_history=[(0, 300)], landed_on_ugv_id="UGV-1", search_task_count=0)
        candidates = [(1.0, busy.uav_id, self.ugv.ugv_id, self.cell), (2.0, idle.uav_id, self.ugv.ugv_id, self.cell)]
        with patch.object(type(self.scheduler.allocator), "candidate_table", return_value=candidates):
            assignment = self.scheduler.allocator.allocate(self.scheduler, [busy, idle], [self.ugv], [self.cell])
        self.assertEqual(set(assignment), {idle.uav_id})

    def test_candidate_limit_keeps_local_tasks_for_each_uav(self) -> None:
        """功能：验证全局候选截断后仍保留每架UAV附近的任务。
        参数：无。
        返回：无。
        调用位置：unittest候选公平性回归测试。
        """

        config = build_config(allocation_candidate_task_limit=2, allocation_candidate_node_limit=2)
        scheduler = ThreeLayerScheduler(self.road, self.air, StructuralEnergyEstimator(), config)
        left = UAVState("UAV-left", self.nodes["A"], 300, energy_history=[(0, 300)], landed_on_ugv_id="UGV-1")
        right = UAVState("UAV-right", self.nodes["B"], 300, energy_history=[(0, 300)], landed_on_ugv_id="UGV-1")
        cells = [SearchCell("left", Point(0, 0.2), 10), SearchCell("right", Point(2, 0.2), 1), SearchCell("middle", Point(1, 0.2), 9)]
        candidates = scheduler.allocator.candidate_table(scheduler, [left, right], [self.ugv], cells)
        self.assertIn("left", {item[3].cell_id for item in candidates})
        self.assertIn("right", {item[3].cell_id for item in candidates})

    def test_deferred_feasible_task_prevents_early_charge(self) -> None:
        """功能：验证首批候选均不可行时仍检查剩余任务而非过早充电。
        参数：无。
        返回：无。
        调用位置：unittest 候选截断回归测试。
        """

        self.uav.battery_wh = 180
        far = SearchCell("far", Point(1800, 0), 10, "point_search")
        plans = self.scheduler.plan_round(1, [self.uav], [self.ugv], [far, self.cell])
        self.assertTrue(plans)
        self.assertEqual(plans[0].tasks[0].cell.cell_id, self.cell.cell_id)
        self.assertFalse(plans[0].tasks[0].reposition_only)
        self.assertIn(far.cell_id, self.scheduler.last_individual.unassigned_task_ids)


if __name__ == "__main__":
    unittest.main()
