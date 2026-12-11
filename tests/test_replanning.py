# _*_coding:UTF-8_*_
"""
开发者: NBT
开发时间: 2026-11-13
文件名: test_replanning.py
功能说明: 检验完整未来编码、事件重规划、部分充电和时间指标
版本号：2.0
"""

from copy import deepcopy
from dataclasses import replace
import unittest
import json
from pathlib import Path
from itertools import count
from tempfile import TemporaryDirectory
from unittest.mock import patch

from config import build_config
from src.models import ChromosomeGene, Point, RoadEdge, SearchCell, UAVState, UGVState, UnifiedChromosome
from src.planning import AirPathPlanner, RoadNetwork
from src.problem_model import EnergyServices, PlanningInput, PlanningModel, RecoveryCommitment, ScenarioObservation, evaluate_individual, selected_objectives, segment_coverage_tasks
from src.algorithms.rolling import RollingMultiTaskAlgorithm, ThreeLayerScheduler
from src.simulation import SearchRescueSimulation
from src.algorithms.replanning import RiskResourceReplanner
from src.execution import _charge_before_drive
from tests.test_system import StructuralEnergyEstimator, ENERGY_RUNTIME_AVAILABLE


class CompleteEncodingTests(unittest.TestCase):
    def test_charge_priority_at_prague_stop(self):
        vehicle = UGVState("UGV-2", "N160")
        drive = ChromosomeGene("drive", "", "road", "", "UGV-2", 3, "drive",
                              target_node="N172", start_time_min=7228.52)
        search = ChromosomeGene("search", "S01", "point_search", "UAV-1", "UGV-2", 1, "execute",
                                target_node="N156", end_time_min=6994.63)
        charge = replace(search, gene_id="charge", sequence=3, action="charge",
                         target_node="N160", end_time_min=7218.24)
        self.assertFalse(_charge_before_drive(drive, vehicle, [search]))
        self.assertTrue(_charge_before_drive(drive, vehicle, [charge]))
        self.assertFalse(_charge_before_drive(drive, vehicle, [replace(charge, target_node="N156")]))

    def test_coverage_segments_preserve_entire_original_path(self):
        """功能：验证覆盖分段没有删减扫掠航迹或降低检测密度。
        参数：无。
        返回：检查分段长度、连接点和累计航程。
        调用位置：小容量电池覆盖任务回归测试。
        """
        from src.planning import path_length
        cell = SearchCell("LONG", Point(0, 0), 1, "coverage", width_km=3.4, height_km=1.8)
        parts = segment_coverage_tasks([cell], 2.5)
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(p.parent_cell_id == "LONG" for p in parts))
        self.assertTrue(all(path_length(p.inspection_path()) <= 2.5+1e-8 for p in parts))
        self.assertAlmostEqual(sum(path_length(p.inspection_path()) for p in parts), path_length(cell.inspection_path()))
        joined = []
        for part in parts:
            if joined:
                self.assertEqual(joined[-1], part.inspection_path()[0])
            joined.extend(part.inspection_path())
        self.assertTrue(set(cell.inspection_path()) <= set(joined))

    def test_platform_capacities_and_charge_search_recovery_chain(self):
        """功能：验证差异化电池容量和低电量时的补能、搜索、回收组合。
        参数：无。
        返回：检查初始快照容量及完整未来动作顺序。
        调用位置：按机型容量与主动补能回归测试。
        """
        config = build_config(alns_iterations=0)
        self.assertEqual(tuple(config.uav_capacity_wh(f"UAV-{i}") for i in range(1, 5)), (300, 400, 400, 300))
        nodes = {"A": Point(0, 0)}
        model = PlanningModel(RoadNetwork(nodes, []), AirPathPlanner([], 0), StructuralEnergyEstimator(), config)
        uav = UAVState("UAV-1", nodes["A"], 100, landed_on_ugv_id="UGV-1")
        ugv = UGVState("UGV-1", "A")
        cell = SearchCell("C1", Point(.01, .01), .2, "coverage")
        problem = PlanningInput(UnifiedChromosome(()), ScenarioObservation("charge_chain", (cell,), frozenset()), (uav,), (ugv,), EnergyServices(model.energy), selected_objectives(config), model, 1, "initial")
        plan = RollingMultiTaskAlgorithm().solve(problem)
        actions = [gene.action for gene in plan.genes if gene.uav_id == uav.uav_id]
        self.assertIn("charge", actions)
        self.assertIn("execute", actions)
        self.assertIn("recover", actions)
        self.assertLess(actions.index("charge"), actions.index("execute"))
        self.assertLess(actions.index("execute"), actions.index("recover"))
        self.assertLessEqual(max(g.charge_target_wh for g in plan.genes if g.action == "charge"), config.uav_capacity_wh(uav.uav_id))

    def test_full_horizon_exceeds_twenty_four_and_preserves_frozen_gene(self):
        """功能：完整未来跨过24批次且原执行基因原样保留，风险机先返航。
        参数：无。
        返回：检查完备编码、冻结不变和全期ALNS候选记录。
        调用位置：整染色体机制回归测试。
        """
        config = build_config(alns_iterations=2)
        nodes = {"A": Point(0, 0)}
        model = PlanningModel(RoadNetwork(nodes, []), AirPathPlanner([], 0), StructuralEnergyEstimator(), config)
        frozen = ChromosomeGene("frozen", "RUNNING", "point_search", "UAV-1", "UGV-1", 7, "execute", target_node="A", start_time_min=0, end_time_min=1, committed=True)
        cells = tuple(SearchCell(f"T{i}", Point(.01, .01), 1, "point_search", check_delay_min=.01) for i in range(28))
        uavs = (UAVState("UAV-1", nodes["A"], 280, airborne=True, available_time_min=1),)
        vehicles = (UGVState("UGV-1", "A"),)
        problem = PlanningInput(UnifiedChromosome((frozen,)), ScenarioObservation("long", cells, frozenset()), uavs, vehicles, EnergyServices(model.energy), selected_objectives(config), model, 2, forced_recovery_uav_ids=frozenset({"UAV-1"}))
        algorithm = RollingMultiTaskAlgorithm()
        result = algorithm.solve(problem)
        model.validate_individual(result, list(uavs), list(vehicles), list(cells))
        self.assertEqual(result.genes[0], frozen)
        self.assertEqual(next(g for g in result.genes if not g.committed).action, "recover")
        self.assertFalse(result.unassigned_task_ids)
        self.assertGreater(max(g.stage for g in result.genes), 48)
        self.assertEqual(len(algorithm.alns_history), 2)
        self.assertTrue(all(row["accounted_tasks"] == 28 for row in algorithm.alns_history))

    def test_replanning_event_whitelist(self):
        """功能：普通搜索完成、充电结束、中间道路顶点和观测不调用求解器。
        参数：无。
        返回：检查白名单及连续窗口隔离。
        调用位置：全局事件触发回归测试。
        """
        gate = RiskResourceReplanner(build_config())
        for event in ("uav_search", "cell_covered", "ugv_move", "uav_charge", "uav_energy_observation"):
            self.assertIsNone(gate.resource_reason(event))
        self.assertEqual(gate.resource_reason("ugv_move", charging_service_point=True), "charging_service_point_arrival")
        self.assertEqual(gate.resource_reason("uav_charge_started", charging_started=True), "charging_started")
        for value in (True, True, False, True, True):
            self.assertIsNone(gate.energy_reason("UAV-1", 1, -1, 1, "A", value))
        self.assertEqual(gate.energy_reason("UAV-1", 1, -1, 1, "A", True), "uav_rls_three_consecutive_exceed")
        self.assertIsNone(gate.energy_reason("UAV-1", 1, -1, 1, "A", True))
        self.assertIsNone(gate.energy_reason("UAV-1", 1, -1, 1, "B", True))

    def test_defaults_use_rescue_time_and_legacy_mission_goal_remains_available(self):
        """功能：验证搜救时间默认目标以及显式旧工期目标的行为。
        参数：无。
        返回：检查配置与局部评分方向。
        调用位置：单目标速度修改回归测试。
        """
        config = build_config()
        self.assertEqual(config.uav_speed_kmh, 10)
        self.assertEqual(config.objective_weights, (
            ("search_completion_time_min", 1.0),
            ("priority_weighted_search_completion_time_min", .25),
        ))
        config = build_config(objective_weights=(("mission_completion_time_min", 1.0),))
        nodes = {"A": Point(0, 0)}
        scheduler = ThreeLayerScheduler(RoadNetwork(nodes, []), AirPathPlanner([], 0), StructuralEnergyEstimator(), config)
        self.assertTrue(scheduler.time_only)
        vehicle = UGVState("UGV-1", "A")
        short = scheduler._score_metrics(10, 200, 100, vehicle, ("A",), charge_count=10, wait=100, confidence=.95)
        cheap = scheduler._score_metrics(10, 0, 0, vehicle, ("A",), charge_count=0, wait=0, confidence=1)
        long = scheduler._score_metrics(20, 0, 0, vehicle, ("A",))
        self.assertEqual(short, cheap)
        self.assertLess(short, long)

    def test_time_only_selects_faster_uav_despite_unequal_load(self):
        """功能：仅完成时间目标不因低负载优先而放弃较快可行方案。
        参数：无。
        返回：检查真实分配器的初解与ALNS排序。
        调用位置：单目标分配回归测试。
        """
        nodes = {"A": Point(0, 0)}
        config = build_config(objective_weights=(("mission_completion_time_min", 1.0),))
        scheduler = ThreeLayerScheduler(RoadNetwork(nodes, []), AirPathPlanner([], 0), StructuralEnergyEstimator(), config)
        busy = UAVState("UAV-busy", nodes["A"], 300, search_task_count=5)
        idle = UAVState("UAV-idle", nodes["A"], 300, search_task_count=0)
        vehicle = UGVState("UGV-1", "A")
        cell = SearchCell("T1", Point(.1, 0), 1, "point_search")
        candidates = [(1., busy.uav_id, vehicle.ugv_id, cell), (2., idle.uav_id, vehicle.ugv_id, cell)]
        with patch.object(type(scheduler.allocator), "candidate_table", return_value=candidates):
            assignment = scheduler.allocator.allocate(scheduler, [busy, idle], [vehicle], [cell])
        self.assertEqual(set(assignment), {busy.uav_id})
    def test_road_truth_is_hidden_until_discovery_and_cache_repaired(self):
        """功能：验证blocked真值不进入规划拓扑，首次发现后最短路改变。
        参数：无。
        返回：检查知识、边属性及缓存隔离。
        调用位置：严格未知断路回归测试。
        """
        nodes = {"A": Point(0, 0), "B": Point(1, 0), "C": Point(.5, 1)}
        edges = [RoadEdge("A", "B", 1, blocked=True), RoadEdge("A", "C", 2), RoadEdge("C", "B", 2)]
        road = RoadNetwork(nodes, edges)
        self.assertFalse(road.known_blocked)
        self.assertFalse(any(e.blocked for e in road.edges.values()))
        self.assertTrue(edges[0].blocked)
        self.assertEqual(road.shortest_path("A", "B"), ("A", "B"))
        road.discover_blocked(("B", "A"))
        self.assertEqual(road.shortest_path("A", "B"), ("A", "C", "B"))

    def test_previous_individual_is_repaired_against_new_energy_and_tasks(self):
        """功能：旧个体删除已完成任务，保留可行分配，重新分配能量不可行项。
        参数：无。
        返回：检查修复统计、当前时刻与输入不变。
        调用位置：滚动个体热启动回归测试。
        """
        config = build_config()
        nodes = {"A": Point(0, 0), "B": Point(1, 0)}
        model = PlanningModel(RoadNetwork(nodes, [RoadEdge("A", "B", 1)]), AirPathPlanner([], 0), StructuralEnergyEstimator(), config)
        uavs = (UAVState("UAV-1", nodes["A"], 90, available_time_min=10, landed_on_ugv_id="UGV-1"), UAVState("UAV-2", nodes["A"], 300, available_time_min=10, landed_on_ugv_id="UGV-1"))
        vehicles = (UGVState("UGV-1", "A", available_time_min=10),)
        cells = (SearchCell("T1", Point(.1, .1), 1, "point_search"), SearchCell("T2", Point(.2, .1), 1, "point_search"))
        def old(task, actor, sequence):
            return ChromosomeGene(f"old-{task}", task, "point_search", actor, "UGV-1", sequence, "execute", target_node="A", start_time_min=0, end_time_min=1)
        individual = UnifiedChromosome((old("DONE", "UAV-2", 1), old("T1", "UAV-1", 1), old("T2", "UAV-2", 2)))
        problem = PlanningInput(individual, ScenarioObservation("repair", cells, frozenset()), uavs, vehicles, EnergyServices(model.energy), selected_objectives(config), model, 2, decision_time_min=10)
        before = deepcopy(problem.individual)
        algorithm = RollingMultiTaskAlgorithm()
        result = algorithm.solve(problem)
        model.validate_individual(result, list(uavs), list(vehicles), list(cells))
        searches = [g for g in result.genes if g.action in {"execute", "assist"}]
        self.assertEqual({g.task_id for g in searches}, {"T1", "T2"})
        self.assertEqual(next(g for g in searches if g.task_id == "T2").uav_id, "UAV-2")
        self.assertTrue(all(g.start_time_min >= 10 for g in searches))
        self.assertGreater(algorithm.repair_statistics["reused"], 0)
        self.assertGreater(algorithm.repair_statistics["removed"], 0)
        self.assertGreater(algorithm.repair_statistics["infeasible"], 0)
        self.assertEqual(problem.individual, before)

    def test_unaffected_road_paths_reuse_cache(self):
        """增加一条断路时，仍有效的最短路直接复用。"""
        nodes = {"A": Point(0, 0), "B": Point(1, 0), "C": Point(2, 0)}
        road = RoadNetwork(nodes, [RoadEdge("A", "B", 1), RoadEdge("B", "C", 1)])
        self.assertEqual(road.shortest_path("A", "B"), ("A", "B"))
        road.discover_blocked(("B", "C"))
        expanded = road.expanded_nodes
        self.assertEqual(road.shortest_path("B", "A"), ("B", "A"))
        self.assertEqual(road.expanded_nodes, expanded)

    def test_observations_only_trigger_on_risk_or_prediction_change(self):
        """功能：正常消耗不逐窗重算，风险变化才触发重规划。
        参数：无。
        返回：检查触发及风险滞回。
        调用位置：风险资源重规划器测试。
        """
        gate = RiskResourceReplanner(build_config())
        self.assertIsNone(gate.energy_reason("UAV-1", 100, 30, 100))
        self.assertIsNone(gate.energy_reason("UAV-1", 90, 30, 90))
        self.assertIsNone(gate.energy_reason("UAV-1", 120, 10, 80))
        self.assertIsNone(gate.energy_reason("UAV-1", 120, -1, 80, exceeds_limit=True))
        self.assertIsNone(gate.energy_reason("UAV-1", 120, -1, 80, exceeds_limit=True))
        self.assertEqual(gate.energy_reason("UAV-1", 120, -1, 80, exceeds_limit=True), "uav_rls_three_consecutive_exceed")
        self.assertIsNone(gate.energy_reason("UAV-1", 120, -1, 80))
        self.assertIsNone(gate.resource_reason("uav_energy_observation"))
        self.assertEqual(gate.resource_reason("obstacle_shared"), "road_knowledge_changed")

    def test_zero_baseline_and_new_action_do_not_report_false_drift(self):
        """功能：零基线正常递减和动作切换不误报能耗漂移。
        参数：无。
        返回：检查新动作仍保留储备风险触发。
        调用位置：五秒预测退化条件回归。
        """
        gate = RiskResourceReplanner(build_config())
        for upper in (2359.43, 2330.76, 2302.09, 2273.42):
            self.assertIsNone(gate.energy_reason("UGV-2", upper, float("inf"), 0, "edge-1"))
        self.assertIsNone(gate.energy_reason("UAV-1", 100, 30, 100, "search-1"))
        self.assertIsNone(gate.energy_reason("UAV-1", 180, 30, 80, "search-2"))
        self.assertIsNone(gate.energy_reason("UAV-1", 180, -1, 80, "search-2", True))
        self.assertIsNone(gate.energy_reason("UAV-1", 180, -1, 80, "search-2", False))
        self.assertIsNone(gate.energy_reason("UAV-1", 180, -1, 80, "search-2", True))

    def test_repair_fills_other_idle_uavs_in_current_stage(self):
        """功能：旧方案仅含一机时，其余可用机仍在当前阶段分配搜索。
        参数：无。
        返回：检查当前动作覆盖四机、四任务且无重复。
        调用位置：修复后补齐调度回归。
        """
        config = build_config()
        nodes = {"A": Point(0, 0)}
        model = PlanningModel(RoadNetwork(nodes, []), AirPathPlanner([], 0), StructuralEnergyEstimator(), config)
        uavs = tuple(UAVState(f"UAV-{i}", nodes["A"], 300, landed_on_ugv_id="UGV-1") for i in range(1, 5))
        vehicles = (UGVState("UGV-1", "A"),)
        cells = tuple(SearchCell(f"T{i}", Point(.01*i, .01), 1, "point_search") for i in range(1, 5))
        old = ChromosomeGene("old", "T1", "point_search", "UAV-1", "UGV-1", 1, "execute", target_node="A", end_time_min=1)
        problem = PlanningInput(UnifiedChromosome((old,)), ScenarioObservation("fill", cells, frozenset()), uavs, vehicles, EnergyServices(model.energy), selected_objectives(config), model, 2)
        result = RollingMultiTaskAlgorithm().solve(problem)
        current = [g for g in result.genes if g.stage == 0 and g.action == "execute"]
        self.assertEqual({g.uav_id for g in current}, {u.uav_id for u in uavs})
        self.assertEqual({g.task_id for g in current}, {c.cell_id for c in cells})
        model.validate_individual(result, list(uavs), list(vehicles), list(cells))

    def test_ground_support_rejects_energy_infeasible_transfer(self):
        """功能：几何接近不能替代转运后任务可行性检查。
        参数：无。
        返回：超容量任务不生成无益地面转运。
        调用位置：地面支援循环回归。
        """
        from src.models import EnergyEstimate
        config = build_config()
        nodes = {"A": Point(0, 0), "B": Point(1, 0)}
        scheduler = ThreeLayerScheduler(RoadNetwork(nodes, [RoadEdge("A", "B", 1)]), AirPathPlanner([], 0), StructuralEnergyEstimator(), config)
        uav = UAVState("UAV-1", nodes["A"], 200, landed_on_ugv_id="UGV-1")
        vehicle = UGVState("UGV-1", "A")
        cells = [SearchCell("T1", nodes["B"], 1, "point_search")]
        with patch.object(scheduler.energy, "estimate_path", return_value=EnergyEstimate(250, 1, 300)):
            self.assertIsNone(scheduler._build_ground_support_plan(vehicle, [uav], cells))
        self.assertIsNotNone(scheduler._build_ground_support_plan(vehicle, [uav], cells))

    def test_network_recovery_commitment_survives_online_interval_change(self):
        """功能：在线区间扩大不能撤销相同航迹的既有回收预算。
        参数：无。
        返回：验证位置、节点及等待变化时正确采用承诺或重新预测。
        调用位置：回收预算一致性回归测试。
        """
        from src.models import EnergyEstimate
        nodes = {"A": Point(0, 0), "B": Point(1, 0)}
        model = PlanningModel(RoadNetwork(nodes, [RoadEdge("A", "B", 1)]), AirPathPlanner([], 0), StructuralEnergyEstimator(), build_config())
        uav = UAVState("UAV-1", Point(.1, 0), 110, airborne=True)
        ugv = UGVState("UGV-1", "A")
        promised, widened = EnergyEstimate(5, 1, 8), EnergyEstimate(6, 8, 30)
        model.recovery_commitments = (RecoveryCommitment("UAV-1", "UGV-1", "A", uav.position, promised, 0),)
        self.assertEqual(model.recovery_energy(uav, ugv, "A", 0, widened), promised)
        self.assertEqual(model.recovery_energy(uav, ugv, "A", 1, widened), widened)
        self.assertEqual(model.recovery_energy(uav, ugv, "B", 0, widened), widened)
        self.assertEqual(model.recovery_energy(replace(uav, position=nodes["B"]), ugv, "A", 0, widened), widened)

    def test_cross_vehicle_launch_is_not_carried_before_departure(self):
        """功能：跨车分配时，起飞 UAV 不能被另一分组的车辆提前转运。
        参数：无。
        返回：验证完整编码时序以及起飞航程。
        调用位置：并发车辆和未来规划回归测试。
        """
        config = build_config(alns_iterations=0)
        nodes = {"A": Point(0, 0), "B": Point(2, 0), "C": Point(4, 0)}
        road = RoadNetwork(nodes, [RoadEdge("A", "B", 2), RoadEdge("B", "C", 2)])
        model = PlanningModel(road, AirPathPlanner([], 0), StructuralEnergyEstimator(), config)
        cells = (SearchCell("S1", Point(.1, 0), 1, "point_search"), SearchCell("S2", Point(2.1, 0), 1, "point_search"))
        uavs = (UAVState("UAV-1", nodes["A"], 300, landed_on_ugv_id="UGV-1"), UAVState("UAV-2", nodes["B"], 300, landed_on_ugv_id="UGV-2"))
        ugvs = (UGVState("UGV-1", "A"), UGVState("UGV-2", "B"))
        def cross_plan(planner, round_index, current_uavs, current_ugvs, remaining):
            return (
                planner._evaluate_group_node(round_index, current_ugvs[0], [current_uavs[1]], {"UAV-2": cells[1]}, "A"),
                planner._evaluate_group_node(round_index, current_ugvs[1], [current_uavs[0]], {"UAV-1": cells[0]}, "B"),
            )
        problem = PlanningInput(UnifiedChromosome(()), ScenarioObservation("cross_launch", cells, frozenset()), uavs, ugvs, EnergyServices(model.energy), selected_objectives(config), model, 1)
        with patch.object(ThreeLayerScheduler, "_plan_step", cross_plan):
            individual = RollingMultiTaskAlgorithm().solve(problem)
        model.validate_individual(individual, list(uavs), list(ugvs), list(cells))
        search = next(g for g in individual.genes if g.task_id == "S1")
        self.assertAlmostEqual(search.start_time_min, 0)
        self.assertLess(search.end_time_min, 2)

    def test_complete_future_and_input_immutability(self):
        """功能：检查所有任务唯一编码、末尾独立回收和输入不被修改。
        参数：无。
        返回：断言结果。
        调用位置：结构回归测试。
        """
        config = build_config()
        nodes = {"A": Point(0, 0), "B": Point(2, 0)}
        model = PlanningModel(RoadNetwork(nodes, [RoadEdge("A", "B", 2)]), AirPathPlanner([], 0), StructuralEnergyEstimator(), config)
        cells = tuple(SearchCell(f"C{i}", Point(0.1*i, 0.2), 1, "point_search") for i in range(8))
        uavs = tuple(UAVState(f"UAV-{i}", nodes["A"], 300, landed_on_ugv_id="UGV-1") for i in range(1, 5))
        ugvs = (UGVState("UGV-1", "A"), UGVState("UGV-2", "B"))
        before = deepcopy((uavs, ugvs))
        problem = PlanningInput(UnifiedChromosome(()), ScenarioObservation("small", cells, frozenset()), uavs, ugvs, EnergyServices(model.energy), selected_objectives(config), model, 1, "initial")
        individual = RollingMultiTaskAlgorithm().solve(problem)
        model.validate_individual(individual, list(uavs), list(ugvs), list(cells))
        self.assertFalse(individual.unassigned_task_ids)
        searches = [g for g in individual.genes if g.action in {"execute", "assist"}]
        self.assertEqual(len(searches), 8)
        self.assertGreater(max(g.stage for g in searches), 0)
        self.assertTrue(all(g.end_time_min > g.start_time_min for g in searches))
        self.assertTrue(any(g.action == "recover" for g in individual.genes))
        self.assertFalse(any(g.action == "charge" for g in individual.genes))
        self.assertEqual((uavs, ugvs), before)
        self.assertGreater(evaluate_individual(individual)["mission_completion_time_min"], 0)

    def test_selected_objective_reaches_algorithm(self):
        """功能：检验自定义权重按统一接口传递并用于候选评分。
        参数：无。
        返回：断言结果。
        调用位置：算法注入回归测试。
        """
        nodes = {"A": Point(0, 0)}
        config = build_config(objective_weights=(("uav_energy_wh", 3),))
        scheduler = ThreeLayerScheduler(RoadNetwork(nodes, []), AirPathPlanner([], 0), StructuralEnergyEstimator(), config)
        ugv = UGVState("UGV-1", "A")
        self.assertAlmostEqual(scheduler._score_metrics(5, 100, 0, ugv, ("A",)), 0.3)


@unittest.skipUnless(ENERGY_RUNTIME_AVAILABLE, "缺少真实网络权重")
class EventExecutionTests(unittest.TestCase):
    def test_unknown_road_discovery_is_shared_before_both_vehicles_replan(self):
        """功能：默认未知真值下，两车在发现共享后绕行，规划接口不接收真值标记。
        参数：无。
        返回：检查时间顺序、公共快照和真实道路轨迹。
        调用位置：真实网络未知道路集成测试。
        """
        class DrivingAlgorithm:
            name = "unknown_road_test"

            def __init__(self):
                self.snapshots = []

            def solve(self, problem):
                self.snapshots.append((problem.decision_time_min, problem.scenario.known_blocked_edges))
                assert not any(edge.blocked for edge in problem.model.road.edges.values())
                genes = [g for g in problem.individual.genes if g.committed]
                for vehicle in problem.ugvs:
                    if vehicle.node_id != "B":
                        genes.append(ChromosomeGene(f"drive-{vehicle.ugv_id}", "DRIVE", "ground_support", "", vehicle.ugv_id, 1, "drive", target_node="B", end_time_min=vehicle.available_time_min+1))
                return UnifiedChromosome(tuple(genes), self.name, tuple(c.cell_id for c in problem.scenario.cells))

        algorithm = DrivingAlgorithm()
        sim = SearchRescueSimulation(build_config(max_rounds=15), algorithm=algorithm)
        nodes = {"A": Point(0, 0), "B": Point(.1, 0), "C": Point(.05, .1)}
        edges = [RoadEdge("A", "B", .1, blocked=True), RoadEdge("A", "C", .12), RoadEdge("C", "B", .12)]
        sim.scenario.nodes, sim.scenario.edges = nodes, edges
        sim.scenario.cells = [SearchCell("T", Point(.1, .05), 1, "point_search")]
        sim.scenario.victims, sim.scenario.no_fly_zones = {}, []
        sim.scenario.uavs = [UAVState(f"UAV-{i}", nodes["A"], 300, landed_on_ugv_id="UGV-1") for i in range(1, 5)]
        sim.scenario.ugvs = [UGVState(f"UGV-{i}", "A", route_history=["A"]) for i in (1, 2)]
        sim.hidden_obstacles = {("A", "B")}
        sim.road, sim.air = RoadNetwork(nodes, edges), AirPathPlanner([], 0)
        sim.scheduler = ThreeLayerScheduler(sim.road, sim.air, sim.energy, sim.config, algorithm=algorithm, vehicle_energy=sim.vehicle_energy)
        sim.path_history = {u.uav_id: [u.position] for u in sim.scenario.uavs}
        result = sim.run()
        self.assertFalse(algorithm.snapshots[0][1])
        discovery = next(e for e in result["events"] if e["event"] == "obstacle_discovered")
        self.assertEqual(discovery["source"], "ugv_arrival")
        self.assertGreater(discovery["time_min"], 0)
        self.assertTrue(any(e["event"] == "obstacle_shared" for e in result["events"]))
        self.assertTrue(all(not known for time, known in algorithm.snapshots if time < discovery["time_min"]))
        self.assertTrue(any(("A", "B") in known for time, known in algorithm.snapshots if time >= discovery["time_min"]))
        self.assertEqual(result["ugv_routes"]["UGV-1"], ["A", "C", "B"])
        self.assertEqual(result["ugv_routes"]["UGV-2"], ["A", "C", "B"])
        observations = [e for e in result["events"] if e["event"] == "ugv_energy_observation"]
        self.assertTrue(observations)
        self.assertTrue(all(e.get("replan_reason") is None for e in observations))
        self.assertTrue(all(0 < e["window_duration_s"] <= 5 for e in observations))
        for actor in {e["actor"] for e in observations}:
            counts = [e["rls_update_count"] for e in observations if e["actor"] == actor]
            self.assertEqual(counts, list(range(1,len(counts)+1)))

    def test_recovery_can_land_while_another_uav_is_charging(self):
        """功能：车辆充电接口忙时，另一架 UAV 仍可独立落车。
        参数：无。
        返回：检查回收发生在充电结束之前且不消耗长时间悬停电量。
        调用位置：并发充电与独立回收回归测试。
        """
        class ChargingAndRecovery:
            name = "charging_and_recovery_test"

            def solve(self, problem):
                if problem.individual.genes:
                    return problem.individual
                genes = []
                for uav in problem.uavs:
                    if uav.uav_id in problem.unavailable_uav_ids:
                        continue
                    values = dict(gene_id=f"{problem.round_index}-{uav.uav_id}", uav_id=uav.uav_id, ugv_id="UGV-1", sequence=1, stage=0, target_node="A", start_time_min=uav.available_time_min)
                    if uav.uav_id == "UAV-1" and problem.round_index == 1:
                        genes.append(ChromosomeGene(task_id="CHARGE", task_type="charge_rendezvous", action="charge", end_time_min=uav.available_time_min + 12, charge_minutes=12, charge_target_wh=300, **values))
                    elif uav.uav_id == "UAV-2" and problem.scenario.cells:
                        genes.append(ChromosomeGene(task_id="T1", task_type="point_search", action="execute", end_time_min=uav.available_time_min + 1, **values))
                        recovery_values = values | {"gene_id": f"recover-{uav.uav_id}", "sequence": 2, "start_time_min": uav.available_time_min+1}
                        genes.append(ChromosomeGene(task_id="RECOVER", task_type="recovery", action="recover", end_time_min=uav.available_time_min+2, **recovery_values))
                    elif uav.uav_id == "UAV-2" and uav.airborne:
                        genes.append(ChromosomeGene(task_id="RECOVER", task_type="recovery", action="recover", end_time_min=uav.available_time_min + 1, **values))
                return UnifiedChromosome(tuple(genes), self.name)

        sim = SearchRescueSimulation(build_config(max_rounds=15), algorithm=ChargingAndRecovery())
        nodes = {"A": Point(0, 0), "B": Point(.5, 0)}
        sim.scenario.nodes, sim.scenario.edges, sim.scenario.no_fly_zones = nodes, [RoadEdge("A", "B", .5)], []
        sim.scenario.cells = [SearchCell("T1", Point(.05, .05), 1, "point_search", check_delay_min=.1)]
        sim.scenario.victims = {"V1": Point(.05, .05)}
        sim.scenario.uavs = [UAVState(f"UAV-{i}", nodes["A"], 160, airborne=(i == 2), energy_history=[(0, 160)], landed_on_ugv_id=None if i == 2 else "UGV-1") for i in range(1, 5)]
        sim.scenario.ugvs = [UGVState("UGV-1", "A", route_history=["A"]), UGVState("UGV-2", "B", route_history=["B"])]
        sim.road, sim.air = RoadNetwork(nodes, sim.scenario.edges), AirPathPlanner([], 0)
        sim.hidden_obstacles = set()
        sim.scheduler = ThreeLayerScheduler(sim.road, sim.air, sim.energy, sim.config, algorithm=ChargingAndRecovery(), vehicle_energy=sim.vehicle_energy)
        sim.path_history = {u.uav_id: [u.position] for u in sim.scenario.uavs}
        result = sim.run()
        landing = next(e for e in result["events"] if e["event"] == "uav_landing" and e["actor"] == "UAV-2")
        charging = next(e for e in result["events"] if e["event"] == "uav_charge")
        self.assertLess(landing["time_min"], charging["time_min"])
        self.assertTrue(result["all_uavs_recovered"])
        self.assertTrue(result["safety_reserve_satisfied"])

    def test_small_real_network_mission_completes_and_replans(self):
        """功能：检查真实网络下事件执行、连续搜索、最终回收和两个完成时间。
        参数：无。
        返回：断言结果。
        调用位置：事件执行集成测试。
        """
        sim = SearchRescueSimulation(build_config(max_rounds=50, wind_speed_amplitude_mps=0, wind_direction_amplitude_deg=0))
        nodes = {"A": Point(0, 0), "B": Point(0.5, 0)}
        sim.scenario.nodes, sim.scenario.edges, sim.scenario.no_fly_zones = nodes, [RoadEdge("A", "B", .5)], []
        sim.scenario.cells = [SearchCell(f"T{i}", Point(.05*i, .1), 1, "point_search", check_delay_min=.1) for i in range(6)]
        sim.scenario.victims = {"V1": Point(.1, .1)}
        sim.scenario.uavs = [UAVState(f"UAV-{i}", nodes["A"], 300, energy_history=[(0, 300)], landed_on_ugv_id="UGV-1") for i in range(1, 5)]
        sim.scenario.ugvs = [UGVState("UGV-1", "A", route_history=["A"]), UGVState("UGV-2", "B", route_history=["B"])]
        sim.road, sim.air = RoadNetwork(nodes, sim.scenario.edges), AirPathPlanner([], 0)
        sim.hidden_obstacles = set()
        sim.scheduler = ThreeLayerScheduler(sim.road, sim.air, sim.energy, sim.config, vehicle_energy=sim.vehicle_energy)
        sim.path_history = {u.uav_id: [u.position] for u in sim.scenario.uavs}
        original_plan = sim.scheduler.plan_round
        idle_airborne_decisions = []
        def verify_escape_commitment(round_index, observed_uavs, observed_ugvs, cells):
            idle_airborne = [u for u in observed_uavs if u.airborne and u.uav_id not in sim.scheduler.unavailable_uav_ids]
            if idle_airborne:
                idle_airborne_decisions.append(round_index)
                self.assertTrue(sim.scheduler.recovery_commitments, "搜索完成后的回收预算不能随动作出队而消失")
            return original_plan(round_index, observed_uavs, observed_ugvs, cells)
        solver_clock = count()
        with patch.object(sim.scheduler, "plan_round", side_effect=verify_escape_commitment), patch("src.execution.perf_counter", side_effect=lambda: next(solver_clock)*60.0):
            result = sim.run()
        self.assertFalse(any("resource_changed" in e.get("reasons", []) for e in result["events"] if e["event"] == "replanning_triggered"))
        json.dumps(result, ensure_ascii=False, allow_nan=False)
        self.assertTrue(result["all_search_tasks_completed"])
        self.assertTrue(result["all_uavs_recovered"])
        self.assertTrue(result["safety_reserve_satisfied"])
        self.assertIsNotNone(result["all_victims_found_time_min"])
        self.assertGreaterEqual(result["mission_completion_time_min"], result["all_victims_found_time_min"])
        self.assertEqual(sum(row["new_cells"] for row in result["round_metrics"]), 6)
        searches = [e for e in result["events"] if e["event"] == "uav_search"]
        self.assertEqual(len({e["cell_id"] for e in searches}), 6)
        self.assertFalse(any(e["event"] == "uav_charge" for e in result["events"]))
        self.assertTrue(sim.energy.adapter.rls_context)
        barriers = [e for e in result["events"] if e["event"] == "planning_completed"]
        self.assertTrue(any(e["event"] == "planner_barrier_wait" for e in result["events"]))
        for barrier in barriers:
            self.assertEqual(barrier["wall_seconds"], 60)
            self.assertFalse(any(barrier["started_time_min"] < e["time_min"] < barrier["time_min"] for e in result["events"] if e["event"] == "chromosome_action_started"))
        observations = [e for e in result["events"] if e["event"] == "uav_energy_observation"]
        self.assertTrue(observations)
        first_search = min(e["time_min"] for e in searches)
        self.assertTrue(any(e["time_min"] < first_search for e in observations))
        self.assertTrue(all(0 < e["window_duration_s"] <= 5.000001 for e in observations))
        self.assertTrue(all(e["remaining_upper_wh"] >= e["remaining_mean_wh"] >= 0 for e in observations))
        self.assertTrue(any(e["remaining_mean_wh"] > 0 for e in observations))
        for actor in {e["actor"] for e in observations}:
            counts = [e["rls_update_count"] for e in observations if e["actor"] == actor]
            self.assertEqual(counts, list(range(1, len(counts)+1)))
        self.assertLess(len(result["planning_history"]), len(observations))
        times = [row["decision_time_min"] for row in result["chromosome_history"]]
        self.assertEqual(len(times), len(set(times)), "同一时刻事件应合并后只求解一次")
        self.assertEqual(result["planning_history"][0]["known_blocked_edges"], [])
        self.assertEqual(result["planning_history"][0]["phase"], "initial")
        self.assertTrue(all(row["phase"] == "rolling" for row in result["planning_history"][1:]))
        discovery = next(e for e in result["events"] if e["event"] == "victim_found")
        self.assertTrue(any(e["cell_id"] == discovery["cell_id"] and e["time_min"] == discovery["time_min"] for e in searches))
        from src.visualization import _save_motion_gif
        from PIL import Image
        with TemporaryDirectory() as directory:
            output = Path(directory) / "motion.gif"
            _save_motion_gif(sim.scenario, result, output)
            with Image.open(output) as gif:
                self.assertGreater(gif.n_frames, 1)
                self.assertGreaterEqual(gif.width, 1200)
                self.assertGreaterEqual(gif.height, 750)


if __name__ == "__main__":
    unittest.main()
