# _*_coding:UTF-8_*
"""
开发者: NBT
开发时间: 2026-11-10
文件名: rolling.py
功能说明: 实现完整未来个体优化、动态任务分配、回收选择及部分充电策略
版本号：2.0
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, replace
import random
from time import perf_counter
from typing import Protocol
from copy import deepcopy
from statistics import NormalDist
from math import exp
from ..problem_model import PlanningModel, PlanningInput, PlanningAlgorithm, EnergyServices, ScenarioObservation, selected_objectives, search_priority_weights, evaluate_individual, weighted_objective

from config import SimulationConfig
from ..models import ChromosomeGene, EnergyEstimate, EvaluationRecord, SearchCell, UAVState, UAVTaskPlan, UGVGroupPlan, UGVState, UnifiedChromosome
from ..planning import AirPathPlanner, EnergyEstimator, RoadNetwork, path_length


class TaskAllocator(Protocol):
    """功能：定义可替换的 UAV-UGV-任务分配接口。
    参数：由具体分配器实现 allocate 方法。
    返回：UAV 到动态 UGV 和任务的匹配结果。
    调用位置：ThreeLayerScheduler 第一层调度。
    """

    name: str

    def allocate(self, scheduler: "ThreeLayerScheduler", uavs: list[UAVState], ugvs: list[UGVState], cells: list[SearchCell]) -> dict[str, tuple[str, SearchCell]]:
        ...


class GreedyTaskAllocator:
    """功能：按增量代价和任务优先级执行当前版本的贪心分配。
    参数：无，具体评价使用 ThreeLayerScheduler 的路径和能量接口。
    返回：UAV 编号到动态 UGV 和任务的匹配字典。
    调用位置：ThreeLayerScheduler 默认分配器。
    """

    name = "greedy"

    def candidate_table(self, scheduler: "ThreeLayerScheduler", uavs: list[UAVState], ugvs: list[UGVState], cells: list[SearchCell]) -> list[tuple[float, str, str, SearchCell]]:
        """功能：生成所有满足道路和能量约束的 UAV-UGV-任务候选。
        参数：scheduler 为当前规划上下文，其余参数为动态资源和剩余任务。
        返回：候选代价、UAV、UGV 和任务组成的列表。
        调用位置：贪心、ALNS 和对比算法分配器。
        """

        candidates: list[tuple[float, str, str, SearchCell]] = []
        deferred_cells: list[SearchCell] = []
        minimum_task_count = min((uav.search_task_count for uav in uavs), default=0)
        if len(cells) > scheduler.config.allocation_candidate_task_limit:
            # 高优先级任务与每架UAV的邻近任务共同进入候选，避免全局截断让偏远UAV长期无任务可选。
            ranked = sorted(
                cells,
                key=lambda cell: (
                    0 if getattr(scheduler, "time_only", False) else -cell.priority,
                    min(uav.position.distance_to(cell.center) for uav in uavs) if uavs else float("inf"),
                    cell.cell_id,
                ),
            )
            candidate_limit = scheduler.config.allocation_candidate_task_limit
            selected: list[SearchCell] = []
            selected_ids: set[str] = set()
            local_quota = max(1, min(2, candidate_limit // max(1, len(uavs))))
            for uav in sorted(uavs, key=lambda item: (0 if getattr(scheduler, "time_only", False) else item.search_task_count, item.uav_id)):
                nearest = sorted(cells, key=lambda cell: (uav.position.distance_to(cell.center), 0 if getattr(scheduler, "time_only", False) else -cell.priority, cell.cell_id))
                added = 0
                for cell in nearest:
                    if cell.cell_id in selected_ids:
                        continue
                    selected.append(cell)
                    selected_ids.add(cell.cell_id)
                    added += 1
                    if added == local_quota or len(selected) == candidate_limit:
                        break
                if len(selected) == candidate_limit:
                    break
            for cell in ranked:
                if len(selected) == candidate_limit:
                    break
                if cell.cell_id not in selected_ids:
                    selected.append(cell)
                    selected_ids.add(cell.cell_id)
            deferred_cells = [cell for cell in ranked if cell.cell_id not in selected_ids]
            cells = selected
        # 车辆到达时刻决定备用回收的悬停能耗，因此逐个 UAV-任务-UGV 评价。
        for uav in uavs:
            if uav.battery_wh <= scheduler.config.uav_reserve_wh + 1e-7:
                # 没有可用动作预算时直接交给补能链，不重复推理必然不可行的搜索。
                continue
            for cell in cells:
                mission = scheduler._mission_path(cell)
                if not mission:
                    continue
                node_ids = sorted(scheduler.road.nodes, key=lambda node: scheduler.road.nodes[node].distance_to(mission[-1]))[:scheduler.config.allocation_candidate_node_limit]
                for ugv in ugvs:
                    values = []
                    allowed_nodes = [ugv.node_id] if getattr(scheduler, "complete_encoding", False) else ([scheduler.locked_ugv_targets[ugv.ugv_id]] if ugv.ugv_id in scheduler.locked_ugv_targets else node_ids)
                    for node_id in allowed_nodes:
                        road_path = scheduler.road.shortest_path(ugv.node_id, node_id)
                        if road_path:
                            flight, estimate = scheduler._task_with_escape_budget(uav, cell, mission, node_id, ugv)
                            if uav.battery_wh - scheduler.config.uav_reserve_wh + 1e-7 >= estimate.upper_wh:
                                duration = scheduler._task_duration(cell, uav, land=False) + path_length(flight.full_path) / scheduler.config.uav_speed_kmh * 60.0
                                recover_flight = scheduler.air.plan_flight(flight.full_path[-1], (scheduler.road.nodes[node_id],), scheduler.road.nodes[node_id], airborne=True)
                                recovery_end = max(uav.available_time_min + duration + path_length(recover_flight.full_path) / scheduler.config.uav_speed_kmh * 60, scheduler._ugv_arrival_time(ugv, node_id, road_path)) + scheduler.config.uav_takeoff_landing_min / 2
                                values.append(scheduler._score_metrics(recovery_end, estimate.mean_wh, scheduler.road.route_length(road_path), ugv, road_path, air_km=path_length(flight.full_path)+path_length(recover_flight.full_path), margin=uav.battery_wh-scheduler.config.uav_reserve_wh-estimate.upper_wh, search_cost=duration/max(0.001,cell.priority), confidence=scheduler._task_confidence(uav, estimate)))
                    if values:
                        task_gap = max(0, uav.search_task_count - minimum_task_count)
                        balance_penalty = scheduler.config.task_balance_weight * task_gap**2
                        cost = min(values)
                        candidates.append((cost, uav.uav_id, ugv.ugv_id, cell))
        if not candidates and deferred_cells and not getattr(scheduler, "complete_encoding", False):
            return self.candidate_table(scheduler, uavs, ugvs, deferred_cells)
        if candidates and len(scheduler.objectives) > 1:
            count_by_uav = {uav.uav_id: uav.search_task_count for uav in uavs}
            feasible_minimum = min(count_by_uav[uav_id] for _, uav_id, _, _ in candidates)
            allowed_maximum = feasible_minimum + scheduler.config.task_balance_candidate_gap
            balanced_candidates = [candidate for candidate in candidates if count_by_uav[candidate[1]] <= allowed_maximum]
            if len(uavs) > 1:
                total_task_count = len(cells) + sum(count_by_uav.values())
                average_ceiling = (total_task_count + len(uavs) - 1) // len(uavs)
                soft_quota = average_ceiling + scheduler.config.task_balance_quota_slack
                within_quota = [candidate for candidate in balanced_candidates if count_by_uav[candidate[1]] < soft_quota]
                balanced_candidates = within_quota or balanced_candidates
            candidates = balanced_candidates or candidates
        return sorted(candidates, key=lambda item: (item[0], item[1], item[3].cell_id))

    @staticmethod
    def select_greedy(candidates: list[tuple[float, str, str, SearchCell]], limit: int, task_counts: dict[str, int] | None = None) -> dict[str, tuple[str, SearchCell]]:
        """功能：从候选表中选择 UAV 与任务均不重复的贪心匹配。
        参数：candidates 为可行候选，limit 为最多分配的 UAV 数量。
        返回：UAV 到动态 UGV 和任务的匹配字典。
        调用位置：GreedyTaskAllocator 和 ALNSTaskAllocator。
        """

        assignments: dict[str, tuple[str, SearchCell]] = {}
        used_cells: set[str] = set()
        loads = task_counts or {}
        for _, uav_id, ugv_id, cell in sorted(candidates, key=lambda item: (loads.get(item[1], 0), item[0], item[1], item[3].cell_id)):
            if uav_id in assignments or cell.cell_id in used_cells:
                continue
            assignments[uav_id] = (ugv_id, cell)
            used_cells.add(cell.cell_id)
            if len(assignments) == limit:
                break
        return assignments

    def allocate(self, scheduler: "ThreeLayerScheduler", uavs: list[UAVState], ugvs: list[UGVState], cells: list[SearchCell]) -> dict[str, tuple[str, SearchCell]]:
        """功能：枚举可行组合后逐个选择代价最小的唯一 UAV 和任务。
        参数：scheduler 为路径和能量评价上下文，uavs、ugvs、cells 为当前状态。
        返回：UAV 编号到动态 UGV 和任务的匹配结果。
        调用位置：ThreeLayerScheduler.plan_round。
        """

        task_counts = {uav.uav_id: (0 if len(scheduler.objectives) == 1 else uav.search_task_count) for uav in uavs}
        return self.select_greedy(self.candidate_table(scheduler, uavs, ugvs, cells), min(len(uavs), len(cells)), task_counts)


class ALNSTaskAllocator(GreedyTaskAllocator):
    """功能：执行风险感知滚动耦合自适应大邻域搜索分配。
    参数：无，迭代次数、破坏比例和随机种子来自调度配置。
    返回：经过破坏、修复和接受规则筛选的动态分配结果。
    调用位置：ThreeLayerScheduler 每轮滚动规划。
    """

    name = "rh_cn_alns"

    def _objective(self, assignment: dict[str, tuple[str, SearchCell]], cost_map: dict[tuple[str, str, str], float], task_counts: dict[str, int], task_count: int, balance_weight: float, time_only: bool = False) -> float | tuple:
        """功能：计算 ALNS 分配的风险优先目标。
        参数：assignment 为当前匹配，cost_map 为候选代价，task_counts 和 task_count 为当前任务负载。
        返回：越小越好的分配目标值。
        调用位置：ALNSTaskAllocator.allocate。
        """

        costs = [cost_map[(uav_id, ugv_id, cell.cell_id)] for uav_id, (ugv_id, cell) in assignment.items()]
        if time_only:
            # 任务必须安排作为可行性排序，同等可行数量只比较并发完成的最晚时刻。
            return (max(0, task_count-len(assignment)), max(costs, default=0.0) if self.aggregate_max else sum(costs))
        value = sum(costs)
        # 用分配后的累计负载平方和显式抑制“赢家效应”，不以优先级重复奖励候选代价。
        value += balance_weight * sum(2 * task_counts.get(uav_id, 0) + 1 for uav_id in assignment)
        # 未安排任务的惩罚使搜索优先扩大安全可执行任务集合。
        value += 25.0 * max(0, task_count - len(assignment))
        return value

    def allocate(self, scheduler: "ThreeLayerScheduler", uavs: list[UAVState], ugvs: list[UGVState], cells: list[SearchCell]) -> dict[str, tuple[str, SearchCell]]:
        """功能：以贪心解为初始解执行自适应破坏—修复迭代。
        参数：scheduler 为当前滚动规划上下文，其余参数为动态资源和剩余任务。
        返回：当前计算预算内的最好可行任务分配。
        调用位置：ThreeLayerScheduler.plan_round。
        """

        candidates = self.candidate_table(scheduler, uavs, ugvs, cells)
        if not candidates:
            return {}
        limit = min(len(uavs), len(cells))
        cost_map = {(uav_id, ugv_id, cell.cell_id): cost for cost, uav_id, ugv_id, cell in candidates}
        by_cell: dict[str, list[tuple[float, str, str, SearchCell]]] = defaultdict(list)
        for candidate in candidates:
            by_cell[candidate[3].cell_id].append(candidate)
        self.aggregate_max = scheduler.objectives[0].name in {"mission_completion_time_min", "reserve_margin_wh"}
        time_only = len(scheduler.objectives) == 1
        task_counts = {uav.uav_id: (0 if time_only else uav.search_task_count) for uav in uavs}
        current = self.select_greedy(candidates, limit, task_counts)
        # 零任务 UAV 先获得一次可行任务，避免 ALNS 在代价相近时长期复用少数 UAV。
        # 这是参与度硬优先级，仍然只从已经通过能耗、道路和回收预算筛选的候选中选择。
        inactive = [] if time_only else sorted((uav for uav in uavs if uav.search_task_count == 0), key=lambda item: item.uav_id)
        mandatory: dict[str, tuple[str, SearchCell]] = {}
        used_cells: set[str] = set()
        for uav in inactive:
            options = sorted(
                (candidate for candidate in candidates if candidate[1] == uav.uav_id and candidate[3].cell_id not in used_cells),
                key=lambda item: (item[0], item[2], item[3].cell_id),
            )
            if not options:
                continue
            _, uav_id, ugv_id, cell = options[0]
            mandatory[uav_id] = (ugv_id, cell)
            used_cells.add(cell.cell_id)
        if mandatory:
            residual_candidates = [candidate for candidate in candidates if candidate[1] not in mandatory and candidate[3].cell_id not in used_cells]
            residual = self.select_greedy(residual_candidates, max(0, limit - len(mandatory)), task_counts)
            current = {**mandatory, **residual}
        best = dict(current)
        best_value = self._objective(best, cost_map, task_counts, len(cells), scheduler.config.task_balance_weight, time_only)
        current_value = best_value
        rng = random.Random(scheduler.config.random_seed + len(cells) + len(scheduler.evaluation_network.records))
        weights = {"random": 1.0, "worst": 1.0, "spatial": 1.0}
        scores = {key: 0.0 for key in weights}
        uses = {key: 0 for key in weights}
        iterations = max(1, int(scheduler.config.alns_iterations))
        remove_count = max(1, int(round(max(1, len(current)) * scheduler.config.alns_destroy_fraction)))
        for _ in range(iterations):
            operator = rng.choices(list(weights), weights=list(weights.values()), k=1)[0]
            trial = dict(current)
            if not trial:
                break
            if operator == "worst":
                victims = sorted(trial, key=lambda key: cost_map[(key, trial[key][0], trial[key][1].cell_id)], reverse=True)[:remove_count]
            elif operator == "spatial":
                anchor = rng.choice(list(trial))
                anchor_cell = trial[anchor][1]
                victims = sorted(trial, key=lambda key: trial[key][1].center.distance_to(anchor_cell.center))[:remove_count]
            else:
                victims = rng.sample(list(trial), min(remove_count, len(trial)))
            for key in victims:
                trial.pop(key)
            # 遗憾值修复允许引入未选任务，避免只在初始任务集合内重排。
            while len(trial) < limit:
                used_cells = {cell.cell_id for _, cell in trial.values()}
                choices = []
                for cell_id, items in by_cell.items():
                    if cell_id in used_cells:
                        continue
                    options = sorted((item for item in items if item[1] not in trial), key=lambda item: (task_counts.get(item[1], 0), item[0]))
                    if options:
                        best_cost = options[0][0]
                        regret = (options[1][0] - best_cost) if len(options) > 1 else 25.0
                        choices.append((regret, -best_cost, options[0]))
                if not choices:
                    break
                _, _, choice = max(choices, key=lambda item: item[:2])
                trial[choice[1]] = (choice[2], choice[3])
            trial = dict(list(trial.items())[:limit])
            trial_value = self._objective(trial, cost_map, task_counts, len(cells), scheduler.config.task_balance_weight, time_only)
            temperature = max(0.05, 1.0 - _ / max(1, iterations))
            accepted = trial_value <= current_value or rng.random() < temperature * 0.08
            uses[operator] += 1
            if accepted:
                current, current_value = trial, trial_value
                scores[operator] += 2.0 if trial_value < best_value else 1.0
            if trial_value < best_value:
                best, best_value = dict(trial), trial_value
                scores[operator] += 4.0
            if uses[operator] and uses[operator] % 4 == 0:
                weights[operator] = 0.7 * weights[operator] + 0.3 * max(0.2, scores[operator] / uses[operator])
        return best


class EvaluationNetwork:
    """功能：保存任务组合到动态充电汇合点的候选评价边。
    参数：无，记录由调度器逐轮加入。
    返回：可导出的评价网络对象。
    调用位置：ThreeLayerScheduler 候选方案评估阶段。
    """

    def __init__(self) -> None:
        """功能：初始化候选评价记录和有向边容器。
        参数：无。
        返回：无。
        调用位置：ThreeLayerScheduler 初始化阶段。
        """

        self.records: list[EvaluationRecord] = []
        self.edges: dict[str, list[dict[str, object]]] = defaultdict(list)

    def add(self, record: EvaluationRecord, task_ids: list[str]) -> None:
        """功能：加入一条任务组合到汇合节点的评价边。
        参数：record 为评价结果，task_ids 为任务编号列表。
        返回：无。
        调用位置：汇合节点枚举循环。
        """

        self.records.append(record)
        source = f"round_{record.round_index}:{record.ugv_id}:{','.join(task_ids)}"
        self.edges[source].append({"target": record.rendezvous_node, "feasible": record.feasible, "score": record.score, "max_energy_upper_wh": record.max_energy_upper_wh, "min_energy_margin_wh": record.min_energy_margin_wh, "confidence": record.confidence, "reason": record.reason})

    def summary(self) -> dict[str, object]:
        """功能：汇总候选数量、可行率和全部评价边。
        参数：无。
        返回：JSON 可序列化的评价网络摘要。
        调用位置：仿真结果导出。
        """

        feasible_count = sum(record.feasible for record in self.records)
        return {"candidate_count": len(self.records), "feasible_count": feasible_count, "feasible_ratio": feasible_count / max(1, len(self.records)), "edges": dict(self.edges), "records": [asdict(record) for record in self.records]}


class ThreeLayerScheduler(PlanningModel):
    """功能：联合执行动态资源分配、路径能量评价和充电汇合调度。
    参数：道路、空域、能量评估器、配置和可替换任务分配器。
    返回：四类任务统一调度器。
    调用位置：SearchRescueSimulation 每个滚动轮次。
    """

    def __init__(self, road: RoadNetwork, air: AirPathPlanner, energy: EnergyEstimator, config: SimulationConfig, allocator: TaskAllocator | None = None, algorithm: PlanningAlgorithm | None = None, vehicle_energy: object | None = None) -> None:
        """功能：绑定规划依赖并设置默认贪心分配器。
        参数：road、air、energy、config 为规划依赖，allocator 可替换分配算法。
        返回：无。
        调用位置：SearchRescueSimulation 初始化阶段。
        """

        self.road, self.air, self.energy, self.config = road, air, energy, config
        self.allocator = allocator or ALNSTaskAllocator()
        self.evaluation_network = EvaluationNetwork()
        self.planning_seconds_total = 0.0
        self.last_planning_seconds = 0.0
        self.solver_work_units = 0.0
        if algorithm is None and allocator is None:
            from .hierarchical import HierarchicalPlanningAlgorithm
            algorithm = HierarchicalPlanningAlgorithm(config, policy_device=config.energy_model_device)
        self.algorithm = algorithm or RollingMultiTaskAlgorithm(self.allocator)
        self.vehicle_energy = vehicle_energy
        self.objectives = selected_objectives(config)
        self.last_individual = UnifiedChromosome((), self.algorithm.name)
        self.planning_history: list[dict[str, object]] = []
        self.locked_ugv_targets: dict[str, str] = {}

    @property
    def time_only(self) -> bool:
        """功能：判定是否只优化任务及回收完成时间。
        参数：无，读取当前所选指标。
        返回：是否关闭负载和参与度等隐含目标。
        调用位置：候选筛选、初解与ALNS修复。
        """
        return {spec.name for spec in self.objectives if spec.weight > 0} == {"mission_completion_time_min"}

    def _task_confidence(self, uav: UAVState, energy: EnergyEstimate) -> float:
        """功能：给出当前能量约束的正态近似满足概率。
        参数：uav 为电量状态，energy 为包含逃逸预算的预测。
        返回：概率；它不代表人员检测成功概率或全任务联合保证。
        调用位置：候选多目标评价。
        """

        return NormalDist().cdf((uav.battery_wh - self.config.uav_reserve_wh - energy.mean_wh) / max(energy.std_wh, 1e-9))

    def _score_metrics(self, completion: float, uav_energy: float, road_distance: float, ugv: UGVState, road_path: tuple[str, ...], *, charge_count: float = 0.0, wait: float = 0.0, confidence: float | None = None, air_km=0.0, margin=0.0, search_cost=None) -> float:
        """功能：使用建模层指标和用户权重评价局部候选。
        参数：完成时刻、空中耗能、道路里程、车辆和候选道路路径。
        返回：加权无量纲代价。
        调用位置：搜索分配、回收节点与充电时长比较。
        """

        # 唯一时间目标无需为被拒绝的候选计算车辆能耗；最终每条drive基因仍调用车辆网络。
        vehicle = self.vehicle_energy.estimate_route(ugv.ugv_id, self.road, road_path, self.config.ugv_speed_kmh, self.config.confidence) if self.vehicle_energy is not None and any(s.name == "total_energy_wh" and s.weight > 0 for s in self.objectives) else EnergyEstimate(0, 0, 0)
        metrics = {
            "charging_wait_time_min": wait, "total_energy_wh": uav_energy + vehicle.mean_wh,
            "mission_completion_time_min": completion, "search_completion_time_min": completion,
            "priority_weighted_search_completion_time_min": completion if search_cost is None else search_cost,
            "reserve_margin_wh": margin, "combined_distance_km": air_km + road_distance,
            "ugv_path_km": road_distance, "uav_energy_wh": uav_energy,
            "uav_charge_count": charge_count, "task_confidence": self.config.confidence if confidence is None else confidence,
        }
        return weighted_objective(metrics, self.objectives)

    def choose_charge_target(self, uav: UAVState, ugv: UGVState, node_id: str, arrival: float, battery: float, cells: list[SearchCell]) -> float:
        """功能：比较未来一至多项连续任务的补能量，充电量为决策变量。
        参数：当前机车、落点时刻、预测落点电量及剩余任务。
        返回：支持所选安全任务串的目标电量，不超过容量。
        调用位置：回收与部分充电候选生成。
        """

        capacity = self.config.uav_capacity_wh(uav.uav_id)
        proxy = replace(uav, position=self.road.nodes[node_id], airborne=False, available_time_min=arrival, battery_wh=capacity)
        vehicle = replace(ugv, node_id=node_id, available_time_min=arrival, node_arrival_time_min=arrival)
        remaining = list(cells)
        consumed_upper = consumed_mean = duration = 0.0
        candidates = []
        for length in range(1, self.config.future_tasks_per_sortie + 1):
            options = []
            nearby = sorted(remaining, key=lambda cell: proxy.position.distance_to(cell.center))[:min(4, self.config.allocation_candidate_task_limit)]
            for cell in nearby:
                mission = self._mission_path(cell)
                if not mission:
                    continue
                recovery_nodes = list(dict.fromkeys([node_id, *sorted(self.road.nodes, key=lambda key: self.road.nodes[key].distance_to(mission[-1]))[:min(6, self.config.allocation_candidate_node_limit)]]))
                budgets = [self._task_with_escape_budget(proxy, cell, mission, recovery_node, vehicle) for recovery_node in recovery_nodes if self.road.shortest_path(vehicle.node_id, recovery_node)]
                if not budgets:
                    continue
                flight, budget = min(budgets, key=lambda item: item[1].upper_wh)
                target = self.config.uav_reserve_wh + consumed_upper + budget.upper_wh
                if target > capacity + 1e-8:
                    continue
                own = self.energy.estimate_path(flight.full_path, self._task_duration(cell, proxy, land=False), model_id=uav.uav_id)
                elapsed = path_length(flight.full_path) / self.config.uav_speed_kmh * 60.0 + self._task_duration(cell, proxy, land=False)
                options.append((target, elapsed, cell, flight, own, budget))
            if not options:
                break
            target, elapsed, cell, flight, own, budget = min(options, key=lambda value: (value[1], value[0]))
            duration += elapsed
            charge_time = max(0.0, target - battery) / self.config.charging_power_w * 60.0
            # 比较每项完成任务分摊的时间、能耗和一次补能代价，避免只因短充电时间选择单任务航次。
            score = self._score_metrics(duration + charge_time, consumed_mean + budget.mean_wh, 0.0, vehicle, (node_id,), air_km=path_length(flight.full_path), margin=target-self.config.uav_reserve_wh-consumed_upper-budget.upper_wh, charge_count=float(charge_time > 0)) / length
            candidates.append((score, target))
            consumed_upper += own.upper_wh
            consumed_mean += own.mean_wh
            proxy = replace(proxy, position=flight.full_path[-1], airborne=True, available_time_min=arrival + duration)
            remaining.remove(cell)
        if candidates and self.objectives[0].name == "reserve_margin_wh":
            return capacity
        return max(battery, min(candidates)[1]) if candidates else battery





    def _candidate_nodes(self, group_uavs: list[UAVState], assignments: dict[str, SearchCell]) -> list[str]:
        """功能：按当前任务几何中心筛选局部汇合节点。
        参数：group_uavs 为当前 UGV 的 UAV 集合，assignments 为任务映射。
        返回：用于候选评价的道路节点编号列表。
        调用位置：plan_round 第二层候选枚举。
        """

        points = []
        per_task_nodes: set[str] = set()
        for uav in group_uavs:
            cell = assignments.get(uav.uav_id)
            mission = self._mission_path(cell) if cell else ()
            endpoint = mission[-1] if mission else uav.position
            points.append(endpoint)
            per_task_nodes.update(
                sorted(self.road.nodes, key=lambda node: self.road.nodes[node].distance_to(endpoint))[: self.config.allocation_candidate_node_limit]
            )
        center_x = sum(point.x for point in points) / max(1, len(points))
        center_y = sum(point.y for point in points) / max(1, len(points))
        center_nodes = sorted(self.road.nodes, key=lambda node: ((self.road.nodes[node].x - center_x) ** 2 + (self.road.nodes[node].y - center_y) ** 2))[:self.config.allocation_candidate_node_limit]
        return sorted(per_task_nodes | set(center_nodes))

    def _evaluate_group_node(self, round_index: int, ugv: UGVState, group_uavs: list[UAVState], assignments: dict[str, SearchCell], node_id: str) -> UGVGroupPlan | None:
        """功能：评价一个动态 UGV 组在指定道路节点的任务和充电汇合方案。
        参数：轮次、UGV、动态匹配 UAV、任务映射和候选节点。
        返回：可行分组计划；不可行时返回 None。
        调用位置：plan_round 第二层评价。
        """

        if getattr(self, "complete_encoding", False) and node_id != ugv.node_id:
            return None
        road_path = self.road.shortest_path(ugv.node_id, node_id)
        if ugv.ugv_id in self.locked_ugv_targets and node_id != self.locked_ugv_targets[ugv.ugv_id]:
            return None
        task_ids = [assignments[uav.uav_id].cell_id for uav in group_uavs if uav.uav_id in assignments]
        if not road_path:
            self.evaluation_network.add(EvaluationRecord(round_index, ugv.ugv_id, node_id, False, None, None, None, self.config.confidence, "UGV 道路不可达"), task_ids)
            return None
        ugv_arrival = self._ugv_arrival_time(ugv, node_id, road_path)
        task_plans: list[UAVTaskPlan] = []
        max_upper, min_margin = 0.0, float("inf")
        for uav in group_uavs:
            cell = assignments.get(uav.uav_id)
            if cell is None:
                continue
            mission = self._mission_path(cell)
            if not mission:
                continue
            flight, estimate = self._task_with_escape_budget(uav, cell, mission, node_id, ugv)
            margin = uav.battery_wh - self.config.uav_reserve_wh - estimate.upper_wh
            if margin < -1e-7:
                continue
            # 安全评价预留飞往道路节点的能量，普通任务只执行至任务末点。
            distance = path_length(flight.full_path)
            max_upper, min_margin = max(max_upper, estimate.upper_wh), min(min_margin, margin)
            start = max(uav.available_time_min, ugv_arrival) if getattr(self, "complete_encoding", False) else uav.available_time_min
            arrival = start + distance / self.config.uav_speed_kmh * 60.0 + self._task_duration(cell, uav, land=False)
            task_plans.append(UAVTaskPlan(uav.uav_id, cell, mission, flight.outbound_path, flight.return_path, node_id, estimate, arrival, 0.0, flight_plan=flight))
        if not task_plans:
            self.evaluation_network.add(EvaluationRecord(round_index, ugv.ugv_id, node_id, False, None, None, None, self.config.confidence, "组内任务均不满足能量安全约束"), task_ids)
            return None
        synchronization = max(task.arrival_time_min for task in task_plans)
        if self.time_only:
            # 搜索后仍可空中接续；节点评分预估最终落车时刻，避免仅压低搜索结束时刻。
            node = self.road.nodes[node_id]
            synchronization = max(
                max(task.arrival_time_min + path_length(self.air.plan_flight(task.flight_plan.full_path[-1], (node,), node, airborne=True).full_path) / self.config.uav_speed_kmh * 60, ugv_arrival)
                + self.config.uav_takeoff_landing_min / 2
                for task in task_plans
            )
        mean_energy = sum(task.energy.mean_wh for task in task_plans)
        score = self._score_metrics(synchronization, mean_energy, self.road.route_length(road_path), ugv, road_path, margin=min_margin, air_km=sum(path_length(t.flight_plan.full_path) + path_length(self.air.plan_flight(t.flight_plan.full_path[-1], (self.road.nodes[node_id],), self.road.nodes[node_id], airborne=True).full_path) for t in task_plans), search_cost=sum(t.arrival_time_min * t.cell.priority for t in task_plans))
        scored_tasks = tuple(replace(task, score=score) for task in task_plans)
        chromosome = self._build_chromosome(round_index, ugv.ugv_id, scored_tasks)
        self.evaluation_network.add(EvaluationRecord(round_index, ugv.ugv_id, node_id, True, score, max_upper, min_margin, self.config.confidence, "满足统一任务机会约束"), [task.cell.cell_id for task in scored_tasks])
        return UGVGroupPlan(ugv.ugv_id, node_id, road_path, scored_tasks, ugv_arrival, score, chromosome)

    def _build_chromosome(self, round_index: int, ugv_id: str, tasks: tuple[UAVTaskPlan, ...]) -> UnifiedChromosome:
        """功能：把普通搜索和断路协助编码为不含强制充电的染色体。
        参数：轮次、动态服务 UGV 和 UAV 计划元组。
        返回：统一染色体对象。
        调用位置：候选方案确定后。
        """

        genes: list[ChromosomeGene] = []
        for sequence, task in enumerate(tasks, start=1):
            cell = task.cell
            action = "assist" if cell.is_road_inspection else "execute"
            genes.append(ChromosomeGene(f"r{round_index}-g{sequence}", cell.cell_id, cell.canonical_task_type, task.uav_id, ugv_id, sequence, action, cell.target_edge))
        return UnifiedChromosome(tuple(genes), self.allocator.name)

    def _build_reposition_plan(self, round_index: int, ugv: UGVState, uavs: list[UAVState], remaining_cells: list[SearchCell], *, recharge: bool = True, target_node: str | None = None) -> UGVGroupPlan | None:
        """功能：为 UAV 选择车辆回收节点，并计入车辆到达前的悬停能耗。
        参数：轮次、UGV、当前全部可选 UAV 和剩余任务。
        返回：最低代价的中继计划；无可行方案时返回 None。
        调用位置：plan_round 无搜索候选时。
        """

        best: tuple[float, UGVGroupPlan] | None = None
        for uav in uavs:
            if recharge and not uav.airborne and uav.battery_wh >= self.config.uav_capacity_wh(uav.uav_id) - 1e-6:
                continue
            nearest = sorted(self.road.nodes, key=lambda node: uav.position.distance_to(self.road.nodes[node]))[:self.config.allocation_candidate_node_limit]
            node_candidates = list(dict.fromkeys([ugv.node_id, *nearest]))
            # 显式目标来自当前 UAV 的回收承诺，优先于旧染色体中的车辆锁定节点。
            # 承诺节点暂时不可达时，plan_recovery 会再请求安全备用节点；不能把 UAV 留在空中等待。
            if target_node is None and ugv.ugv_id in self.locked_ugv_targets:
                node_candidates = [self.locked_ugv_targets[ugv.ugv_id]]
            for node_id in ([target_node] if target_node is not None else node_candidates):
                road_path = self.road.shortest_path(ugv.node_id, node_id)
                if not road_path:
                    continue
                point = self.road.nodes[node_id]
                docked = not uav.airborne and uav.position == point and ugv.node_id == node_id
                flight = self.air.plan_flight(uav.position, (point,), point, airborne=uav.airborne)
                placeholder = SearchCell(f"RELAY-{uav.uav_id}", point, 0.0, "point_search")
                flight_delay = 0.0 if docked else self._task_duration(placeholder, uav)
                landing_delay = 0.0 if docked else self.config.uav_takeoff_landing_min / 2.0
                air_arrival = uav.available_time_min + path_length(flight.full_path) / self.config.uav_speed_kmh * 60.0 + flight_delay - landing_delay
                ugv_arrival = self._ugv_arrival_time(ugv, node_id, road_path)
                hover_wait = 0.0 if docked else max(0.0, ugv_arrival - air_arrival)
                flight_energy = EnergyEstimate(0.0, 0.0, 0.0) if docked else self.energy.estimate_path(flight.full_path, flight_delay, model_id=uav.uav_id)
                hover_energy = self._hover_energy(hover_wait, uav.uav_id)
                raw_estimate = EnergyEstimate(
                    flight_energy.mean_wh + hover_energy.mean_wh,
                    flight_energy.std_wh + hover_energy.std_wh,
                    flight_energy.upper_wh + hover_energy.upper_wh,
                )
                estimate = self.recovery_energy(uav, ugv, node_id, hover_wait, raw_estimate)
                if uav.battery_wh - self.config.uav_reserve_wh - estimate.upper_wh < -1e-7:
                    continue
                arrival = max(air_arrival, ugv_arrival) + landing_delay
                projected_battery = max(0.0, uav.battery_wh - estimate.mean_wh)
                charge_target = self.choose_charge_target(uav, ugv, node_id, arrival, projected_battery, remaining_cells) if recharge else projected_battery
                charge_minutes = max(0.0, charge_target - projected_battery) / self.config.charging_power_w * 60.0
                # 充电时长来自浮点能量差，低于该阈值时实际执行量会被量化为 0 Wh。
                # 这类动作不能进入染色体，否则会在同一会合点反复触发零时长充电重规划。
                if recharge and charge_minutes <= 1e-4:
                    continue
                task = UAVTaskPlan(uav.uav_id, placeholder, (point,), flight.outbound_path, flight.return_path, node_id, estimate, arrival, 0.0, True, flight, hover_wait, charge_minutes > 0, charge_target, charge_minutes)
                next_task_distance = min((point.distance_to(cell.center) for cell in remaining_cells), default=0.0)
                score = self._score_metrics(arrival + charge_minutes + next_task_distance / self.config.uav_speed_kmh * 60.0, estimate.mean_wh, self.road.route_length(road_path), ugv, road_path, air_km=path_length(flight.full_path), margin=uav.battery_wh-self.config.uav_reserve_wh-estimate.upper_wh, charge_count=float(charge_minutes > 0))
                action = "rendezvous" if recharge else "recover"
                chromosome = UnifiedChromosome((ChromosomeGene(f"r{round_index}-relay", f"RELAY-{uav.uav_id}", "charge_rendezvous", uav.uav_id, ugv.ugv_id, 1, action),), self.allocator.name)
                plan = UGVGroupPlan(ugv.ugv_id, node_id, road_path, (task,), ugv_arrival, score, chromosome)
                if best is None or score < best[0]:
                    best = (score, plan)
        return best[1] if best else None

    def plan_recovery(self, round_index: int, uav: UAVState, ugvs: list[UGVState]) -> UGVGroupPlan | None:
        """功能：任务结束后为仍在空中的 UAV 选择不充电的车辆回收计划。
        参数：round_index 为记录序号，uav 为待回收无人机，ugvs 为可用车辆。
        返回：最早安全落车计划；无可行计划时返回 None。
        调用位置：仿真完成全部搜索任务后的回收阶段。
        """

        for commitment in getattr(self, "recovery_commitments", ()):
            if commitment.uav_id == uav.uav_id:
                carrier = next((g for g in ugvs if g.ugv_id == commitment.ugv_id), None)
                # 车辆尚未到达承诺节点时也必须继续规划其到位路线；旧实现只在“已到位”
                # 时尝试回收，导致全局事件重规划后该 UAV 被错误地置为空中等待。
                if carrier is not None:
                    reserved = self._build_reposition_plan(round_index, carrier, [uav], [], recharge=False, target_node=commitment.node_id)
                    if reserved is not None:
                        return reserved
        # 承诺节点因新断路不可达时，解除“该 UAV 对应车辆”的旧目标锁，搜索可达的安全回收点。
        # 其他 UAV 的锁定车辆保持不变，避免破坏它们已经启动的回收承诺。
        plans = []
        commitment = next((c for c in getattr(self, "recovery_commitments", ()) if c.uav_id == uav.uav_id), None)
        other_commitment_ugvs = {
            c.ugv_id for c in getattr(self, "recovery_commitments", ()) if c.uav_id != uav.uav_id
        }
        for ugv in ugvs:
            locked_target = self.locked_ugv_targets.get(ugv.ugv_id)
            if commitment is not None and ugv.ugv_id == commitment.ugv_id:
                self.locked_ugv_targets.pop(ugv.ugv_id, None)
                try:
                    plan = self._build_reposition_plan(round_index, ugv, [uav], [], recharge=False)
                finally:
                    if locked_target is not None:
                        self.locked_ugv_targets[ugv.ugv_id] = locked_target
            elif locked_target is not None and ugv.ugv_id in other_commitment_ugvs:
                # 该车辆承载其他 UAV 的已启动承诺，不能被备用回收改道。
                continue
            else:
                plan = self._build_reposition_plan(round_index, ugv, [uav], [], recharge=False)
            if plan is not None:
                plans.append(plan)
        feasible = [plan for plan in plans if plan is not None]
        if not feasible and uav.airborne:
            # 能耗异常已使观测电量低于储备线时，仍必须生成最短安全落车动作；
            # 该动作的执行层会把实际回收消耗截断在储备线，避免 UAV 永久悬停。
            emergency = replace(uav, battery_wh=self.config.uav_reserve_wh + 1e6)
            emergency_plans = [self._build_reposition_plan(round_index, ugv, [emergency], [], recharge=False) for ugv in ugvs]
            feasible = [plan for plan in emergency_plans if plan is not None]
        return min(feasible, key=lambda item: item.score) if feasible else None

    def _build_ground_support_plan(self, ugv: UGVState, uavs: list[UAVState], remaining_cells: list[SearchCell]) -> UGVGroupPlan | None:
        """功能：让停靠 UAV 随车接近远距离任务，或让车辆接近待回收 UAV。
        参数：ugv 为候选车辆，uavs 为全部无人机，remaining_cells 为剩余任务。
        返回：能严格缩短支援距离的车辆移动计划；否则返回 None。
        调用位置：空中任务和回收计划均不可行时。
        """

        onboard = [uav for uav in uavs if not uav.airborne and uav.landed_on_ugv_id == ugv.ugv_id]
        if ugv.ugv_id in self.locked_ugv_targets:
            return None
        airborne = [uav for uav in uavs if uav.airborne]
        targets = [self._mission_path(cell)[0] for cell in remaining_cells if self._mission_path(cell)] + [uav.position for uav in airborne]
        if not targets or (not onboard and not airborne):
            return None
        current_point = self.road.nodes[ugv.node_id]
        best: tuple[float, UGVGroupPlan] | None = None
        # 转运要支持至少一项真实可行任务，不能仅靠靠近末点而反复绕图。
        node_tasks: dict[str, list[SearchCell]] = defaultdict(list)
        for cell in remaining_cells:
            mission = self._mission_path(cell)
            if not mission:
                continue
            for node_id in sorted(self.road.nodes, key=lambda key: self.road.nodes[key].distance_to(mission[0]))[:min(3, self.config.allocation_candidate_node_limit)]:
                node_tasks[node_id].append(cell)
        for node_id in node_tasks:
            point = self.road.nodes[node_id]
            if node_id == ugv.node_id:
                continue
            road_path = self.road.shortest_path(ugv.node_id, node_id)
            if len(road_path) < 2:
                continue
            arrival = self._ugv_arrival_time(ugv, node_id, road_path)
            vehicle = replace(ugv, node_id=node_id, available_time_min=arrival, node_arrival_time_min=arrival)
            feasible_scores = []
            for uav in onboard:
                proxy = replace(uav, position=point, available_time_min=arrival, battery_wh=self.config.uav_capacity_wh(uav.uav_id))
                for cell in node_tasks[node_id]:
                    mission = self._mission_path(cell)
                    endpoints = sorted(self.road.nodes, key=lambda key: self.road.nodes[key].distance_to(mission[-1]))[:min(3, self.config.allocation_candidate_node_limit)]
                    for recovery_node in endpoints:
                        flight, budget = self._task_with_escape_budget(proxy, cell, mission, recovery_node, vehicle)
                        if budget.upper_wh > self.config.uav_capacity_wh(uav.uav_id) - self.config.uav_reserve_wh:
                            continue
                        charge = max(0.0, self.config.uav_reserve_wh + budget.upper_wh - uav.battery_wh) / self.config.charging_power_w * 60
                        recovery_path = self.road.shortest_path(node_id, recovery_node)
                        escape = self.air.plan_flight(flight.full_path[-1], (self.road.nodes[recovery_node],), self.road.nodes[recovery_node], airborne=True)
                        finish = arrival + charge + self._task_duration(cell, proxy, land=False) + (path_length(flight.full_path) + path_length(escape.full_path)) / self.config.uav_speed_kmh * 60 + self.config.uav_takeoff_landing_min / 2
                        feasible_scores.append(max(finish, self._ugv_arrival_time(vehicle, recovery_node, recovery_path)))
            if not feasible_scores:
                continue
            score = min(feasible_scores)
            plan = UGVGroupPlan(ugv.ugv_id, node_id, road_path, (), arrival, score, UnifiedChromosome((), self.allocator.name))
            if best is None or score < best[0]:
                best = (score, plan)
        return best[1] if best else None

    def _plan_step(self, round_index: int, uavs: list[UAVState], ugvs: list[UGVState], remaining_cells: list[SearchCell]) -> tuple[UGVGroupPlan, ...]:
        """功能：生成当前滚动轮次的动态多车多机联合计划。
        参数：轮次、UAV 状态、UGV 状态和未完成任务。
        返回：每个参与 UGV 的分组计划。
        调用位置：SearchRescueSimulation 主循环。
        """

        started = perf_counter()
        records_before = len(self.evaluation_network.records)
        if not remaining_cells:
            self.last_planning_seconds = perf_counter() - started
            self.planning_seconds_total += self.last_planning_seconds
            return ()
        assignment_pairs = self.allocator.allocate(self, uavs, ugvs, remaining_cells)
        uav_map = {uav.uav_id: uav for uav in uavs}
        assignments = {uav_id: pair[1] for uav_id, pair in assignment_pairs.items()}
        groups: dict[str, list[UAVState]] = defaultdict(list)
        for uav_id, (ugv_id, _) in assignment_pairs.items():
            groups[ugv_id].append(uav_map[uav_id])
        plans: list[UGVGroupPlan] = []
        for ugv in ugvs:
            group_uavs = groups.get(ugv.ugv_id, [])
            if not group_uavs:
                continue
            node_ids = [ugv.node_id] if getattr(self, "complete_encoding", False) else ([self.locked_ugv_targets[ugv.ugv_id]] if ugv.ugv_id in self.locked_ugv_targets else self._candidate_nodes(group_uavs, assignments))
            candidates = [plan for node_id in node_ids if (plan := self._evaluate_group_node(round_index, ugv, group_uavs, assignments, node_id)) is not None]
            if candidates:
                plans.append(min(candidates, key=lambda item: (-len(item.tasks), item.score)))
        # 已有搜索计划时也让空闲车辆转运其搭载的低负载UAV，避免偏远车辆上的满电UAV长期无任务。
        planned_ugv_ids = {plan.ugv_id for plan in plans}
        assigned_uav_ids = set(assignments)
        # 全期构造器统一比较完整补能航次，不先枚举随后会被丢弃的局部支持计划。
        for ugv in (() if getattr(self, "complete_encoding", False) else ugvs):
            if ugv.ugv_id in planned_ugv_ids:
                continue
            onboard = [uav for uav in uavs if not uav.airborne and uav.landed_on_ugv_id == ugv.ugv_id and uav.uav_id not in assigned_uav_ids]
            if not onboard:
                continue
            energy_starved = [
                uav
                for uav in onboard
                if uav.battery_wh < self.config.uav_capacity_wh(uav.uav_id) - 1e-6
                and not self.allocator.candidate_table(self, [uav], ugvs, remaining_cells)
            ]
            if energy_starved:
                if self.time_only:
                    candidates = [self._build_reposition_plan(round_index, ugv, [uav], remaining_cells, recharge=True) for uav in energy_starved]
                    recharge = min((plan for plan in candidates if plan is not None), key=lambda plan: plan.score, default=None)
                else:
                    recharge = self._build_reposition_plan(round_index, ugv, [min(energy_starved, key=lambda item: (item.search_task_count, item.uav_id))], remaining_cells, recharge=True)
                if recharge is not None:
                    plans.append(recharge)
                    planned_ugv_ids.add(ugv.ugv_id)
                    continue
            support = self._build_ground_support_plan(ugv, onboard, remaining_cells)
            if support is not None:
                plans.append(support)
        if not plans and not getattr(self, "complete_encoding", False):
            relay_plans = [self._build_reposition_plan(round_index, ugv, uavs, remaining_cells) for ugv in ugvs]
            relay_plans = [plan for plan in relay_plans if plan is not None]
            if relay_plans:
                plans = [min(relay_plans, key=lambda item: item.score)]
        if not plans and not getattr(self, "complete_encoding", False):
            ground_plans = [self._build_ground_support_plan(ugv, uavs, remaining_cells) for ugv in ugvs]
            ground_plans = [plan for plan in ground_plans if plan is not None]
            if ground_plans:
                plans = [min(ground_plans, key=lambda item: item.score)]
        active_uavs = {task.uav_id for plan in plans for task in plan.tasks}
        # 是否回收属于算法策略：未获首项任务的空中 UAV 选择安全落车，充电独立决策。
        idle_recoveries = []
        for uav in uavs:
            if not uav.airborne or uav.uav_id in active_uavs:
                continue
            commitment = next((c for c in getattr(self, "recovery_commitments", ()) if c.uav_id == uav.uav_id), None)
            if commitment:
                reserved = self.plan_recovery(round_index, uav, ugvs)
                if reserved is not None:
                    idle_recoveries.append(reserved)
                continue
            # 优先使用本阶段车辆的既定节点，避免空闲 UAV 等待车辆完成其他计划而持续耗电。
            targets = {plan.ugv_id: plan.rendezvous_node for plan in plans}
            options = [self._build_reposition_plan(round_index, ugv, [uav], [], recharge=False, target_node=targets.get(ugv.ugv_id)) for ugv in ugvs]
            feasible = [plan for plan in options if plan is not None]
            recovery = min(feasible, key=lambda plan: plan.score) if feasible else self.plan_recovery(round_index, uav, ugvs)
            if recovery is not None:
                idle_recoveries.append(recovery)
        if idle_recoveries:
            # 保留其他车辆的搜索；同车只允许一个目的地，冲突时优先当前搜索。
            occupied = {plan.ugv_id: plan for plan in plans}
            for recovery in sorted(idle_recoveries, key=lambda plan: plan.score):
                prior = occupied.get(recovery.ugv_id)
                if prior is None:
                    plans.append(recovery)
                    occupied[recovery.ugv_id] = recovery
                elif prior.rendezvous_node == recovery.rendezvous_node:
                    merged = replace(prior, tasks=prior.tasks + recovery.tasks)
                    plans[plans.index(prior)] = merged
                    occupied[recovery.ugv_id] = merged
                else:
                    # 同车冲突且无法安全接入既定节点时，安全回收优先于尚未启动搜索。
                    plans[plans.index(prior)] = recovery
                    occupied[recovery.ugv_id] = recovery
        self.last_planning_seconds = perf_counter() - started
        new_records = len(self.evaluation_network.records) - records_before
        self.solver_work_units += new_records * (1.0 + self.energy.z_score * 0.35)
        self.planning_seconds_total += self.last_planning_seconds
        return tuple(plans)

    def plan_round(self, round_index: int, uavs: list[UAVState], ugvs: list[UGVState], remaining_cells: list[SearchCell]) -> tuple[UGVGroupPlan, ...]:
        """功能：初始与在线统一调用完整个体算法，再解码当前前缀。
        参数：滚动序号、资源观测和全部剩余任务。
        返回：当前阶段可执行计划；last_individual 保存未来完整个体。
        调用位置：仿真决策节点与外部算法对比入口。
        """

        started = perf_counter()
        problem = PlanningInput(
            self.last_individual, ScenarioObservation(getattr(self, "scenario_name", "runtime"), tuple(remaining_cells), frozenset(self.road.known_blocked), getattr(self, "found_victim_count", 0)),
            tuple(deepcopy(uavs)), tuple(deepcopy(ugvs)), EnergyServices(self.energy, self.vehicle_energy),
            self.objectives, PlanningModel(self.road, self.air, self.energy, self.config), round_index,
            "initial" if not self.planning_history else "rolling",
            getattr(self, "decision_time_min", 0.0), getattr(self, "committed_actions", ()),
            frozenset(getattr(self, "unavailable_uav_ids", ())), tuple(getattr(self, "execution_locked_targets", {}).items()),
            tuple(getattr(self, "recovery_commitments", ())),
            tuple(getattr(self, "remaining_action_energy", ())),
            frozenset(getattr(self, "forced_recovery_uav_ids", ())),
        )
        individual = self.algorithm.solve(problem)
        frozen = {g.gene_id: g for g in problem.individual.genes if g.committed}
        returned = {g.gene_id: g for g in individual.genes}
        if any(returned.get(key) != gene for key, gene in frozen.items()):
            raise ValueError("算法不得删除或改变当前已经执行的committed基因")
        for record in getattr(self.algorithm, "evaluation_records", ()):
            self.evaluation_network.add(record, [])
        self.solver_work_units += len(getattr(self.algorithm, "evaluation_records", ())) * (1.0 + getattr(self.energy, "z_score", 0.0) * 0.35)
        self.validate_individual(individual, uavs, ugvs, remaining_cells)
        self.last_individual = individual
        plans = () if getattr(self, "persistent_execution", False) else self.decode_prefix(individual, uavs, ugvs, remaining_cells)
        self.last_planning_seconds = perf_counter() - started
        self.planning_seconds_total += self.last_planning_seconds
        weights = search_priority_weights(tuple(remaining_cells))
        metrics = evaluate_individual(individual, weights)
        self.planning_history.append({"round": round_index, "phase": problem.phase, "remaining_tasks": len(remaining_cells), "gene_count": len(individual.genes), "unassigned_tasks": list(individual.unassigned_task_ids), "predicted_metrics": metrics, "weighted_objective": weighted_objective(metrics, self.objectives)})
        self.planning_history[-1]["repair_statistics"] = dict(getattr(self.algorithm, "repair_statistics", {}))
        self.planning_history[-1]["alns_history"] = list(getattr(self.algorithm, "alns_history", ()))
        self.planning_history[-1]["forced_recovery_uav_ids"] = sorted(problem.forced_recovery_uav_ids)
        self.planning_history[-1]["remaining_action_energy"] = [asdict(value) for value in problem.remaining_action_energy]
        self.planning_history[-1]["known_blocked_edges"] = [list(edge) for edge in sorted(problem.scenario.known_blocked_edges)]
        return plans


class RollingMultiTaskAlgorithm:
    """全剩余任务滚动构造器；分配、支持、回收及充电决策均位于算法目录。"""

    name = "whole_horizon_alns"

    def __init__(self, allocator: TaskAllocator | None = None) -> None:
        """功能：绑定局部任务分配器。
        参数：allocator 默认为 ALNS。
        返回：无。
        调用位置：默认算法构造。
        """

        self.allocator = allocator or ALNSTaskAllocator()

    def _repair_searches(self, planner: ThreeLayerScheduler, problem: PlanningInput, pending: list, uavs: list, ugvs: list, remaining: list, stage: int) -> tuple:
        """功能：从当前快照重建旧个体的搜索分配，删除失效任务并修复节点或能量不可行项。
        参数：当前建模服务、旧搜索基因队列及本阶段资源副本。
        返回：重新计算时间、道路和网络能耗后的可行组；不复用旧数值。
        调用位置：solve每个未来阶段构造新方案前。
        """
        cells = {cell.cell_id: cell for cell in remaining}
        aircraft = {u.uav_id: u for u in uavs}
        vehicles = {g.ugv_id: g for g in ugvs}
        groups, nodes, used_uavs, used_tasks = {}, {}, set(), set()
        for gene in list(pending):
            if gene.task_id not in cells or gene.uav_id not in {u.uav_id for u in problem.uavs} or gene.ugv_id not in vehicles:
                pending.remove(gene)
                self.repair_statistics["removed"] += 1
                continue
            if gene.uav_id not in aircraft:
                continue
            if gene.uav_id in used_uavs or gene.task_id in used_tasks or (stage == 0 and gene.uav_id in problem.unavailable_uav_ids):
                continue
            # 每架机只尝试其最早一项旧任务，后续顺序在下一推演阶段继续修复。
            used_uavs.add(gene.uav_id)
            used_tasks.add(gene.task_id)
            if aircraft[gene.uav_id].battery_wh <= planner.config.uav_reserve_wh + 1e-7:
                pending.remove(gene)
                self.repair_statistics["infeasible"] += 1
                continue
            ugv = vehicles[gene.ugv_id]
            existing = groups.get(gene.ugv_id, [])
            chosen = existing + [gene]
            assignments = {item.uav_id: cells[item.task_id] for item in chosen}
            members = [aircraft[item.uav_id] for item in chosen]
            locked = planner.locked_ugv_targets.get(gene.ugv_id)
            candidates = [nodes[gene.ugv_id]] if existing else [locked or ugv.node_id]
            plan = None
            for node_id in dict.fromkeys(candidates):
                if node_id not in planner.road.nodes:
                    continue
                trial = planner._evaluate_group_node(problem.round_index, ugv, members, assignments, node_id)
                if trial is not None and len(trial.tasks) == len(chosen):
                    plan = trial
                    break
            pending.remove(gene)
            if plan is None:
                self.repair_statistics["infeasible"] += 1
                continue
            groups[gene.ugv_id], nodes[gene.ugv_id] = chosen, plan.rendezvous_node
            self.repair_statistics["reused"] += 1
        plans = []
        for vehicle_id, old_genes in groups.items():
            assignments = {g.uav_id: cells[g.task_id] for g in old_genes}
            plans.append(planner._evaluate_group_node(problem.round_index, vehicles[vehicle_id], [aircraft[g.uav_id] for g in old_genes], assignments, nodes[vehicle_id]))
        return tuple(plan for plan in plans if plan is not None)

    def _construct(self, problem: PlanningInput, charge_horizon: int | None = None) -> UnifiedChromosome:
        """功能：在资源副本上推演全部剩余任务与最终回收。
        参数：problem 为当前观测、旧个体及建模服务。
        返回：完整未来动作编码与不可分配任务清单。
        调用位置：初始离线与每次在线滚动规划。
        """

        model = problem.model
        planner = ThreeLayerScheduler(model.road, model.air, problem.energy.uav, model.config, allocator=self.allocator, algorithm=self, vehicle_energy=problem.energy.ugv)
        planner.complete_encoding = True  # 局部无搜索即交给完整补能链，不逐批重复扫描低电量远端直飞。
        planner.config = replace(model.config, allocation_candidate_task_limit=max(len(problem.uavs), min(6, model.config.allocation_candidate_task_limit)), allocation_candidate_node_limit=min(2, model.config.allocation_candidate_node_limit), future_tasks_per_sortie=charge_horizon or model.config.future_tasks_per_sortie)
        planner.objectives = problem.objectives
        uavs, ugvs = list(deepcopy(problem.uavs)), list(deepcopy(problem.ugvs))
        remaining = list(problem.scenario.cells)
        # 旧个体只提供搜索顺序和分配种子，所有支持动作、时刻和预测均从快照重新构造。
        pending = [g for g in problem.individual.genes if g.action in {"execute", "assist"} and not g.committed]
        self.repair_statistics = {"reused": 0, "removed": 0, "infeasible": 0, "filled": 0, "expanded": 0}
        genes: list[ChromosomeGene] = [g for g in problem.individual.genes if g.committed]
        sequences: dict[str, int] = defaultdict(int)
        for gene in genes:
            sequences[gene.uav_id or gene.ugv_id] = max(sequences[gene.uav_id or gene.ugv_id], gene.sequence)

        def emit(actor: str, **values: object) -> None:
            sequences[actor] += 1
            genes.append(ChromosomeGene(gene_id=f"r{problem.round_index}-{actor}-{sequences[actor]}", sequence=sequences[actor], **values))

        def enable_sortie(stage: int) -> bool:
            """功能：无可行搜索时联合构造补能、转运、搜索和安全回收链。
            参数：stage 为当前全期构造批次。
            返回：是否构造并提交一项完整可行任务；副本状态同步推进。
            调用位置：普通构造无搜索进展或重复支持状态时。
            """
            best = None
            for vehicle in ugvs:
                if vehicle.ugv_id in planner.locked_ugv_targets:
                    continue
                onboard = [u for u in uavs if not u.airborne and u.landed_on_ugv_id == vehicle.ugv_id]
                if not onboard:
                    continue
                local_best = False
                nearby_cells = sorted(remaining, key=lambda c: model.road.nodes[vehicle.node_id].distance_to(c.center))
                task_batch = 2
                for task_index, cell in enumerate(nearby_cells):
                    # 每车先评估邻近的一批完整航次；整批不可行才扩展，避免全期修复重复全图枚举。
                    if task_index and task_index % task_batch == 0 and local_best:
                        break
                    mission = planner._mission_path(cell)
                    if not mission:
                        continue
                    launches = list(dict.fromkeys([vehicle.node_id, *sorted(model.road.nodes, key=lambda n: model.road.nodes[n].distance_to(mission[0]) + model.road.nodes[n].distance_to(mission[-1]))[:2]]))
                    for uav in onboard:
                        capacity = model.config.uav_capacity_wh(uav.uav_id)
                        for launch in launches:
                            transfer = model.road.shortest_path(vehicle.node_id, launch)
                            if not transfer:
                                continue
                            departure = max(vehicle.available_time_min, uav.available_time_min)
                            transfer_minutes = model.road.route_cost(transfer) / model.config.ugv_speed_kmh * 60
                            ready = departure + transfer_minutes
                            aircraft = replace(uav, position=model.road.nodes[launch], available_time_min=ready, battery_wh=capacity)
                            carrier = replace(vehicle, node_id=launch, available_time_min=ready, node_arrival_time_min=ready)
                            for recovery_node in (launch,):
                                route = model.road.shortest_path(launch, recovery_node)
                                if not route:
                                    continue
                                # 几何下界已慢于当前可行航次时，无需再运行网络；不裁掉唯一可行任务。
                                optimistic = ready + (path_length(mission) + model.road.nodes[launch].distance_to(mission[0]) + mission[-1].distance_to(model.road.nodes[recovery_node])) / model.config.uav_speed_kmh * 60
                                if planner.time_only and best is not None and optimistic / 60.0 > best[0][0] + 1e-7:
                                    continue
                                flight, budget = planner._task_with_escape_budget(aircraft, cell, mission, recovery_node, carrier)
                                if budget.upper_wh > capacity - model.config.uav_reserve_wh + 1e-7:
                                    continue
                                target = min(capacity, max(uav.battery_wh, model.config.uav_reserve_wh + budget.upper_wh))
                                if planner.objectives[0].name == "reserve_margin_wh":
                                    target = capacity
                                charge = max(0.0, target-uav.battery_wh) / model.config.charging_power_w * 60
                                # 与回收计划保持一致，消除仅由浮点尾差造成的零时长补能基因。
                                if charge <= 1e-4:
                                    charge = 0.0
                                search_end = ready + charge + path_length(flight.full_path) / model.config.uav_speed_kmh * 60 + model._task_duration(cell, aircraft, land=False)
                                escape = model.air.plan_flight(flight.full_path[-1], (model.road.nodes[recovery_node],), model.road.nodes[recovery_node], airborne=True)
                                recovery_end = max(search_end + path_length(escape.full_path) / model.config.uav_speed_kmh * 60, ready + charge + model.road.route_cost(route) / model.config.ugv_speed_kmh * 60) + model.config.uav_takeoff_landing_min / 2
                                score = planner._score_metrics(recovery_end, budget.mean_wh, model.road.route_length(transfer), vehicle, transfer, air_km=path_length(flight.full_path)+path_length(escape.full_path), margin=target-model.config.uav_reserve_wh-budget.upper_wh, search_cost=(search_end-departure)/max(0.001,cell.priority))
                                candidate = (score, vehicle.ugv_id, uav.uav_id, cell.cell_id)
                                if best is None or candidate < best[0]:
                                    best = (candidate, vehicle, uav, cell, launch, recovery_node, transfer, route, departure, ready, charge, target, flight, budget, search_end, recovery_end, escape)
                                local_best = True
            if best is None:
                return False
            _, vehicle, uav, cell, launch, recovery_node, transfer, route, departure, ready, charge, target, flight, budget, search_end, recovery_end, escape = best
            tag = stage * 2
            # 充电在当前停靠点完成，再转运；由整条任务链的网络预算决定部分充电量。
            if charge > 1e-4:
                emit(uav.uav_id, task_id=f"CHARGE-{uav.uav_id}-{stage}", task_type="charge_rendezvous", uav_id=uav.uav_id, ugv_id=vehicle.ugv_id, action="charge", target_node=vehicle.node_id, stage=tag, start_time_min=departure, end_time_min=departure+charge, charge_minutes=charge, charge_target_wh=target)
            vehicle.available_time_min = departure + charge
            uav.available_time_min = departure + charge
            flight_stage = tag + int(charge > 1e-8) + int(vehicle.node_id != launch)
            for target_node, road_path, start, end in ((launch, transfer, departure+charge, ready+charge), (recovery_node, route, ready+charge, ready+charge+model.road.route_cost(route)/model.config.ugv_speed_kmh*60)):
                if vehicle.node_id != target_node:
                    estimate = problem.energy.ugv.estimate_route(vehicle.ugv_id, model.road, road_path, model.config.ugv_speed_kmh, model.config.confidence) if problem.energy.ugv else EnergyEstimate(0, 0, 0)
                    emit(vehicle.ugv_id, task_id=f"DRIVE-{vehicle.ugv_id}-{stage}-{target_node}", task_type="ground_support", uav_id="", ugv_id=vehicle.ugv_id, action="drive", target_node=target_node, stage=flight_stage if target_node == recovery_node else tag+int(charge > 1e-8), start_time_min=start, end_time_min=end, energy_mean_wh=estimate.mean_wh, energy_upper_wh=estimate.upper_wh, distance_km=model.road.route_length(road_path))
                vehicle.node_id, vehicle.available_time_min, vehicle.node_arrival_time_min = target_node, end, end
                if target_node == launch:
                    for passenger in uavs:
                        if not passenger.airborne and passenger.landed_on_ugv_id == vehicle.ugv_id:
                            passenger.position, passenger.available_time_min = model.road.nodes[launch], max(passenger.available_time_min, end)
            aircraft = replace(uav, position=model.road.nodes[launch], battery_wh=target, available_time_min=ready+charge)
            own = planner.energy.estimate_path(flight.full_path, model._task_duration(cell, aircraft, land=False), model_id=uav.uav_id)
            recovery_energy = EnergyEstimate(max(0.0, budget.mean_wh-own.mean_wh), max(0.0, budget.std_wh-own.std_wh), max(0.0, budget.upper_wh-own.upper_wh))
            emit(uav.uav_id, task_id=cell.cell_id, task_type=cell.canonical_task_type, uav_id=uav.uav_id, ugv_id=vehicle.ugv_id, action="assist" if cell.is_road_inspection else "execute", target_edge=cell.target_edge, target_node=recovery_node, stage=flight_stage, start_time_min=ready+charge, end_time_min=search_end, energy_mean_wh=own.mean_wh, energy_upper_wh=own.upper_wh, distance_km=path_length(flight.full_path))
            emit(uav.uav_id, task_id=f"RELAY-{uav.uav_id}", task_type="recovery", uav_id=uav.uav_id, ugv_id=vehicle.ugv_id, action="recover", target_node=recovery_node, stage=flight_stage+1, start_time_min=search_end, end_time_min=recovery_end, forecast_margin_wh=target-model.config.uav_reserve_wh-budget.upper_wh, energy_mean_wh=recovery_energy.mean_wh, energy_upper_wh=recovery_energy.upper_wh, distance_km=path_length(escape.full_path))
            uav.position, uav.available_time_min, uav.battery_wh = model.road.nodes[recovery_node], recovery_end, target-budget.upper_wh
            uav.airborne, uav.landed_on_ugv_id = False, vehicle.ugv_id
            uav.search_task_count += 1
            vehicle.available_time_min = max(vehicle.available_time_min, recovery_end)
            for passenger in uavs:
                if not passenger.airborne and passenger.landed_on_ugv_id == vehicle.ugv_id:
                    passenger.position = model.road.nodes[recovery_node]
                    passenger.available_time_min = max(passenger.available_time_min, vehicle.available_time_min)
            remaining.remove(cell)
            self.repair_statistics["enabled_sorties"] = self.repair_statistics.get("enabled_sorties", 0) + 1
            return True

        seen_states = set()
        reserved_sites = {c.uav_id: (c.ugv_id, c.node_id) for c in problem.recovery_commitments}
        forced_recovery = set(problem.forced_recovery_uav_ids)
        stage = -1
        while remaining or any(u.airborne for u in uavs):
            stage += 1
            if stage % 10 == 0:
                from ..logging_utils import get_run_logger
                get_run_logger().info("未来规划 round=%s stage=%s 剩余任务=%s", problem.round_index, stage, len(remaining))
            if stage > 0:
                planner.energy = problem.energy.uav
                # 远期仍须给每架 UAV 保留本地任务，不能截成两个候选后反复回收其他两机。
                planner.locked_ugv_targets = dict(reserved_sites.values())
            else:
                planner.locked_ugv_targets = dict(problem.locked_ugv_targets) | dict(reserved_sites.values())
            planner.recovery_commitments = tuple(c for c in problem.recovery_commitments if reserved_sites.get(c.uav_id) == (c.ugv_id, c.node_id))
            signature = (tuple(sorted(c.cell_id for c in remaining)), tuple((u.uav_id, u.position, round(u.battery_wh, 3), u.airborne) for u in uavs), tuple(g.node_id for g in ugvs))
            if signature in seen_states:
                if remaining and enable_sortie(stage):
                    continue
                break
            seen_states.add(signature)
            eligible_uavs = list(uavs)  # 输入状态已经投影到不可抢占动作结束，后续允许继续使用。
            forced = [u for u in eligible_uavs if u.uav_id in forced_recovery and u.airborne]
            if forced:
                recoveries = [planner.plan_recovery(problem.round_index, u, ugvs) for u in forced]
                if not any(p is not None for p in recoveries):
                    previous_config = planner.config
                    planner.config = replace(planner.config, allocation_candidate_node_limit=len(model.road.nodes))
                    recoveries = [planner.plan_recovery(problem.round_index, u, ugvs) for u in forced]
                    planner.config = previous_config
                plans = (min((p for p in recoveries if p is not None), key=lambda p: p.score),) if any(p is not None for p in recoveries) else ()
            elif remaining and eligible_uavs:
                repaired = self._repair_searches(planner, problem, pending, eligible_uavs, ugvs, remaining, stage)
                fresh = () if repaired else planner._plan_step(problem.round_index, eligible_uavs, ugvs, remaining)
                if repaired:
                    used_uavs = {task.uav_id for plan in repaired for task in plan.tasks}
                    used_tasks = {task.cell.cell_id for plan in repaired for task in plan.tasks}
                    free_uavs = [u for u in eligible_uavs if u.uav_id not in used_uavs]
                    open_cells = [c for c in remaining if c.cell_id not in used_tasks]
                    locks = planner.locked_ugv_targets
                    planner.locked_ugv_targets = locks | {p.ugv_id: p.rendezvous_node for p in repaired}
                    additions = planner._plan_step(problem.round_index, free_uavs, ugvs, open_cells) if free_uavs else ()
                    planner.locked_ugv_targets = locks
                    combined = {p.ugv_id: p for p in repaired}
                    for addition in additions:
                        prior = combined.get(addition.ugv_id)
                        if prior is None:
                            combined[addition.ugv_id] = addition
                        elif prior.rendezvous_node == addition.rendezvous_node:
                            combined[addition.ugv_id] = replace(prior, tasks=prior.tasks + addition.tasks, score=max(prior.score, addition.score))
                    repaired = tuple(combined.values())
                def plan_rank(candidate: tuple) -> tuple:
                    # 先比较本阶段可完成任务数，再按当前选择的时间/多目标评分择优。
                    tasks = [task for plan in candidate for task in plan.tasks]
                    return (-sum(not task.reposition_only for task in tasks), max((plan.score for plan in candidate), default=float("inf")))
                plans = repaired or fresh
                if stage == 0:
                    self.repair_statistics["filled"] = sum(not t.reposition_only for p in plans for t in p.tasks)
                if stage == 0 and not any(not t.reposition_only for p in plans for t in p.tasks):
                    # 局部候选失败不等于全图无解：先扩大任务与会合节点，再选择支持动作。
                    narrow_config = planner.config
                    planner.config = replace(model.config, allocation_candidate_task_limit=min(len(remaining), model.config.allocation_candidate_task_limit), allocation_candidate_node_limit=model.config.allocation_candidate_node_limit, alns_iterations=1)
                    expanded = planner._plan_step(problem.round_index, eligible_uavs, ugvs, remaining)
                    planner.config = narrow_config
                    self.repair_statistics["expanded"] += 1
                    if expanded and (not plans or plan_rank(expanded) < plan_rank(plans)):
                        plans = expanded
                    if not plans:
                        planner.config = replace(model.config, allocation_candidate_task_limit=len(remaining), allocation_candidate_node_limit=len(model.road.nodes), alns_iterations=1)
                        recoveries = [planner.plan_recovery(problem.round_index, u, ugvs) for u in eligible_uavs if u.airborne]
                        plans = (min((p for p in recoveries if p is not None), key=lambda p: p.score),) if any(p is not None for p in recoveries) else ()
                        planner.config = narrow_config
            elif remaining:
                plans = ()
            else:
                recoveries = [planner.plan_recovery(problem.round_index, u, ugvs) for u in eligible_uavs if u.airborne]
                recoveries = [plan for plan in recoveries if plan is not None]
                plans = (min(recoveries, key=lambda plan: plan.score),) if recoveries else ()
            if remaining and not forced and not any(not task.reposition_only for plan in plans for task in plan.tasks):
                # 无覆盖进展时先联合规划完整航次，避免单独转运、回收和充电反复循环。
                if enable_sortie(stage):
                    continue
            if not plans:
                if remaining and enable_sortie(stage):
                    continue
                if stage == 0 and problem.unavailable_uav_ids:
                    seen_states.clear()
                    continue
                break
            # 所有组同时起飞：跨车辆分配的 UAV 也不能先被原车辆带到别处。
            departing = {task.uav_id for plan in plans for task in plan.tasks}
            for plan in plans:
                ugv = next(g for g in ugvs if g.ugv_id == plan.ugv_id)
                node = model.road.nodes[plan.rendezvous_node]
                if ugv.node_id != plan.rendezvous_node:
                    estimate = problem.energy.ugv.estimate_route(ugv.ugv_id, model.road, plan.road_path, model.config.ugv_speed_kmh, model.config.confidence) if problem.energy.ugv is not None else EnergyEstimate(0, 0, 0)
                    emit(ugv.ugv_id, task_id=f"DRIVE-{ugv.ugv_id}-{stage}", task_type="ground_support", uav_id="", ugv_id=ugv.ugv_id, action="drive", target_node=plan.rendezvous_node, stage=stage * 2, start_time_min=ugv.available_time_min, end_time_min=plan.ugv_arrival_time_min, energy_mean_wh=estimate.mean_wh, energy_upper_wh=estimate.upper_wh, distance_km=model.road.route_length(plan.road_path), confidence=model.config.confidence)
                    for uav in uavs:
                        if not uav.airborne and uav.landed_on_ugv_id == ugv.ugv_id and uav.uav_id not in departing:
                            uav.position, uav.available_time_min = node, max(uav.available_time_min, plan.ugv_arrival_time_min)
                ugv.node_id, ugv.node_arrival_time_min = plan.rendezvous_node, plan.ugv_arrival_time_min
                ugv.available_time_min = max(ugv.available_time_min, plan.ugv_arrival_time_min)
                for task in plan.tasks:
                    uav = next(u for u in uavs if u.uav_id == task.uav_id)
                    docked = task.reposition_only and not uav.airborne and uav.position == node and uav.landed_on_ugv_id == ugv.ugv_id
                    start = uav.available_time_min if task.reposition_only else max(uav.available_time_min, plan.ugv_arrival_time_min)
                    if not task.reposition_only or not docked:
                        own = task.energy if task.reposition_only else planner.energy.estimate_path(task.flight_plan.full_path, model._task_duration(task.cell, uav, land=False), model_id=uav.uav_id)
                        emit(uav.uav_id, task_id=task.cell.cell_id, task_type="recovery" if task.reposition_only else task.cell.canonical_task_type, uav_id=uav.uav_id, ugv_id=ugv.ugv_id, action="recover" if task.reposition_only else ("assist" if task.cell.is_road_inspection else "execute"), target_edge=task.cell.target_edge, target_node=plan.rendezvous_node, stage=stage * 2, start_time_min=start, end_time_min=task.arrival_time_min, energy_mean_wh=own.mean_wh, energy_upper_wh=own.upper_wh, distance_km=path_length(task.flight_plan.full_path), forecast_margin_wh=uav.battery_wh-model.config.uav_reserve_wh-task.energy.upper_wh, confidence=planner._task_confidence(uav, task.energy))
                        uav.battery_wh -= own.upper_wh
                        uav.position, uav.available_time_min = task.flight_plan.full_path[-1], task.arrival_time_min
                        uav.airborne = not task.reposition_only
                        uav.landed_on_ugv_id = ugv.ugv_id if task.reposition_only else None
                        if task.reposition_only:
                            ugv.available_time_min = max(ugv.available_time_min, uav.available_time_min)
                    if not task.reposition_only:
                        reserved_sites[uav.uav_id] = (ugv.ugv_id, plan.rendezvous_node)
                        remaining = [cell for cell in remaining if cell.cell_id != task.cell.cell_id]
                        uav.search_task_count += 1
                    else:
                        reserved_sites.pop(uav.uav_id, None)
                        forced_recovery.discard(uav.uav_id)
                    if task.reposition_only and task.charge_after_landing:
                        charge_start = max(uav.available_time_min, ugv.available_time_min)
                        if charge_start > uav.available_time_min:
                            emit(uav.uav_id, task_id=f"WAIT-{uav.uav_id}-{stage}", task_type="charge_rendezvous", uav_id=uav.uav_id, ugv_id=ugv.ugv_id, action="charge_wait", target_node=plan.rendezvous_node, stage=stage * 2 + (0 if docked else 1), start_time_min=uav.available_time_min, end_time_min=charge_start)
                        minutes = max(0.0, task.charge_target_wh - uav.battery_wh) / model.config.charging_power_w * 60
                        emit(uav.uav_id, task_id=f"CHARGE-{uav.uav_id}-{stage}", task_type="charge_rendezvous", uav_id=uav.uav_id, ugv_id=ugv.ugv_id, action="charge", target_node=plan.rendezvous_node, stage=stage * 2 + (0 if docked else 1), start_time_min=charge_start, end_time_min=charge_start + minutes, charge_minutes=minutes, charge_target_wh=task.charge_target_wh)
                        uav.battery_wh = task.charge_target_wh
                        uav.available_time_min = ugv.available_time_min = charge_start + minutes
        self.evaluation_records = tuple(planner.evaluation_network.records)
        return UnifiedChromosome(tuple(genes), self.name, tuple(sorted(cell.cell_id for cell in remaining)))

    def solve(self, problem: PlanningInput) -> UnifiedChromosome:
        """功能：对整个未来编码执行自适应破坏、完整修复和模拟退火接受。
        参数：当前快照、原染色体不可变前缀、冲突约束和建模服务。
        返回：全期最优可行个体；无阶段截断，未分配项明确保留。
        调用位置：初始规划及白名单全局事件触发的在线规划。
        """
        rng = random.Random(problem.model.config.random_seed + problem.round_index)
        current = best = self._construct(problem)
        initial_statistics = dict(self.repair_statistics)
        records = list(self.evaluation_records)
        weights = [1.0, 1.0, 1.0]
        self.alns_history = []

        def rank(individual: UnifiedChromosome) -> tuple:
            metrics = evaluate_individual(individual, search_priority_weights(problem.scenario.cells))
            return (len(individual.unassigned_task_ids), weighted_objective(metrics, problem.objectives))

        for iteration in range(problem.model.config.alns_iterations):
            searches = [g for g in current.genes if g.action in {"execute", "assist"} and not g.committed]
            if not searches:
                break
            operator = rng.choices(range(3), weights=weights)[0]
            count = max(1, round(len(searches) * problem.model.config.alns_destroy_fraction))
            if operator == 0:
                removed = rng.sample(searches, min(count, len(searches)))
            elif operator == 1:
                removed = sorted(searches, key=lambda g: g.end_time_min-g.start_time_min, reverse=True)[:count]
            else:
                actor = rng.choice(searches).uav_id
                removed = [g for g in searches if g.uav_id == actor]
            seed = [g for g in searches if g not in removed]
            rng.shuffle(removed)
            for gene in removed:
                # 跨全期改变机车匹配、任务顺序和服务节点，再统一修复路径/能量/时间。
                gene = replace(gene, uav_id=rng.choice(problem.uavs).uav_id, ugv_id=rng.choice(problem.ugvs).ugv_id, target_node=rng.choice(tuple(problem.model.road.nodes)))
                seed.insert(rng.randrange(len(seed)+1), gene)
            frozen = tuple(g for g in problem.individual.genes if g.committed)
            candidate = self._construct(replace(problem, individual=UnifiedChromosome(frozen + tuple(seed), self.name)), rng.randint(1, max(1, problem.model.config.future_tasks_per_sortie)))
            records.extend(self.evaluation_records)
            candidate_rank, current_rank = rank(candidate), rank(current)
            better = candidate_rank < rank(best)
            temperature = max(0.01, 0.2 * (1-iteration/max(1, problem.model.config.alns_iterations)))
            accepted = candidate_rank <= current_rank or (candidate_rank[0] == current_rank[0] and rng.random() < exp(min(0.0, (current_rank[1]-candidate_rank[1])/temperature)))
            if accepted:
                current = candidate
            if better:
                best = candidate
            weights[operator] = 0.8 * weights[operator] + 0.2 * (5 if better else 2 if accepted else 0.5)
            self.alns_history.append({"iteration": iteration+1, "operator": ("random", "worst_duration", "uav_route")[operator], "gene_count": len(candidate.genes), "unassigned": len(candidate.unassigned_task_ids), "accounted_tasks": len(candidate.unassigned_task_ids)+sum(g.action in {"execute", "assist"} and not g.committed for g in candidate.genes), "objective": candidate_rank[1], "accepted": accepted})
        self.evaluation_records = tuple(records)
        self.repair_statistics = initial_statistics | {"whole_horizon_iterations": len(self.alns_history), "stage_limit": None}
        return best
