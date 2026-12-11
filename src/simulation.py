# _*_coding:UTF-8_*_
"""
开发者: NBT
开发时间: 2026-11-10
文件名: simulation.py
功能说明: 执行多 UGV 多 UAV 灾区覆盖搜索、在线障碍发现和安全充电仿真
版本号：2.0
"""

from __future__ import annotations

from dataclasses import replace

import csv
import json
import math
from pathlib import Path
from typing import Callable

import numpy as np

from config import (
    EVENT_CSV,
    EXECUTION_PROTOCOL,
    MAP_FIGURE,
    RESULT_JSON,
    ROUND_CSV,
    SCHEDULE_FIGURE,
    SimulationConfig,
    ENERGY_FIGURE,
    FINAL_VIZ_DIR,
    ensure_directories,
    SCENARIO_FILE,
)
from .models import Point, SearchCell, UGVGroupPlan, UAVState, UGVState
from .planning import AirPathPlanner, EnergyEstimator, RoadNetwork, path_length, point_to_segment_distance
from .scenario import Scenario
from .problem_model import ScenarioProvider, PlanningAlgorithm, segment_coverage_tasks
from .logging_utils import get_run_logger
from .scheduler import ThreeLayerScheduler
from .energy_prediction_vehicle_adapter import VehicleEnergyPredictor


def save_simulation_outputs(
    scenario: Scenario,
    result: dict[str, object],
    include_figures: bool = True,
    include_batch_figures: bool = True,
) -> None:
    """功能：把单场景结构化结果和兼容图表统一写入 out 根目录。
    参数：scenario、result 为场景和结果，两个布尔参数分别控制单图及十图汇总图。
    返回：无。
    调用位置：单场景保存和十地图批量结束后的默认地图同步。
    """

    RESULT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    with ROUND_CSV.open("w", encoding="utf-8", newline="") as file:
        rows = result["round_metrics"]  # 每个元素是一轮覆盖进展与任务时间指标。
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()) if rows else ["round"])  # 使用首轮字段顺序。
        writer.writeheader()
        writer.writerows(rows)
    with EVENT_CSV.open("w", encoding="utf-8", newline="") as file:
        rows = result["events"]  # 时间顺序事件字典列表。
        fields = sorted({key for row in rows for key in row}) if rows else ["event"]  # 事件字段并集。
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    if include_figures:
        from .visualization import save_figures, save_final_visualizations

        save_figures(scenario, result, MAP_FIGURE, ENERGY_FIGURE, SCHEDULE_FIGURE)
        save_final_visualizations(
            scenario,
            result,
            FINAL_VIZ_DIR,
            include_batch_figures=include_batch_figures,
        )


class SearchRescueSimulation:
    """功能：组织场景加载、滚动调度、事件执行和结果输出。
    参数：config 为仿真参数，scenario_path 可替换外部场景文件。
    返回：可执行的协同搜索仿真对象。
    调用位置：main.py 主入口。
    """

    def __init__(
        self,
        config: SimulationConfig,
        scenario_path: Path = SCENARIO_FILE,
        progress_callback: Callable[[str], None] | None = None,
        allocator: object | None = None,
        algorithm: PlanningAlgorithm | None = None,
    ) -> None:
        """功能：加载场景并构造规划、调度和随机环境对象。
        参数：config 为仿真配置，scenario_path 为外部场景路径。
        返回：无，初始化当前仿真对象。
        调用位置：main.py 和系统测试。
        """

        ensure_directories()
        self.progress_callback = progress_callback  # 接收实时进度文本的回调函数；为 None 时不输出。
        self.logger = get_run_logger()
        self.config = config  # 本次仿真的速度、电量、置信度和随机种子等参数。
        self.rng = np.random.default_rng(config.random_seed)  # 隐藏障碍和实际能耗共用的可复现随机数生成器。
        capacities = {f"UAV-{i}": config.uav_capacity_wh(f"UAV-{i}") for i in range(1, 5)}
        self.scenario: Scenario = ScenarioProvider.load(scenario_path, capacities)
        self.scenario.cells = segment_coverage_tasks(self.scenario.cells, config.coverage_segment_max_km)
        self.road = RoadNetwork(self.scenario.nodes, self.scenario.edges, config.road_slope_weight, config.road_turn_weight)  # UGV 道路拓扑、坡度转弯代价和路径缓存。
        self.air = AirPathPlanner(self.scenario.no_fly_zones, config.no_fly_clearance_km)  # UAV 禁飞区绕行规划器。
        self.energy = EnergyEstimator(config)  # UAV 概率能耗预测器。
        self.vehicle_energy = VehicleEnergyPredictor(config.energy_model_device if config.energy_model_device != "auto" else "cpu")  # 本地部署的5.0车辆TCN。
        self.scheduler = ThreeLayerScheduler(self.road, self.air, self.energy, config, allocator=allocator, algorithm=algorithm, vehicle_energy=self.vehicle_energy)
        self.hidden_obstacles = self._load_blocked_edges()  # 兼容结果字段名；真值仅来自地图，所有算法共用。
        self.covered_cells: set[str] = set()  # 已完成的区域覆盖或检查点任务编号。
        self.found_victims: set[str] = set()  # 已由 UAV 航迹检测到的人员编号。
        self.events: list[dict[str, object]] = []  # 按发生顺序保存的移动、搜索、充电和发现事件。
        self.round_metrics: list[dict[str, object]] = []  # 每轮结束时的覆盖、人员、障碍和时间指标。
        self.chromosome_history: list[dict[str, object]] = []  # 每轮统一任务染色体历史。
        # path_history 记录每架 UAV 的累计二维航迹，初始值为各自起点。
        self.path_history: dict[str, list[Point]] = {uav.uav_id: [uav.position] for uav in self.scenario.uavs}
        self._progress(
            "场景加载完成："
            f"{self.scenario.name}（{self.scenario.scenario_type}），"
            f"道路节点 {len(self.scenario.nodes)}、道路边 {len(self.scenario.edges)}、"
            f"搜索单元 {len(self.scenario.cells)}、人员 {len(self.scenario.victims)}、"
            f"UGV {len(self.scenario.ugvs)}、UAV {len(self.scenario.uavs)}、"
            f"地图固定阻断边 {len(self.hidden_obstacles)}"
        )

    def _progress(self, message: str) -> None:
        """功能：向命令行进度回调发送一条仿真状态消息。
        参数：message 为当前阶段的中文进度文本。
        返回：无。
        调用位置：初始化、滚动规划、事件执行和仿真结束阶段。
        """

        if getattr(self, "logger", None) is not None:
            self.logger.info(message)
        if self.progress_callback is not None:
            self.progress_callback(message)

    def _load_blocked_edges(self) -> set[tuple[str, str]]:
        """功能：读取地图固定断路并检查剩余道路连通性。
        参数：无，使用地图原数据中的阻断集合。
        返回：不会切断整个道路网络的无向道路边键集合。
        调用位置：初始化阶段。
        """

        obstacles = set(self.scenario.blocked_edges)
        if not self._road_remains_connected(obstacles):
            raise ValueError("地图原始断路集合切断道路网络，无法保证 UGV 可达")
        return obstacles

    def _road_remains_connected(self, blocked: set[tuple[str, str]]) -> bool:
        """功能：检查移除给定阻断边后道路网络是否仍连通。
        参数：blocked 为假设阻断的无向道路边集合。
        返回：所有道路节点仍位于同一连通分量时为 True。
        调用位置：隐藏道路障碍抽样阶段。
        """

        if not self.scenario.nodes:
            return True
        adjacency: dict[str, list[str]] = {node_id: [] for node_id in self.scenario.nodes}  # 排除假设阻断边后的邻接表。
        for edge in self.scenario.edges:
            if edge.key in blocked:
                continue
            adjacency[edge.start].append(edge.end)
            adjacency[edge.end].append(edge.start)
        pending = [next(iter(self.scenario.nodes))]  # 深度优先遍历中等待访问的节点栈。
        visited: set[str] = set()  # 已从起始节点可达的道路节点集合。
        while pending:
            node_id = pending.pop()  # 当前从栈中取出的道路节点编号。
            if node_id in visited:
                continue
            visited.add(node_id)
            pending.extend(adjacency[node_id])
        return len(visited) == len(self.scenario.nodes)

    def _record(self, event_type: str, actor: str, time_min: float, **payload: object) -> None:
        """功能：追加带时间戳的仿真事件。
        参数：事件类型、执行主体、时刻以及额外字段。
        返回：无。
        调用位置：障碍、飞行、充电和发现事件处理。
        """

        self.events.append({"event": event_type, "actor": actor, "time_min": round(float(time_min), 4), **payload})
        # 完整逐窗观测保留在场景 JSON。
        if event_type in {"uav_energy_observation", "ugv_energy_observation"} and not payload.get("replan_reason"):
            return
        detail = ", ".join(f"{key}={len(value)} samples" if key == "wind_trace" else f"{key}={value}" for key, value in payload.items())
        suffix = f"，{detail}" if detail else ""
        self._progress(f"事件 t={float(time_min):.2f} min：{event_type}，主体={actor}{suffix}")

    def _move_ugv(self, ugv: UGVState, target_node: str, *, one_edge: bool = False) -> tuple[str, float]:
        """功能：沿固定道路移动 UGV，遇到未知障碍时在线增量重规划。
        参数：ugv 为车辆状态，target_node 为目标道路节点。
        返回：实际到达节点及绝对时刻，时间单位 min。
        调用位置：分组汇合计划执行阶段。
        """

        current = ugv.node_id  # UGV 当前实际所在道路节点。
        if current == target_node:
            return current, ugv.node_arrival_time_min
        arrival = ugv.available_time_min  # UGV 当前累计绝对时刻，单位 min。
        while current != target_node:
            route = self.road.shortest_path(current, target_node)  # 基于当前已知阻断信息规划的剩余路径。
            if not route:
                # reachable 保存可替代节点的（启发式代价、节点编号、道路路径）。
                reachable: list[tuple[float, str, tuple[str, ...]]] = []
                for candidate in self.road.nodes:
                    candidate_route = self.road.shortest_path(current, candidate)  # 到当前替代节点的可行路径。
                    if candidate_route:
                        geometric_gap = self.scenario.nodes[candidate].distance_to(self.scenario.nodes[target_node])  # 替代点到原汇合点的直线差距。
                        reachable.append((self.road.route_length(candidate_route) + 2.0 * geometric_gap, candidate, candidate_route))
                if not reachable:
                    self._record("ugv_unreachable", ugv.ugv_id, arrival, target_node=target_node)
                    return current, arrival
                _, fallback_node, fallback_route = min(reachable, key=lambda item: item[0])  # 启发式代价最低的备用汇合点及路径。
                self._record(
                    "rendezvous_adjusted",
                    ugv.ugv_id,
                    arrival,
                    requested_node=target_node,
                    actual_node=fallback_node,
                    reason="已知障碍导致原汇合点不可达",
                )
                target_node = fallback_node
                route = fallback_route
            if len(route) < 2:
                if current == target_node:
                    break
                self._record("ugv_unreachable", ugv.ugv_id, arrival, target_node=target_node)
                return current, arrival
            next_node = route[1]  # 当前路径中即将驶入的下一个道路节点。
            edge_key = tuple(sorted((current, next_node)))  # 即将通过的规范化无向道路边键。
            if edge_key in self.hidden_obstacles:
                arrival += self.config.ugv_obstacle_check_min
                if self.road.discover_blocked(edge_key):
                    self._record("obstacle_discovered", ugv.ugv_id, arrival, source="ugv_arrival", edge=f"{current}-{next_node}")
                    self._record("road_repair_replan", ugv.ugv_id, arrival, failed_edge=f"{current}-{next_node}", returned_to_node=current, strategy="return_to_previous_vertex_and_replan")
                    if one_edge:
                        break
                    continue
                self._record(
                    "blocked_edge_rejected",
                    ugv.ugv_id,
                    arrival,
                    edge=f"{current}-{next_node}",
                )
                raise RuntimeError(f"道路规划返回已阻断边 {current}-{next_node}，拒绝执行车辆移动")
            profile = self.road.edge_profile(current, next_node)  # 当前道路边的几何、坡度和转弯属性。
            distance = profile["length_km"]  # 当前道路边长度，单位 km。
            travel_time = self.road.edge_time_min(current, next_node, self.config.ugv_speed_kmh)  # 含坡度和转弯影响的通过时间，单位 min。
            seconds = max(1, int(math.ceil(travel_time * 60.0)))  # 当前道路边的逐秒模型推理步数。
            if hasattr(self, "vehicle_energy"):
                power_samples = [self.vehicle_energy.predict_second(ugv.ugv_id, self.config.ugv_speed_kmh, 0.0, profile["slope_percent"]) for _ in range(seconds)]  # 只使用当前及历史车辆运动状态的逐秒TCN结果。
                second_weights = [min(1.0, max(0.0, travel_time*60-index)) for index in range(seconds)]
                energies = [sample["power_mean_w"]*weight/3600 for sample,weight in zip(power_samples,second_weights)]
                vehicle_energy_wh = sum(energies)
                # 车辆真实计量值由仿真环境根据坡度和转弯扰动生成，更新只发生在整条道路边结束后。
                physical_factor = 1.0 + 0.025 * abs(profile["slope_percent"]) / 10.0 + 0.04 * abs(profile["turn_angle_deg"]) / 90.0
                actual_vehicle_energy_wh = vehicle_energy_wh * physical_factor
                window_size = max(1, int(round(self.config.energy_observation_interval_s)))
                for first in range(0, seconds, window_size):
                    end = min(first+window_size, seconds)
                    window_base = sum(energies[first:end])
                    window_actual = window_base*physical_factor
                    online_state = self.vehicle_energy.update_online_rls(ugv.ugv_id, window_base, window_actual)
                    self._record("ugv_energy_observation", ugv.ugv_id, arrival+min(end/60, travel_time), window_baseline_wh=window_base, window_actual_wh=window_actual, window_duration_s=min(end,travel_time*60)-first, remaining_baseline_wh=sum(energies[end:]), remaining_duration_s=max(0.0, travel_time*60-end))
            else:
                power_samples = [{"power_mean_w": 0.0, "power_interval_half_width_w": 0.0}]
                vehicle_energy_wh = 0.0
                actual_vehicle_energy_wh = 0.0
                online_state = {"update_count": 0, "theta_scale": 1.0, "residual_std_wh": 0.0}
            origin_node = current
            departure_time = arrival
            arrival += travel_time
            current = next_node
            ugv.route_history.append(current)
            self._record("ugv_move", ugv.ugv_id, arrival, node=current, from_node=origin_node, departure_time_min=round(departure_time, 4), travel_time_min=round(travel_time, 4), distance_km=distance, slope_percent=round(profile["slope_percent"], 3), turn_angle_deg=round(profile["turn_angle_deg"], 3), route_cost=round(profile["route_cost"], 4), predicted_energy_wh=round(vehicle_energy_wh, 4), actual_energy_wh=round(actual_vehicle_energy_wh, 4), online_rls_updates=online_state.get("update_count", 0), online_rls_scale=round(float(online_state.get("theta_scale", 1.0)), 6), mean_power_w=round(float(np.mean([sample["power_mean_w"] for sample in power_samples])), 3), mean_interval_half_width_w=round(float(np.mean([sample["power_interval_half_width_w"] for sample in power_samples])), 3))
            if one_edge:
                break
        ugv.node_id = current
        ugv.available_time_min = arrival
        ugv.node_arrival_time_min = arrival
        for uav in self.scenario.uavs:
            if not uav.airborne and uav.landed_on_ugv_id == ugv.ugv_id:
                uav.position = self.scenario.nodes[current]
                uav.available_time_min = max(uav.available_time_min, arrival)
        return current, arrival

    def _search_cell(self, uav: UAVState, cell: SearchCell, time_min: float, inspection_path: tuple[Point, ...]) -> None:
        """功能：登记区域或检查点任务并判断检测航迹附近的待救援人员。
        参数：uav 为执行无人机，cell 为任务单元，inspection_path 为实际检测航迹。
        返回：无。
        调用位置：UAV 完成出航段后。
        """

        from .problem_model import SCOUT_PREFIX, route_scout_cell

        optional = cell.cell_id.startswith(SCOUT_PREFIX)
        if cell.is_road_inspection and cell.target_edge:
            edge = tuple(sorted(cell.target_edge))
            point = route_scout_cell(self.road, edge).center
            distance = min((point_to_segment_distance(point, first, last)
                            for first, last in zip(inspection_path, inspection_path[1:])),
                           default=min((point.distance_to(sample) for sample in inspection_path),
                                       default=float("inf")))
            if distance <= self.config.uav_road_inspection_radius_km:
                self._record("road_edge_observed", uav.uav_id, time_min, edge="-".join(edge),
                             blocked=edge in self.hidden_obstacles, task_id=cell.cell_id, optional=optional)
        if optional:
            return
        self.covered_cells.add(cell.cell_id)
        self._record("cell_covered", uav.uav_id, time_min, cell_id=cell.cell_id, task_type=cell.task_type, canonical_task_type=cell.canonical_task_type)
        # victim_id 和 position 分别表示当前待判断人员的编号与真实坐标。
        for victim_id, position in self.scenario.victims.items():
            if cell.is_coverage:
                detected = any(  # 区域任务中，人员是否落在任一扫掠航段的探测半径内。
                    point_to_segment_distance(position, first, second) <= self.config.victim_detection_radius_km
                    for first, second in zip(inspection_path[:-1], inspection_path[1:])
                )
            else:
                detected = cell.center.distance_to(position) <= self.config.victim_detection_radius_km  # 检查点及道路排查任务均按有效单点检测。
            if victim_id not in self.found_victims and detected:
                self.found_victims.add(victim_id)
                self._record("victim_found", uav.uav_id, time_min, victim_id=victim_id, cell_id=cell.cell_id)

    def _simulate_uav_energy(self, uav: UAVState, points: tuple[Point, ...], duration_s: float, *, speed_mps: float | None = None) -> tuple[float, float, list[dict[str, object]]]:
        """功能：按秒推进动态风场下的4.1 TCN仿真能耗并因果更新机载RLS。
        参数：uav为执行无人机，points为实际航迹，duration_s为任务时长。
        返回：离线初始风预测能耗、动态风仿真能耗及逐秒遥测记录。
        调用位置：每次UAV飞行任务执行阶段。
        """

        from .energy_prediction_adapter import action_profile
        horizontal_speed = self.config.uav_speed_kmh / 3.6 if speed_mps is None else speed_mps
        headings, turns, speeds, weights = action_profile(points, duration_s, horizontal_speed)
        total_seconds = len(headings)
        if not total_seconds:
            return 0.0, 0.0, []
        baseline_total = actual_total = 0.0
        telemetry: list[dict[str, object]] = []
        baseline_window = actual_window = 0.0
        mission_id = "persistent"  # 各机型独立校正，完成动作后因果提交到下一轮规划。
        elapsed = uav.available_time_min * 60.0 + np.arange(total_seconds)
        scale = max(self.config.wind_update_interval_s, 1.0)
        # 固定种子的全局平滑风场，各算法在同一绝对时刻遭遇相同环境。
        phases = np.random.default_rng(self.config.random_seed + 9107).uniform(-math.pi, math.pi, 4)
        speed_offset = 0.58 * np.sin(2 * math.pi * elapsed / scale + phases[0]) + 0.42 * np.sin(2 * math.pi * elapsed / (scale * 2.7) + phases[1])
        direction_offset = 0.62 * np.sin(2 * math.pi * elapsed / (scale * 1.8) + phases[2]) + 0.38 * np.sin(2 * math.pi * elapsed / (scale * 3.1) + phases[3])
        winds = np.maximum(0.0, self.config.energy_wind_speed_mps + self.config.wind_speed_amplitude_mps * speed_offset)
        directions = (self.config.energy_wind_direction_deg + self.config.wind_direction_amplitude_deg * direction_offset) % 360.0
        adapter = self.energy.adapter
        # 环境私有数组不传给分配器或RLS；批量计算只是独立因果窗口的数值优化。
        baseline_powers = adapter.predict_power_series(headings, turns, np.full(total_seconds, self.config.energy_wind_speed_mps), np.full(total_seconds, self.config.energy_wind_direction_deg), uav.uav_id, speed_mps=speeds)
        actual_powers = adapter.predict_power_series(headings, turns, winds, directions, uav.uav_id, speed_mps=speeds)
        window_size = max(1, int(round(self.config.energy_observation_interval_s)))
        for start in range(0, total_seconds, window_size):
            end = min(start + window_size, total_seconds)
            baseline_window = float(baseline_powers[start:end] @ weights[start:end] / 3600.0)
            # 预测时仅使用此前RLS状态和初始风任务前预测。
            forecast, lower, upper = adapter.forecast_online_window(mission_id, baseline_window, uav.uav_id, (end - start) / 5.0)
            actual_window = 0.0
            for second in range(start, end):
                base_power, actual_power = float(baseline_powers[second]), float(actual_powers[second])
                actual_wh = float(actual_power * weights[second] / 3600.0)
                baseline_total += float(base_power * weights[second] / 3600.0)
                actual_total += actual_wh
                actual_window += actual_wh
                telemetry.append({"second": second + 1, "wind_speed_mps": round(float(winds[second]), 3), "wind_direction_deg": round(float(directions[second]), 2), "baseline_power_w": round(base_power, 3), "actual_power_w": round(actual_power, 3), "actual_energy_wh": round(actual_wh, 6)})
            telemetry[-1].update(window_baseline_wh=baseline_window, window_actual_wh=actual_window, online_forecast_wh=forecast, online_lower_wh=lower, online_upper_wh=upper)
            # 尾窗保留原模型update_window接口；其单位是一个更新窗，报告单独说明。
            state = adapter.update_online_rls(mission_id, baseline_window, actual_window, model_id=uav.uav_id)
            telemetry[-1]["rls_update_count"] = state["update_count"]
            telemetry[-1]["rls_scale"] = round(float(state["theta_scale"]), 6)
            self._record("uav_energy_observation", uav.uav_id,
                         uav.available_time_min + float(weights[:end].sum()) / 60.0,
                         window_baseline_wh=baseline_window, window_actual_wh=actual_window,
                         window_duration_s=float(weights[start:end].sum()))
        return float(baseline_total), float(actual_total), telemetry

    def _execute_group(self, plan: UGVGroupPlan) -> None:
        """功能：执行一辆 UGV 及其 UAV 组的移动、搜索和充电。
        参数：plan 为三层调度器生成的分组计划。
        返回：无，车辆状态和事件列表被原地更新。
        调用位置：run 每轮执行阶段。
        """

        ugv = next(item for item in self.scenario.ugvs if item.ugv_id == plan.ugv_id)  # 当前分组所属 UGV 的动态状态。
        needs_recovery = any(task.reposition_only for task in plan.tasks)
        # 先标记从原车辆起飞的资源，车辆移动不能把待执行航线的起点一起搬走。
        departing = {task.uav_id for task in plan.tasks if not task.reposition_only}
        for uav in self.scenario.uavs:
            if uav.uav_id in departing:
                uav.landed_on_ugv_id = None
        if plan.rendezvous_node != ugv.node_id:
            actual_node, ugv_arrival = self._move_ugv(ugv, plan.rendezvous_node)
        else:
            actual_node, ugv_arrival = ugv.node_id, ugv.node_arrival_time_min
        charge_end = max(ugv_arrival, ugv.available_time_min)  # 车辆已到达不代表单接口充电队列已空闲。
        for task in plan.tasks:
            uav = next(item for item in self.scenario.uavs if item.uav_id == task.uav_id)  # 当前任务对应的 UAV 动态状态。
            docked = task.reposition_only and not uav.airborne and uav.landed_on_ugv_id == ugv.ugv_id and uav.position == self.scenario.nodes[actual_node]
            flight_plan = task.flight_plan  # 评价阶段生成的完整五阶段飞行计划。
            if flight_plan is None or actual_node != plan.rendezvous_node:
                destination = self.scenario.nodes[actual_node] if task.reposition_only else task.inspection_path[-1]
                flight_plan = self.air.plan_flight(uav.position, task.inspection_path, destination, airborne=uav.airborne, land=task.reposition_only)
            full_path = flight_plan.full_path  # 执行层直接使用自检、起飞、任务、返航和降落的统一轨迹。
            phase_time = uav.available_time_min
            takeoff_overhead = 0.0
            if not uav.airborne and not docked:
                self._record("uav_preflight_check", uav.uav_id, phase_time, status="passed", check_stage="parked_before_takeoff", ugv_id=uav.landed_on_ugv_id)
                phase_time += self.config.uav_preflight_check_min
                self._record("uav_motor_check", uav.uav_id, phase_time, status="passed", check_stage="after_motor_start", ugv_id=uav.landed_on_ugv_id)
                phase_time += self.config.uav_motor_check_min
                takeoff_overhead = self.config.uav_preflight_check_min + self.config.uav_motor_check_min + self.config.uav_takeoff_landing_min / 2.0
                self._record("uav_takeoff", uav.uav_id, phase_time, ugv_id=uav.landed_on_ugv_id, flight_purpose="search" if not task.reposition_only else "recovery")
                uav.airborne = True
                uav.landed_on_ugv_id = None
            inspection_delay = task.cell.check_delay_min if not task.cell.is_coverage and not task.reposition_only else 0.0
            flight_time = path_length(full_path) / self.config.uav_speed_kmh * 60.0
            if docked:
                baseline_energy, flight_energy, power_trace = 0.0, 0.0, []
            else:
                landing_overhead = self.config.uav_takeoff_landing_min / 2.0 if task.reposition_only else 0.0
                duration_s = (flight_time + inspection_delay + takeoff_overhead + landing_overhead) * 60.0
                baseline_energy, flight_energy, power_trace = self._simulate_uav_energy(uav, full_path, duration_s)
            air_arrival = uav.available_time_min + takeoff_overhead + flight_time + inspection_delay
            hover_wait = max(0.0, ugv_arrival - air_arrival) if task.reposition_only and not docked else 0.0
            hover_baseline = hover_energy = 0.0
            hover_trace: list[dict[str, object]] = []
            if hover_wait > 0.0:
                hover_baseline, hover_energy, hover_trace = self._simulate_uav_energy(
                    replace(uav, available_time_min=uav.available_time_min + duration_s / 60.0),
                    (self.scenario.nodes[actual_node], self.scenario.nodes[actual_node]),
                    hover_wait * 60.0,
                    speed_mps=0.0,
                )
                self._record("uav_hover_wait", uav.uav_id, ugv_arrival, ugv_id=ugv.ugv_id, node_id=actual_node, wait_minutes=round(hover_wait, 4), baseline_energy_wh=round(hover_baseline, 4), actual_energy_wh=round(hover_energy, 4))
            raw_actual_energy = flight_energy + hover_energy
            available_before = uav.battery_wh - self.config.uav_reserve_wh  # 不动用安全储备时的可用能量，单位 Wh。
            energy_limited = raw_actual_energy > available_before  # 实际抽样能耗是否超过安全可用量。
            # 当前任务不可抢占，但任务完成后必须优先返航。无论是搜索还是回收，
            # 实际扣电都不能穿过 90 Wh 储备线；超出部分作为在线能耗超限记录，
            # 由后续全局重规划安排补能或安全回收。
            discharge_limit = uav.battery_wh if getattr(self, "allow_reserve_use", False) else available_before
            actual_energy = min(raw_actual_energy, max(0.0, discharge_limit))
            battery_before = uav.battery_wh
            uav.available_time_min = air_arrival + hover_wait
            if task.reposition_only and not docked:
                uav.available_time_min += self.config.uav_takeoff_landing_min / 2.0
            uav.battery_wh -= actual_energy
            self._record("uav_energy_trace", uav.uav_id, uav.available_time_min, offline_initial_energy_wh=round(baseline_energy + hover_baseline, 4), dynamic_wind_energy_wh=round(actual_energy, 4), raw_actual_energy_wh=round(raw_actual_energy, 4), raw_reserve_margin_wh=round(available_before - raw_actual_energy, 4), planned_upper_wh=round(task.energy.upper_wh, 4), battery_before_wh=round(battery_before, 4), battery_after_wh=round(uav.battery_wh, 4), energy_limited=energy_limited, hover_wait_min=round(hover_wait, 4), hover_energy_wh=round(hover_energy, 4), rls_updates=sum("rls_update_count" in row for row in power_trace + hover_trace), wind_trace=power_trace + hover_trace)
            uav.position = full_path[-1]
            self.path_history[uav.uav_id].extend(full_path[1:])
            uav.energy_history.append((uav.available_time_min, uav.battery_wh))
            if task.reposition_only:
                uav.airborne = False
                uav.landed_on_ugv_id = ugv.ugv_id
                self._record("uav_landing", uav.uav_id, uav.available_time_min, ugv_id=ugv.ugv_id, node_id=actual_node, on_vehicle=True, position_x=uav.position.x, position_y=uav.position.y)
                self._record(
                    "uav_reposition",
                    uav.uav_id,
                    uav.available_time_min,
                    ugv_id=ugv.ugv_id,
                    node_id=actual_node,
                    distance_km=0.0 if docked else path_length(full_path),
                    energy_realized_wh=round(actual_energy, 3),
                    hover_wait_min=round(hover_wait, 4),
                    hover_energy_wh=round(hover_energy, 4),
                    energy_limited=energy_limited,
                    recovery_minutes=round(max(0.0, uav.available_time_min - (air_arrival - takeoff_overhead - flight_time - inspection_delay)), 4),
                )
                if not task.charge_after_landing:
                    continue
                self._record("charge_rendezvous", uav.uav_id, max(uav.available_time_min, charge_end), ugv_id=ugv.ugv_id, node_id=actual_node)
                charge_start = max(uav.available_time_min, charge_end)  # 同时满足 UAV 到达和充电接口空闲的充电开始时刻。
                self._record("uav_charge_started", uav.uav_id, charge_start, ugv_id=ugv.ugv_id, node_id=actual_node, planned_minutes=task.charge_minutes)
                charge_minutes = max(0.0, task.charge_minutes)
                charged_wh = min(self.config.uav_capacity_wh(uav.uav_id) - uav.battery_wh, charge_minutes * self.config.charging_power_w / 60.0)
                charge_minutes = max(0.0, charged_wh) / self.config.charging_power_w * 60.0
                charge_end = charge_start + charge_minutes
                uav.battery_wh += max(0.0, charged_wh)
                uav.available_time_min = charge_end
                ugv.available_time_min = charge_end
                uav.energy_history.append((charge_end, uav.battery_wh))
                self._record(
                    "uav_charge",
                    uav.uav_id,
                    charge_end,
                    ugv_id=ugv.ugv_id,
                    node_id=actual_node,
                    charge_minutes=round(charge_minutes, 3),
                    charge_wait_min=round(charge_start - (air_arrival + hover_wait + (self.config.uav_takeoff_landing_min / 2.0 if not docked else 0.0)), 4),
                    charged_wh=round(max(0.0, charged_wh), 4),
                    planned_target_wh=round(task.charge_target_wh, 4),
                    battery_after_wh=round(uav.battery_wh, 4),
                    reason="reposition_only",
                )
                continue
            uav.airborne = True
            uav.landed_on_ugv_id = None
            self._record(
                "uav_search",
                uav.uav_id,
                uav.available_time_min,
                cell_id=task.cell.cell_id,
                distance_km=0.0 if docked else path_length(full_path),
                energy_mean_wh=round(task.energy.mean_wh, 3),
                energy_upper_wh=round(task.energy.upper_wh, 3),
                energy_realized_wh=round(actual_energy, 3),
                energy_limited=energy_limited,
                task_type=task.cell.task_type,
                canonical_task_type=task.cell.canonical_task_type,
                inspection_delay_min=round(inspection_delay, 3),
                coverage_path_points=len(task.inspection_path),
            )
            uav.search_task_count += 1
            inspection = flight_plan.mission_path if task.cell.cell_id.startswith("SCOUT:") else task.inspection_path
            self._search_cell(uav, task.cell, uav.available_time_min, inspection)
        if needs_recovery:
            ugv.available_time_min = max(charge_end, *(task_uav.available_time_min for task_uav in self.scenario.uavs if task_uav.landed_on_ugv_id == ugv.ugv_id))

    def run(self, *, task_releases: tuple[tuple[float, SearchCell], ...] = ()) -> dict[str, object]:
        """功能：启动事件驱动滚动规划执行。
        参数：task_releases 为运行中发布的任务及其绝对时刻，分钟。
        返回：结构化任务与能耗结果。
        调用位置：命令行入口和实验测试。
        """

        from .execution import run_event_simulation
        return run_event_simulation(self, task_releases=task_releases)

    def _build_result(self, stop_reason: str = "unknown") -> dict[str, object]:
        """功能：整理仿真对象状态为可序列化结果。
        参数：无。
        返回：结果字典。
        调用位置：run 完成后和 save_outputs。
        """

        mission_time = max(  # 所有 UAV 和 UGV 中最后完成者的时刻，单位 min。
            [uav.available_time_min for uav in self.scenario.uavs] + [ugv.available_time_min for ugv in self.scenario.ugvs],
            default=0.0,
        )
        minimum_uav_energy = min(  # 全部 UAV 历史记录中的最低剩余电量，单位 Wh。
            (energy for uav in self.scenario.uavs for _, energy in uav.energy_history),
            default=self.config.uav_battery_wh,
        )
        victims_complete = len(self.found_victims) == len(self.scenario.victims)
        searches_complete = len(self.covered_cells) == len(self.scenario.cells)
        recovered = all(not uav.airborne and uav.landed_on_ugv_id is not None for uav in self.scenario.uavs)
        found_time = max((float(e["time_min"]) for e in self.events if e["event"] == "victim_found"), default=0.0) if victims_complete else None
        search_time = max((float(e["time_min"]) for e in self.events if e["event"] == "cell_covered"), default=0.0) if searches_complete else None
        last_landing = max((e["time_min"] for e in self.events if e["event"] == "uav_landing"), default=0.0)
        mission_complete_time = max(search_time, last_landing) if searches_complete and recovered else None
        uav_energy = sum(float(e.get("raw_actual_energy_wh", 0)) for e in self.events if e["event"] == "uav_energy_trace")
        ugv_energy = sum(float(e.get("actual_energy_wh", 0)) for e in self.events if e["event"] == "ugv_move")
        trace_count = sum(e["event"] == "uav_energy_trace" for e in self.events)
        exceed_count = sum(e["event"] == "uav_energy_trace" and float(e.get("raw_reserve_margin_wh", 0)) < 0 for e in self.events)
        original_tasks = {}
        for cell in self.scenario.cells:
            original_tasks.setdefault(cell.parent_cell_id or cell.cell_id, []).append(cell.cell_id)
        completed_original = sorted(task for task, parts in original_tasks.items() if set(parts) <= self.covered_cells)
        return {
            "version": "2.0",
            "execution_protocol": EXECUTION_PROTOCOL,
            "initial_known_blocked_edges": [],
            "scenario": self.scenario.name,
            "scenario_type": self.scenario.scenario_type,
            "victim_count": len(self.scenario.victims),
            "seed": self.config.random_seed,
            "confidence": self.config.confidence,
            "uav_speed_kmh": self.config.uav_speed_kmh,
            "ugv_speed_kmh": self.config.ugv_speed_kmh,
            "uav_energy_consumption_factor": self.config.uav_energy_consumption_factor,
            "task_balance_weight": self.config.task_balance_weight,
            "uav_reserve_wh": self.config.uav_reserve_wh,
            "uav_battery_limits_wh": {f"UAV-{i}": self.config.uav_capacity_wh(f"UAV-{i}") for i in range(1, 5)},
            "energy_model_source": self.energy.source,
            "energy_model_version": self.energy.model_version,
            "energy_interval_method": self.energy.interval_method,
            "energy_training_rows": self.energy.training_rows,
            "allocator": self.scheduler.algorithm.name,
            "algorithm": self.scheduler.algorithm.name,
            "uav_count": len(self.scenario.uavs), "ugv_count": len(self.scenario.ugvs),
            "objective_weights": dict(self.config.objective_weights),
            "planning_history": self.scheduler.planning_history,
            "planning_status": "complete" if searches_complete and recovered else "incomplete",
            "hidden_obstacles": [list(edge) for edge in sorted(self.hidden_obstacles)],
            "blocked_edges": [list(edge) for edge in sorted(self.hidden_obstacles)],
            "ugv_routes": {ugv.ugv_id: list(ugv.route_history) for ugv in self.scenario.ugvs},
            "discovered_obstacles": [list(edge) for edge in sorted(self.road.known_blocked)],
            "coverage_ratio": len(self.covered_cells) / len(self.scenario.cells),
            "covered_cells": sorted(self.covered_cells),
            "original_task_count": len(original_tasks),
            "completed_original_tasks": completed_original,
            "remaining_original_tasks": sorted(set(original_tasks)-set(completed_original)),
            "coverage_task_parts": original_tasks,
            "victims_found": sorted(self.found_victims),
            "victims_missing": sorted(self.scenario.victims.keys() - self.found_victims),
            "route_scout_observations": sum(e["event"] == "road_edge_observed" and e.get("optional", False)
                                            for e in self.events),
            "all_victims_found": len(self.found_victims) == len(self.scenario.victims),
            "all_search_tasks_completed": len(self.covered_cells) == len(self.scenario.cells),
            "all_uavs_recovered": all(not uav.airborne and uav.landed_on_ugv_id is not None for uav in self.scenario.uavs),
            "remaining_search_cells": sorted(cell.cell_id for cell in self.scenario.cells if cell.cell_id not in self.covered_cells),
            "stop_reason": stop_reason,
            "minimum_uav_energy_wh": round(minimum_uav_energy, 4),
            "safety_reserve_satisfied": minimum_uav_energy >= self.config.uav_reserve_wh,
            "mission_time_min": round(mission_time, 4),
            "all_victims_found_time_min": round(found_time, 4) if found_time is not None else None,
            "all_search_tasks_completed_time_min": round(search_time, 4) if search_time is not None else None,
            "mission_completion_time_min": round(mission_complete_time, 4) if mission_complete_time is not None else None,
            "charging_wait_time_min": round(sum(float(e.get("charge_wait_min", 0)) for e in self.events if e["event"] == "uav_charge"), 4),
            "charging_time_min": round(sum(float(e.get("charge_minutes", 0)) for e in self.events if e["event"] == "uav_charge"), 4),
            "uav_energy_wh": round(uav_energy, 4), "ugv_energy_wh": round(ugv_energy, 4),
            "total_energy_wh": round(uav_energy + ugv_energy, 4),
            "ugv_path_km": round(sum(float(e.get("distance_km", 0)) for e in self.events if e["event"] == "ugv_move"), 4),
            "uav_charge_count": sum(e["event"] == "uav_charge" for e in self.events),
            "empirical_reserve_satisfaction_ratio": 1.0 - exceed_count / max(1, trace_count),
            "planning_cpu_ms": round(self.scheduler.planning_seconds_total * 1000.0, 3),
            "solver_work_units": round(self.scheduler.solver_work_units, 3),
            "solver_time_ms": round(self.scheduler.solver_work_units * 0.18, 3),
            "round_metrics": self.round_metrics,
            "events": self.events,
            "uav_energy_history": {
                uav.uav_id: [[round(time, 4), round(energy, 4)] for time, energy in uav.energy_history]
                for uav in self.scenario.uavs
            },
            "uav_search_task_counts": {uav.uav_id: uav.search_task_count for uav in self.scenario.uavs},
            "uav_paths": {
                uav_id: [[round(point.x, 4), round(point.y, 4)] for point in points]
                for uav_id, points in self.path_history.items()
            },
            "supported_task_types": list(self.scenario.supported_task_types),
            "chromosome_history": self.chromosome_history,
            "road_edge_profiles": {
                f"{start}-{end}": self.road.edge_profile(start, end)
                for start, end in sorted(self.road.edges)
            },
            "evaluation_network": self.scheduler.evaluation_network.summary(),
        }

    def save_outputs(self, result: dict[str, object], include_figures: bool = True) -> None:
        """功能：写入 JSON、CSV、基础仿真图和最终结果可视化图。
        参数：result 为 run 返回的结果字典，include_figures 控制是否绘图。
        返回：无。
        调用位置：main.py 运行结束后。
        """

        save_simulation_outputs(self.scenario, result, include_figures=include_figures)
