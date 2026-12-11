# _*_coding:UTF-8_*_
"""
开发者: NBT
开发时间: 2026-11-13
文件名: problem_model.py
功能说明: 定义场景观测、完整规划个体接口、能耗服务、约束和多目标评价
版本号：2.0
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
from typing import Protocol

from config import SimulationConfig
from .models import EnergyEstimate, Point, SearchCell, UAVState, UGVState, UAVTaskPlan, UGVGroupPlan, UnifiedChromosome
from .planning import AirPathPlanner, EnergyEstimator, RoadNetwork, path_length
from .scenario import Scenario, load_scenario


def segment_coverage_tasks(cells: list[SearchCell], maximum_km: float) -> list[SearchCell]:
    """功能：把长扫掠航迹切成可分次补能的工作段，完整保留原始几何。
    参数：原始任务集合与正数最大分段航程，单位km。
    返回：携带原任务编号和精确子航迹的任务集合；点任务不变。
    调用位置：仿真场景装载后、任何任务启动前。
    """
    if maximum_km <= 0:
        raise ValueError("覆盖工作段长度必须为正数")
    result = []
    for cell in cells:
        path = cell.inspection_path()
        if not cell.is_coverage or path_length(path) <= maximum_km + 1e-9:
            result.append(cell)
            continue
        pieces, current, length = [], [path[0]], 0.0
        for endpoint in path[1:]:
            distance = current[-1].distance_to(endpoint)
            while length + distance > maximum_km + 1e-9:
                start = current[-1]
                fraction = (maximum_km - length) / distance
                cut = Point(start.x + fraction * (endpoint.x-start.x), start.y + fraction * (endpoint.y-start.y))
                current.append(cut)
                pieces.append(tuple(current))
                current, length = [cut], 0.0
                distance = cut.distance_to(endpoint)
            if distance > 1e-10:
                current.append(endpoint)
                length += distance
        if len(current) > 1:
            pieces.append(tuple(current))
        for index, piece in enumerate(pieces, 1):
            result.append(replace(cell, cell_id=f"{cell.cell_id}.P{index:02d}", parent_cell_id=cell.cell_id,
                                  center=piece[len(piece)//2], coverage_path=piece))
    return result


@dataclass(frozen=True)
class ObjectiveSpec:
    """指标方向、权重和固定归一化尺度；尺度不随候选集合改变。"""

    name: str
    direction: str
    weight: float = 1.0
    scale: float = 1.0


OBJECTIVES = {
    "reserve_margin_wh": ObjectiveSpec("reserve_margin_wh", "max", scale=100.0),
    "combined_distance_km": ObjectiveSpec("combined_distance_km", "min", scale=10.0),
    "charging_wait_time_min": ObjectiveSpec("charging_wait_time_min", "min", scale=60.0),
    "total_energy_wh": ObjectiveSpec("total_energy_wh", "min", scale=1000.0),
    "mission_completion_time_min": ObjectiveSpec("mission_completion_time_min", "min", scale=60.0),
    "search_completion_time_min": ObjectiveSpec("search_completion_time_min", "min", scale=60.0),
    "priority_weighted_search_completion_time_min": ObjectiveSpec("priority_weighted_search_completion_time_min", "min", scale=60.0),
    "ugv_path_km": ObjectiveSpec("ugv_path_km", "min", scale=10.0),
    "uav_energy_wh": ObjectiveSpec("uav_energy_wh", "min", scale=1000.0),
    "uav_charge_count": ObjectiveSpec("uav_charge_count", "min", scale=4.0),
    "task_confidence": ObjectiveSpec("task_confidence", "max"),
}


def selected_objectives(config: SimulationConfig) -> tuple[ObjectiveSpec, ...]:
    """功能：校验并构造本次选择的评价指标。
    参数：config 包含名称和非负权重。
    返回：非空指标元组；非法配置抛出 ValueError。
    调用位置：规划输入构造和命令行校验。
    """

    result = []
    seen = set()
    for name, weight in config.objective_weights:
        if name not in OBJECTIVES or name in seen or not isfinite(weight) or weight < 0:
            raise ValueError(f"非法或重复的指标及权重：{name}={weight}")
        seen.add(name)
        result.append(replace(OBJECTIVES[name], weight=weight))
    if not result or not any(item.weight > 0 for item in result):
        raise ValueError("至少选择一个正权重评价指标")
    return tuple(result)


SCOUT_KIND = "route_scout"
SCOUT_PREFIX = "SCOUT:"


def route_scout_cell(road: RoadNetwork, edge: tuple[str, str], *, serial: int = 0) -> SearchCell:
    """根据公开道路创建可选任务，使用道路弧长的中部采样点。"""
    first, last = edge
    geometry = road.edges[edge].geometry_km
    point = Point(*geometry[len(geometry) // 2]) if geometry else Point(
        (road.nodes[first].x + road.nodes[last].x) / 2,
        (road.nodes[first].y + road.nodes[last].y) / 2,
    )
    return SearchCell(f"{SCOUT_PREFIX}{first}:{last}:{serial}", point, 0.0, "road_inspection",
                      check_delay_min=.8, target_edge=edge)


def search_priority_weights(cells: tuple[SearchCell, ...]) -> dict[str, float]:
    """把原搜索任务的公开优先级分给各覆盖子段，避免分段导致权重增加。"""
    from collections import Counter

    counts = Counter(cell.parent_cell_id or cell.cell_id for cell in cells if not cell.is_road_inspection)
    weights = {cell.cell_id: max(0.0, cell.priority) / counts[cell.parent_cell_id or cell.cell_id]
               for cell in cells if not cell.is_road_inspection}
    total = sum(weights.values())
    return {key: weight / total for key, weight in weights.items()} if total else {}


def evaluate_individual(individual: UnifiedChromosome, search_weights: dict[str, float] | None = None) -> dict[str, float]:
    """功能：按完整动作序列计算规划期多指标，不将充入电量重复记作耗能。
    参数：individual 为带绝对时间、动作能耗和里程的个体。
    返回：分钟、Wh、km、次数和单任务能耗约束置信度下界。
    调用位置：算法候选评价、规划记录和接口使用者。
    """

    genes = individual.genes
    searches = [g for g in genes if g.action in {"execute", "assist"}]
    rescue = [g for g in searches if g.action == "execute"]
    if search_weights is None:
        search_weights = dict.fromkeys((g.task_id for g in rescue), 1 / max(1, len(rescue)))
    uav_energy = sum(g.energy_mean_wh for g in genes if g.uav_id)
    ugv_energy = sum(g.energy_mean_wh for g in genes if g.action == "drive")
    # 同一原始区域的末段完成时刻决定该区域的加权成绩。
    parent_times = {}
    parent_weights = {}
    for task_id, weight in search_weights.items():
        parent = task_id.rsplit(".P", 1)[0]
        parent_weights[parent] = parent_weights.get(parent, 0.0) + weight
    for gene in rescue:
        parent = gene.task_id.rsplit(".P", 1)[0]
        parent_times[parent] = max(parent_times.get(parent, 0.0), gene.end_time_min)
    return {
        "combined_distance_km": sum(g.distance_km for g in genes if g.action in {"drive","execute","assist","recover"}),
        "reserve_margin_wh": min((g.forecast_margin_wh for g in genes if g.forecast_margin_wh is not None), default=0.0),
        "charging_wait_time_min": sum(max(0.0, g.end_time_min - g.start_time_min) for g in genes if g.action == "charge_wait"),
        "total_energy_wh": uav_energy + ugv_energy,
        "mission_completion_time_min": max((g.end_time_min for g in genes if g.action in {"execute","assist","recover"}), default=0.0),
        "search_completion_time_min": max((g.end_time_min for g in (rescue or searches) if g.task_type != "route_scout"), default=0.0),
        "priority_weighted_search_completion_time_min": sum(parent_weights.get(key, 0.0) * end for key,end in parent_times.items()),
        "ugv_path_km": sum(g.distance_km for g in genes if g.action == "drive"),
        "uav_energy_wh": uav_energy,
        "uav_charge_count": float(sum(g.action == "charge" and g.charge_minutes > 0 for g in genes)),
        "task_confidence": min((g.confidence for g in searches), default=0.0),
    }


def weighted_objective(metrics: dict[str, float], objectives: tuple[ObjectiveSpec, ...]) -> float:
    """功能：按固定单位尺度和优化方向计算加权目标。
    参数：metrics 为指标值，objectives 为选择的指标定义。
    返回：越小越好的无量纲分数。
    调用位置：任务、回收节点和充电时长方案比较。
    """

    total = 0.0
    for spec in objectives:
        if spec.direction not in {"min", "max"} or spec.scale <= 0 or not isfinite(spec.scale) or spec.weight < 0 or not isfinite(spec.weight):
            raise ValueError(f"非法评价定义：{spec}")
        value = float(metrics[spec.name])
        if not isfinite(value):
            raise ValueError(f"指标不是有限数：{spec.name}")
        total += spec.weight * (value if spec.direction == "min" else -value) / spec.scale
    return total


class UAVEnergyInterface(Protocol):
    """四个原机型的离线路径能耗与在线窗口预测接口；接口中不读取未来风场。"""

    def estimate_path(self, points: tuple | list, search_duration_min: float, model_id: str | None = None) -> EnergyEstimate: ...
    def estimate(self, flight_distance_km: float, search_duration_min: float, model_id: str | None = None) -> EnergyEstimate: ...

    def forecast_online_window(self, context_id: str, baseline_energy_wh: float, model_id: str, fraction: float = 1.0) -> tuple[float, float, float]: ...
    def forecast_remaining_energy(self, baseline_energy_wh: float, duration_s: float, model_id: str) -> EnergyEstimate: ...


class VehicleEnergyInterface(Protocol):
    """两车共用网络权重、分别保存在线 RLS 状态；规划推理不得推进实测历史。"""

    def estimate_route(self, vehicle_id: str, road: RoadNetwork, route: tuple[str, ...], speed_kmh: float, confidence: float = 0.95) -> EnergyEstimate: ...


@dataclass(frozen=True)
class EnergyServices:
    """建模层向算法公开的离线及在线能耗服务。"""

    uav: UAVEnergyInterface
    ugv: VehicleEnergyInterface | None = None


@dataclass(frozen=True)
class ScenarioObservation:
    """只公开规划可见的场景；人员真值和未发现的断路不作为算法输入。"""

    name: str
    cells: tuple[SearchCell, ...]
    known_blocked_edges: frozenset[tuple[str, str]]
    found_victim_count: int = 0


@dataclass(frozen=True)
class RecoveryCommitment:
    """搜索启动时已由网络预算的备用回收；新观测不撤销既有安全承诺。"""

    uav_id: str
    ugv_id: str
    node_id: str
    position: Point
    energy: EnergyEstimate
    hover_wait_min: float = 0.0


@dataclass(frozen=True)
class RemainingActionEnergy:
    """已发生窗口更新后的剩余动作预测；不包含未来实测能耗或风场。"""

    uav_id: str
    observed_time_min: float
    remaining_duration_s: float
    baseline_wh: float
    mean_wh: float
    upper_wh: float
    battery_wh: float
    reserve_margin_wh: float


@dataclass(frozen=True)
class PlanningInput:
    """完整算法输入。状态和个体均为快照；算法不得修改执行器状态。"""

    individual: UnifiedChromosome
    scenario: ScenarioObservation
    uavs: tuple[UAVState, ...]
    ugvs: tuple[UGVState, ...]
    energy: EnergyServices
    objectives: tuple[ObjectiveSpec, ...]
    model: "PlanningModel"
    round_index: int
    phase: str = "rolling"  # initial 为初始整任务规划，rolling 为在线重规划。
    decision_time_min: float = 0.0
    committed_actions: tuple = ()  # 已启动不可抢占动作；不属于可重新分配的剩余任务。
    unavailable_uav_ids: frozenset[str] = frozenset()
    locked_ugv_targets: tuple[tuple[str, str], ...] = ()
    recovery_commitments: tuple[RecoveryCommitment, ...] = ()
    remaining_action_energy: tuple[RemainingActionEnergy, ...] = ()
    forced_recovery_uav_ids: frozenset[str] = frozenset()  # 三次连续能耗超限后下一动作必须返航。


class PlanningAlgorithm(Protocol):
    """算法唯一替换入口；输出必须包含全部剩余任务或显式列出不可分配项。"""

    name: str

    def solve(self, problem: PlanningInput) -> UnifiedChromosome: ...


class ScenarioProvider:
    """实验场景的加载入口，不包含任何调度策略。"""

    @staticmethod
    def load(path: Path, battery_wh: float | dict[str, float]) -> Scenario:
        """功能：加载四机两车场景。
        参数：path 为 JSON 路径，battery_wh 为初始容量。
        返回：已校验的完整仿真场景。
        调用位置：SearchRescueSimulation 初始化。
        """

        return load_scenario(path, battery_wh)


class PlanningModel:
    """只定义几何、动作耗能和储备硬约束，具体动作选择位于 algorithms。"""

    def __init__(self, road: RoadNetwork, air: AirPathPlanner, energy: UAVEnergyInterface, config: SimulationConfig) -> None:
        """功能：绑定建模依赖。
        参数：road、air、energy 为物理模型服务，config 为约束。
        返回：无。
        调用位置：算法与执行解码器初始化。
        """

        self.road, self.air, self.energy, self.config = road, air, energy, config

    def decode_prefix(self, individual: UnifiedChromosome, uavs: list[UAVState], ugvs: list[UGVState], cells: list[SearchCell]) -> tuple[UGVGroupPlan, ...]:
        """功能：机械解码最早阶段，不选择回收或充电策略。
        参数：完整个体、当前资源和剩余任务。
        返回：可执行分组计划；非法动作拒绝执行。
        调用位置：算法返回之后。
        """

        if not individual.genes:
            return ()
        prefix = [g for g in individual.genes if g.stage == 0 and not g.committed]
        cell_map, uav_map = {c.cell_id: c for c in cells}, {u.uav_id: u for u in uavs}
        plans = []
        for vehicle in ugvs:
            genes = [g for g in prefix if g.ugv_id == vehicle.ugv_id]
            if not genes:
                continue
            node_ids = {g.target_node for g in genes if g.target_node is not None}
            if len(node_ids) != 1:
                raise ValueError("同一阶段同一车辆必须只有一个目标节点")
            node_id = next(iter(node_ids))
            road_path = self.road.shortest_path(vehicle.node_id, node_id)
            if not road_path:
                raise ValueError(f"编码车辆路径不可达：{vehicle.ugv_id}/{node_id}")
            tasks = []
            for gene in genes:
                if gene.action in {"drive", "charge_wait"}:
                    continue
                uav = uav_map[gene.uav_id]
                recovery = gene.action in {"recover", "charge"}
                if recovery:
                    cell = SearchCell(f"RELAY-{uav.uav_id}", self.road.nodes[node_id], 0, "charge_rendezvous")
                elif gene.task_type == SCOUT_KIND:
                    cell = replace(route_scout_cell(self.road, gene.target_edge), cell_id=gene.task_id)
                else:
                    cell = cell_map[gene.task_id]
                mission = (self.road.nodes[node_id],) if recovery else self._mission_path(cell)
                flight = self.air.plan_flight(uav.position, mission, mission[-1], airborne=uav.airborne, land=recovery)
                docked = recovery and not uav.airborne and uav.landed_on_ugv_id == vehicle.ugv_id and uav.position == self.road.nodes[node_id]
                if gene.action == "charge" and not docked:
                    raise ValueError("充电必须在 UAV 已停靠相应车辆后执行")
                if recovery:
                    delay = 0.0 if docked else self._task_duration(cell, uav)
                    own = EnergyEstimate(0, 0, 0) if docked else self.energy.estimate_path(flight.full_path, delay, model_id=uav.uav_id)
                    air_time = uav.available_time_min + path_length(flight.full_path) / self.config.uav_speed_kmh * 60 + delay
                    hover_wait = 0.0 if docked else max(0.0, self._ugv_arrival_time(vehicle, node_id, road_path) + self.config.uav_takeoff_landing_min / 2.0 - air_time)
                    hover = self._hover_energy(hover_wait, uav.uav_id)
                    budget = self.recovery_energy(uav, vehicle, node_id, hover_wait, EnergyEstimate(own.mean_wh + hover.mean_wh, own.std_wh + hover.std_wh, own.upper_wh + hover.upper_wh))
                    arrival = air_time + hover_wait
                else:
                    flight, budget = self._task_with_escape_budget(uav, cell, mission, node_id, vehicle)
                    hover_wait = 0.0
                    arrival = uav.available_time_min + path_length(flight.full_path) / self.config.uav_speed_kmh * 60 + self._task_duration(cell, uav, land=False)
                available = uav.battery_wh - self.config.uav_reserve_wh
                # 预测结果保留到小数点后四位；这里使用同量级的数值容差，
                # 避免“预算=可用电量”仅因浮点尾差被错误拒绝。
                if budget.upper_wh > available + 1e-4:
                    # 搜索动作仍必须满足 95% 机会约束。返航动作则不同：当在线观测
                    # 已把电量压到储备线附近时，继续拒绝返航会让 UAV 永久悬停并使整场
                    # 仿真崩溃。此时保留网络估计用于选最近安全节点，并把计划预算截断
                    # 到可用电量；执行层会按同一储备线截断实际能耗并记录 energy_limited。
                    if not recovery:
                        raise ValueError(f"编码首动作违反储备硬约束：{uav.uav_id} {gene.action}/{gene.task_id} {vehicle.ugv_id}/{node_id}，电量={uav.battery_wh:.4f} Wh，预算={budget.upper_wh:.4f} Wh")
                    available = max(0.0, available)
                    budget = EnergyEstimate(
                        min(budget.mean_wh, available),
                        0.0,
                        available,
                    )
                if gene.charge_minutes < 0 or gene.charge_target_wh > self.config.uav_capacity_wh(uav.uav_id) + 1e-7:
                    raise ValueError("非法充电时长或目标电量")
                tasks.append(UAVTaskPlan(uav.uav_id, cell, mission, flight.outbound_path, flight.return_path, node_id, budget, arrival, 0.0, recovery, flight, hover_wait, gene.action == "charge", gene.charge_target_wh, gene.charge_minutes))
            plans.append(UGVGroupPlan(vehicle.ugv_id, node_id, road_path, tuple(tasks), self._ugv_arrival_time(vehicle, node_id, road_path), 0.0, individual))
        return tuple(plans)

    def validate_individual(self, individual: UnifiedChromosome, uavs: list[UAVState], ugvs: list[UGVState], cells: list[SearchCell]) -> None:
        """功能：校验编码完整性、动作域和时间字段。
        参数：输出个体和当前合法资源、任务集合。
        返回：无；非法个体抛出 ValueError。
        调用位置：算法输出进入执行器之前。
        """

        task_ids = {cell.cell_id for cell in cells}
        searched = [g.task_id for g in individual.genes if g.action in {"execute", "assist"}
                    and g.task_type != SCOUT_KIND and not g.committed]
        unassigned = set(individual.unassigned_task_ids)
        if len(searched) != len(set(searched)) or set(searched) & unassigned or set(searched) | unassigned != task_ids:
            raise ValueError("完整个体必须覆盖全部剩余任务或显式声明不可分配项")
        uav_ids, ugv_ids = {u.uav_id for u in uavs}, {g.ugv_id for g in ugvs}
        sequences: dict[str, list[int]] = {}
        actor_end: dict[str, float] = {}
        identifiers = set()
        for gene in individual.genes:
            if gene.gene_id in identifiers or gene.stage < 0 or gene.action not in {"execute", "assist", "recover", "charge", "charge_wait", "drive"}:
                raise ValueError("重复基因编号或非法动作/阶段")
            identifiers.add(gene.gene_id)
            if gene.ugv_id not in ugv_ids or (gene.action != "drive" and gene.uav_id not in uav_ids):
                raise ValueError("个体引用不存在的车辆或无人机")
            values = (gene.start_time_min, gene.end_time_min, gene.charge_minutes, gene.charge_target_wh, gene.energy_mean_wh, gene.energy_upper_wh, gene.distance_km)
            if any(not isfinite(value) or value < 0 for value in values) or gene.end_time_min < gene.start_time_min or not 0 <= gene.confidence <= 1:
                raise ValueError(f"个体中存在非法时间、能耗或置信度：{gene}")
            if gene.target_node not in self.road.nodes:
                raise ValueError("个体的目标节点不存在")
            actor = gene.uav_id or gene.ugv_id
            sequences.setdefault(actor, []).append(gene.sequence)
            if gene.start_time_min < actor_end.get(actor, 0.0) - 1e-7:
                raise ValueError(f"同一主体的动作时间重叠：{actor}")
            actor_end[actor] = gene.end_time_min
            if gene.action in {"execute", "assist"} and gene.end_time_min <= gene.start_time_min:
                raise ValueError("搜索动作必须具有实际持续时间")
            if gene.energy_upper_wh + 1e-8 < gene.energy_mean_wh:
                raise ValueError("能耗上界不能小于均值")
            if gene.action == "charge" and abs(gene.end_time_min - gene.start_time_min - gene.charge_minutes) > 1e-6:
                raise ValueError("充电时间字段与动作区间不一致")
        for values in sequences.values():
            if values != sorted(set(values)) or any(value < 1 for value in values):
                raise ValueError("每个执行主体的 sequence 必须唯一且严格递增，冻结基因保留原编号")


    def _task_duration(self, cell: SearchCell, uav: UAVState | None = None, *, land: bool = True) -> float:
        """功能：计算任务点停留和 UAV 自检、起降的附加时间。
        参数：cell 为待评价任务。
        返回：附加持续时间，单位 min。
        调用位置：任务能耗预测和到达时刻评价。
        """

        inspection = cell.check_delay_min if not cell.is_coverage and not cell.is_charge_rendezvous else 0.0
        takeoff = 0.0
        if uav is None or not uav.airborne:
            takeoff = self.config.uav_preflight_check_min + self.config.uav_motor_check_min + self.config.uav_takeoff_landing_min / 2.0
        landing = self.config.uav_takeoff_landing_min / 2.0 if land else 0.0
        return inspection + takeoff + landing

    def recovery_energy(self, uav: UAVState, ugv: UGVState, node_id: str, hover_wait: float, current: EnergyEstimate) -> EnergyEstimate:
        """功能：原节点回收沿用搜索启动前的95%网络能量承诺。
        参数：当前机车、回收节点、实际预测等待与最新能量估计。
        返回：既有回收预算；航迹或等待扩大时重新预测。
        调用位置：算法回收候选评价与执行前机械解码。
        """

        for commitment in getattr(self, "recovery_commitments", ()):
            if (commitment.uav_id == uav.uav_id and commitment.ugv_id == ugv.ugv_id
                    and commitment.node_id == node_id and commitment.position == uav.position
                    and hover_wait <= commitment.hover_wait_min + 1e-4):
                return commitment.energy
        return current


    def _mission_path(self, cell: SearchCell) -> tuple:
        """功能：生成四类任务中实际需要飞行的任务航线。
        参数：cell 为任务对象。
        返回：任务内部航线点元组。
        调用位置：贪心分配和汇合候选评价。
        """

        if cell.is_road_inspection:
            if cell.cell_id.startswith(SCOUT_PREFIX):
                return (cell.center,)
            if not cell.target_edge or cell.target_edge[0] not in self.road.nodes or cell.target_edge[1] not in self.road.nodes:
                return ()
            return (self.road.nodes[cell.target_edge[0]], self.road.nodes[cell.target_edge[1]])
        if cell.is_charge_rendezvous:
            return (self.road.nodes[cell.target_node],) if cell.target_node in self.road.nodes else ()
        return cell.inspection_path()


    def _task_with_escape_budget(self, uav: UAVState, cell: SearchCell, mission: tuple, node_id: str, ugv: UGVState) -> tuple:
        """功能：预留连续搜索、飞往车辆和等待车辆到达的悬停能耗。
        参数：uav 为当前状态，cell、mission 为任务，node_id、ugv 为备用回收资源。
        返回：仅执行任务的飞行计划和含独立转场预算的合计能耗上界。
        调用位置：任务候选筛选和分组节点评价。
        """

        flight = self.air.plan_flight(uav.position, mission, mission[-1], airborne=uav.airborne, land=False)
        task_duration = self._task_duration(cell, uav, land=False)
        task_energy = self.energy.estimate_path(flight.full_path, task_duration, model_id=uav.uav_id)
        available = uav.battery_wh - self.config.uav_reserve_wh + 1e-7
        # 后续返航和悬停耗能非负；已超预算的候选不再计算剩余航段。
        if task_energy.upper_wh > available:
            return flight, task_energy
        endpoint = flight.full_path[-1]
        escape = self.air.plan_flight(endpoint, (self.road.nodes[node_id],), self.road.nodes[node_id], airborne=True)
        escape_energy = self.energy.estimate_path(escape.full_path, self.config.uav_takeoff_landing_min / 2.0, model_id=uav.uav_id)
        if task_energy.upper_wh + escape_energy.upper_wh > available:
            return flight, EnergyEstimate(task_energy.mean_wh + escape_energy.mean_wh, task_energy.std_wh + escape_energy.std_wh, task_energy.upper_wh + escape_energy.upper_wh)
        road_path = self.road.shortest_path(ugv.node_id, node_id)
        ugv_arrival = self._ugv_arrival_time(ugv, node_id, road_path)
        air_arrival = uav.available_time_min + task_duration + (path_length(flight.full_path) + path_length(escape.full_path)) / self.config.uav_speed_kmh * 60.0
        hover = self._hover_energy(max(0.0, ugv_arrival - air_arrival), uav.uav_id)
        raw_budget = EnergyEstimate(
            task_energy.mean_wh + escape_energy.mean_wh + hover.mean_wh,
            task_energy.std_wh + escape_energy.std_wh + hover.std_wh,
            task_energy.upper_wh + escape_energy.upper_wh + hover.upper_wh,
        )
        return flight, raw_budget


    def _hover_energy(self, minutes: float, uav_id: str) -> EnergyEstimate:
        """功能：按零水平航程估计车辆到达前的悬停能耗上界。
        参数：minutes 为悬停分钟数，uav_id 为模型编号。
        返回：悬停能耗；零等待严格返回零。
        调用位置：搜索备用回收预算和实际会合规划。
        """

        if minutes <= 0.0:
            return EnergyEstimate(0.0, 0.0, 0.0)
        point = Point(0, 0)
        return self.energy.estimate_path((point, point), minutes, model_id=uav_id)


    def _ugv_arrival_time(self, ugv: UGVState, node_id: str, road_path: tuple[str, ...]) -> float:
        """功能：区分车辆已在当前节点与充电接口仍被占用的时刻。
        参数：ugv 为车辆状态，node_id、road_path 为目标及道路路径。
        返回：车辆物理到达目标节点的绝对时刻，单位 min。
        调用位置：备用回收预算、补能会合和最终回收。
        """

        if node_id == ugv.node_id:
            return ugv.node_arrival_time_min
        return ugv.available_time_min + self.road.route_cost(road_path) / self.config.ugv_speed_kmh * 60.0
