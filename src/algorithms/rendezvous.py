# -*- coding: utf-8 -*-
"""
开发者: NBT
开发时间: 2026-11-26
文件名: rendezvous.py
功能说明: 枚举会合节点并重放带有串行充电和时刻的空地任务航次
版本号：2.0
"""

from __future__ import annotations

from collections import defaultdict
from copy import copy
from dataclasses import dataclass, replace
from time import perf_counter

from ..models import ChromosomeGene, EnergyEstimate, SearchCell, UAVState, UGVState, UnifiedChromosome
from ..planning import path_length
from ..problem_model import PlanningInput, SCOUT_KIND, SCOUT_PREFIX, search_priority_weights

ZERO_ENERGY = EnergyEstimate(0, 0, 0)
EPS = 1e-7
MIN_CHARGE_MIN = 1e-4
SEARCH_ACTIONS = frozenset({"execute", "assist"})


@dataclass(frozen=True)
class Sortie:
    uav_id: str
    task_ids: tuple[str, ...]
    ugv_id: str = ""
    node: str = ""


@dataclass(frozen=True)
class Schedule:
    uavs: dict[str, UAVState]
    ugvs: dict[str, UGVState]
    drive_ready: dict[str, float]
    genes: tuple[ChromosomeGene, ...]
    sorties: tuple[Sortie, ...] = ()


@dataclass(frozen=True)
class Option:
    sortie: Sortie
    state: Schedule
    elapsed_min: float
    mean_wh: float
    upper_wh: float
    wait_min: float


class RendezvousPlanner:
    """维护车辆移动、会合回收和独占充电接口三种不同的时间条件。"""

    def __init__(self, problem: PlanningInput) -> None:
        self.problem = problem
        self.model = copy(problem.model)
        self.config = self.model.config
        self.road = self.model.road
        self.air = self.model.air
        self.energy = problem.energy.uav
        self.vehicle_energy = problem.energy.ugv
        self.cells = {cell.cell_id: cell for cell in problem.scenario.cells}
        self.search_weights = search_priority_weights(problem.scenario.cells)
        self.costs_vehicle_energy = any(o.name == "total_energy_wh" and o.weight for o in problem.objectives)
        self.missions = {key: self.model._mission_path(cell) for key, cell in self.cells.items()}
        self.commitments = {item.uav_id: item for item in problem.recovery_commitments}
        self.flight_cache = {}
        self.driving_cache = {}
        self.charge_forecasts = {}
        self.deadline = float("inf")
        self.forced = problem.forced_recovery_uav_ids
        self.unavailable = set()
        self.expanded_options = 0
        self.lookahead_checks = 0
        self.rolling_policy = None
        self.insertion_candidates = 0
        self.insertion_exact = 0
        self.previous_assignment = {g.task_id: (g.uav_id, g.ugv_id, g.target_node)
                                    for g in problem.individual.genes if g.action in SEARCH_ACTIONS and not g.committed}
        self.model.recovery_commitments = problem.recovery_commitments
        self.model.locked_ugv_targets = dict(problem.locked_ugv_targets)

    def root(self) -> Schedule:
        """功能：用已承诺动作的终态投影初始化可调整时间。
        参数：无，读取规划输入快照。
        返回：包含冻结动作的独立计划状态。
        调用位置：初始规划、滚动重放和PPO训练。
        """
        now = self.problem.decision_time_min
        committed = tuple(g for g in self.problem.individual.genes if g.committed)
        actor_end = {g.uav_id or g.ugv_id: g.end_time_min for g in committed}
        uavs = {u.uav_id: replace(u, available_time_min=max(u.available_time_min, now, actor_end.get(u.uav_id, 0)))
                for u in self.problem.uavs}
        for forecast in self.problem.remaining_action_energy:
            u = uavs[forecast.uav_id]
            uavs[u.uav_id] = replace(u, battery_wh=max(0.0, forecast.battery_wh - forecast.mean_wh))
        ugvs = {v.ugv_id: replace(v, available_time_min=max(v.available_time_min, now, actor_end.get(v.ugv_id, 0)))
                for v in self.problem.ugvs}
        drive_ready = {key: v.available_time_min for key, v in ugvs.items()}
        for gene in committed:
            if gene.action in {"charge", "recover"}:
                drive_ready[gene.ugv_id] = max(drive_ready[gene.ugv_id], gene.end_time_min)
                if gene.action == "charge":
                    v = ugvs[gene.ugv_id]
                    ugvs[v.ugv_id] = replace(v, available_time_min=max(v.available_time_min, gene.end_time_min))
        return Schedule(uavs, ugvs, drive_ready, committed)

    def _flight(self, uav: UAVState, mission: tuple, service_min: float, *, land: bool) -> tuple:
        """功能：生成绕禁飞区的完整航段并以原网络核算时间和能耗。
        参数：UAV终态、任务航线、作业及起降时长、落车标志。
        返回：实际轨迹、航程、分钟和能耗估计。
        调用位置：搜索接续和回收候选核算。
        """
        key = (uav.uav_id, uav.position, uav.airborne, mission, service_min, land)
        if key not in self.flight_cache:
            flight = self.air.plan_flight(uav.position, mission, mission[-1], airborne=uav.airborne, land=land)
            distance = path_length(flight.full_path)
            energy = self.energy.estimate_path(flight.full_path, service_min, model_id=uav.uav_id)
            self.flight_cache[key] = (flight, distance, distance * 60 / self.config.uav_speed_kmh + service_min, energy)
        return self.flight_cache[key]

    def _road_energy(self, vehicle: UGVState, route: tuple[str, ...]) -> EnergyEstimate:
        """功能：计算车辆候选路径的能耗并在本次求解内复用。
        参数：服务车辆与已知道路路径。
        返回：原模型给出的能耗估计。
        调用位置：会合增量成本和轨迹输出。
        """
        if self.vehicle_energy is None or len(route) <= 1:
            return ZERO_ENERGY
        key = (vehicle.ugv_id, route)
        if key not in self.driving_cache:
            self.driving_cache[key] = self.vehicle_energy.estimate_route(
                vehicle.ugv_id, self.road, route, self.config.ugv_speed_kmh, self.config.confidence)
        return self.driving_cache[key]

    def _nodes(self, state: Schedule, request: Sortie, vehicle: UGVState, support: bool) -> tuple[str, ...]:
        """功能：枚举当前节点、前一方案节点及任务端点附近的会合节点。
        参数：推演状态、待编排航次、服务UGV和转运开关。
        返回：限定在公开地图上的节点编号。
        调用位置：候选会合方案生成。
        """
        pinned = {
            item.node_id for item in self.commitments.values()
            if item.ugv_id == vehicle.ugv_id and state.uavs[item.uav_id].airborne
            and item.uav_id != request.uav_id
        }
        if pinned:
            reachable = tuple(node for node in sorted(pinned) if self.road.shortest_path(vehicle.node_id, node))
            if reachable:
                return reachable
        if not support:
            return (vehicle.node_id,)
        aircraft = state.uavs[request.uav_id]
        mission = self.missions.get(request.task_ids[0], ()) if request.task_ids else ()
        first, last = (mission[0], mission[-1]) if mission else (aircraft.position, aircraft.position)
        nodes = sorted(self.road.nodes, key=lambda key: (
            first.distance_to(self.road.nodes[key]) + last.distance_to(self.road.nodes[key]), key))
        preferred = (request.node,) if request.ugv_id == vehicle.ugv_id and request.node in self.road.nodes else ()
        return tuple(dict.fromkeys((*preferred, vehicle.node_id, *nodes[:self.config.allocation_candidate_node_limit])))

    def _option(self, state: Schedule, request: Sortie, vehicle: UGVState, node: str, support: bool,
                *, emergency: bool = False) -> Option | None:
        """功能：按候选会合点复算航段、串行服务、能耗与充电量。
        参数：当前状态、航次、车辆、会合节点以及补能和应急开关。
        返回：含完整轨迹时序的可行增量，无解返回None。
        调用位置：图策略筛选、会合插入和滚动重放。
        """
        aircraft = state.uavs[request.uav_id]
        carrier = aircraft.landed_on_ugv_id
        if request.task_ids and aircraft.airborne and aircraft.uav_id in self.forced:
            return None
        commitment = self.commitments.get(aircraft.uav_id)
        if aircraft.airborne and commitment:
            bound = (commitment.ugv_id, commitment.node_id)
            pinned = self.road.shortest_path(state.ugvs[bound[0]].node_id, bound[1])
            if pinned and (vehicle.ugv_id, node) != bound and not emergency:
                return None

        route = self.road.shortest_path(vehicle.node_id, node)
        if not route:
            return None
        moves = len(route) > 1
        if moves and not support:
            return None
        moving_aircraft = moves and carrier == vehicle.ugv_id and not aircraft.airborne
        point = self.road.nodes[node]
        if any(zone.contains(point, strict=True) for zone in self.air.zones):
            return None
        departure = max(vehicle.node_arrival_time_min, vehicle.available_time_min, state.drive_ready[vehicle.ugv_id])
        if moving_aircraft:
            departure = max(departure, aircraft.available_time_min)
        travel_min = self.road.route_cost(route) / self.config.ugv_speed_kmh * 60 if moves else 0.0
        arrival = departure + travel_min if moves else vehicle.node_arrival_time_min
        available = max(aircraft.available_time_min, arrival)
        hold = max(0.0, available - aircraft.available_time_min) if aircraft.airborne else 0.0
        hover = self.model._hover_energy(hold, aircraft.uav_id)
        proxy = replace(aircraft, position=point if moving_aircraft else aircraft.position)
        segments = []
        if not request.task_ids and not aircraft.airborne and carrier == vehicle.ugv_id:
            return None
        for task_id in request.task_ids:
            cell = self.cells[task_id]
            if not self.missions[task_id]:
                return None
            service = self.model._task_duration(cell, proxy, land=False)
            flight, km, minutes, energy = self._flight(proxy, self.missions[task_id], service, land=False)
            if minutes <= EPS:
                return None
            segments.append((cell, km, minutes, energy, flight.full_path[-1]))
            proxy = replace(proxy, position=flight.full_path[-1], airborne=True)
        relay = SearchCell("RELAY", point, 0, "charge_rendezvous")
        _, home_km, home_minutes, home_energy = self._flight(
            proxy, (point,), self.model._task_duration(relay, proxy), land=True)
        if not segments:
            home_energy = self.model.recovery_energy(proxy, vehicle, node, hold, home_energy)
        flight_upper = sum(entry[3].upper_wh for entry in segments) + home_energy.upper_wh
        if segments:
            # 每个中间任务完成后也要能飞向同一备用回收点。
            prefix_upper = 0.0
            for _, _, _, energy, endpoint in segments[:-1]:
                prefix_upper += energy.upper_wh
                intermediate = replace(proxy, position=endpoint)
                _, _, _, escape = self._flight(
                    intermediate, (point,), self.config.uav_takeoff_landing_min / 2, land=True)
                flight_upper = max(flight_upper, prefix_upper + escape.upper_wh)
        upper = hover.upper_wh + flight_upper
        target = max(aircraft.battery_wh, self.config.uav_reserve_wh + upper)
        capacity = self.config.uav_capacity_wh(aircraft.uav_id)
        docked = not aircraft.airborne and carrier == vehicle.ugv_id and aircraft.position == self.road.nodes[vehicle.node_id]
        needs_charge = upper > aircraft.battery_wh - self.config.uav_reserve_wh + EPS
        if not emergency and (target > capacity + EPS or needs_charge and not (support and docked)):
            return None
        if needs_charge and segments and docked and not emergency:
            forecast = getattr(self.energy, "forecast_remaining_energy", None)
            if forecast is not None:
                # 只用已发生的RLS观测调整计划补能量，离线机会约束和容量判定保持原口径。
                baseline = sum(segment[3].mean_wh for segment in segments) + home_energy.mean_wh
                duration = sum(segment[2] for segment in segments) + home_minutes
                key = (aircraft.uav_id, baseline, duration)
                if key not in self.charge_forecasts:
                    self.charge_forecasts[key] = forecast(baseline, duration * 60, aircraft.uav_id).upper_wh
                target = min(capacity, max(target, self.config.uav_reserve_wh + self.charge_forecasts[key]))
        if docked and support and segments and any(s.name == "reserve_margin_wh" for s in self.problem.objectives):
            target = capacity
        if (needs_charge and segments and not emergency and self.rolling_policy
                and self.rolling_policy.enabled("charge") and capacity - target > 1):
            targets = (target, target + .25 * (capacity - target), target + .5 * (capacity - target), capacity)
            rows = [(candidate / capacity, (candidate - aircraft.battery_wh) / capacity,
                     upper / capacity, target / capacity, travel_min / 60,
                     len(segments) / self.config.future_tasks_per_sortie,
                     max(0.0, vehicle.available_time_min - aircraft.available_time_min) / 60)
                    for candidate in targets]
            target = targets[self.rolling_policy.order("charge", rows)[0]]
        minutes_charge = max(0.0, target - aircraft.battery_wh) * 60 / self.config.charging_power_w
        if 0 < minutes_charge <= MIN_CHARGE_MIN:
            minutes_charge = MIN_CHARGE_MIN * 2
            target = min(capacity, aircraft.battery_wh + minutes_charge * self.config.charging_power_w / 60)
            minutes_charge = (target - aircraft.battery_wh) * 60 / self.config.charging_power_w
            if minutes_charge <= MIN_CHARGE_MIN:
                return None
        # 沿用执行层的应急恢复口径，只允许无任务航次使用。
        if emergency:
            target, minutes_charge = aircraft.battery_wh, 0.0
            usable = max(0.0, target - self.config.uav_reserve_wh - hover.upper_wh)
            home_energy = EnergyEstimate(min(home_energy.mean_wh, usable), 0, min(home_energy.upper_wh, usable))
            flight_upper = home_energy.upper_wh
        stage = len(state.sorties) * 4
        genes = []

        def add(action: str, start: float, end: float, energy: EnergyEstimate = ZERO_ENERGY,
                distance: float = 0.0, *, cell: SearchCell | None = None, site: str = node) -> None:
            actor = "" if action == "drive" else aircraft.uav_id
            kind = cell.canonical_task_type if cell else {
                "drive": "ground_support", "recover": "recovery",
                "charge": "charge_rendezvous", "charge_wait": "charge_rendezvous",
            }[action]
            if cell and cell.cell_id.startswith(SCOUT_PREFIX):
                kind = SCOUT_KIND
            task_id = cell.cell_id if cell else f"{action.upper()}-{actor or vehicle.ugv_id}"
            genes.append(ChromosomeGene("", task_id, kind, actor, vehicle.ugv_id, 0, action,
                                        target_edge=cell.target_edge if cell else None, target_node=site,
                                        stage=stage, start_time_min=start, end_time_min=end,
                                        charge_minutes=end-start if action == "charge" else 0.0,
                                        charge_target_wh=target if action == "charge" else 0.0,
                                        energy_mean_wh=energy.mean_wh, energy_upper_wh=energy.upper_wh,
                                        forecast_margin_wh=(target - self.config.uav_reserve_wh - upper if action == "recover" else None), distance_km=distance, confidence=self.config.confidence))

        charge_end, wait = vehicle.available_time_min, 0.0
        if minutes_charge:
            charge_start = max(aircraft.available_time_min, vehicle.node_arrival_time_min, vehicle.available_time_min)
            wait = max(0.0, charge_start - aircraft.available_time_min)
            if wait > EPS:
                add("charge_wait", aircraft.available_time_min, charge_start, site=vehicle.node_id)
            charge_end = charge_start + minutes_charge
            add("charge", charge_start, charge_end, site=vehicle.node_id)
            stage += 1
        if moves:
            departure = max(departure, charge_end)
            arrival = departure + travel_min
            road_energy = self._road_energy(vehicle, route) if self.costs_vehicle_energy else ZERO_ENERGY
            add("drive", departure, arrival, road_energy, self.road.route_length(route))
            stage += 1
        if hold:
            # 悬停由事件执行器逐窗计量。规划指标将该段能耗计入随后首段的预算。
            first_energy = segments[0][3] if segments else home_energy
            combined = EnergyEstimate(first_energy.mean_wh + hover.mean_wh,
                                      first_energy.std_wh + hover.std_wh, first_energy.upper_wh + hover.upper_wh)
        start = max(available, arrival, charge_end if minutes_charge else 0.0)
        time = start
        for index, (cell, km, duration, energy, _) in enumerate(segments):
            add("assist" if cell.is_road_inspection else "execute", time, time + duration,
                combined if hold and index == 0 else energy, km, cell=cell)
            time += duration
            stage += 1
        end = time + home_minutes
        add("recover", time, end, combined if hold and not segments else home_energy, home_km)
        ugvs = state.ugvs | {vehicle.ugv_id: replace(vehicle, node_id=node, available_time_min=charge_end,
                                                     node_arrival_time_min=arrival)}
        uavs = dict(state.uavs)
        if moves:
            for passenger in state.uavs.values():
                if passenger.landed_on_ugv_id == vehicle.ugv_id and not passenger.airborne:
                    uavs[passenger.uav_id] = replace(passenger, position=point,
                                                     available_time_min=max(passenger.available_time_min, arrival))
        flown_upper = sum(entry[3].upper_wh for entry in segments) + home_energy.upper_wh
        uavs[aircraft.uav_id] = replace(aircraft, position=point, available_time_min=end,
                                        battery_wh=max(self.config.uav_reserve_wh, target-hover.upper_wh-flown_upper),
                                        airborne=False, landed_on_ugv_id=vehicle.ugv_id)
        chosen = replace(request, ugv_id=vehicle.ugv_id, node=node)
        drive_ready = state.drive_ready | {vehicle.ugv_id: max(state.drive_ready[vehicle.ugv_id], end)}
        result = Schedule(uavs, ugvs, drive_ready, state.genes + tuple(genes), state.sorties + (chosen,))
        return Option(chosen, result, end-aircraft.available_time_min, sum(g.energy_mean_wh for g in genes),
                      sum(g.energy_upper_wh for g in genes if g.uav_id), wait)

    def options(self, state: Schedule, request: Sortie, *, support: bool = True,
                only_vehicle: str = "", emergency: bool = False, node_limit: int | None = None) -> list[Option]:
        """功能：枚举服务车辆和会合节点并保留可通过约束检查的候选。
        参数：当前推演状态、待插航次、可选服务范围、应急标志。
        返回：可行候选列表。
        调用位置：图策略、已承诺回收和ALNS修复。
        """
        result = []
        for vehicle in state.ugvs.values():
            if only_vehicle and vehicle.ugv_id != only_vehicle:
                continue
            nodes = self._nodes(state, request, vehicle, support)
            shortlisted = 0
            shortlist_limit = min(self.config.rendezvous_top_k, node_limit or self.config.rendezvous_top_k)
            if (support and len(nodes) > shortlist_limit and request.task_ids and not emergency
                    and self.rolling_policy and self.rolling_policy.enabled("site")):
                aircraft = state.uavs[request.uav_id]
                first = self.cells[request.task_ids[0]].center
                last = self.cells[request.task_ids[-1]].center
                rows = [(first.distance_to(self.road.nodes[node]) / 30,
                         last.distance_to(self.road.nodes[node]) / 30,
                         self.road.nodes[vehicle.node_id].distance_to(self.road.nodes[node]) / 30,
                         aircraft.position.distance_to(self.road.nodes[node]) / 30,
                         aircraft.battery_wh / self.config.uav_capacity_wh(aircraft.uav_id),
                         float(node == vehicle.node_id), float(node == request.node),
                         float(aircraft.airborne)) for node in nodes]
                order = self.rolling_policy.order("site", rows, shortlist_limit)
                nodes = tuple(nodes[i] for i in (*order, *(i for i in range(len(nodes)) if i not in order)))
                shortlisted = len(order)
            else:
                nodes = nodes[:node_limit]
            before = len(result)
            for index, node in enumerate(nodes):
                if perf_counter() >= self.deadline:
                    return result
                if shortlisted and index == shortlisted and len(result) > before:
                    break
                try:
                    option = self._option(state, request, vehicle, node, support, emergency=emergency)
                except (ValueError, RuntimeError) as error:
                    if "禁飞区" not in str(error):
                        raise
                    continue
                self.expanded_options += 1
                if option is not None:
                    result.append(option)
        return result

    def task_options(self, state: Schedule, task_id: str) -> list[Option]:
        """功能：枚举任务对应的UAV、UGV、道路会合点和部分充电方案。
        参数：当前计划状态与任务编号。
        返回：按完成时刻和增量代价排序的可行插入项。
        调用位置：PPO动作筛选、遗憾修复及ALNS重建。
        """
        result = []
        for uav in state.uavs.values():
            if uav.uav_id in self.unavailable or uav.uav_id in self.forced and uav.airborne:
                continue
            request = Sortie(uav.uav_id, (task_id,))
            result.extend(self.options(state, request, support=False))
            if not result or result[-1].sortie.uav_id != uav.uav_id:
                result.extend(self.options(state, request, node_limit=3))
        result.sort(key=lambda item: (
            item.elapsed_min,
            item.wait_min,
            item.mean_wh,
            item.sortie.ugv_id,
            item.sortie.node,
            item.sortie.uav_id,
        ))
        return result

    def option_at(self, state: Schedule, request: Sortie) -> Option | None:
        """在当前快照重放原会合点与服务车辆。"""
        vehicle = state.ugvs.get(request.ugv_id)
        if vehicle is None or perf_counter() >= self.deadline:
            return None
        if request.node not in self._nodes(state, request, vehicle, True):
            return None
        try:
            return self._option(state, request, vehicle, request.node, True)
        except (ValueError, RuntimeError) as error:
            if "禁飞区" not in str(error):
                raise
            return None

    def individual(self, state: Schedule, name: str) -> UnifiedChromosome:
        """功能：补齐各主体动作序号和未分配任务清单。
        参数：已核算时间和能耗的计划状态与算法名称。
        返回：执行器可消费的染色体。
        调用位置：规划发布与训练回合评价。
        """
        counters = defaultdict(int)
        genes = []
        locations = {v.ugv_id: v.node_id for v in self.problem.ugvs}
        for gene in state.genes:
            actor = gene.uav_id or gene.ugv_id
            if gene.committed:
                counters[actor] = max(counters[actor], gene.sequence)
                genes.append(gene)
            else:
                if gene.action == "drive" and not self.costs_vehicle_energy:
                    route = self.road.shortest_path(locations[gene.ugv_id], gene.target_node)
                    energy = self._road_energy(state.ugvs[gene.ugv_id], route)
                    gene = replace(gene, energy_mean_wh=energy.mean_wh, energy_upper_wh=energy.upper_wh)
                counters[actor] += 1
                number = counters[actor]
                genes.append(replace(gene, sequence=number,
                                     gene_id=f"r{self.problem.round_index}-{actor}-{number}"))
            if gene.action == "drive":
                locations[gene.ugv_id] = gene.target_node
        assigned = {g.task_id for g in genes if g.action in SEARCH_ACTIONS and g.task_type != SCOUT_KIND
                    and not g.committed}
        return UnifiedChromosome(tuple(genes), name, tuple(sorted(self.cells.keys() - assigned)))
