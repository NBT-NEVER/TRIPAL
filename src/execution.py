# _*_coding:UTF-8_*_
"""
开发者: NBT
开发时间: 2026-11-13
文件名: execution.py
功能说明: 按事件时间执行已启动动作，并在完成事件后调用完整未来规划接口
版本号：2.0
"""

from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import asdict, replace
import heapq
from itertools import count
from time import perf_counter

from .models import EnergyEstimate, SearchCell, UnifiedChromosome
from .problem_model import RecoveryCommitment, RemainingActionEnergy
from .planning import path_length
from .algorithms.replanning import RiskResourceReplanner


def _charge_before_drive(drive, vehicle, charge_candidates):
    if drive is None or drive.action != "drive":
        return False
    return any(g.action == "charge" and g.ugv_id == vehicle.ugv_id
               and g.target_node == vehicle.node_id and g.end_time_min <= drive.start_time_min + 1e-7
               for g in charge_candidates)


def _shadow(simulation: object) -> object:
    """功能：构造环境私有动作推演副本，未来计量和发现结果不进入算法观测。
    参数：simulation 为当前执行器。
    返回：共用只读网络权重、隔离动态状态的执行副本。
    调用位置：动作启动与环境事件排队。
    """

    shadow = copy(simulation)
    shadow.scenario = copy(simulation.scenario)
    shadow.scenario.uavs = deepcopy(simulation.scenario.uavs)
    shadow.scenario.ugvs = deepcopy(simulation.scenario.ugvs)
    # 场景几何不可变；隔离动态车辆和道路知识即可，无需反复复制静态曲线与路径缓存。
    shadow.road = copy(simulation.road)
    shadow.road.known_blocked = set(simulation.road.known_blocked)
    shadow.road._path_cache = dict(simulation.road._path_cache)
    shadow.events, shadow.round_metrics = [], []
    shadow.covered_cells, shadow.found_victims = set(simulation.covered_cells), set(simulation.found_victims)
    shadow.path_history = {u.uav_id: [u.position] for u in shadow.scenario.uavs}
    shadow.progress_callback = None
    shadow.logger = None
    shadow.energy = copy(simulation.energy)
    shadow.energy.adapter = copy(simulation.energy.adapter)
    for name in ("online_context", "online_steps", "rls_context"):
        setattr(shadow.energy.adapter, name, deepcopy(getattr(simulation.energy.adapter, name)))
    shadow.vehicle_energy = copy(simulation.vehicle_energy)
    shadow.vehicle_energy.context = deepcopy(simulation.vehicle_energy.context)
    shadow.vehicle_energy.rls_context = deepcopy(simulation.vehicle_energy.rls_context)
    return shadow


def run_event_simulation(simulation: object, *, task_releases: tuple[tuple[float, SearchCell], ...] = (), recovery_policy=None, energy_meter=None) -> dict[str, object]:
    """功能：事件驱动执行完整未来规划，只启动当前可用资源的首项动作。
    参数：simulation 提供物理动作执行器、真值环境和算法接口。
    返回：结构化结果；已启动动作完成后才提交状态与计量观测。
    调用位置：SearchRescueSimulation.run。
    """

    sim = simulation
    tripal_execution = sim.scheduler.algorithm.name == "graph_ppo_rolling_alns"
    last_stalled_dispatch = None
    queue, serial = [], count()
    active_uavs, active_ugvs, reserved = {}, {}, set()
    recovery_locks = {}  # 车辆到达后也必须等待已启动回收的 UAV 真正落车。
    escape_commitments = {}  # 搜索完成后继续保留已预算的备用回收节点，直到真正落车。
    recovery_forecasts = {}
    current_time = 0.0
    stop_reason = "max_rounds"
    replanner = RiskResourceReplanner(sim.config)
    rolling_policy = getattr(sim.scheduler.algorithm, "rolling_policy", None)
    trigger_reasons = {"initial"}
    forced_recovery = set()
    pending_genes = []
    active_genes = {}
    completed_gene_ids = set()
    planning_barrier = False
    metrics_event_index, metrics_covered = 0, 0
    sim.scheduler.persistent_execution = True
    sim._progress(f"仿真开始：四 UAV / 两 UGV，置信度={sim.config.confidence:.2f}，事件滚动上限={sim.config.max_rounds}")

    def push(time: float, kind: str, data: object) -> None:
        heapq.heappush(queue, (round(max(current_time, float(time)), 4), next(serial), kind, data))

    task_ids = {cell.cell_id for cell in sim.scenario.cells}
    for time, cell in task_releases:
        if not 0 <= time < float("inf") or cell.cell_id in task_ids:
            raise ValueError("临时任务的发布时间必须有限且非负，编号必须唯一")
        task_ids.add(cell.cell_id)
        push(time, "task_release", cell)

    def resource_replan(reason: str | None, actor: str, time: float) -> str | None:
        """由策略处理常规资源事件，风险与执行阻塞沿用原触发。"""
        charging_started = reason == "charging_started"
        arrived = reason == "charging_service_point_arrival"
        if ((charging_started or arrived)
                and rolling_policy and rolling_policy.enabled("replan")
                and not planning_barrier and not forced_recovery
                and any(g.action in {"execute", "assist"} for g in pending_genes)):
            actor_state = next((u for u in sim.scenario.uavs if u.uav_id == actor), None)
            battery = actor_state.battery_wh / sim.config.uav_capacity_wh(actor) if actor_state else 0.0
            context = (float(charging_started), float(arrived), battery,
                       len(active_uavs) / max(1, len(sim.scenario.uavs)),
                       len(active_ugvs) / max(1, len(sim.scenario.ugvs)),
                       len(pending_genes) / 100,
                       len(sim.covered_cells) / max(1, len(sim.scenario.cells)),
                       min(1.0, (current_time - sim.scheduler.decision_time_min) / 60))
            chosen = rolling_policy.order("replan", [(*context, 0.0), (*context, 1.0)])[0]
            sim._record("replan_policy_decision", actor, time, reason=reason, replan=bool(chosen))
            return reason if chosen else None
        return reason

    def observe(event: dict) -> str | None:
        event = dict(event)
        kind, actor, time = event.pop("event"), event.pop("actor"), event.pop("time_min")
        if kind == "road_edge_observed":
            sim._record(kind, actor, time, **event)
            edge = tuple(event["edge"].split("-"))
            if event["blocked"]:
                return observe({"event": "obstacle_discovered", "actor": actor, "time_min": time,
                                "source": "uav_road_inspection", "edge": event["edge"]})
            sim.road.known_clear.add(edge)
            return None
        if kind == "obstacle_discovered":
            edge = tuple(event["edge"].split("-"))
            if not sim.road.discover_blocked(edge):
                return None
            sim._record("obstacle_shared", actor, time, edge=event["edge"], recipients="all_uavs_and_ugvs", known_blocked_count=len(sim.road.known_blocked))
        if kind == "uav_energy_observation":
            action = active_uavs.get(actor)
            if action is None:
                return None
            adapter = sim.energy.adapter
            base, measured = float(event["window_baseline_wh"]), float(event["window_actual_wh"])
            duration = float(event["window_duration_s"])
            forecast, lower, upper = adapter.forecast_online_window("persistent", base, actor, duration / 5.0)
            state = adapter.update_online_rls("persistent", base, measured, model_id=actor)
            aircraft = next(u for u in sim.scenario.uavs if u.uav_id == actor)
            # 在线窗口仍完整提交给 RLS，但执行状态的实际电量不能低于安全储备线。
            # 动作结束时若累计观测能耗超出预算，超出部分由 energy_limited 记录，
            # 后续重规划安排返航或补能。
            if energy_meter:
                balance = energy_meter.debit(actor, measured, time)
            if recovery_policy and energy_meter:
                aircraft.battery_wh = balance
            else:
                aircraft.battery_wh = max(sim.config.uav_reserve_wh, aircraft.battery_wh - measured)
            action["last_observation_time"] = float(time)
            aircraft.energy_history.append((float(time), aircraft.battery_wh))
            action["baseline_remaining"] = max(0.0, action["baseline_remaining"] - base)
            action["seconds_remaining"] = max(0.0, action["seconds_remaining"] - duration)
            remaining = adapter.forecast_remaining_energy(action["baseline_remaining"], action["seconds_remaining"], actor)
            action["measured_wh"] = action.get("measured_wh", 0.0) + measured
            predicted_total = action["measured_wh"] + remaining.upper_wh
            exceeds_limit = predicted_total > action.get("energy_limit_wh", float("inf")) + 1e-7
            # 已启动动作不可抢占：95%上界只用于风险触发和日志，任务结束状态用当前在线均值投影，
            # 避免把尚未完成的承诺动作提前扣成不可行，从而丢失“完成后优先返航”基因。
            projected = aircraft.battery_wh - remaining.mean_wh
            action["projection"].battery_wh = projected if recovery_policy and energy_meter else max(0.0, projected)
            escape = recovery_forecasts.get(actor)
            reserve_margin = action["projection"].battery_wh - sim.config.uav_reserve_wh - (escape.energy.upper_wh if escape else 0.0)
            action["remaining_forecast"] = RemainingActionEnergy(actor, float(time), action["seconds_remaining"], action["baseline_remaining"], remaining.mean_wh, remaining.upper_wh, aircraft.battery_wh, reserve_margin)
            reason = replanner.energy_reason(
                actor,
                remaining.upper_wh,
                reserve_margin,
                action["baseline_remaining"],
                action_id=str(action.get("action_id") or action.get("task_id") or "active"),
                exceeds_limit=exceeds_limit,
            )
            # 已进入强制返航状态后，继续观测而不为同一风险重复求解。
            # 当前不可抢占动作及其后继返航约束都未改变，重复触发只会延长空中等待。
            if actor in forced_recovery:
                reason = None
            elif reason:
                forced_recovery.add(actor)
            sim._record(kind, actor, time, **event, forecast_before_update_wh=forecast, lower_before_update_wh=lower, upper_before_update_wh=upper, rls_update_count=state["update_count"], remaining_baseline_wh=action["baseline_remaining"], remaining_mean_wh=remaining.mean_wh, remaining_upper_wh=remaining.upper_wh, reserve_margin_wh=reserve_margin, battery_wh=aircraft.battery_wh, predicted_final_action_wh=predicted_total, action_energy_limit_wh=action.get("energy_limit_wh"), exceeds_limit=exceeds_limit, replan_reason=reason)
            return reason
        if kind == "ugv_energy_observation":
            state = sim.vehicle_energy.update_online_rls(actor, float(event["window_baseline_wh"]), float(event["window_actual_wh"]))
            estimate = sim.vehicle_energy.forecast_remaining_energy(actor, float(event["remaining_baseline_wh"]), float(event["remaining_duration_s"]), sim.config.confidence)
            # UGV 没有剩余电量硬约束；每5秒更新RLS，但正常预测变化不单独打断当前计划。
            sim._record(kind, actor, time, **event, rls_update_count=state["update_count"], remaining_mean_wh=estimate.mean_wh, remaining_upper_wh=estimate.upper_wh, replan_reason=None)
            return None
        if kind == "cell_covered":
            sim.covered_cells.add(event["cell_id"])
        if kind == "victim_found":
            if event["victim_id"] in sim.found_victims:
                return
            sim.found_victims.add(event["victim_id"])
        if kind == "ugv_move":
            sim.road.known_clear.add(tuple(sorted((event["from_node"], event["node"]))))
            vehicle = next(g for g in sim.scenario.ugvs if g.ugv_id == actor)
            vehicle.node_id, vehicle.node_arrival_time_min = event["node"], float(time)
            vehicle.route_history.append(event["node"])
            # 只提交已经完成的道路边，不提前吸收整条未来路线的校正结果。
            for uav in sim.scenario.uavs:
                if not uav.airborne and uav.landed_on_ugv_id == actor and uav.uav_id not in active_uavs:
                    uav.position = sim.scenario.nodes[vehicle.node_id]
                    uav.available_time_min = float(time)
        sim._record(kind, actor, time, **event)
        # 仅实际存在充电时长时触发“开始充电”重规划；零时长的兼容充电事件
        # 只是状态同步，不能反复触发同一节点的规划。
        # 低于 1e-4 min 的计划在执行层会量化为 0 Wh，不应触发新的全局规划。
        charging_started = kind == "uav_charge_started" and float(event.get("planned_minutes", 0.0)) > 1e-4
        landing = kind == "uav_landing" and active_uavs.get(actor, {}).get("task") is not None and not active_uavs[actor]["task"].charge_after_landing
        reason = replanner.resource_reason(kind, charging_service_point=landing, charging_started=charging_started)
        return resource_replan(reason, actor, time)

    def start_drive(plan: object, departing: set[str]) -> None:
        ugv = next(g for g in sim.scenario.ugvs if g.ugv_id == plan.ugv_id)
        if plan.ugv_id in active_ugvs or ugv.node_id == plan.rendezvous_node:
            return
        if plan.ugv_id in recovery_locks and recovery_locks[plan.ugv_id]["target"] != plan.rendezvous_node:
            raise ValueError("已承诺回收的车辆不能提前离开会合节点")
        environment = _shadow(sim)
        vehicle = next(g for g in environment.scenario.ugvs if g.ugv_id == plan.ugv_id)
        for uav in environment.scenario.uavs:
            if uav.uav_id in departing:
                uav.landed_on_ugv_id = None
        _, actual_arrival = environment._move_ugv(vehicle, plan.rendezvous_node, one_edge=True)
        projection = replace(ugv, node_id=plan.rendezvous_node, available_time_min=plan.ugv_arrival_time_min, node_arrival_time_min=plan.ugv_arrival_time_min)
        active_ugvs[plan.ugv_id] = {"projection": projection, "actual_arrival": plan.ugv_arrival_time_min, "target": plan.rendezvous_node, "charge": False}
        for event in environment.events:
            push(event["time_min"], "event", event)
        push(actual_arrival, "drive_done", (plan, environment.vehicle_energy, departing))

    def start_uav(plan: object, task: object) -> None:
        environment = _shadow(sim)
        environment.allow_reserve_use = recovery_policy is not None
        uav = next(u for u in sim.scenario.uavs if u.uav_id == task.uav_id)
        ugv = next(g for g in sim.scenario.ugvs if g.ugv_id == plan.ugv_id)
        vehicle_action = active_ugvs.get(plan.ugv_id)
        arrival = float(vehicle_action["actual_arrival"]) if vehicle_action else (ugv.node_arrival_time_min if ugv.node_id == plan.rendezvous_node else plan.ugv_arrival_time_min)
        # 车辆行驶与空中动作并发；环境直到真实到达后才允许降落。
        environment._move_ugv = lambda *_: (plan.rendezvous_node, arrival)
        single = replace(plan, tasks=(task,))
        environment._execute_group(single)
        final_uav = next(u for u in environment.scenario.uavs if u.uav_id == task.uav_id)
        projected_energy = EnergyEstimate(0, 0, 0) if not uav.airborne and task.reposition_only else sim.energy.estimate_path(task.flight_plan.full_path, sim.scheduler._task_duration(task.cell, uav, land=task.reposition_only), model_id=uav.uav_id)
        if task.reposition_only:
            projected_energy = task.energy
        projection = replace(uav, position=task.flight_plan.full_path[-1], available_time_min=task.arrival_time_min + task.charge_minutes, battery_wh=(task.charge_target_wh if task.charge_after_landing else uav.battery_wh - projected_energy.upper_wh), airborne=not task.reposition_only, landed_on_ugv_id=plan.ugv_id if task.reposition_only else None)
        active_uavs[task.uav_id] = {
            "projection": projection,
            "task_id": None if task.reposition_only else task.cell.cell_id,
            "action_id": f"{task.cell.cell_id}:{task.arrival_time_min:.6f}",
            "task": task,
            "ugv_id": plan.ugv_id,
            # RLS 风险预算使用动作启动时可用的硬电量上限；离线预测上界仍在规划阶段独立校验。
            "energy_limit_wh": max(0.0, uav.battery_wh - sim.config.uav_reserve_wh),
            "measured_wh": 0.0,
        }
        observations = [e for e in environment.events if e["event"] == "uav_energy_observation"]
        active_uavs[task.uav_id].update(baseline_remaining=sum(float(e["window_baseline_wh"]) for e in observations), seconds_remaining=sum(float(e["window_duration_s"]) for e in observations))
        if task.reposition_only:
            lock = recovery_locks.setdefault(plan.ugv_id, {"target": plan.rendezvous_node, "uavs": set()})
            if lock["target"] != plan.rendezvous_node:
                raise ValueError("同一车辆存在冲突的已启动回收目的地")
            lock["uavs"].add(task.uav_id)
        else:
            escape_commitments[task.uav_id] = (plan.ugv_id, plan.rendezvous_node)
            endpoint = task.flight_plan.full_path[-1]
            node = sim.scenario.nodes[plan.rendezvous_node]
            escape = sim.air.plan_flight(endpoint, (node,), node, airborne=True)
            flight_energy = sim.energy.estimate_path(escape.full_path, sim.config.uav_takeoff_landing_min / 2, model_id=uav.uav_id)
            air_arrival = task.arrival_time_min + path_length(escape.full_path) / sim.config.uav_speed_kmh * 60
            hover_wait = max(0.0, arrival - air_arrival)
            hover_energy = sim.scheduler._hover_energy(hover_wait, uav.uav_id)
            estimate = EnergyEstimate(flight_energy.mean_wh + hover_energy.mean_wh, flight_energy.std_wh + hover_energy.std_wh, flight_energy.upper_wh + hover_energy.upper_wh)
            recovery_forecasts[task.uav_id] = RecoveryCommitment(task.uav_id, plan.ugv_id, plan.rendezvous_node, endpoint, estimate, hover_wait)
            active_uavs[task.uav_id]["energy_limit_wh"] = max(0.0, uav.battery_wh - sim.config.uav_reserve_wh - estimate.upper_wh)
        if not task.reposition_only:
            reserved.add(task.cell.cell_id)
            uav.landed_on_ugv_id = None
        if task.charge_after_landing:
            active_ugvs[plan.ugv_id] = {"projection": replace(ugv, available_time_min=projection.available_time_min), "actual_arrival": ugv.node_arrival_time_min, "target": ugv.node_id, "charge": True}
        for event in environment.events:
            push(event["time_min"], "event", event)
        push(final_uav.available_time_min, "uav_done", (task.uav_id, environment, task))

    def record_wait_energy(aircraft, measured: float, battery_before: float, **details) -> None:
        raw_margin = battery_before - measured - sim.config.uav_reserve_wh
        details.setdefault("wind_trace", [])
        sim._record("uav_energy_trace", aircraft.uav_id, current_time,
                    dynamic_wind_energy_wh=measured, raw_actual_energy_wh=measured,
                    raw_reserve_margin_wh=round(raw_margin, 4), battery_before_wh=battery_before,
                    battery_after_wh=aircraft.battery_wh, energy_limited=raw_margin < -1e-7, **details)

    def start_air_wait(uav: object, until: float) -> None:
        """功能：把空中等待编码为可逐窗观测的环境动作，等待不免费也不每5秒重调度。
        参数：当前UAV与最近资源事件的时刻。
        返回：无，登记等待动作与已发生计量事件。
        调用位置：本轮没有可启动搜索或回收的空中UAV。
        """
        duration = max(0.0, until-current_time)
        if duration <= 1e-7:
            return
        environment = _shadow(sim)
        aircraft = next(u for u in environment.scenario.uavs if u.uav_id == uav.uav_id)
        aircraft.available_time_min = current_time
        base, measured, trace = environment._simulate_uav_energy(aircraft, (uav.position, uav.position), duration*60, speed_mps=0.0)
        estimate = sim.scheduler._hover_energy(duration, uav.uav_id)
        recovery = recovery_forecasts.get(uav.uav_id)
        limit = max(0.0, uav.battery_wh-sim.config.uav_reserve_wh-(recovery.energy.upper_wh if recovery else 0.0))
        active_uavs[uav.uav_id] = {"projection": replace(uav, available_time_min=until, battery_wh=uav.battery_wh-estimate.upper_wh), "task_id": None, "action_id": f"hover:{current_time:.6f}:{until:.6f}", "task": None, "ugv_id": None, "baseline_remaining": base, "seconds_remaining": duration*60, "energy_limit_wh": limit, "measured_wh": 0.0, "started_time": current_time, "battery_before_wh": uav.battery_wh}
        for event in environment.events:
            push(event["time_min"], "event", event)
        push(until, "wait_done", (uav.uav_id, duration, base, measured, trace))

    def advance(until: float | None = None) -> bool:
        nonlocal current_time
        triggered = False
        completed = False
        while queue and (until is not None or not completed and not triggered):
            if until is not None and queue[0][0] > until + 1e-7:
                break
            current_time = queue[0][0]
            batch = []
            while queue and abs(queue[0][0] - current_time) < 1e-7:
                batch.append(heapq.heappop(queue))
            for _, _, kind, data in batch:
                if kind == "task_release":
                    sim.scenario.cells.append(data)
                    sim._record("task_released", "scheduler", current_time, task_id=data.cell_id, priority=data.priority)
                    trigger_reasons.add("task_released")
                    triggered = True
                elif kind == "event":
                    reason = observe(data)
                    if reason:
                        trigger_reasons.add(reason)
                        triggered = True
                elif kind == "drive_done":
                    plan, predictor, departing = data
                    ugv_id = plan.ugv_id
                    vehicle = next(g for g in sim.scenario.ugvs if g.ugv_id == ugv_id)
                    vehicle.available_time_min = current_time
                    sim.vehicle_energy.context[ugv_id] = predictor.context.get(ugv_id, [])
                    active_ugvs.pop(ugv_id, None)
                    remaining_path = plan.road_path[plan.road_path.index(vehicle.node_id):]
                    interrupted_by_road_update = any(
                        tuple(sorted(edge)) in sim.road.known_blocked
                        for edge in zip(remaining_path, remaining_path[1:])
                    )
                    if interrupted_by_road_update:
                        gene = active_genes.pop(ugv_id, None)
                        if gene:
                            completed_gene_ids.add(gene.gene_id)
                    elif vehicle.node_id != plan.rendezvous_node:
                        # 只在到达当前边或确认入口断路后，以最新公共知识规划下一条边。
                        route = sim.road.shortest_path(vehicle.node_id, plan.rendezvous_node)
                        if route:
                            arrival = sim.scheduler._ugv_arrival_time(vehicle, plan.rendezvous_node, route)
                            start_drive(replace(plan, road_path=route, ugv_arrival_time_min=arrival), departing)
                            if arrival > plan.ugv_arrival_time_min + 1e-4:
                                sim._record("ugv_arrival_delayed", ugv_id, current_time, target=plan.rendezvous_node,
                                            previous_eta_min=plan.ugv_arrival_time_min, eta_min=arrival)
                                trigger_reasons.add("ugv_arrival_delayed")
                                triggered = True
                        else:
                            gene = active_genes.pop(ugv_id, None)
                            if gene:
                                completed_gene_ids.add(gene.gene_id)
                            trigger_reasons.add("road_knowledge_changed")
                            triggered = True
                    else:
                        gene = active_genes.pop(ugv_id, None)
                        if gene:
                            completed_gene_ids.add(gene.gene_id)
                        reason = resource_replan("charging_service_point_arrival", ugv_id, current_time)
                        if reason:
                            trigger_reasons.add(reason)
                            triggered = True
                    completed = True
                elif kind == "uav_done":
                    uav_id, environment, task = data
                    final = next(u for u in environment.scenario.uavs if u.uav_id == uav_id)
                    real = next(u for u in sim.scenario.uavs if u.uav_id == uav_id)
                    observed_history = list(real.energy_history)
                    # 影子环境已经完整模拟了动作，但每个 5 秒窗口的实际能耗也已在
                    # observe() 中从真实状态扣除。不能再次复制 final.battery_wh，
                    # 否则整段动作会被重复扣电，最终把 UAV 错误推到负电量。
                    for key in ("uav_id", "position", "host_ugv_id", "available_time_min", "airborne", "landed_on_ugv_id", "search_task_count"):
                        setattr(real, key, deepcopy(getattr(final, key)))
                    charged_wh = sum(
                        float(event.get("charged_wh", 0.0))
                        for event in environment.events
                        if event.get("event") == "uav_charge" and event.get("actor") == uav_id
                    )
                    energy_limited = any(
                        event.get("event") == "uav_energy_trace"
                        and event.get("actor") == uav_id
                        and bool(event.get("energy_limited"))
                        for event in environment.events
                    )
                    if charged_wh > 0.0:
                        real.battery_wh = min(sim.config.uav_capacity_wh(uav_id), real.battery_wh + charged_wh)
                        if energy_meter:
                            energy_meter.charge(uav_id, charged_wh, current_time)
                    real.energy_history = sorted(set(observed_history + real.energy_history))
                    sim.path_history[uav_id].extend(environment.path_history[uav_id][1:])
                    model_key = sim.energy.adapter._normalize_model_id(uav_id)
                    # 公共RLS已经按窗提交，不得用动作启动时的私有副本覆盖这些更新。
                    for name in ("online_context", "online_steps"):
                        source, target = getattr(environment.energy.adapter, name), getattr(sim.energy.adapter, name)
                        for key, value in source.items():
                            if key.startswith(model_key + ":"):
                                target[key] = deepcopy(value)
                    reserved.discard(task.cell.cell_id)
                    active_uavs.pop(uav_id, None)
                    gene = active_genes.pop(uav_id, None)
                    if gene:
                        completed_gene_ids.add(gene.gene_id)
                    if task.reposition_only:
                        if recovery_policy and uav_id in recovery_policy.returning:
                            recovery_policy.returning.discard(uav_id)
                            trigger_reasons.add("safe_recovery_completed")
                            triggered = True
                        escape_commitments.pop(uav_id, None)
                        recovery_forecasts.pop(uav_id, None)
                        forced_recovery.discard(uav_id)
                    elif energy_limited or (uav_id in forced_recovery and not any(
                            g.uav_id == uav_id and g.action == "recover" for g in pending_genes)):
                        # 连续三窗能耗超限时，当前搜索任务不能抢占；任务一旦结束，
                        # 必须立即用真实终点和剩余电量重规划下一动作，优先发布回收。
                        # 否则旧实现会继续等待未来染色体，导致 UAV 在空中无限悬停。
                        forced_recovery.add(uav_id)
                        trigger_reasons.add("uav_forced_recovery_ready")
                        triggered = True
                    # 重规划可能只保留了当前不可中断基因；若该基因完成后没有任何
                    # 后继动作，不能把 UAV 交给等待队列，必须立即重新生成未来方案。
                    if not task.reposition_only and not any(
                        gene.uav_id == uav_id and gene.gene_id not in completed_gene_ids
                        for gene in pending_genes
                    ):
                        trigger_reasons.add("future_action_exhausted")
                        triggered = True
                    for vehicle_id, lock in list(recovery_locks.items()):
                        lock["uavs"].discard(uav_id)
                        if not lock["uavs"]:
                            recovery_locks.pop(vehicle_id)
                    if task.charge_after_landing:
                        active_ugvs.pop(plan_ugv := real.landed_on_ugv_id, None)
                        next(g for g in sim.scenario.ugvs if g.ugv_id == plan_ugv).available_time_min = current_time
                    completed = True
                    if planning_barrier:
                        sim._record("planner_barrier_wait", uav_id, current_time, previous_gene_id=gene.gene_id if gene else None)
                elif kind == "wait_done":
                    uav_id, duration, baseline, measured, trace = data
                    aircraft = next(u for u in sim.scenario.uavs if u.uav_id == uav_id)
                    aircraft.available_time_min = current_time
                    wait_action = active_uavs.pop(uav_id)
                    sim._record("uav_hover_wait", uav_id, current_time, wait_minutes=duration, baseline_energy_wh=baseline, actual_energy_wh=measured, reason="await_resource_event")
                    record_wait_energy(aircraft, measured, wait_action["battery_before_wh"], wind_trace=trace)
                    completed = True
                elif kind == "wake":
                    completed = True
        if until is not None:
            current_time = max(current_time, until)
        return triggered

    round_index, dispatch_rounds = 0, 0
    while True:
        if trigger_reasons:
            # 物理搜索/回收不可抢占；临时悬停不是任务基因，不应锁到远期资源释放。
            waiting = {actor for actor, action in active_uavs.items() if action.get("task") is None}
            if waiting:
                queue[:] = [item for item in queue if not (item[2] == "event" and item[3].get("actor") in waiting or item[2] == "wait_done" and item[3][0] in waiting)]
                heapq.heapify(queue)
                for actor in waiting:
                    action = active_uavs[actor]
                    aircraft = next(u for u in sim.scenario.uavs if u.uav_id == actor)
                    last_observed = action.get("last_observation_time", action.get("started_time", current_time))
                    tail_minutes = max(0.0, current_time-last_observed)
                    if tail_minutes > 1e-7:
                        environment = _shadow(sim)
                        environment._simulate_uav_energy(replace(aircraft, available_time_min=last_observed), (aircraft.position, aircraft.position), tail_minutes*60, speed_mps=0.0)
                        for event in environment.events:
                            if event["event"] == "uav_energy_observation":
                                reason = observe(event)
                                if reason:
                                    trigger_reasons.add(reason)
                    active_uavs.pop(actor)
                    aircraft.available_time_min = current_time
                    sim._record("uav_hover_wait", actor, current_time, wait_minutes=max(0.0, current_time-action.get("started_time", current_time)), actual_energy_wh=action.get("measured_wh", 0.0), reason="replanning_cancelled_idle_wait")
                    record_wait_energy(aircraft, action["measured_wh"], action["battery_before_wh"])
        remaining_all = [cell for cell in sim.scenario.cells if cell.cell_id not in sim.covered_cells]
        if not remaining_all and not active_uavs and not active_ugvs and all(not u.airborne for u in sim.scenario.uavs) and not any(
                kind == "task_release" for _, _, kind, _ in queue):
            stop_reason = "all_search_tasks_completed"
            break
        if sim.config.stop_when_all_victims_found and len(sim.found_victims) == len(sim.scenario.victims) and not active_uavs and not active_ugvs:
            remaining_all = []
        final_recovery = dispatch_rounds >= sim.config.max_rounds
        if final_recovery and not active_uavs and not active_ugvs and all(not u.airborne for u in sim.scenario.uavs):
            break
        # 未被占用的空中资源随真实时间悬停，不能在等待事件时免费停在空中。
        for uav in sim.scenario.uavs:
            if uav.uav_id in active_uavs:
                continue
            carried = uav.landed_on_ugv_id in active_ugvs
            wait = max(0.0, current_time - uav.available_time_min)
            if wait < 0.0001:
                wait = 0.0
            if uav.airborne and wait > 1e-7:
                baseline, energy, _ = sim._simulate_uav_energy(uav, (uav.position, uav.position), wait * 60, speed_mps=0.0)
                before = uav.battery_wh
                if energy_meter:
                    balance = energy_meter.debit(uav.uav_id, energy, current_time)
                if recovery_policy and energy_meter:
                    uav.battery_wh = balance
                else:
                    uav.battery_wh = max(sim.config.uav_reserve_wh, uav.battery_wh - energy)
                uav.energy_history.append((current_time, uav.battery_wh))
                sim._record("uav_hover_wait", uav.uav_id, current_time, wait_minutes=wait, actual_energy_wh=energy, baseline_energy_wh=baseline, reason="decision_wait")
                record_wait_energy(uav, energy, before)
            uav.available_time_min = max(uav.available_time_min, current_time)
            if carried:
                uav.available_time_min = max(uav.available_time_min, active_ugvs[uav.landed_on_ugv_id]["projection"].available_time_min)
        for ugv in sim.scenario.ugvs:
            if ugv.ugv_id not in active_ugvs:
                ugv.available_time_min = max(ugv.available_time_min, current_time)
        observed_uavs = [deepcopy(active_uavs[u.uav_id]["projection"]) if u.uav_id in active_uavs else deepcopy(u) for u in sim.scenario.uavs]
        observed_ugvs = [deepcopy(active_ugvs[g.ugv_id]["projection"]) if g.ugv_id in active_ugvs else deepcopy(g) for g in sim.scenario.ugvs]
        for uav in observed_uavs:
            if uav.uav_id not in active_uavs and not uav.airborne and uav.landed_on_ugv_id in active_ugvs:
                uav.position = sim.scenario.nodes[active_ugvs[uav.landed_on_ugv_id]["target"]]
            uav.available_time_min = max(uav.available_time_min, current_time)
            if uav.uav_id in active_genes:
                uav.available_time_min = max(uav.available_time_min, active_genes[uav.uav_id].end_time_min)
        for ugv in observed_ugvs:
            ugv.available_time_min = max(ugv.available_time_min, current_time)
            if ugv.ugv_id in active_genes:
                ugv.available_time_min = max(ugv.available_time_min, active_genes[ugv.ugv_id].end_time_min)
        before_events, before_covered = metrics_event_index, metrics_covered
        if trigger_reasons:
            if energy_meter and round_index >= sim.config.max_rounds:
                stop_reason = "max_rounds"
                break
            round_index += 1
            remaining = [] if final_recovery else [cell for cell in remaining_all if cell.cell_id not in reserved]
            sim.scheduler.decision_time_min = current_time
            sim.scheduler.scenario_name = sim.scenario.name
            sim.scheduler.found_victim_count = len(sim.found_victims)
            sim.scheduler.committed_actions = tuple(action["task"] for action in active_uavs.values() if action["task"] is not None)
            sim.scheduler.recovery_commitments = tuple(recovery_forecasts.values())
            sim.scheduler.remaining_action_energy = tuple(action["remaining_forecast"] for action in active_uavs.values() if "remaining_forecast" in action)
            sim.scheduler.unavailable_uav_ids = frozenset(active_uavs)
            sim.scheduler.forced_recovery_uav_ids = frozenset(forced_recovery)
            sim.scheduler.execution_locked_targets = {key: value["target"] for key, value in active_ugvs.items()} | {key: value["target"] for key, value in recovery_locks.items()} | dict(escape_commitments.values())
            # 输入仍含原未来基因，只有实际已经启动的基因被标为不可变。
            frozen_ids = {g.gene_id for g in active_genes.values()}
            sim.scheduler.last_individual = replace(sim.scheduler.last_individual, genes=tuple(replace(g, committed=g.gene_id in frozen_ids) for g in sim.scheduler.last_individual.genes if g.gene_id not in completed_gene_ids))
            completed_gene_ids.clear()  # 基因编号在新一版染色体中可复用；仅保留求解期间完成的冻结项。
            sim._progress(f"全局重规划 {round_index} t={current_time:.2f} min：未完成={len(remaining_all)}，冻结动作={len(frozen_ids)}，原因={'+'.join(sorted(trigger_reasons))}")
            sim._record("replanning_triggered", "scheduler", current_time, reasons=sorted(trigger_reasons), committed_gene_ids=sorted(frozen_ids))
            trigger_reasons.clear()
            planning_barrier = True
            started = perf_counter()
            sim.scheduler.plan_round(round_index, observed_uavs, observed_ugvs, remaining)
            elapsed = perf_counter() - started
            solver_start = current_time
            advance(until=current_time + elapsed / 60.0)
            # 求解过程仅推进已经启动的动作；完成者等待，旧未来不再下发。
            planning_barrier = False
            sim._record("planning_completed", "scheduler", current_time, started_time_min=solver_start, wall_seconds=elapsed, barrier=True, pending_global_events=sorted(trigger_reasons))
            for vehicle in sim.scenario.ugvs:
                if vehicle.ugv_id not in active_ugvs:
                    vehicle.available_time_min = max(vehicle.available_time_min, current_time)
            for aircraft in sim.scenario.uavs:
                if aircraft.uav_id not in active_uavs:
                    wait = max(0.0, current_time-aircraft.available_time_min)
                    if aircraft.airborne and wait > 1e-7:
                        # 求解中完成搜索后实际悬停，不能把等待时间或能耗抹掉。
                        environment = _shadow(sim)
                        baseline, measured, trace = environment._simulate_uav_energy(aircraft, (aircraft.position, aircraft.position), wait*60, speed_mps=0.0)
                        battery_before = aircraft.battery_wh
                        observations = [e for e in environment.events if e["event"] == "uav_energy_observation"]
                        recovery = recovery_forecasts.get(aircraft.uav_id)
                        limit = max(0.0, aircraft.battery_wh-sim.config.uav_reserve_wh-(recovery.energy.upper_wh if recovery else 0.0))
                        active_uavs[aircraft.uav_id] = {"projection": deepcopy(aircraft), "action_id": f"barrier:{solver_start}", "task": None, "task_id": None, "ugv_id": None, "baseline_remaining": baseline, "seconds_remaining": wait*60, "energy_limit_wh": limit}
                        for event in observations:
                            reason = observe(event)
                            if reason:
                                trigger_reasons.add(reason)
                        active_uavs.pop(aircraft.uav_id, None)
                        sim._record("uav_hover_wait", aircraft.uav_id, current_time, wait_minutes=wait, actual_energy_wh=measured, baseline_energy_wh=baseline, reason="planner_barrier")
                        record_wait_energy(aircraft, measured, battery_before)
                    aircraft.available_time_min = max(aircraft.available_time_min, current_time)
            sim.chromosome_history.append({"round": round_index, "decision_time_min": solver_start, "published_time_min": current_time, "phase": sim.scheduler.planning_history[-1]["phase"], **sim.scheduler.last_individual.to_dict()})
            pending_genes = [g for g in sim.scheduler.last_individual.genes if not g.committed and g.gene_id not in completed_gene_ids]
            if trigger_reasons:
                if energy_meter:
                    sim.chromosome_history[-1]["superseded_before_dispatch"] = sorted(trigger_reasons)
                # 求解期间又出现全局事件，先吸收新约束，不发布过期解。
                continue
            if recovery_policy:
                pending_genes = recovery_policy.publish(
                    pending_genes, current_time, active_uavs, active_ugvs, recovery_locks,
                    escape_commitments, recovery_forecasts)
            if energy_meter:
                sim.chromosome_history[-1]["dispatch_genes"] = [asdict(g) for g in pending_genes]
                sim.chromosome_history[-1]["recovery_commitments"] = [asdict(c) for c in recovery_forecasts.values()]

        # 按每个平台的下一基因推进完整染色体；普通任务完成不会调用solve。
        first = {}
        for gene in pending_genes:
            actor = gene.uav_id or gene.ugv_id
            if actor not in first or gene.sequence < first[actor].sequence:
                first[actor] = gene
        ready = [g for actor, g in first.items() if actor not in active_genes and g.start_time_min <= current_time + 1e-4]
        for gene in list(ready):
            if gene.action == "charge_wait":
                if gene.end_time_min <= current_time + 1e-4:
                    pending_genes.remove(gene)
                    completed_gene_ids.add(gene.gene_id)
                ready.remove(gene)
        plans = []
        gene_for_task = {}
        for gene in sorted(ready, key=lambda g: (g.action == "drive", g.start_time_min, g.gene_id)):
            actor = gene.uav_id or gene.ugv_id
            if actor in active_uavs or actor in active_ugvs:
                continue
            vehicle = next(g for g in sim.scenario.ugvs if g.ugv_id == gene.ugv_id)
            if gene.action == "drive":
                if gene.ugv_id in recovery_locks and (not recovery_policy or recovery_locks[gene.ugv_id]["target"] != gene.target_node):
                    continue
                if vehicle.node_id == gene.target_node:
                    pending_genes.remove(gene)
                    completed_gene_ids.add(gene.gene_id)
                    continue
            else:
                aircraft = next(u for u in sim.scenario.uavs if u.uav_id == gene.uav_id)
                if aircraft.uav_id in forced_recovery and gene.action in {"execute", "assist"}:
                    trigger_reasons.add("uav_forced_recovery_ready")
                    continue
                if aircraft.landed_on_ugv_id in active_ugvs and not active_ugvs[aircraft.landed_on_ugv_id].get("charge"):
                    continue
                if gene.action in {"execute", "assist"} and (vehicle.node_id != gene.target_node or (vehicle.ugv_id in active_ugvs and not active_ugvs[vehicle.ugv_id].get("charge"))):
                    continue  # 回收车辆必须实际到位，不能以将来预计到达代替。
                if gene.action in {"recover", "charge"} and vehicle.node_id != gene.target_node:
                    continue
                if gene.action == "charge" and gene.ugv_id in active_ugvs:
                    continue
            projected_vehicles = [deepcopy(active_ugvs[g.ugv_id]["projection"]) if g.ugv_id in active_ugvs else deepcopy(g) for g in sim.scenario.ugvs]
            sim.scheduler.recovery_commitments = tuple(recovery_forecasts.values())
            one = UnifiedChromosome((replace(gene, stage=0, committed=False),), sim.scheduler.last_individual.strategy)
            try:
                decoded = sim.scheduler.decode_prefix(one, sim.scenario.uavs, projected_vehicles, remaining_all)
            except ValueError as error:
                if gene.action in {"execute", "assist"} and "编码首动作违反储备硬约束" in str(error):
                    trigger_reasons.add("uav_dispatch_energy_changed")
                    sim._record("planned_action_infeasible", actor, current_time, task_id=gene.task_id, reason=str(error))
                    continue
                raise
            plans.extend(decoded)
            gene_for_task[actor] = gene
        dispatched, summaries, types = [], [], set()
        started_drives = 0
        for plan in plans:
            vehicle = next(g for g in sim.scenario.ugvs if g.ugv_id == plan.ugv_id)
            busy_vehicle = active_ugvs.get(plan.ugv_id)
            if plan.ugv_id in recovery_locks and recovery_locks[plan.ugv_id]["target"] != plan.rendezvous_node:
                continue
            # 充电接口占用只禁止新增充电，不能阻止其他 UAV 在同一车辆上降落。
            if busy_vehicle and busy_vehicle["target"] != plan.rendezvous_node:
                continue
            tasks = [t for t in plan.tasks if t.uav_id not in active_uavs and not any(
                u.uav_id == t.uav_id and u.landed_on_ugv_id in active_ugvs
                and not active_ugvs[u.landed_on_ugv_id].get("charge") for u in sim.scenario.uavs
            )]
            if not tasks and plan.tasks:
                continue
            departing = {g.uav_id for g in ready if g.action in {"execute", "assist"}}
            if not busy_vehicle:
                drive_gene = first.get(plan.ugv_id)
                held = any(carrier == plan.ugv_id and (not recovery_policy or node != plan.rendezvous_node)
                           for carrier, node in escape_commitments.values())
                # 车辆只等待下一步即应充电的飞机。尚有前置任务的充电基因不能占用当前停车点。
                charge_first = _charge_before_drive(drive_gene, vehicle, first.values() if tripal_execution else pending_genes)
                matching_drive = drive_gene and drive_gene.action == "drive" and (
                    not recovery_policy or drive_gene.target_node == plan.rendezvous_node)
                if vehicle.node_id != plan.rendezvous_node and matching_drive and plan.ugv_id not in active_genes and not held and not charge_first:
                    start_drive(plan, departing)
                    types.add("drive")
                    started_drives += 1
                    active_genes[plan.ugv_id] = drive_gene
                    pending_genes.remove(drive_gene)
            for task in tasks:
                if task.reposition_only and not task.charge_after_landing and (vehicle.node_id != plan.rendezvous_node or (busy_vehicle and not busy_vehicle.get("charge"))):
                    # 未知断路会改变车辆到达时刻；车未到时不提前提交虚构落车结果。
                    continue
                if task.charge_after_landing and plan.ugv_id in active_ugvs:
                    continue
                aircraft = next(u for u in sim.scenario.uavs if u.uav_id == task.uav_id)
                if not aircraft.airborne and not (task.reposition_only and aircraft.landed_on_ugv_id == plan.ugv_id and aircraft.position == sim.scenario.nodes[plan.rendezvous_node]):
                    first_gene = gene_for_task[task.uav_id]
                    planned = sorted((g for g in pending_genes if g.uav_id == task.uav_id and g.sequence >= first_gene.sequence), key=lambda g: g.sequence)
                    upper = 0.0
                    for g in planned:
                        upper += g.energy_upper_wh
                        if g.action == "recover":
                            break
                    else:
                        upper = task.energy.upper_wh
                    sim._record("sortie_dispatch", task.uav_id, current_time, battery_wh=aircraft.battery_wh, forecast_upper_wh=upper)
                start_uav(plan, task)
                gene = gene_for_task[task.uav_id]
                active_genes[task.uav_id] = gene
                pending_genes.remove(gene)
                sim._record("chromosome_action_started", task.uav_id, current_time, gene_id=gene.gene_id, action=gene.action, task_id=gene.task_id, chromosome_round=round_index)
                kind = "charge" if task.charge_after_landing else ("recover" if task.reposition_only else "search")
                types.add(kind)
                summaries.append(f"[{kind.upper()}] {task.uav_id} → {task.cell.cell_id} @{plan.ugv_id}/{plan.rendezvous_node}")
                dispatched.append(task)
        for summary in summaries:
            sim._progress("  " + summary)
        if (dispatched or started_drives) and not final_recovery:
            dispatch_rounds += 1
        if trigger_reasons:
            continue
        release_times = [time for time, _, kind, _ in queue if kind in {"drive_done", "uav_done", "wait_done"} and time > current_time+1e-7]
        release_times += [g.start_time_min for g in pending_genes if g.start_time_min > current_time+1e-4]
        release_times += [g.end_time_min for g in pending_genes if g.action == "charge_wait" and g.end_time_min > current_time+1e-4]
        if release_times:
            for uav in sim.scenario.uavs:
                if uav.airborne and uav.uav_id not in active_uavs:
                    start_air_wait(uav, min(release_times))
        future_times = [g.start_time_min for g in first.values() if g.start_time_min > current_time+1e-4]
        future_times += [g.end_time_min for g in first.values() if g.action == "charge_wait" and g.end_time_min > current_time+1e-4]
        if future_times and (not queue or min(future_times) < queue[0][0]):
            push(min(future_times), "wake", None)
        if not queue and pending_genes and (dispatched or started_drives or ready):
            # 零时长等待/已到位车辆基因被机械消费，继续看其后继，不调用优化器。
            if any(g.gene_id in completed_gene_ids for g in first.values()):
                continue
        if not queue:
            if (tripal_execution and not final_recovery and pending_genes and not active_genes
                    and last_stalled_dispatch != dispatch_rounds):
                last_stalled_dispatch = dispatch_rounds
                sim._record("execution_recovery", "scheduler", current_time, reason="stalled_published_plan",
                            pending_gene_ids=[g.gene_id for g in pending_genes],
                            vehicle_nodes={v.ugv_id: v.node_id for v in sim.scenario.ugvs},
                            remaining_task_ids=[c.cell_id for c in remaining_all])
                sim.scheduler.last_individual = replace(sim.scheduler.last_individual, genes=(),
                                                       unassigned_task_ids=tuple(c.cell_id for c in remaining_all))
                pending_genes = []
                trigger_reasons.add("stalled_published_plan")
                continue
            if recovery_policy and not final_recovery:
                reason = recovery_policy.stalled(current_time, escape_commitments, pending_genes)
                if reason:
                    trigger_reasons.add(reason)
                    continue
                stop_reason = "recovery_failed"
                break
            stop_reason = "max_rounds" if final_recovery else "no_feasible_plan"
            break
        advance()
        events = sim.events[before_events:]
        row = {
            "round": round_index, "decision_time_min": round(sim.scheduler.decision_time_min, 4),
            "effective_dispatch_round": dispatch_rounds, "final_recovery": final_recovery,
            "covered_cells": len(sim.covered_cells), "coverage_ratio": len(sim.covered_cells) / max(1, len(sim.scenario.cells)),
            "new_cells": len(sim.covered_cells) - before_covered, "victims_found": len(sim.found_victims),
            "new_victims": sum(e["event"] == "victim_found" for e in events), "known_obstacles": len(sim.road.known_blocked),
            "mission_time_min": round(current_time, 4), "plan_types": "+".join(sorted(types)) or "in_progress",
            "plan_summary": " | ".join(summaries), "future_gene_count": len(sim.scheduler.last_individual.genes),
            "recovery_time_min": round(sum(float(e.get("recovery_minutes", 0)) for e in events if e["event"] == "uav_reposition"), 4),
            "charging_time_min": round(sum(float(e.get("charge_minutes", 0)) for e in events if e["event"] == "uav_charge"), 4),
            "ugv_travel_time_min": round(sum(float(e.get("travel_time_min", 0)) for e in events if e["event"] == "ugv_move"), 4),
        }
        sim.round_metrics.append(row)
        metrics_event_index, metrics_covered = len(sim.events), len(sim.covered_cells)
        sim._progress(f"第 {round_index} 轮完成：新增覆盖={row['new_cells']}，计划={row['plan_types']}，回收={row['recovery_time_min']:.2f} min，充电={row['charging_time_min']:.2f} min，UGV行驶={row['ugv_travel_time_min']:.2f} min")
        # 只有空中等待、没有正在行驶的 UGV、且本轮没有启动任何动作时，
        # 当前未来染色体已经无法继续执行。立即取消等待并重规划，避免每轮只消耗悬停电量。
        waiting_only = bool(active_uavs) and all(action.get("task") is None for action in active_uavs.values())
        if not dispatched and not started_drives and waiting_only and not active_ugvs:
            if recovery_policy:
                recovery_policy.log(current_time, "hover_without_dispatch")
            trigger_reasons.add("no_dispatch_progress")
            continue
    # 到达求解次数上限后仍逐窗提交计量，既定车辆目的地只在边界修复路径。
    while queue and not (energy_meter and stop_reason == "max_rounds" and round_index >= sim.config.max_rounds):
        advance()
    if len(sim.covered_cells) == len(sim.scenario.cells) and all(not u.airborne for u in sim.scenario.uavs):
        stop_reason = "all_search_tasks_completed"
    sim.events.sort(key=lambda e: float(e["time_min"]))
    result = sim._build_result(stop_reason)
    if energy_meter:
        result["final_execution_state"] = {
            "time_min": current_time, "planning_rounds": round_index, "dispatch_rounds": dispatch_rounds,
            "pending_genes": [asdict(g) for g in pending_genes],
            "active_genes": {actor: asdict(g) for actor, g in active_genes.items()},
            "recovery_commitments": [asdict(c) for c in recovery_forecasts.values()],
            "pending_replan_reasons": sorted(trigger_reasons),
        }
    result["event_statistics"] = {
        "energy_observation_count": sum(e["event"] in {"uav_energy_observation", "ugv_energy_observation"} for e in sim.events),
        "planning_call_count": len(sim.scheduler.planning_history),
        "effective_dispatch_rounds": dispatch_rounds,
        "no_stage0_plan_count": sum(not any(g["stage"] == 0 for g in individual["genes"]) for individual in sim.chromosome_history),
    }
    sim._progress(f"仿真完成：覆盖={result['coverage_ratio']:.1%}，全部人员发现={result['all_victims_found_time_min']} min，全部任务及回收={result['mission_completion_time_min']} min，最低电量={result['minimum_uav_energy_wh']:.2f} Wh")
    return result
