# -*- coding: utf-8 -*-
"""
开发者: NBT
开发时间: 2026-11-26
文件名: hierarchical.py
功能说明: 用异构图策略构造初始染色体并用前瞻遗憾ALNS修复滚动窗口
版本号：2.0
"""

from __future__ import annotations

from collections import defaultdict
from copy import copy
from dataclasses import replace
from pathlib import Path
from random import Random
from time import perf_counter

from config import SimulationConfig
from ..models import UnifiedChromosome
from ..problem_model import PlanningInput, SCOUT_KIND, SCOUT_PREFIX, evaluate_individual, route_scout_cell, weighted_objective
from .graph_ppo import Action, GraphPPOAllocator
from .rendezvous import Option, RendezvousPlanner, Schedule, SEARCH_ACTIONS, Sortie
from .rolling_policy import DESTROY, REPAIR, RollingPolicy


class HierarchicalPlanningAlgorithm:
    """统一求解接口。初始分配、会合时序和滚动优化共用轨迹可行性检查。"""

    name = "graph_ppo_rolling_alns"

    def __init__(self, config: SimulationConfig, *, policy_device: str = "cpu") -> None:
        self.config = config
        self.policy = GraphPPOAllocator(config.random_seed, Path(config.graph_policy_checkpoint)
                                        if config.graph_policy_checkpoint else None, device=policy_device)
        self.rolling_policy = RollingPolicy(
            config.random_seed + 17,
            config.rolling_policy_checkpoint,
            stage=config.rolling_policy_stage,
            device=policy_device,
        )
        self.weights = dict.fromkeys(DESTROY, 1.0)
        self.flight_cache = {}
        self.air = None
        self.alns_history = []
        self.repair_statistics = {}

    def _operator_rows(self, pairs: list[tuple[str, str]], planner: RendezvousPlanner,
                       rank: tuple[int, float], window: set[str]) -> list[tuple[float, ...]]:
        return [(*(float(destroy == key) for key in DESTROY),
                 *(float(repair == key) for key in REPAIR),
                 len(window) / max(1, self.config.rolling_window_tasks),
                 rank[0] / max(1, len(planner.cells)),
                (planner.deadline - perf_counter()) / self.config.rolling_time_limit_s)
                for destroy, repair in pairs]

    @staticmethod
    def _assigned(state: Schedule) -> set[str]:
        return {task for sortie in state.sorties for task in sortie.task_ids}

    def _rank(self, planner: RendezvousPlanner, state: Schedule) -> tuple[int, float]:
        """功能：在安排任务数相同的条件下比较时间、能耗、等待和方案变更。
        参数：本轮会合规划器与已通过航程校验的推演状态。
        返回：先比较缺失任务数，再比较代价的排序键。
        调用位置：图动作赋分、遗憾修复与ALNS接受准则。
        """
        individual = UnifiedChromosome(state.genes)
        metrics = evaluate_individual(individual, planner.search_weights)
        cost = weighted_objective(metrics, planner.problem.objectives)
        missing = planner.cells.keys() - self._assigned(state)
        return sum(not key.startswith(SCOUT_PREFIX) for key in missing), cost

    def _recover_aircraft(self, planner: RendezvousPlanner, state: Schedule) -> Schedule:
        # 已承诺的车辆驻点必须至少保留到空中飞机完成回收。
        for uav in sorted(state.uavs.values(), key=lambda u: (
                u.uav_id not in planner.forced, u.battery_wh, u.uav_id)):
            if not uav.airborne:
                continue
            request = Sortie(uav.uav_id, ())
            options = planner.options(state, request, support=False) or planner.options(state, request)
            if not options:
                options = planner.options(state, request, support=False, emergency=True)
            if options:
                state = min(options, key=lambda item: (item.elapsed_min, item.upper_wh)).state
            if uav.uav_id in planner.forced and state.uavs[uav.uav_id].airborne:
                planner.unavailable.add(uav.uav_id)
        return state

    def _initial(self, planner: RendezvousPlanner, root: Schedule) -> Schedule:
        state = root
        pending = set(planner.cells)
        prior_state = root
        tail = None
        def action_for(option: Option, origin: Schedule, task: str) -> Action:
            added = option.state.genes[len(origin.genes):]
            search = next(gene for gene in added if gene.action in SEARCH_ACTIONS and gene.task_id == task)
            recovery = added[-1]
            return Action(origin.uavs[option.sortie.uav_id], planner.cells[task],
                          origin.ugvs[option.sortie.ugv_id], option.sortie.node,
                          option.elapsed_min, option.upper_wh, self._rank(planner, option.state)[1], True,
                          search.end_time_min - search.start_time_min, search.energy_upper_wh,
                          recovery.end_time_min - recovery.start_time_min, recovery.energy_upper_wh)

        while pending:
            actions, options = [], []
            for uav in state.uavs.values():
                if uav.uav_id in planner.unavailable:
                    continue
                deferred = sorted(pending, key=lambda key: (
                    uav.position.distance_to(planner.cells[key].center), -planner.cells[key].priority, key))
                quota = max(2, self.config.allocation_candidate_task_limit // len(state.uavs))
                for start in range(0, len(deferred), quota):
                    had_feasible = False
                    for task in deferred[start:start + quota]:
                        cell = planner.cells[task]
                        request = Sortie(uav.uav_id, (task,))
                        candidates = planner.options(state, request, support=False)
                        if tail and tail.uav_id == uav.uav_id and len(tail.task_ids) < self.config.future_tasks_per_sortie:
                            extended = planner.option_at(prior_state, replace(tail, task_ids=tail.task_ids + (task,)))
                            if extended:
                                candidates.append(extended)
                        if not candidates:
                            candidates = planner.options(state, request, node_limit=3)
                        if candidates:
                            option = min(candidates, key=lambda item: (
                                self._rank(planner, item.state), item.elapsed_min, item.mean_wh))
                            origin = prior_state if len(option.sortie.task_ids) > 1 else state
                            options.append(option)
                            actions.append(action_for(option, origin, task))
                            had_feasible = True
                        else:
                            vehicle = next(iter(state.ugvs.values()))
                            actions.append(Action(uav, cell, vehicle, vehicle.node_id, 0, 0, 0, False))
                            options.append(None)
                    if had_feasible:
                        break
            if not any(item is not None for item in options):
                for task in sorted(pending):
                    for uav in state.uavs.values():
                        if uav.uav_id in planner.unavailable:
                            continue
                        request = Sortie(uav.uav_id, (task,))
                        candidates = planner.options(state, request)
                        if candidates:
                            option = min(candidates, key=lambda item: self._rank(planner, item.state))
                            options.append(option)
                            actions.append(action_for(option, state, task))
                    if any(item is not None for item in options):
                        break
                else:
                    break
            choice = self.policy.choose(planner.model, actions)
            option = options[choice]
            pending.remove(actions[choice].cell.cell_id)
            if len(option.sortie.task_ids) == 1:
                prior_state = state
            state, tail = option.state, option.sortie
        return state

    @staticmethod
    def _previous(problem: PlanningInput, pending: set[str]) -> list[Sortie]:
        by_uav = defaultdict(list)
        groups = []
        for gene in problem.individual.genes:
            if gene.committed:
                continue
            if gene.action in SEARCH_ACTIONS and gene.task_type != SCOUT_KIND and gene.task_id in pending:
                by_uav[gene.uav_id].append(gene)
            if gene.action == "recover" and by_uav[gene.uav_id]:
                genes = by_uav.pop(gene.uav_id)
                groups.append(Sortie(gene.uav_id, tuple(g.task_id for g in genes), gene.ugv_id, gene.target_node))
        for actor, genes in by_uav.items():
            groups.extend(Sortie(actor, (g.task_id,), g.ugv_id, g.target_node) for g in genes)
        return groups

    def _replay(self, planner: RendezvousPlanner, root: Schedule, requests: list[Sortie]) -> Schedule:
        state = root
        for request in requests:
            if not request.task_ids or request.uav_id in planner.unavailable or perf_counter() >= planner.deadline:
                continue
            option = planner.option_at(state, request)
            if option is None:
                options = planner.options(state, request)
                if options:
                    option = min(options, key=lambda item: (self._rank(planner, item.state), item.elapsed_min))
            if option:
                state = option.state
        return state

    def _lookahead_cost(self, planner: RendezvousPlanner, option: Option, task: str) -> float | None:
        """在第一项占用接口后的时间表上，复核同车服务的第二项任务。"""
        costs = []
        for uav in option.state.uavs.values():
            if uav.uav_id == option.sortie.uav_id or uav.uav_id in planner.unavailable:
                continue
            request = Sortie(uav.uav_id, (task,))
            for follow in planner.options(option.state, request, only_vehicle=option.sortie.ugv_id):
                # 只有第二架飞机也实际依赖这个充电接口，才计共享服务前瞻。
                added = follow.state.genes[len(option.state.genes):]
                if any(g.action == "charge" and g.ugv_id == option.sortie.ugv_id for g in added):
                    costs.append(self._rank(planner, follow.state)[1])
        return min(costs, default=None)

    def _insertions(self, planner: RendezvousPlanner, root: Schedule, state: Schedule,
                    task: str, window: set[str]) -> list[Option]:
        if self.rolling_policy.enabled("insertion"):
            return self._ranked_insertions(planner, root, state, task, window)
        candidates = planner.task_options(state, task)
        requests = list(state.sorties[len(root.sorties):])
        prefix = root
        for index, request in enumerate(requests):
            if perf_counter() >= planner.deadline:
                break
            if set(request.task_ids) <= window:
                for position in range(len(request.task_ids) + 1):
                    if len(request.task_ids) >= self.config.future_tasks_per_sortie:
                        break
                    sequence = request.task_ids[:position] + (task,) + request.task_ids[position:]
                    for option in planner.options(prefix, replace(request, task_ids=sequence)):
                        rebuilt = self._replay(planner, option.state, requests[index + 1:])
                        if self._assigned(rebuilt) == self._assigned(state) | {task}:
                            candidates.append(replace(option, state=rebuilt))
                # 插入独立航次也允许改变该车与其他飞机的服务先后。
                for option in planner.task_options(prefix, task):
                    if perf_counter() >= planner.deadline:
                        break
                    rebuilt = self._replay(planner, option.state, requests[index:])
                    if self._assigned(rebuilt) == self._assigned(state) | {task}:
                        candidates.append(replace(option, state=rebuilt))
            option = planner.option_at(prefix, request)
            if option is None:
                break
            prefix = option.state
        return sorted(candidates, key=lambda option: (self._rank(planner, option.state), option.elapsed_min))

    def _ranked_insertions(self, planner: RendezvousPlanner, root: Schedule, state: Schedule,
                           task: str, window: set[str]) -> list[Option]:
        """先给位置打分，再推演少数候选及受影响的航次。"""
        prior = list(state.sorties[len(root.sorties):])
        candidates, rows = [], []
        cell = planner.cells[task]

        def add(index: int, sequence: Sortie, joined: bool) -> None:
            aircraft = (state if index == len(prior) else root).uavs[sequence.uav_id]
            position = sequence.task_ids.index(task)
            before = (planner.cells[sequence.task_ids[position - 1]].center if position else aircraft.position)
            after = (planner.cells[sequence.task_ids[position + 1]].center
                     if position + 1 < len(sequence.task_ids) else None)
            detour = before.distance_to(cell.center)
            if after:
                detour += cell.center.distance_to(after) - before.distance_to(after)
            candidates.append((index, sequence, joined))
            rows.append((index / max(1, len(prior)), position / self.config.future_tasks_per_sortie,
                         detour / 30, len(sequence.task_ids) / self.config.future_tasks_per_sortie,
                         aircraft.battery_wh / self.config.uav_capacity_wh(aircraft.uav_id),
                         cell.priority, float(joined), float(aircraft.airborne),
                         len(window) / self.config.rolling_window_tasks))

        available = sorted(set(root.uavs) - planner.unavailable)
        for index, request in enumerate(prior):
            if not set(request.task_ids) <= window:
                continue
            for actor in available:
                add(index, Sortie(actor, (task,)), False)
            if len(request.task_ids) < self.config.future_tasks_per_sortie:
                for position in range(len(request.task_ids) + 1):
                    sequence = request.task_ids[:position] + (task,) + request.task_ids[position:]
                    add(index, replace(request, task_ids=sequence), True)
        for actor in available:
            add(len(prior), Sortie(actor, (task,)), False)
        if not rows:
            return []

        planner.insertion_candidates += len(rows)
        shortlist = self.rolling_policy.order("insertion", rows, self.config.insertion_top_k)
        options, prefixes = [], {0: root, len(prior): state}
        assigned = self._assigned(state) | {task}
        remaining = [index for index in range(len(candidates)) if index not in shortlist]
        for batch in (shortlist, remaining):
            for choice in batch:
                if perf_counter() >= planner.deadline:
                    break
                index, request, joined = candidates[choice]
                if index not in prefixes:
                    prefixes[index] = self._replay(planner, root, prior[:index])
                prefix = prefixes[index]
                planner.insertion_exact += 1
                trials = planner.options(prefix, request, support=False)
                if not trials:
                    trials = planner.options(prefix, request, node_limit=3)
                for option in trials:
                    rebuilt = self._replay(planner, option.state, prior[index + int(joined):])
                    if self._assigned(rebuilt) == assigned:
                        options.append(replace(option, state=rebuilt))
            if options:
                break
        return sorted(options, key=lambda option: (self._rank(planner, option.state), option.elapsed_min))

    def _repair(self, planner: RendezvousPlanner, root: Schedule, state: Schedule,
                window: set[str], operator: str = "lookahead_regret") -> Schedule:
        while (pending := sorted(window - self._assigned(state))) and perf_counter() < planner.deadline:
            choices = []
            base_cost = self._rank(planner, state)[1]
            if operator == "priority":
                pending.sort(key=lambda task: (-planner.cells[task].priority, task))
            for task in pending:
                trials = []
                for option in self._insertions(planner, root, state, task, window):
                    if perf_counter() >= planner.deadline and trials:
                        break
                    score = self._rank(planner, option.state)[1] - base_cost
                    two = []
                    if operator == "lookahead_regret" and any(
                           g.action == "charge" and g.uav_id == option.sortie.uav_id and g.ugv_id == option.sortie.ugv_id
                           for g in option.state.genes[len(root.genes):]):
                        for other in pending:
                            if other == task or perf_counter() >= planner.deadline:
                                continue
                            value = self._lookahead_cost(planner, option, other)
                            planner.lookahead_checks += 1
                            if value is not None:
                                two.append(value - base_cost)
                    trials.append((-2, min(two), option) if two else (-1, score, option))
                if trials:
                    trials.sort(key=lambda trial: trial[:2])
                    best = trials[0]
                    same_count = [trial[1] for trial in trials if trial[0] == best[0]]
                    regret = same_count[1] - same_count[0] if len(same_count) > 1 else float("inf")
                    if operator == "priority":
                        choices.append((False, 0.0, best[0], best[1], task, best[2]))
                        break
                    use_regret = operator in {"regret", "lookahead_regret"}
                    choices.append((use_regret and len(same_count) != 1,
                                    -regret if use_regret else 0.0, best[0], best[1], task, best[2]))
                if perf_counter() >= planner.deadline:
                    break
            if not choices:
                break
            state = min(choices, key=lambda choice: choice[:5])[5].state
        return state

    def _complete(self, planner: RendezvousPlanner, state: Schedule, tasks: set[str]) -> Schedule:
        for task in sorted(tasks - self._assigned(state), key=lambda key: (
                min(u.position.distance_to(planner.cells[key].center) for u in state.uavs.values()), key)):
            if perf_counter() >= planner.deadline:
                break
            options = planner.task_options(state, task)
            if options:
                state = min(options, key=lambda item: (self._rank(planner, item.state), item.elapsed_min)).state
        return state

    def _scout_route(self, planner: RendezvousPlanner, root: Schedule, best: Schedule) -> Schedule:
        """比较保留方案和在出发前加入侦察航次的方案，仅使用公开路网。"""
        if not self.config.optional_route_scouting or perf_counter() >= planner.deadline:
            return best
        locked = dict(planner.problem.locked_ugv_targets)
        busy = planner.problem.unavailable_uav_ids
        known = planner.road.known_blocked | planner.road.known_clear
        for drive in sorted((g for g in best.genes if g.action == "drive" and not g.committed),
                            key=lambda gene: gene.start_time_min):
            vehicle = root.ugvs[drive.ugv_id]
            if vehicle.ugv_id in locked or drive.start_time_min > root.drive_ready[vehicle.ugv_id] + .01:
                continue
            route = planner.road.shortest_path(vehicle.node_id, drive.target_node)
            for index, (first, last) in enumerate(zip(route, route[1:])):
                if index >= self.config.allocation_candidate_node_limit or perf_counter() >= planner.deadline:
                    break
                edge = tuple(sorted((first, last)))
                if edge in known:
                    continue
                hypothetical = copy(planner.road)
                hypothetical.known_blocked = set(planner.road.known_blocked)
                hypothetical._path_cache = dict(planner.road._path_cache)
                hypothetical.discover_blocked(edge)
                detour = hypothetical.shortest_path(vehicle.node_id, route[-1])
                late = hypothetical.shortest_path(first, route[-1])
                if not detour or not late:
                    continue
                gain = (hypothetical.route_cost(route[:index + 1]) + hypothetical.route_cost(late)
                        - hypothetical.route_cost(detour)) * 60 / self.config.ugv_speed_kmh
                if gain <= 0:
                    continue
                cell = route_scout_cell(planner.road, edge)
                planner.cells[cell.cell_id] = cell
                planner.missions[cell.cell_id] = planner.model._mission_path(cell)
                try:
                    for aircraft in root.uavs.values():
                        if aircraft.uav_id in busy or aircraft.airborne or aircraft.landed_on_ugv_id != vehicle.ugv_id:
                            continue
                        request = Sortie(aircraft.uav_id, (cell.cell_id,))
                        options = planner.options(root, request, support=False, only_vehicle=vehicle.ugv_id)
                        for candidate in options:
                            # 地图生成同类场景的先验阻断率为约12%。只有期望节时覆盖侦察开销才出动。
                            if candidate.state.uavs[aircraft.uav_id].available_time_min > drive.start_time_min + .12 * gain:
                                continue
                            rebuilt = self._replay(planner, candidate.state, list(best.sorties[len(root.sorties):]))
                            if self._assigned(rebuilt) - {cell.cell_id} != self._assigned(best):
                                continue
                            if self._rank(planner, rebuilt)[1] - self._rank(planner, best)[1] <= .12 * gain / 60:
                                return rebuilt
                finally:
                    planner.cells.pop(cell.cell_id)
                    planner.missions.pop(cell.cell_id)
        return best

    def _destroy(self, planner: RendezvousPlanner, state: Schedule, window: set[str],
                 operator: str, rng: Random) -> set[str]:
        genes = {g.task_id: g for g in state.genes if g.action in SEARCH_ACTIONS and g.task_id in window and not g.committed}
        tasks = sorted(genes)
        count = max(1, round(len(tasks) * self.config.alns_destroy_fraction))
        if operator == "random" or not tasks:
            return set(rng.sample(tasks, min(count, len(tasks))))
        if operator == "cost":
            waits = defaultdict(float)
            for gene in state.genes:
                if gene.action == "charge_wait":
                    waits[gene.uav_id, gene.ugv_id] += gene.end_time_min - gene.start_time_min
            return set(sorted(tasks, key=lambda task: (
                -(genes[task].end_time_min - genes[task].start_time_min + genes[task].energy_mean_wh/10
                  + waits[genes[task].uav_id, genes[task].ugv_id]), task))[:count])
        if operator == "critical_uav":
            last_actor = max(genes.values(), key=lambda gene: gene.end_time_min).uav_id
            return set(sorted(tasks, key=lambda task: (genes[task].uav_id != last_actor,
                                                        -genes[task].end_time_min, task))[:count])
        if operator == "shared_charger":
            occupancy = defaultdict(float)
            for gene in state.genes:
                if gene.action in {"charge", "charge_wait"}:
                    occupancy[gene.ugv_id] += gene.end_time_min - gene.start_time_min
            return set(sorted(tasks, key=lambda task: (-occupancy[genes[task].ugv_id],
                                                        -genes[task].end_time_min, task))[:count])
        anchor = genes[rng.choice(tasks)]
        center = planner.cells[anchor.task_id].center
        return set(sorted(tasks, key=lambda task: (
            genes[task].ugv_id != anchor.ugv_id,
            genes[task].target_node != anchor.target_node,
            planner.cells[task].center.distance_to(center), task))[:count])

    def _rolling(self, planner: RendezvousPlanner, root: Schedule, started: float) -> Schedule:
        limit = self.config.rolling_time_limit_s
        window_start = len(self.rolling_policy.samples)
        previous = self._previous(planner.problem, set(planner.cells))
        unplanned = set(planner.cells) - {task for sortie in previous for task in sortie.task_ids}
        for uav in sorted(root.uavs.values(), key=lambda u: (u.battery_wh, u.uav_id)):
            if not uav.airborne or uav.uav_id in planner.forced:
                continue
            request = next((sortie for sortie in previous if sortie.uav_id == uav.uav_id), None)
            if request:
                option = planner.option_at(root, request)
                if option:
                    root = option.state
                    previous.remove(request)
            elif uav.uav_id not in planner.problem.unavailable_uav_ids:
                nearby = sorted(unplanned, key=lambda task: (
                    uav.position.distance_to(planner.cells[task].center), task))
                for task in nearby[:self.config.allocation_candidate_task_limit]:
                    if perf_counter() >= started + limit * .55:
                        break
                    options = planner.options(root, Sortie(uav.uav_id, (task,)), support=False)
                    if options:
                        root = min(options, key=lambda item: (
                            self._rank(planner, item.state), item.elapsed_min)).state
                        unplanned.remove(task)
                        break
        root = self._recover_aircraft(planner, root)
        planner.deadline = started + limit * .55
        observed = self._replay(planner, root, previous)
        prior_order = list(dict.fromkeys(task for sortie in previous for task in sortie.task_ids))
        missing = set(planner.cells) - self._assigned(observed)
        urgent = sorted(missing, key=lambda key: (-planner.cells[key].priority, key))
        window = set((urgent + [task for task in prior_order if task not in missing])[:self.config.rolling_window_tasks])
        planner.deadline = started + limit * .75
        best = current = self._complete(planner, observed, set(planner.cells))
        observed_rank, initial_rank = self._rank(planner, observed), self._rank(planner, current)
        self.rolling_policy.update(window_start, observed_rank[0] - initial_rank[0] -
                                   .5 * (initial_rank[1] - observed_rank[1]) /
                                   (1 + abs(initial_rank[1] - observed_rank[1])),
                                   exclude=("replan",))
        planner.deadline = started + limit * .9
        rng = Random(self.config.random_seed + planner.problem.round_index)
        for iteration in range(self.config.rolling_alns_iterations):
            if not window or perf_counter() >= planner.deadline:
                break
            baseline_rank = self._rank(planner, current)
            sample_start = len(self.rolling_policy.samples)
            if self.rolling_policy.enabled("operator"):
                pairs = [(destroy, repair) for destroy in DESTROY for repair in REPAIR]
                rows = self._operator_rows(pairs, planner, baseline_rank, window)
                operator, repair = pairs[self.rolling_policy.order("operator", rows)[0]]
            else:
                operator = rng.choices(tuple(self.weights), tuple(self.weights.values()))[0]
                repair = REPAIR[iteration % len(REPAIR)]
            removed = self._destroy(planner, current, window, operator, rng)
            requests = [replace(s, task_ids=tuple(task for task in s.task_ids if task not in removed))
                        for s in current.sorties[len(root.sorties):]]
            partial = self._replay(planner, root, requests)
            candidate = self._repair(planner, root, partial, window, repair)
            rank = self._rank(planner, candidate)
            outside = lambda state: [(g.task_id, g.uav_id, g.ugv_id, g.target_node) for g in state.genes
                                     if g.action in SEARCH_ACTIONS and g.task_id not in window and not g.committed]
            valid = outside(current) == outside(candidate)
            improved = valid and rank < self._rank(planner, current)
            best_improved = valid and rank < self._rank(planner, best)
            if improved:
                current = candidate
            if best_improved:
                best = candidate
            reward = 6 if best_improved else 3 if improved else 1 if valid else 0
            self.weights[operator] = .8 * self.weights[operator] + .2 * max(.1, reward)
            policy_reward = (-2.0 if not valid else
                             baseline_rank[0] - rank[0] + .5 * (baseline_rank[1] - rank[1]) /
                             (1 + abs(baseline_rank[1] - rank[1])))
            policy_updates = self.rolling_policy.update(sample_start, policy_reward)
            self.alns_history.append({"iteration": iteration + 1, "operator": operator, "repair": repair,
                                      "removed": sorted(removed), "policy_reward": policy_reward,
                                      "feasible": valid, "unassigned": rank[0], "cost": rank[1],
                                      "improved": improved, "weight": self.weights[operator],
                                      "rl_policy_updates": policy_updates})
        self.repair_statistics.update(reused=len(self._assigned(observed)), infeasible=len(missing),
                                      window_tasks=len(window), rolling_policy_counts=dict(self.rolling_policy.counts),
                                      rolling_policy_updates=dict(self.rolling_policy.updates),
                                      insertion_candidates=planner.insertion_candidates,
                                      insertion_exact=planner.insertion_exact)
        planner.deadline = started + limit
        # 可选侦察仍经原约束复算，试探过程不计入会合与补能训练样本。
        planner.rolling_policy = None
        result = self._scout_route(planner, root, best)
        self.repair_statistics["scout_planned"] = sum(
            gene.action == "assist" and gene.task_type == SCOUT_KIND and not gene.committed
            for gene in result.genes)
        return result

    def solve(self, problem: PlanningInput) -> UnifiedChromosome:
        """功能：读取当前快照，输出时序已核算的初始或滚动完整个体。
        参数：上一轮染色体、场景观测、机车投影、能耗服务及目标。
        返回：保留冻结基因并列出所有尚无可行安排的任务。
        调用位置：ThreeLayerScheduler.plan_round及离线PPO采样。
        """
        started = perf_counter()
        planner = RendezvousPlanner(problem)
        if problem.phase != "initial":
            planner.rolling_policy = self.rolling_policy
        if self.air is not planner.air or len(self.flight_cache) > 30000:
            self.flight_cache.clear()
            self.air = planner.air
        planner.flight_cache = self.flight_cache
        self.alns_history = []
        self.repair_statistics = {}
        root = planner.root()
        if problem.phase == "initial":
            root = self._recover_aircraft(planner, root)
        before = self.policy.decision_count
        state = self._initial(planner, root) if problem.phase == "initial" else self._rolling(planner, root, started)
        self.repair_statistics.update(options=planner.expanded_options, lookahead_checks=planner.lookahead_checks,
                                      graph_decisions=self.policy.decision_count-before, trained_policy=self.policy.loaded,
                                      planning_wall_s=perf_counter() - started)
        return planner.individual(state, self.name)
