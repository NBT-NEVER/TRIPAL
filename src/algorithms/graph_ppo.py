# -*- coding: utf-8 -*-
"""
开发者: NBT
开发时间: 2026-11-26
文件名: graph_ppo.py
功能说明: 对动态机车任务图执行带动作掩码的PPO训练和任务选择
版本号：2.0
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from ..models import SearchCell, UAVState, UGVState
from ..planning import path_length
from ..problem_model import evaluate_individual, search_priority_weights, weighted_objective

if TYPE_CHECKING:
    from ..models import UnifiedChromosome
    from ..problem_model import PlanningInput, PlanningModel


NODE_WIDTHS = (5, 6, 5, 5)
RELATION_TYPES = (
    ("outbound", 0, 1), ("continuation", 1, 1), ("return", 1, 3),
    ("rendezvous", 0, 3), ("road", 2, 3),
)


@dataclass(frozen=True)
class Action:
    uav: UAVState
    cell: SearchCell
    ugv: UGVState
    site: str
    time_min: float
    upper_wh: float
    cost: float
    feasible: bool
    search_min: float = 0.0
    search_upper_wh: float = 0.0
    return_min: float = 0.0
    return_upper_wh: float = 0.0


@dataclass(frozen=True)
class TaskGraph:
    nodes: tuple[Tensor, ...]
    relations: dict[str, tuple[Tensor, Tensor, Tensor]]
    action_indices: Tensor
    action_features: Tensor


@dataclass(frozen=True)
class Decision:
    graph: TaskGraph
    mask: Tensor
    action_index: int
    log_probability: float
    value: float


def episode_reward(individual: UnifiedChromosome, problem: PlanningInput) -> float:
    """按部署排序计算回报。少缺一项始终优先，同缺项数比较已配置目标。"""
    metrics = evaluate_individual(individual, search_priority_weights(problem.scenario.cells))
    cost = weighted_objective(metrics, problem.objectives)
    return -len(individual.unassigned_task_ids) - .5 * cost / (8 + abs(cost))


class GraphPolicy(nn.Module):
    """按边类型聚合双向消息，用同一节点表示给多个可行动作打分。"""

    def __init__(self, width: int = 24) -> None:
        super().__init__()
        self.embedding = nn.ModuleList(nn.Linear(dim, width) for dim in NODE_WIDTHS)
        self.messages = nn.ModuleDict({
            f"{name}_{direction}": nn.Linear(width + 3, width)
            for name, _, _ in RELATION_TYPES
            for direction in ("forward", "reverse")
        })
        self.update = nn.ModuleList(nn.Linear(width * 2, width) for _ in NODE_WIDTHS)
        self.actor = nn.Sequential(nn.Linear(width * 4 + 3, width), nn.Tanh(), nn.Linear(width, 1))
        self.critic = nn.Sequential(nn.Linear(width * 4, width), nn.Tanh(), nn.Linear(width, 1))
        # 未加载检查点时，以候选的增量代价作为初始策略。
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

    def forward(self, graph: TaskGraph, mask: Tensor) -> tuple[Categorical, Tensor]:
        """功能：编码当前图并屏蔽所有不允许的动作。
        参数：图张量和至少含一个可行位置的布尔掩码。
        返回：动作分布与状态价值。
        调用位置：逐项分配、PPO采样和优化。
        """
        hidden = [layer(data).tanh() for layer, data in zip(self.embedding, graph.nodes)]
        for _ in range(2):
            messages = [torch.zeros_like(value) for value in hidden]
            for name, source, target in RELATION_TYPES:
                if name not in graph.relations:
                    continue
                src, dst, edge = graph.relations[name]
                for direction, a, b, i, j in (
                    ("forward", source, target, src, dst), ("reverse", target, source, dst, src),
                ):
                    layer = self.messages[f"{name}_{direction}"]
                    signal = layer(torch.cat((hidden[a][i], edge), dim=1)).tanh()
                    counts = signal.new_zeros(len(hidden[b])).index_add_(0, j, torch.ones_like(j, dtype=signal.dtype))
                    counts.clamp_(min=1)
                    messages[b] = messages[b].index_add(0, j, signal / counts[j, None])
            hidden = [layer(torch.cat((node, msg), dim=1)).tanh()
                      for layer, node, msg in zip(self.update, hidden, messages)]
        action_nodes = [node[graph.action_indices[:, index]] for index, node in enumerate(hidden)]
        scores = self.actor(torch.cat((*action_nodes, graph.action_features), dim=1)).squeeze(1)
        scores = scores - graph.action_features[:, 0]
        value = self.critic(torch.cat([node.mean(dim=0) for node in hidden])).squeeze(0)
        return Categorical(logits=scores.masked_fill(~mask, -torch.inf)), value


class GraphPPOAllocator:
    """以近邻任务窗口构图，按选中任务、平台占用和网络预算更新掩码。"""

    name = "heterogeneous_graph_ppo"

    def __init__(self, seed: int, checkpoint: Path | None = None, *, device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.policy = GraphPolicy().to(self.device)
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.decisions: list[Decision] | None = None
        self.loaded = checkpoint is not None and checkpoint.is_file()
        self.decision_count = 0
        if self.loaded:
            self.policy.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))

    @staticmethod
    def _graph(planner: PlanningModel, actions: list[Action], device: str | torch.device = "cpu") -> TaskGraph:
        """功能：建立四类去重节点和路径、接续、会合与道路关系。
        参数：建模服务、当前候选动作和图张量设备。
        返回：包含节点、关系、动作索引和归一化特征的图。
        调用位置：choose。
        """
        aircraft = {a.uav.uav_id: a.uav for a in actions}
        cells = {a.cell.cell_id: a.cell for a in actions}
        vehicles = {a.ugv.ugv_id: a.ugv for a in actions}
        sites = dict.fromkeys(a.site for a in actions)
        for cell in cells.values():
            nearby = sorted(planner.road.nodes, key=lambda n: planner.road.nodes[n].distance_to(cell.center))
            sites.update(dict.fromkeys(nearby[:planner.config.allocation_candidate_node_limit]))
        tables = (aircraft, cells, vehicles, sites)
        ids = [{key: index for index, key in enumerate(table)} for table in tables]
        refs = [planner._mission_path(cell) for cell in cells.values()]
        locked_targets = getattr(planner, "locked_ugv_targets", {})
        now = min(u.available_time_min for u in aircraft.values())
        speed = planner.config.uav_speed_kmh

        def relative(time: float) -> float:
            return (time - now) / 60

        road_edges = defaultdict(list)
        busy = defaultdict(list)
        for v in vehicles.values():
            for site in sites:
                route = planner.road.shortest_path(v.node_id, site)
                lock = locked_targets.get(v.ugv_id)
                if not route or lock is not None and site != lock and site != v.node_id:
                    continue
                arrival = planner._ugv_arrival_time(v, site, route)
                service = max(arrival, v.available_time_min)
                distance = planner.road.route_length(route)
                road_edges[site].append((ids[2][v.ugv_id], (relative(arrival), distance / 10, relative(service))))
                busy[site].append(relative(service))

        nodes = (
            [[u.position.x/10, u.position.y/10, u.battery_wh/400, relative(u.available_time_min), float(u.airborne)]
             for u in aircraft.values()],
            [[c.center.x/10, c.center.y/10, c.priority, float(c.is_coverage), float(c.is_road_inspection),
              path_length(path)/speed + c.check_delay_min/60] for c, path in zip(cells.values(), refs)],
            [[planner.road.nodes[v.node_id].x/10, planner.road.nodes[v.node_id].y/10, relative(v.available_time_min),
              relative(v.node_arrival_time_min), float(v.ugv_id in locked_targets)] for v in vehicles.values()],
            [[planner.road.nodes[n].x/10, planner.road.nodes[n].y/10, len(road_edges[n])/len(vehicles),
              min(busy[n], default=0), float(n in {v.node_id for v in vehicles.values()})] for n in sites],
        )
        edges = defaultdict(dict)
        action_indices, action_features = [], []
        minimum_cost = min(a.cost for a in actions if a.feasible)
        for a in actions:
            indices = (ids[0][a.uav.uav_id], ids[1][a.cell.cell_id], ids[2][a.ugv.ugv_id], ids[3][a.site])
            action_indices.append(indices)
            features = (a.time_min/60, a.upper_wh/400, float(a.feasible))
            action_features.append((a.cost - minimum_cost, *features[:2]))
            u, t, _, m = indices
            for name, src, dst, data in (
                    ("outbound", u, t, (a.search_min / 60, a.search_upper_wh / 400, features[2])),
                    ("return", t, m, (a.return_min / 60, a.return_upper_wh / 400, features[2])),
                    ("rendezvous", u, m, features)):
                prior = edges[name].get((src, dst))
                if prior is None or (not data[2], data[0]) < (not prior[2], prior[0]):
                    edges[name][src, dst] = data
        for site, links in road_edges.items():
            for vehicle_index, features in links:
                edges["road"][vehicle_index, ids[3][site]] = features
        for i, first in enumerate(refs):
            if not first:
                continue
            successors = sorted((first[-1].distance_to(second[0]), j)
                                for j, second in enumerate(refs) if second and i != j)[:3]
            for _, j in successors:
                try:
                    route = planner.air.plan(first[-1], refs[j][0])
                except (ValueError, RuntimeError) as error:
                    if "禁飞区" not in str(error):
                        raise
                    continue
                km = path_length(route)
                upper = planner.energy.estimate_path(route, 0, model_id=next(iter(aircraft))).upper_wh
                edges["continuation"][i, j] = (km/speed, upper/400, 1)
        relations = {}
        for name, links in edges.items():
            src, dst = zip(*links)
            relations[name] = (torch.tensor(src, device=device), torch.tensor(dst, device=device),
                               torch.tensor(list(links.values()), dtype=torch.float32, device=device))
        return TaskGraph(tuple(torch.tensor(n, dtype=torch.float32, device=device) for n in nodes), relations,
                         torch.tensor(action_indices, device=device),
                         torch.tensor(action_features, dtype=torch.float32, device=device))

    def choose(self, planner: PlanningModel, actions: list[Action]) -> int:
        """功能：逐项选择UAV及其下一项任务并更新占用掩码。
        参数：当前计划服务和已计算可行性的候选。
        返回：本步选中的可行动作下标。
        调用位置：初始任务序列构造。
        """
        mask = torch.tensor([a.feasible for a in actions], dtype=torch.bool, device=self.device)
        graph = self._graph(planner, actions, self.device)
        with torch.no_grad():
            distribution, value = self.policy(graph, mask)
            if self.decisions is None:
                index = int(distribution.logits.argmax())
            else:
                action = torch.multinomial(distribution.probs, 1, generator=self.generator).squeeze(0)
                index = int(action)
                log_probability, state_value = torch.stack((distribution.log_prob(action), value)).tolist()
                self.decisions.append(Decision(graph, mask, index, log_probability, state_value))
        self.decision_count += 1
        return index

    def update(self, episodes: list[tuple[list[Decision], UnifiedChromosome, PlanningInput]],
               optimizer: torch.optim.Optimizer, epochs: int = 3) -> float:
        """功能：从多步构造回合计算折扣回报并按PPO裁剪目标训练。
        参数：按旧策略采样的轨迹、产出的完整计划和对应规划输入。
        返回：末次更新的损失值。
        调用位置：离线训练入口。
        """
        return self.update_rewards([(decisions, episode_reward(individual, problem))
                                    for decisions, individual, problem in episodes if decisions], optimizer, epochs)

    def update_rewards(self, episodes: list[tuple[list[Decision], float]],
                       optimizer: torch.optim.Optimizer, epochs: int = 3) -> float:
        """以已结算回报和图动作更新参数，不保留每回合的场景模型。"""
        samples = [(decision, outcome) for decisions, outcome in episodes for decision in decisions]
        if not samples:
            raise ValueError("PPO训练没有可行动作")
        returns = torch.tensor([score for _, score in samples], dtype=torch.float32, device=self.device)
        old_values = returns.new_tensor([item.value for item, _ in samples])
        old_log_probs = returns.new_tensor([item.log_probability for item, _ in samples])
        actions = torch.tensor([item.action_index for item, _ in samples], device=self.device)
        advantages = returns - old_values
        advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp(min=.01) if len(samples) > 1 else advantages
        loss = returns.new_zeros(())
        for _ in range(epochs):
            order = torch.randperm(len(samples), generator=self.generator, device=self.device)
            indices = order.tolist()
            for start in range(0, len(samples), 32):
                batch = order[start:start + 32]
                log_probs, values, entropies = [], [], []
                for index in indices[start:start + 32]:
                    decision = samples[index][0]
                    distribution, value = self.policy(decision.graph, decision.mask)
                    log_probs.append(distribution.log_prob(actions[index]))
                    values.append(value)
                    entropies.append(distribution.entropy())
                ratio = (torch.stack(log_probs) - old_log_probs[batch]).exp()
                advantage = advantages[batch]
                actor = -torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage).mean()
                critic = (torch.stack(values) - returns[batch]).square().mean()
                loss = actor + .5 * critic - .01 * torch.stack(entropies).mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
                optimizer.step()
        return float(loss.detach())
