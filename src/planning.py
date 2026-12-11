# _*_coding:UTF-8_*_
"""
开发者: NBT
开发时间: 2026-11-10
文件名: planning.py
功能说明: 实现道路双向增量搜索、禁飞区绕行和高置信能量评估
版本号：2.0
"""

from __future__ import annotations

from collections import defaultdict
import csv
import heapq
import json
import math
from math import ceil, hypot, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np

from config import SimulationConfig
from .models import EnergyEstimate, FlightPlan, NoFlyZone, Point, RoadEdge
from .energy_prediction_adapter import EnergyPredictionAdapter


def path_length(points: tuple[Point, ...] | list[Point]) -> float:
    """功能：计算折线路径的总长度。
    参数：points 为依次连接的坐标点。
    返回：路径长度，单位 km。
    调用位置：航迹能耗、时间和结果统计。
    """

    return sum(a.distance_to(b) for a, b in zip(points[:-1], points[1:]))


def path_turn_multiplier(points: tuple[Point, ...] | list[Point], turn_weight: float = 0.65) -> float:
    """功能：按折线转角估计 UAV 机动附加能耗倍率。
    参数：points 为航迹点，turn_weight 为急转弯功率权重。
    返回：不小于 1 的路径能耗倍率。
    调用位置：规划阶段的高置信能耗评估。
    """

    if len(points) < 3:
        return 1.0
    severity = 0.0
    for first, corner, last in zip(points[:-2], points[1:-1], points[2:]):
        heading_a = math.degrees(math.atan2(corner.x - first.x, corner.y - first.y))
        heading_b = math.degrees(math.atan2(last.x - corner.x, last.y - corner.y))
        delta = abs((heading_b - heading_a + 180.0) % 360.0 - 180.0)
        severity += min(delta / 90.0, 2.0) ** 2
    return min(2.8, 1.0 + float(turn_weight) * severity / max(1.0, len(points) - 2))


def point_to_segment_distance(point: Point, start: Point, end: Point) -> float:
    """功能：计算点到线段的最短距离。
    参数：point 为目标点，start 和 end 为线段端点。
    返回：距离，单位 km。
    调用位置：UAV 对道路障碍的近距检查。
    """

    # dx、dy 是线段在横纵坐标方向的分量，单位 km。
    dx, dy = end.x - start.x, end.y - start.y
    norm = dx * dx + dy * dy  # norm 是线段长度的平方，避免投影计算时重复开方。
    if norm == 0:
        return point.distance_to(start)
    # ratio 是目标点在线段方向上的归一化投影比例，并截断到 [0, 1]。
    ratio = max(0.0, min(1.0, ((point.x - start.x) * dx + (point.y - start.y) * dy) / norm))
    projection = Point(start.x + ratio * dx, start.y + ratio * dy)  # projection 为线段上的最近投影点。
    return point.distance_to(projection)


class RoadNetwork:
    """功能：维护固定道路拓扑、已知障碍和路径缓存。
    参数：nodes 为道路节点，edges 为允许通行的固定道路。
    返回：道路网络对象。
    调用位置：UGV 全局规划和在线重规划。
    """

    def __init__(
        self,
        nodes: dict[str, Point],
        edges: list[RoadEdge],
        slope_weight: float = 0.80,
        turn_weight: float = 0.15,
    ) -> None:
        """功能：建立道路邻接表、障碍集合和增量路径缓存。
        参数：nodes 为节点坐标，edges 为固定道路边。
        返回：无，初始化当前道路网络实例。
        调用位置：SearchRescueSimulation 初始化阶段。
        """

        self.nodes = nodes  # 道路节点编号到二维坐标的映射。
        self.slope_weight = slope_weight  # 坡度对路线代价的相对权重。
        self.turn_weight = turn_weight  # 转弯对路线代价的相对权重。
        from dataclasses import replace
        # 规划拓扑只公开几何属性；真实 blocked 标记留在环境场景，不能经 model.road 泄漏。
        self.edges = {edge.key: replace(edge, blocked=False) for edge in edges}
        # adjacency 保存每个节点的可达邻居及含坡度、转弯影响的搜索代价。
        self.adjacency: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for edge in edges:
            cost = self.edge_cost(edge)
            self.adjacency[edge.start].append((edge.end, cost))
            self.adjacency[edge.end].append((edge.start, cost))
        self.known_blocked: set[tuple[str, str]] = set()  # 执行过程中已经确认阻断的无向道路边集合。
        self.known_clear: set[tuple[str, str]] = set()  # 已由公共执行事件确认通行的道路。
        # 公开知识只增加断路，未经过新断路的最短路仍有效。
        self._path_cache: dict[tuple[str, str], tuple[str, ...]] = {}
        self.expanded_nodes = 0  # 双向搜索累计扩展的节点数，用于统计求解工作量。

    def edge_cost(self, edge: RoadEdge) -> float:
        """功能：计算含坡度和转弯影响的道路搜索代价。
        参数：edge 为待评价道路边。
        返回：加权道路代价，单位为等效 km。
        调用位置：道路邻接表初始化和路线属性输出。
        """

        slope_factor = 1.0 + self.slope_weight * abs(edge.slope_percent) / 100.0
        turn_factor = 1.0 + self.turn_weight * abs(edge.turn_angle_deg) / 180.0
        return edge.length_km * slope_factor * turn_factor

    def discover_blocked(self, edge_key: tuple[str, str]) -> bool:
        """功能：把新发现的道路障碍加入增量地图。
        参数：edge_key 为无向道路边键。
        返回：首次发现时为 True。
        调用位置：UGV 抵达路段入口并确认断路。
        """

        key = tuple(sorted(edge_key))  # key 是按节点编号排序后的统一无向边键。
        if key in self.known_blocked:
            return False
        self.known_blocked.add(key)
        self._path_cache = {
            cache_key: path
            for cache_key, path in self._path_cache.items()
            if key not in {tuple(sorted(pair)) for pair in zip(path[:-1], path[1:])}
        }
        return True

    def edge_length(self, start: str, end: str) -> float:
        """功能：查询相邻道路节点间的长度。
        参数：start 和 end 为节点编号。
        返回：道路长度，单位 km。
        调用位置：UGV 行驶时间和道路统计。
        """

        return self.edges[tuple(sorted((start, end)))].length_km

    def edge_profile(self, start: str, end: str) -> dict[str, float]:
        """功能：返回道路边的长度、坡度、转弯和搜索代价。
        参数：start、end 为相邻道路节点编号。
        返回：道路属性字典。
        调用位置：UGV 执行事件和结果诊断。
        """

        edge = self.edges[tuple(sorted((start, end)))]
        slope = edge.slope_percent
        low = min(edge.local_slope_percent, default=slope)
        high = max(edge.local_slope_percent, default=slope)
        if start != edge.start:
            slope, low, high = -slope, -high, -low
        return {
            "length_km": edge.length_km,
            "slope_percent": slope,
            "turn_angle_deg": edge.turn_angle_deg,
            "route_cost": self.edge_cost(edge),
            "min_slope_percent": low,
            "max_slope_percent": high,
            "elevation_min_m": min(edge.elevation_m, default=0.0),
            "elevation_max_m": max(edge.elevation_m, default=0.0),
        }

    def edge_time_min(self, start: str, end: str, speed_kmh: float) -> float:
        """功能：估计包含坡度和转弯影响的 UGV 通过时间。
        参数：start、end 为道路节点，speed_kmh 为标称速度。
        返回：通过时间，单位 min。
        调用位置：调度器和 UGV 执行器。
        """

        edge = self.edges[tuple(sorted((start, end)))]
        return self.edge_cost(edge) / speed_kmh * 60.0

    def route_length(self, path: tuple[str, ...] | list[str]) -> float:
        """功能：计算道路节点序列的累计长度。
        参数：path 为相邻道路节点序列。
        返回：道路长度，单位 km。
        调用位置：汇合时刻评估和执行。
        """

        return sum(self.edge_length(a, b) for a, b in zip(path[:-1], path[1:]))

    def route_cost(self, path: tuple[str, ...] | list[str]) -> float:
        """功能：计算道路节点序列的坡度和转弯加权代价。
        参数：path 为相邻道路节点序列。
        返回：等效道路代价，单位为等效 km。
        调用位置：任务分配和路线评价。
        """

        return sum(self.edge_cost(self.edges[tuple(sorted((a, b)))]) for a, b in zip(path[:-1], path[1:]))

    def shortest_path(self, start: str, goal: str) -> tuple[str, ...]:
        """功能：使用双向增量 Dijkstra 搜索当前已知地图的最短路。
        参数：start 和 goal 为道路节点编号。
        返回：包含首尾节点的道路路径，不可达时为空元组。
        调用位置：UGV 全局规划和障碍发现后的在线修复。
        """

        if start == goal:
            return (start,)
        cache_key = (start, goal)
        if cache_key in self._path_cache:
            return self._path_cache[cache_key]

        forward_dist = {start: 0.0}  # 起点侧已知最短距离，单位 km。
        backward_dist = {goal: 0.0}  # 终点侧反向搜索的已知最短距离，单位 km。
        forward_parent: dict[str, str] = {}  # 起点侧路径树中每个节点的前驱。
        backward_parent: dict[str, str] = {}  # 终点侧路径树中每个节点朝向终点的后继。
        forward_queue = [(0.0, start)]  # 起点侧最小堆，元素为（暂定距离，节点编号）。
        backward_queue = [(0.0, goal)]  # 终点侧最小堆，元素含义同上。
        forward_closed: set[str] = set()  # 起点侧已完成最短距离确认的节点集合。
        backward_closed: set[str] = set()  # 终点侧已完成最短距离确认的节点集合。
        best_cost = float("inf")  # 当前已发现完整起终路径的最小代价，单位 km。
        meeting: str | None = None  # 前后向搜索当前最优相遇节点。
        expanded = 0  # 本次查询实际扩展的节点数。

        while forward_queue and backward_queue:
            if forward_queue[0][0] + backward_queue[0][0] >= best_cost:
                break
            # expand_forward 决定本轮扩展暂定距离更小的一侧，以平衡双向搜索范围。
            expand_forward = forward_queue[0][0] <= backward_queue[0][0]
            queue = forward_queue if expand_forward else backward_queue  # 当前搜索方向的优先队列。
            distances = forward_dist if expand_forward else backward_dist  # 当前方向的最短距离表。
            parents = forward_parent if expand_forward else backward_parent  # 当前方向的路径树。
            closed = forward_closed if expand_forward else backward_closed  # 当前方向的闭集。
            other_distances = backward_dist if expand_forward else forward_dist  # 另一方向的距离表。
            distance, node = heapq.heappop(queue)  # node 为待扩展节点，distance 为其暂定距离。
            if node in closed or distance != distances[node]:
                continue
            closed.add(node)
            expanded += 1
            if node in other_distances and distance + other_distances[node] < best_cost:
                best_cost = distance + other_distances[node]
                meeting = node
            # neighbor 是相邻节点，weight 是连接道路边的长度，单位 km。
            for neighbor, weight in self.adjacency[node]:
                if tuple(sorted((node, neighbor))) in self.known_blocked:
                    continue
                candidate = distance + weight  # 经当前节点到邻居的新候选距离。
                if candidate < distances.get(neighbor, float("inf")):
                    distances[neighbor] = candidate
                    parents[neighbor] = node
                    heapq.heappush(queue, (candidate, neighbor))
                    if neighbor in other_distances and candidate + other_distances[neighbor] < best_cost:
                        best_cost = candidate + other_distances[neighbor]
                        meeting = neighbor

        self.expanded_nodes += expanded
        if meeting is None:
            return ()
        left = [meeting]  # left 将从相遇点沿前向父节点回溯到起点。
        while left[-1] != start:
            left.append(forward_parent[left[-1]])
        left.reverse()
        right: list[str] = []  # right 保存相遇点之后通往终点的节点。
        current = meeting  # current 是反向路径树回溯时正在处理的节点。
        while current != goal:
            current = backward_parent[current]
            right.append(current)
        result = tuple(left + right)  # result 是按起点到终点顺序拼接的完整路径。
        self._path_cache[cache_key] = result
        self._path_cache[(goal, start)] = tuple(reversed(result))
        return result


class AirPathPlanner:
    """功能：在连续空域中构建可见图并绕过多边形禁飞区。
    参数：zones 为禁飞区，clearance_km 为安全外扩距离。
    返回：空中路径规划器。
    调用位置：覆盖航迹和汇合航迹规划。
    """

    def __init__(self, zones: list[NoFlyZone], clearance_km: float) -> None:
        """功能：初始化禁飞区列表和安全外扩距离。
        参数：zones 为禁飞区，clearance_km 单位为 km。
        返回：无，初始化当前空中规划器。
        调用位置：SearchRescueSimulation 初始化阶段。
        """

        self.zones = zones  # 原始禁飞多边形列表。
        self.clearance_km = clearance_km  # 可见图顶点相对禁飞区的安全外扩距离，单位 km。
        # _route_cache 以航段起终点为键保存已规划的安全折线路径。
        self._route_cache: dict[tuple[Point, Point], tuple[Point, ...]] = {}
        self._flight_cache: dict[tuple, FlightPlan] = {}
        self._mission_cache: dict[tuple[Point, ...], tuple[Point, ...]] = {}
        # _static_vertices 汇总全部禁飞区外扩顶点，是不同航迹查询可复用的静态节点。
        self._static_vertices = tuple(
            vertex
            for zone in self.zones
            for vertex in zone.expanded_vertices(self.clearance_km)
        )
        # _static_adjacency 保存静态顶点之间互相可见的边及距离。
        self._static_adjacency: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for first in range(len(self._static_vertices)):
            for second in range(first + 1, len(self._static_vertices)):
                start = self._static_vertices[first]  # 当前候选可见边的起点。
                end = self._static_vertices[second]  # 当前候选可见边的终点。
                if self._segment_clear(start, end):
                    distance = start.distance_to(end)  # 两个可见顶点间的欧氏距离，单位 km。
                    self._static_adjacency[first].append((second, distance))
                    self._static_adjacency[second].append((first, distance))

    def _segment_clear(self, start: Point, end: Point) -> bool:
        """功能：以自适应采样判断航段是否穿越禁飞区内部。
        参数：start 和 end 为航段端点。
        返回：航段安全时为 True。
        调用位置：可见图边生成。
        """

        dx, dy = end.x - start.x, end.y - start.y
        for zone in self.zones:
            xmin, ymin, xmax, ymax = zone.bounds
            if max(start.x, end.x) < xmin or min(start.x, end.x) > xmax or max(start.y, end.y) < ymin or min(start.y, end.y) > ymax:
                continue
            # 以与多边形边的交点切分线段，每个开区间内部只需判断一次。
            cuts = [0.0, 1.0]
            for first, last in zip(zone.vertices, zone.vertices[1:] + zone.vertices[:1]):
                ex, ey = last.x - first.x, last.y - first.y
                denominator = dx * ey - dy * ex
                if abs(denominator) < 1e-12:
                    continue
                ax, ay = first.x - start.x, first.y - start.y
                t = (ax * ey - ay * ex) / denominator
                u = (ax * dy - ay * dx) / denominator
                if 0 <= t <= 1 and 0 <= u <= 1:
                    cuts.append(t)
            cuts = sorted(set(cuts))
            for first, last in zip(cuts[:-1], cuts[1:]):
                ratio = (first + last) / 2
                if last - first > 1e-12 and zone.contains(Point(start.x + ratio * dx, start.y + ratio * dy), strict=True):
                    return False
        return True

    def plan(self, start: Point, goal: Point) -> tuple[Point, ...]:
        """功能：求取绕过全部禁飞区的最短折线。
        参数：start 和 goal 分别为起点与终点。
        返回：包含首尾点的航迹坐标元组。
        调用位置：任务分配层和局部执行层。
        """

        cache_key = (start, goal)  # 当前空中路径查询的有向端点键。
        if cache_key in self._route_cache:
            return self._route_cache[cache_key]
        if any(zone.contains(start, strict=True) or zone.contains(goal, strict=True) for zone in self.zones):
            raise ValueError("航迹起点或终点位于禁飞区内部")
        if self._segment_clear(start, goal):
            result = (start, goal)  # 起终点直接可见时的两点航迹。
            self._route_cache[cache_key] = result
            self._route_cache[(goal, start)] = tuple(reversed(result))
            return result
        # vertices 的索引 0、1 分别对应动态起点和终点，其后为禁飞区外扩顶点。
        vertices = [start, goal, *self._static_vertices]
        # adjacency 是加入本次动态起终点后的完整可见图邻接表。
        adjacency: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for node, neighbors in self._static_adjacency.items():
            adjacency[node + 2].extend((neighbor + 2, weight) for neighbor, weight in neighbors)
        if self._segment_clear(start, goal):
            distance = start.distance_to(goal)
            adjacency[0].append((1, distance))
            adjacency[1].append((0, distance))
        for static_index, vertex in enumerate(self._static_vertices, start=2):
            if self._segment_clear(start, vertex):
                distance = start.distance_to(vertex)  # 起点到当前静态顶点的可见边长度。
                adjacency[0].append((static_index, distance))
                adjacency[static_index].append((0, distance))
            if self._segment_clear(goal, vertex):
                distance = goal.distance_to(vertex)  # 终点到当前静态顶点的可见边长度。
                adjacency[1].append((static_index, distance))
                adjacency[static_index].append((1, distance))
        distances = {0: 0.0}  # 可见图中从动态起点到各索引的最短距离。
        parent: dict[int, int] = {}  # 最短路径树中的前驱索引。
        queue = [(0.0, 0)]  # Dijkstra 最小堆，元素为（暂定距离，顶点索引）。
        while queue:
            distance, node = heapq.heappop(queue)  # 当前最小暂定距离及其顶点索引。
            if node == 1:
                break
            if distance != distances[node]:
                continue
            for neighbor, weight in adjacency[node]:  # neighbor 为可见邻居索引，weight 为边长。
                candidate = distance + weight  # 经当前顶点到邻居的候选距离。
                if candidate < distances.get(neighbor, float("inf")):
                    distances[neighbor] = candidate
                    parent[neighbor] = node
                    heapq.heappush(queue, (candidate, neighbor))
        if 1 not in distances:
            raise RuntimeError("当前禁飞区布局下不存在可行空中路径")
        indices = [1]  # indices 从终点索引开始沿 parent 回溯到起点。
        while indices[-1] != 0:
            indices.append(parent[indices[-1]])
        result = tuple(vertices[index] for index in reversed(indices))  # 还原为起点到终点的 Point 航迹。
        result = self._smooth_turns(result)
        self._route_cache[cache_key] = result
        self._route_cache[(goal, start)] = tuple(reversed(result))
        return result

    def _smooth_turns(self, route: tuple[Point, ...], radius_km: float = 0.18) -> tuple[Point, ...]:
        """功能：用圆弧近似切点减少禁飞区绕行航迹中的急转弯。
        参数：route为初始可行折线，radius_km为转弯切点退让距离。
        返回：转角更平滑且仍通过禁飞区检查的航迹。
        调用位置：AirPathPlanner.plan。
        """

        if len(route) < 3:
            return route
        smoothed: list[Point] = [route[0]]
        for index in range(1, len(route) - 1):
            previous, corner, following = route[index - 1:index + 2]
            first_length, second_length = previous.distance_to(corner), corner.distance_to(following)
            trim = min(radius_km, first_length * 0.35, second_length * 0.35)
            if trim <= 1e-5:
                smoothed.append(corner)
                continue
            entry = Point(corner.x + (previous.x - corner.x) * trim / first_length, corner.y + (previous.y - corner.y) * trim / first_length)
            exit_point = Point(corner.x + (following.x - corner.x) * trim / second_length, corner.y + (following.y - corner.y) * trim / second_length)
            if first_length < 1e-9 or second_length < 1e-9:
                continue
            incoming = ((corner.x - previous.x) / first_length, (corner.y - previous.y) / first_length)
            outgoing = ((following.x - corner.x) / second_length, (following.y - corner.y) / second_length)
            if incoming[0] * outgoing[0] + incoming[1] * outgoing[1] > 0.94:
                smoothed.append(corner)
                continue
            # 二次曲线在切入、切出位置分别与前后直线相切；密集采样参与能耗、时间及碰撞判断。
            arc = tuple(
                Point((1 - t) ** 2 * entry.x + 2 * (1 - t) * t * corner.x + t * t * exit_point.x,
                      (1 - t) ** 2 * entry.y + 2 * (1 - t) * t * corner.y + t * t * exit_point.y)
                for t in (sample / 16.0 for sample in range(17))
            )
            smoothed.extend(arc)
        smoothed.append(route[-1])
        candidate = tuple(smoothed)
        if all(self._segment_clear(first, second) for first, second in zip(candidate[:-1], candidate[1:])):
            return candidate
        return route

    def plan_flight(self, start: Point, mission_path: tuple[Point, ...], rendezvous: Point, *, airborne: bool = False, land: bool = True) -> FlightPlan:
        """功能：生成包含自检、起飞、任务、返航和降落的完整 UAV 飞行计划。
        参数：start 为当前位置，mission_path 为任务航线；airborne、land 控制起降阶段。
        返回：FlightPlan 完整阶段计划。
        调用位置：统一任务调度和仿真执行器。
        """

        if not mission_path:
            raise ValueError("UAV 任务航线不能为空")
        raw_key = (start, tuple(mission_path), rendezvous, airborne, land)
        if raw_key in self._flight_cache:
            return self._flight_cache[raw_key]
        # 任务矩形与禁飞区存在少量边界重叠时，将端点吸附到最近安全位置。
        def safe_point(point: Point) -> Point:
            if not any(zone.contains(point, strict=True) for zone in self.zones):
                return point
            candidates = [vertex for zone in self.zones for vertex in zone.expanded_vertices(0.08)]
            return min(candidates, key=lambda candidate: candidate.distance_to(point))
        start, rendezvous = safe_point(start), safe_point(rendezvous)
        mission_path = tuple(safe_point(point) for point in mission_path)
        key = (start, tuple(mission_path), rendezvous, airborne, land)
        if key in self._flight_cache:
            return self._flight_cache[key]
        mission_key = tuple(mission_path)
        if mission_key not in self._mission_cache:
            # 半圆折返可能超出覆盖矩形；逐段复核并绕行禁飞区，不能只吸附采样点。
            safe_mission = [mission_key[0]]
            for endpoint in mission_key[1:]:
                safe_mission.extend(self.plan(safe_mission[-1], endpoint)[1:])
            self._mission_cache[mission_key] = self._smooth_turns(tuple(safe_mission), radius_km=0.12)
        mission_path = self._mission_cache[mission_key]
        outbound = self.plan(start, mission_path[0])
        return_path = self.plan(mission_path[-1], rendezvous)
        # 1.1 暂以二维轨迹表达起飞和降落的水平投影，垂向过程由事件和固定时间计入。
        takeoff = () if airborne else (start, start)
        landing = (rendezvous, rendezvous) if land else ()
        result = FlightPlan(not airborne, not airborne, takeoff, outbound, mission_path, return_path, landing)
        self._flight_cache[key] = result
        self._flight_cache[raw_key] = result
        return result


class EnergyEstimator:
    """功能：利用 Energy-prediction 数据标定随机 UAV 能耗模型。
    参数：config 提供飞行速度、置信度和不确定性系数。
    返回：可计算均值、方差与置信上界的评估器。
    调用位置：高置信全局规划和仿真采样。
    """

    def __init__(self, config: SimulationConfig) -> None:
        """功能：加载或拟合能量标定参数并计算置信分位数。
        参数：config 为仿真和能量不确定性配置。
        返回：无，初始化当前能量评估器。
        调用位置：SearchRescueSimulation 初始化阶段。
        """

        self.config = config  # 能量预测和机会约束使用的全局参数。
        self.adapter = EnergyPredictionAdapter(config)  # Energy-prediction 4.1 TCN适配器。
        self.z_score = NormalDist().inv_cdf(config.confidence)  # 兼容调度器的置信分位数工作量指标。
        self.training_rows = self.adapter.training_rows  # 4.1不确定性校准样本量。
        self.source = self.adapter.source  # 4.1模型权重路径。
        self.model_version = self.adapter.model_version  # 模型版本标识。
        self.interval_method = self.adapter.interval_method  # 区间校准方法。

    def _load_or_fit_calibration(self, data_path: Path, cache_path: Path) -> dict[str, object]:
        """功能：读取缓存或从外部特征数据拟合轻量功率模型。
        参数：data_path 为特征 CSV，cache_path 为 D 盘标定缓存。
        返回：系数、残差和来源信息字典。
        调用位置：EnergyEstimator 初始化阶段。
        """

        if cache_path.exists():
            return json.loads(cache_path.read_text(encoding="utf-8"))
        if not data_path.exists():
            raise FileNotFoundError(f"能量特征数据不存在：{data_path}")
        rows: list[list[float]] = []  # 每行依次保存偏置、速度、速度平方、风速和机动强度特征。
        targets: list[float] = []  # 与特征行对应的实测功率标签，单位 W。
        with data_path.open("r", encoding="utf-8", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            for row_index, row in enumerate(reader):
                if row_index % 4 != 0:
                    continue
                power = float(row["power_w"])  # 当前样本的实测功率，单位 W。
                if power < 50.0:
                    continue
                speed = float(row["programmed_speed_mps"])  # 程序设定飞行速度，单位 m/s。
                wind = float(row["wind_speed"])  # 环境风速，单位 m/s。
                agility = min(float(row["obstacle_agility_index"]), 8.0)  # 截断后的避障机动强度指标。
                rows.append([1.0, speed, speed * speed, wind, agility])
                targets.append(power)
        matrix = np.asarray(rows, dtype=float)  # 最小二乘设计矩阵，每行对应一个训练样本。
        target = np.asarray(targets, dtype=float)  # 实测功率目标向量。
        coefficients, *_ = np.linalg.lstsq(matrix, target, rcond=None)
        residual = target - matrix @ coefficients  # 模型预测与实测功率之间的残差向量。
        calibration: dict[str, object] = {
            "source": str(data_path),
            "feature_order": ["bias", "speed", "speed_squared", "wind_speed", "agility"],
            "coefficients": coefficients.tolist(),
            "residual_std_w": float(np.std(residual)),
            "training_rows": int(len(target)),
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(calibration, ensure_ascii=False, indent=2), encoding="utf-8")
        return calibration

    def predict_power(self, wind_speed_mps: float = 5.0, agility: float = 1.2) -> tuple[float, float]:
        """功能：预测巡航工况的平均功率及功率标准差。
        参数：风速单位 m/s，agility 为机动强度指标。
        返回：平均功率和标准差，单位 W。
        调用位置：任务能耗概率建模。
        """

        speed_mps = self.config.uav_speed_kmh / 3.6  # UAV 巡航速度，单位由 km/h 转为 m/s。
        features = np.asarray([1.0, speed_mps, speed_mps**2, wind_speed_mps, agility])  # 当前工况特征向量。
        mean_power = max(180.0, float(features @ self.coefficients))  # 带物理下限的平均巡航功率，单位 W。
        std_power = max(25.0, self.residual_std_w * self.config.energy_uncertainty_scale)  # 功率不确定性标准差，单位 W。
        return mean_power, std_power

    def estimate(self, flight_distance_km: float, search_duration_min: float, model_id: str | None = None) -> EnergyEstimate:
        """功能：估计飞行与覆盖搜索任务的随机能耗。
        参数：飞行距离单位 km，搜索持续时间单位 min。
        返回：能耗均值、标准差和给定置信度上界。
        调用位置：汇合点可行性判断。
        """

        return self.adapter.estimate(flight_distance_km, search_duration_min, model_id=model_id)

    def forecast_online_window(self, context_id: str, baseline_energy_wh: float, model_id: str, fraction: float = 1.0) -> tuple[float, float, float]:
        """功能：公开只读的在线预测接口，算法不能通过该方法提交观测。
        参数：上下文、网络基线能耗、机型和等效窗口比例。
        返回：当前在线预测均值、下界和上界，单位 Wh。
        调用位置：外部算法的在线能耗估计。
        """
        from copy import deepcopy
        contexts = deepcopy(self.adapter.rls_context)
        try:
            return self.adapter.forecast_online_window(context_id, baseline_energy_wh, model_id, fraction)
        finally:
            self.adapter.rls_context = contexts

    def forecast_remaining_energy(self, baseline_energy_wh: float, duration_s: float, model_id: str) -> EnergyEstimate:
        """功能：向算法公开只读的剩余动作在线能耗预测。
        参数：剩余离线网络基线Wh、剩余秒数和机型。
        返回：最新已观测RLS状态下的剩余能耗区间。
        调用位置：算法评估执行中动作的风险。
        """
        return self.adapter.forecast_remaining_energy(baseline_energy_wh, duration_s, model_id)

    def estimate_path(self, points: tuple | list, search_duration_min: float, model_id: str | None = None) -> EnergyEstimate:
        """功能：结合完整 UAV 折线的转角附加项计算任务能耗区间。
        参数：points 为完整飞行航迹，search_duration_min 为附加任务时间。
        返回：包含转弯代价的能耗均值、标准差和置信上界。
        调用位置：调度器候选汇合点评价。
        """

        return self.adapter.estimate_path(points, search_duration_min, model_id=model_id, online=False)

    def sample(self, estimate: EnergyEstimate, rng: np.random.Generator) -> float:
        """功能：从截断正态近似中采样一次实际任务能耗。
        参数：estimate 为能耗分布，rng 为随机数生成器。
        返回：非负实际能耗，单位 Wh。
        调用位置：仿真执行层。
        """

        return self.adapter.sample(estimate, rng)

    def predict_uav_power_w(self, speed_mps: float, acceleration_mps2: float, wind_speed_mps: float, wind_direction_deg: float, heading_deg: float, turn_rate_deg_s: float, payload_g: float, context_id: str = "flight", model_id: str | None = None) -> float:
        """功能：调用4.1 TCN推理当前环境条件下的无人机功率。
        参数：速度、加速度、风速风向、航向、转弯率和载荷。
        返回：非负预测功率，单位W。
        调用位置：逐秒飞行仿真能耗生成器。
        """

        return self.adapter.predict_power_w(speed_mps, acceleration_mps2, wind_speed_mps, wind_direction_deg, heading_deg, turn_rate_deg_s, payload_g, context_id, model_id=model_id)
