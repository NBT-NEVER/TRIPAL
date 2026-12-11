# _*_coding:UTF-8_*_
"""
开发者: NBT
开发时间: 2026-11-10
文件名: scenario_factory.py
功能说明: 生成十张随机曲线道路、多重阻断与多边形禁飞区灾区场景
版本号：2.0
"""

from __future__ import annotations

import csv
import json
from math import cos, pi, sin
from pathlib import Path
import random
from collections import Counter

from config import CITY_COUNT, CITY_TRAINING_COUNT, CITY_TRAINING_DIR, SCENARIO_DIR, NEW_CITY_DIR
from .models import NoFlyZone, Point, SearchCell


# 每个场景规格依次为：文件标识、中文类型、地图宽度 km、地图高度 km、道路节点数、禁飞区数、布局模式。
SCENARIO_SPECS = (
    ("01_irregular_valley", "不规则山谷网", 34.0, 22.0, 25, 5, "mesh"),
    ("02_dense_urban_blocks", "高密度城区街区", 30.0, 24.0, 30, 7, "urban"),
    ("03_long_serpentine_corridor", "条形蛇形走廊", 42.0, 14.0, 26, 4, "corridor"),
    ("04_river_crossing", "河道桥梁网络", 36.0, 22.0, 28, 5, "river"),
    ("05_ring_and_radials", "环路与放射支路", 32.0, 28.0, 27, 4, "ring"),
    ("06_industrial_maze", "工业园区迷宫路网", 34.0, 25.0, 31, 7, "maze"),
    ("07_fan_out_hillside", "扇出山地支路", 38.0, 24.0, 26, 5, "fan"),
    ("08_split_plateau", "双台地连接网络", 40.0, 23.0, 29, 5, "split"),
    ("09_coastal_strip", "沿海狭长道路", 46.0, 16.0, 28, 4, "coast"),
    ("10_rubble_branching", "废墟分叉道路", 35.0, 26.0, 30, 6, "branches"),
)

VICTIM_DETECTION_RADIUS_KM = 0.85


def _clamp(value: float, lower: float, upper: float) -> float:
    """功能：把数值裁剪到给定区间。
    参数：value 为原数值，lower 和 upper 为区间边界。
    返回：裁剪后的数值。
    调用位置：场景坐标和多边形顶点生成。
    """

    return max(lower, min(upper, value))


def _distance_to_segment(point: Point, start: Point, end: Point) -> float:
    """功能：计算人员位置到搜索航迹线段的最近距离。
    参数：point 为人员位置，start 和 end 为航迹端点。
    返回：二维距离，单位 km。
    调用位置：场景地图补齐人员定点搜救任务。
    """
    dx, dy = end.x - start.x, end.y - start.y
    length_squared = dx * dx + dy * dy
    ratio = 0.0 if length_squared == 0 else max(0.0, min(1.0, ((point.x - start.x) * dx + (point.y - start.y) * dy) / length_squared))
    projection = Point(start.x + ratio * dx, start.y + ratio * dy)
    return point.distance_to(projection)


def _ensure_map_tasks(payload: dict[str, object]) -> bool:
    """功能：为未被有效搜索航迹覆盖的人员位置补充定点搜救任务，并规范化地图断路集合。
    参数：payload 为场景 JSON 对象。
    返回：场景内容发生变化时为 True。
    调用位置：场景生成和读取前的地图数据整理。
    """
    changed = False
    edges = payload["road_edges"]
    blocked = sorted({tuple(sorted((str(edge["start"]), str(edge["end"])))) for edge in edges if isinstance(edge, dict) and edge.get("blocked", False)})
    normalized_blocked = [list(edge) for edge in blocked]
    if "blocked_edges" in payload and payload["blocked_edges"] != normalized_blocked:
        raise ValueError("地图 blocked_edges 与道路 blocked 标记不一致，禁止自动重写阻断真值")
    if "blocked_edges" not in payload:
        payload["blocked_edges"] = normalized_blocked
        changed = True

    cells = payload["search_cells"]
    next_index = len(cells) + 1
    for victim in payload["victims"]:
        position = Point(float(victim["position"][0]), float(victim["position"][1]))
        covered = False
        for raw_cell in cells:
            task_type = str(raw_cell.get("task_type", "coverage"))
            if task_type not in {"coverage", "point_search"}:
                continue
            cell = SearchCell(
                str(raw_cell["id"]),
                Point(float(raw_cell["center"][0]), float(raw_cell["center"][1])),
                float(raw_cell.get("priority", 1.0)),
                task_type,
                float(raw_cell.get("width_km", 1.6)),
                float(raw_cell.get("height_km", 1.2)),
                float(raw_cell.get("sweep_spacing_km", 0.35)),
                float(raw_cell.get("check_delay_min", 0.0)),
            )
            path = cell.inspection_path()
            distance = min((_distance_to_segment(position, first, second) for first, second in zip(path[:-1], path[1:])), default=position.distance_to(cell.center))
            if distance <= VICTIM_DETECTION_RADIUS_KM:
                covered = True
                break
        if covered:
            continue
        cells.append({
            "id": f"S{next_index:02d}",
            "center": [round(position.x, 3), round(position.y, 3)],
            "priority": 2.5,
            "task_type": "point_search",
            "width_km": 0.0,
            "height_km": 0.0,
            "sweep_spacing_km": 0.0,
            "check_delay_min": 1.0,
            "target_edge": None,
        })
        next_index += 1
        changed = True
    if changed:
        payload["map_description"]["victim_rescue_tasks_added"] = sum(cell.get("task_type") == "point_search" and cell.get("priority") == 2.5 for cell in cells)
        payload["map_description"]["blocked_edge_count"] = len(blocked)
    return changed


def _layout_points(mode: str, width: float, height: float, count: int, rng: random.Random) -> list[Point]:
    """功能：按场景类型生成不规则道路节点坐标。
    参数：mode 为地图类型，width、height 为范围，count 为节点数。
    返回：道路节点坐标列表。
    调用位置：_build_scenario 生成道路图。
    """

    points: list[Point] = []  # 按节点编号顺序保存生成的道路坐标。
    if mode == "corridor":
        for index in range(count - 7):
            x = 1.5 + index * (width - 3.0) / (count - 8)  # 走廊主干节点横坐标，单位 km。
            y = height * 0.5 + 2.8 * sin(index * 0.72) + rng.uniform(-0.45, 0.45)  # 带随机扰动的蛇形纵坐标。
            points.append(Point(x, y))
        for index in range(7):
            anchor = points[2 + index * 2]  # 当前支路连接的主干锚点。
            points.append(Point(anchor.x + rng.uniform(-0.6, 0.6), _clamp(anchor.y + (-1 if index % 2 else 1) * rng.uniform(3.0, 5.0), 1.0, height - 1.0)))
        return points
    if mode == "ring":
        center = Point(width * 0.5, height * 0.5)  # 环路布局的地图中心。
        for index in range(15):
            angle = 2.0 * pi * index / 15 + rng.uniform(-0.08, 0.08)  # 当前环路节点的极角，单位 rad。
            radius_x = width * 0.31 + rng.uniform(-1.0, 1.0)  # 椭圆环横向半径，单位 km。
            radius_y = height * 0.31 + rng.uniform(-1.0, 1.0)  # 椭圆环纵向半径，单位 km。
            points.append(Point(center.x + radius_x * cos(angle), center.y + radius_y * sin(angle)))
        for index in range(count - 15):
            angle = 2.0 * pi * index / (count - 15)  # 外层放射节点的极角。
            points.append(Point(center.x + width * 0.45 * cos(angle), center.y + height * 0.43 * sin(angle)))
        return points
    if mode == "river":
        for index in range(count // 2):
            y = 1.4 + index * (height - 2.8) / (count // 2 - 1)  # 河流两岸成对节点的纵坐标。
            points.append(Point(width * 0.28 + rng.uniform(-3.0, 2.0), y + rng.uniform(-0.65, 0.65)))
            points.append(Point(width * 0.72 + rng.uniform(-2.0, 3.0), y + rng.uniform(-0.65, 0.65)))
        return points[:count]
    if mode == "fan":
        root = Point(3.0, height * 0.5)  # 扇出支路共同连接的根节点。
        points.append(root)
        for index in range(count - 1):
            angle = -1.08 + 2.16 * index / max(1, count - 2)  # 支路相对根节点的展开角度。
            radius = 7.0 + 0.72 * index + rng.uniform(-1.0, 1.0)  # 节点到根部的径向距离，单位 km。
            points.append(Point(_clamp(root.x + radius * cos(angle), 1.0, width - 1.0), _clamp(root.y + radius * sin(angle), 1.0, height - 1.0)))
        return points
    if mode == "split":
        for index in range(count):
            side = -1.0 if index % 2 == 0 else 1.0  # side 标识当前节点属于左台地还是右台地。
            center_x = width * (0.29 if side < 0 else 0.71)  # 所属台地的横向中心。
            points.append(Point(center_x + rng.uniform(-5.3, 5.3), height * 0.5 + rng.uniform(-8.5, 8.5)))
        points.extend([Point(width * 0.45, height * 0.34), Point(width * 0.55, height * 0.66)])
        return points[:count]
    if mode == "coast":
        for index in range(count - 6):
            x = 1.5 + index * (width - 3.0) / (count - 7)  # 沿海主路节点横坐标。
            y = 3.0 + 1.8 * sin(index * 0.48) + rng.uniform(-0.5, 0.5)  # 沿岸线起伏的纵坐标。
            points.append(Point(x, y))
        for index in range(6):
            anchor = points[2 + index * 3]  # 向内陆延伸支路所连接的沿海主路节点。
            points.append(Point(anchor.x + rng.uniform(-0.4, 0.4), _clamp(anchor.y + rng.uniform(4.5, 8.0), 1.0, height - 1.0)))
        return points
    if mode in {"maze", "urban", "mesh"}:
        # 高密度场景仍保持大致均匀覆盖，但节点加入随机扰动，不再生成规则横纵网格。
        columns = max(5, round((count * height / max(width, 1.0)) ** 0.5))
        rows = (count + columns - 1) // columns
        x_step = (width - 3.0) / max(columns - 1, 1)
        y_step = (height - 3.0) / max(rows - 1, 1)
        for row in range(rows):
            for column in range(columns):
                if len(points) >= count:
                    return points
                jitter_x = rng.uniform(-0.42, 0.42) * x_step
                jitter_y = rng.uniform(-0.42, 0.42) * y_step
                points.append(Point(_clamp(1.5 + column * x_step + jitter_x, 1.0, width - 1.0), _clamp(1.5 + row * y_step + jitter_y, 1.0, height - 1.0)))
        return points
    if mode == "branches":
        trunk = [Point(2.0 + index * 3.8, height * 0.48 + rng.uniform(-1.3, 1.3)) for index in range(9)]  # 废墟分叉布局的水平主干。
        points.extend(trunk)
        for index in range(count - len(trunk)):
            anchor = trunk[index % len(trunk)]  # 当前分支依附的主干节点。
            points.append(Point(_clamp(anchor.x + rng.uniform(-2.5, 3.0), 1.0, width - 1.0), _clamp(anchor.y + (-1 if index % 2 else 1) * rng.uniform(3.0, 9.0), 1.0, height - 1.0)))
        return points
    for index in range(count):
        base_x = 2.0 + (index % 5) * (width - 4.0) / 4  # 通用随机道路节点的基础横坐标。
        base_y = 2.0 + (index // 5) * (height - 4.0) / max(1, (count - 1) // 5)  # 通用随机道路节点的基础纵坐标。
        points.append(Point(_clamp(base_x + rng.uniform(-2.2, 2.2), 1.0, width - 1.0), _clamp(base_y + rng.uniform(-1.8, 1.8), 1.0, height - 1.0)))
    return points


def _build_edges(points: list[Point], mode: str, rng: random.Random) -> list[tuple[int, int]]:
    """功能：构造连通、边长不一致且含冗余通路的道路边集合。
    参数：points 为节点坐标，mode 为地图类型，rng 为随机源。
    返回：节点下标组成的无向道路边列表。
    调用位置：_build_scenario 构造道路网络。
    """

    # pairs 按距离升序保存所有候选无向边，元素为（边长、首节点下标、末节点下标）。
    pairs = sorted((points[first].distance_to(points[second]), first, second) for first in range(len(points)) for second in range(first + 1, len(points)))
    parent = list(range(len(points)))  # 并查集中每个节点当前的父节点下标。

    def find(node: int) -> int:
        """功能：查找道路节点所属的并查集根节点并压缩访问路径。
        参数：node 为道路节点在 points 中的下标。
        返回：当前连通分量的根节点下标。
        调用位置：_build_edges 的最小生成树构造循环。
        """

        # node 在循环中逐级指向集合根节点，并同步执行路径压缩。
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    edges: set[tuple[int, int]] = set()  # 已选道路边的节点下标对集合。
    for _, first, second in pairs:
        first_root, second_root = find(first), find(second)  # 候选边两端所属的并查集根节点。
        if first_root != second_root:
            parent[first_root] = second_root
            edges.add((first, second))
    extra_count = {"corridor": 6, "coast": 7, "maze": 18, "urban": 20, "river": 14}.get(mode, 13)  # 最小生成树之外增加的冗余道路数量。
    for _, first, second in pairs:
        edge = (first, second)  # 当前按距离枚举的候选无向边。
        if edge in edges:
            continue
        if len(edges) >= len(points) - 1 + extra_count:
            break
        if rng.random() < 0.62:
            edges.add(edge)
    return sorted(edges)


def _irregular_zone(rng: random.Random, width: float, height: float, serial: int) -> NoFlyZone:
    """功能：生成单个凸形或近凸形不规则禁飞多边形。
    参数：rng 为随机源，width、height 为地图范围，serial 为编号。
    返回：NoFlyZone 多边形对象。
    调用位置：_build_scenario 生成禁飞区集合。
    """

    vertex_count = rng.randint(4, 6)  # 禁飞多边形顶点数。
    center_x = rng.uniform(width * 0.18, width * 0.82)  # 禁飞区中心横坐标。
    center_y = rng.uniform(height * 0.18, height * 0.82)  # 禁飞区中心纵坐标。
    radius_x = rng.uniform(1.6, 3.6)  # 多边形横向基础半径，单位 km。
    radius_y = rng.uniform(1.2, 3.0)  # 多边形纵向基础半径，单位 km。
    rotation = rng.uniform(0.0, pi)  # 多边形整体旋转角，单位 rad。
    vertices = []  # 按极角顺序保存生成的顶点坐标。
    for index in range(vertex_count):
        angle = rotation + 2.0 * pi * index / vertex_count  # 当前顶点的极角。
        scale = rng.uniform(0.78, 1.24)  # 当前顶点的径向不规则缩放系数。
        vertices.append([round(_clamp(center_x + radius_x * scale * cos(angle), 0.4, width - 0.4), 3), round(_clamp(center_y + radius_y * scale * sin(angle), 0.4, height - 0.4), 3)])
    return NoFlyZone(f"NFZ-{serial:02d}", tuple(Point(*vertex) for vertex in vertices))


def _build_scenario(index: int, spec: tuple[str, str, float, float, int, int, str]) -> dict[str, object]:
    """功能：生成一个包含道路、禁飞区、搜索单元和障碍候选的完整场景字典。
    参数：index 为场景序号，spec 为场景类型和规模参数。
    返回：可写入 JSON 的场景字典。
    调用位置：build_scenario_suite。
    """

    slug, title, width, height, node_count, zone_count, mode = spec  # 解包当前场景的七项规格参数。
    rng = random.Random(20260818 + index * 7919)  # 当前场景专用且可复现的随机源。
    points = _layout_points(mode, width, height, node_count, rng)  # 道路节点二维坐标。
    zones: list[NoFlyZone] = []  # 已接受且不覆盖道路节点的禁飞区。
    attempts = 0  # 禁飞区随机生成尝试次数。
    while len(zones) < zone_count and attempts < zone_count * 40:
        attempts += 1
        zone = _irregular_zone(rng, width, height, len(zones) + 1)  # 本次随机生成的禁飞区候选。
        if any(zone.contains(point, strict=True) for point in points):
            continue
        if any(zone.centroid.distance_to(existing.centroid) < 3.0 for existing in zones):
            continue
        zones.append(zone)
    edges = _build_edges(points, mode, rng)  # 连通且包含冗余通路的道路边集合。
    cells: list[dict[str, object]] = []  # 已接受的搜索任务字典。
    attempts = 0  # 搜索单元随机采样尝试次数。
    while len(cells) < 32 and attempts < 7000:
        attempts += 1
        candidate = Point(rng.uniform(0.8, width - 0.8), rng.uniform(0.8, height - 0.8))  # 当前任务中心候选坐标。
        if any(zone.contains(candidate, strict=False) for zone in zones):
            continue
        if min(candidate.distance_to(point) for point in points) > 8.0:
            continue
        task_serial = len(cells)
        if task_serial % 6 == 0:
            task_type = "road_inspection"  # 每六个任务安排一个断路排查任务。
        elif task_serial % 4 == 0:
            task_type = "point_search"  # 每四个任务安排一个任务点搜索。
        else:
            task_type = "coverage"  # 其余任务执行区域覆盖搜索。
        width_km = round(rng.uniform(1.1, 2.0), 2)  # 区域任务宽度，单位 km。
        height_km = round(rng.uniform(0.9, 1.6), 2)  # 区域任务高度，单位 km。
        spacing_km = round(rng.uniform(0.28, 0.42), 2)  # 牛耕地扫掠线间距，单位 km。
        check_delay_min = round(rng.uniform(0.8, 2.0), 2) if task_type in {"point_search", "road_inspection"} else 0.0  # 任务点和断路排查的作业停留时间，单位 min。
        target_edge = None  # 断路排查任务的目标道路边。
        if task_type == "road_inspection":
            first, second = edges[task_serial % len(edges)]
            target_edge = [f"N{first + 1:02d}", f"N{second + 1:02d}"]
            candidate = Point(
                (points[first].x + points[second].x) / 2.0,
                (points[first].y + points[second].y) / 2.0,
            )
            if any(zone.contains(candidate, strict=True) for zone in zones):
                candidate = points[first]  # 道路中点落入禁飞区时，使用安全道路端点作为排查起点。
        if task_type == "coverage":
            region_bounds = (candidate.x - width_km / 2.0, candidate.y - height_km / 2.0, candidate.x + width_km / 2.0, candidate.y + height_km / 2.0)  # 覆盖矩形边界。
            if any(
                not (zone.bounds[2] < region_bounds[0] or zone.bounds[0] > region_bounds[2] or zone.bounds[3] < region_bounds[1] or zone.bounds[1] > region_bounds[3])
                for zone in zones
            ):
                continue
        cells.append(
            {
                "id": f"S{len(cells) + 1:02d}",
                "center": [round(candidate.x, 3), round(candidate.y, 3)],
                "priority": round(rng.uniform(0.8, 2.0), 2),
                "task_type": task_type,
                "width_km": width_km,
                "height_km": height_km,
                "sweep_spacing_km": spacing_km,
                "check_delay_min": check_delay_min,
                "target_edge": target_edge,
            }
        )
    if len(cells) < 24:
        raise RuntimeError(f"场景 {slug} 无法生成足够搜索单元")
    left_node = min(range(len(points)), key=lambda item: points[item].x)  # 左侧初始部署道路节点下标。
    right_node = max(range(len(points)), key=lambda item: points[item].x)  # 右侧初始部署道路节点下标。
    victim_indices = sorted(rng.sample(range(len(cells)), min(12, max(8, len(cells) // 2))))  # 增加随机分散的待搜救人员。
    victims = []  # 待搜救人员编号与真实坐标列表。
    for serial, cell_index in enumerate(victim_indices, start=1):
        x, y = cells[cell_index]["center"]  # 被选任务单元的中心坐标。
        victims.append({"id": f"V{serial:02d}", "position": [round(float(x) + rng.uniform(-0.32, 0.32), 3), round(float(y) + rng.uniform(-0.32, 0.32), 3)]})
    return {
        "name": f"{title}（{slug}）",
        "scenario_type": title,
        "map_bounds": [0.0, 0.0, width, height],
        "road_nodes": {f"N{node + 1:02d}": [round(point.x, 3), round(point.y, 3)] for node, point in enumerate(points)},
        "road_edges": [
            {
                "start": f"N{first + 1:02d}",
                "end": f"N{second + 1:02d}",
                "slope_percent": round(rng.uniform(-12.0, 12.0), 2),
                "turn_angle_deg": round(rng.uniform(0.0, 75.0), 2),
            }
            for first, second in edges
        ],
        "no_fly_zones": [{"name": zone.name, "vertices": [[round(point.x, 3), round(point.y, 3)] for point in zone.vertices]} for zone in zones],
        "search_cells": cells,
        "victims": victims,
        "supported_task_types": ["road_inspection", "point_search", "coverage", "charge_rendezvous"],
        "ugvs": [
            {"id": "UGV-1", "start_node": f"N{left_node + 1:02d}"},
            {"id": "UGV-2", "start_node": f"N{(len(points) // 2) + 1:02d}"},
        ],
        "uavs": [
            {"id": "UAV-1", "start_node": f"N{left_node + 1:02d}"},
            {"id": "UAV-2", "start_node": f"N{left_node + 1:02d}"},
            {"id": "UAV-3", "start_node": f"N{(len(points) // 2) + 1:02d}"},
            {"id": "UAV-4", "start_node": f"N{(len(points) // 2) + 1:02d}"},
        ],
        "obstacle_candidate_edges": [[f"N{first + 1:02d}", f"N{second + 1:02d}"] for first, second in edges],
        "map_description": {
            "road_topology": "随机曲线道路，车辆沿带曲线点列和坡度属性的道路边通行",
            "obstacles": "候选曲线道路按场景阻断概率抽样，仿真初始时对调度器隐藏，运行中由车辆或无人机逐步发现",
            "victim_count": len(victims),
            "coverage_task_count": sum(cell["task_type"] == "coverage" for cell in cells),
            "point_search_task_count": sum(cell["task_type"] == "point_search" for cell in cells),
            "road_inspection_task_count": sum(cell["task_type"] == "road_inspection" for cell in cells),
        },
    }


def build_scenario_suite(directory: Path = SCENARIO_DIR) -> list[Path]:
    """功能：生成十个确定性场景 JSON，并保留已有内容一致的文件。
    参数：directory 为项目本地场景输出目录。
    返回：十个场景文件的路径列表。
    调用位置：主程序、批量基准和测试初始化。
    """

    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []  # 按场景编号保存生成或复用的 JSON 路径。
    existing = [directory / f"{spec[0]}.json" for spec in SCENARIO_SPECS]
    if all(path.exists() for path in existing):
        for path in existing:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if _ensure_map_tasks(payload):
                path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        return existing
    for index, spec in enumerate(SCENARIO_SPECS, start=1):
        path = directory / f"{spec[0]}.json"  # 当前场景的目标文件路径。
        payload = _build_scenario(index, spec)  # 可序列化的完整场景字典。
        _ensure_map_tasks(payload)
        content = json.dumps(payload, ensure_ascii=False, indent=2)  # UTF-8 中文 JSON 文本。
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            path.write_text(content, encoding="utf-8")
        paths.append(path)
    return paths


def scenario_paths(directory: Path = SCENARIO_DIR) -> list[Path]:
    """功能：确保场景套件存在并按编号返回全部路径。
    参数：directory 为项目本地场景目录。
    返回：按场景编号排序的 JSON 路径列表。
    调用位置：main.py、批量基准和系统测试。
    """

    if directory != SCENARIO_DIR:
        return build_scenario_suite(directory)
    paths = [directory / f"{spec[0]}.json" for spec in SCENARIO_SPECS]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    return paths


def _connected_blockages(nodes: dict, edges: list[dict], count: int, rng: random.Random) -> set[tuple[str, str]]:
    """随机保留一棵生成树，只在冗余道路中抽样断路。"""
    parents = dict.fromkeys(nodes)

    def root(node: str) -> str:
        while parents[node] is not None:
            node = parents[node]
        return node

    keys = [tuple(sorted((edge["start"], edge["end"]))) for edge in edges]
    rng.shuffle(keys)
    redundant = []
    for first, second in keys:
        a, b = root(first), root(second)
        if a == b:
            redundant.append((first, second))
        else:
            parents[a] = b
    return set(rng.sample(redundant, count))


def city_training_paths() -> list[Path]:
    """功能：检查城市训练图的编号和配套地形。
    参数：无，使用配置中的城市训练目录。
    返回：按编号排序的场景 JSON 文件路径。
    调用位置：图 PPO 与滚动策略训练。
    """
    return _city_paths(CITY_TRAINING_DIR, CITY_TRAINING_COUNT // CITY_COUNT)


def _city_paths(directory: Path, maps_per_city: int) -> list[Path]:
    paths = sorted(directory.glob("osm_*/*.json"))
    cities = Counter(path.stem.split("_", 2)[-1] for path in paths)
    if len(cities) != CITY_COUNT or set(cities.values()) != {maps_per_city} or any(
        path.stem != path.parent.name or len(path.stem.split("_", 2)) != 3
        or not path.stem.split("_", 2)[1].isdigit() for path in paths
    ):
        raise ValueError(f"需要 {CITY_COUNT} 个城市且每城 {maps_per_city} 张完整地图：{directory}")
    for path in paths:
        terrain = path.with_name(f"{path.stem}_terrain_25m.npz")
        if not terrain.is_file():
            raise FileNotFoundError(f"城市训练地图缺少地形归档：{terrain}")
    return paths


def test_scenario_paths() -> list[Path]:
    """按 new-city 索引顺序读取二十张地图并检查对应地形。"""
    with (NEW_CITY_DIR / "index.csv").open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    paths = [NEW_CITY_DIR / row["scenario_json"] for row in records]
    if len(paths) != 20 or len({p.name for p in paths}) != 20:
        raise ValueError("new-city 索引应包含 20 张不同的地图")
    for path, record in zip(paths, records):
        for file in (path, NEW_CITY_DIR / record["terrain_npz"]):
            if not file.is_file():
                raise FileNotFoundError(file)
    return paths
