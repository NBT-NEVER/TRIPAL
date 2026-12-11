# -*- coding: utf-8 -*-
"""
开发者: NBT
开发时间: 2026-12-02
文件名: city_training_data.py
功能说明: 将城市 OSM 提取包裁剪为强化学习搜救场景并绘制地图
版本号：2.0
"""

from __future__ import annotations

import argparse
from collections import Counter
from csv import DictWriter
from hashlib import file_digest
from heapq import heappop, heappush
from itertools import pairwise
import json
from math import atan2, degrees, dist, hypot, pi, sin, cos
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
import networkx as nx
import numpy as np
import osmium
from pyproj import Transformer
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from config import CITY_TRAINING_COUNT, CITY_TRAINING_DIR, build_config
from .models import Point
from .planning import AirPathPlanner, RoadNetwork, point_to_segment_distance
from .scenario import load_scenario
from .scenario_factory import _connected_blockages, scenario_paths


OSM_COPYRIGHT = "https://www.openstreetmap.org/copyright"
OSM_FR = "https://download.openstreetmap.fr/extracts/asia/china"
BBBIKE = "https://download.bbbike.org/osm/bbbike"
CITIES = (
    ("Beijing", "北京", "中国", 116.4074, 39.9042, f"{OSM_FR}/beijing.osm.pbf"),
    ("Shanghai", "上海", "中国", 121.4737, 31.2304, f"{OSM_FR}/shanghai.osm.pbf"),
    ("Berlin", "柏林", "德国", 13.4050, 52.5200, f"{BBBIKE}/Berlin/Berlin.osm.pbf"),
    ("Hamburg", "汉堡", "德国", 9.9937, 53.5511, f"{BBBIKE}/Hamburg/Hamburg.osm.pbf"),
    ("Koeln", "科隆", "德国", 6.9603, 50.9375, f"{BBBIKE}/Koeln/Koeln.osm.pbf"),
    ("Paris", "巴黎", "法国", 2.3522, 48.8566, f"{BBBIKE}/Paris/Paris.osm.pbf"),
    ("Madrid", "马德里", "西班牙", -3.7038, 40.4168, f"{BBBIKE}/Madrid/Madrid.osm.pbf"),
    ("Budapest", "布达佩斯", "匈牙利", 19.0402, 47.4979, f"{BBBIKE}/Budapest/Budapest.osm.pbf"),
    ("Warsaw", "华沙", "波兰", 21.0122, 52.2297, f"{BBBIKE}/Warsaw/Warsaw.osm.pbf"),
    ("Tokyo", "东京", "日本", 139.6917, 35.6895, f"{BBBIKE}/Tokyo/Tokyo.osm.pbf"),
)
HIGHWAYS = {kind: i for i, kind in enumerate(("motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential"))}
BLOCKED_FRACTION = 0.12


class RoadSegments(osmium.SimpleHandler):
    """读取可供地面车辆使用的 OSM 道路及原始节点。"""

    def __init__(self, lon: float, lat: float):
        super().__init__()
        self.lon = lon
        self.lat = lat
        self.coords = {}
        self.segments = []

    def way(self, way):
        highway = way.tags.get("highway", "").removesuffix("_link")
        if highway not in HIGHWAYS or way.tags.get("area") == "yes":
            return
        access = next((way.tags[key] for key in ("motorcar", "motor_vehicle", "vehicle", "access") if key in way.tags), "")
        if access in {"no", "private", "agricultural", "forestry"}:
            return
        previous = None
        for node in way.nodes:
            location = node.location
            if not location.valid() or abs(location.lon - self.lon) > .55 or abs(location.lat - self.lat) > .38:
                previous = None
                continue
            current = node.ref
            if previous is not None and previous != current:
                self.segments.append((previous, current, way.id, HIGHWAYS[highway]))
            self.coords[current] = (location.lon, location.lat)
            previous = current


def read_roads(path: Path, lon: float, lat: float):
    """读取城市道路并投影到当地 UTM 坐标，单位为 km。"""
    epsg = 32601 + int((lon + 180) // 6)
    project = Transformer.from_crs(4326, epsg, always_xy=True)
    reader = RoadSegments(lon, lat)
    reader.apply_file(str(path), locations=True, idx="flex_mem")
    segments = np.asarray(reader.segments, dtype=np.int64)
    ids, row_indices = np.unique(segments[:, :2], return_inverse=True)
    lons, lats = np.asarray([reader.coords[node] for node in ids]).T
    x, y = project.transform(lons, lats)
    coords = np.column_stack((x, y)) / 1000
    return epsg, project, row_indices.reshape(-1, 2), segments[:, 2:], coords, ids


def add_road(graph, a, b, geometry, ways, rank, length):
    """保留端点间较短的实际道路，并记录存储顺序。"""
    existing = graph.get_edge_data(a, b)
    if a != b and (existing is None or (length, ways) < (existing["length"], existing["ways"])):
        graph.add_edge(a, b, start=a, geometry=geometry, ways=ways, rank=rank, length=length)


def direction(edge, start):
    """按给定起点返回道路的原始折线顺序。"""
    return edge["geometry"] if start == edge["start"] else edge["geometry"][::-1]


def sparse_roads(raw_pairs, tags, coords, bounds, max_rank, target_nodes, rng):
    """裁剪路段、缩并度为二的节点，并删减密集支路和短环路。"""
    xmin, ymin, xmax, ymax = bounds
    local = coords - (xmin, ymin)
    inside = (coords[:, 0] >= xmin) & (coords[:, 0] <= xmax) & (coords[:, 1] >= ymin) & (coords[:, 1] <= ymax)
    mask = inside[raw_pairs].all(axis=1) & (tags[:, 1] <= max_rank)
    raw = nx.Graph()
    selected_pairs = raw_pairs[mask]
    lengths = np.linalg.norm(local[selected_pairs[:, 0]] - local[selected_pairs[:, 1]], axis=1)
    for (a, b), (way, rank), length in zip(selected_pairs.tolist(), tags[mask].tolist(), lengths.tolist()):
        if length > 1e-7:
            prior = raw.get_edge_data(a, b)
            if prior is None or (rank, way) < (prior["rank"], prior["way"]):
                raw.add_edge(a, b, way=way, rank=rank, length=length)
    if raw.number_of_nodes() < target_nodes:
        return nx.Graph()
    component = max(nx.connected_components(raw), key=len)
    if len(component) < len(raw):
        raw.remove_nodes_from(raw.nodes - component)
    # 从分散的采样格中选真实道路节点，通过实际道路把相邻采样点连起来。
    node_ids = np.array(sorted(raw))
    positions = local[node_ids]
    anchor_step = ((xmax - xmin) * (ymax - ymin) / (target_nodes * .57)) ** .5
    offset = np.array([rng.random(), rng.random()]) * anchor_step
    grid = np.floor((positions + offset) / anchor_step).astype(int)
    scores = np.linalg.norm(positions + offset - (grid + .5) * anchor_step, axis=1)
    best = {}
    for index in np.argsort(scores):
        best.setdefault(tuple(grid[index]), index)
    anchor_idx = sorted(best.values())
    if len(anchor_idx) < 8:
        return nx.Graph()
    anchor_xy = positions[anchor_idx]
    # 欧氏近邻给出备选连接，实际连线仍由 OSM 图最短路确定。
    _, nearest = cKDTree(anchor_xy).query(anchor_xy, k=min(8, len(anchor_idx)))
    index_of = {node: i for i, node in enumerate(node_ids)}
    a_idx, b_idx, weights = [], [], []
    for a, b, data in raw.edges(data=True):
        first, second = index_of[a], index_of[b]
        a_idx.extend((first, second))
        b_idx.extend((second, first))
        weights.extend([data["length"] * (1 + .14 * data["rank"])] * 2)
    matrix = csr_matrix((weights, (a_idx, b_idx)), shape=(len(node_ids), len(node_ids)))
    routes = nx.Graph()
    paths = nx.Graph()
    paths.add_nodes_from(range(len(anchor_idx)))
    anchors = {node_ids[i] for i in anchor_idx}
    for i, source in enumerate(anchor_idx):
        costs, parents = dijkstra(matrix, indices=source, limit=anchor_step * 6, return_predecessors=True)
        for j in nearest[i, 1:]:
            if i == j or paths.has_edge(i, j):
                continue
            target = anchor_idx[j]
            direct = float(np.linalg.norm(anchor_xy[i] - anchor_xy[j]))
            if not np.isfinite(costs[target]) or costs[target] > min(anchor_step * 4.9, 2.8 * direct):
                continue
            path = [target]
            while path[-1] != source:
                path.append(int(parents[path[-1]]))
            paths.add_edge(i, int(j), cost=float(costs[target]), path=tuple(node_ids[path]))
    paths = paths.subgraph(max(nx.connected_components(paths), key=len))
    tree = nx.minimum_spanning_tree(paths, weight="cost")
    extra = sorted(((a, b, data) for a, b, data in paths.edges(data=True) if not tree.has_edge(a, b)),
                   key=lambda item: item[2]["cost"])
    for _, _, data in (*tree.edges(data=True), *extra[:round(target_nodes * 1.22)]):
        for a, b in pairwise(data["path"]):
            routes.add_edge(a, b, **raw[a][b])
    raw = routes
    reduced = nx.Graph()
    junctions = [node for node, degree in raw.degree if degree != 2 or node in anchors]
    junction_set = set(junctions)
    seen = set()
    for start in junctions:
        for end in raw[start]:
            key = (min(start, end), max(start, end))
            if key in seen:
                continue
            chain = [start, end]
            edges = [raw[start][end]]
            seen.add(key)
            while chain[-1] not in junction_set:
                prev, current = chain[-2:]
                nxt = next(node for node in raw[current] if node != prev)
                chain.append(nxt)
                edges.append(raw[current][nxt])
                seen.add((min(current, nxt), max(current, nxt)))
            if start != chain[-1]:
                add_road(reduced, start, chain[-1], tuple(chain), tuple(sorted({e["way"] for e in edges})),
                         max(e["rank"] for e in edges), sum(e["length"] for e in edges))
    heap = []

    def enqueue(a, b):
        edge = reduced[a][b]
        # 优先移除短支路和低等级道路，长主干路排在后面。
        factor = (1.7, 1.5, 1.3, 1.1, .85, .60, .45)[edge["rank"]]
        heappush(heap, (factor * edge["length"], min(a, b), max(a, b), edge["length"]))

    def merge(node):
        if reduced.degree(node) != 2:
            return
        a, b = sorted(reduced[node])
        first, second = reduced[a][node], reduced[node][b]
        length = first["length"] + second["length"]
        if length > 5.5:
            return
        geometry = direction(first, a) + direction(second, node)[1:]
        ways = tuple(sorted(set(first["ways"]) | set(second["ways"])))
        reduced.remove_node(node)
        add_road(reduced, a, b, geometry, ways, max(first["rank"], second["rank"]), length)
        enqueue(a, b)

    for a, b in reduced.edges:
        enqueue(a, b)
    while heap and (len(reduced) > target_nodes or reduced.number_of_edges() > min(310, int(target_nodes * 1.51))):
        _, a, b, length = heappop(heap)
        edge = reduced.get_edge_data(a, b)
        if edge is None or edge["length"] != length:
            continue
        if min(reduced.degree(a), reduced.degree(b)) == 1:
            leaf, other = (a, b) if reduced.degree(a) == 1 else (b, a)
            reduced.remove_node(leaf)
            merge(other)
        elif reduced.number_of_edges() - len(reduced) >= 32:
            reduced.remove_edge(a, b)
            if nx.has_path(reduced, a, b):
                merge(a)
                if b in reduced:
                    merge(b)
            else:
                reduced.add_edge(a, b, **edge)
    # 在原有 OSM 节点处切分较长边，使 UGV 可用的会合点间距接近基准。
    split_order = sorted(reduced.edges(data=True), key=lambda item: abs(item[2]["length"] - 3.15))
    for a, b, edge in split_order:
        if len(reduced) >= min(target_nodes + 48, 192) or reduced.number_of_edges() >= 315:
            break
        chain = direction(edge, a)
        if edge["length"] < 2.35 or len(chain) < 3:
            continue
        lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(local[list(chain)], axis=0), axis=1))]
        index = min(range(1, len(chain) - 1), key=lambda i: abs(lengths[i] - lengths[-1] / 2))
        middle = chain[index]
        if middle in reduced or min(lengths[index], lengths[-1] - lengths[index]) < .55:
            continue
        reduced.remove_edge(a, b)
        add_road(reduced, a, middle, chain[:index+1], edge["ways"], edge["rank"], float(lengths[index]))
        add_road(reduced, middle, b, chain[index:], edge["ways"], edge["rank"], float(lengths[-1] - lengths[index]))
    return reduced


def sample_geometry(xy):
    """保留 OSM 折线采样点并计算道路长度及转弯强度。"""
    vectors = np.diff(xy, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    xy = xy[np.r_[True, lengths > 1e-8]]
    vectors = np.diff(xy, axis=0)
    angles = [atan2(y, x) for x, y in vectors]
    turns = [abs(degrees((b - a + pi) % (2 * pi) - pi)) for a, b in pairwise(angles)]
    turn = float(np.percentile(turns, 90)) if turns else 0.0
    return xy.round(6).tolist(), round(float(np.linalg.norm(vectors, axis=1).sum()), 6), round(turn, 3)


def scenario_roads(graph, coords, ids, west, south, rng):
    """转换道路字段，并在随机生成树以外抽取断路。"""
    names = {node: f"N{index:03d}" for index, node in enumerate(sorted(graph), 1)}
    local = coords - (west, south)
    nodes = {name: local[node].round(6).tolist() for node, name in names.items()}
    edges = []
    for a, b in sorted(tuple(sorted(pair)) for pair in graph.edges):
        edge = graph[a][b]
        geometry, length, turn = sample_geometry(local[list(direction(edge, a))])
        edges.append(dict(start=names[a], end=names[b], geometry_km=geometry, length_km=length,
                          turn_angle_deg=turn, slope_percent=0.0, osm_way_ids=edge["ways"]))
    blocked = _connected_blockages(nodes, edges, round(len(edges) * BLOCKED_FRACTION), rng)
    for edge in edges:
        edge["blocked"] = (edge["start"], edge["end"]) in blocked
    return nodes, edges, sorted(blocked), {name: int(ids[node]) for node, name in names.items()}


def place_mission(nodes, edges, width, height, template, rng):
    """布设覆盖区、检查点、排查道路、禁飞区、人员及车辆。"""
    xy = np.asarray(list(nodes.values()))
    zones = []
    zone_specs = []
    for serial in range(1, len(template["no_fly_zones"]) + 1):
        for _ in range(500):
            x, y = rng.uniform(2, width - 2), rng.uniform(2, height - 2)
            radius = rng.uniform(.65, 1.45)
            if np.min(np.linalg.norm(xy - (x, y), axis=1)) <= radius + .45:
                continue
            if any(hypot(x - a, y - b) < radius + r + 1.0 for a, b, r in zone_specs):
                continue
            phase = rng.uniform(0, 2 * pi)
            vertices = [[round(x + radius * cos(phase + i * pi / 3), 6),
                         round(y + radius * sin(phase + i * pi / 3), 6)] for i in range(6)]
            zones.append({"name": f"NFZ-{serial:02d}", "vertices": vertices})
            zone_specs.append((x, y, radius))
            break
        else:
            raise ValueError("可用空域不足，无法放置禁飞区")

    def air_clear(x, y, half_x=0.0, half_y=0.0):
        return all(hypot(max(0.0, abs(x - a) - half_x), max(0.0, abs(y - b) - half_y)) > r + .45
                   for a, b, r in zone_specs)

    tasks = []
    inspections = []
    for edge in edges:
        geometry = np.asarray(edge["geometry_km"])
        lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(geometry, axis=0), axis=1))]
        x, y = (float(np.interp(lengths[-1] / 2, lengths, geometry[:, i])) for i in (0, 1))
        if air_clear(x, y) and all(
            point_to_segment_distance(Point(a, b), Point(*nodes[edge["start"]]), Point(*nodes[edge["end"]])) > r + .45
            for a, b, r in zone_specs
        ):
            inspections.append((edge, x, y))
    blocked = [item for item in inspections if item[0]["blocked"]]
    clear = [item for item in inspections if not item[0]["blocked"]]
    targets = rng.sample(blocked, 3) + rng.sample(clear, 3)
    rng.shuffle(targets)
    template_tasks = [task for task in template["search_cells"] if task["task_type"] in {"coverage", "point_search"}]
    rng.shuffle(template_tasks)
    for original in template_tasks:
        kind = original["task_type"]
        w = original["width_km"] if kind == "coverage" else 0.0
        h = original["height_km"] if kind == "coverage" else 0.0
        spacing = original["sweep_spacing_km"] if kind == "coverage" else 0.0
        for _ in range(1000):
            x, y = rng.uniform(1.5, width - 1.5), rng.uniform(1.15, height - 1.15)
            if np.min(np.linalg.norm(xy - (x, y), axis=1)) > 5.5:
                continue
            if not air_clear(x, y, w / 2 + spacing, h / 2):
                continue
            if any(dist(task["center"], (x, y)) < 1.2 for task in tasks):
                continue
            tasks.append(dict(task_type=kind, center=[round(x, 6), round(y, 6)], width_km=w, height_km=h,
                              sweep_spacing_km=spacing, check_delay_min=round(rng.uniform(.8, 2), 2) if not w else 0.0,
                              target_edge=None))
            break
        else:
            raise ValueError("可用空域不足，无法放置搜救任务")
    for edge, x, y in targets:
        tasks.append(dict(task_type="road_inspection", center=[round(x, 6), round(y, 6)], width_km=0.0,
                          height_km=0.0, sweep_spacing_km=0.0, check_delay_min=round(rng.uniform(.8, 2), 2),
                          target_edge=[edge["start"], edge["end"]]))
    victim_tasks = rng.sample([task for task in tasks if task["task_type"] == "coverage"], 9)
    victim_tasks += rng.sample([task for task in tasks if task["task_type"] == "point_search"], 3)
    victims = [dict(id=f"V{i:02d}", position=[round(v + rng.uniform(-.24, .24), 6) for v in task["center"]])
               for i, task in enumerate(victim_tasks, 1)]
    rng.shuffle(tasks)
    for i, task in enumerate(tasks, 1):
        task.update(id=f"S{i:02d}", priority=round(rng.uniform(.8, 2.0), 2))
    starts = [min(nodes, key=lambda node: dist(nodes[node], (width * fraction, height * .5)))
              for fraction in (.22, .78)]
    ugvs = [dict(id=f"UGV-{i}", start_node=node) for i, node in enumerate(starts, 1)]
    uavs = [dict(id=f"UAV-{i}", start_node=starts[(i-1)//2], host_ugv=f"UGV-{(i-1)//2+1}") for i in range(1, 5)]
    return zones, tasks, victims, ugvs, uavs


def render_map(payload, output, terrain=None):
    """绘制带道路、仿真任务、断路和人员位置的简图。"""
    figure, axis = plt.subplots(figsize=(8.6, 6.2), dpi=125)
    figure.subplots_adjust(left=.09, right=.97, top=.89, bottom=.23)
    axis.set_facecolor("#f7f8f5")
    if terrain is not None:
        x, y, height = terrain
        sampled = height[::4, ::4]
        if np.ptp(sampled) > 0:
            axis.contour(x[::4], y[::4], sampled, levels=11, colors="#9ca393", linewidths=.48, zorder=0)
    for blocked, color, width, style, level in [(False, "#667e8d", .82, "-", 2), (True, "#cc3d40", 1.5, "--", 3)]:
        lines = [edge["geometry_km"] for edge in payload["road_edges"] if edge["blocked"] == blocked]
        axis.add_collection(LineCollection(lines, colors=color, linewidths=width, linestyles=style, zorder=level))
    for zone in payload["no_fly_zones"]:
        axis.add_patch(Polygon(zone["vertices"], facecolor="#e1cced", edgecolor="#8b63a4", linewidth=.85, zorder=1))
    for task in payload["search_cells"]:
        x, y = task["center"]
        if task["task_type"] == "coverage":
            w, h = task["width_km"], task["height_km"]
            axis.add_patch(Rectangle((x-w/2, y-h/2), w, h, facecolor="#bce8de", edgecolor="#128573", linewidth=.85, alpha=.82, zorder=4))
        elif task["task_type"] == "point_search":
            axis.scatter(x, y, marker="o", s=24, color="#154b8b", edgecolor="white", linewidth=.6, zorder=6)
        else:
            axis.scatter(x, y, marker="D", s=25, color="#9b510c", edgecolor="white", linewidth=.6, zorder=6)
    for victim in payload["victims"]:
        axis.scatter(*victim["position"], marker="x", s=16, color="#20242b", linewidth=.7, zorder=7)
    for ugv in payload["ugvs"]:
        axis.scatter(*payload["road_nodes"][ugv["start_node"]], marker="^", s=65, color="#172b36", edgecolor="white", linewidth=.6, zorder=8)
    handles = [
        Line2D([], [], color="#667e8d", label="OSM road"),
        Line2D([], [], color="#cc3d40", ls="--", label="Blocked road"),
        Rectangle((0, 0), 1, 1, facecolor="#bce8de", edgecolor="#128573", label="Coverage"),
        Line2D([], [], color="#154b8b", marker="o", ls="", label="Point search"),
        Line2D([], [], color="#9b510c", marker="D", ls="", label="Road inspection"),
        Rectangle((0, 0), 1, 1, facecolor="#e1cced", edgecolor="#8b63a4", label="No-fly zone"),
        Line2D([], [], color="#20242b", marker="x", ls="", label="Victim (simulation)"),
        Line2D([], [], color="#172b36", marker="^", ls="", label="UGV start"),
    ]
    _, _, width, height = payload["map_bounds"]
    axis.set(xlim=(0, width), ylim=(0, height), xlabel="Local easting (km)", ylabel="Local northing (km)")
    axis.set_aspect("equal")
    axis.grid(color="#87919a", alpha=.15, linewidth=.55)
    source = payload["source"]
    counts = payload["map_description"]
    axis.set_title(f'{source["city_name"]}  |  {source["scenario_id"]}\n'
                   f'{len(payload["road_nodes"])} nodes · {len(payload["road_edges"])} roads · '
                   f'{counts["blocked_edge_count"]} blocked · {len(payload["search_cells"])} tasks',
                   loc="left", fontsize=11, pad=10)
    figure.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(.5, .066), frameon=False, fontsize=8.1)
    figure.text(.5, .037, "© OpenStreetMap contributors · ODbL 1.0 | openstreetmap.org/copyright",
                ha="center", fontsize=7.4, color="#46515a")
    if terrain is not None:
        figure.text(.5, .019, "Terrain contours: adapted Copernicus DEM GLO-30 | attribution in README",
                    ha="center", fontsize=7.4, color="#46515a")
    figure.savefig(output)
    plt.close(figure)


def validate(path):
    """用 2.0 加载器检查连通性、任务和人员的检测覆盖。"""
    scenario = load_scenario(path, 500.0)
    config = build_config()
    roads = RoadNetwork(scenario.nodes, scenario.edges)
    for edge in scenario.blocked_edges:
        roads.discover_blocked(edge)
    if not all(roads.shortest_path(*edge) for edge in scenario.blocked_edges):
        raise ValueError(f"{path.stem} 应用断路后不可绕行")
    air = AirPathPlanner(scenario.no_fly_zones, config.no_fly_clearance_km)
    missions = []
    for task in scenario.cells:
        path_points = tuple(scenario.nodes[node] for node in task.target_edge) if task.is_road_inspection else task.inspection_path()
        if len(path_points) == 1:
            clear = all(not zone.contains(task.center) for zone in air.zones)
        else:
            clear = all(air._segment_clear(a, b) for a, b in pairwise(path_points))
        if not clear:
            raise ValueError(f"{path.stem} 的任务 {task.cell_id} 侵入禁飞区")
        if not task.is_road_inspection:
            missions.append(path_points)
    for victim in scenario.victims.values():
        distance = min(min((point_to_segment_distance(victim, a, b) for a, b in pairwise(points)),
                           default=victim.distance_to(points[0])) for points in missions)
        if distance > config.victim_detection_radius_km:
            raise ValueError(f"{path.stem} 有人员落在任务检测范围外")


def write_city(city_index, source_dir, output, templates, count):
    """筛选一个城市的不同地理窗口，并写入场景目录和索引行。"""
    city, title, country, lon, lat, url = CITIES[city_index]
    raw_path = source_dir / f"{city}.pbf"
    with raw_path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    osm_header = osmium.io.Reader(str(raw_path))
    header = osm_header.header()
    stamp = header.get("osmosis_replication_timestamp")
    generated = header.get("generator")
    osm_header.close()
    response = raw_path.with_suffix(".headers")
    if response.is_file():
        modified = next((line.partition(":")[2].strip() for line in response.read_text(encoding="utf-8").splitlines()
                         if line.lower().startswith("last-modified:")), None)
    else:
        modified = None
    epsg, projection, pairs, tags, coords, ids = read_roads(raw_path, lon, lat)
    cx, cy = (value / 1000 for value in projection.transform(lon, lat))
    inverse = Transformer.from_crs(epsg, 4326, always_xy=True)
    rows = []
    prior_centers = []
    for slot in range(count):
        serial = city_index * (CITY_TRAINING_COUNT // len(CITIES)) + slot + 1
        slug = f"osm_{serial:03d}_{city.lower()}"
        template_path, template = templates[slot % len(templates)]
        _, _, width, height = template["map_bounds"]
        area = width * height
        if city == "Tokyo" and width / height > 2.0:
            # 东京提取包边界限制东西向跨度，调整裁剪形状但保持基准面积。
            width, height = 34.0, round(width * height / 34.0, 3)
        seed = 20261202 + 1009 * serial
        rng = Random(seed)
        for attempt in range(160):
            if city == "Tokyo" and attempt >= 18:
                width = (area ** .5) * (1.15, 1.0, .90)[(attempt // 6) % 3]
                height = area / width
                x, y = cx + rng.uniform(-9.0, 17.0), cy + rng.uniform(-12.0, 13.0)
            else:
                x, y = cx + rng.uniform(-18.0, 18.0), cy + rng.uniform(-15.5, 15.5)
            if any(hypot(x - xx, y - yy) < 3.3 for xx, yy in prior_centers):
                continue
            west, south = x - width / 2, y - height / 2
            bounds = (west, south, west + width, south + height)
            target = min(184, max(132, len(template["road_nodes"]) - 3)) + rng.randint(-4, 4)
            # 郊区适当放宽道路等级，城区优先使用主要道路。
            rank = (4, 3, 5, 4, 3, 6)[attempt % 6]
            if city in {"Beijing", "Shanghai", "Tokyo"} and attempt >= 6:
                # 密集城市逐级降低采样密度，保持基准的公里尺度。
                target = max(126, target - (0, 15, 30, 42, 52)[(attempt // 6) % 5])
                rank = (3, 4, 2, 3, 4, 5)[attempt % 6]
            if city == "Tokyo" and attempt >= 18:
                target = min(target, 139)
            graph = sparse_roads(pairs, tags, coords, bounds, rank, target, rng)
            if not 114 <= len(graph) <= 192 or not 168 <= graph.number_of_edges() <= 315:
                continue
            lengths = [edge["length"] for _, _, edge in graph.edges(data=True)]
            if not 1.20 <= median(lengths) <= 2.35 or not 248 <= sum(lengths) <= 550 or max(lengths) > 11:
                continue
            spans = np.ptp(coords[list(graph)], axis=0)
            span_fraction = .66 if city == "Tokyo" and attempt >= 18 else .73
            if spans[0] < width * span_fraction or spans[1] < height * span_fraction:
                continue
            nodes, edges, blocked, osm_nodes = scenario_roads(graph, coords, ids, west, south, rng)
            try:
                zones, tasks, victims, ugvs, uavs = place_mission(nodes, edges, width, height, template, rng)
            except ValueError:
                continue
            break
        else:
            raise RuntimeError(f"{slug} 无法找到符合规模约束的城市路网裁剪窗口")
        prior_centers.append((x, y))
        ll = [inverse.transform(a * 1000, b * 1000) for a, b in [(west, south), (west + width, south),
              (west + width, south + height), (west, south + height)]]
        counts = Counter(task["task_type"] for task in tasks)
        source = dict(scenario_id=slug, city=title, city_name=city, country=country, extract_url=url,
                      openstreetmap_copyright=OSM_COPYRIGHT, license="ODbL-1.0", pbf_sha256=digest,
                      pbf_replication_timestamp=stamp or None, pbf_last_modified_http=modified,
                      pbf_generator=generated or None, projection_epsg=epsg,
                      local_origin_utm_m=[west * 1000, south * 1000],
                      crop_corners_wgs84_lon_lat=ll, crop_center_wgs84_lon_lat=inverse.transform(x * 1000, y * 1000),
                      max_highway_rank=rank, baseline_file=template_path.name, scenario_seed=seed,
                      road_model="经裁剪简化的 OSM 道路，原有道路方向统一为仿真无向边",
                      elevation_model="平地假设，坡度取零，无 DEM",
                      mission_model="断路、禁飞区、车辆、搜救任务与人员位置均为仿真设置")
        description = dict(blocked_edge_count=len(blocked), victim_count=len(victims),
                           coverage_task_count=counts["coverage"], point_search_task_count=counts["point_search"],
                           road_inspection_task_count=counts["road_inspection"])
        payload = dict(name=f"{title} OSM 搜救训练场景 {serial:03d}", scenario_type=f"{title} OSM 实景路网",
                       map_bounds=[0.0, 0.0, width, height], road_nodes=nodes, road_edges=edges,
                       no_fly_zones=zones, search_cells=tasks, victims=victims, ugvs=ugvs, uavs=uavs,
                       obstacle_candidate_edges=[(e["start"], e["end"]) for e in edges], blocked_edges=blocked,
                       supported_task_types=template["supported_task_types"], map_description=description,
                       source=source, road_node_osm_ids=osm_nodes)
        folder = output / slug
        folder.mkdir()
        path = folder / f"{slug}.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        validate(path)
        image_path = folder / "overview.png"
        render_map(payload, image_path)
        rows.append(dict(scenario_id=slug, city=title, country=country, scenario_json=f"{slug}/{path.name}",
                         overview_png=f"{slug}/{image_path.name}", width_km=width, height_km=height,
                         road_nodes=len(nodes), road_edges=len(edges), median_road_km=round(median(lengths), 3),
                         total_road_km=round(sum(lengths), 3), blocked_edges=len(blocked), tasks=len(tasks),
                         point_search=counts["point_search"], coverage=counts["coverage"],
                         road_inspection=counts["road_inspection"], victims=len(victims), no_fly_zones=len(zones),
                         seed=seed, baseline_file=template_path.name, extract_url=url, pbf_sha256=digest,
                         pbf_replication_timestamp=stamp or "", pbf_last_modified_http=modified or "",
                         center_lon=source["crop_center_wgs84_lon_lat"][0], center_lat=source["crop_center_wgs84_lon_lat"][1]))
        print(f"{slug} | {len(nodes)} nodes | {len(edges)} roads | {median(lengths):.2f} km median", flush=True)
    return rows


def main():
    """在临时目录完成各图解析和渲染，再发布训练数据。"""
    parser = argparse.ArgumentParser(description="从已下载的 10 份城市 PBF 构建 200 张 2.0 场景")
    parser.add_argument("source_dir", type=Path, help="含北京等 10 份 PBF 的目录，文件名见 CITIES")
    parser.add_argument("--output", type=Path, default=CITY_TRAINING_DIR, help="空的输出目录")
    parser.add_argument("--city", choices=[item[0] for item in CITIES], help="仅处理指定城市，用于分批生成")
    parser.add_argument("--count", type=int, default=20, choices=range(1, 21), metavar="1..20", help="单城试跑地图数")
    args = parser.parse_args()
    if args.city is None and args.count != 20:
        parser.error("--count 仅可与 --city 一起使用")
    templates = [(path, json.loads(path.read_text(encoding="utf-8"))) for path in scenario_paths()]
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise FileExistsError(f"请指定空目录：{args.output}")
    cities = [i for i, info in enumerate(CITIES) if info[0] == args.city] if args.city else range(len(CITIES))
    with TemporaryDirectory(prefix=".osm-", dir=args.output) as scratch:
        work = Path(scratch)
        rows = [row for i in cities for row in write_city(i, args.source_dir, work, templates, args.count)]
        with (work / "index.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for path in work.iterdir():
            path.rename(args.output / path.name)


if __name__ == "__main__":
    main()
