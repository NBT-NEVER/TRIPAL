# _*_coding:UTF-8_*_
"""
开发者: NBT
开发时间: 2026-11-10
文件名: scenario.py
功能说明: 读取并校验灾区道路、禁飞区、车辆和搜索任务场景
版本号：2.0
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from .models import NoFlyZone, Point, RoadEdge, SearchCell, TASK_TYPES, UAVState, UGVState


@dataclass
class Scenario:
    """功能：聚合一次仿真所需的静态场景和初始状态。
    参数：道路、空域、搜索单元、车辆和障碍候选边。
    返回：完整场景对象。
    调用位置：SearchRescueSimulation 初始化阶段。
    """

    name: str  # 场景完整名称
    scenario_type: str  # 地图结构类型，例如山谷网、环路或走廊
    map_bounds: tuple[float, float, float, float]  # 地图边界，单位km
    nodes: dict[str, Point]  # 道路节点编号到二维坐标的映射
    edges: list[RoadEdge]  # UGV 可以使用的固定无向道路边
    no_fly_zones: list[NoFlyZone]  # UAV 必须绕行的禁飞多边形
    cells: list[SearchCell]  # 区域覆盖和检查点任务列表
    victims: dict[str, Point]  # 待救援人员编号到隐藏位置的映射
    uavs: list[UAVState]  # 全部 UAV 的初始动态状态
    ugvs: list[UGVState]  # 全部 UGV 的初始动态状态
    obstacle_candidates: list[tuple[str, str]]  # 可被抽样为隐藏阻断的道路边
    supported_task_types: tuple[str, ...] = TASK_TYPES  # 当前场景支持的统一任务类型。
    terrain_file: str | None = None  # 地形网格文件名或相对路径。
    terrain_resolution_m: float = 25.0  # 地形网格分辨率，单位 m。
    elevation_range_m: tuple[float, float] | None = None  # 全局道路与地形共用的海拔色标范围。
    source_directory: Path | None = None  # 场景 JSON 所在目录，用于优先查找同目录的地形。

    @property
    def blocked_edges(self) -> frozenset[tuple[str, str]]:
        """功能：提供地图原数据声明的不可变无向阻断集合。
        参数：无。
        返回：固定断路边键集合。
        调用位置：主算法、对比算法和地图绘制。
        """
        return frozenset(edge.key for edge in self.edges if edge.blocked)


def _point(raw: list[float]) -> Point:
    """功能：把 JSON 坐标数组转换为 Point。
    参数：raw 为长度为 2 的数值列表。
    返回：Point 坐标对象。
    调用位置：load_scenario 内部字段转换。
    """

    return Point(float(raw[0]), float(raw[1]))


def load_scenario(path: Path, battery_wh: float | dict[str, float]) -> Scenario:
    """功能：从 UTF-8 JSON 文件读取并校验仿真场景。
    参数：path 为场景文件，battery_wh 为 UAV 初始电量。
    返回：Scenario 场景对象。
    调用位置：SearchRescueSimulation 初始化阶段。
    """

    if not path.exists():
        raise FileNotFoundError(f"场景文件不存在：{path}")
    raw = json.loads(path.read_text(encoding="utf-8"))  # raw 保存场景 JSON 的原始字典。
    if "blocked_edges" in raw:
        if any(not isinstance(edge, list) or len(edge) != 2 or edge[0] == edge[1] for edge in raw["blocked_edges"]):
            raise ValueError(f"地图包含无效阻断边：{path.name}")
        declared = {tuple(sorted(edge)) for edge in raw["blocked_edges"]}
        if len(declared) != len(raw["blocked_edges"]):
            raise ValueError(f"地图包含重复阻断边：{path.name}")
        flagged = {tuple(sorted((edge["start"], edge["end"]))) for edge in raw["road_edges"] if isinstance(edge, dict) and edge.get("blocked", False)}
        if declared != flagged:
            raise ValueError(f"地图 blocked_edges 与道路 blocked 标记不一致：{path.name}")
    else:
        raise ValueError(f"地图缺少原始阻断集合 blocked_edges：{path.name}")
    # nodes 将道路节点编号映射为 Point 坐标对象。
    nodes = {node_id: _point(coords) for node_id, coords in raw["road_nodes"].items()}
    # edges 读取道路几何长度、坡度和转弯属性；保留 1.0 数组格式兼容性。
    edges = []
    for item in raw["road_edges"]:
        if isinstance(item, dict):
            start, end = str(item["start"]), str(item["end"])
            slope = float(item.get("slope_percent", 0.0))
            turn = float(item.get("turn_angle_deg", 0.0))
            geometry = tuple((float(point[0]), float(point[1])) for point in item.get("geometry_km", item.get("xy_km", ())))
            elevation = tuple(float(value) for value in item.get("elevation_m", ()))
            local_slope = tuple(float(value) for value in item.get("local_slope_percent", ()))
            length = float(item.get("length_km", 0.0)) or sum(
                ((geometry[index][0] - geometry[index - 1][0]) ** 2 + (geometry[index][1] - geometry[index - 1][1]) ** 2) ** 0.5
                for index in range(1, len(geometry))
            )
            if not length:
                length = nodes[start].distance_to(nodes[end])
            blocked = bool(item.get("blocked", False))
        else:
            start, end = str(item[0]), str(item[1])
            slope, turn = 0.0, 0.0
            geometry, elevation, local_slope, length, blocked = (), (), (), nodes[start].distance_to(nodes[end]), False
        edges.append(RoadEdge(start, end, length, slope, turn, geometry, elevation, local_slope, blocked))
    zones = [_load_no_fly_zone(item) for item in raw["no_fly_zones"]]  # zones 保存全部禁飞多边形。
    # cells 把 JSON 任务字段转换为 SearchCell 对象。
    cells = [
        SearchCell(
            item["id"],
            _point(item["center"]),
            float(item["priority"]),
            str(item.get("task_type", "coverage")),
            float(item.get("width_km", 1.6)),
            float(item.get("height_km", 1.2)),
            float(item.get("sweep_spacing_km", 0.35)),
            float(item.get("check_delay_min", 0.0)),
            tuple(item["target_edge"]) if item.get("target_edge") else None,
            str(item["target_node"]) if item.get("target_node") else None,
        )
        for item in raw["search_cells"]
    ]
    victims = {item["id"]: _point(item["position"]) for item in raw["victims"]}  # 人员真值位置，仅执行阶段使用。
    # ugvs 为地面车辆初始状态，历史路径从起始节点开始。
    fleet_ugvs = [item for item in raw["ugvs"] if item["id"] in {"UGV-1", "UGV-2"}]
    ugvs = [UGVState(item["id"], item["start_node"], route_history=[item["start_node"]]) for item in fleet_ugvs]
    # uavs 为无人机初始状态，位置取起始道路节点且初始电量为满电。
    ugv_by_start = {item["start_node"]: item["id"] for item in fleet_ugvs}
    uavs = [
        UAVState(
            item["id"],
            nodes[item["start_node"]],
            battery_wh[item["id"]] if isinstance(battery_wh, dict) else battery_wh,
            item.get("host_ugv"),
            energy_history=[(0.0, battery_wh[item["id"]] if isinstance(battery_wh, dict) else battery_wh)],
            airborne=False,
            landed_on_ugv_id=item.get("host_ugv") or ugv_by_start.get(item["start_node"]),
        )
        for item in raw["uavs"] if item["id"] in {"UAV-1", "UAV-2", "UAV-3", "UAV-4"}
    ]
    # obstacle_candidates 使用排序后的节点对统一表示无向候选阻断边。
    obstacle_candidates = [tuple(sorted(item)) for item in raw["obstacle_candidate_edges"]]
    _validate_scenario(nodes, edges, zones, cells, ugvs, uavs)
    supported_types = tuple(raw.get("supported_task_types", TASK_TYPES))
    bounds = tuple(float(value) for value in raw.get("map_bounds", [0.0, 0.0, 1.0, 1.0]))
    elevation_range = raw.get("elevation_range_m")
    return Scenario(
        raw["name"], raw.get("scenario_type", "custom"), bounds, nodes, edges, zones, cells, victims, uavs,
        ugvs, obstacle_candidates, supported_types, raw.get("terrain_file"), float(raw.get("terrain_resolution_m", 25.0)),
        tuple(float(value) for value in elevation_range) if elevation_range else None, path.resolve().parent,
    )


def _load_no_fly_zone(raw: dict[str, object]) -> NoFlyZone:
    """功能：兼容读取多边形和旧版矩形禁飞区字段。
    参数：raw 为单个禁飞区 JSON 字典。
    返回：NoFlyZone 多边形对象。
    调用位置：load_scenario 读取禁飞区阶段。
    """

    if "vertices" in raw:
        return NoFlyZone(str(raw["name"]), tuple(_point(item) for item in raw["vertices"]))
    # x_min、y_min、x_max、y_max 是旧版轴对齐矩形禁飞区的四个边界坐标。
    x_min, y_min, x_max, y_max = map(float, raw["bounds"])
    return NoFlyZone(
        str(raw["name"]),
        (Point(x_min, y_min), Point(x_max, y_min), Point(x_max, y_max), Point(x_min, y_max)),
    )


def _validate_scenario(
    nodes: dict[str, Point],
    edges: list[RoadEdge],
    zones: list[NoFlyZone],
    cells: list[SearchCell],
    ugvs: list[UGVState],
    uavs: list[UAVState],
) -> None:
    """功能：检查场景引用和空间约束是否一致。
    参数：道路、禁飞区、任务和车辆集合。
    返回：无，发现错误时抛出 ValueError。
    调用位置：load_scenario 结束前。
    """

    if not nodes or not edges or not cells or not ugvs or not uavs:
        raise ValueError("场景必须包含道路、搜索单元、UGV 和 UAV")
    for edge in edges:
        if edge.start not in nodes or edge.end not in nodes:
            raise ValueError(f"道路边引用未知节点：{edge.start}-{edge.end}")
    for cell in cells:
        if any(zone.contains(cell.center, strict=True) for zone in zones):
            raise ValueError(f"搜索单元 {cell.cell_id} 位于禁飞区内部")
    allowed_types = set(TASK_TYPES) | {"checkpoint", "coverage_search"}  # 允许读取 1.0 任务别名。
    for cell in cells:
        if cell.canonical_task_type not in allowed_types:
            raise ValueError(f"任务 {cell.cell_id} 使用未知任务类型：{cell.task_type}")
        if cell.is_road_inspection and not cell.target_edge:
            raise ValueError(f"断路排查任务 {cell.cell_id} 缺少 target_edge")
