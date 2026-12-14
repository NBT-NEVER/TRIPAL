# _*_coding:UTF-8_*_
"""
开发者: NBT
开发时间: 2026-11-11
文件名: visualization.py
功能说明: 绘制协同搜索地图、无人机能量轨迹和任务调度图
版本号：2.0
"""

from __future__ import annotations

import csv
from gc import collect
from pathlib import Path
from time import sleep
from urllib.parse import urlsplit

import matplotlib.pyplot as plt
import numpy as np
from PIL import GifImagePlugin, Image
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

from config import BATCH_CSV, BATCH_MAP_DIR, BATCH_MAP_VIZ_DIR, DATA_DIR, TERRAIN_DIR
from .models import Point
from .scenario import Scenario


_UGV_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]  # 不同 UGV 路径和标记循环使用的颜色。
_UAV_COLORS = ["#E69F00", "#56B4E9", "#F0E442", "#CC79A7", "#009E73", "#0072B2"]  # 不同 UAV 航迹循环使用的颜色。


def _terrain_file(scenario, root: Path = TERRAIN_DIR) -> Path | None:
    if not scenario.terrain_file:
        return None
    if root == TERRAIN_DIR and scenario.source_directory is not None:
        local_path = scenario.source_directory / scenario.terrain_file
        if local_path.is_file():
            return local_path
    return root / Path(scenario.terrain_file).name


def _save_figure_safely(figure: object, output_path: Path, retries: int = 2) -> None:
    """功能：以临时文件和有限重试方式保存 PNG，避免批量绘图被瞬时文件锁中断。
    参数：figure 为 Matplotlib 图对象，output_path 为目标 PNG 路径，retries 为重试次数。
    返回：无，成功后将临时文件原子替换为目标文件。
    调用位置：本模块的所有静态图保存函数。
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.stem}.tmp.png")
    for attempt in range(retries + 1):
        try:
            figure.savefig(temporary_path, bbox_inches="tight")
            temporary_path.replace(output_path)
            return
        except OSError:
            if attempt >= retries:
                raise
            sleep(0.15 * (attempt + 1))
        finally:
            if temporary_path.exists() and temporary_path != output_path and attempt >= retries:
                temporary_path.unlink(missing_ok=True)


def _platform_legend_handles(scenario: Scenario, result: dict[str, object]) -> list[object]:
    """功能：生成每辆 UGV 和每架 UAV 独立颜色的编号图例。
    参数：scenario 为场景，result 为包含 UAV 路径的仿真结果。
    返回：可直接传给 matplotlib 的图例对象列表。
    调用位置：任务结果图、分层路径图和动态轨迹图。
    """

    handles: list[object] = [  # 每辆 UGV 和每架 UAV 对应一个独立图例句柄。
        Line2D(
            [0],
            [0],
            color=_UGV_COLORS[index % len(_UGV_COLORS)],
            linewidth=3,
            marker="o",
            label=f"{ugv.ugv_id}（仅道路移动/充电）",
        )
        for index, ugv in enumerate(scenario.ugvs)
    ]
    handles.extend(
        Line2D(
            [0],
            [0],
            color=_UAV_COLORS[index % len(_UAV_COLORS)],
            linewidth=2.5,
            label=f"{uav_id}（区域/检查点检测）",
        )
        for index, uav_id in enumerate(result["uav_paths"])
    )
    return handles


def _configure_fonts() -> None:
    """功能：配置中英文兼容字体和负号显示。
    参数：无。
    返回：无。
    调用位置：save_figures 绘图前。
    """

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _terrain_contour_grid(terrain: np.lib.npyio.NpzFile) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """功能：抽取等高线绘图网格，保留地形边界和原始高程数据。
    参数：terrain 为地形归档。
    返回：显示用横纵坐标和高程网格。
    调用位置：静态地图和动态轨迹背景。
    """
    x = terrain["x_km"]
    y = terrain["y_km"]
    elevation = terrain["elevation_m"]
    x_indices = np.linspace(0, len(x) - 1, min(len(x), 450), dtype=int)
    y_indices = np.linspace(0, len(y) - 1, min(len(y), 450), dtype=int)
    return x[x_indices], y[y_indices], elevation[np.ix_(y_indices, x_indices)]


def _save_map(scenario: Scenario, result: dict[str, object], output_path: Path) -> None:
    """功能：绘制道路、禁飞区、搜索单元、人员和 UAV 航迹。
    参数：scenario、result 和图片输出路径。
    返回：无。
    调用位置：save_figures。
    """

    figure, axis = plt.subplots(figsize=(11, 7), dpi=160)  # figure 为画布，axis 为地图坐标轴。
    _draw_static_scene(axis, scenario, show_cells=False, show_victims=False)
    _draw_task_markers(axis, scenario, set(result["covered_cells"]))
    for index, ugv in enumerate(scenario.ugvs):
        points = [Point(*item) for item in _route_geometry(scenario, result["ugv_routes"][ugv.ugv_id])]  # 从持久化结果读取真实道路轨迹，支持断点绘图。
        if len(points) >= 2:
            color = _UGV_COLORS[index % len(_UGV_COLORS)]  # 当前 UGV 的固定显示颜色。
            axis.plot([point.x for point in points], [point.y for point in points], color=color, linewidth=2.8, marker="o", label=ugv.ugv_id, zorder=4)
    for index, (uav_id, raw_points) in enumerate(result["uav_paths"].items()):
        color = _UAV_COLORS[index % len(_UAV_COLORS)]  # 当前 UAV 的固定显示颜色。
        axis.plot([item[0] for item in raw_points], [item[1] for item in raw_points], linewidth=1.8, color=color, label=uav_id, zorder=4)
    axis.set_title("多 UGV-UAV 协同覆盖搜索结果")
    axis.set_xlabel("X / km")
    axis.set_ylabel("Y / km")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(True, linestyle=":", alpha=0.35)
    _add_scene_legend(
        axis,
        include_ugv=False,
        include_uav=False,
        extra_handles=_platform_legend_handles(scenario, result),
    )
    figure.tight_layout()
    _save_figure_safely(figure, output_path)
    plt.close(figure)


def save_scenario_overview(
    scenario: Scenario,
    output_path: Path,
    blocked_edges: set[tuple[str, str]] | None = None,
) -> None:
    """功能：绘制不带任务结果的场景结构图样本。
    参数：scenario 为静态场景，output_path 为 PNG 输出路径，blocked_edges 为运行时实际断路集合。
    返回：无，写入道路、禁飞区、搜索单元和车辆初始位置图。
    调用位置：十场景批量基准输出。
    """

    _configure_fonts()
    figure, axis = plt.subplots(figsize=(11, 7), dpi=180)  # 静态场景总览画布及坐标轴。
    terrain_path = _terrain_file(scenario)
    terrain = np.load(terrain_path) if terrain_path and terrain_path.exists() else None
    if scenario.elevation_range_m:
        vmin, vmax = scenario.elevation_range_m
    elif terrain is not None:
        vmin = float(np.nanmin(terrain["elevation_m"]))
        vmax = float(np.nanmax(terrain["elevation_m"]))
    else:
        values = [value for edge in scenario.edges for value in edge.elevation_m]
        vmin, vmax = (min(values), max(values)) if values else (0.0, 1.0)
    norm = Normalize(vmin=vmin, vmax=max(vmax, vmin + 1e-6))
    cmap = plt.get_cmap("turbo")
    if terrain is not None:
        axis.contour(*_terrain_contour_grid(terrain), levels=np.linspace(vmin, vmax, 18), colors="#7f8c8d", linewidths=0.45, alpha=0.75, zorder=1)
    blocked = scenario.blocked_edges
    if blocked_edges is not None and {tuple(sorted(edge)) for edge in blocked_edges} != blocked:
        raise ValueError("绘图阻断集合与地图原数据不一致")
    for edge in scenario.edges:
        xy, z = _road_geometry(edge, scenario)
        segments = np.stack([xy[:-1], xy[1:]], axis=1)
        axis.add_collection(LineCollection(segments, colors=cmap(norm((z[:-1] + z[1:]) / 2.0)), linewidths=2.0, zorder=3))
        if edge.key in blocked:
            axis.plot(xy[:, 0], xy[:, 1], color="#111111", linewidth=3.2, zorder=4)
    for node_id, point in scenario.nodes.items():
        axis.scatter(point.x, point.y, s=12, color="#202020", edgecolor="white", linewidth=0.35, zorder=5)
        axis.text(point.x + 0.12, point.y + 0.10, node_id, fontsize=4.8, color="#202020", zorder=6)
    for zone in scenario.no_fly_zones:
        axis.add_patch(
            Polygon(
                [(point.x, point.y) for point in zone.vertices],
                closed=True,
                facecolor="#d95f59",
                edgecolor="#8f2f2b",
                alpha=0.35,
                hatch="//",
                zorder=2,
            )
        )
    _draw_task_markers(axis, scenario, set())
    overview_handles = []  # 带具体平台编号的图例句柄。
    axis.set_title(f"{scenario.scenario_type}：曲线道路、节点、海拔等高线与断路\n{len(scenario.nodes)}个节点 · {len(scenario.edges)}条道路 · {len(scenario.cells)}项搜索 · {len(scenario.victims)}名待救人员")
    axis.set_xlabel("X / km")
    axis.set_ylabel("Y / km")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(False)
    axis.set_xlim(scenario.map_bounds[0], scenario.map_bounds[2])
    axis.set_ylim(scenario.map_bounds[1], scenario.map_bounds[3])
    axis.legend(handles=[Line2D([0], [0], color="#7f8c8d", linewidth=0.8, label="等高线"), Line2D([0], [0], color=cmap(norm((vmin + vmax) / 2.0)), linewidth=2.4, label="道路（全局海拔色标）"), Line2D([0], [0], color="#111111", linewidth=3.2, label="地图固定断路（黑色粗实线）"), Line2D([0], [0], color="#202020", marker="o", linewidth=0, label="道路节点")], loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8, framealpha=0.92)
    figure.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axis, label="海拔 / m", pad=0.02)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _save_figure_safely(figure, output_path)
    plt.close(figure)
    if terrain is not None:
        terrain.close()


def _route_geometry(scenario: Scenario, route: list[str] | tuple[str, ...]) -> list[tuple[float, float]]:
    """功能：按道路边曲线拼接 UGV 节点路线。
    参数：scenario 为场景，route 为连续道路节点编号。
    返回：去除重复端点后的曲线坐标序列。
    调用位置：UGV 路径图和地空分层图。
    """

    points: list[tuple[float, float]] = []
    edge_by_key = {edge.key: edge for edge in scenario.edges}
    for start, end in zip(route[:-1], route[1:]):
        edge = edge_by_key.get(tuple(sorted((start, end))))
        if edge is None:
            raise ValueError(f"车辆轨迹包含非道路节点对：{start}-{end}")
        if edge.blocked:
            raise ValueError(f"车辆轨迹经过地图固定断路：{start}-{end}")
        xy, _ = _road_geometry(edge, scenario)
        if edge.start != start:
            xy = xy[::-1]
        segment = [tuple(map(float, point)) for point in xy]
        if not points:
            points.extend(segment)
            continue
        next_points = np.asarray(segment, dtype=float)
        current_points = np.asarray(points, dtype=float)
        corner = np.asarray([scenario.nodes[start].x, scenario.nodes[start].y], dtype=float)
        incoming_length = float(np.linalg.norm(current_points[-1] - current_points[-2])) if len(current_points) > 1 else 0.0
        outgoing_length = float(np.linalg.norm(next_points[1] - next_points[0])) if len(next_points) > 1 else 0.0
        trim = min(0.06, incoming_length * 0.45, outgoing_length * 0.45)
        if trim > 1e-8 and len(current_points) > 1 and len(next_points) > 1:
            incoming_direction = (corner - current_points[-2]) / max(incoming_length, 1e-9)
            outgoing_direction = (next_points[1] - corner) / max(outgoing_length, 1e-9)
            entry = corner - incoming_direction * trim
            exit_point = corner + outgoing_direction * trim
            points.pop()
            points.append((float(entry[0]), float(entry[1])))
            for fraction in np.linspace(0.0, 1.0, 10)[1:-1]:
                curve = (1 - fraction) ** 2 * entry + 2 * (1 - fraction) * fraction * corner + fraction**2 * exit_point
                points.append((float(curve[0]), float(curve[1])))
            points.append((float(exit_point[0]), float(exit_point[1])))
            points.extend(tuple(map(float, point)) for point in next_points[1:])
        else:
            points.extend(segment[1:])
    if not points and route:
        points = [(scenario.nodes[node].x, scenario.nodes[node].y) for node in route]
    return points


def _road_geometry(edge: object, scenario: Scenario) -> tuple[np.ndarray, np.ndarray]:
    """功能：返回道路曲线坐标和逐点海拔，旧场景退化为端点直线。"""
    geometry = getattr(edge, "geometry_km", ())
    elevation = getattr(edge, "elevation_m", ())
    if geometry:
        xy = np.asarray(geometry, dtype=float)
        z = np.asarray(elevation if elevation else np.zeros(len(xy)), dtype=float)
        return xy, z
    start, end = scenario.nodes[edge.start], scenario.nodes[edge.end]
    return np.asarray([[start.x, start.y], [end.x, end.y]], dtype=float), np.zeros(2, dtype=float)


def save_map_only(
    scenario: Scenario,
    output_path: Path,
    terrain_root: Path = TERRAIN_DIR,
    blocked_edges: set[tuple[str, str]] | None = None,
    *,
    title: str | None = None,
    footer: str | None = None,
    contour_smoothing_km: float = 0.0,
) -> None:
    """功能：绘制仅地图视图；背景使用等高线，道路使用全局海拔颜色并保留断路标识。"""
    _configure_fonts()
    terrain_path = _terrain_file(scenario, terrain_root)
    terrain = np.load(terrain_path) if terrain_path and terrain_path.exists() else None
    if scenario.elevation_range_m:
        vmin, vmax = scenario.elevation_range_m
    elif terrain is not None:
        vmin = float(np.nanmin(terrain["elevation_m"]))
        vmax = float(np.nanmax(terrain["elevation_m"]))
    else:
        values = [value for edge in scenario.edges for value in edge.elevation_m]
        vmin, vmax = (min(values), max(values)) if values else (0.0, 1.0)
    norm = Normalize(vmin=vmin, vmax=max(vmax, vmin + 1e-6))
    cmap = plt.get_cmap("turbo")
    figure, axis = plt.subplots(figsize=(11, 7), dpi=180)
    if terrain is not None:
        x_grid, y_grid, elevation = _terrain_contour_grid(terrain)
        if contour_smoothing_km:
            # 仅平滑显示用网格，保留道路海拔和色标范围。
            for axis_index, coords in enumerate((y_grid, x_grid)):
                sigma = contour_smoothing_km / np.median(np.diff(coords))
                radius = int(np.ceil(3 * sigma))
                offsets = np.arange(-radius, radius + 1)
                kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
                kernel /= kernel.sum()
                elevation = np.apply_along_axis(
                    lambda values: np.convolve(np.pad(values, radius, mode="edge"), kernel, mode="valid"),
                    axis_index, elevation,
                )
        levels = np.linspace(vmin, vmax, 18)
        axis.contour(x_grid, y_grid, elevation, levels=levels, colors="#7f8c8d", linewidths=0.45, alpha=0.75, zorder=1)
    blocked = scenario.blocked_edges
    if blocked_edges is not None and {tuple(sorted(edge)) for edge in blocked_edges} != blocked:
        raise ValueError("绘图阻断集合与地图原数据不一致")
    road_handle = None
    blocked_handle = None
    for edge in scenario.edges:
        xy, z = _road_geometry(edge, scenario)
        segments = np.stack([xy[:-1], xy[1:]], axis=1)
        colors = cmap(norm((z[:-1] + z[1:]) / 2.0))
        collection = LineCollection(segments, colors=colors, linewidths=2.1, zorder=3)
        axis.add_collection(collection)
        if edge.key in blocked:
            line, = axis.plot(xy[:, 0], xy[:, 1], color="#111111", linewidth=3.2, zorder=4)
            blocked_handle = line
        if road_handle is None:
            road_handle = Line2D([0], [0], color=cmap(norm((vmin + vmax) / 2.0)), linewidth=2.5, label="道路（全局海拔色标）")
    contour_handle = Line2D([0], [0], color="#7f8c8d", linewidth=0.8, label="等高线")
    handles = [contour_handle, road_handle or Line2D([0], [0], color="#4472c4", label="道路（全局海拔色标）")]
    if blocked_handle is not None:
        handles.append(Line2D([0], [0], color="#111111", linewidth=3.2, label="地图固定断路（黑色粗实线）"))
    for node_id, point in scenario.nodes.items():
        axis.scatter(point.x, point.y, s=13, color="#202020", edgecolor="white", linewidth=0.4, zorder=5)
        axis.annotate(node_id, (point.x, point.y), xytext=(2, 2), textcoords="offset points", fontsize=4.8, color="#202020", zorder=6)
    handles.append(Line2D([0], [0], marker="o", color="#202020", markeredgecolor="white", linewidth=0, markersize=5, label="道路节点"))
    legend = axis.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8, framealpha=0.92)
    figure.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axis, label="海拔 / m", pad=0.02)
    axis.set_title(title or f"{scenario.scenario_type}：随机曲线道路与地形等高线")
    axis.set_xlabel("X / km")
    axis.set_ylabel("Y / km")
    axis.set_xlim(scenario.map_bounds[0], scenario.map_bounds[2])
    axis.set_ylim(scenario.map_bounds[1], scenario.map_bounds[3])
    axis.set_aspect("equal", adjustable="box")
    axis.grid(False)
    figure.tight_layout()
    if footer:
        figure.canvas.draw()
        legend_bottom = legend.get_window_extent().transformed(figure.transFigure.inverted()).y0
        figure.text(0.5, legend_bottom - 0.015, footer, ha="center", va="top",
                    fontsize=8, linespacing=1.45, color="#344451")
    _save_figure_safely(figure, output_path)
    plt.close(figure)
    if terrain is not None:
        terrain.close()


def city_map_footer(scenario: Scenario, source: dict) -> str:
    """功能：根据城市场景和来源元数据生成地图底部图注。
    参数：scenario 为城市场景，source 为场景来源元数据。
    返回：含地图范围、四角经纬度和来源网站的多行文本。
    调用位置：城市地图绘图和图注更新。
    """
    city_en = "Cologne" if source["city_name"] == "Koeln" else source["city_name"]
    xmin, ymin, xmax, ymax = scenario.map_bounds
    sw, se, ne, nw = [
        f"({lon:.5f}°, {lat:.5f}°)" for lon, lat in source["crop_corners_wgs84_lon_lat"]
    ]
    roads = urlsplit(source["extract_url"])
    terrain = urlsplit(source["elevation"]["reference_url"])
    return "\n".join((
        f'{source["city"]} / {city_en}    ｜    东西宽 {xmax - xmin:.3f} km × 南北长 {ymax - ymin:.3f} km',
        f"地图选取范围（WGS84，经度、纬度）    西南 {sw}    东南 {se}",
        f"西北 {nw}    东北 {ne}",
        f"道路来源    {roads.netloc}{roads.path}    ｜    © OpenStreetMap contributors",
        f"高程来源    {terrain.netloc}{terrain.path}    ｜    Copernicus GLO-30",
    ))


def save_city_map_only(scenario: Scenario, output_path: Path, source: dict) -> None:
    """功能：按基准地图样式绘制城市道路、高程、节点与固定断路。
    参数：scenario 为带地形的城市场景，output_path 为图片路径，source 为场景来源元数据。
    返回：无，写入 PNG。
    调用位置：城市地形构建和场景图重绘。
    """
    save_map_only(
        scenario,
        output_path,
        title=f"{scenario.name}｜路网与地形等高线",
        footer=city_map_footer(scenario, source),
        contour_smoothing_km=0.18,
    )


def _energy_at_time(history: list[list[float]] | list[tuple[float, float]], time_min: float) -> float:
    """功能：按相邻采样点线性插值查询指定时刻的 UAV 剩余电量。
    参数：history 为时间与电量序列，time_min 为查询时刻。
    返回：指定时刻的插值剩余电量，单位 Wh。
    调用位置：调度图和动态轨迹图。
    """

    if not history:
        return 0.0
    ordered = sorted((float(item[0]), float(item[1])) for item in history)
    times = np.asarray([item[0] for item in ordered], dtype=float)
    energies = np.asarray([item[1] for item in ordered], dtype=float)
    return float(np.interp(float(time_min), times, energies))


def _ugv_energy_histories(result: dict[str, object]) -> dict[str, list[tuple[float, float]]]:
    """功能：从道路移动事件累计每辆 UGV 的实际牵引耗能。
    参数：result 为包含 ugv_move 事件的仿真结果。
    返回：UGV编号到（时刻、累计实际耗能Wh）序列的映射。
    调用位置：每场景 UAV-UGV 能量曲线图。
    """

    histories: dict[str, list[tuple[float, float]]] = {}
    moves = sorted(
        (event for event in result["events"] if event.get("event") == "ugv_move"),
        key=lambda event: (str(event.get("actor", "")), float(event["time_min"])),
    )
    for event in moves:
        ugv_id = str(event["actor"])
        history = histories.setdefault(ugv_id, [(0.0, 0.0)])
        history.append((float(event["time_min"]), history[-1][1] + float(event.get("actual_energy_wh", 0.0))))
    return histories


def _save_energy(result: dict[str, object], output_path: Path) -> None:
    """功能：绘制各 UAV 剩余电量和各 UGV 累计实际耗能。
    参数：result 为仿真结果，output_path 为图片路径。
    返回：无。
    调用位置：save_figures 和 save_test_visualizations。
    """

    figure, axes = plt.subplots(2, 1, figsize=(12, 8), dpi=160, sharex=True)  # 空地平台能量时间序列画布。
    # history 的每个元素为（任务时刻 min，剩余电量 Wh）。
    for index, (uav_id, history) in enumerate(result["uav_energy_history"].items()):
        axes[0].plot([item[0] for item in history], [item[1] for item in history], linewidth=1.8, marker="o", markersize=2.5, color=_UAV_COLORS[index % len(_UAV_COLORS)], label=uav_id)
    reserve_wh = float(result["uav_reserve_wh"])  # 所有 UAV 必须保持的安全储备电量，单位 Wh。
    axes[0].axhline(reserve_wh, color="#c0392b", linestyle="--", linewidth=1.2, label=f"安全储备 {reserve_wh:g} Wh")
    axes[0].set_title("UAV 剩余能量（下降为任务/悬停耗能，上升为车辆充电）")
    axes[0].set_ylabel("剩余能量 / Wh")
    axes[0].legend(ncol=4, fontsize=8, loc="upper right")
    ugv_histories = _ugv_energy_histories(result)
    for index, (ugv_id, history) in enumerate(sorted(ugv_histories.items())):
        axes[1].plot([item[0] for item in history], [item[1] for item in history], linewidth=2.0, marker="o", markersize=2.5, color=_UGV_COLORS[index % len(_UGV_COLORS)], label=f"{ugv_id} 累计实际耗能")
    axes[1].set_title("UGV 累计实际行驶耗能（模型未定义 UGV 电池容量，不能换算剩余电量）")
    axes[1].set_xlabel("任务时间 / min")
    axes[1].set_ylabel("累计实际耗能 / Wh")
    axes[1].legend(ncol=3, fontsize=8, loc="upper left")
    for axis in axes:
        axis.grid(True, linestyle=":", alpha=0.4)
    figure.suptitle("UAV 与 UGV 能量水平")
    figure.tight_layout()
    _save_figure_safely(figure, output_path)
    plt.close(figure)


def _save_schedule(result: dict[str, object], output_path: Path) -> None:
    """功能：绘制 UAV 任务、车辆会合充电和剩余能量联合调度图。
    参数：result 为仿真结果，output_path 为图片路径。
    返回：无。
    调用位置：save_figures。
    """

    uav_ids = sorted(result["uav_energy_history"])  # 甘特图纵轴上的 UAV 编号顺序。
    row_index = {uav_id: index for index, uav_id in enumerate(uav_ids)}  # UAV 编号到纵轴行号的映射。
    figure, axes = plt.subplots(3, 1, figsize=(16, 13), dpi=140, gridspec_kw={"height_ratios": [2.5, 1.3, 1.4]})
    axis, energy_axis, round_axis = axes
    mission_time = float(result["mission_time_min"])
    uav_speed_kmh = float(result.get("uav_speed_kmh", 36.0))
    for uav_id in uav_ids:
        events = sorted(
            (event for event in result["events"] if event.get("actor") == uav_id),
            key=lambda event: (float(event["time_min"]), str(event["event"])),
        )
        primary_intervals: list[tuple[float, float, str, str, str]] = []
        hover_intervals: list[tuple[float, float, str]] = []
        for event in events:
            end = float(event["time_min"])
            event_type = event["event"]
            if event_type == "uav_search":
                duration = float(event.get("distance_km", 0.0)) / max(uav_speed_kmh, 0.1) * 60.0 + float(event.get("inspection_delay_min", 0.0))
                primary_intervals.append((max(0.0, end - duration), end, "#3b82a0", "飞行与搜索", str(event.get("cell_id", "搜索"))))
            elif event_type == "uav_reposition":
                duration = float(event.get("recovery_minutes", float(event.get("distance_km", 0.0)) / max(uav_speed_kmh, 0.1) * 60.0 + float(event.get("hover_wait_min", 0.0)) + 0.3))
                primary_intervals.append((max(0.0, end - duration), end, "#009e73", "返车回收", f"回收→{event.get('ugv_id', '')}"))
            elif event_type == "uav_hover_wait":
                start = max(0.0, end - float(event.get("wait_minutes", 0.0)))
                hover_intervals.append((start, end, f"悬停等{event.get('ugv_id', '')}"))
            elif event_type == "uav_charge":
                start = max(0.0, end - float(event.get("charge_minutes", 0.0)))
                primary_intervals.append((start, end, "#e6a23c", "在 UGV 上充电", f"充电@{event.get('ugv_id', '')}"))
        primary_intervals.sort(key=lambda item: (item[0], item[1]))
        cursor = 0.0
        for start, end, color, legend_label, label in primary_intervals:
            if start > cursor + 0.05:
                axis.barh(row_index[uav_id], start - cursor, left=cursor, height=0.52, color="#c8cdd2", edgecolor="white", linewidth=0.4, label="待命/随车")
            duration = max(0.01, end - start)
            axis.barh(row_index[uav_id], duration, left=start, height=0.52, color=color, edgecolor="white", linewidth=0.5, label=legend_label)
            if duration >= 3.0:
                axis.text(start + duration / 2.0, row_index[uav_id], label, ha="center", va="center", fontsize=6.2, color="white" if color not in {"#e6a23c", "#c8cdd2"} else "#3b2b12", clip_on=True)
            cursor = max(cursor, end)
        if cursor < mission_time - 0.05:
            axis.barh(row_index[uav_id], mission_time - cursor, left=cursor, height=0.52, color="#c8cdd2", edgecolor="white", linewidth=0.4, label="待命/随车")
        for start, end, label in hover_intervals:
            duration = max(0.01, end - start)
            axis.barh(row_index[uav_id], duration, left=start, height=0.22, color="#9467bd", edgecolor="white", linewidth=0.3, label="等待车辆悬停")
            if duration >= 1.0:
                axis.text(start + duration / 2.0, row_index[uav_id], label, ha="center", va="center", fontsize=5.5, color="white", clip_on=True)
    vehicle_ids = sorted(result.get("ugv_routes", {}))
    for index, vehicle_id in enumerate(vehicle_ids, start=len(uav_ids)):
        axis.barh(index, mission_time, color="#eceff1", height=0.52)
        for event in result["events"]:
            if event.get("actor") == vehicle_id and event["event"] == "ugv_move":
                end, duration = float(event["time_min"]), float(event["travel_time_min"])
                axis.barh(index, duration, left=end-duration, height=0.52, color="#245b8a", label="UGV 行驶", edgecolor="white", linewidth=0.3)
            if event.get("ugv_id") == vehicle_id and event["event"] == "uav_charge":
                end, duration = float(event["time_min"]), float(event["charge_minutes"])
                axis.barh(index, duration, left=end-duration, height=0.52, color="#e6a23c", label="在 UGV 上充电")
    axis.set_yticks(range(len(uav_ids) + len(vehicle_ids)), labels=[f"▲ {key}" for key in uav_ids] + [f"■ {key}" for key in vehicle_ids])
    axis.set_title("地空协同调度：搜索、独立回收、部分充电与车辆行驶", pad=35)
    axis.set_xlabel("绝对任务时间 / min")
    axis.grid(True, axis="x", linestyle=":", alpha=0.4)
    handles, labels = axis.get_legend_handles_labels()  # 绘图调用产生的全部图例对象及文字。
    unique = dict(zip(labels, handles))  # 按文字去重后的甘特图图例。
    axis.legend(unique.values(), unique.keys(), loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4, fontsize=8)
    for index, (uav_id, history) in enumerate(result["uav_energy_history"].items()):
        energy_axis.plot([item[0] for item in history], [item[1] for item in history], linewidth=1.7, marker="o", markersize=2.2, color=_UAV_COLORS[index % len(_UAV_COLORS)], label=uav_id)
    reserve_wh = float(result["uav_reserve_wh"])
    energy_axis.axhline(reserve_wh, color="#c0392b", linestyle="--", linewidth=1.1, label=f"储备 {reserve_wh:g} Wh")
    energy_axis.set_xlabel("绝对任务时间 / min")
    energy_axis.set_ylabel("UAV 剩余电量 / Wh")
    energy_axis.set_title("同一时间轴上的 UAV 剩余电量")
    energy_axis.grid(True, linestyle=":", alpha=0.4)
    energy_axis.legend(ncol=4, fontsize=7.5, loc="upper right")
    rounds = result.get("round_metrics", [])
    x = np.arange(len(rounds))
    bottom = np.zeros(len(rounds))
    for key, label, color in (("recovery_time_min", "回收耗时", "#009e73"), ("charging_time_min", "充电时长", "#e6a23c"), ("ugv_travel_time_min", "UGV 行驶", "#245b8a")):
        values = np.asarray([float(row.get(key, 0)) for row in rounds])
        round_axis.bar(x, values, bottom=bottom, color=color, label=label)
        bottom += values
    coverage_axis = round_axis.twinx()
    coverage_axis.plot(x, [row.get("new_cells", 0) for row in rounds], "o-", color="#c0392b", markersize=3, label="新增覆盖")
    coverage_axis.set_ylabel("新增覆盖数 / 项")
    tick_indices = list(range(0, len(rounds), max(1, len(rounds)//12)))
    round_axis.set_xticks(tick_indices, labels=[f"{rounds[i]['round']}\n{rounds[i].get('plan_types', '')}" for i in tick_indices], fontsize=6)
    round_axis.set(xlabel="滚动轮次 / 当轮计划类型", ylabel="完成事件的动作累计时长 / min", title="每轮新增覆盖与支持动作（并发动作时长不能相加作为墙钟时间）")
    handles, labels = round_axis.get_legend_handles_labels()
    h2, l2 = coverage_axis.get_legend_handles_labels()
    round_axis.legend(handles + h2, labels + l2, ncol=4, fontsize=8)
    figure.tight_layout()
    _save_figure_safely(figure, output_path)
    plt.close(figure)


def _draw_task_markers(axis: object, scenario: Scenario, covered_cells: set[str] | None = None) -> None:
    """功能：绘制区域覆盖任务、检查点和待搜救人员标记。
    参数：axis 为 matplotlib 坐标轴，scenario 为场景，covered_cells 为已覆盖单元集合。
    返回：无，任务标记直接绘制到 axis。
    调用位置：静态地图、路径图和动画帧绘制。
    """

    covered = covered_cells or set()  # 已完成任务编号；未提供时按全部未覆盖绘制。
    for cell in scenario.cells:
        if cell.is_coverage:
            color = "#2f9e73" if cell.cell_id in covered else "#f2c14e"  # 已覆盖为绿色，待执行为黄色。
            if cell.coverage_path:
                # 分段直接显示真实扫掠线，不能以移动后的子段中心重复绘制整块矩形。
                axis.plot([p.x for p in cell.coverage_path], [p.y for p in cell.coverage_path],
                          color=color, linewidth=1.5, alpha=0.65, zorder=3)
                continue
            axis.add_patch(
                Rectangle(
                    (cell.center.x - cell.width_km / 2.0, cell.center.y - cell.height_km / 2.0),
                    cell.width_km,
                    cell.height_km,
                    facecolor=color,
                    edgecolor="#5d6d7e",
                    alpha=0.22,
                    linewidth=0.8,
                    zorder=3,
                )
            )
        else:
            color = "#2f9e73" if cell.cell_id in covered else "#f2c14e"  # 检查点按完成状态设置颜色。
            axis.scatter(cell.center.x, cell.center.y, marker="P", s=52, color=color, edgecolor="white", linewidth=0.5, zorder=4)
    for victim_id, point in scenario.victims.items():
        axis.scatter(point.x, point.y, marker="*", s=170, color="#c2185b", edgecolor="white", linewidth=0.8, zorder=7)
        axis.text(point.x + 0.12, point.y + 0.12, victim_id, fontsize=8, zorder=8)


def _add_scene_legend(axis: object, include_ugv: bool = True, include_uav: bool = True, extra_handles: list[object] | None = None) -> None:
    """功能：添加说明道路、障碍、禁飞区、任务和人员的统一图例。
    参数：axis 为 matplotlib 坐标轴，include_ugv/include_uav 控制平台图例，extra_handles 为编号图例。
    返回：无，图例直接添加到 axis。
    调用位置：所有最终任务图和动态动画。
    """

    handles = [  # 静态道路、障碍、禁飞区、任务和人员的基础图例。
        Line2D([0], [0], color="#b0b7bd", linewidth=2, label="道路（全局海拔色标）"),
        Line2D([0], [0], color="#111111", linewidth=3.2, label="地图固定断路（黑色粗实线）"),
        Patch(facecolor="#d95f59", edgecolor="#8f2f2b", hatch="//", alpha=0.30, label="禁飞区"),
        Patch(facecolor="#f2c14e", edgecolor="#5d6d7e", alpha=0.35, label="区域覆盖任务"),
        Line2D([0], [0], marker="P", color="none", markerfacecolor="#f2c14e", markeredgecolor="white", markersize=8, label="检查点任务"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#c2185b", markeredgecolor="white", markersize=11, label="待搜救人员"),
    ]
    if include_ugv:
        handles.append(Line2D([0], [0], color=_UGV_COLORS[0], linewidth=3, marker="o", label="UGV（仅道路移动/充电）"))
    if include_uav:
        handles.append(Line2D([0], [0], color=_UAV_COLORS[0], linewidth=2.5, label="UAV（区域/检查点检测）"))
    if extra_handles:
        handles.extend(extra_handles)
    axis.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2 if axis.figure.get_figwidth() > 12 else 3, fontsize=7.5, framealpha=0.92)


def _draw_static_scene(axis: object, scenario: Scenario, show_cells: bool = True, show_victims: bool = True) -> None:
    """功能：在坐标轴上绘制道路、禁飞区和搜索单元背景。
    参数：axis 为 matplotlib 坐标轴，scenario 为静态场景，show_cells 控制搜索点。
    返回：无，背景图层直接绘制到 axis。
    调用位置：最终结果的多种路径视图。
    """

    terrain_path = _terrain_file(scenario)
    vmin, vmax = scenario.elevation_range_m or (0.0, 1800.0)
    norm, cmap = Normalize(vmin, vmax), plt.get_cmap("turbo")
    if terrain_path and terrain_path.exists():
        with np.load(terrain_path) as terrain:
            axis.contour(*_terrain_contour_grid(terrain), levels=np.linspace(vmin, vmax, 18), colors="#8b959b", linewidths=0.4, alpha=0.55, zorder=0)
    for edge in scenario.edges:
        xy, elevation = _road_geometry(edge, scenario)
        segments = np.stack([xy[:-1], xy[1:]], axis=1)
        axis.add_collection(LineCollection(segments, colors=cmap(norm((elevation[:-1] + elevation[1:]) / 2.0)), linewidths=1.0, alpha=0.65, zorder=1))
        if edge.blocked:
            axis.plot(xy[:, 0], xy[:, 1], color="#111111", linewidth=3.2, zorder=3)
    for node_id, point in scenario.nodes.items():
        axis.scatter(point.x, point.y, s=10, color="#202020", edgecolor="white", linewidth=0.3, zorder=4)
        axis.annotate(node_id, (point.x, point.y), xytext=(2, 2), textcoords="offset points", fontsize=4.5, zorder=5)
    axis.figure.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axis, label="海拔 / m", pad=0.02, shrink=0.8)
    for zone in scenario.no_fly_zones:
        axis.add_patch(
            Polygon(
                [(point.x, point.y) for point in zone.vertices],
                closed=True,
                facecolor="#d95f59",
                edgecolor="#8f2f2b",
                alpha=0.26,
                hatch="//",
                zorder=2,
            )
        )
    if show_cells:
        _draw_task_markers(axis, scenario, set())
    elif show_victims:
        for victim_id, point in scenario.victims.items():
            axis.scatter(point.x, point.y, marker="*", s=170, color="#c2185b", edgecolor="white", linewidth=0.8, zorder=7)
            axis.text(point.x + 0.12, point.y + 0.12, victim_id, fontsize=8, zorder=8)
    axis.set_aspect("equal", adjustable="box")
    axis.grid(True, linestyle=":", alpha=0.30)
    axis.set_xlabel("X / km")
    axis.set_ylabel("Y / km")


def _save_ugv_paths(scenario: Scenario, result: dict[str, object], output_path: Path) -> None:
    """功能：绘制 UGV 固定道路路径、阻断边和在线重规划轨迹。
    参数：scenario、result 为场景和仿真结果，output_path 为图片路径。
    返回：无，写入 UGV 专用路径图。
    调用位置：save_final_visualizations。
    """

    figure, axis = plt.subplots(figsize=(11, 7), dpi=170)  # UGV 专用路径图画布及坐标轴。
    _draw_static_scene(axis, scenario, show_cells=True)
    blocked = {tuple(sorted(edge)) for edge in result["hidden_obstacles"]}  # 需要叠加为黑色粗实线的固定断路。
    for edge in scenario.edges:
        if tuple(sorted((edge.start, edge.end))) not in blocked:
            continue
        xy, _ = _road_geometry(edge, scenario)
        axis.plot(xy[:, 0], xy[:, 1], color="#111111", linewidth=3.6, zorder=4)
    for index, ugv in enumerate(scenario.ugvs):
        color = _UGV_COLORS[index % len(_UGV_COLORS)]  # 当前 UGV 的显示颜色。
        route_points = _route_geometry(scenario, result["ugv_routes"][ugv.ugv_id])
        points = [Point(*point) for point in route_points]  # 当前 UGV 实际通过的道路曲线坐标。
        if len(points) >= 2:
            axis.plot([point.x for point in points], [point.y for point in points], color=color, linewidth=3.0, label=ugv.ugv_id, zorder=5)
        elif points:
            axis.scatter(points[0].x, points[0].y, color=color, marker="o", s=45, label=ugv.ugv_id, zorder=5)
        if points:
            axis.scatter(points[0].x, points[0].y, color=color, marker="D", s=65, edgecolor="white", zorder=6)
            axis.scatter(points[-1].x, points[-1].y, color=color, marker="X", s=70, edgecolor="white", zorder=6)
    axis.set_title("UGV 固定道路路径与在线重规划")
    _add_scene_legend(
        axis,
        include_ugv=False,
        include_uav=False,
        extra_handles=[
            Line2D([0], [0], color=_UGV_COLORS[index % len(_UGV_COLORS)], linewidth=3, marker="o", label=f"{ugv.ugv_id}（仅道路移动/充电）")
            for index, ugv in enumerate(scenario.ugvs)
        ],
    )
    figure.tight_layout()
    _save_figure_safely(figure, output_path)
    plt.close(figure)


def _save_uav_paths(scenario: Scenario, result: dict[str, object], output_path: Path) -> None:
    """功能：绘制各 UAV 的连续空中航迹、起终点和禁飞多边形。
    参数：scenario、result 为场景和仿真结果，output_path 为图片路径。
    返回：无，写入 UAV 专用路径图。
    调用位置：save_final_visualizations。
    """

    figure, axis = plt.subplots(figsize=(11, 7), dpi=170)  # UAV 专用路径图画布及坐标轴。
    _draw_static_scene(axis, scenario, show_cells=True)
    for index, (uav_id, raw_points) in enumerate(result["uav_paths"].items()):
        color = _UAV_COLORS[index % len(_UAV_COLORS)]  # 当前 UAV 的显示颜色。
        if not raw_points:
            continue
        points = [(float(item[0]), float(item[1])) for item in raw_points]  # 转为数值二元组后的累计航迹。
        axis.plot([point[0] for point in points], [point[1] for point in points], color=color, linewidth=2.2, label=uav_id, zorder=5)
        axis.scatter(points[0][0], points[0][1], color=color, marker="o", s=50, edgecolor="white", zorder=6)
        axis.scatter(points[-1][0], points[-1][1], color=color, marker="X", s=65, edgecolor="white", zorder=6)
        for first, second in zip(points[:-1:3], points[1::3]):
            axis.annotate("", xy=second, xytext=first, arrowprops={"arrowstyle": "->", "color": color, "lw": 0.9, "alpha": 0.75})
    axis.set_title("UAV 连续空中路径与禁飞区绕行")
    _add_scene_legend(
        axis,
        include_ugv=False,
        include_uav=False,
        extra_handles=[
            Line2D([0], [0], color=_UAV_COLORS[index % len(_UAV_COLORS)], linewidth=2.5, label=f"{uav_id}（区域/检查点检测）")
            for index, uav_id in enumerate(result["uav_paths"])
        ],
    )
    figure.tight_layout()
    _save_figure_safely(figure, output_path)
    plt.close(figure)


def _save_layered_paths(scenario: Scenario, result: dict[str, object], output_path: Path) -> None:
    """功能：用左右分层视图同时展示地面和空中协同路径。
    参数：scenario、result 为场景和仿真结果，output_path 为图片路径。
    返回：无，写入地空分层路径图。
    调用位置：save_final_visualizations。
    """

    figure, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=170, sharex=False, sharey=False)  # 左右分别为地面层和空中层。
    _draw_static_scene(axes[0], scenario, show_cells=True)
    _draw_static_scene(axes[1], scenario, show_cells=True)
    for index, ugv in enumerate(scenario.ugvs):
        color = _UGV_COLORS[index % len(_UGV_COLORS)]  # 当前 UGV 的显示颜色。
        route_points = _route_geometry(scenario, result["ugv_routes"][ugv.ugv_id])
        points = [Point(*point) for point in route_points]  # 当前 UGV 道路曲线轨迹点。
        if points:
            axes[0].plot([point.x for point in points], [point.y for point in points], color=color, linewidth=3.0, label=ugv.ugv_id, zorder=5)
    for index, (uav_id, raw_points) in enumerate(result["uav_paths"].items()):
        color = _UAV_COLORS[index % len(_UAV_COLORS)]  # 当前 UAV 的显示颜色。
        if raw_points:
            axes[1].plot([item[0] for item in raw_points], [item[1] for item in raw_points], color=color, linewidth=2.0, label=uav_id, zorder=5)
    axes[0].set_title("地面层：UGV 道路路径")
    axes[1].set_title("空中层：UAV 覆盖航迹")
    _add_scene_legend(
        axes[0],
        include_ugv=False,
        include_uav=False,
        extra_handles=[
            Line2D([0], [0], color=_UGV_COLORS[index % len(_UGV_COLORS)], linewidth=3, marker="o", label=f"{ugv.ugv_id}（仅道路移动/充电）")
            for index, ugv in enumerate(scenario.ugvs)
        ],
    )
    _add_scene_legend(
        axes[1],
        include_ugv=False,
        include_uav=False,
        extra_handles=[
            Line2D([0], [0], color=_UAV_COLORS[index % len(_UAV_COLORS)], linewidth=2.5, label=f"{uav_id}（区域/检查点检测）")
            for index, uav_id in enumerate(result["uav_paths"])
        ],
    )
    figure.suptitle("三层规划执行结果：地空路径分层展示")
    figure.tight_layout()
    _save_figure_safely(figure, output_path)
    plt.close(figure)


def _polyline_length(points: list[tuple[float, float]]) -> float:
    """功能：计算二维折线长度。
    参数：points 为坐标二元组列表。
    返回：折线长度，单位 km。
    调用位置：路径长度对比图的数据准备。
    """

    return sum(((first[0] - second[0]) ** 2 + (first[1] - second[1]) ** 2) ** 0.5 for first, second in zip(points[:-1], points[1:]))


def _save_path_comparison(scenario: Scenario, result: dict[str, object], output_path: Path) -> None:
    """功能：比较 UGV 道路累计长度和 UAV 空中累计长度。
    参数：scenario、result 为场景和仿真结果，output_path 为图片路径。
    返回：无，写入路径长度柱状图。
    调用位置：save_final_visualizations。
    """

    labels: list[str] = []  # 柱状图横轴的平台编号。
    lengths: list[float] = []  # 与平台编号对应的累计路径长度，单位 km。
    colors: list[str] = []  # 与平台编号对应的柱体颜色。
    edge_lengths = {edge.key: edge.length_km for edge in scenario.edges}
    for index, ugv in enumerate(scenario.ugvs):
        route = result["ugv_routes"][ugv.ugv_id]
        total = sum(edge_lengths[tuple(sorted((first, second)))] for first, second in zip(route[:-1], route[1:]))  # 按实际道路曲线弧长统计，不能用节点直线距离替代。
        labels.append(ugv.ugv_id)
        lengths.append(total)
        colors.append(_UGV_COLORS[index % len(_UGV_COLORS)])
    for index, (uav_id, raw_points) in enumerate(result["uav_paths"].items()):
        labels.append(uav_id)
        lengths.append(_polyline_length([(float(item[0]), float(item[1])) for item in raw_points]))
        colors.append(_UAV_COLORS[index % len(_UAV_COLORS)])
    figure, axis = plt.subplots(figsize=(10, 5.5), dpi=170)  # 地空平台里程对比画布及坐标轴。
    bars = axis.bar(labels, lengths, color=colors)  # 用于添加数值标签的柱状图对象。
    axis.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    axis.set_title(f"{len(scenario.ugvs)} 辆 UGV / {len(result['uav_paths'])} 架 UAV 累计路径长度对比")
    axis.set_ylabel("路径长度 / km")
    axis.grid(True, axis="y", linestyle=":", alpha=0.35)
    axis.legend(
        handles=_platform_legend_handles(scenario, result),
        loc="upper right",
        ncol=2,
        fontsize=8,
        framealpha=0.92,
    )
    figure.tight_layout()
    _save_figure_safely(figure, output_path)
    plt.close(figure)


def _save_metric_dashboard(scenario: Scenario, result: dict[str, object], output_path: Path) -> None:
    """功能：汇总覆盖率、人员、障碍、时间和求解工作量指标。
    参数：result 为仿真结果，output_path 为图片路径。
    返回：无，写入单场景指标仪表板。
    调用位置：save_final_visualizations。
    """

    figure, axes = plt.subplots(2, 2, figsize=(11, 7), dpi=170)  # 四分区指标仪表板画布与坐标轴矩阵。
    coverage = float(result["coverage_ratio"]) * 100.0  # 搜索单元覆盖率，单位 %。
    found = len(result["victims_found"])  # 已发现人员数量。
    total_victims = max(1, len(scenario.victims))  # 场景人员总数，最小取 1 以避免除零。
    obstacle_values = [len(result["hidden_obstacles"]), len(result["discovered_obstacles"])]  # 隐藏和已发现障碍数量。
    labels = ["覆盖率", "人员发现率"]  # 完成率子图的两项指标名称。
    rates = [coverage, found / total_victims * 100.0]  # 与 labels 对应的百分比数值。
    bars = axes[0, 0].bar(labels, rates, color=["#2f9e73", "#c2185b"])  # 完成率柱状图对象。
    axes[0, 0].bar_label(bars, fmt="%.1f%%")
    axes[0, 0].set_ylim(0, 110)
    axes[0, 0].set_title("任务完成率")
    axes[0, 1].bar(["隐藏障碍", "已发现障碍"], obstacle_values, color=["#c0392b", "#e67e22"])
    axes[0, 1].set_title("道路障碍认知")
    time_names = ["人员全部发现", "搜索全部完成", "任务及回收完成"]
    time_values = [result.get("all_victims_found_time_min"), result.get("all_search_tasks_completed_time_min"), result.get("mission_completion_time_min")]
    bars = axes[1, 0].bar(time_names, [float(value) if value is not None else 0 for value in time_values], color=["#3b82a0", "#9467bd", "#2f9e73"])
    for bar, value in zip(bars, time_values):
        axes[1, 0].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), "未完成" if value is None else f"{value:.1f}", ha="center", va="bottom", fontsize=8)
    axes[1, 0].set_ylabel("时间 / min")
    axes[1, 0].set_title("任务完成时间（未完成不冒充为零分钟）")
    axes[1, 1].axis("off")
    violations = [float(event["raw_reserve_margin_wh"]) for event in result.get("events", [])
                  if event.get("event") == "uav_energy_trace" and float(event.get("raw_reserve_margin_wh", 0)) < 0]
    reserve_summary = f"原始储备超限 {len(violations)} 次"
    if violations:
        reserve_summary += f"，最大缺口 {-min(violations):.2f} Wh\n未截断最低电量 {float(result['uav_reserve_wh']) + min(violations):.2f} Wh"
    summary = "\n".join(  # 仪表板右下角显示的单场景文字摘要。
        [
            f"场景：{result['scenario_type']}",
            f"置信度：{float(result['confidence']):.2f}",
            f"覆盖率：{coverage:.1f}%",
            f"人员：{found} 个",
            f"人员全部发现：{'是' if result['all_victims_found'] else '否'}",
            f"记录最低 UAV 电量：{float(result['minimum_uav_energy_wh']):.2f} Wh",
            reserve_summary,
            f"当前仿真时长：{float(result['mission_time_min']):.2f} min",
            "人员全部发现：" + ("未完成" if result.get('all_victims_found_time_min') is None else f"{result['all_victims_found_time_min']:.2f} min"),
            "任务及回收完成：" + ("未完成" if result.get('mission_completion_time_min') is None else f"{result['mission_completion_time_min']:.2f} min"),
            f"规划实测耗时：{float(result['planning_cpu_ms']) / 1000:.2f} s",
        ]
    )
    axes[1, 1].text(0.05, 0.98, summary, va="top", fontsize=10, linespacing=1.5)
    for axis in axes.flat[:3]:
        axis.grid(True, axis="y", linestyle=":", alpha=0.30)
    figure.suptitle("最终任务结果指标仪表板")
    figure.tight_layout()
    _save_figure_safely(figure, output_path)
    plt.close(figure)


def _save_batch_performance(output_path: Path, *, batch_csv: Path = BATCH_CSV) -> None:
    """功能：绘制各场景任务时间、按需补能次数和最低电量对比。
    参数：output_path 为图片路径，批量 CSV 位于 out/batch。
    返回：无，找不到批量 CSV 时跳过绘图。
    调用位置：save_final_visualizations。
    """

    _configure_fonts()
    if not batch_csv.exists():
        return
    with batch_csv.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))  # 每个元素对应一个场景的字符串字段记录。
    if not rows:
        return
    labels = [row["scenario_file"].split("_", 1)[0] if not row["scenario_file"].startswith("osm_")
              else row["scenario_file"][:7] for row in rows]
    mission = [float(row["mission_time_min"]) for row in rows]  # 截止时间，不能替代未完成时间。
    found_times = [float(row["all_victims_found_time_min"]) if row["all_victims_found_time_min"] else np.nan for row in rows]
    completion_times = [float(row["mission_completion_time_min"]) if row["mission_completion_time_min"] else np.nan for row in rows]
    tasks = [int(row["search_task_count"]) for row in rows]
    charges = [int(row["charge_count"]) for row in rows]
    minimum_energy = [float(row["minimum_uav_energy_wh"]) for row in rows]
    x_values = np.arange(len(rows))
    figure, axes = plt.subplots(3, 1, figsize=(13, 9), dpi=170, sharex=True)  # 三项性能指标的纵向共享横轴子图。
    axes[0].bar(x_values - .18, found_times, width=.36, color="#3b82a0", label="全部人员发现")
    axes[0].bar(x_values + .18, completion_times, width=.36, color="#2f9e73", label="全部任务及回收")
    axes[0].plot(x_values, mission, color="#888888", marker=".", linestyle=":", label="仿真截止时刻")
    for index, (found, completed) in enumerate(zip(found_times, completion_times)):
        if np.isnan(found):
            axes[0].plot(index - .18, 0, marker="x", color="#3b82a0")
        if np.isnan(completed):
            axes[0].plot(index + .18, 0, marker="x", color="#2f9e73")
    axes[0].set_ylabel("时间 / min")
    axes[0].set_title("双时间指标：叉号表示未完成，灰线为运行截止时刻")
    axes[0].legend(loc="upper left", ncol=3, fontsize=8)
    axes[1].bar(x_values - 0.18, tasks, width=0.36, color="#2f9e73", label="搜索任务")
    axes[1].bar(x_values + 0.18, charges, width=0.36, color="#cf8745", label="按需充电")
    axes[1].set_ylabel("次数")
    axes[1].set_ylim(0, max(tasks + charges) * 1.3)
    axes[1].legend(loc="upper right")
    axes[2].bar(x_values, minimum_energy, color="#7875a6", label="记录最低电量")
    axes[2].plot(x_values, [float(row["uav_reserve_wh"]) for row in rows], color="#c0392b", linestyle="--", label="90 Wh 安全储备")
    violation_points = [(index, float(row["raw_minimum_uav_energy_wh"]), int(row["raw_reserve_violation_count"]))
                        for index, row in enumerate(rows)
                        if int(row.get("raw_reserve_violation_count") or 0) and row.get("raw_minimum_uav_energy_wh")]
    for point_index, (index, energy, count) in enumerate(violation_points):
        axes[2].plot(index, energy, marker="x", color="#c0392b", markersize=8,
                     label="未截断最低电量" if point_index == 0 else None)
        axes[2].annotate(f"{energy:.2f} Wh / {count} 次", (index, energy),
                         xytext=(0, -14 - 13 * (point_index % 2)),
                         textcoords="offset points", ha="center", color="#80251b", fontsize=8)
    axes[2].set_ylabel("剩余电量 / Wh")
    minimum_plot_energy = min((energy - 12 for _, energy, _ in violation_points), default=0)
    axes[2].set_ylim(min(0, minimum_plot_energy), max(minimum_energy) * 1.3)
    axes[2].set_xlabel("地图编号")
    if len(labels) > 12:
        axes[2].set_xticks(x_values, labels, rotation=35, ha="right")
    else:
        axes[2].set_xticks(x_values, labels)
    axes[2].legend(loc="upper right")
    for axis in axes:
        axis.grid(True, axis="y", linestyle=":", alpha=0.30)
    figure.suptitle("批量仿真：连续搜索与按需补能")
    figure.tight_layout()
    _save_figure_safely(figure, output_path)
    plt.close(figure)


def _save_scenario_contact_sheet(output_path: Path, *, labeled_paths: list[tuple[str, Path]] | None = None) -> None:
    """功能：把各场景缩略图合并为一张总览图。
    参数：output_path 为图片路径，缩略图来源为 out/batch/map_visualizations。
    返回：无，找不到缩略图时跳过绘图。
    调用位置：save_final_visualizations。
    """

    _configure_fonts()
    if labeled_paths is None:
        paths = sorted(BATCH_MAP_VIZ_DIR.glob("map_*/01_mission_result.png"))
        labeled_paths = [(path.parent.name[:24], path) for path in paths]
        if not labeled_paths:
            labeled_paths = [(path.stem[:18], path) for path in sorted(BATCH_MAP_DIR.glob("*.png"))]
    if not labeled_paths:
        return
    row_count = (len(labeled_paths) + 4) // 5
    figure, axes = plt.subplots(row_count, 5, figsize=(16, 3.5 * row_count), dpi=150, squeeze=False)
    for axis, (label, path) in zip(axes.flat, labeled_paths):
        with Image.open(path) as thumbnail:
            thumbnail.thumbnail((520, 400))
            axis.imshow(np.asarray(thumbnail))
        axis.set_title(label, fontsize=8)
        axis.axis("off")
    for axis in axes.flat[len(labeled_paths):]:
        axis.axis("off")
    figure.suptitle(f"{len(labeled_paths)} 张地图任务结果总览")
    figure.tight_layout()
    _save_figure_safely(figure, output_path)
    plt.close(figure)


def _motion_intervals(
    result: dict[str, object],
    actor_id: str,
    platform_type: str,
    path_length_km: float,
) -> list[tuple[float, float, float, float]]:
    """功能：把平台事件转换为绝对时间和累计航程对应的真实运动区间。
    参数：result 为仿真结果，actor_id 为平台编号，platform_type 为 UAV/UGV，path_length_km 为绘图轨迹总长。
    返回：（开始时刻、结束时刻、起始累计距离、结束累计距离）列表。
    调用位置：真实时间动态轨迹生成和自动化测试。
    """

    raw_intervals: list[tuple[float, float, float]] = []
    if platform_type == "UGV":
        for event in result["events"]:
            if event.get("event") != "ugv_move" or event.get("actor") != actor_id:
                continue
            distance = max(0.0, float(event.get("distance_km", 0.0)))
            end = float(event["time_min"])
            start = float(event.get("departure_time_min", end - float(event.get("travel_time_min", 0.0))))
            if distance > 1e-9 and end > start:
                raw_intervals.append((start, end, distance))
    else:
        speed_kmh = max(0.1, float(result.get("uav_speed_kmh", 36.0)))
        for event in result["events"]:
            if event.get("actor") != actor_id or event.get("event") not in {"uav_search", "uav_reposition"}:
                continue
            distance = max(0.0, float(event.get("distance_km", 0.0)))
            if distance <= 1e-9:
                continue
            flight_duration = distance / speed_kmh * 60.0
            end = float(event["time_min"])
            if event["event"] == "uav_search":
                flight_end = end - float(event.get("inspection_delay_min", 0.0))
            else:
                flight_end = end - float(event.get("hover_wait_min", 0.0)) - 0.3
            start = max(0.0, flight_end - flight_duration)
            if flight_end > start:
                raw_intervals.append((start, flight_end, distance))
    raw_intervals.sort(key=lambda item: (item[0], item[1]))
    recorded_length = sum(item[2] for item in raw_intervals)
    if recorded_length <= 1e-9 or path_length_km <= 1e-9:
        return []
    scale = path_length_km / recorded_length
    intervals: list[tuple[float, float, float, float]] = []
    cumulative = 0.0
    for start, end, distance in raw_intervals:
        next_cumulative = min(path_length_km, cumulative + distance * scale)
        intervals.append((start, end, cumulative, next_cumulative))
        cumulative = next_cumulative
    if intervals:
        start, end, distance_start, _ = intervals[-1]
        intervals[-1] = (start, end, distance_start, path_length_km)
    return intervals


def _visible_trajectory_at_time(
    points: list[tuple[float, float]],
    intervals: list[tuple[float, float, float, float]],
    time_min: float,
) -> list[tuple[float, float]]:
    """功能：按真实运动区间裁剪折线并返回指定时刻的位置与已走轨迹。
    参数：points 为完整折线，intervals 为时间-累计距离区间，time_min 为绝对时刻。
    返回：从起点到当前插值位置的折线前缀。
    调用位置：真实时间动态轨迹逐帧更新和自动化测试。
    """

    if not points:
        return []
    if len(points) == 1 or not intervals:
        return [points[0]]
    segment_lengths = [float(np.hypot(second[0] - first[0], second[1] - first[1])) for first, second in zip(points[:-1], points[1:])]
    cumulative_lengths = np.cumsum([0.0, *segment_lengths])
    travelled = 0.0
    for start, end, distance_start, distance_end in intervals:
        if time_min < start:
            break
        if time_min >= end:
            travelled = distance_end
            continue
        ratio = (time_min - start) / max(end - start, 1e-9)
        travelled = distance_start + max(0.0, min(1.0, ratio)) * (distance_end - distance_start)
        break
    travelled = max(0.0, min(float(cumulative_lengths[-1]), travelled))
    segment_index = min(len(segment_lengths) - 1, max(0, int(np.searchsorted(cumulative_lengths, travelled, side="right") - 1)))
    segment_start = float(cumulative_lengths[segment_index])
    segment_length = max(segment_lengths[segment_index], 1e-12)
    ratio = max(0.0, min(1.0, (travelled - segment_start) / segment_length))
    first, second = points[segment_index], points[segment_index + 1]
    current = (first[0] + ratio * (second[0] - first[0]), first[1] + ratio * (second[1] - first[1]))
    return [*points[: segment_index + 1], current]


def _save_motion_gif(scenario: Scenario, result: dict[str, object], output_path: Path) -> None:
    """功能：生成所有 UGV/UAV 轨迹及 UAV 实时剩余电量标注的 GIF。
    参数：scenario、result 为场景和仿真结果，output_path 为 GIF 输出路径。
    返回：无，按时间顺序写入动态协同运动展示。
    调用位置：save_final_visualizations。
    """

    _configure_fonts()
    figure, axis = plt.subplots(figsize=(13, 8), dpi=128)
    # 动画专用三列布局：主图、海拔色标和平台图例/状态面板分开，避免 GIF 裁剪或重叠。
    figure.subplots_adjust(left=0.07, right=0.68, bottom=0.09, top=0.9)
    _draw_static_scene(axis, scenario, show_cells=True)
    blocked = {tuple(edge) for edge in result["hidden_obstacles"]}  # 动画背景中需要突出显示的阻断边。
    for edge in scenario.edges:
        if tuple(sorted((edge.start, edge.end))) not in blocked:
            continue
        xy, _ = _road_geometry(edge, scenario)
        axis.plot(xy[:, 0], xy[:, 1], color="#111111", linewidth=3.2, zorder=4)
    # trajectories 的每项依次为平台编号、轨迹坐标、显示颜色、平台类型和真实运动区间。
    trajectories: list[tuple[str, list[tuple[float, float]], str, str, list[tuple[float, float, float, float]]]] = []
    for index, ugv in enumerate(scenario.ugvs):
        points = _route_geometry(scenario, result["ugv_routes"][ugv.ugv_id])  # 当前 UGV 曲线轨迹坐标。
        distance = _polyline_length(points)
        intervals = _motion_intervals(result, ugv.ugv_id, "UGV", distance)
        trajectories.append((ugv.ugv_id, points, _UGV_COLORS[index % len(_UGV_COLORS)], "UGV", intervals))
    for index, (uav_id, raw_points) in enumerate(result["uav_paths"].items()):
        points = [(float(item[0]), float(item[1])) for item in raw_points]  # 当前 UAV 轨迹坐标。
        distance = _polyline_length(points)
        intervals = _motion_intervals(result, uav_id, "UAV", distance)
        trajectories.append((uav_id, points, _UAV_COLORS[index % len(_UAV_COLORS)], "UAV", intervals))
    line_artists = []  # 与 trajectories 同序的动态轨迹线对象。
    marker_artists = []  # 与 trajectories 同序的当前位置标记对象。
    energy_text_artists: list[object | None] = []  # 仅 UAV 使用的当前位置电量文本。
    x_offset = (scenario.map_bounds[2] - scenario.map_bounds[0]) * 0.008
    y_offset = (scenario.map_bounds[3] - scenario.map_bounds[1]) * 0.008
    for label, points, color, platform_type, _ in trajectories:
        line, = axis.plot([], [], color=color, linewidth=2.5 if label.startswith("UAV") else 3.0, label=label, zorder=6)  # 当前平台逐帧增长的轨迹线。
        marker, = axis.plot([], [], marker="^" if platform_type == "UAV" else "s", color=color, markeredgecolor="white", markersize=7, linestyle="None", zorder=7)
        line_artists.append(line)
        marker_artists.append(marker)
        energy_text_artists.append(
            axis.text(0, 0, "", fontsize=6.2, color="#202020", zorder=8, bbox={"facecolor": "white", "edgecolor": color, "alpha": 0.82, "boxstyle": "round,pad=0.18"})
            if platform_type == "UAV"
            else None
        )
    legend = figure.legend(handles=_platform_legend_handles(scenario, result), loc="upper left", bbox_to_anchor=(0.72, 0.9), ncol=1, fontsize=7.5, framealpha=0.95, borderaxespad=0)
    status_text = figure.text(0.72, 0.42, "", fontsize=7.5, va="top", linespacing=1.7)
    figure.text(0.72, 0.08, "▲ UAV   ■ UGV\n○ 搜索任务   ★ 人员\n黑粗线：固定断路\n灰色区域：禁飞区\n搜索 / 回收 / 充电 / 行驶", fontsize=7.5, va="bottom")
    mission_time = float(result["mission_time_min"])  # 完整任务时间，用于显示动画时间进度，单位 min。
    frame_count = 96  # 提高时间采样密度，同时保持十场景 GIF 时长和规模可控。

    def update(frame_index: int) -> list[object]:
        """功能：更新单帧中的地空轨迹进度和时间标题。
        参数：frame_index 为动画帧编号。
        返回：需要重绘的 matplotlib 艺术对象列表。
        调用位置：GIF 帧循环。
        """

        fraction = frame_index / max(1, frame_count - 1)  # 当前帧对应完整任务时间的归一化比例。
        current_time = fraction * mission_time
        changed_artists: list[object] = []
        for (label, points, _, platform_type, intervals), line, marker, energy_text in zip(trajectories, line_artists, marker_artists, energy_text_artists):
            if not points:
                continue
            visible = _visible_trajectory_at_time(points, intervals, current_time)  # 严格按事件绝对时间和物理航程推进。
            line.set_data([item[0] for item in visible], [item[1] for item in visible])
            marker.set_data([visible[-1][0]], [visible[-1][1]])
            changed_artists.extend((line, marker))
            if platform_type == "UAV" and energy_text is not None:
                energy = _energy_at_time(result["uav_energy_history"].get(label, []), current_time)
                text_x = visible[-1][0] - x_offset if visible[-1][0] > scenario.map_bounds[2] - 4.0 * x_offset else visible[-1][0] + x_offset
                text_y = min(scenario.map_bounds[3] - y_offset, max(scenario.map_bounds[1] + y_offset, visible[-1][1] + y_offset))
                energy_text.set_position((text_x, text_y))
                energy_text.set_ha("right" if text_x < visible[-1][0] else "left")
                energy_text.set_text(f"{label}  {energy:.1f} Wh")
                changed_artists.append(energy_text)
        axis.set_title(f"动态多 UGV-UAV 协同轨迹与 UAV 剩余电量  |  t={current_time:.1f} min")
        status = []
        for uav_id in result["uav_energy_history"]:
            latest = [e for e in result["events"] if e.get("actor") == uav_id and float(e["time_min"]) <= current_time and e["event"] in {"uav_takeoff", "uav_search", "uav_landing", "uav_charge", "uav_reposition"}]
            event = max(latest, key=lambda e: float(e["time_min"])) if latest else {}
            state = {"uav_takeoff": "飞行/搜索", "uav_search": "搜索完成", "uav_landing": "已回收", "uav_charge": "补能完成", "uav_reposition": "已回收"}.get(event.get("event"), "待命")
            for action in result["events"]:
                if action.get("actor") != uav_id:
                    continue
                end = float(action["time_min"])
                if action["event"] == "uav_charge" and end-float(action.get("charge_minutes", 0)) <= current_time < end:
                    state = "充电中"
                elif action["event"] == "uav_reposition" and end-float(action.get("recovery_minutes", 0)) <= current_time < end:
                    state = "返车回收"
            status.append(f"{uav_id}：{state}")
        covered = sum(e["event"] == "cell_covered" and float(e["time_min"]) <= current_time for e in result["events"])
        found_time = result.get("all_victims_found_time_min")
        finish_time = result.get("mission_completion_time_min")
        found_text = "未完成" if found_time is None else f"{found_time:.2f} min"
        finish_text = "未完成" if finish_time is None else f"{finish_time:.2f} min"
        status_text.set_text("平台状态\n" + "\n".join(status) + f"\n\n已完成任务：{covered}/{len(scenario.cells)}\n人员发现：{found_text}\n任务及回收：{finish_text}")
        changed_artists.extend((legend, status_text))
        return changed_artists

    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = output_path.with_name(output_path.stem + ".partial.gif")
    try:
        with partial_path.open("wb") as file:
            for index in range(frame_count):
                update(index)
                figure.canvas.draw()
                pixels = np.asarray(figure.canvas.buffer_rgba())
                # 固定 Web 调色板避免大画布自适应量化的内存和量化器异常。
                with Image.fromarray(pixels).convert("RGB") as rgb, rgb.convert("P", palette=Image.Palette.WEB, dither=Image.Dither.NONE) as frame:
                    if index == 0:
                        header, _ = GifImagePlugin.getheader(frame, info={"loop": 0})
                        file.writelines(header)
                    # 每帧携带独立色表并立即写出，内存占用与总帧数无关。
                    file.writelines(GifImagePlugin.getdata(frame, duration=100, include_color_table=index > 0))
            file.write(b";")
        partial_path.replace(output_path)
    finally:
        partial_path.unlink(missing_ok=True)
        plt.close(figure)


def save_test_visualizations(scenario: Scenario, result: dict[str, object], output_dir: Path, *, resume: bool = False) -> None:
    """功能：为单个批量测试地图生成完整的任务结果可视化集合。
    参数：scenario、result 为场景和仿真结果，output_dir 为当前地图编号目录，resume 控制复用已有静态图。
    返回：无，写入路径、调度、能量曲线和带电量标注的 GIF。
    调用位置：run_benchmark_suite 的每个地图测试结束后。
    """

    _configure_fonts()
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = (
        ("01_mission_result.png", _save_map, (scenario, result), {}),
        ("02_scenario_overview.png", save_scenario_overview, (scenario,),
         {"blocked_edges": {tuple(edge) for edge in result["hidden_obstacles"]}}),
        ("03_ugv_road_paths.png", _save_ugv_paths, (scenario, result), {}),
        ("04_uav_air_paths.png", _save_uav_paths, (scenario, result), {}),
        ("05_layered_ground_air_paths.png", _save_layered_paths, (scenario, result), {}),
        ("06_path_length_comparison.png", _save_path_comparison, (scenario, result), {}),
        ("07_metric_dashboard.png", _save_metric_dashboard, (scenario, result), {}),
        ("08_dispatch_schedule.png", _save_schedule, (result,), {}),
        ("09_uav_ugv_energy.png", _save_energy, (result,), {}),
    )
    for name, plot, args, kwargs in figures:
        path = output_dir / name
        if not resume or not path.is_file():
            plot(*args, path, **kwargs)
            collect()  # Matplotlib 关闭画布后仍有循环引用，及时释放渲染缓冲。
    _save_motion_gif(scenario, result, output_dir / "10_motion_energy.gif")


def save_archive_map_figures(scenario: Scenario, result: dict[str, object], output_dir: Path) -> None:
    """功能：由归档摘要绘制单图轨迹和调度图。
    参数：scenario 为场景，result 为 result_archive 摘要，output_dir 为该地图目录。
    返回：无，写入 01–03 三张轨迹图。
    调用位置：result_figures.render_map。
    """

    _configure_fonts()
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, plot, args in (
        ("01_mission_result.png", _save_map, (scenario, result)),
        ("02_ugv_road_paths.png", _save_ugv_paths, (scenario, result)),
        ("03_uav_air_paths.png", _save_uav_paths, (scenario, result)),
    ):
        plot(*args, output_dir / name)
        collect()


def save_final_visualizations(
    scenario: Scenario,
    result: dict[str, object],
    output_dir: Path,
    include_batch_figures: bool = True,
) -> None:
    """功能：生成最终结果的多种地空路径和性能展示图。
    参数：scenario、result 为场景及结果，output_dir 为最终图像目录，include_batch_figures 控制十图汇总图。
    返回：无，写入路径图、指标图、批量图和场景缩略图。
    调用位置：SearchRescueSimulation.save_outputs。
    """

    _configure_fonts()
    output_dir.mkdir(parents=True, exist_ok=True)
    _save_ugv_paths(scenario, result, output_dir / "01_ugv_road_paths.png")
    _save_uav_paths(scenario, result, output_dir / "02_uav_air_paths.png")
    _save_layered_paths(scenario, result, output_dir / "03_layered_ground_air_paths.png")
    _save_path_comparison(scenario, result, output_dir / "04_path_length_comparison.png")
    _save_metric_dashboard(scenario, result, output_dir / "05_final_metric_dashboard.png")
    if include_batch_figures:
        _save_batch_performance(output_dir / "06_scenario_performance_comparison.png")
        _save_scenario_contact_sheet(output_dir / "07_ten_scenario_contact_sheet.png")
    _save_motion_gif(scenario, result, output_dir / "08_motion_trajectory.gif")


def save_figures(
    scenario: Scenario,
    result: dict[str, object],
    map_path: Path,
    energy_path: Path,
    schedule_path: Path,
) -> None:
    """功能：统一生成三张仿真结果图。
    参数：场景、结果以及地图、能量和调度图路径。
    返回：无。
    调用位置：SearchRescueSimulation.save_outputs。
    """

    _configure_fonts()
    _save_map(scenario, result, map_path)
    _save_energy(result, energy_path)
    _save_schedule(result, schedule_path)
