# -*- coding: utf-8 -*-
"""开发者: NBT
开发时间: 2026-12-14
功能说明: 由 TRIPAL 原始调度输出摘要绘制 20 图批量分析图和逐图过程图
版本号：2.0
"""
from __future__ import annotations

import csv
import json
import sqlite3
from contextlib import closing
from gc import collect
from pathlib import Path
from statistics import mean, median

import matplotlib
import matplotlib.patches

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

from config import ARCHIVE_TEST_DIR, NEW_CITY_DIR, RESULT_ARCHIVE_ROOT, SimulationConfig
from .result_archive import OBJECTIVES, PRIMARY_OBJECTIVE, load_digest, scenarios

FIGURE_DIR = ARCHIVE_TEST_DIR / "figures"
MAP_DIR = ARCHIVE_TEST_DIR / "maps"

# 参考调色板前八槽，按固定顺序分配给实体（已用 validate_palette.js 校验相邻色差）。
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
MUTED = "#b8b8b8"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
RESERVE = "#ec4647"
BLUES = LinearSegmentedColormap.from_list("seq_blue", ["#eef5fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f29b9b", "#b8282a"])

OBJ_LABEL = {
    "mission_completion_time_min": "完工时间",
    "total_energy_wh": "系统总能耗",
    "reserve_margin_wh": "储备裕度",
    "combined_distance_km": "空地总里程",
    "priority_weighted_search_completion_time_min": "加权搜索时间",
}
OBJ_COLOR = dict(zip(OBJECTIVES, SERIES))
# 指标：字段、标签、单位换算、是否越大越好。
METRICS = (
    ("mission_completion_time_min", "完工时间 / min", 1.0, False),
    ("total_energy_wh", "系统总能耗 / kWh", 1e-3, False),
    ("reserve_margin_wh", "预测最小航次储备裕度 / Wh", 1.0, True),
    ("combined_distance_km", "空地总里程 / km", 1.0, False),
    ("priority_weighted_search_completion_time_min", "优先级加权搜索时间 / min", 1.0, False),
)
TRIGGERS = (
    ("charging_service_point_arrival", "到达充电服务点"),
    ("charging_started", "开始充电"),
    ("uav_rls_three_consecutive_exceed", "RLS 连续三窗超预算"),
    ("road_knowledge_changed", "新断路共享"),
    ("initial", "初始规划"),
)
STATES = (("search", "搜索飞行"), ("recover", "返车回收"), ("charge", "车上充电"),
          ("hover", "悬停等车"), ("overhead", "起降与检查"), ("idle", "随车待命"))


def _style() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False,
        "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "grid.linestyle": "-", "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 150,
        "axes.axisbelow": True,
    })


def _save(figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp.png")
    figure.savefig(temporary, bbox_inches="tight", facecolor="white")
    temporary.replace(path)
    plt.close(figure)
    collect()


def _source_note(figure, text: str) -> None:
    figure.text(0.01, -0.01, text, ha="left", va="top", fontsize=7, color=INK2)


# ---------------------------------------------------------------- 数据整理

class Batch:
    """一次性读取 100 份摘要并提供常用派生量。"""

    def __init__(self) -> None:
        self.names = scenarios()
        with (NEW_CITY_DIR / "index.csv").open(encoding="utf-8-sig", newline="") as stream:
            self.index = {row["scenario_id"]: row for row in csv.DictReader(stream)}
        self.city = {name: self.index[name]["city"] for name in self.names}
        self.runs = {(o, s): load_digest(s, o) for o in OBJECTIVES for s in self.names}

    def run(self, scenario: str, objective: str = PRIMARY_OBJECTIVE) -> dict:
        return self.runs[(objective, scenario)]

    def metric(self, scenario: str, objective: str, field: str) -> float:
        return self.run(scenario, objective)["summary_metrics"][field]


def events_of(run: dict, kind: str) -> list[dict]:
    return [e for e in run["events"] if e["event"] == kind]


def progress_curve(run: dict, kind: str, total: int) -> tuple[np.ndarray, np.ndarray]:
    times = sorted(e["time_min"] for e in events_of(run, kind))
    x = np.concatenate([[0.0], np.repeat(times, 2), [run["mission_completion_time_min"]]])
    steps = np.arange(len(times) + 1) / total
    y = np.concatenate([np.repeat(steps[:-1], 2), [steps[-1]] * 2])
    return x, y


def uav_state_minutes(run: dict) -> dict[str, dict[str, float]]:
    """从执行事件重建每架 UAV 的时间分配；未被动作覆盖的时间计为随车待命。"""
    speed = float(run.get("uav_speed_kmh", 10.0))
    config = run["simulation_config"]
    overhead = float(config["uav_preflight_check_min"]) + float(config["uav_motor_check_min"]) \
        + float(config["uav_takeoff_landing_min"])
    total = float(run["mission_completion_time_min"])
    result = {}
    for uav in sorted(run["uav_paths"]):
        own = [e for e in run["events"] if e.get("actor") == uav]
        state = dict(
            search=sum(e["distance_km"] / speed * 60 + e.get("inspection_delay_min", 0.0)
                       for e in own if e["event"] == "uav_search"),
            recover=sum(e.get("recovery_minutes", 0.0) - e.get("hover_wait_min", 0.0)
                        for e in own if e["event"] == "uav_reposition"),
            charge=sum(e["charge_minutes"] for e in own if e["event"] == "uav_charge"),
            hover=sum(e.get("hover_wait_min", 0.0) for e in own if e["event"] == "uav_reposition")
            + sum(e["wait_minutes"] for e in own if e["event"] == "uav_hover_wait"),
            overhead=overhead * sum(e["event"] == "uav_takeoff" for e in own),
        )
        state["idle"] = max(0.0, total - sum(state.values()))
        result[uav] = state
    return result


def soc_series(run: dict, uav: str) -> np.ndarray:
    """剩余电量序列；能耗历史只在充电结束时记录回升，按 uav_charge 补入充电开始时刻的保持点。"""
    data = sorted(map(tuple, run["signed_energy_history"][uav]))
    times = [t for t, _ in data]
    for e in events_of(run, "uav_charge"):
        if e["actor"] != uav:
            continue
        start = e["time_min"] - e["charge_minutes"]
        index = int(np.searchsorted(times, start, side="right"))
        if index:
            data.insert(index, (start, data[index - 1][1]))
            times.insert(index, start)
    return np.asarray(data)


def activity_intervals(run: dict) -> dict[str, list[tuple[float, float, str]]]:
    """由执行事件重建每个平台的活动区间（起点、终点、状态键）。"""
    speed = float(run.get("uav_speed_kmh", 10.0))
    rows: dict[str, list[tuple[float, float, str]]] = {u: [] for u in sorted(run["uav_paths"])}
    rows.update({v: [] for v in sorted(run["ugv_routes"])})
    for e in run["events"]:
        actor, kind, end = e.get("actor"), e["event"], e["time_min"]
        if kind == "uav_search":
            rows[actor].append((end - e["distance_km"] / speed * 60 - e.get("inspection_delay_min", 0.0), end,
                                "search"))
        elif kind == "uav_reposition":
            hover = e.get("hover_wait_min", 0.0)
            start = end - e.get("recovery_minutes", 0.0)
            rows[actor].append((start, end - hover, "recover"))
            if hover > 0:
                rows[actor].append((end - hover, end, "hover"))
        elif kind == "uav_charge":
            rows[actor].append((end - e["charge_minutes"], end, "charge"))
            rows[e["ugv_id"]].append((end - e["charge_minutes"], end, "charge"))
        elif kind == "ugv_move":
            rows[actor].append((end - e["travel_time_min"], end, "drive"))
    return rows


def landing_energies(run: dict) -> list[float]:
    """每次降落到车辆上时的剩余电量（同一时刻最后一条能耗记录的落后电量）。"""
    traces = {(e["actor"], round(e["time_min"], 4)): e["battery_after_wh"]
              for e in events_of(run, "uav_energy_trace")}
    return [traces[key] for e in events_of(run, "uav_landing")
            if (key := (e["actor"], round(e["time_min"], 4))) in traces]


def planning_walls(run: dict) -> list[tuple[float, float]]:
    return [(e["time_min"], e["wall_seconds"]) for e in events_of(run, "planning_completed")]


def predicted_drift(run: dict) -> tuple[np.ndarray, np.ndarray]:
    """每轮规划预测的完工时刻相对于实际完工时刻的比值，横轴为规划时刻占实际完工的比例。"""
    decision = {c["round"]: c["decision_time_min"] for c in run["chromosome_history"]}
    final = run["mission_completion_time_min"]
    pairs = [(decision[p["round"]] / final, p["predicted"]["mission_completion_time_min"] / final)
             for p in run["planning_history"]
             if p["round"] in decision and p["predicted"].get("mission_completion_time_min")]
    x, y = zip(*pairs)
    return np.asarray(x), np.asarray(y)


# ---------------------------------------------------------------- 批量图

def fig_completion_milestones(batch: Batch, path: Path) -> None:
    names = sorted(batch.names, key=lambda s: batch.run(s)["mission_completion_time_min"])
    figure, axis = plt.subplots(figsize=(10, 7.5))
    y = np.arange(len(names))
    keys = (("all_victims_found_time_min", "全部人员发现", SERIES[1], "o"),
            ("all_search_tasks_completed_time_min", "全部搜索完成", SERIES[2], "s"),
            ("mission_completion_time_min", "全部 UAV 回收（完工）", SERIES[0], "D"))
    for name_index, name in enumerate(names):
        run = batch.run(name)
        axis.plot([run["all_victims_found_time_min"], run["mission_completion_time_min"]], [name_index] * 2,
                  color=MUTED, linewidth=1.2, zorder=1)
    for key, label, color, marker in keys:
        axis.scatter([batch.run(n)[key] for n in names], y, s=42, color=color, marker=marker, label=label,
                     zorder=3, edgecolors="white", linewidths=1.2)
    completion = [batch.run(n)["mission_completion_time_min"] for n in names]
    axis.axvline(mean(completion), color=INK2, linewidth=0.8)
    axis.text(mean(completion), len(names) - 0.3, f" 平均完工 {mean(completion):.0f} min", fontsize=8, color=INK2)
    for index, name in enumerate(names):
        axis.text(completion[index] + 25, index, f"{completion[index]:.0f}", va="center", fontsize=7, color=INK2)
    axis.set_yticks(y, [f"{batch.city[n]}（{n.split('_')[1]}）" for n in names])
    axis.set_xlabel("仿真时刻 / min")
    axis.set_title("完工时间目标下 20 张城市地图的任务里程碑", loc="left")
    axis.legend(loc="lower right")
    axis.grid(axis="y", visible=False)
    _source_note(figure, "数据：20.1 归档 TRIPAL 原始事件（victim_found / cell_covered / uav_landing），种子 20260818。"
                         "灰线为最后一名人员被发现到全部回收的收尾时段。")
    _save(figure, path)


def fig_objective_tradeoffs(batch: Batch, path: Path) -> None:
    figure, axes = plt.subplots(1, 5, figsize=(17, 5.2), sharey=True)
    rng = np.random.default_rng(7)
    for axis, (field, label, scale, _) in zip(axes, METRICS):
        for row, objective in enumerate(OBJECTIVES):
            values = np.asarray([batch.metric(s, objective, field) for s in batch.names]) * scale
            jitter = rng.uniform(-0.18, 0.18, len(values))
            own = objective == field
            axis.scatter(values, row + jitter, s=16 if own else 12, color=OBJ_COLOR[objective],
                         alpha=0.95 if own else 0.55, edgecolors="white", linewidths=0.5, zorder=3)
            axis.plot([np.median(values)] * 2, [row - 0.32, row + 0.32], color=INK, linewidth=2, zorder=4)
        axis.set_title(label, fontsize=9.5, loc="left")
        axis.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(OBJECTIVES)), [f"优化{OBJ_LABEL[o]}" for o in OBJECTIVES])
    axes[0].invert_yaxis()
    figure.suptitle("同一地图集在五个单目标下的指标分布（每点一张地图，黑线为中位数）", x=0.01, ha="left",
                    fontweight="bold")
    _source_note(figure, "数据：20.1 归档 metrics.json 与 final_solution 的 summary_metrics，共 100 次运行。"
                         "储备裕度越大越好，其余指标越小越好；不透明的点为该指标恰为优化目标的运行。")
    figure.tight_layout()
    _save(figure, path)


def fig_objective_relative(batch: Batch, path: Path) -> None:
    """各目标相对“本指标专门优化”运行的逐图中位偏差。"""
    matrix = np.zeros((len(OBJECTIVES), len(METRICS)))
    for col, (field, _, _, higher) in enumerate(METRICS):
        for row, objective in enumerate(OBJECTIVES):
            deltas = []
            for name in batch.names:
                own, other = batch.metric(name, field, field), batch.metric(name, objective, field)
                if field == "reserve_margin_wh":
                    deltas.append(other - own)  # 裕度可为 0 或负值，直接用 Wh 差。
                else:
                    deltas.append((other / own - 1) * 100)
            matrix[row, col] = median(deltas)
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [4, 1]})
    pct = matrix[:, [0, 1, 3, 4]]
    limit = max(abs(pct).max(), 1)
    image = axes[0].imshow(pct, cmap=DIVERGING, norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
    for (r, c), value in np.ndenumerate(pct):
        axes[0].text(c, r, f"{value:+.1f}%", ha="center", va="center", fontsize=9,
                     color="white" if abs(value) > limit * 0.6 else INK)
    axes[0].set_xticks(range(4), [METRICS[i][1].split(" /")[0] for i in (0, 1, 3, 4)])
    axes[0].set_yticks(range(len(OBJECTIVES)), [f"优化{OBJ_LABEL[o]}" for o in OBJECTIVES])
    axes[0].grid(False)
    figure.colorbar(image, ax=axes[0], shrink=0.8, label="相对专门优化该指标运行的中位偏差 / %（越低越好）")
    margin = matrix[:, 2]
    axes[1].barh(range(len(OBJECTIVES)), margin, color=[OBJ_COLOR[o] for o in OBJECTIVES], height=0.6)
    for r, value in enumerate(margin):
        axes[1].text(value, r, f"{value:+.2f} ", va="center", ha="right", fontsize=8,
                     color="white" if value < -1 else INK)
    axes[1].set_yticks(range(len(OBJECTIVES)), [""] * len(OBJECTIVES))
    axes[1].invert_yaxis()
    axes[1].axvline(0, color=INK2, linewidth=0.8)
    axes[1].set_xlim(min(margin.min() * 1.1, -1), 0.5)
    axes[1].set_xlabel("储备裕度差 / Wh（越高越好）")
    axes[1].grid(axis="y", visible=False)
    figure.suptitle("目标间权衡：改换优化目标后其余指标的代价", x=0.01, ha="left", fontweight="bold")
    _source_note(figure, "每格为 20 张地图逐图偏差的中位数；对角线（本指标即优化目标）不为 0 表示单次滚动求解并非全局最优。")
    figure.tight_layout()
    _save(figure, path)


def fig_progress(batch: Batch, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)
    for axis, kind, total_key, title in (
        (axes[0], "cell_covered", "search_task_count", "搜索子任务完成比例"),
        (axes[1], "victim_found", "victim_count", "被发现人员比例"),
    ):
        grid = np.linspace(0, 3300, 400)
        curves = []
        for name in batch.names:
            run = batch.run(name)
            total = run.get(total_key) or len(run["victims_found"]) + len(run.get("victims_missing") or [])
            x, y = progress_curve(run, kind, total)
            axis.plot(x, y, color=MUTED, linewidth=0.8, alpha=0.8)
            curves.append(np.interp(grid, x, y, right=1.0))
        med = np.median(curves, axis=0)
        axis.plot(grid, med, color=SERIES[0], linewidth=2.2, label="20 图中位曲线")
        for level in (0.5, 0.9):
            reach = grid[np.argmax(med >= level)]
            axis.scatter([reach], [level], color=SERIES[0], s=36, zorder=4, edgecolors="white")
            axis.annotate(f"{level:.0%} @ {reach:.0f} min", (reach, level), xytext=(8, -12),
                          textcoords="offset points", fontsize=8)
        axis.set(title=title, xlabel="仿真时刻 / min", ylim=(0, 1.03))
        axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        axis.legend(handles=[Line2D([], [], color=MUTED, label="单张地图"),
                             Line2D([], [], color=SERIES[0], linewidth=2.2, label="20 图中位曲线")],
                    loc="lower right")
    figure.suptitle("完工时间目标下的搜索与发现进度", x=0.01, ha="left", fontweight="bold")
    _source_note(figure, "数据：cell_covered 与 victim_found 事件时刻；长覆盖区按 2.5 km 拆分为子任务后计数。")
    figure.tight_layout()
    _save(figure, path)


def fig_map_complexity(batch: Batch, path: Path) -> None:
    features = (
        ("total_road_km", "道路总长 / km", lambda s: float(batch.index[s]["total_road_km"])),
        ("area", "地图面积 / km²", lambda s: float(batch.index[s]["width_km"]) * float(batch.index[s]["height_km"])),
        ("search_task_count", "搜索子任务数", lambda s: batch.run(s)["search_task_count"]),
        ("uav_flight_km", "UAV 实际飞行里程 / km", lambda s: batch.run(s)["uav_flight_km"]),
    )
    figure, axes = plt.subplots(1, 4, figsize=(17, 4.4), sharey=True)
    completion = np.asarray([batch.run(s)["mission_completion_time_min"] for s in batch.names])
    for axis, (_, label, getter) in zip(axes, features):
        x = np.asarray([getter(s) for s in batch.names], dtype=float)
        r = np.corrcoef(x, completion)[0, 1]
        slope, intercept = np.polyfit(x, completion, 1)
        axis.plot(np.sort(x), slope * np.sort(x) + intercept, color=MUTED, linewidth=1.2)
        axis.scatter(x, completion, s=40, color=SERIES[0], edgecolors="white", linewidths=1, zorder=3)
        for index in (int(np.argmax(completion)), int(np.argmin(completion))):
            axis.annotate(batch.city[batch.names[index]], (x[index], completion[index]), xytext=(5, 3),
                          textcoords="offset points", fontsize=7.5, color=INK2)
        axis.set(xlabel=label, title=f"Pearson r = {r:+.2f}")
    axes[0].set_ylabel("完工时间 / min")
    figure.suptitle("地图规模与完工时间的关系（完工时间目标）", x=0.01, ha="left", fontweight="bold")
    _source_note(figure, "地图参数来自 new-city/index.csv；UAV 里程与完工时间来自原始结果。灰线为最小二乘拟合。")
    figure.tight_layout()
    _save(figure, path)


def fig_energy_breakdown(batch: Batch, path: Path) -> None:
    names = sorted(batch.names, key=lambda s: batch.run(s)["total_energy_wh"])
    uav = np.asarray([batch.run(s)["uav_energy_wh"] for s in names]) / 1000
    ugv = np.asarray([batch.run(s)["ugv_energy_wh"] for s in names]) / 1000
    figure, axes = plt.subplots(1, 3, figsize=(16, 7), sharey=True, gridspec_kw={"width_ratios": [2.2, 1, 1]})
    y = np.arange(len(names))
    axes[0].barh(y, ugv, color=SERIES[0], height=0.66, label="UGV 行驶")
    axes[0].barh(y, uav, left=ugv, color=SERIES[1], height=0.66, label="UAV 飞行与悬停",
                 edgecolor="white", linewidth=1.5)
    for index in range(len(names)):
        axes[0].text(ugv[index] + uav[index] + 0.5, index, f"{ugv[index] + uav[index]:.1f}", va="center",
                     fontsize=7, color=INK2)
    axes[0].set(xlabel="实际能耗 / kWh", title="系统能耗构成")
    axes[0].legend(loc="lower right")
    charge_min = [batch.run(s)["charging_time_min"] for s in names]
    axes[1].barh(y, charge_min, color=SERIES[2], height=0.66)
    axes[1].set(xlabel="累计充电时长 / min", title="移动充电时长")
    counts = [batch.run(s)["charge_count"] for s in names]
    sorties = [batch.run(s)["sortie_count"] for s in names]
    axes[2].scatter(sorties, y, s=34, color=SERIES[0], label="出动架次", zorder=3, edgecolors="white")
    axes[2].scatter(counts, y, s=34, color=SERIES[2], marker="s", label="充电次数", zorder=3, edgecolors="white")
    axes[2].set(xlabel="次数", title="架次与充电次数")
    axes[2].legend(loc="lower right")
    axes[0].set_yticks(y, [batch.city[s] for s in names])
    for axis in axes:
        axis.grid(axis="y", visible=False)
    figure.suptitle("完工时间目标下的空地能耗与补能（按系统总能耗排序）", x=0.01, ha="left", fontweight="bold")
    _source_note(figure, f"UGV 占系统能耗的平均比例为 {mean(ugv / (ugv + uav)):.1%}。数据：uav_energy_wh、ugv_energy_wh、"
                         "charging_time_min、charge_count、sortie_count。")
    figure.tight_layout()
    _save(figure, path)


def fig_soc_grid(batch: Batch, path: Path) -> None:
    figure, axes = plt.subplots(4, 5, figsize=(18, 12), sharey=True)
    for axis, name in zip(axes.flat, batch.names):
        run = batch.run(name)
        for index, uav in enumerate(sorted(run["signed_energy_history"])):
            data = soc_series(run, uav)
            axis.plot(data[:, 0], data[:, 1], color=SERIES[index], linewidth=0.8, label=uav)
        axis.axhline(run["uav_reserve_wh"], color=RESERVE, linewidth=0.9)
        low = run["summary_metrics"]["signed_minimum_wh"]
        axis.set_title(f"{batch.city[name]}  最低 {low:.1f} Wh", fontsize=9, loc="left")
        axis.set_ylim(0, 420)
    for axis in axes[-1]:
        axis.set_xlabel("时刻 / min")
    for axis in axes[:, 0]:
        axis.set_ylabel("剩余电量 / Wh")
    handles = [Line2D([], [], color=SERIES[i], label=f"UAV-{i + 1}") for i in range(4)]
    handles.append(Line2D([], [], color=RESERVE, label="90 Wh 安全储备"))
    figure.legend(handles=handles, loc="upper right", ncol=5, bbox_to_anchor=(0.99, 1.0))
    figure.suptitle("四架 UAV 的剩余电量轨迹（完工时间目标）", x=0.01, ha="left", fontweight="bold")
    _source_note(figure, "数据：signed_energy_history（按时间分箱保留极值抽稀）。UAV-1/4 电池 300 Wh，UAV-2/3 为 400 Wh。")
    figure.tight_layout()
    _save(figure, path)


def fig_landing_energy(batch: Batch, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [2, 1]})
    bins = np.arange(80, 420, 10)
    for row, objective in enumerate(OBJECTIVES):
        values = np.concatenate([landing_energies(batch.run(s, objective)) for s in batch.names])
        counts, _ = np.histogram(values, bins)
        axes[0].step(bins[:-1], counts / counts.sum(), where="post", color=OBJ_COLOR[objective], linewidth=1.6,
                     label=f"{OBJ_LABEL[objective]}（n={len(values)}，<100 Wh 占 {np.mean(values < 100):.0%}）")
    axes[0].axvline(90, color=RESERVE, linewidth=1)
    axes[0].text(91, axes[0].get_ylim()[1] * 0.95, "90 Wh 储备", color=RESERVE, fontsize=8)
    axes[0].set(xlabel="降落时剩余电量 / Wh", ylabel="降落次数占比", title="每次降落到 UGV 时的剩余电量分布")
    axes[0].legend(title="优化目标", loc="upper right")
    for row, objective in enumerate(OBJECTIVES):
        minima = [batch.metric(s, objective, "signed_minimum_wh") for s in batch.names]
        axes[1].scatter(minima, np.full(len(minima), row) + np.random.default_rng(row).uniform(-0.2, 0.2, 20),
                        s=18, color=OBJ_COLOR[objective], edgecolors="white", linewidths=0.5)
        axes[1].text(max(minima) + 0.3, row, f"中位 {median(minima):.1f}", va="center", fontsize=7.5, color=INK2)
    axes[1].axvline(90, color=RESERVE, linewidth=1)
    axes[1].set_yticks(range(len(OBJECTIVES)), [OBJ_LABEL[o] for o in OBJECTIVES])
    axes[1].invert_yaxis()
    axes[1].set(xlabel="单次运行的最低电量 / Wh", title="每次运行的最低电量")
    axes[1].grid(axis="y", visible=False)
    figure.suptitle("能量安全：实际电量相对 90 Wh 储备的余量", x=0.01, ha="left", fontweight="bold")
    _source_note(figure, "数据：uav_landing 与同时刻 uav_energy_trace.battery_after_wh；signed_minimum_wh 为未截断的最低电量。")
    figure.tight_layout()
    _save(figure, path)


def fig_energy_prediction(batch: Batch, path: Path) -> None:
    traces = [e for o in OBJECTIVES for s in batch.names for e in events_of(batch.run(s, o), "uav_energy_trace")
              if e.get("planned_upper_wh", 0) > 0.5]
    planned = np.asarray([e["planned_upper_wh"] for e in traces])
    actual = np.asarray([e["raw_actual_energy_wh"] for e in traces])
    offline = np.asarray([e["offline_initial_energy_wh"] for e in traces])
    figure, axes = plt.subplots(2, 2, figsize=(14, 10))
    axis = axes[0, 0]
    axis.scatter(planned, actual, s=4, alpha=0.25, color=SERIES[0], rasterized=True)
    top = max(planned.max(), actual.max())
    axis.plot([0, top], [0, top], color=INK2, linewidth=0.8)
    covered = np.mean(actual <= planned)
    axis.set(xlabel="规划时 95% 能耗上界 / Wh", ylabel="实际动作能耗 / Wh",
             title=f"动作级能耗：实际 ≤ 规划上界的比例 {covered:.1%}（n={len(traces)}）")
    axis = axes[0, 1]
    ratio = actual / np.maximum(offline, 1e-6)
    axis.hist(np.clip(ratio, 0.6, 1.4), bins=np.linspace(0.6, 1.4, 41), color=SERIES[0], edgecolor="white")
    axis.axvline(1, color=INK2, linewidth=0.8)
    axis.set(xlabel="实际能耗 / 离线 TCN 均值（截断至 0.6–1.4）", ylabel="动作数",
             title=f"动态风下实际与离线预测之比：中位 {np.median(ratio):.3f}")
    axis = axes[1, 0]
    edges = np.asarray([0.48] + [0.5 + 0.02 * i for i in range(51)] + [1.52])
    centers = (edges[:-1] + edges[1:]) / 2
    for label, key, color in (("UAV", "uav_ratio_hist", SERIES[0]), ("UGV", "ugv_ratio_hist", SERIES[1])):
        counts = np.sum([batch.run(s, o)["observation_stats"][key] for o in OBJECTIVES for s in batch.names], axis=0)
        axis.step(centers, counts / counts.sum(), where="mid", color=color, linewidth=1.6, label=label)
    axis.axvline(1, color=INK2, linewidth=0.8)
    axis.set(xlabel="5 s 计量窗口实际能耗 / 网络基线（两端为溢出格）", ylabel="窗口占比",
             title="在线计量窗口的能耗偏差（RLS 校正前）")
    axis.legend()
    axis = axes[1, 1]
    names = sorted(batch.names, key=lambda s: batch.city[s])
    stats = [batch.run(s)["observation_stats"] for s in names]
    hit = [st["uav_interval_hits"] / st["uav_windows"] for st in stats]
    gain = [1 - st["uav_abs_error_before_update_wh"] / st["uav_abs_error_baseline_wh"] for st in stats]
    axis.scatter(hit, gain, s=40, color=SERIES[0], edgecolors="white", zorder=3)
    for x, y, s in zip(hit, gain, names):
        axis.annotate(batch.city[s], (x, y), xytext=(4, 2), textcoords="offset points", fontsize=7, color=INK2)
    axis.set(xlabel="实际窗口能耗落入更新前预测区间的比例", ylabel="RLS 相对网络基线的绝对误差降幅",
             title="逐图在线校正效果（完工时间目标）")
    axis.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=2))
    axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    figure.suptitle("TCN 离线预测与 RLS 在线校正的能耗准确度", x=0.01, ha="left", fontweight="bold")
    _source_note(figure, "数据：uav_energy_trace（每个动作一条）与 uav/ugv_energy_observation（每 5 s 一条）原始事件，覆盖全部 100 次运行。")
    figure.tight_layout()
    _save(figure, path)


def _trigger_counts(run: dict) -> dict[str, int]:
    counts = {key: 0 for key, _ in TRIGGERS}
    for e in events_of(run, "replanning_triggered"):
        for reason in e.get("reasons", []):
            counts[reason if reason in counts else "initial"] = counts.get(reason, 0) + 1
    return counts


def fig_replanning(batch: Batch, path: Path) -> None:
    names = sorted(batch.names, key=lambda s: sum(_trigger_counts(batch.run(s)).values()))
    figure, axes = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1.6, 1]})
    y = np.arange(len(names))
    left = np.zeros(len(names))
    for index, (key, label) in enumerate(TRIGGERS[:4]):
        values = np.asarray([_trigger_counts(batch.run(s))[key] for s in names])
        axes[0].barh(y, values, left=left, color=SERIES[index], height=0.66, label=label,
                     edgecolor="white", linewidth=1.5)
        left += values
    axes[0].set_yticks(y, [batch.city[s] for s in names])
    axes[0].set(xlabel="触发次数", title="逐图重规划触发原因（完工时间目标）")
    axes[0].legend(loc="lower right")
    axes[0].grid(axis="y", visible=False)
    left = np.zeros(len(OBJECTIVES))
    for index, (key, label) in enumerate(TRIGGERS[:4]):
        values = np.asarray([mean(_trigger_counts(batch.run(s, o))[key] for s in batch.names) for o in OBJECTIVES])
        axes[1].barh(range(len(OBJECTIVES)), values, left=left, color=SERIES[index], height=0.6,
                     edgecolor="white", linewidth=1.5)
        left += values
    for row, total in enumerate(left):
        axes[1].text(total + 2, row, f"{total:.0f}", va="center", fontsize=8, color=INK2)
    axes[1].set_yticks(range(len(OBJECTIVES)), [OBJ_LABEL[o] for o in OBJECTIVES])
    axes[1].invert_yaxis()
    axes[1].set(xlabel="每图平均触发次数", title="各优化目标的平均触发构成")
    axes[1].grid(axis="y", visible=False)
    decisions = [e for s in batch.names for e in events_of(batch.run(s), "replan_policy_decision")]
    accepted = sum(e["replan"] for e in decisions)
    figure.suptitle("事件触发式滚动重规划", x=0.01, ha="left", fontweight="bold")
    _source_note(figure, f"数据：replanning_triggered.reasons。滚动策略对可选触发点的判定共 {len(decisions)} 次，"
                         f"其中 {accepted} 次（{accepted / max(len(decisions), 1):.0%}）选择重规划。")
    figure.tight_layout()
    _save(figure, path)


def fig_planning_cost(batch: Batch, path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(17, 5))
    rolling = [w for s in batch.names for o in OBJECTIVES for _, w in planning_walls(batch.run(s, o))[1:]]
    initial = [planning_walls(batch.run(s, o))[0][1] for s in batch.names for o in OBJECTIVES]
    bins = np.logspace(np.log10(0.3), np.log10(max(initial) * 1.2), 50)
    axes[0].hist(rolling, bins=bins, color=SERIES[0], label=f"滚动 ALNS（n={len(rolling)}，中位 {median(rolling):.2f} s）")
    axes[0].hist(initial, bins=bins, color=SERIES[1], label=f"初始图 PPO（n={len(initial)}，中位 {median(initial):.0f} s）")
    axes[0].set_xscale("log")
    axes[0].set(xlabel="单次规划墙钟时间 / s（对数轴）", ylabel="规划次数", title="规划耗时分布（全部 100 次运行）")
    axes[0].legend()
    names = sorted(batch.names, key=lambda s: batch.city[s])
    calls = [len(planning_walls(batch.run(s))) for s in names]
    walls = [sum(w for _, w in planning_walls(batch.run(s))) / 60 for s in names]
    axes[1].scatter(calls, walls, s=40, color=SERIES[0], edgecolors="white", zorder=3)
    for x, y, s in zip(calls, walls, names):
        axes[1].annotate(batch.city[s], (x, y), xytext=(4, 2), textcoords="offset points", fontsize=7, color=INK2)
    axes[1].set(xlabel="规划调用次数", ylabel="累计规划墙钟 / min", title="逐图规划调用与总耗时（完工时间目标）")
    for objective in OBJECTIVES:
        intervals = []
        for s in batch.names:
            times = [t for t, _ in planning_walls(batch.run(s, objective))]
            intervals += list(np.diff(times))
        values = np.sort(intervals)
        axes[2].plot(values, np.arange(1, len(values) + 1) / len(values), color=OBJ_COLOR[objective],
                     linewidth=1.5, label=f"{OBJ_LABEL[objective]}（中位 {np.median(values):.1f} min）")
    axes[2].set_xscale("symlog", linthresh=1)
    axes[2].set(xlabel="相邻两次规划的仿真间隔 / min", ylabel="累计比例", title="重规划间隔的累计分布")
    axes[2].legend(title="优化目标")
    figure.suptitle("规划计算开销与重规划频率", x=0.01, ha="left", fontweight="bold")
    _source_note(figure, "数据：planning_completed.wall_seconds 与事件时刻。求解墙钟时间按执行协议计入仿真时间。")
    figure.tight_layout()
    _save(figure, path)


def fig_plan_drift(batch: Batch, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1.6, 1]})
    grid = np.linspace(0, 1, 101)
    curves = []
    for name in batch.names:
        x, y = predicted_drift(batch.run(name))
        axes[0].plot(x, y, color=MUTED, linewidth=0.7, alpha=0.8)
        curves.append(np.interp(grid, x, y))
    axes[0].plot(grid, np.median(curves, axis=0), color=SERIES[0], linewidth=2.2, label="20 图中位")
    axes[0].axhline(1, color=INK2, linewidth=0.8)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].set(xlabel="规划时刻 / 实际完工时刻", ylabel="规划预测完工 / 实际完工",
                title="每轮规划对完工时刻的预测（完工时间目标）")
    axes[0].legend(handles=[Line2D([], [], color=MUTED, label="单张地图"),
                            Line2D([], [], color=SERIES[0], linewidth=2.2, label="20 图中位")])
    first = [predicted_drift(batch.run(s, o))[1][0] for o in OBJECTIVES for s in batch.names]
    for row, objective in enumerate(OBJECTIVES):
        values = [predicted_drift(batch.run(s, objective))[1][0] for s in batch.names]
        axes[1].scatter(values, row + np.random.default_rng(row).uniform(-0.2, 0.2, 20), s=18,
                        color=OBJ_COLOR[objective], edgecolors="white", linewidths=0.5)
        axes[1].plot([median(values)] * 2, [row - 0.3, row + 0.3], color=INK, linewidth=2)
    axes[1].axvline(1, color=INK2, linewidth=0.8)
    axes[1].set_yticks(range(len(OBJECTIVES)), [OBJ_LABEL[o] for o in OBJECTIVES])
    axes[1].invert_yaxis()
    axes[1].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[1].set(xlabel="初始方案预测完工 / 实际完工", title=f"初始方案的完工预测（总中位 {median(first):.0%}）")
    axes[1].grid(axis="y", visible=False)
    figure.suptitle("计划与执行的偏差：未知断路、动态风和充电排队带来的延误", x=0.01, ha="left", fontweight="bold")
    _source_note(figure, "数据：planning_history.predicted_metrics.mission_completion_time_min 与 chromosome_history.decision_time_min。")
    figure.tight_layout()
    _save(figure, path)


def fig_alns(batch: Batch, path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(17, 5))
    categories = (("operator", "破坏算子"), ("insertion", "插入位置"), ("site", "会合节点"), ("charge", "充电量"))
    for row, objective in enumerate(OBJECTIVES):
        totals = np.zeros(len(categories))
        for s in batch.names:
            for p in batch.run(s, objective)["planning_history"][1:]:
                counts = p["repair"].get("rolling_policy_counts", {})
                totals += [counts.get(k, 0) for k, _ in categories]
        totals /= totals.sum()
        left = 0.0
        for index, value in enumerate(totals):
            axes[0].barh(row, value, left=left, color=SERIES[index], height=0.6, edgecolor="white", linewidth=1.5,
                         label=categories[index][1] if row == 0 else None)
            if value > 0.06:
                axes[0].text(left + value / 2, row, f"{value:.0%}", ha="center", va="center", fontsize=7.5,
                             color="white")
            left += value
    axes[0].set_yticks(range(len(OBJECTIVES)), [OBJ_LABEL[o] for o in OBJECTIVES])
    axes[0].invert_yaxis()
    axes[0].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].set(title="滚动策略网络的决策类型构成")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4)
    axes[0].grid(axis="y", visible=False)
    operators: dict[str, list[int]] = {}
    for s in batch.names:
        for o in OBJECTIVES:
            for p in batch.run(s, o)["planning_history"][1:]:
                for op, _, improved in p["alns_operators"]:
                    operators.setdefault(op, [0, 0])
                    operators[op][0] += 1
                    operators[op][1] += improved
    ops = sorted(operators, key=lambda k: -operators[k][0])
    rate = [operators[k][1] / operators[k][0] for k in ops]
    axes[1].barh(range(len(ops)), [operators[k][0] for k in ops], color=SERIES[0], height=0.6)
    for row, k in enumerate(ops):
        axes[1].text(operators[k][0], row, f"  改进率 {rate[row]:.1%}", va="center", fontsize=8, color=INK2)
    axes[1].set_yticks(range(len(ops)), ops)
    axes[1].invert_yaxis()
    axes[1].set(xlabel="调用次数（100 次运行合计）", title="ALNS 破坏算子使用与改进率")
    axes[1].grid(axis="y", visible=False)
    window = [p["repair"].get("window_tasks", 0) for s in batch.names for p in batch.run(s)["planning_history"][1:]]
    reused = [p["repair"].get("reused", 0) / max(p["remaining_tasks"], 1)
              for s in batch.names for p in batch.run(s)["planning_history"][1:]]
    axes[2].hist(reused, bins=np.linspace(0, 1, 26), color=SERIES[0], edgecolor="white")
    axes[2].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[2].set(xlabel="滚动修复中沿用上一方案的任务占剩余任务比例", ylabel="规划次数",
                title=f"方案连续性（窗口任务中位 {median(window):.0f} 项）")
    figure.suptitle("滚动 ALNS 与策略网络的内部统计", x=0.01, ha="left", fontweight="bold")
    _source_note(figure, "数据：planning_history.repair_statistics 与 alns_history（初始规划除外）。")
    figure.tight_layout()
    _save(figure, path)


def fig_utilization(batch: Batch, path: Path) -> None:
    names = sorted(batch.names, key=lambda s: batch.city[s])
    shares = []
    for s in names:
        states = uav_state_minutes(batch.run(s))
        total = {k: sum(v[k] for v in states.values()) for k, _ in STATES}
        whole = sum(total.values())
        shares.append([total[k] / whole for k, _ in STATES])
    shares = np.asarray(shares)
    figure, axis = plt.subplots(figsize=(13, 7.5))
    left = np.zeros(len(names))
    colors = list(SERIES[:5]) + [MUTED]
    for index, (_, label) in enumerate(STATES):
        axis.barh(range(len(names)), shares[:, index], left=left, color=colors[index], height=0.68,
                  edgecolor="white", linewidth=1.5, label=f"{label}（均 {shares[:, index].mean():.1%}）")
        for row in range(len(names)):
            if shares[row, index] > 0.07:
                axis.text(left[row] + shares[row, index] / 2, row, f"{shares[row, index]:.0%}", ha="center",
                          va="center", fontsize=7, color="white" if index != 5 else INK)
        left += shares[:, index]
    axis.set_yticks(range(len(names)), [batch.city[s] for s in names])
    axis.invert_yaxis()
    axis.set_xlim(0, 1)
    axis.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=6)
    axis.grid(axis="y", visible=False)
    axis.set_title("四架 UAV 的时间分配（完工时间目标，0 时刻至完工）", loc="left")
    _source_note(figure, "由 uav_search（距离/速度+检查延时）、uav_reposition、uav_charge、uav_hover_wait 与起飞次数重建；"
                         "其余时间记为随车待命，含等待车辆行驶与等待新方案。")
    figure.tight_layout()
    _save(figure, path)


def fig_task_allocation(batch: Batch, path: Path) -> None:
    names = sorted(batch.names, key=lambda s: batch.city[s])
    uavs = [f"UAV-{i}" for i in range(1, 5)]
    matrix = np.asarray([[batch.run(s)["task_counts"].get(u, 0) for u in uavs] for s in names])
    fairness = [batch.run(s)["uav_task_fairness_index"] for s in names]
    figure, axes = plt.subplots(1, 2, figsize=(11, 8), gridspec_kw={"width_ratios": [1.4, 1]}, sharey=True)
    image = axes[0].imshow(matrix, cmap=BLUES, aspect="auto")
    for (r, c), value in np.ndenumerate(matrix):
        axes[0].text(c, r, str(value), ha="center", va="center", fontsize=8,
                     color="white" if value > matrix.max() * 0.65 else INK)
    axes[0].set_xticks(range(4), [f"{u}\n{int(c)} Wh" for u, c in zip(uavs, (300, 400, 400, 300))])
    axes[0].set_yticks(range(len(names)), [batch.city[s] for s in names])
    axes[0].grid(False)
    axes[0].set_title("每架 UAV 完成的搜索子任务数", loc="left")
    figure.colorbar(image, ax=axes[0], shrink=0.6, label="子任务数")
    axes[1].barh(range(len(names)), fairness, color=SERIES[0], height=0.6)
    axes[1].set_xlim(min(fairness) - 0.02, 1.0)
    for row, value in enumerate(fairness):
        axes[1].text(value, row, f" {value:.3f}", va="center", fontsize=7.5, color=INK2)
    axes[1].set(xlabel="Jain 公平指数（1 为完全均衡）", title="任务均衡度")
    axes[1].grid(axis="y", visible=False)
    figure.suptitle("任务分配（完工时间目标）", x=0.01, ha="left", fontweight="bold")
    _source_note(figure, "数据：task_counts 与 uav_task_fairness_index。高容量 UAV-2/3 通常承担更多子任务。")
    figure.tight_layout()
    _save(figure, path)


def fig_obstacles(batch: Batch, path: Path) -> None:
    names = sorted(batch.names, key=lambda s: batch.city[s])
    figure, axes = plt.subplots(1, 2, figsize=(16, 7.5), sharey=True, gridspec_kw={"width_ratios": [1, 2]})
    hidden = [len(batch.run(s)["hidden_obstacles"]) for s in names]
    found = [len(batch.run(s)["discovered_obstacles"]) for s in names]
    y = np.arange(len(names))
    axes[0].barh(y, hidden, color=GRID, height=0.66, label="地图隐藏断路")
    axes[0].barh(y, found, color=SERIES[0], height=0.4, label="执行中发现")
    for row in range(len(names)):
        axes[0].text(hidden[row] + 0.3, row, f"{found[row]}/{hidden[row]}", va="center", fontsize=7.5, color=INK2)
    axes[0].set(xlabel="断路边数", title="断路发现数")
    axes[0].legend(loc="lower right")
    axes[0].set_yticks(y, [batch.city[s] for s in names])
    axes[0].invert_yaxis()
    marker = {"UAV": ("o", SERIES[1]), "UGV": ("s", SERIES[0])}
    for row, s in enumerate(names):
        run = batch.run(s)
        for e in events_of(run, "obstacle_discovered"):
            kind = "UAV" if e["actor"].startswith("UAV") else "UGV"
            axes[1].scatter(e["time_min"], row, marker=marker[kind][0], color=marker[kind][1], s=26,
                            edgecolors="white", linewidths=0.6, zorder=3)
        axes[1].plot([0, run["mission_completion_time_min"]], [row, row], color=GRID, linewidth=3, zorder=1)
    axes[1].legend(handles=[Line2D([], [], marker=m, color=c, linestyle="", label=f"{k} 发现")
                            for k, (m, c) in marker.items()], loc="lower right")
    axes[1].set(xlabel="发现时刻 / min（灰带为任务时长）", title="断路发现时间与发现者")
    for axis in axes:
        axis.grid(axis="y", visible=False)
    figure.suptitle("部分可观测道路：未知断路的发现过程（完工时间目标）", x=0.01, ha="left", fontweight="bold")
    _source_note(figure, "数据：hidden_obstacles、discovered_obstacles 与 obstacle_discovered 事件。未发现的断路位于未被使用的道路上。")
    figure.tight_layout()
    _save(figure, path)


def fig_rank(batch: Batch, path: Path, database: Path) -> bool:
    """TRIPAL 在 11 种算法中的逐图名次；耗尽电量的运行排在所有成功运行之后。"""
    if not database.is_file():
        return False
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT objective, scenario, algorithm, payload FROM results").fetchall()
    table: dict[tuple[str, str], dict[str, tuple]] = {}
    for objective, scenario, algorithm, payload in rows:
        data = json.loads(payload)
        failed = data.get("first_depletion_min") is not None
        value = data.get("objective_value")
        if value is None:
            value = data.get(objective)
        sign = -1 if data.get("objective_direction") == "max" else 1
        key = sign * value if value is not None else float("inf")  # 耗尽运行无有效目标值，同组内并列垫底。
        table.setdefault((objective, scenario.split("/")[0]), {})[algorithm] = (failed or value is None, key)
    ranks = np.zeros((len(OBJECTIVES), len(batch.names)), dtype=int)
    for r, objective in enumerate(OBJECTIVES):
        for c, name in enumerate(batch.names):
            ordered = sorted(table[(objective, name)].items(), key=lambda item: item[1])
            ranks[r, c] = [a for a, _ in ordered].index("TRIPAL") + 1
    count = len(table[(OBJECTIVES[0], batch.names[0])])
    figure, axes = plt.subplots(1, 2, figsize=(17, 4.6), gridspec_kw={"width_ratios": [5, 1]})
    image = axes[0].imshow(ranks, cmap=BLUES.reversed(), vmin=1, vmax=count, aspect="auto")
    for (r, c), value in np.ndenumerate(ranks):
        axes[0].text(c, r, str(value), ha="center", va="center", fontsize=8,
                     color="white" if value <= 3 else INK)
    axes[0].set_xticks(range(len(batch.names)), [batch.city[s] for s in batch.names], rotation=45, ha="right")
    axes[0].set_yticks(range(len(OBJECTIVES)), [OBJ_LABEL[o] for o in OBJECTIVES])
    axes[0].grid(False)
    figure.colorbar(image, ax=axes[0], shrink=0.8, label=f"名次（1–{count}）")
    first = (ranks == 1).sum(axis=1)
    axes[1].barh(range(len(OBJECTIVES)), ranks.mean(axis=1), color=SERIES[0], height=0.6)
    for row, value in enumerate(ranks.mean(axis=1)):
        axes[1].text(value, row, f" {value:.1f}（第一 {first[row]} 次）", va="center", fontsize=8, color=INK2)
    axes[1].set_yticks(range(len(OBJECTIVES)), [""] * len(OBJECTIVES))
    axes[1].invert_yaxis()
    axes[1].set(xlabel="平均名次（越小越好）", xlim=(0, count))
    axes[1].grid(axis="y", visible=False)
    figure.suptitle(f"TRIPAL 在 {count} 种算法中的逐图名次", x=0.01, ha="left", fontweight="bold")
    _source_note(figure, "数据：20.1 归档 results.sqlite3（只读）。按 objective_value 排序，发生电量耗尽的运行排在全部未耗尽运行之后。")
    figure.tight_layout()
    _save(figure, path)
    return True


def fig_contact_sheet(batch: Batch, path: Path, previews: dict[str, Path]) -> None:
    from PIL import Image
    figure, axes = plt.subplots(4, 5, figsize=(20, 14))
    for axis, name in zip(axes.flat, batch.names):
        with Image.open(previews[name]) as image:
            image.thumbnail((700, 520))
            axis.imshow(np.asarray(image))
        run = batch.run(name)
        axis.set_title(f"{batch.city[name]}  完工 {run['mission_completion_time_min']:.0f} min", fontsize=9)
        axis.axis("off")
    figure.suptitle("20 张城市地图的执行轨迹总览（完工时间目标）", x=0.01, ha="left", fontweight="bold")
    figure.tight_layout()
    _save(figure, path)


# ---------------------------------------------------------------- 逐图

def fig_process_dashboard(run: dict, city: str, path: Path) -> None:
    """单张地图的过程总览：进度、电量、触发事件和规划预测共用时间轴。"""
    final = run["mission_completion_time_min"]
    figure, axes = plt.subplots(4, 1, figsize=(14, 13), sharex=True,
                                gridspec_kw={"height_ratios": [1.1, 1.4, 0.9, 1.1]})
    x, y = progress_curve(run, "cell_covered", run["search_task_count"])
    axes[0].plot(x, y, color=SERIES[0], linewidth=1.8, label="搜索子任务完成比例")
    victims = len(run["victims_found"]) + len(run.get("victims_missing") or [])
    x, y = progress_curve(run, "victim_found", victims)
    axes[0].plot(x, y, color=SERIES[1], linewidth=1.8, label="人员发现比例")
    for e in events_of(run, "obstacle_discovered"):
        axes[0].axvline(e["time_min"], color=MUTED, linewidth=0.6, zorder=0)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].set(title="任务进度（灰竖线为发现断路的时刻）", ylim=(0, 1.04))
    axes[0].legend(loc="lower right")
    for index, uav in enumerate(sorted(run["signed_energy_history"])):
        data = soc_series(run, uav)
        axes[1].plot(data[:, 0], data[:, 1], color=SERIES[index], linewidth=0.9, label=uav)
    axes[1].axhline(run["uav_reserve_wh"], color=RESERVE, linewidth=1, label="90 Wh 储备")
    axes[1].set(ylabel="剩余电量 / Wh", title="UAV 剩余电量")
    axes[1].legend(loc="upper right", ncol=5)
    for row, (key, label) in enumerate(TRIGGERS[:4]):
        times = [e["time_min"] for e in events_of(run, "replanning_triggered") if key in e.get("reasons", [])]
        axes[2].scatter(times, np.full(len(times), row), marker="|", s=120, color=SERIES[row], linewidths=1.2)
        axes[2].text(final * 1.005, row, f"{len(times)}", va="center", fontsize=8, color=INK2)
    axes[2].set_yticks(range(4), [label for _, label in TRIGGERS[:4]])
    axes[2].invert_yaxis()
    axes[2].set_title("重规划触发时刻（右侧为次数）")
    axes[2].grid(axis="y", visible=False)
    decision = {c["round"]: c["decision_time_min"] for c in run["chromosome_history"]}
    pairs = [(decision[p["round"]], p["predicted"]["mission_completion_time_min"])
             for p in run["planning_history"] if p["round"] in decision]
    px, py = zip(*pairs)
    axes[3].plot(px, py, color=SERIES[0], linewidth=1.4, marker="o", markersize=2.5, label="每轮预测完工时刻")
    axes[3].axhline(final, color=INK2, linewidth=0.8)
    axes[3].text(0, final, f" 实际完工 {final:.0f} min", va="bottom", fontsize=8, color=INK2)
    axes[3].set(xlabel="仿真时刻 / min", ylabel="预测完工时刻 / min", title="滚动规划的完工预测")
    axes[3].legend(loc="lower right")
    for axis in axes:
        axis.set_xlim(0, final * 1.03)
    figure.suptitle(f"{city}：执行过程总览（完工时间目标）", x=0.01, ha="left", fontweight="bold")
    figure.tight_layout()
    _save(figure, path)


def fig_gantt(run: dict, city: str, path: Path) -> None:
    """空地平台甘特图：UAV 搜索/回收/悬停/充电，UGV 行驶/充电服务。"""
    colors = dict(search=SERIES[0], recover=SERIES[1], charge=SERIES[2], hover=SERIES[4], drive=SERIES[6])
    labels = dict(search="搜索飞行", recover="返车回收", charge="充电（UAV 受电 / UGV 供电）", hover="悬停等车",
                  drive="UGV 行驶")
    rows = activity_intervals(run)
    final = run["mission_completion_time_min"]
    figure, axis = plt.subplots(figsize=(16, 4.8))
    order = list(rows)
    for row, actor in enumerate(order):
        axis.barh(row, final, color="#f3f3f3", height=0.7)
        by_state: dict[str, list[tuple[float, float]]] = {}
        for start, end, state in rows[actor]:
            by_state.setdefault(state, []).append((start, max(end - start, 0.05)))
        for state, spans in by_state.items():
            axis.broken_barh(spans, (row - 0.32, 0.64), facecolors=colors[state])
        busy = sum(min(e, final) - max(s, 0) for s, e, st in rows[actor] if st != "hover")
        axis.text(final * 1.005, row, f"{busy / final:.0%}", va="center", fontsize=8, color=INK2)
    axis.set_yticks(range(len(order)), order)
    axis.invert_yaxis()
    axis.set_xlim(0, final * 1.04)
    axis.set_xlabel("仿真时刻 / min（右侧为忙碌时间占比）")
    axis.grid(axis="y", visible=False)
    axis.legend(handles=[matplotlib.patches.Patch(color=colors[k], label=labels[k]) for k in colors],
                loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5)
    axis.set_title(f"{city}：空地平台作业甘特图（完工时间目标）", loc="left")
    figure.tight_layout()
    _save(figure, path)


def fig_map_objectives(batch: Batch, name: str, path: Path) -> None:
    """单张地图在五个目标下的五项指标，以该指标最佳值为 100%。"""
    figure, axes = plt.subplots(1, 5, figsize=(17, 3.6), sharey=True)
    for axis, (field, label, scale, higher) in zip(axes, METRICS):
        values = np.asarray([batch.metric(name, o, field) for o in OBJECTIVES]) * scale
        axis.barh(range(len(OBJECTIVES)), values, color=[OBJ_COLOR[o] for o in OBJECTIVES], height=0.6)
        best = values.max() if higher else values.min()
        for row, value in enumerate(values):
            axis.text(value, row, f" {value:.1f}" + (" ★" if value == best else ""), va="center", fontsize=7.5,
                      color=INK2)
        axis.set_title(label, fontsize=9, loc="left")
        axis.grid(axis="y", visible=False)
        axis.margins(x=0.25)
    axes[0].set_yticks(range(len(OBJECTIVES)), [f"优化{OBJ_LABEL[o]}" for o in OBJECTIVES])
    axes[0].invert_yaxis()
    figure.suptitle(f"{batch.city[name]}：五个优化目标的结果对比（★ 为该指标最佳）", x=0.01, ha="left",
                    fontweight="bold")
    figure.tight_layout()
    _save(figure, path)


def render_map(batch: Batch, index: int, name: str) -> Path:
    from .problem_model import ScenarioProvider, segment_coverage_tasks
    from .visualization import save_archive_map_figures

    folder = MAP_DIR / f"map_{index:02d}_{name.split('_', 2)[2]}"
    run = batch.run(name)
    settings = run["simulation_config"]
    config = SimulationConfig(**{k: v for k, v in settings.items() if k in SimulationConfig.__dataclass_fields__})
    capacities = {uav: config.uav_capacity_wh(uav) for uav in run["uav_paths"]}
    scenario = ScenarioProvider.load(NEW_CITY_DIR / name / f"{name}.json", capacities)
    scenario.cells = segment_coverage_tasks(scenario.cells, config.coverage_segment_max_km)
    save_archive_map_figures(scenario, run, folder)
    _style()
    fig_gantt(run, batch.city[name], folder / "04_dispatch_gantt.png")
    fig_process_dashboard(run, batch.city[name], folder / "05_process_dashboard.png")
    fig_map_objectives(batch, name, folder / "06_objective_comparison.png")
    return folder / "01_mission_result.png"


BATCH_FIGURES = (
    ("01_completion_milestones.png", fig_completion_milestones),
    ("02_objective_tradeoffs.png", fig_objective_tradeoffs),
    ("03_objective_relative_cost.png", fig_objective_relative),
    ("04_search_progress.png", fig_progress),
    ("05_map_complexity.png", fig_map_complexity),
    ("06_energy_breakdown.png", fig_energy_breakdown),
    ("07_uav_soc_grid.png", fig_soc_grid),
    ("08_landing_energy_safety.png", fig_landing_energy),
    ("09_energy_prediction_accuracy.png", fig_energy_prediction),
    ("10_replanning_triggers.png", fig_replanning),
    ("11_planning_cost.png", fig_planning_cost),
    ("12_plan_vs_execution.png", fig_plan_drift),
    ("13_alns_policy_statistics.png", fig_alns),
    ("14_uav_time_utilization.png", fig_utilization),
    ("15_task_allocation.png", fig_task_allocation),
    ("16_obstacle_discovery.png", fig_obstacles),
)


def render_all(maps: bool = True, progress=print) -> list[Path]:
    """生成批量分析图和逐图过程图，返回全部输出路径。"""
    _style()
    batch = Batch()
    written = []
    for filename, plot in BATCH_FIGURES:
        plot(batch, FIGURE_DIR / filename)
        written.append(FIGURE_DIR / filename)
        progress(f"图表 {filename}")
    rank = FIGURE_DIR / "17_tripal_rank_among_algorithms.png"
    if fig_rank(batch, rank, RESULT_ARCHIVE_ROOT / "batch_metadata" / "results.sqlite3"):
        written.append(rank)
        progress(f"图表 {rank.name}")
    if maps:
        previews = {}
        for index, name in enumerate(batch.names, 1):
            previews[name] = render_map(batch, index, name)
            written += sorted(previews[name].parent.glob("*.png"))
            progress(f"[{index:02d}/20] {name}")
        _style()
        fig_contact_sheet(batch, FIGURE_DIR / "00_trajectory_contact_sheet.png", previews)
        written.append(FIGURE_DIR / "00_trajectory_contact_sheet.png")
    return written
