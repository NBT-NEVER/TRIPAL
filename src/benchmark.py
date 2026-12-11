# _*_coding:UTF-8_*_
"""
开发者: NBT
开发时间: 2026-11-11
文件名: benchmark.py
功能说明: 批量运行十类不规则灾区场景并比较不同能量置信度
版本号：2.0
"""

from __future__ import annotations

import csv
import json
import math
import shutil
from dataclasses import asdict
from gc import collect
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
from PIL import Image

from config import BATCH_CONTACT_FIGURE, BATCH_CSV, BATCH_JSON, BATCH_MAP_DIR, BATCH_MAP_VIZ_DIR, BATCH_OUTPUT_DIRS, BATCH_OUTPUT_FILES, BATCH_PERFORMANCE_FIGURE, BATCH_SCENARIO_RESULT_DIR, CONFIDENCE_CSV, CONFIDENCE_FIGURE, LEGACY_ROOT_OUTPUT_FILES, MAPS_ONLY_DIR, OUT_DIR, SINGLE_SCENARIO_OUTPUT_FILES, SimulationConfig, ensure_directories
from .scenario_factory import scenario_paths, test_scenario_paths
from config import EXECUTION_PROTOCOL
from config import model_output_path
from .simulation import SearchRescueSimulation
from .problem_model import ScenarioProvider, segment_coverage_tasks
from .visualization import _configure_fonts, _save_figure_safely, _save_batch_performance, _save_scenario_contact_sheet, save_map_only, save_scenario_overview, save_test_visualizations


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """功能：把批量统计记录写入 UTF-8 CSV。
    参数：path 为输出路径，rows 为记录列表。
    返回：无。
    调用位置：批量基准和置信度对比。
    """

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]) if rows else ["scenario_file"])  # 使用首行字段顺序的 CSV 写入器。
        writer.writeheader()
        writer.writerows(rows)


def _clear_previous_benchmark_outputs() -> None:
    """功能：删除上一次批量运行产生的根目录兼容文件和十地图结果目录。
    参数：无，清理范围由 config.py 的显式产物清单限定。
    返回：无。
    调用位置：run_benchmark_suite 开始处。
    """

    output_root = OUT_DIR.resolve()
    for path in (*SINGLE_SCENARIO_OUTPUT_FILES, *LEGACY_ROOT_OUTPUT_FILES, *BATCH_OUTPUT_FILES, *BATCH_OUTPUT_DIRS):
        resolved = path.resolve()
        if output_root not in resolved.parents:
            raise ValueError(f"拒绝清理 out 目录之外的路径：{resolved}")
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
    ensure_directories()


def _result_row(result: dict[str, object], path: Path) -> dict[str, object]:
    """功能：提取单场景批量指标。
    参数：result 为仿真结果，path 为场景文件。
    返回：CSV 行字典。
    调用位置：run_benchmark_suite。
    """

    network = result["evaluation_network"]  # 当前场景的候选评价网络统计。
    events = result["events"]  # 用于统计搜索任务和按需补能次数的事件列表。
    search_task_count = sum(event.get("event") == "uav_search" for event in events)
    charge_count = sum(event.get("event") == "uav_charge" for event in events)
    reserve_margins = [float(event["raw_reserve_margin_wh"]) for event in events
                       if event.get("event") == "uav_energy_trace" and "raw_reserve_margin_wh" in event]
    recorded_minimum = float(result["minimum_uav_energy_wh"])
    reserve = float(result["uav_reserve_wh"])
    minimum_margin = min(reserve_margins, default=recorded_minimum - reserve)
    task_counts = list(result["uav_search_task_counts"].values())
    task_count_mean = sum(task_counts) / max(1, len(task_counts))
    task_count_std = math.sqrt(sum((count - task_count_mean) ** 2 for count in task_counts) / max(1, len(task_counts)))
    fairness_index = sum(task_counts) ** 2 / max(1, len(task_counts) * sum(count**2 for count in task_counts))
    return {
        "scenario_file": path.name,
        "scenario_type": result["scenario_type"],
        "confidence": result["confidence"],
        "coverage_ratio": result["coverage_ratio"],
        "victims_found": len(result["victims_found"]),
        "victims_missing": "|".join(result.get("victims_missing", ())),
        "all_victims_found": result["all_victims_found"],
        "all_search_tasks_completed": result["all_search_tasks_completed"],
        "all_uavs_recovered": result["all_uavs_recovered"],
        "remaining_search_cells": len(result["remaining_search_cells"]),
        "stop_reason": result["stop_reason"],
        "minimum_uav_energy_wh": result["minimum_uav_energy_wh"],
        "safety_reserve_satisfied": result["safety_reserve_satisfied"],
        "mission_time_min": result["mission_time_min"],
        "all_victims_found_time_min": result.get("all_victims_found_time_min"),
        "all_search_tasks_completed_time_min": result.get("all_search_tasks_completed_time_min"),
        "mission_completion_time_min": result.get("mission_completion_time_min"),
        "uav_count": result.get("uav_count", 4), "ugv_count": result.get("ugv_count", 2),
        "charging_wait_time_min": result.get("charging_wait_time_min", 0),
        "charging_time_min": result.get("charging_time_min", 0),
        "total_energy_wh": result.get("total_energy_wh", 0),
        "uav_energy_wh": result.get("uav_energy_wh", 0),
        "ugv_path_km": result.get("ugv_path_km", 0),
        "search_task_count": search_task_count,
        "active_uav_count": sum(count > 0 for count in task_counts),
        "min_uav_task_count": min(task_counts, default=0),
        "max_uav_task_count": max(task_counts, default=0),
        "uav_task_count_range": max(task_counts, default=0) - min(task_counts, default=0),
        "uav_task_count_std": task_count_std,
        "uav_task_fairness_index": fairness_index,
        "charge_count": charge_count,
        "hover_wait_count": sum(event.get("event") == "uav_hover_wait" for event in events),
        "hover_wait_minutes": sum(float(event.get("wait_minutes", 0.0)) for event in events if event.get("event") == "uav_hover_wait"),
        "hover_energy_wh": sum(float(event.get("actual_energy_wh", 0.0)) for event in events if event.get("event") == "uav_hover_wait"),
        "charge_per_task": charge_count / max(1, search_task_count),
        "uav_reserve_wh": result["uav_reserve_wh"],
        "energy_limited_count": sum(bool(event.get("energy_limited")) for event in events if event.get("event") == "uav_energy_trace"),
        "raw_reserve_violation_count": sum(margin < -1e-7 for margin in reserve_margins),
        "raw_minimum_uav_energy_wh": round(min(recorded_minimum, reserve + minimum_margin), 4),
        "raw_reserve_max_deficit_wh": round(max(0.0, reserve - recorded_minimum, -minimum_margin), 4),
        "hidden_obstacle_count": len(result["hidden_obstacles"]),
        "discovered_obstacle_count": len(result["discovered_obstacles"]),
        "route_scout_observations": result.get("route_scout_observations", 0),
        "candidate_count": network["candidate_count"],
        "feasible_count": network["feasible_count"],
        "feasible_ratio": network["feasible_ratio"],
        "solver_time_ms": result["solver_time_ms"],
        "planning_cpu_ms": result["planning_cpu_ms"],
        **result.get("event_statistics", {}),
    }


def _save_incidents(result: dict, result_path: Path, source: Path) -> None:
    """为每个场景保留未完成任务和储备缺口的事件证据。"""
    events = result["events"]
    missing = set(result["remaining_search_cells"])
    histories = result.get("chromosome_history", ())
    last = histories[-1] if histories else {}
    final_genes = {g["task_id"]: g for g in last.get("genes", ()) if g["task_id"] in missing}
    final_unassigned = set(last.get("unassigned_task_ids", ()))
    last_task_plans, last_task_events = {}, {}
    remaining = missing.copy()
    for snapshot in reversed(histories):
        plans = {gene["task_id"]: gene for gene in snapshot.get("genes", ())
                 if gene["task_id"] in remaining}
        unassigned = remaining.intersection(snapshot.get("unassigned_task_ids", ()))
        for task in unassigned | plans.keys():
            last_task_plans[task] = {"round": snapshot["round"],
                                     "published_time_min": snapshot["published_time_min"],
                                     "unassigned": task in unassigned, "gene": plans.get(task)}
        remaining.difference_update(unassigned | plans.keys())
        if not remaining:
            break
    platforms, observations, contexts = {}, {}, []
    for i, event in enumerate(events):
        actor, kind = event["actor"], event["event"]
        if kind in {"chromosome_action_started", "uav_landing", "uav_charge", "uav_hover_wait", "ugv_move"}:
            platforms.setdefault(actor, {})[kind] = event
        task = event.get("task_id") or event.get("cell_id")
        if task in missing and kind in {"planned_action_infeasible", "chromosome_action_started", "uav_search", "task_released"}:
            last_task_events.setdefault(task, {})[kind] = event
        if kind == "uav_energy_observation":
            observations[actor] = event
        if kind != "uav_energy_trace" or event.get("raw_reserve_margin_wh", 0) >= -1e-7:
            continue
        nearby = [other for other in events[i + 1:i + 24]
                  if other["actor"] == actor and other["time_min"] == event["time_min"]
                  and other["event"] in {"uav_search", "uav_reposition", "uav_landing"}]
        contexts.append({
            "event": {key: value for key, value in event.items() if key != "wind_trace"},
            "last_action": platforms.get(actor, {}).get("chromosome_action_started"),
            "last_hover": platforms.get(actor, {}).get("uav_hover_wait"),
            "last_energy_observation": observations.get(actor),
            "platform_context": {key: dict(value) for key, value in platforms.items()},
            "same_time_events": nearby,
        })
    recent_event_types = {"replanning_triggered", "planning_completed", "chromosome_action_started",
                          "uav_landing", "uav_charge", "obstacle_shared", "victim_found", "cell_covered",
                          "planned_action_infeasible", "ugv_move", "uav_search", "uav_hover_wait",
                          "road_edge_observed", "replan_policy_decision"}
    recent_events = [e for e in events if e["event"] in recent_event_types][-24:]
    detail = {
        "scenario_file": source.name,
        "stop_reason": result["stop_reason"],
        "mission_time_min": result["mission_time_min"],
        "coverage_ratio": result["coverage_ratio"],
        "victims_found": result["victims_found"],
        "victim_discoveries": [event for event in events if event["event"] == "victim_found"],
        "victims_missing": result.get("victims_missing", []),
        "all_victims_found_time_min": result.get("all_victims_found_time_min"),
        "all_uavs_recovered": result["all_uavs_recovered"],
        "remaining_original_tasks": result.get("remaining_original_tasks", []),
        "remaining_tasks": [{"task_id": task, "last_unassigned": task in final_unassigned,
                             "last_gene": final_genes.get(task),
                             "last_plan_containing_task": last_task_plans.get(task),
                             "last_task_events": last_task_events.get(task, {})}
                            for task in sorted(missing)],
        "last_planning_snapshot": result.get("planning_history", [])[-1:],
        "last_platform_events": platforms,
        "last_dispatch_round": result.get("event_statistics", {}).get("effective_dispatch_rounds"),
        "last_recorded_uav_energy": {actor: history[-1] for actor, history in result.get("uav_energy_history", {}).items()
                                     if history},
        "optional_route_scouts": [event for event in events
                                  if event["event"] == "road_edge_observed" and event.get("optional")],
        "raw_reserve_violations": contexts,
        "recent_events": recent_events,
    }
    destination = result_path.parent.parent / "incident_evidence" / result_path.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(detail, file, ensure_ascii=False, indent=2, allow_nan=False)
    temporary.replace(destination)


def _run_benchmark_scenario(config: SimulationConfig, path: Path, index: int, include_plots: bool, verbose: bool, resume: bool = False, results_only: bool = False) -> dict[str, object]:
    """功能：在独立进程完成一个场景并保存其真实结果及全部图表。
    参数：配置、场景路径、编号、是否输出概览和终端进度开关。
    返回：单场景汇总行。
    调用位置：批量运行器的串行或并行工作进程。
    """

    started = perf_counter()
    def progress(message: str) -> None:
        if verbose and not message.startswith("事件 "):
            print(f"[{index:02d}] {message}", flush=True)
    result_path = BATCH_SCENARIO_RESULT_DIR / f"{path.stem}.json"
    result = None
    reused_simulation = resume and result_path.exists()
    scenario_digest = sha256(path.read_bytes()).hexdigest()
    policy_digest = sha256(Path(config.graph_policy_checkpoint).read_bytes()).hexdigest() if config.graph_policy_checkpoint else None
    rolling_digest = sha256(Path(config.rolling_policy_checkpoint).read_bytes()).hexdigest() if config.rolling_policy_checkpoint else None
    if reused_simulation:
        collect()  # 读取下一份完整结果前释放上一场景关闭的图形缓冲。
        with result_path.open(encoding="utf-8") as file:
            result = json.load(file)
        saved_config = dict(result.get("simulation_config", {}))
        expected_config = asdict(config)
        for settings in (saved_config, expected_config):
            settings.pop("batch_workers", None)
            for key in ("graph_policy_checkpoint", "rolling_policy_checkpoint"):
                if settings.get(key):
                    settings[key] = str(model_output_path(Path(settings[key])))
        # JSON 数组与 dataclass 中元组统一后比较，禁止混用不同配置的结果。
        expected_config = json.loads(json.dumps(expected_config))
        if (saved_config != expected_config or result.get("execution_protocol") != EXECUTION_PROTOCOL
                or result.get("scenario_sha256", scenario_digest) != scenario_digest
                or result.get("policy_checkpoint_sha256") != policy_digest
                or result.get("rolling_checkpoint_sha256") != rolling_digest):
            raise ValueError(f"断点结果配置不一致，不能复用：{result_path}")
        progress(f"复用已保存仿真：{path.name}")
    if result is None:
        simulation = SearchRescueSimulation(config, path, progress_callback=progress)
        try:
            result = simulation.run()
        except Exception:
            from .logging_utils import get_run_logger
            get_run_logger().exception("场景运行失败：%s", path.name)
            raise
        result["simulation_config"] = asdict(config)
        result["scenario_sha256"] = scenario_digest
        result["policy_checkpoint_sha256"] = policy_digest
        result["rolling_checkpoint_sha256"] = rolling_digest
        result["benchmark_wall_time_seconds"] = round(perf_counter() - started, 3)
        temporary = result_path.with_suffix(".json.tmp")
        with temporary.open("w", encoding="utf-8") as file:
            json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
        temporary.replace(result_path)
        _save_incidents(result, result_path, path)
        if results_only:
            return _result_row(result, path) | {"wall_time_seconds": result["benchmark_wall_time_seconds"],
                                                "resume_processing_seconds": None}
        scenario = simulation.scenario
        del simulation
    elif results_only:
        if "events" in result:
            _save_incidents(result, result_path, path)
        return _result_row(result, path) | {"wall_time_seconds": result.get("benchmark_wall_time_seconds"),
                                            "resume_processing_seconds": round(perf_counter() - started, 3)}
    else:
        capacities = {f"UAV-{index}": config.uav_capacity_wh(f"UAV-{index}") for index in range(1, 5)}
        scenario = ScenarioProvider.load(path, capacities)
        scenario.cells = segment_coverage_tasks(scenario.cells, config.coverage_segment_max_km)
        # 复绘只读取动作统计和轨迹。原始逐秒能耗和计划历史仍保留在场景文件。
        result.pop("chromosome_history", None)
        for event in result.get("events", ()):
            event.pop("wind_trace", None)
    collect()  # 绘图前回收仿真中的能耗、路径和规划缓存。
    map_name = path.stem.split("_", 1)[1]
    figure_dir = BATCH_MAP_VIZ_DIR / f"map_{index:02d}_{map_name}"
    expected_figures = ("01_mission_result.png", "02_scenario_overview.png", "03_ugv_road_paths.png", "04_uav_air_paths.png", "05_layered_ground_air_paths.png", "06_path_length_comparison.png", "07_metric_dashboard.png", "08_dispatch_schedule.png", "09_uav_ugv_energy.png", "10_motion_energy.gif")
    complete_figures = all((figure_dir / name).is_file() for name in expected_figures)
    if complete_figures:
        try:
            with Image.open(figure_dir / "10_motion_energy.gif") as gif:
                complete_figures = gif.n_frames == 96
                gif.seek(gif.n_frames - 1)
                gif.load()
        except (OSError, EOFError):
            complete_figures = False
    if not resume or not complete_figures:
        save_test_visualizations(scenario, result, figure_dir, resume=resume)
    blocked_edges = {tuple(edge) for edge in result.get("blocked_edges", [])}
    map_only_path = MAPS_ONLY_DIR / f"{path.stem}_map_only.png"
    overview_path = BATCH_MAP_DIR / f"{path.stem}.png"
    if not resume or not map_only_path.is_file():
        save_map_only(scenario, map_only_path, blocked_edges=blocked_edges)
    if include_plots and (not resume or not overview_path.is_file()):
        save_scenario_overview(scenario, overview_path, blocked_edges=blocked_edges)
    row = _result_row(result, path)
    elapsed = round(perf_counter() - started, 3)
    row["wall_time_seconds"] = result.get("benchmark_wall_time_seconds")
    row["resume_processing_seconds"] = elapsed if reused_simulation else None
    return row


def run_benchmark_suite(
    config: SimulationConfig,
    include_plots: bool = False,
    progress_callback: Callable[[str], None] | None = print,
    resume: bool = False,
    results_only: bool = False,
) -> dict[str, object]:
    """功能：运行原始图和城市留出图并输出批量性能表。
    参数：config 为基础仿真配置，include_plots 控制是否生成图片。
    返回：批量统计字典。
    调用位置：main.py 的 --batch 模式。
    """

    paths = test_scenario_paths()
    if resume:
        ensure_directories()
    else:
        _clear_previous_benchmark_outputs()
    rows: list[dict[str, object]] = []  # 每个元素对应一个场景的关键性能指标。
    if progress_callback:
        progress_callback(f"批量仿真开始：共 {len(paths)} 个场景，图片输出={'开启' if include_plots else '关闭'}")
    workers = min(config.batch_workers, len(paths))
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_run_benchmark_scenario, config, path, index, include_plots, bool(progress_callback), resume, results_only) for index, path in enumerate(paths, 1)]
            for future in as_completed(futures):
                rows.append(future.result())
                rows.sort(key=lambda row: row["scenario_file"])
                _write_csv(BATCH_CSV, rows)  # 每场景落盘，不等整个批次结束。
    else:
        for index, path in enumerate(paths, 1):
            rows.append(_run_benchmark_scenario(config, path, index, include_plots, bool(progress_callback), resume, results_only))
            _write_csv(BATCH_CSV, rows)
    _write_csv(BATCH_CSV, rows)
    complete_times = {key: [float(row[key]) for row in rows if row[key] is not None] for key in ("all_victims_found_time_min", "mission_completion_time_min")}
    summary = {  # 逐场景记录与总体均值。
        "scenario_count": len(rows),
        "rows": rows,
        "mean_coverage_ratio": sum(float(row["coverage_ratio"]) for row in rows) / max(1, len(rows)),
        "mean_mission_time_min": sum(float(row["mission_time_min"]) for row in rows) / max(1, len(rows)),
        "mean_all_victims_found_time_min": sum(complete_times["all_victims_found_time_min"]) / len(complete_times["all_victims_found_time_min"]) if complete_times["all_victims_found_time_min"] else None,
        "mean_mission_completion_time_min": sum(complete_times["mission_completion_time_min"]) / len(complete_times["mission_completion_time_min"]) if complete_times["mission_completion_time_min"] else None,
        "all_victims_found_time_valid_count": len(complete_times["all_victims_found_time_min"]),
        "mission_completion_time_valid_count": len(complete_times["mission_completion_time_min"]),
        "mean_solver_time_ms": sum(float(row["solver_time_ms"]) for row in rows) / max(1, len(rows)),
        "all_scenarios_found_every_victim": all(bool(row["all_victims_found"]) for row in rows),
        "all_scenarios_completed_search_tasks": all(bool(row["all_search_tasks_completed"]) for row in rows),
        "all_scenarios_satisfied_energy_reserve": all(bool(row["safety_reserve_satisfied"]) for row in rows),
        "all_scenarios_satisfied_raw_energy_reserve": all(
            not row["raw_reserve_violation_count"]
            and float(row["raw_minimum_uav_energy_wh"]) >= float(row["uav_reserve_wh"]) for row in rows),
        "raw_reserve_violation_count": sum(int(row["raw_reserve_violation_count"]) for row in rows),
        "raw_reserve_max_deficit_wh": max((float(row["raw_reserve_max_deficit_wh"]) for row in rows), default=0.0),
    }
    BATCH_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    if not results_only:
        _save_batch_performance(BATCH_PERFORMANCE_FIGURE)
        _save_scenario_contact_sheet(BATCH_CONTACT_FIGURE)
    if progress_callback:
        progress_callback(
            f"批量仿真完成：{summary['scenario_count']} 个场景，"
            f"平均覆盖率 {summary['mean_coverage_ratio']:.1%}，"
            f"平均任务时间 {summary['mean_mission_time_min']:.2f} min，"
            f"全部人员发现={summary['all_scenarios_found_every_victim']}，"
            f"全部搜索单元完成={summary['all_scenarios_completed_search_tasks']}，"
            f"未截断能耗全部满足安全储备={summary['all_scenarios_satisfied_raw_energy_reserve']}，"
            f"原始超限={summary['raw_reserve_violation_count']} 次，"
            f"最大缺口={summary['raw_reserve_max_deficit_wh']:.2f} Wh"
        )
    return summary


def compare_confidence(config: SimulationConfig, levels: tuple[float, ...] = (0.80, 0.90, 0.95, 0.99)) -> list[dict[str, object]]:
    """功能：在同一场景和随机种子下比较置信度影响。
    参数：config 为基础配置，levels 为置信度序列。
    返回：置信度、可行候选、任务时间和求解时间记录。
    调用位置：main.py 的 --compare-confidence 模式。
    """

    ensure_directories()
    path = scenario_paths()[0]  # 置信度对照固定使用第一张地图，控制场景变量。
    rows: list[dict[str, object]] = []  # 每个置信度水平的一行对照指标。
    for level in levels:
        config_i = SimulationConfig(**{**config.__dict__, "confidence": level})  # 仅替换置信度后的配置。
        result = SearchRescueSimulation(config_i, path).run()  # 当前置信度下的仿真结果。
        network = result["evaluation_network"]  # 当前置信度下的候选可行性统计。
        rows.append({
            "confidence": level,
            "coverage_ratio": result["coverage_ratio"],
            "mission_time_min": result["mission_time_min"],
            "candidate_count": network["candidate_count"],
            "feasible_count": network["feasible_count"],
            "feasible_ratio": network["feasible_ratio"],
            "solver_time_ms": result["solver_time_ms"],
            "planning_cpu_ms": result["planning_cpu_ms"],
        })
    _write_csv(CONFIDENCE_CSV, rows)
    _configure_fonts()
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=160)  # 左图展示可行性，右图展示求解工作量。
    axes[0].plot([row["confidence"] for row in rows], [row["feasible_count"] for row in rows], marker="o")
    axes[0].set(xlabel="置信度 α", ylabel="可行候选数", title="置信度与可行性")
    axes[1].plot([row["confidence"] for row in rows], [row["solver_time_ms"] for row in rows], marker="o", color="#c0392b")
    axes[1].set(xlabel="置信度 α", ylabel="求解时间 / ms", title="置信度与求解工作量")
    for axis in axes:
        axis.grid(True, linestyle=":", alpha=0.4)
    figure.tight_layout()
    _save_figure_safely(figure, CONFIDENCE_FIGURE)
    plt.close(figure)
    return rows
