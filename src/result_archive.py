# -*- coding: utf-8 -*-
"""开发者: NBT
开发时间: 2026-12-14
功能说明: 校验 20.1 正式归档中的 TRIPAL 原始调度输出，提炼逐例摘要并导出汇总表
版本号：2.0
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from config import ARCHIVE_TEST_DIR, RESULT_ARCHIVE_ROOT

ALGORITHM = "TRIPAL"
SEED = 20260818
OBJECTIVES = ("mission_completion_time_min", "total_energy_wh", "reserve_margin_wh",
              "combined_distance_km", "priority_weighted_search_completion_time_min")
PRIMARY_OBJECTIVE = OBJECTIVES[0]
DIGEST_DIR = ARCHIVE_TEST_DIR / "digests"
DIGEST_VERSION = 1
# 观测事件数量占原始事件的 95% 以上，摘要只保留统计量；其余事件去掉逐秒风场后全部保留。
OBSERVATION_EVENTS = {"uav_energy_observation", "ugv_energy_observation"}
RATIO_BINS = [round(0.5 + 0.02 * index, 2) for index in range(51)]  # 实际/基线窗口能耗比 0.5–1.5。


def run_dir(scenario: str, objective: str, root: Path = RESULT_ARCHIVE_ROOT) -> Path:
    return root / "algorithm_runs" / ALGORITHM / scenario / f"objective_{objective}" / f"seed_{SEED}"


def scenarios(root: Path = RESULT_ARCHIVE_ROOT) -> list[str]:
    names = sorted(path.name for path in (root / "algorithm_runs" / ALGORITHM).iterdir() if path.is_dir())
    if len(names) != 20:
        raise ValueError(f"TRIPAL 归档应有 20 张地图，实际 {len(names)}")
    return names


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def load_raw(path: Path) -> dict:
    """读取 zstd 或 gzip 压缩的完整 sim.run() 结果。"""
    if path.suffix == ".zst":
        import zstandard
        with path.open("rb") as stream:
            payload = zstandard.ZstdDecompressor().stream_reader(stream).read()
    else:
        payload = gzip.decompress(path.read_bytes())
    return json.loads(payload)


def _decimate(history: list, limit: int = 1200) -> list:
    """按时间分箱保留每箱最小、最大电量和首末点，使低谷与充电峰值不被抽稀抹掉。"""
    if len(history) <= limit:
        return [[round(t, 4), round(v, 3)] for t, v in history]
    size = math.ceil(len(history) / (limit // 2))
    kept = {0, len(history) - 1}
    for start in range(0, len(history), size):
        chunk = range(start, min(start + size, len(history)))
        kept.add(min(chunk, key=lambda i: history[i][1]))
        kept.add(max(chunk, key=lambda i: history[i][1]))
    return [[round(history[i][0], 4), round(history[i][1], 3)] for i in sorted(kept)]


def _histogram(values: list[float], edges: list[float]) -> list[int]:
    counts = [0] * (len(edges) + 1)  # 首末两格分别为下溢和上溢。
    for value in values:
        index = next((i for i, edge in enumerate(edges) if value < edge), len(edges))
        counts[index] += 1
    return counts


def _observation_stats(events: list[dict]) -> dict:
    """统计 5 s 计量窗口的在线能耗校正效果。"""
    uav = [e for e in events if e["event"] == "uav_energy_observation"]
    ugv = [e for e in events if e["event"] == "ugv_energy_observation"]
    ratios = [e["window_actual_wh"] / e["window_baseline_wh"] for e in uav if e.get("window_baseline_wh")]
    inside = sum(e["lower_before_update_wh"] <= e["window_actual_wh"] <= e["upper_before_update_wh"]
                 for e in uav if e.get("upper_before_update_wh") is not None)
    before = [abs(e["window_actual_wh"] - e["forecast_before_update_wh"]) for e in uav
              if e.get("forecast_before_update_wh") is not None]
    base = [abs(e["window_actual_wh"] - e["window_baseline_wh"]) for e in uav if e.get("window_baseline_wh")]
    ugv_ratios = [e["window_actual_wh"] / e["window_baseline_wh"] for e in ugv if e.get("window_baseline_wh")]
    return dict(
        uav_windows=len(uav), ugv_windows=len(ugv),
        uav_ratio_hist=_histogram(ratios, RATIO_BINS), ugv_ratio_hist=_histogram(ugv_ratios, RATIO_BINS),
        uav_ratio_mean=sum(ratios) / len(ratios) if ratios else None,
        ugv_ratio_mean=sum(ugv_ratios) / len(ugv_ratios) if ugv_ratios else None,
        uav_interval_hits=inside,
        uav_abs_error_before_update_wh=sum(before), uav_abs_error_baseline_wh=sum(base),
        uav_exceed_windows=sum(bool(e.get("exceeds_limit")) for e in uav),
        uav_replan_windows=sum(bool(e.get("replan_reason")) for e in uav),
        rls_updates=max((e.get("rls_update_count", 0) for e in uav), default=0),
    )


def _slim_planning(record: dict) -> dict:
    alns = record.get("alns_history", [])
    return dict(
        round=record["round"], phase=record["phase"], remaining_tasks=record["remaining_tasks"],
        gene_count=record["gene_count"], unassigned=len(record.get("unassigned_tasks", [])),
        predicted=record.get("predicted_metrics", {}), weighted_objective=record.get("weighted_objective"),
        repair=record.get("repair_statistics", {}),
        alns_iterations=len(alns), alns_improved=sum(bool(a.get("improved")) for a in alns),
        alns_feasible=sum(bool(a.get("feasible")) for a in alns),
        alns_operators=[[a.get("operator"), a.get("repair"), bool(a.get("improved"))] for a in alns],
        forced_recovery=record.get("forced_recovery_uav_ids", []),
        known_blocked=len(record.get("known_blocked_edges", [])),
    )


def _slim_chromosome(record: dict) -> dict:
    actions: dict[str, int] = {}
    for gene in record["genes"]:
        actions[gene["action"]] = actions.get(gene["action"], 0) + 1
    return dict(round=record["round"], decision_time_min=record["decision_time_min"],
                published_time_min=record.get("published_time_min"), phase=record.get("phase"),
                genes=len(record["genes"]), dispatch=len(record.get("dispatch_genes", [])),
                unassigned=len(record.get("unassigned_task_ids", [])), actions=actions,
                commitments=len(record.get("recovery_commitments", [])))


def digest(raw: dict, manifest: dict) -> dict:
    """把一次完整仿真压缩为绘图摘要；所有统计都直接由原始事件和规划记录计算。"""
    events = raw["events"]
    slim_events = []
    for event in events:
        if event["event"] in OBSERVATION_EVENTS:
            continue
        slim_events.append({k: v for k, v in event.items() if k != "wind_trace"})
    initial = raw["chromosome_history"][0] if raw.get("chromosome_history") else None
    kept = {k: raw[k] for k in (
        "scenario", "scenario_name", "scenario_type", "algorithm", "objective", "seed", "uav_speed_kmh",
        "ugv_speed_kmh", "uav_reserve_wh", "uav_battery_limits_wh", "confidence", "hidden_obstacles",
        "discovered_obstacles", "ugv_routes", "uav_paths", "covered_cells", "victims_found", "victims_missing",
        "coverage_task_parts", "task_counts", "uav_search_task_counts", "final_execution_state",
        "event_statistics", "event_type_counts", "first_depletions", "runtime_seconds", "simulation_config",
        "summary_metrics", "round_metrics", "energy_model_version", "execution_protocol",
    ) if k in raw}
    kept.update(
        digest_version=DIGEST_VERSION, manifest=manifest, events=slim_events,
        uav_energy_history={k: _decimate(v) for k, v in raw["uav_energy_history"].items()},
        signed_energy_history={k: _decimate(v) for k, v in raw.get("signed_energy_history", {}).items()},
        planning_history=[_slim_planning(record) for record in raw["planning_history"]],
        chromosome_history=[_slim_chromosome(record) for record in raw.get("chromosome_history", [])],
        initial_genes=[{k: g.get(k) for k in ("task_id", "task_type", "uav_id", "ugv_id", "action", "stage",
                                               "start_time_min", "end_time_min", "energy_upper_wh",
                                               "charge_minutes")}
                       for g in initial["genes"]] if initial else [],
        observation_stats=_observation_stats(events),
    )
    # 摘要沿用完整结果的指标键，便于复用单场景绘图函数。
    for key, value in raw.get("summary_metrics", {}).items():
        kept.setdefault(key, value)
    return kept


def _extract(task: tuple[str, str, str, str]) -> tuple[str, str, dict]:
    scenario, objective, root, target = task
    folder = run_dir(scenario, objective, Path(root))
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    raw_path = folder / manifest["result_file"]
    checks = dict(sha256_ok=_sha256(raw_path) == manifest["result_sha256"])
    if not checks["sha256_ok"]:
        raise ValueError(f"结果文件校验值不一致：{raw_path}")
    raw = load_raw(raw_path)
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    checks.update(
        events_ok=len(raw["events"]) == manifest["event_count"],
        planning_ok=len(raw["planning_history"]) == manifest["planning_record_count"],
        identity_ok=(raw["algorithm"], raw["objective"], raw["seed"]) == (ALGORITHM, objective, SEED)
        and manifest["scenario"] == raw["scenario"],
        metrics_ok=all(raw.get(k) == metrics.get(k) for k in ("mission_completion_time_min", "total_energy_wh",
                                                                "objective_value", "coverage_ratio")),
    )
    if not all(checks.values()):
        raise ValueError(f"原始结果与清单不一致：{raw_path} {checks}")
    summary = digest(raw, dict(manifest, result_path=raw_path.relative_to(Path(root)).as_posix(),
                               result_bytes=raw_path.stat().st_size, checks=checks))
    del raw
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(gzip.compress(json.dumps(summary, ensure_ascii=False).encode("utf-8"), 6))
    temporary.replace(path)
    return scenario, objective, metrics


def digest_path(scenario: str, objective: str) -> Path:
    return DIGEST_DIR / objective / f"{scenario}.json.gz"


def load_digest(scenario: str, objective: str = PRIMARY_OBJECTIVE) -> dict:
    return json.loads(gzip.decompress(digest_path(scenario, objective).read_bytes()))


def _digest_current(scenario: str, objective: str, root: Path) -> bool:
    path = digest_path(scenario, objective)
    if not path.is_file():
        return False
    manifest = json.loads((run_dir(scenario, objective, root) / "manifest.json").read_text(encoding="utf-8"))
    try:
        cached = load_digest(scenario, objective)
    except (OSError, ValueError):
        return False
    return (cached.get("digest_version") == DIGEST_VERSION
            and cached["manifest"]["result_sha256"] == manifest["result_sha256"])


def extract_archive(root: Path = RESULT_ARCHIVE_ROOT, workers: int = 2, force: bool = False,
                    progress=print) -> list[dict]:
    """校验 100 份原始调度输出，生成摘要并写出汇总 CSV/JSON。"""
    root = Path(root)
    names = scenarios(root)
    tasks = [(s, o, str(root), str(digest_path(s, o))) for o in OBJECTIVES for s in names
             if force or not _digest_current(s, o, root)]
    if tasks:
        progress(f"提炼 {len(tasks)} 份原始结果（{workers} 进程）")
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(tasks)))) as executor:
            for index, (scenario, objective, _) in enumerate(executor.map(_extract, tasks), 1):
                progress(f"[{index:03d}/{len(tasks)}] {objective} / {scenario}")
    rows = []
    for objective in OBJECTIVES:
        for scenario in names:
            metrics = json.loads((run_dir(scenario, objective, root) / "metrics.json").read_text(encoding="utf-8"))
            rows.append(dict(metrics, scenario=scenario,
                             result_path=f"algorithm_runs/{ALGORITHM}/{scenario}/objective_{objective}/seed_{SEED}"))
    _write_summaries(rows, root)
    return rows


def _write_table(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})
    temporary.replace(path)


def _write_summaries(rows: list[dict], root: Path) -> None:
    ARCHIVE_TEST_DIR.mkdir(parents=True, exist_ok=True)
    primary = [row for row in rows if row["objective"] == PRIMARY_OBJECTIVE]
    _write_table(ARCHIVE_TEST_DIR / "objective_summary.csv", rows)
    _write_table(ARCHIVE_TEST_DIR / "benchmark_summary.csv", primary)
    completed = [row for row in primary if row["mission_completion_time_min"] is not None]
    summary = dict(
        source=str(root), algorithm=ALGORITHM, seed=SEED, objective=PRIMARY_OBJECTIVE,
        scenario_count=len(primary), completed_count=len(completed),
        mean_mission_completion_time_min=sum(r["mission_completion_time_min"] for r in completed) / len(completed),
        rows=primary,
    )
    path = ARCHIVE_TEST_DIR / "benchmark_summary.json"
    path.with_name(path.name + ".tmp").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")
    path.with_name(path.name + ".tmp").replace(path)
    manifests = []
    for row in rows:
        cached = load_digest(row["scenario"], row["objective"])["manifest"]
        manifests.append({k: cached[k] for k in ("scenario", "objective", "code_version", "result_path",
                                                  "result_sha256", "result_bytes", "event_count",
                                                  "planning_record_count", "checks")})
    path = ARCHIVE_TEST_DIR / "source_manifest.json"
    path.write_text(json.dumps(dict(archive_root=str(root), algorithm=ALGORITHM, seed=SEED,
                                    runs=len(manifests), verified=sum(all(m["checks"].values()) for m in manifests),
                                    entries=manifests), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
