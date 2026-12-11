# -*- coding: utf-8 -*-
"""开发者: NBT
开发时间: 2026-12-08
功能说明: 校验 new-city 地图和部署权重，从 compare 归档导出 TRIPAL 完工时间目标结果。
版本号：2.0
"""
import csv
from contextlib import closing
import hashlib
import json
import sqlite3
from statistics import mean

from config import (ARCHIVE_TEST_DIR, COMPARE_DATABASE, COMPARE_INPUT_HASHES, GRAPH_POLICY_CHECKPOINT,
                    MODEL_ARCHIVE_DIR, NEW_CITY_DIR, ROLLING_POLICY_CHECKPOINT)
from .scenario_factory import test_scenario_paths


def export_completion_results():
    hashes = json.loads(COMPARE_INPUT_HASHES.read_bytes())
    paths = test_scenario_paths()
    with (NEW_CITY_DIR / "index.csv").open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    for record in records:
        for field in ("scenario_json", "terrain_npz"):
            relative = record[field]
            digest = hashlib.sha256((NEW_CITY_DIR / relative).read_bytes()).hexdigest()
            if digest != hashes["data/compare/test/new-city/" + relative]:
                raise ValueError(f"测试文件与 compare 输入不一致：{relative}")
    for model in (GRAPH_POLICY_CHECKPOINT, ROLLING_POLICY_CHECKPOINT):
        key = "model/" + model.relative_to(MODEL_ARCHIVE_DIR).as_posix()
        if hashlib.sha256(model.read_bytes()).hexdigest() != hashes[key]:
            raise ValueError(f"策略权重与 compare 输入不一致：{model}")

    objective = "mission_completion_time_min"
    with closing(sqlite3.connect(COMPARE_DATABASE.as_uri() + "?mode=ro", uri=True)) as db:
        payloads = db.execute("SELECT scenario, payload FROM results WHERE algorithm=? AND objective=?",
                              ("TRIPAL", objective)).fetchall()
    indexed = {key: json.loads(payload) for key, payload in payloads}
    if set(indexed) != {p.relative_to(NEW_CITY_DIR).as_posix() for p in paths}:
        raise ValueError("compare 的完工时间目标与 new-city 索引不一致")
    rows = []
    for path in paths:
        row = indexed[path.relative_to(NEW_CITY_DIR).as_posix()]
        if (row["algorithm"] != "TRIPAL" or row["objective"] != objective or row["scenario_file"] != path.name
                or not all(row[k] for k in ("all_search_tasks_completed", "all_uavs_recovered", "all_victims_found"))
                or row["remaining_search_cells"] or row["coverage_ratio"] != 1 or row[objective] is None):
            raise ValueError(f"完工记录校验失败：{path.name}")
        rows.append(row)
    summary = dict(source="compare/20/out/batch_metadata/results.sqlite3", algorithm="TRIPAL",
                   objective=objective, scenario_count=len(rows), completed_count=len(rows),
                   mean_mission_completion_time_min=mean(row[objective] for row in rows), rows=rows)
    ARCHIVE_TEST_DIR.mkdir(parents=True, exist_ok=True)
    dest = ARCHIVE_TEST_DIR / "benchmark_summary.csv"
    with dest.with_suffix(".csv.tmp").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})
    dest.with_suffix(".csv.tmp").replace(dest)
    dest = dest.with_suffix(".json")
    dest.with_suffix(".json.tmp").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    dest.with_suffix(".json.tmp").replace(dest)
    return summary
