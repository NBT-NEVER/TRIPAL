from __future__ import annotations

import csv
import json
import os
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import config
import src.benchmark as benchmark
from config import build_config


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "out" / "final_test_20"
RESULTS = OUTPUT / "scenario_results"
INCIDENTS = OUTPUT / "incident_evidence"


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def _configure_outputs() -> None:
    for directory in (OUTPUT, RESULTS, INCIDENTS):
        directory.mkdir(parents=True, exist_ok=True)
    benchmark.BATCH_SCENARIO_RESULT_DIR = RESULTS
    benchmark.BATCH_MAP_VIZ_DIR = OUTPUT / "map_visualizations"
    benchmark.BATCH_MAP_DIR = OUTPUT / "scenario_maps"
    benchmark.MAPS_ONLY_DIR = OUTPUT / "maps_only"


def _run_one(task: tuple[int, str, str]) -> dict[str, object]:
    index, path_text, config_text = task
    path = Path(path_text)
    run_config = build_config(**json.loads(config_text))
    return benchmark._run_benchmark_scenario(
        run_config, path, index, include_plots=False, verbose=False,
        resume=False, results_only=True,
    )


def _summary(rows: list[dict[str, object]]) -> dict[str, object]:
    def values(key: str) -> list[float]:
        return [float(row[key]) for row in rows if row.get(key) is not None]

    completion = values("mission_completion_time_min")
    victim_time = values("all_victims_found_time_min")
    return {
        "scenario_count": len(rows),
        "workers": 20,
        "thread_policy": "20 parallel processes, one CPU thread per process",
        "mean_coverage_ratio": sum(float(row["coverage_ratio"]) for row in rows) / max(1, len(rows)),
        "all_victims_found": all(bool(row["all_victims_found"]) for row in rows),
        "all_search_tasks_completed": all(bool(row["all_search_tasks_completed"]) for row in rows),
        "all_uavs_recovered": all(bool(row["all_uavs_recovered"]) for row in rows),
        "energy_reserve_satisfied": all(bool(row["safety_reserve_satisfied"]) for row in rows),
        "raw_reserve_violation_count": sum(int(row["raw_reserve_violation_count"]) for row in rows),
        "raw_reserve_max_deficit_wh": max((float(row["raw_reserve_max_deficit_wh"]) for row in rows), default=0.0),
        "mean_mission_time_min": sum(values("mission_time_min")) / max(1, len(rows)),
        "mean_victim_found_time_min": sum(victim_time) / len(victim_time) if victim_time else None,
        "mean_completion_time_min": sum(completion) / len(completion) if completion else None,
        "rows": rows,
    }


def main() -> None:
    _configure_outputs()
    started = time.monotonic()
    data_dir = Path(config.CITY_TRAINING_DIR).parent / "test"
    with (data_dir / "index.csv").open(encoding="utf-8-sig", newline="") as stream:
        index_rows = list(csv.DictReader(stream))
    paths = [data_dir / row["scenario"] for row in index_rows]
    training_paths = list(Path(config.CITY_TRAINING_DIR).glob("*/*.json"))
    training_by_name = {path.name: path for path in training_paths}
    training_overlap = []
    assert len(paths) == len(set(paths)) == 20
    for path, row in zip(paths, index_rows):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"], path
        assert (data_dir / row["terrain"]).is_file(), row["terrain"]
        if path.name in training_by_name:
            train_path = training_by_name[path.name]
            training_overlap.append({
                "file": path.name,
                "same_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest() == row["sha256"],
            })

    policy = Path(config.MODEL_DIR) / "graph_ppo_city.pt"
    rolling = Path(config.MODEL_DIR) / "rolling_city.pt"
    run_config = config.build_config(
        batch_workers=20,
        graph_policy_checkpoint=str(policy),
        rolling_policy_checkpoint=str(rolling),
        energy_model_device="cpu",
    )
    config_text = json.dumps({
        key: value for key, value in run_config.__dict__.items()
    }, ensure_ascii=False)
    manifest = {
        "maps": index_rows,
        "remote_training_name_overlap": training_overlap,
        "graph_sha256": hashlib.sha256(policy.read_bytes()).hexdigest(),
        "rolling_sha256": hashlib.sha256(rolling.read_bytes()).hexdigest(),
        "graph_policy": str(policy),
        "rolling_policy": str(rolling),
        "workers": 20,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "1"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS", "1"),
    }
    (OUTPUT / "test_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    tasks = [(index, str(path), config_text) for index, path in enumerate(paths, 1)]
    print(f"Starting {len(tasks)} maps with 20 processes", flush=True)
    rows: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=20) as executor:
        futures = [executor.submit(_run_one, task) for task in tasks]
        for future in as_completed(futures):
            rows.append(future.result())
            print(f"Completed {len(rows)}/20: {rows[-1]['scenario_file']}", flush=True)
            rows.sort(key=lambda row: str(row["scenario_file"]))
            _write_csv(OUTPUT / "benchmark_summary.csv", rows)
    result = _summary(rows)
    result["batch_wall_time_seconds"] = round(time.monotonic() - started, 3)
    (OUTPUT / "benchmark_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(OUTPUT / "benchmark_summary.csv", rows)
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
