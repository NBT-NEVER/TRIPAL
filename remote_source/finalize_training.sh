#!/usr/bin/env bash
set -u

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/bin/python}"
LOG_DIR="${PROJECT_DIR}/out/logs"
ANALYSIS_DIR="${PROJECT_DIR}/out/analysis"
mkdir -p "${LOG_DIR}" "${ANALYSIS_DIR}"

while [ ! -f "${LOG_DIR}/training_complete.txt" ] \
    && ! grep -q 'auto_resume_exit 0' "${LOG_DIR}/auto_resume_status.log" 2>/dev/null; do
    if ! pgrep -f '[m]ain.py --train-rolling' >/dev/null; then
        rows=$("${PYTHON_BIN}" - <<PY
import torch
p = torch.load("${PROJECT_DIR}/out/training/checkpoints/rolling_city_progress.pt", map_location="cpu", weights_only=True)
print(sum(row["split"] == "train" for row in p["rows"]))
PY
)
        if [ "${rows}" -ge 1600 ]; then
            break
        fi
    fi
    sleep 60
done
while pgrep -f '[m]ain.py --train-rolling' >/dev/null; do
    sleep 10
done

cd "${PROJECT_DIR}" || exit 1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

"${PYTHON_BIN}" -m unittest discover -s tests -v > "${LOG_DIR}/final_tests.log" 2>&1
test_exit=$?
printf '%s\n' "${test_exit}" > "${LOG_DIR}/final_tests_exit_code.txt"

"${PYTHON_BIN}" - <<'PY'
import json
import pathlib
import statistics
import torch

root = pathlib.Path.cwd()
analysis_dir = root / "out" / "analysis"
checkpoint = torch.load(root / "out/training/checkpoints/rolling_city_progress.pt",
                        map_location="cpu", weights_only=True)
rows = checkpoint["rows"]
training = [row for row in rows if row["split"] == "train"]
stage_summary = {}
for stage in range(2, 6):
    values = [row for row in training if row["stage"] == stage]
    stage_summary[str(stage)] = {
        "episodes": len(values),
        "mean_wall_s": statistics.mean(row["wall_s"] for row in values) if values else None,
        "median_wall_s": statistics.median(row["wall_s"] for row in values) if values else None,
        "mean_reward": statistics.mean(row["reward"] for row in values) if values else None,
        "mean_missing_victims": statistics.mean(row["missing_victims"] for row in values) if values else None,
        "mean_missing_tasks": statistics.mean(row["missing_tasks"] for row in values) if values else None,
        "all_victims_found_rate": (sum(row["missing_victims"] == 0 for row in values) / len(values)) if values else None,
        "all_tasks_completed_rate": (sum(row["missing_tasks"] == 0 for row in values) / len(values)) if values else None,
        "mean_last_found_min": statistics.mean(row["last_found_min"] for row in values
                                               if row["last_found_min"] is not None)
        if any(row["last_found_min"] is not None for row in values) else None,
        "raw_reserve_exceedances": sum(row["raw_reserve_exceedances"] for row in values),
    }
summary = {
    "checkpoint_stage": checkpoint["stage"],
    "total_rows": len(rows),
    "training_rows": len(training),
    "episode_budget": checkpoint["signature"][-1],
    "test_exit_code": int((root / "out/logs/final_tests_exit_code.txt").read_text()),
    "training_wall_hours": sum(row["wall_s"] for row in training) / 3600,
    "stage_summary": stage_summary,
}
(analysis_dir / "final_training_analysis.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
)
(analysis_dir / "final_training_analysis.md").write_text(
    "# 训练结果分析\n\n" +
    f"- 最终阶段：`{summary['checkpoint_stage']}`\n" +
    f"- 训练回合：`{summary['training_rows']}`\n" +
    f"- 阶段预算：`{summary['episode_budget']}`\n" +
    f"- 单回合累计耗时：`{summary['training_wall_hours']:.2f}` 小时\n" +
    f"- 完整测试套件退出码：`{summary['test_exit_code']}`，日志见 `../logs/final_tests.log`\n\n" +
    "| 阶段 | 回合数 | 平均耗时 (s) | 中位耗时 (s) | 平均回报 | "
    "全员发现率 | 全任务完成率 | 平均人员发现时刻 (min) | 储备超限次数 |\n"
    "|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n" +
    "\n".join(
        f"| {stage} | {data['episodes']} | {data['mean_wall_s']} | {data['median_wall_s']} | "
        f"{data['mean_reward']} | {data['all_victims_found_rate']} | {data['all_tasks_completed_rate']} | "
        f"{data['mean_last_found_min']} | {data['raw_reserve_exceedances']} |"
        for stage, data in stage_summary.items()
    ) + "\n",
    encoding="utf-8",
)
PY
printf 'finalize_done %s tests_exit=%s\n' "$(date -Is)" "${test_exit}" >> "${LOG_DIR}/auto_resume_status.log"
