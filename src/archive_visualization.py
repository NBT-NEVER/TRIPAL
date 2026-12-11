# _*_coding:UTF-8_*_
"""
开发者: NBT
开发时间: 2026-12-04
功能说明: 从远端训练和测试归档复绘二十张地图的图表
版本号：2.0
"""

from __future__ import annotations

import csv
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
from PIL import Image

from config import ARCHIVE_TEST_DIR, OUT_DIR, TRAINING_FIGURE_DIR, TRAINING_OUT_DIR, SimulationConfig
from .problem_model import ScenarioProvider, segment_coverage_tasks
from .visualization import (
    _configure_fonts, _save_batch_performance, _save_figure_safely,
    _save_scenario_contact_sheet, save_map_only,
    save_scenario_overview, save_test_visualizations,
)


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _render_map(task: tuple[int, Path, Path]) -> tuple[str, Path]:
    index, path, stage = task
    folder = f"map_{index:02d}_{path.stem.split('_', 1)[1]}"
    map_dir = stage / "map_visualizations" / folder
    existing = ARCHIVE_TEST_DIR / "map_visualizations" / folder
    overview = Path("scenario_maps") / f"{path.stem}.png"
    map_only = Path("maps_only") / f"{path.stem}_map_only.png"
    images = sorted(existing.glob("*.png"))
    gif = existing / "10_motion_energy.gif"
    if (len(images) == 9 and (existing / "01_mission_result.png").is_file()
            and gif.is_file() and (ARCHIVE_TEST_DIR / overview).is_file()
            and (ARCHIVE_TEST_DIR / map_only).is_file()):
        with Image.open(gif) as motion:
            if motion.n_frames == 96:
                return path.stem, existing / "01_mission_result.png"
    with (ARCHIVE_TEST_DIR / "scenario_results" / path.name).open(encoding="utf-8") as stream:
        result = json.load(stream)
    settings = result["simulation_config"]
    config = SimulationConfig(**{
        key: value for key, value in settings.items() if key in SimulationConfig.__dataclass_fields__
    })
    capacities = {uav_id: config.uav_capacity_wh(uav_id) for uav_id in result["uav_paths"]}
    scenario = ScenarioProvider.load(path, capacities)
    scenario.cells = segment_coverage_tasks(scenario.cells, config.coverage_segment_max_km)
    result.pop("chromosome_history", None)
    for event in result["events"]:
        event.pop("wind_trace", None)

    _configure_fonts()
    save_test_visualizations(scenario, result, map_dir)
    blocked = {tuple(edge) for edge in result["hidden_obstacles"]}
    save_scenario_overview(scenario, stage / overview, blocked_edges=blocked)
    save_map_only(scenario, stage / map_only, blocked_edges=blocked)
    return path.stem, map_dir / "01_mission_result.png"


def _plot_training(path: Path) -> None:
    metrics = TRAINING_OUT_DIR / "remote" / "metrics"
    graph = [row for row in _csv_rows(metrics / "graph_ppo_city_training.csv") if row["split"] == "train"]
    rolling = [row for row in _csv_rows(metrics / "rolling_city_training.csv") if row["split"] == "train"]
    _configure_fonts()
    figure, axes = plt.subplots(2, 1, figsize=(12, 8), dpi=160, constrained_layout=True)
    for axis, rows, group_key, metric, label in (
        (axes[0], graph, "round", "objective", "Graph PPO 规划目标值"),
        (axes[1], rolling, "stage", "reward", "滚动策略回报"),
    ):
        groups = list(dict.fromkeys(row[group_key] for row in rows))
        offset = 0
        for group in groups:
            values = [float(row[metric]) for row in rows if row[group_key] == group]
            steps = range(offset + 1, offset + len(values) + 1)
            line, = axis.plot(steps, values, alpha=0.35, linewidth=0.8,
                              label=f"{'轮次' if group_key == 'round' else '阶段'} {group}")
            running = [sum(values[max(0, index - 24):index + 1]) / min(index + 1, 25)
                       for index in range(len(values))]
            axis.plot(steps, running, color=line.get_color(), linewidth=1.5)
            offset += len(values)
        axis.set(xlabel="累计训练回合", ylabel=label)
        axis.grid(axis="y", linestyle=":", alpha=0.4)
        axis.legend()
    figure.suptitle("远端训练记录（深色曲线为最近 25 回合均值）")
    _save_figure_safely(figure, path)
    plt.close(figure)


def render_archive(test_dir: Path, workers: int) -> None:
    """校验地图来源并补齐归档中的二十套逐图图表。"""
    if workers < 1:
        raise ValueError("绘图进程数至少为 1")
    with (ARCHIVE_TEST_DIR / "test_manifest.json").open(encoding="utf-8") as stream:
        maps = json.load(stream)["maps"]
    if maps != _csv_rows(test_dir / "index.csv"):
        raise ValueError("测试集索引与远端清单不一致")
    for row in maps:
        path = test_dir / row["scenario"]
        if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"场景校验值不一致：{path}")
        if not (test_dir / row["terrain"]).is_file():
            raise FileNotFoundError(test_dir / row["terrain"])

    with TemporaryDirectory(prefix=".archive-plots-", dir=OUT_DIR) as temporary:
        stage = Path(temporary)
        tasks = [(index, test_dir / row["scenario"], stage)
                 for index, row in enumerate(maps, 1)]
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as executor:
            previews = []
            for preview in executor.map(_render_map, tasks):
                previews.append(preview)
                print(f"[{len(previews):02d}/20] {preview[0]}", flush=True)
        _save_batch_performance(stage / "00_scenario_performance_comparison.png",
                                batch_csv=ARCHIVE_TEST_DIR / "benchmark_summary.csv")
        _save_scenario_contact_sheet(stage / "00_twenty_scenario_contact_sheet.png",
                                     labeled_paths=previews)
        single = stage / "single_scenario"
        single.mkdir()
        shutil.copy2(stage / "00_scenario_performance_comparison.png",
                     single / "06_scenario_performance_comparison.png")
        shutil.copy2(stage / "00_twenty_scenario_contact_sheet.png",
                     single / "07_twenty_scenario_contact_sheet.png")
        for label, preview in (previews[0], previews[10]):
            shutil.copy2(preview.with_name("10_motion_energy.gif"), single / f"{label}_motion.gif")
        _plot_training(TRAINING_FIGURE_DIR / "graph_ppo_rolling_training.png")
        for path in stage.rglob("*"):
            if path.is_file():
                target = ARCHIVE_TEST_DIR / path.relative_to(stage)
                target.parent.mkdir(parents=True, exist_ok=True)
                path.replace(target)
