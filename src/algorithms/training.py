# -*- coding: utf-8 -*-
"""
开发者: NBT
开发时间: 2026-11-30
文件名: training.py
功能说明: 在独立地图和随机种子上训练图PPO并保存验证结果
版本号：2.0
"""

from csv import DictWriter
from dataclasses import asdict, replace
from gc import collect
from hashlib import sha256
from io import BytesIO
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import os
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter

import torch

from config import CITY_TRAINING_FULL_DIR, CITY_TRAINING_DIR, SimulationConfig, model_output_path, training_artifact_paths
from ..logging_utils import get_run_logger
from ..models import UnifiedChromosome
from ..problem_model import (
    EnergyServices, PlanningInput, PlanningModel, ScenarioObservation,
    evaluate_individual, search_priority_weights, selected_objectives, weighted_objective,
)
from ..simulation import SearchRescueSimulation
from .graph_ppo import episode_reward
from .hierarchical import HierarchicalPlanningAlgorithm
from .rolling_policy import RollingPolicy, STAGES


def _rolling_episode(policy: RollingPolicy, config: SimulationConfig, path: Path,
                     seed: int, split: str) -> dict:
    """执行一个完整回合，包含窗口内与回合末的策略更新。"""
    started = perf_counter()
    episode_config = replace(config, random_seed=seed)
    prior_counts, prior_updates = dict(policy.counts), dict(policy.updates)
    policy.generator.manual_seed(seed)
    algorithm = HierarchicalPlanningAlgorithm(episode_config, policy_device=policy.device)
    algorithm.rolling_policy = policy
    result = SearchRescueSimulation(episode_config, path, algorithm=algorithm).run()
    missing = len(result["victims_missing"])
    missed_tasks = len(result["remaining_search_cells"])
    last = result["all_victims_found_time_min"]
    elapsed = last if last is not None else result["mission_time_min"]
    reward = -missing - .5 * elapsed / (480 + elapsed) if last is not None else -missing
    policy.update(0, reward)
    decisions = {key: policy.counts[key] - prior_counts[key] for key in STAGES if STAGES[key] == policy.stage}
    updates = {key: policy.updates[key] - prior_updates[key] for key in decisions}
    return dict(
        stage=policy.stage, split=split, map=path.name, seed=seed,
        stop_reason=result["stop_reason"], missing_victims=missing, missing_tasks=missed_tasks,
        last_found_min=last, wall_s=round(perf_counter() - started, 3),
        decisions=decisions, updates=updates, reward=reward,
        raw_reserve_exceedances=sum(
            e["event"] == "uav_energy_trace" and e.get("raw_reserve_margin_wh", 0) < -1e-7
            for e in result["events"]
        ),
        planning_calls=result["event_statistics"]["planning_call_count"],
        scout_observations=result["route_scout_observations"],
    )


def _policy_state(policy: RollingPolicy) -> dict:
    return {"models": policy.models.state_dict(), "optimizer": policy.optimizer.state_dict(),
            "baseline": policy.baseline, "trained": sorted(policy.trained)}


def _load_policy_state(policy: RollingPolicy, state: dict) -> None:
    policy.models.load_state_dict(state["models"])
    policy.optimizer.load_state_dict(state["optimizer"])
    policy.baseline = dict(state["baseline"])
    policy.trained = set(state["trained"])


def _serialize_policy(policy: RollingPolicy) -> bytes:
    stream = BytesIO()
    torch.save(_policy_state(policy), stream)
    return stream.getvalue()


def _rolling_episode_worker(payload: tuple[SimulationConfig, Path, int, int, str, bytes]) -> tuple[dict, bytes]:
    config, path, seed, stage, device, snapshot = payload
    torch.set_num_threads(config.energy_cpu_threads)
    policy = RollingPolicy(seed, stage=stage, training=True, device=device)
    _load_policy_state(policy, torch.load(BytesIO(snapshot), map_location="cpu", weights_only=True))
    row = _rolling_episode(policy, config, path, seed, "train")
    return row, _serialize_policy(policy)


def _merge_rolling_batch(policy: RollingPolicy, snapshots: list[bytes]) -> None:
    """平均同批策略参数、Adam 一二阶矩和回报基线，步数取各进程最大值。"""
    states = [torch.load(BytesIO(snapshot), map_location="cpu", weights_only=True) for snapshot in snapshots]
    merged = states[0]
    for key in merged["models"]:
        merged["models"][key] = torch.stack([state["models"][key] for state in states]).mean(dim=0)
    moments = [state["optimizer"]["state"].copy() for state in states]
    merged["optimizer"]["state"] = {}
    for parameter in set().union(*moments):
        present = [state[parameter] for state in moments if parameter in state]
        merged["optimizer"]["state"][parameter] = {
            key: torch.stack([values[key] for values in present]).max() if key == "step"
            else torch.stack([values[key] for values in present]).sum(dim=0) / len(states)
            for key in present[0]
        }
    baselines = [state["baseline"] for state in states]
    merged["baseline"] = {key: fmean(state.get(key, 0.) for state in baselines) for key in set().union(*baselines)}
    merged["trained"] = sorted(set().union(*(state["trained"] for state in states)))
    _load_policy_state(policy, merged)


def _training_device(requested: str) -> str:
    """功能：为 PyTorch 策略选择实际训练设备。
    参数：requested 为 auto、cuda 或 cpu。
    返回：cuda 或 cpu。
    调用位置：图 PPO 与滚动策略训练。
    """
    if requested == "cpu":
        return requested
    available = torch.cuda.is_available()
    if requested == "auto":
        return "cuda" if available else "cpu"
    if requested == "cuda" and available:
        return requested
    raise ValueError(f"训练设备不可用：{requested}")


def _map_signature(path: Path) -> tuple[str, str, str]:
    """用地图标识、场景 JSON 和地形数据摘要识别训练样本。"""
    payload = json.loads(path.read_text(encoding="utf-8"))
    terrain_name = Path(payload.get("terrain_file") or f"{path.stem}_terrain_25m.npz").name
    terrain = path.parent / terrain_name
    if not terrain.is_file():
        raise FileNotFoundError(terrain)
    return (path.name, sha256(path.read_bytes()).hexdigest(), sha256(terrain.read_bytes()).hexdigest())


def _training_map_signatures(paths: list[Path], *, verify_full_source: bool = False) -> tuple[tuple[str, str, str], ...]:
    signatures = tuple(_map_signature(path) for path in paths)
    if verify_full_source:
        for path, signature in zip(paths, signatures, strict=True):
            original = CITY_TRAINING_FULL_DIR / path.parent.name / path.name
            if _map_signature(original) != signature:
                raise ValueError(f"精简训练图与恢复的完整训练集内容不一致：{path.name}")
    return signatures


def initial_problem(sim: SearchRescueSimulation, index: int) -> PlanningInput:
    """构造与在线调度同口径的初始规划输入。"""
    return PlanningInput(
        UnifiedChromosome(()), ScenarioObservation(sim.scenario.name, tuple(sim.scenario.cells), frozenset()),
        tuple(sim.scenario.uavs), tuple(sim.scenario.ugvs), EnergyServices(sim.energy, sim.vehicle_energy),
        selected_objectives(sim.config), PlanningModel(sim.road, sim.air, sim.energy, sim.config), index, "initial",
    )


def train_graph_policy(
    config: SimulationConfig, maps: list[Path], episodes: int, destination: Path,
    *, validation_maps: list[Path] | None = None, seeds: tuple[int, ...] | None = None,
    rounds: int = 1, resume: bool = False, device: str = "auto",
) -> None:
    """记录逐回合目标和损失，按验证集缺项数与目标值保存权重。"""
    if not maps or episodes < 1 or rounds < 1:
        raise ValueError("地图、回合数与轮数必须为正")
    seeds = seeds or (config.random_seed,)
    config = replace(config, random_seed=seeds[0])
    device = _training_device(device)
    algorithm = HierarchicalPlanningAlgorithm(config, policy_device=device)
    optimizer = torch.optim.Adam(algorithm.policy.policy.parameters(), lr=3e-4)
    logger = get_run_logger()
    logger.info("图 PPO 训练设备=%s，训练地图=%d", device, len(maps))
    destination = model_output_path(destination)
    progress_path, csv_path, plot_path = training_artifact_paths(destination)
    for path in (destination, progress_path, csv_path, plot_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    fields = ("round", "split", "episode", "map", "seed", "unassigned", "objective", "search_min",
              "weighted_search_min", "decisions", "loss", "wall_s")
    validation_maps = validation_maps or []
    signature = (asdict(config), [str(path) for path in maps], [str(path) for path in validation_maps],
                 seeds, episodes, rounds)
    progress = torch.load(progress_path, map_location="cpu", weights_only=True) if resume and progress_path.exists() else None
    if progress and progress["signature"] != signature:
        raise ValueError("PPO 训练断点与当前地图、种子或配置不一致")
    rows = progress["rows"] if progress else []
    best = progress["best"] if progress else (float("inf"), float("inf"))
    if progress:
        algorithm.policy.policy.load_state_dict(progress["model"])
        optimizer.load_state_dict(progress["optimizer"])

    def sample(path: Path, seed: int, index: int, training: bool, round_id: int):
        started = perf_counter()
        sim = SearchRescueSimulation(replace(config, random_seed=seed), path, algorithm=algorithm)
        problem = initial_problem(sim, index)
        algorithm.policy.decisions = [] if training else None
        algorithm.policy.generator.manual_seed(seed)
        plan = algorithm.solve(problem)
        decisions = algorithm.policy.decisions
        algorithm.policy.decisions = None
        metrics = evaluate_individual(plan, search_priority_weights(problem.scenario.cells))
        outcome = weighted_objective(metrics, problem.objectives)
        row = dict(round=round_id, split="train" if training else "validation", episode=index,
                   map=path.name, seed=seed, unassigned=len(plan.unassigned_task_ids), objective=outcome,
                   search_min=metrics["search_completion_time_min"],
                   weighted_search_min=metrics["priority_weighted_search_completion_time_min"],
                   decisions=len(decisions or ()), loss=None, wall_s=round(perf_counter() - started, 3))
        logger.info("PPO %s 第%d轮 回合%d 地图=%s 缺项=%d 目标=%.5f 用时=%.1fs",
                    row["split"], round_id, index, path.name, row["unassigned"], outcome, row["wall_s"])
        reward = episode_reward(plan, problem) if decisions else 0.0
        algorithm.flight_cache.clear()
        algorithm.air = None
        return row, (decisions or [], reward)

    def save_checkpoint() -> None:
        temporary = destination.with_suffix(".tmp")
        torch.save(algorithm.policy.policy.state_dict(), temporary)
        temporary.replace(destination)

    def write_csv() -> None:
        temporary = csv_path.with_suffix(".csv.tmp")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(csv_path)

    def record(new_rows: list[dict]) -> None:
        rows.extend(new_rows)
        temporary = progress_path.with_suffix(".tmp")
        torch.save({"signature": signature, "rows": rows, "best": best,
                    "model": algorithm.policy.policy.state_dict(), "optimizer": optimizer.state_dict()}, temporary)
        temporary.replace(progress_path)
        write_csv()

    write_csv()
    if validation_maps and not rows:
        record([sample(path, seeds[0], index, False, 0)[0] for index, path in enumerate(validation_maps, 1)])
    for round_id in range(1, rounds + 1):
        if any(row["round"] == round_id and row["split"] == "validation" for row in rows):
            continue
        order = maps.copy()
        Random(seeds[(round_id - 1) % len(seeds)] + round_id).shuffle(order)
        samples, pending = [], []
        completed = sum(row["round"] == round_id and row["split"] == "train" for row in rows)
        for i in range(completed, episodes):
            index = (round_id - 1) * episodes + i + 1
            seed = seeds[(index - 1) % len(seeds)] + (index - 1) * 1009
            row, trajectory = sample(order[i % len(order)], seed, index, True, round_id)
            pending.append(row)
            samples.append(trajectory)
            if len(samples) == 4 or i == episodes - 1:
                if any(decisions for decisions, _ in samples):
                    pending[-1]["loss"] = algorithm.policy.update_rewards(samples, optimizer)
                record(pending)
                pending.clear()
                samples.clear()
                collect()
        if validation_maps:
            validation = [sample(path, seeds[0], index, False, round_id)[0]
                          for index, path in enumerate(validation_maps, 1)]
            rank = (fmean(row["unassigned"] for row in validation), fmean(row["objective"] for row in validation))
            if rank <= best:
                best = rank
                save_checkpoint()
            record(validation)
    if not validation_maps:
        save_checkpoint()
    if not destination.exists():
        raise RuntimeError("训练未产出权重")

    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), layout="constrained")
    for split in ("train", "validation"):
        selected = [row for row in rows if row["split"] == split]
        if selected:
            axes[0].plot(range(1, len(selected) + 1), [row["objective"] for row in selected], ".-", label=split)
    axes[0].set(xlabel="Episode within split", ylabel="Planning objective")
    axes[0].legend()
    losses = [(r["episode"], r["loss"]) for r in rows if r["loss"] is not None]
    if losses:
        steps, values = zip(*losses)
        axes[1].plot(steps, values, ".-")
    axes[1].set(xlabel="Training episode", ylabel="PPO loss")
    fig.savefig(plot_path, dpi=140)
    plt.close(fig)


def train_rolling_policy(config: SimulationConfig, maps: list[Path], seeds: tuple[int, ...],
                         episodes: tuple[int, ...], destination: Path, validation_maps: list[Path],
                         *, resume: bool = False, device: str = "auto", workers: int = 1) -> None:
    """按阶段冻结已学习决策，在完整仿真中训练并验证下一阶段。"""
    if not config.graph_policy_checkpoint or not maps or not seeds or len(episodes) != 4 or min(episodes) < 1 or workers < 1:
        raise ValueError("滚动训练需要已训练的初始PPO、训练地图、种子及四个正整数阶段预算")
    device = _training_device(device)
    workers = min(workers, len(maps), os.cpu_count() or 1)
    logger = get_run_logger()
    logger.info("滚动策略训练设备=%s，能耗设备=%s，仿真进程=%d，每进程 CPU 线程=%d，训练地图=%d",
                device, config.energy_model_device, workers, config.energy_cpu_threads, len(maps))
    destination = model_output_path(destination)
    progress_path, csv_path, _ = training_artifact_paths(destination)
    for path in (destination, progress_path, csv_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    fields = ("stage", "split", "map", "seed", "stop_reason", "missing_victims", "missing_tasks",
              "last_found_min", "wall_s", "decisions", "updates", "reward", "raw_reserve_exceedances",
              "planning_calls", "scout_observations")
    signature = (asdict(config), sha256(Path(config.graph_policy_checkpoint).read_bytes()).hexdigest(),
                 _training_map_signatures(maps, verify_full_source=True),
                 _training_map_signatures(validation_maps), seeds, episodes)
    progress = torch.load(progress_path, map_location="cpu", weights_only=True) if resume and progress_path.exists() else None
    if progress:
        saved = progress["signature"]
        saved_config = saved[0].copy()
        saved_config["graph_policy_checkpoint"] = str(model_output_path(Path(saved_config["graph_policy_checkpoint"])))
        # 设备和线程属于运行资源，可在续训时调整。
        for key in ("energy_model_device", "energy_cpu_threads"):
            saved_config[key] = signature[0][key]
        saved_train, saved_validation = saved[2:4]
        if saved_train and isinstance(saved_train[0], str):
            saved_train = _training_map_signatures([Path(path) for path in saved_train])
            saved_validation = _training_map_signatures([Path(path) for path in saved_validation])
        saved = (saved_config, saved[1], saved_train, saved_validation, *saved[4:])
        prior = (saved[-1],) * 4 if isinstance(saved[-1], int) else saved[-1]
        started_stages = progress["stage"] - 1
        # 允许在已有断点基础上扩大尚未完成阶段的预算，同时拒绝缩小已完成阶段的预算。
        prior_ok = all(prior[index] <= episodes[index] for index in range(started_stages))
        if saved[:-1] != signature[:-1] or not prior_ok:
            raise ValueError("滚动训练断点与当前数据、策略权重或已开始的阶段配置不一致")
    rows = progress["rows"] if progress else []
    pending_batch = progress.get("pending_batch", []) if progress else []

    def save_progress(policy: RollingPolicy, pending: list[dict]) -> None:
        temporary = progress_path.with_suffix(".tmp")
        torch.save({"signature": signature, "rows": rows, "stage": policy.stage,
                    "pending_batch": pending, **_policy_state(policy)}, temporary)
        temporary.replace(progress_path)

    def write_csv() -> None:
        temporary = csv_path.with_suffix(".csv.tmp")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(csv_path)

    def record(policy: RollingPolicy, batch: list[dict], pending: list[dict] | None = None) -> None:
        rows.extend(batch)
        save_progress(policy, pending or [])
        write_csv()
        for row in batch:
            logger.info("滚动策略 %s", row)

    write_csv()
    previous = ""
    coordinator_device = "cpu" if workers > 1 and not validation_maps else device
    for stage in range(progress["stage"] if progress else 2, 6):
        policy = RollingPolicy(seeds[0], previous, stage=stage, training=True, device=coordinator_device)
        if progress and stage == progress["stage"]:
            _load_policy_state(policy, progress)
        train_done = sum(row["stage"] == stage and row["split"] == "train" for row in rows)
        stage_index = stage - 2
        pending = range(train_done, episodes[stage_index])
        if workers == 1:
            for index in pending:
                path = maps[(sum(episodes[:stage_index]) + index) % len(maps)]
                record(policy, [_rolling_episode(policy, config, path, seeds[index % len(seeds)] + index * 1009, "train")])
        elif pending:
            # Windows 和 CUDA 工作进程均使用 spawn，避免继承父进程的 CUDA 上下文。
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as executor:
                for start in range(pending.start, pending.stop, workers):
                    started = perf_counter()
                    batch_end = min(start + workers, pending.stop)
                    saved_batch = {item["index"]: item for item in pending_batch
                                   if start <= item["index"] < batch_end}
                    snapshot = _serialize_policy(policy)
                    futures = {}
                    for index in range(start, batch_end):
                        if index in saved_batch:
                            continue
                        payload = (config, maps[(sum(episodes[:stage_index]) + index) % len(maps)],
                                   seeds[index % len(seeds)] + index * 1009, stage, device, snapshot)
                        futures[executor.submit(_rolling_episode_worker, payload)] = index
                    for future in as_completed(futures):
                        index = futures[future]
                        row, worker_state = future.result()
                        saved_batch[index] = {"index": index, "row": row, "snapshot": worker_state}
                        pending_batch = [saved_batch[key] for key in sorted(saved_batch)]
                        save_progress(policy, pending_batch)
                    ordered_batch = [saved_batch[index] for index in range(start, batch_end)]
                    _merge_rolling_batch(policy, [item["snapshot"] for item in ordered_batch])
                    record(policy, [item["row"] for item in ordered_batch])
                    pending_batch = []
                    logger.info("滚动策略第 %d 阶段回合 %d 并行完成，耗时 %.1f 秒",
                                stage, start + 1, perf_counter() - started)
        required = {key for key, number in STAGES.items() if number == stage}
        if not required <= policy.trained:
            raise RuntimeError(f"第 {stage} 阶段缺少决策样本：{sorted(required - policy.trained)}")
        policy.training = False
        validation_done = sum(row["stage"] == stage and row["split"] == "validation" for row in rows)
        for path in validation_maps[validation_done:]:
            record(policy, [_rolling_episode(policy, config, path, seeds[0], "validation")])
        stage_path = destination.with_name(f"{destination.stem}_stage{stage}{destination.suffix}")
        policy.save(stage_path)
        previous = str(stage_path)
    policy.save(destination)
