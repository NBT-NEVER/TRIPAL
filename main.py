# _*_coding:UTF-8_*_
"""
开发者: NBT
开发时间: 2026-11-10
文件名: main.py
功能说明: 提供多 UGV-UAV 协同灾区搜索仿真的统一命令行入口
版本号：2.0
"""

from __future__ import annotations

import argparse
from pathlib import Path

from config import (
    GRAPH_POLICY_CHECKPOINT,  # 城市图 PPO 默认权重路径
    GRAPH_TRAINING_OUTPUT,  # 本地图 PPO 训练默认输出路径
    ROLLING_POLICY_CHECKPOINT,  # 城市滚动策略默认权重路径
    ROLLING_TRAINING_OUTPUT,  # 本地精简集训练默认输出路径
    RESULT_JSON,  # 仿真结果 JSON 路径
    RUN_LOG,  # UTF-8 运行日志路径
    build_config,  # 根据命令行参数构造配置
    model_output_path,  # 解析归档后的模型路径
)
from src.benchmark import compare_confidence  # 批量性能和置信度对比
from src.scenario_factory import city_training_paths, test_scenario_paths  # 城市训练和测试场景路径
from src.simulation import SearchRescueSimulation  # 协同搜索仿真主流程
from src.logging_utils import get_run_logger  # 日志初始化与异常记录
from src.problem_model import selected_objectives  # 评价指标配置校验


def parse_args() -> argparse.Namespace:
    """功能：解析仿真随机种子、轮次和绘图开关。
    参数：无，读取命令行参数。
    返回：argparse.Namespace 参数对象。
    调用位置：main 函数。
    """

    # parser 保存所有命令行选项定义，并负责把输入字符串转换为目标类型。
    parser = argparse.ArgumentParser(description="多 UGV-UAV 灾区覆盖搜索与移动充电仿真")
    parser.add_argument("--seed", type=int, default=20260818, help="调度和实际能耗随机种子，地图断路保持不变")
    parser.add_argument("--max-rounds", type=int, default=400, help="实际发放新动作的调度轮上限，纯观测和等待不计入")
    parser.add_argument("--confidence", type=float, default=0.95, help="能量预测置信度，默认95%%")
    parser.add_argument("--objective", action="append", default=None, metavar="NAME=WEIGHT", help="显式选择指标与权重，默认优化搜救任务完成时刻")
    parser.add_argument("--results-only", action="store_true", help="批量只保存原始结果和汇总；可再用 --resume 补图")
    parser.add_argument("--no-plots", action="store_true", help="单场景不生成图片；批量模式仍保存每张地图的规定结果图")
    parser.add_argument("--scenario", help="训练时指定一张城市地图，仿真时指定一张原始测试地图")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--batch", action="store_true", help="校验 20.1 归档中 TRIPAL 的原始调度输出并重绘 20 图分析图表（默认模式）")
    mode_group.add_argument("--single", action="store_true", help="只运行一个场景；未指定 --scenario 时使用默认场景")
    mode_group.add_argument("--train-ppo", type=int, metavar="EPISODES", help="用完整场景规划回合离线训练图PPO")
    mode_group.add_argument("--train-rolling", type=int, nargs="+", metavar="EPISODES", help="滚动训练回合数，接受一个统一值或按顺序指定四阶段")
    parser.add_argument("--training-rounds", type=int, default=2, help="PPO训练轮数，每轮执行指定回合数")
    parser.add_argument("--training-seeds", type=int, nargs="+", help="两种训练策略采样使用的随机种子列表")
    parser.add_argument("--training-device", choices=("auto", "cuda", "cpu"), default="auto", help="策略训练设备，auto 优先使用 CUDA")
    parser.add_argument("--training-workers", type=int, default=4, help="滚动训练并行仿真进程数，1 表示串行")
    parser.add_argument("--training-energy-device", choices=("cuda", "cpu"), default="cpu", help="滚动训练的冻结能耗模型推理设备")
    parser.add_argument("--policy-checkpoint", help="PPO权重路径。训练时可指定输出位置，仿真时指定需要加载的权重")
    parser.add_argument("--rolling-checkpoint", type=Path, help="滚动策略训练输出或部署权重路径")
    parser.add_argument("--rolling-stage", type=int, choices=(1, 2, 3, 4, 5), default=5, help="在线启用的最高策略阶段")
    parser.add_argument("--compare-confidence", action="store_true", help="比较四组能量置信度")
    parser.add_argument("--quiet", action="store_true", help="关闭详细终端进度输出，仅保留最终汇总")
    parser.add_argument("--workers", type=int, default=3, help="批量独立场景并行进程数，单进程可设1")
    parser.add_argument("--resume", action="store_true", help="续跑配置一致的离线训练或批量仿真")
    parser.add_argument("--refresh-digests", action="store_true", help="批量模式下忽略已有摘要，重新解压校验全部原始结果")
    parser.add_argument("--skip-map-figures", action="store_true", help="批量模式只绘制跨图分析图")
    return parser.parse_args()


def _training_maps(scenario: str | None) -> list[Path]:
    """功能：从城市训练集选择本次使用的地图。
    参数：scenario 为指定的城市 JSON 文件名，None 表示全部。
    返回：参与训练的城市地图路径。
    调用位置：图 PPO 与滚动策略训练入口。
    """
    maps = [path for path in city_training_paths() if scenario is None or path.name == scenario]
    if not maps:
        raise FileNotFoundError(f"城市训练地图不存在：{scenario}")
    return maps


def main() -> None:
    """功能：运行完整仿真并保存可复现实验结果。
    参数：无，配置来自 parse_args。
    返回：无。
    调用位置：脚本直接运行入口。
    """

    # args 保存解析后的命令行参数，例如随机种子、置信度和运行模式。
    args = parse_args()
    if (args.batch or not any((args.single, args.scenario, args.train_ppo is not None,
                                  args.train_rolling is not None, args.compare_confidence))):
        from src.result_archive import extract_archive
        from src.result_figures import render_all
        rows = extract_archive(workers=min(args.workers, 2), force=args.refresh_digests)
        written = render_all(maps=not args.skip_map_figures)
        primary = [row for row in rows if row["objective"] == "mission_completion_time_min"]
        average = sum(row["mission_completion_time_min"] for row in primary) / len(primary)
        print(f"TRIPAL 已校验 {len(rows)} 份原始结果，完工时间目标平均 {average:.2f} min，生成图表 {len(written)} 张")
        return
    if not 0.5 < args.confidence < 1.0:
        raise ValueError("confidence 必须位于 (0.5, 1.0) 区间")
    # config 是本次运行使用的不可变仿真配置对象。
    overrides = dict(random_seed=args.seed, max_rounds=args.max_rounds, confidence=args.confidence,
                     batch_workers=args.workers, rolling_policy_stage=args.rolling_stage)
    if args.train_rolling is not None:
        overrides["energy_model_device"] = args.training_energy_device
    graph_default = GRAPH_TRAINING_OUTPUT if args.train_ppo is not None else GRAPH_POLICY_CHECKPOINT
    checkpoint = model_output_path(Path(args.policy_checkpoint)) if args.policy_checkpoint else graph_default
    if args.train_ppo is None:
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        overrides["graph_policy_checkpoint"] = str(checkpoint)
    rolling_default = ROLLING_TRAINING_OUTPUT if args.train_rolling is not None else ROLLING_POLICY_CHECKPOINT
    rolling_path = model_output_path(args.rolling_checkpoint or rolling_default)
    if args.train_rolling is None and args.train_ppo is None:
        if not rolling_path.is_file():
            raise FileNotFoundError(rolling_path)
        overrides["rolling_policy_checkpoint"] = str(rolling_path)
    if args.workers < 1:
        raise ValueError("workers 必须为正整数")
    if args.max_rounds < 1:
        raise ValueError("max-rounds 必须为正整数")
    if args.objective:
        overrides["objective_weights"] = tuple((name, float(weight)) for name, weight in (item.split("=", 1) for item in args.objective))
    config = build_config(**overrides)
    selected_objectives(config)
    logger = get_run_logger()
    logger.info("启动运行 config=%s", config)
    if args.train_rolling is not None:
        from src.algorithms.training import train_rolling_policy
        if len(args.train_rolling) not in (1, 4):
            raise ValueError("需指定一个统一回合数或四个滚动阶段的回合数")
        episodes = tuple(args.train_rolling * 4 if len(args.train_rolling) == 1 else args.train_rolling)
        train_rolling_policy(config, _training_maps(args.scenario),
                             tuple(args.training_seeds or (args.seed, args.seed + 1, args.seed + 2)),
                             episodes, rolling_path, [], resume=args.resume, device=args.training_device,
                             workers=args.training_workers)
        print(f"滚动策略权重已保存至 {rolling_path}")
        return
    if args.train_ppo is not None:
        from src.algorithms.training import train_graph_policy
        if args.train_ppo < 1:
            raise ValueError("PPO训练回合数必须为正整数")
        train_graph_policy(config, _training_maps(args.scenario), args.train_ppo, checkpoint,
                           seeds=tuple(args.training_seeds or (args.seed, args.seed + 1, args.seed + 2)),
                           rounds=args.training_rounds, resume=args.resume, device=args.training_device)
        print(f"PPO权重已保存至 {checkpoint}")
        return
    if args.compare_confidence:
        # row 表示单个置信度对应的一组覆盖率、候选数和时间指标。
        for row in compare_confidence(config):
            print(f"alpha={row['confidence']:.2f} 可行候选={row['feasible_count']} 求解时间={row['solver_time_ms']:.2f} ms 任务时间={row['mission_time_min']:.2f} min")
        return
    # scenario_path 为用户指定的场景路径；None 表示使用默认场景。
    scenario_path = None
    if args.scenario:
        scenario_path = next((path for path in test_scenario_paths() if path.name == args.scenario), None)
        if scenario_path is None:
            raise FileNotFoundError(f"场景不存在：{args.scenario}")
    # simulation 聚合当前场景、规划器、调度器和动态任务状态。
    progress = None if args.quiet else print
    simulation = SearchRescueSimulation(config, scenario_path, progress_callback=progress) if scenario_path else SearchRescueSimulation(config, progress_callback=progress)
    # result 保存覆盖率、人员、能量、路径、事件和评价网络等完整仿真结果。
    result = simulation.run()
    simulation.save_outputs(result, include_figures=not args.no_plots)
    print(f"覆盖率：{result['coverage_ratio']:.1%}")
    print(f"已发现人员：{len(result['victims_found'])}/{len(simulation.scenario.victims)}")
    print(f"任务时间：{result['mission_time_min']:.2f} min")
    print(f"全部人员发现时间：{result['all_victims_found_time_min']} min")
    print(f"全部任务及回收完成时间：{result['mission_completion_time_min']} min（None 表示尚未完成）")
    print(f"结果文件：{RESULT_JSON}")
    print(f"运行日志：{RUN_LOG}")
    logger.info("结果保存=%s；人员全部发现=%s min；任务及回收完成=%s min", RESULT_JSON, result['all_victims_found_time_min'], result['mission_completion_time_min'])


if __name__ == "__main__":
    try:
        main()
    except Exception:
        get_run_logger().exception("运行失败")
        raise
