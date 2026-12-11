# _*_coding:UTF-8_*_
"""
开发者: NBT
开发时间: 2026-11-10
文件名: config.py
功能说明: 配置协同搜索仿真的路径、车辆参数和安全约束
版本号：2.0
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent
# 原始地图与能耗权重目录。
DATA_ROOT = Path(os.environ.get("SAR_DATA_ROOT", "D:/Python-files/UAV-UGV-energy/collaborative search and rescue")) / "data"
DATA_DIR = DATA_ROOT / "1.1"
# 实景道路训练场景，每张图使用独立子目录。完整 200 图保存在 train-data，当前训练使用精简集。
CITY_TRAINING_DIR = DATA_ROOT / "2.0" / "train-data-small"
CITY_TRAINING_FULL_DIR = DATA_ROOT / "2.0" / "train-data"
CITY_TRAINING_COUNT = 100
CITY_COUNT = 10
TEST_DATA_DIR = CITY_TRAINING_DIR.parent / "test"
TEST_ORIGINAL_DIR = TEST_DATA_DIR / "original"
TEST_CITY_DIR = TEST_DATA_DIR / "city"
NEW_CITY_DIR = TEST_DATA_DIR / "new-city"
CITY_TERRAIN_RESOLUTION_M = 25.0  # 城市地形归档的 UTM 网格间距，单位 m。
# 主算法、场景展示和能量预测结果统一写入项目 out 目录。
SAVE_DIR = PROJECT_ROOT / "out"
OUT_DIR = SAVE_DIR
ARCHIVE_TEST_DIR = OUT_DIR / "batch_test_20"
EXECUTION_PROTOCOL = "graph_ppo_rl_alns_2.0"
# 强化学习部署权重、续训断点、逐回合记录和训练曲线。
MODEL_DIR = OUT_DIR / "models"
TRAINING_OUT_DIR = OUT_DIR / "training"
TRAINING_CHECKPOINT_DIR = TRAINING_OUT_DIR / "checkpoints"
TRAINING_METRICS_DIR = TRAINING_OUT_DIR / "metrics"
TRAINING_FIGURE_DIR = TRAINING_OUT_DIR / "figures"
MODEL_ARCHIVE_DIR = DATA_DIR.parent.parent / "model"
GRAPH_POLICY_CHECKPOINT = MODEL_ARCHIVE_DIR / "graph" / "graph_ppo_city_200maps_20261203" / "graph_ppo_city_200maps_20261203.pt"
ROLLING_POLICY_CHECKPOINT = MODEL_ARCHIVE_DIR / "rolling" / "rolling_city_200maps" / "rolling_city_200maps.pt"
GRAPH_TRAINING_OUTPUT = MODEL_DIR / "graph_ppo_city.pt"
ROLLING_TRAINING_OUTPUT = MODEL_DIR / "rolling_city_100.pt"
# 离线部署的 4.1/5.0 模型权重、校准参数和数据元信息。
ENERGY_MODEL_ROOT = DATA_DIR / "energy_prediction"
UAV_MODEL_DIR = ENERGY_MODEL_ROOT / "uav"
UGV_MODEL_DIR = ENERGY_MODEL_ROOT / "ugv"
ENERGY_DEPLOYED_DATA_DIR = ENERGY_MODEL_ROOT / "data"

# 原始地图路径用于默认单图场景和置信度对照。
SCENARIO_DIR = DATA_DIR / "scenario_suite_1.1"
# 默认单场景使用 new-city 的布拉格地图。
SCENARIO_FILE = NEW_CITY_DIR / "osm_221_prag" / "osm_221_prag.json"

# 单场景结果集中写入独立目录，避免在 out 根目录散落运行产物。
SINGLE_SCENARIO_DIR = OUT_DIR / "single_scenario"
FIGURE_DIR = SINGLE_SCENARIO_DIR
# 二十场景和置信度对照结果目录
BATCH_DIR = ARCHIVE_TEST_DIR / "local"
# 兼容旧版输出的十场景静态地图目录
BATCH_MAP_DIR = BATCH_DIR / "scenario_maps"
# 每个批量场景的完整可视化目录
BATCH_MAP_VIZ_DIR = BATCH_DIR / "map_visualizations"
# 默认单场景完整结果 JSON
RESULT_JSON = SINGLE_SCENARIO_DIR / "simulation_result.json"
# 各滚动轮次指标 CSV
ROUND_CSV = SINGLE_SCENARIO_DIR / "round_metrics.csv"
# 全部任务事件 CSV
EVENT_CSV = SINGLE_SCENARIO_DIR / "mission_events.csv"
# 运行日志目录及默认日志文件。
LOG_DIR = OUT_DIR / "logs"
RUN_LOG = LOG_DIR / "run.log"
# 默认场景任务总览图
MAP_FIGURE = FIGURE_DIR / "mission_map.png"
# 各 UAV 剩余电量变化图
ENERGY_FIGURE = FIGURE_DIR / "uav_energy.png"
# 搜索、转场与充电时间轴图
SCHEDULE_FIGURE = FIGURE_DIR / "mission_schedule.png"
# 十场景指标汇总 CSV
BATCH_CSV = BATCH_DIR / "benchmark_summary.csv"
# 十场景指标汇总 JSON
BATCH_JSON = BATCH_DIR / "benchmark_summary.json"
# 不同安全置信度的对照结果 CSV
CONFIDENCE_CSV = BATCH_DIR / "confidence_comparison.csv"
# 置信度对可行候选和求解工作量影响图
CONFIDENCE_FIGURE = BATCH_DIR / "confidence_effect.png"
# 每个批量场景的完整结果 JSON 目录
BATCH_SCENARIO_RESULT_DIR = BATCH_DIR / "scenario_results"
# 最终路径、指标和动画直接写入 out 根目录。
FINAL_VIZ_DIR = SINGLE_SCENARIO_DIR
# 十图按需补能指标图及任务结果总览。
BATCH_PERFORMANCE_FIGURE = BATCH_DIR / "00_scenario_performance_comparison.png"
BATCH_CONTACT_FIGURE = BATCH_DIR / "00_ten_scenario_contact_sheet.png"
# 对比算法位于 1.1 同级目录；正式结果与图表分开保存。
COMPARE_ROOT = PROJECT_ROOT.parent / "compare"
COMPARE_DATABASE = COMPARE_ROOT / "20/out/batch_metadata/results.sqlite3"
COMPARE_INPUT_HASHES = COMPARE_DATABASE.with_name("input_sha256.json")
COMPARE_RESULT_DIR = COMPARE_ROOT / "results"
COMPARE_OUT_DIR = COMPARE_ROOT / "out"
COMPARE_FIGURE_DIR = COMPARE_OUT_DIR / "figures"
# 仅地图图表目录；背景为等高线，道路使用全局海拔色标。
MAPS_ONLY_DIR = BATCH_DIR / "maps_only"
# 根目录单场景兼容产物；批量模式统一使用第 1 张默认地图刷新。
SINGLE_SCENARIO_OUTPUT_FILES = (
    RESULT_JSON,
    ROUND_CSV,
    EVENT_CSV,
    MAP_FIGURE,
    ENERGY_FIGURE,
    SCHEDULE_FIGURE,
    SINGLE_SCENARIO_DIR / "01_ugv_road_paths.png",
    SINGLE_SCENARIO_DIR / "02_uav_air_paths.png",
    SINGLE_SCENARIO_DIR / "03_layered_ground_air_paths.png",
    SINGLE_SCENARIO_DIR / "04_path_length_comparison.png",
    SINGLE_SCENARIO_DIR / "05_final_metric_dashboard.png",
    SINGLE_SCENARIO_DIR / "08_motion_trajectory.gif",
)
# 旧版曾散落在 out 根目录的兼容产物，只用于迁移清理，不再生成。
LEGACY_ROOT_OUTPUT_FILES = (
    OUT_DIR / "simulation_result.json",
    OUT_DIR / "round_metrics.csv",
    OUT_DIR / "mission_events.csv",
    OUT_DIR / "mission_map.png",
    OUT_DIR / "uav_energy.png",
    OUT_DIR / "mission_schedule.png",
    OUT_DIR / "01_ugv_road_paths.png",
    OUT_DIR / "02_uav_air_paths.png",
    OUT_DIR / "03_layered_ground_air_paths.png",
    OUT_DIR / "04_path_length_comparison.png",
    OUT_DIR / "05_final_metric_dashboard.png",
    OUT_DIR / "06_scenario_performance_comparison.png",
    OUT_DIR / "07_ten_scenario_contact_sheet.png",
    OUT_DIR / "08_motion_trajectory.gif",
)
# 每次十地图批量运行前清理的可再生汇总文件和目录。
BATCH_OUTPUT_FILES = (BATCH_CSV, BATCH_JSON, BATCH_PERFORMANCE_FIGURE, BATCH_CONTACT_FIGURE)
BATCH_OUTPUT_DIRS = (BATCH_MAP_DIR, BATCH_MAP_VIZ_DIR, BATCH_SCENARIO_RESULT_DIR, MAPS_ONLY_DIR)
# 地形网格目录。
TERRAIN_DIR = DATA_DIR / "terrain_25m"


@dataclass(frozen=True)
class SimulationConfig:
    """功能：保存 2.0 版本仿真参数。
    参数：字段由命令行或默认值构造。
    返回：不可变的仿真配置对象。
    调用位置：main.py 和仿真核心模块。
    """

    random_seed: int = 20260818  # 调度与实际能耗采样的随机种子，不改变地图断路。
    confidence: float = 0.95  # UAV 与 UGV 能耗预测机会约束置信度，取值范围为 (0.5, 1.0)
    max_rounds: int = 400  # 实际发放新动作的调度轮上限；纯观测和等待不占额度，超限仍规划安全回收。
    batch_workers: int = 3  # 本机16 GB内存使用三进程，单进程网络仍使用一条 CPU 线程。
    uav_speed_kmh: float = 10.0  # UAV 巡航速度，单位 km/h
    ugv_speed_kmh: float = 20.0  # UGV 道路行驶速度，单位 km/h
    uav_battery_wh: float = 300.0  # UAV 最大能量储备，单位 Wh
    uav_battery_limits_wh: tuple[float, float, float, float] = (300.0, 400.0, 400.0, 300.0)  # UAV-1至4的容量上限，单位Wh。
    uav_reserve_wh: float = 90.0  # 任务与安全转场预算之外的最低储备，不是任务后充电阈值，单位 Wh
    charging_power_w: float = 700.0  # UGV 单个充电接口的充电功率，单位 W
    search_duration_min: float = 1.2  # 能量估计测试使用的默认附加任务时长，单位 min
    coverage_segment_max_km: float = 2.5  # 长覆盖航迹的最大工作段长度；保留所有原始航迹，允许段间补能。
    uav_road_inspection_radius_km: float = 0.65  # UAV 航迹检查道路的有效半径，单位 km
    victim_detection_radius_km: float = 0.85  # UAV 搜索航迹检测人员的有效半径，单位 km
    no_fly_clearance_km: float = 0.40  # 禁飞多边形顶点向外扩展的安全距离，单位 km
    energy_uncertainty_scale: float = 0.42  # 功率残差和任务能耗方差的不确定性缩放系数
    uav_energy_consumption_factor: float = 1.08  # 高负载与电池老化压力测试的UAV能耗倍率，规划和执行同时使用
    task_balance_weight: float = 0.0  # 当前仅优化完成时间，负载均衡软惩罚关闭。
    task_balance_candidate_gap: int = 2  # 有低负载可行UAV时，候选累计任务数允许高出的最大项数
    task_balance_quota_slack: int = 1  # 单机任务软配额相对向上取整平均任务数的放宽量
    energy_model_root: str = str(ENERGY_MODEL_ROOT)  # D 盘统一数据根下的离线模型目录
    energy_model_device: str = "cpu"  # 小批量候选推理默认 CPU，支持 auto/cpu/cuda。
    energy_cpu_threads: int = 1  # 小窗口 TCN 的 CPU 线程数，避免多线程启动开销。
    energy_wind_speed_mps: float = 5.0  # 仿真映射到4.1特征的风速，单位 m/s
    energy_wind_direction_deg: float = 0.0  # 风向角，单位度
    wind_update_interval_s: float = 30.0  # 风向风速连续变化的时间尺度，单位秒
    wind_speed_amplitude_mps: float = 6.0  # 平滑风速变化的最大幅度，单位 m/s
    wind_direction_amplitude_deg: float = 95.0  # 平滑风向变化的最大幅度，单位度
    uav_turn_energy_weight: float = 0.65  # 急转弯附加功率系数
    energy_payload_g: float = 250.0  # 仿真映射到4.1特征的载荷，单位 g
    uav_preflight_check_min: float = 0.25  # 停机状态起飞前自检时间，单位 min
    uav_motor_check_min: float = 0.15  # 电机启动后自检时间，单位 min
    uav_takeoff_landing_min: float = 0.60  # 起飞和降落过程总时间，单位 min
    road_slope_weight: float = 0.80  # 道路坡度对路线代价的权重
    road_turn_weight: float = 0.15  # 道路转弯对路线代价的权重
    task_priority_weight: float = 0.0  # 单项任务无独立优先级奖励，优先级进入发现时间目标。
    road_inspection_reward: float = 0.0  # 固定道路排查不领取额外目标奖励。
    stop_when_all_victims_found: bool = False  # 是否在人员全部发现后提前结束；默认继续完成搜索单元
    allocator_name: str = "graph_ppo_rolling_alns"  # 初始图PPO与在线ALNS的结果标识。
    graph_policy_checkpoint: str = ""  # 为空时使用增量代价初始化的图策略。
    rolling_policy_checkpoint: str = ""  # 为空时使用原可行性求解与ALNS权重抽样。
    rolling_policy_stage: int = 5  # 按阶段启用算子、插入、会合补能、重规划。
    insertion_top_k: int = 3
    rendezvous_top_k: int = 3
    optional_route_scouting: bool = True  # 只对当前公开路线内的未知边生成辅助任务。
    rolling_window_tasks: int = 8  # 每轮允许破坏和重插的近期任务数量。
    rolling_time_limit_s: float = 1.5  # 在线重放、修复和邻域搜索的总时限。
    rolling_alns_iterations: int = 18
    alns_iterations: int = 1  # 完整未来染色体ALNS候选评估次数；构造阶段不运行局部ALNS。
    alns_destroy_fraction: float = 0.28  # ALNS 每次破坏的任务比例。
    allocation_candidate_task_limit: int = 16  # 每轮进入候选评价的任务上限，剩余任务在后续轮次滚动进入。
    allocation_candidate_node_limit: int = 6  # 每个 UAV-任务组合保留的近邻汇合节点数量。
    future_tasks_per_sortie: int = 3  # 充电目标按未来连续任务需求规划，不能保证每航次均能完成此数量。
    energy_observation_interval_s: float = 5.0  # 已发生UAV和UGV能耗的在线提交周期，动作尾窗按实际长度提交。
    ugv_obstacle_check_min: float = 0.05  # 车辆在边入口确认未知断路的实际检查时长，单位min。
    objective_weights: tuple[tuple[str, float], ...] = (
        ("search_completion_time_min", 1.0),
        ("priority_weighted_search_completion_time_min", 0.25),
    )

    def uav_capacity_wh(self, uav_id: str) -> float:
        """功能：读取指定无人机的电池容量。
        参数：uav_id 为平台编号。
        返回：各机容量上限，未知编号使用兼容默认值，单位Wh。
        调用位置：初始装载、规划预算与充电执行。
        """
        capacities = dict(zip((f"UAV-{i}" for i in range(1, 5)), self.uav_battery_limits_wh))
        return float(capacities.get(uav_id, self.uav_battery_wh))


def build_config(**overrides: object) -> SimulationConfig:
    """功能：使用可选覆盖参数构造仿真配置。
    参数：overrides 为需要替换的配置字段。
    返回：SimulationConfig 配置对象。
    调用位置：main.py 命令行入口。
    """

    return SimulationConfig(**overrides)


def model_output_path(path: Path) -> Path:
    """将旧的 out 根目录模型路径转换为分类目录中的路径。"""
    resolved = path.expanduser().resolve()
    return MODEL_DIR / resolved.name if resolved.parent == OUT_DIR else resolved


def training_artifact_paths(model: Path) -> tuple[Path, Path, Path]:
    """返回断点、回合记录和曲线路径。自定义目录的产物随权重保存。"""
    checkpoint_dir, metrics_dir, figure_dir = (
        (TRAINING_CHECKPOINT_DIR, TRAINING_METRICS_DIR, TRAINING_FIGURE_DIR)
        if model.parent == MODEL_DIR else (model.parent,) * 3
    )
    return (checkpoint_dir / f"{model.stem}_progress.pt",
            metrics_dir / f"{model.stem}_training.csv",
            figure_dir / f"{model.stem}_training.png")


def ensure_directories() -> None:
    """功能：创建本地场景数据、模型数据和输出目录。
    参数：无。
    返回：无。
    调用位置：main.py 启动阶段。
    """

    # path 表示本次需要确认存在的单个数据或输出目录。
    for path in (
        DATA_DIR,
        SCENARIO_DIR,
        SAVE_DIR,
        OUT_DIR,
        MODEL_DIR,
        TRAINING_CHECKPOINT_DIR,
        TRAINING_METRICS_DIR,
        TRAINING_FIGURE_DIR,
        LOG_DIR,
        BATCH_DIR,
        BATCH_MAP_DIR,
        BATCH_MAP_VIZ_DIR,
        BATCH_SCENARIO_RESULT_DIR,
        MAPS_ONLY_DIR,
        SINGLE_SCENARIO_DIR,
        TERRAIN_DIR,
        ENERGY_MODEL_ROOT,
        UAV_MODEL_DIR,
        UGV_MODEL_DIR,
        ENERGY_DEPLOYED_DATA_DIR,
        COMPARE_ROOT,
        COMPARE_RESULT_DIR,
        COMPARE_OUT_DIR,
        COMPARE_FIGURE_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    # 单独运行配置文件时先创建目录，再输出关键路径供人工检查。
    ensure_directories()
    # key_path 表示当前打印的项目、数据、模型或输出路径。
    for key_path in (PROJECT_ROOT, DATA_DIR, ENERGY_MODEL_ROOT, OUT_DIR):
        print(key_path)
