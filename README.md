# 2.0 · TRIPAL 空地协同搜救

TRIPAL（TCN–RLS-Informed Hierarchical Air–Ground Planning with Graph PPO and Adaptive Large Neighborhood Search Using Look-Ahead Regret Repair），即基于在线能耗校正、异构图策略与前瞻遗憾修复的空地分层协同规划方法。

## 运行与结果

在本目录执行 `python main.py`（等价于 `--batch`）。程序读取 20.1 正式归档中 TRIPAL 的 100 份原始调度输出（20 张地图 × 5 个单目标），按 manifest 校验后提炼摘要，生成 17 张跨图分析图、20 组逐图过程图和汇总表，输出到 `out/batch_test_20`。归档根目录默认为 `S:/python-data-results/collaborative search and rescue/compare/result/20.1`，可用 `SAR_RESULT_ARCHIVE` 覆盖。`--refresh-digests` 强制重新解压校验，`--skip-map-figures` 只画跨图分析图。实现见 [src/result_archive.py](src/result_archive.py) 和 [src/result_figures.py](src/result_figures.py)。[结果分析与图表索引](out/outreadme.md) · [11 种算法对比](../compare/show/README.md)

原版 TRIPAL 2.0 采用连续三窗能耗风险触发，部署使用以下两份 200 图训练权重。默认路径由 [config.py](config.py) 定义。

- 初始图 PPO 模型：`D:\Python-files\UAV-UGV-energy\collaborative search and rescue\model\graph\graph_ppo_city_200maps_20261203\graph_ppo_city_200maps_20261203.pt`
- 滚动规划模型：`D:\Python-files\UAV-UGV-energy\collaborative search and rescue\model\rolling\rolling_city_200maps\rolling_city_200maps.pt`

两份原权重的归档说明分别记载其远端来源为 `/root/autodl-tmp/UAV-UGV-energy/2.0/out/models/graph_ppo_city.pt` 和 `/root/autodl-tmp/UAV-UGV-energy/2.0/out/models/rolling_city.pt`。

单图仿真可执行 `python main.py --single --scenario osm_221_prag.json --objective mission_completion_time_min=1`。训练命令、权重覆盖和历史归档复绘参数见 `python main.py --help`。[算法接口与训练](src/algorithms/README.md)

## 主要功能

- 四架 UAV、两辆同模型 UGV 动态协同；兼容旧场景时过滤 UAV-5/6 与 UGV-3。
- `road_inspection`、`point_search`、`coverage` 和按需生成的 `charge_rendezvous` 使用统一染色体编码。
- 道路路线代价包含道路坡度和转弯信息；UAV从车辆起飞，普通任务结束后保持空中并从任务末点接续，仅在车辆上降落。
- 区域任务使用牛耕地覆盖航线，断路排查任务沿目标道路边生成检查航线。
- 长覆盖航迹在执行前按2.5 km工作段拆分，保留全部扫掠线、转弯和检测范围；每段可独立补能，原区域全部工作段完成才计为原任务完成。
- 任意简单多边形禁飞区外扩、可见图构建和最短折线绕行。
- 基于 D 盘统一数据目录中的 4.1/5.0 数据与 TCN 权重的 UAV/UGV 离线预测、在线 RLS 校正和置信区间。
- 按需前往道路节点会合补能，补能时才执行到达同步和单接口串行充电。
- 未知道路阻断的 UGV/UAV 联合发现、双向 Dijkstra 搜索和选择性缓存失效。
- 十张随机曲线道路灾区地图、道路逐点海拔/坡度/断路属性、仅地图热力图和端到端自动化测试。

## 问题构建

### 道路和空域

道路由 JSON 节点和带曲线点列的无向边构成。约 90% 道路为普通曲线，约 10% 为高起伏、多转弯道路；每条道路记录逐点海拔和局部坡度。UGV 只在道路图节点间移动，汇合点从道路节点选取。空域使用连续坐标，UAV 不受地形限制，但航迹不能穿过禁飞多边形内部。

### 部分可观测障碍

`blocked_edges` 与 `road_edges[].blocked` 保存同一组环境真值，加载时检查集合相等，但不作为算法先验。`RoadNetwork.known_blocked` 初始严格为空，公开边对象的 `blocked` 统一为False，避免通过 `PlanningInput.model.road` 读取真值。UAV在实际航迹进入探测半径时发现，UGV在边入口检查后发现；执行器按发生时刻提交 `obstacle_discovered` 并即时记录 `obstacle_shared`，所有平台共用公共已知集合。发现使路径缓存失效，触发器重新求解未来调度。车辆逐边执行、每个边界使用最新公共知识选路，不提前模拟整条路线并公开未来断路。当前共享假设通信即时无丢包，未建模通信延迟。

道路边使用 `start`、`end`、`slope_percent` 和 `turn_angle_deg` 表达。路线搜索代价为几何长度乘以坡度因子和转弯因子，UGV 执行时间使用同一代价换算，结果事件中同步记录三类道路属性。

### 四类任务与统一染色体

搜索空间每张地图含 32–36 个任务单元；对原有覆盖任务之外没有有效人员检测范围的人员位置，增加点搜索任务。每个任务含中心坐标、优先级和类型：

- `road_inspection`：沿目标道路边飞行，辅助 UGV 排查未知断路。
- `point_search`：到达任务中心进行定点搜索；旧场景中的 `checkpoint` 作为兼容别名。
- `coverage`：在矩形任务区内执行交替方向的牛耕地扫掠航线。
- `charge_rendezvous`：表示 UAV 前往动态选择的 UGV 节点；是否充电由独立动作决定。

UAV 只能在 UGV 上起降。首次任务从当前停靠车辆起飞，普通搜索完成后保持在空中并从任务末点接续下一任务，不在搜索区域落地。需要补能、无法继续安全搜索或全部任务完成时，UAV 才飞往动态选择的车辆回收节点；先于车辆到达时必须悬停，等待时间和动态风悬停能耗均计入计划与执行。人员仅在搜索任务完成时依据实际检测航迹记录发现事件，真值不提供给调度器。每条染色体基因包含 `task_type`、`uav_id`、动态 `ugv_id`、`sequence`、`action` 和可选 `target_edge`；动作包括 `assist`、`execute`、`drive`、`recover`、`charge_wait` 和 `charge`。回收和充电分别编码，普通搜索不隐式附加充电。

### 离线能耗、在线校正与置信度约束

规划阶段由本地 4.1 UAV TCN 按 0.2 s 窗口预测初始风条件下的动力功率，并积分得到离线任务能耗均值。条件残差和任务级校准文件给出逐步不确定性，调度器使用：

$$
E^{\mathrm{upper}}=\hat E+\kappa_{\alpha}\sqrt{\sum_t s_t^2}
$$

其中：

- $\hat E$：离线 TCN 功率积分得到的任务能耗均值，单位 Wh。
- $s_t$：第 $t$ 个时间步的校准能耗标准差，单位 Wh。
- $\kappa_{\alpha}$：当前置信度对应的单侧校准倍率。
- $E^{\mathrm{upper}}$：用于筛选 UAV 安全返航和充电汇合节点的能耗上界。

仿真执行时，风速和风向平滑变化。执行器每5秒提交已发生网络基线和计量、更新公共RLS及剩余动作预测，尾窗按实际长度提交。仅新断路共享、完整服务目的点到达、开始充电或同一UAV动作连续三窗预测最终耗能超过启动预算时调用`solve()`；普通搜索完成、道路中间顶点和充电结束不调用。已启动任务不可抢占，风险机下一动作强制回收。求解期间当前动作可完成，之后等待新方案，禁止执行旧后继；求解墙钟时间计入仿真时间。UGV同样每5秒更新RLS，但不以能耗漂移单独触发求解。

安全约束为：

$$
E^{\mathrm{upper}} \le B_i-B_{\min}
$$

其中 $B_i$ 是 UAV 当前电量，$B_{\min}$ 是安全储备。只有满足约束的任务和汇合节点才进入后续评价。

普通任务、返车和悬停均调用同一 TCN 网络路径预测；不再额外乘 1.25 或增加 35 Wh 回收裕度，预测上界之外仍保留 90 Wh 储备。全部任务完成后必须落回车辆，但不为充满电而追加充电。

## 算法接口

问题定义、场景输入、个体编码、九类指标及离线/在线能耗服务位于 `src/problem_model.py`；全部调度策略位于 `src/algorithms/`。初始整任务规划和后续事件滚动均调用 `PlanningAlgorithm.solve(PlanningInput) -> UnifiedChromosome`。输入包含场景观测、四 UAV/两 UGV 状态快照、能耗预测服务、目标和权重、上一轮个体、已启动动作与锁定车辆目标。输出必须唯一编码每项任务或列出未分配项，并明确回收、行驶、部分充电动作。字段、单位、校验和新算法接入方式见 [`src/algorithms/README.md`](src/algorithms/README.md)。

## 三层运行逻辑与能耗评估层

1. **完整未来规划层**：对剩余任务、可用 UAV 和 UGV 汇合节点构造可行候选，算法在副本上推演后续搜索、回收和部分充电；每次决策只执行首阶段动作。
2. **能量评价与汇合规划层**：每辆 UGV 枚举任务组附近道路节点，确认道路可达，分别估计任务航迹、备用回收航迹和车辆到达前悬停的能耗上界。车辆已在节点但充电接口忙时，UAV 可以先落车排队，不把充电排队误算为空中等待。评价网络保存可行和拒绝候选。
3. **执行和在线重规划层**：已启动动作不可抢占；每5秒更新剩余能耗，风险、任务完成、车辆边界到达和断路共享等变化经独立触发器决定是否重算未来方案。回收策略位于算法，充电可省略或部分充电。

### 当前优化目标与安全约束

默认 UAV 巡航速度为 10 km/h。初始 PPO 和在线 ALNS 先比较未安排任务数量。缺项相同时，最小化搜索任务中最晚的预计完成时刻，加上 0.25 倍的优先级加权预计完成时刻。两项均以 60 min 归一化。每项区域覆盖的优先级均分给其子段，公开优先级归一后用作加权平均的权重。人员坐标属于仿真真值，图 PPO 用同一目标训练，执行器从实际人员发现事件另行统计最后一人的时刻。

滚动 ALNS 在可调整窗口内移除和重插任务，试算航段、回收点与串行充电安排。在可安排任务数量相同的候选中按上述目标比较。

能量安全是硬约束：任务、备用回收与必要悬停的95%预测上界不能超过当前电量减90 Wh。已删除额外1.25倍率、35 Wh固定回收裕度和小余量惩罚，回收后95–100 Wh不作为目标。回收与充电独立，补能时长由算法选择。RLS正常每5秒更新不打断计划；同一UAV动作最终能耗预测连续三窗超过动作预算才触发全期规划，并把该机下一动作约束为回收。

空域规划预计算禁飞区外扩顶点并缓存路径。道路缓存按端点索引，确认新断路时删除经过该边的路径。

### 运行时调用关系

```text
main.py
  -> config.py 构造 SimulationConfig
  -> scenario_factory.py 生成十类场景
  -> scenario.py 读取并校验场景
  -> simulation.py 创建道路、空域、能量和调度对象
  -> scheduler.py 逐轮生成分组汇合计划
       -> planning.py 计算道路路径、空中路径和能耗上界
  -> simulation.py 执行移动、搜索、转场、障碍发现和充电
  -> benchmark.py / visualization.py 保存指标与图表
```

`main.py` 只负责命令行和模式分派；算法状态集中在 `SearchRescueSimulation`，任务与汇合决策集中在 `ThreeLayerScheduler`，道路、空域和能量求解集中在 `src/planning.py`。本次运行的详细算法、约束和结果说明见 [`out/outreadme.md`](out/outreadme.md)。

## 核心配置

| 配置项 | 默认值 | 含义 |
|---|---:|---|
| `random_seed` | 20260818 | 调度和实际能耗随机种子，固定地图断路不变 |
| `confidence` | 0.95 | 能量预测置信度 |
| `max_rounds` | 400 | 新动作发放轮上限（纯观测/等待不计） |
| `uav_speed_kmh` | 10.0 | UAV 巡航速度，km/h |
| `ugv_speed_kmh` | 20.0 | UGV 道路速度，km/h |
| `uav_battery_wh` | 300.0 | 未识别机号的兼容容量，Wh |
| `uav_battery_limits_wh` | 300/400/400/300 | UAV-1至4初始与充电容量上限，Wh |
| `coverage_segment_max_km` | 2.5 | 覆盖航迹工作段长度上限，保留全部原始航迹 |
| `uav_reserve_wh` | 90.0 | UAV 最低安全储备，Wh |
| `charging_power_w` | 700.0 | UGV 单接口充电功率，W |
| `road_slope_weight` | 0.80 | 坡度对道路路线代价的权重 |
| `road_turn_weight` | 0.15 | 转弯对道路路线代价的权重 |
| `uav_preflight_check_min` | 0.25 | 停机起飞前自检时间，min |
| `uav_motor_check_min` | 0.15 | 电机启动后自检时间，min |
| `uav_takeoff_landing_min` | 0.60 | 起飞与降落阶段总时间，min |
| `uav_road_inspection_radius_km` | 0.65 | UAV 道路检查半径，km |
| `victim_detection_radius_km` | 0.85 | 人员检测半径，km |
| `no_fly_clearance_km` | 0.40 | 禁飞区外扩距离，km |
| `energy_uncertainty_scale` | 0.42 | 能量不确定性缩放系数 |
| `uav_energy_consumption_factor` | 1.08 | 规划与执行同步放大的能耗压力倍率 |
| `task_balance_weight` | 0.0 | 当前关闭负载均衡软惩罚 |
| `task_balance_candidate_gap` | 2 | 显式启用多指标均衡模式时的候选任务数差 |
| `task_balance_quota_slack` | 1 | 多指标均衡模式的单机软配额放宽量；当前关闭 |
| `allocation_candidate_task_limit` | 16 | 每次全期求解任务修复的候选窗口 |
| `allocation_candidate_node_limit` | 6 | 每个任务保留的近邻汇合节点数 |
| `rolling_window_tasks` | 8 | 滚动窗口最多可调整的任务数量 |
| `rolling_time_limit_s` | 1.5 | 每轮在线搜索时间预算，单位秒 |

命令行支持随机种子、置信度、最大轮次和可重复的 `--objective NAME=WEIGHT`；其余参数在 `config.py` 的 `SimulationConfig` 中调整。所有运行主要进度及异常追加到 UTF-8 `out/logs/run.log`，`--quiet` 只关闭终端详细进度。

