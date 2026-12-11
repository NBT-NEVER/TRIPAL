# 多 UGV-UAV 灾区协同搜索、断路排查与移动充电仿真 2.0

本项目实现多 UGV、多 UAV 协同灾区搜索仿真。UGV 沿带坡度和转弯属性的道路图行驶，并在道路节点提供移动充电；UAV 在连续二维空域中执行断路排查、任务点搜索和区域覆盖。UAV 不固定归属于某一辆 UGV，每个滚动轮次由分配器根据位置、电量、路径和任务优先级动态选择服务 UGV。

建模层 `src/problem_model.py` 定义场景观测、完整动作个体、能耗服务、硬约束及指标。调度入口为 `PlanningAlgorithm.solve(PlanningInput) -> UnifiedChromosome`。初始阶段由异构图和带动作掩码的 PPO 分配任务。执行阶段由全局事件触发 ALNS，固定已启动动作并调整窗口内的任务和补能服务。求解期间，进行中的动作可完成，平台随后等待新方案。接口和事件见 [算法说明](src/algorithms/README.md)。

## 项目题目建议

**基于图强化学习与事件触发 ALNS 的 UAV–UGV 协同搜索和移动补能规划**。UGV 沿已知道路移动并在节点提供充电，UAV 执行覆盖和检查任务。UGV 抵达路段入口才确认是否通行。能量筛选使用原有 95% 预测上界。

核心文档：

- [`README.md`](README.md) 记录当前 2.0 的稳定运行入口、配置、目录和算法概览。
- [`out/outreadme.md`](out/outreadme.md) 记录实验结果、历史运行和图表。

## 目录

- [主要功能](#主要功能)
- [目录结构](#目录结构)
- [本地模型、数据与路径](#本地模型数据与路径)
- [环境要求](#环境要求)
- [快速开始](#快速开始)
- [问题构建](#问题构建)
- [算法接口](#算法接口)
- [十类地图样本](#十类地图样本)
- [三层运行逻辑与能耗评估层](#三层运行逻辑与能耗评估层)
- [核心配置](#核心配置)
- [输出文件](#输出文件)
- [正式算法对比](#正式算法对比)
- [训练和批量验证](#训练和批量验证)
- [已知限制](#已知限制)
- [文档同步约定](#文档同步约定)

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

## 目录结构

```text
2.0/
├─ config.py                 # 数据路径、车辆参数、置信度和输出路径
├─ main.py                   # 单场景、批量和置信度对照命令行入口
├─ README.md                 # 项目安装、运行、结构、配置和输出说明
├─ requirements.txt          # numpy、matplotlib 等运行依赖
├─ src/
│  ├─ models.py              # 点、多边形、道路、车辆和任务数据结构
│  ├─ scenario.py            # JSON 场景读取、旧矩形格式兼容和校验
│  ├─ scenario_factory.py    # 10 类不规则地图的确定性生成器
│  ├─ city_training_data.py  # OSM 城市训练地图转换、校验和绘图
│  ├─ city_terrain.py        # 高程瓦片对齐、道路坡度和地形归档
│  ├─ planning.py            # 坡度转弯道路搜索、空域可见图和飞行阶段规划
│  ├─ problem_model.py       # 场景观测、个体编码、预测服务、指标与约束
│  ├─ algorithms/            # 图PPO、会合核算、滚动ALNS与兼容调度入口
│  ├─ algorithms/replanning.py # 按全局事件白名单和三窗风险控制重规划
│  ├─ execution.py           # 事件队列执行、观测提交与事件级重规划
│  ├─ scheduler.py           # 旧导入路径兼容重导出
│  ├─ simulation.py          # 障碍发现、任务执行、充电和结果导出
│  ├─ visualization.py       # 任务图、能量图、甘特图和场景样本图
│  └─ benchmark.py           # 10 场景基准与置信度对照
├─ tests/
│  └─ test_system.py         # 道路、空域、能量、置信度和端到端测试
├─ out/                      # 主算法、场景展示和能量预测结果
│  ├─ outreadme.md           # 当前批次算法、结果和图表报告
│  ├─ models/               # 部署权重和各阶段权重
│  ├─ training/
│  │  ├─ checkpoints/       # 含优化器状态的续训断点
│  │  ├─ metrics/           # 逐回合训练 CSV
│  │  └─ figures/           # 训练曲线
│  ├─ logs/                 # 运行日志、异常记录和后台进度
│  ├─ single_scenario/       # 显式 --single 运行的结构化结果和图片
│  └─ batch_rescue_objective/ # 十场景汇总、结果 JSON 和可视化
（同级）compare/              # 算法对比代码、结果与分类图表
```

## 本地模型、数据与路径

正式基准地图、25 m 地形网格、4.1/5.0 模型权重、scaler、区间校准文件和能量预测数据位于 D 盘 `data\1.1`。强化学习训练地图位于同一数据根的 `data\2.0`。

```text
 D:\Python-files\UAV-UGV-energy\collaborative search and rescue\data\1.1\
├─ scenario_suite_1.1/                     # 十张随机曲线道路场景 JSON
├─ terrain_25m/                             # 25 m 地形网格
└─ energy_prediction/
   ├─ uav/uav1..uav4/                      # 4.1 TCN、scaler、RLS 区间校准
   ├─ ugv/                                 # 5.0 车辆 TCN、scaler、区间校准
   └─ data/uav_4_1、data/ugv_5_0            # 随模型部署的数据集
```

仿真中的 `EnergyEstimator` 调用本地 4.1 Planning TCN，`VehicleEnergyPredictor` 调用本地 5.0 车辆 TCN。规划层使用初始风条件计算离线能耗均值和置信上界；执行层每秒重新读取仿真风速、风向调用同一离线 TCN，实际遥测只由当前时刻及之前的窗口产生，每 5 秒把已经结算的窗口交给 UAV 端 RLS 更新。UGV 同样每5秒提交已发生的行驶能耗并预测当前边的剩余能耗；动作尾窗按实际长度提交。急转弯由路径转角和逐秒转弯率共同增加功率补偿。

路径统一定义在 `config.py`：

| 常量 | 默认位置 | 用途 |
|---|---|---|
| `PROJECT_ROOT` | 当前 `2.0` 目录 | 项目根目录 |
| `DATA_DIR` | `D:\Python-files\UAV-UGV-energy\collaborative search and rescue\data\1.1` | 地图、地形、能量数据和模型根目录 |
| `SCENARIO_DIR` | `DATA_DIR\scenario_suite_1.1` | 十张场景 JSON |
| `CITY_TRAINING_DIR` | D 盘数据根中的 `2.0\train-data` | 200 张城市训练图与简图 |
| `ENERGY_MODEL_ROOT` | `DATA_DIR\energy_prediction` | 4.1/5.0 权重、数据和校准文件 |
| `OUT_DIR` | `2.0\out` | 主算法 JSON、CSV、图片和动画 |
| `COMPARE_RESULT_DIR` | `compare\results` | 对比算法正式结果 |

启动时读取 D 盘 `scenario_suite_1.1` 中固定的十张地图；仓库内 `data/1.1` 保存用于版本管理的同一份数据快照。地图、地形、权重、scaler 或校准文件缺失时，程序抛出 `FileNotFoundError`。地图 JSON 的 `blocked_edges` 是道路断路的唯一真值，并须与各道路 `blocked` 标记完全一致。

## 环境要求

- Python 3.10 或更高版本。
- Windows PowerShell 示例命令；代码本身使用 `pathlib` 管理路径。
- `numpy>=1.26,<3.0`。
- `torch>=2.0`。
- `pillow>=10.0`。
- `matplotlib>=3.8,<4.0`。
- GIF 由 Matplotlib 渲染并用 Pillow 逐帧写出，无需安装 ffmpeg。

## 快速开始

在项目目录执行：

```powershell
python -m pip install -r requirements.txt
python main.py
```

默认命令以3个独立进程运行全部10个场景，可通过 `--workers` 调整并行数；使用随机种子 `20260818`、置信度 `0.95` 和最多400个实际发放新动作的调度轮次，纯观测和等待不占额度，超限后仍尝试安全回收。仿真默认继续执行，直到所有区域覆盖单元和检查点任务完成；人员全部发现只作为独立搜救判据，不再提前结束任务。运行日志追加写入 `out/logs/run.log`，含进程编号以区分并行场景。

### 常用命令

单场景可指定随机种子、滚动轮数、置信度和场景文件：

```powershell
python main.py --scenario 03_long_serpentine_corridor.json --seed 20260818 --max-rounds 400 --confidence 0.95
python main.py --single --no-plots
python main.py --no-plots
```

批量运行 10 个场景。批量模式无论是否指定 `--no-plots`，都会为每张地图生成规定的编号可视化目录；该选项只影响旧版 `scenario_maps` 静态样本图：

```powershell
python main.py --batch --no-plots
python main.py --batch
python main.py --batch --resume --workers 3
```

默认命令和显式的 `--batch` 都运行全部10个场景，每个工作进程输出带场景编号的事件级进度，结果按场景编号汇总。`--resume` 保留已有JSON，核对仿真配置后复用并补全缺图；并行数不影响配置一致性。普通批量启动会清理旧可再生产物。16 GB内存环境建议使用 `--workers 3`；8进程曾在本机触发内存不足。`--single` 或 `--scenario` 用于单场景运行；`--no-plots` 在单场景关闭绘图，在批量只关闭兼容的 `scenario_maps` 静态样本图；`--quiet` 关闭详细终端进度，日志仍保留。

比较同一场景在四种能量安全置信度下的可行性和求解工作量：

```powershell
python main.py --compare-confidence
```

运行测试：

```powershell
python -m compileall -q .
python -m unittest discover -s tests -v
```

### 命令行参数

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `--seed` | `20260818` | 设置隐藏障碍和实际能耗采样随机种子 |
| `--max-rounds` | `400` | 设置实际发放新动作的调度轮数上限 |
| `--confidence` | `0.95` | 设置能量机会约束置信度，必须位于 `(0.5, 1.0)` |
| `--objective` | 搜索最晚完成 1，优先级加权完成 0.25 | 重复传入 `NAME=WEIGHT` 指定目标及权重 |
| `--scenario` | 无 | 指定 `SCENARIO_DIR` 中的 JSON 文件名，并运行单场景 |
| `--batch` | 默认开启 | 运行十类不规则场景基准 |
| `--workers` | `3` | 批量独立场景进程数，串行运行设为 `1` |
| `--resume` | 关闭 | 配置一致时复用已有批量JSON，补跑缺失场景及缺图 |
| `--single` | 关闭 | 只运行一个场景；未指定 `--scenario` 时使用默认场景 |
| `--compare-confidence` | 关闭 | 在默认场景比较 0.80、0.90、0.95、0.99 |
| `--no-plots` | 关闭 | 单场景跳过图片；批量模式仍生成每张地图规定的结果图 |
| `--quiet` | 关闭 | 关闭详细终端进度，只保留最终汇总 |

`--batch` 和 `--single` 互斥；未指定二者且未指定 `--scenario` 时，`main.py` 默认执行 `--batch`。`--compare-confidence` 是独立运行模式，传入后优先执行置信度对照。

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

## 十类地图样本

运行时读取 D 盘 `data\1.1\scenario_suite_1.1/` 的十张固定地图。场景包含随机曲线道路、4–7 个不规则禁飞区、32–36 个搜索单元、12 名待发现人员、两辆 UGV 和四架 UAV。关闭地图中明确声明的道路后，十张图仍各自连通。断路不会按种子抽样；种子只影响调度和能耗扰动。人员坐标保持原样，对不在任何有效覆盖或点搜索探测范围内的人员追加了 18 个定点任务。

| 文件 | 场景类型 | 结构特征 |
|---|---|---|
| `01_irregular_valley.json` | 不规则山谷网 | 随机曲线道路、海拔起伏、隐藏断路和空域阻断 |
| `02_dense_urban_blocks.json` | 密集城市街区 | 高密度交叉道路、多禁飞区 |
| `03_long_serpentine_corridor.json` | 长条蛇形走廊 | 路径长短差异大、远端汇合压力高 |
| `04_river_crossing.json` | 河流穿越 | 两岸道路由少数桥接边连接 |
| `05_ring_and_radials.json` | 环形放射网 | 环路与放射支路形成替代路径 |
| `06_industrial_maze.json` | 工业迷宫 | 高冗余路网和多阻塞绕行 |
| `07_fan_out_hillside.json` | 扇出山坡 | 从狭窄入口向多个坡面分叉 |
| `08_split_plateau.json` | 分裂台地 | 两个高地由瓶颈道路连接 |
| `09_coastal_strip.json` | 海岸条带 | 长条形区域、横向连接少 |
| `10_rubble_branching.json` | 废墟分支网 | 多分支、局部断路和不规则障碍 |

场景 JSON 的核心字段为 `road_nodes`、`road_edges`、`blocked_edges`、`no_fly_zones.vertices`、`search_cells`、`victims`、`ugvs`、`uavs` 和 `map_description`。数据文件完整保存道路几何和断路，1.1 主项目与对比项目从同一路径加载。地图绘图和环境执行使用同一断路真值，算法只读取已发现且共享的断路；结果绘图校验 UGV 节点轨迹，不再跨越断路补画道路。空中覆盖的半圆折返进入实际任务航迹、时间和能耗计算。

### 场景 JSON 格式

自定义场景至少应包含以下结构：

```json
{
  "name": "场景名称",
  "scenario_type": "custom",
  "road_nodes": {"A1": [0.0, 0.0], "A2": [1.2, 0.8]},
  "road_edges": [["A1", "A2"]],
  "no_fly_zones": [
    {"name": "NFZ-1", "vertices": [[2.0, 2.0], [3.0, 2.0], [2.6, 3.0]]}
  ],
  "search_cells": [
    {
      "id": "C01",
      "center": [4.0, 3.0],
      "priority": 1.0,
      "task_type": "coverage",
      "width_km": 1.6,
      "height_km": 1.2,
      "sweep_spacing_km": 0.35,
      "check_delay_min": 0.0
    }
  ],
  "victims": [{"id": "V01", "position": [4.1, 3.2]}],
  "ugvs": [{"id": "UGV-1", "start_node": "A1"}],
  "uavs": [{"id": "UAV-1", "start_node": "A1"}],
  "obstacle_candidate_edges": [["A1", "A2"]]
}
```

道路边长度不在 JSON 中重复保存，`load_scenario()` 根据两端节点坐标计算欧氏距离。禁飞区也兼容旧版 `bounds: [x_min, y_min, x_max, y_max]` 矩形格式。场景必须至少包含道路、搜索单元、UGV 和 UAV；道路边不能引用未知节点，搜索单元中心不能位于禁飞区严格内部。UAV 的 `host_ugv` 字段可省略，服务 UGV 由每轮分配结果确定。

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

## 输出文件

显式执行 `--single` 时，单场景结果集中写入 `out/single_scenario/`，不在 `out/` 根目录散落文件：

| 文件 | 内容 |
|---|---|
| `simulation_result.json` | 配置、四类任务染色体、覆盖率、车辆轨迹、能量历史和评价网络 |
| `round_metrics.csv` | 每轮新增覆盖、计划类型、回收耗时、充电时长和 UGV 行驶时长 |
| `mission_events.csv` | 道路修复、自检、起降、搜索、充电汇合和人员发现事件 |
| `mission_map.png` | 单场景道路、禁飞区、搜索单元和 UAV 航迹 |
| `uav_energy.png` | UAV 剩余电量与 UGV 累计实际行驶耗能 |
| `mission_schedule.png` | 四 UAV/两 UGV 调度、剩余电量、每轮新增覆盖及支持动作时长 |

单场景路径视图也写入 `out/single_scenario/`：

| 文件 | 展示内容 |
|---|---|
| `01_ugv_road_paths.png` | UGV 固定道路轨迹、隐藏阻断边和在线重规划 |
| `02_uav_air_paths.png` | 各 UAV 连续空中航迹、方向箭头和禁飞区绕行 |
| `03_layered_ground_air_paths.png` | 左右分层展示地面层与空中层路径 |
| `04_path_length_comparison.png` | UGV/UAV 累计路径长度柱状对比 |
| `05_final_metric_dashboard.png` | 覆盖率、人员发现率、障碍认知、任务时间和求解开销 |
| `08_motion_trajectory.gif` | UGV/UAV 全部运动路径和时间推进动画 |

评价网络中的不可行候选使用 `null` 表示不适用的 `score`、能量上界或裕度，并以 `allow_nan=False` 严格写入 JSON；输出中不会出现非标准的 `Infinity`、`-Infinity` 或 `NaN`。

执行 `python main.py` 会运行十场景。批量开始前，程序清理 `config.py` 明确列出的可再生产物目录和旧版根目录文件。使用 `--batch --resume --workers 1` 可逐图复用配置一致的 JSON，并补齐缺失图表。十图汇总写入 `out/batch_rescue_objective/`，每场景产物写入 `out/batch_rescue_objective/map_visualizations/map_01_*` 至 `map_10_*`。批量模式的 `--no-plots` 只关闭 `scenario_maps` 静态样本图。单场景模式的 `--no-plots` 只写结构化结果。

每张任务结果图的图例使用独立颜色标注 UGV 和 UAV。UGV 图例明确注明“道路移动/移动充电”，UAV 图例注明“断路排查/任务点/区域覆盖”。矩形表示覆盖区域，`P` 标记表示任务点，地图固定断路使用黑色较粗实线，并在图例中单独说明，不再绘制红色虚线或叉号。

所有图表统一由 `src/visualization.py::_configure_fonts()` 配置中文字体，优先使用 Windows 的 Microsoft YaHei/SimHei 字体；置信度对照图和动态 GIF 也会复用该配置。若只需重新生成置信度曲线，执行 `python main.py --compare-confidence`。新增绘图函数必须调用同一字体配置，避免 Matplotlib 使用不含中文字形的 DejaVu Sans 产生方框。

主算法批量结果写入 `out/batch_rescue_objective/`：

| 文件 | 内容 |
|---|---|
| `benchmark_summary.csv/json` | 逐图覆盖、人员、双时间、记录与未截断最低电量、原始超限次数及最大缺口、障碍及规划统计 |
| `00_scenario_performance_comparison.png` | 十场景任务时间、搜索/充电次数和最低 UAV 电量对比 |
| `00_ten_scenario_contact_sheet.png` | 十张地图实际任务结果总览 |
| `confidence_comparison.csv` | 置信度可行性和时间对照（按需运行） |
| `confidence_effect.png` | 置信度--可行候选数、置信度--求解工作量曲线（按需运行） |
| `scenario_maps/*.png` | 10 张批量场景结果缩略图 |
| `map_visualizations/map_01_*` 至 `map_10_*` | 每张地图10项产物：7张基础结果图、分配调度图、UAV/UGV能量图和按真实事件时间播放的1664×1024 UAV剩余电量GIF |
| `scenario_results/*.json` | 各场景完整仿真结果 |

`planning_cpu_ms` 是实际墙钟规划耗时，受机器负载影响；`solver_time_ms` 是由本轮新增评价记录数和置信度分位数计算的确定性求解工作量，用于跨置信度和跨场景比较。两者均写入结果，不能把后者解释为操作系统精确计时。

## 正式算法对比

```powershell
python -m compare.run_comparison --repeats 3 --max-rounds 80 --workers 8
python -m compare.analyze_results
```

主算法及九类对照共用任务、地图、路径规划、部署模型和汇合解码器；只替换当前轮任务分配器。候选范围一致，各搜索算法迭代次数不同，不能称为严格等计算预算。运行器使用CPU、每工作进程1线程，按配置和源文件哈希续跑；完整实例逐个保存gzip原始记录和指标。配置变化时需指定新的 `--output` 目录。

输出约定见 [../compare/README.md](../compare/README.md)，已有结果与统计解释见 [../compare/results/analysis.md](../compare/results/analysis.md)。该对比批次早于按需充电修改，属于旧策略历史结果，2026-11-16仅重跑主算法十图，当前10 km/h单目标配置尚未重跑，不据此宣称算法排名。任务完成率和严格成功率分开统计；后者还要求全人员发现、电量储备满足且没有裁剪前实际能耗违约。主算法运行细节写入 `out/outreadme.md`，算法比较和逐图分析写入 `../compare/out/outreadme.md`。

## 训练和批量验证

图 PPO 和滚动策略统一从 D 盘 `data/2.0/train-data` 加载 200 张实景道路训练图及其 25 m 地形归档。单图测试和正式批量测试使用 `data/1.1/scenario_suite_1.1` 的十张原图。

```powershell
python main.py --train-ppo 200 --training-rounds 2
python main.py --train-rolling 200
python main.py --batch --results-only --policy-checkpoint out/models/graph_ppo_city.pt --rolling-checkpoint out/models/rolling_city.pt
```

图 PPO 每轮重新打乱训练图顺序，200 回合遍历一遍城市集。滚动策略按算子、插入位置、会合与补能、重规划的顺序训练，后续阶段继承前一阶段检查点。图 PPO 保存训练结束时的权重，滚动策略保存各阶段结束时的权重。

训练默认使用 `--training-device auto`，PyTorch 检测到 CUDA 时，策略网络、动作采样、损失计算和参数更新在 GPU 上运行。其余环境自动使用 CPU。可显式指定 `--training-device cpu` 或 `--training-device cuda`，后者要求环境支持 CUDA。路径搜索、仿真与冻结的能耗模型推理仍在 CPU。相同数据、参数和权重下，可以用 `--resume` 跨 CPU、CUDA 加载训练断点。

权重及各阶段权重存于 `out/models`。同名前缀的续训断点、逐回合 CSV 和训练曲线分别从 `out/training/checkpoints`、`out/training/metrics` 和 `out/training/figures` 读取或写入。旧命令中的 `out/<权重文件>` 自动解析到 `out/models`。指定其他权重目录时，对应的断点、CSV 和曲线随权重保存。

### 城市训练地图

北京、上海、柏林、汉堡、科隆、巴黎、马德里、布达佩斯、华沙、东京各 20 张。每张地图裁剪自不同地理窗口，邻近窗口可重叠。同城地图做独立泛化评估时应按城市分组。东京的狭长模板按同面积调整长宽比，以适应提取包的东西向覆盖范围。每个 `osm_NNN_城市` 子目录保存同名场景 JSON 和 `overview.png`，根目录的 `index.csv` 记录规模、来源和场景种子。

北京和上海使用 OpenStreetMap France 提取包，其余城市使用 BBBike 提取包。场景 JSON 保留提取链接、文件 SHA-256、WGS84 裁剪四角、UTM 原点、OSM 节点与道路编号及生成种子。采样网格和道路图最短路提取连通骨架，再把道路简化为当前 UGV 模型的无向边。断路保留一棵随机生成树，其余边按约 12% 的总道路比例抽样。禁飞区、车辆配置、任务和待搜救人员均为仿真设置。道路数据由 OpenStreetMap 贡献者提供，按 ODbL 1.0 使用。[OpenStreetMap 署名和许可](https://www.openstreetmap.org/copyright) · [OSM France 城市提取包](https://download.openstreetmap.fr/extracts/asia/china/) · [BBBike 城市提取包](https://download.bbbike.org/osm/bbbike/)

每个城市地图目录还含一份 Copernicus GLO-30 地表高程归档。源分辨率约 30 m，按地图原 UTM 坐标双线性重采样到 25 m。道路折线从平滑后的地表采样，更新逐点高程、局部坡度、局部极值和整边平均坡度。坡度按 JSON 的起终点方向存储，UGV 反向行驶时由规划器换算符号。地表高程含建筑和植被，桥梁、隧道与立交的实际标高需由额外数据确定。训练输入已经变化，此次更新前的城市训练断点应继续使用其原始数据或从新权重路径开始训练。[Copernicus GLO-30 数据与许可](https://registry.opendata.aws/copernicus-dem/)

复现需准备同一快照的十份 PBF，按转换脚本中 `CITIES` 的英文标识命名为 `Beijing.pbf` 等。转换需要 Python 3.11+，附加依赖只在生成数据时使用。

```powershell
python -m pip install osmium pyproj scipy networkx rasterio
python -m src.city_training_data 'D:/osm-snapshots' --output 'D:/osm-regenerated'
python -m src.city_terrain 'D:/glo30-tiles' --source 'D:/osm-regenerated' --output 'D:/osm-with-terrain'
```

高程瓦片的下载地址和 SHA-256 见数据目录的 `dem_tiles.csv`。

```powershell
python main.py --train-ppo 1 --training-rounds 1 --scenario osm_001_beijing.json --policy-checkpoint out/models/graph_ppo_smoke.pt
python main.py --train-rolling 200 --resume
python main.py --batch --resume --workers 1 --policy-checkpoint out/models/graph_ppo_city.pt --rolling-checkpoint out/models/rolling_city.pt
```

逐图原始记录和证据见 [输出报告](out/outreadme.md)。

## 已知限制

- 在计算时限内仍无法安排的任务记录为 `unassigned_task_ids`。发放首动作前复核 90 Wh 储备约束。
- 道路坡度和转弯以路线代价因子近似，尚未用真实车辆动力学或高程剖面校准。
- 起飞、降落和自检使用阶段事件及固定时间近似，尚未建模三维姿态和飞控状态机。
- 道路算法是双向 Dijkstra 加选择性缓存失效，不是完整 BLPA* 或 fBD* Lite。
- 禁飞区外扩采用质心径向近似，线段检查按多边形交点切分开区间并判断内部。
- 能量模型从 `D:\Python-files\UAV-UGV-energy\collaborative search and rescue\data\1.1\energy_prediction` 读取 4.1/5.0 TCN、数据和校准文件；运行时完全不依赖 `D:\Python-files\Energy-prediction`。风场是真值仿真的平滑随机变化，置信区间是离线校准与在线 RLS 的工程仿真，仍需真实飞行数据复核。
- 执行器在 90 Wh 处限制部分动作的扣电，同时保留原始能耗、限幅标记和储备缺口。批量报告独立显示两种电量口径。
- 已有5.0车辆能耗仿真，但车辆窗口和边级RLS存在时间尺度近似；尚不建模充电损失、动态禁飞区、通信延迟、人员误检和后续救援转运。
- UAV 离线路径不确定度由任务级校准序列近似，在线 RLS 只使用已完成窗口更新；不能视为实机安全认证。

## 文档同步约定

每次修改场景格式、配置参数、能量公式、调度流程、输出字段或测试，都应同步更新本 README、`improve.md` 和 `out/outreadme.md`。新增场景还应更新十张地图表和批量输出说明。
