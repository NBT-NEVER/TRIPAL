# _*_coding:UTF-8_*_
"""
开发者: NBT
开发时间: 2026-11-10
文件名: models.py
功能说明: 定义道路、任务、车辆状态和三层调度结果数据结构
版本号：2.0
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import cos, hypot, pi, sin


TASK_TYPES = (
    "road_inspection",  # 断路排查任务。
    "point_search",  # 任务点搜索任务。
    "coverage",  # 区域覆盖搜索任务。
    "charge_rendezvous",  # 充电汇合动作，仅在剩余电量无法安全执行任务时生成。
)


TASK_TYPE_ALIASES = {
    "checkpoint": "point_search",  # 兼容 1.0 场景中的任务点名称。
    "coverage_search": "coverage",  # 兼容外部场景中的区域搜索名称。
}


@dataclass(frozen=True)
class Point:
    """功能：表示二维平面中的坐标点。
    参数：x 和 y 的单位均为 km。
    返回：不可变坐标对象。
    调用位置：道路、航迹、任务和禁飞区模型。
    """

    x: float  # 点的横坐标，单位 km
    y: float  # 点的纵坐标，单位 km

    def distance_to(self, other: "Point") -> float:
        """功能：计算两点间欧氏距离。
        参数：other 为另一坐标点。
        返回：距离，单位 km。
        调用位置：道路和空中路径代价计算。
        """

        return hypot(self.x - other.x, self.y - other.y)


@dataclass(frozen=True)
class NoFlyZone:
    """功能：表示任意简单多边形禁飞区。
    参数：name 为名称，vertices 为逆时针或顺时针顶点坐标。
    返回：不可变禁飞区对象。
    调用位置：空中可见图规划器。
    """

    name: str  # 禁飞区名称，用于场景标识和图例
    vertices: tuple[Point, ...]  # 简单多边形的有序顶点坐标

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """功能：计算禁飞多边形的外包矩形。
        参数：无。
        返回：x 最小值、y 最小值、x 最大值和 y 最大值。
        调用位置：场景绘图和边界检查。
        """

        return (
            min(point.x for point in self.vertices),
            min(point.y for point in self.vertices),
            max(point.x for point in self.vertices),
            max(point.y for point in self.vertices),
        )

    @property
    def centroid(self) -> Point:
        """功能：计算顶点平均位置作为多边形外扩参考点。
        参数：无。
        返回：禁飞区参考中心点。
        调用位置：空中规划器生成安全外扩顶点。
        """

        return Point(
            sum(point.x for point in self.vertices) / len(self.vertices),
            sum(point.y for point in self.vertices) / len(self.vertices),
        )

    def expanded_vertices(self, clearance_km: float) -> tuple[Point, ...]:
        """功能：沿顶点相对中心方向生成保守的安全外扩多边形。
        参数：clearance_km 为外扩距离，单位 km。
        返回：外扩后顶点坐标元组。
        调用位置：AirPathPlanner 构建可见图。
        """

        center = self.centroid  # center 为顶点平均中心，用作径向外扩参考点。
        expanded: list[Point] = []  # expanded 按原顶点顺序保存外扩后的坐标。
        for point in self.vertices:
            # dx、dy 是当前顶点相对参考中心的横向和纵向偏移，单位 km。
            dx, dy = point.x - center.x, point.y - center.y
            norm = hypot(dx, dy)  # norm 是中心到当前顶点的欧氏距离，单位 km。
            if norm == 0:
                expanded.append(point)
            else:
                expanded.append(Point(point.x + clearance_km * dx / norm, point.y + clearance_km * dy / norm))
        return tuple(expanded)

    def contains(self, point: Point, strict: bool = False) -> bool:
        """功能：判断点是否位于禁飞区内。
        参数：point 为坐标，strict 控制是否排除边界。
        返回：位于区域内时为 True。
        调用位置：场景校验和航段碰撞检测。
        """

        inside = False  # inside 保存射线法当前累计得到的点内外状态。
        for start, end in zip(self.vertices, self.vertices[1:] + self.vertices[:1]):
            # start、end 是当前检查的多边形相邻顶点，cross 是点与边的二维叉积。
            cross = (end.x - start.x) * (point.y - start.y) - (end.y - start.y) * (point.x - start.x)
            # on_segment 表示目标点是否落在当前多边形边界线上。
            on_segment = abs(cross) < 1e-9 and min(start.x, end.x) - 1e-9 <= point.x <= max(start.x, end.x) + 1e-9 and min(start.y, end.y) - 1e-9 <= point.y <= max(start.y, end.y) + 1e-9
            if on_segment:
                return not strict
            intersects_ray = (start.y > point.y) != (end.y > point.y)  # 水平射线是否跨过当前边的纵向范围。
            if intersects_ray:
                # intersection_x 是多边形边与目标点水平射线的交点横坐标。
                intersection_x = (end.x - start.x) * (point.y - start.y) / (end.y - start.y) + start.x
                if point.x < intersection_x:
                    inside = not inside
        return inside


@dataclass(frozen=True)
class RoadEdge:
    """功能：表示 UGV 可通行的无向道路边。
    参数：start、end 为节点编号，length_km 为道路长度。
    返回：不可变道路边对象。
    调用位置：道路图和增量搜索。
    """

    start: str  # 道路边起点编号；无向图中只用于保存输入顺序
    end: str  # 道路边终点编号
    length_km: float  # 道路边长度，单位 km
    slope_percent: float = 0.0  # 道路坡度，正值表示上坡，单位 %。
    turn_angle_deg: float = 0.0  # 车辆经过该边关联的转弯强度，单位度。
    geometry_km: tuple[tuple[float, float], ...] = ()  # 曲线道路逐点坐标，单位 km。
    elevation_m: tuple[float, ...] = ()  # 曲线道路逐点海拔，单位 m。
    local_slope_percent: tuple[float, ...] = ()  # 曲线道路逐点局部坡度，单位 %。
    blocked: bool = False  # 地图原数据中的固定断路，与 blocked_edges 字段严格一致。

    @property
    def key(self) -> tuple[str, str]:
        """功能：生成与方向无关的道路边键。
        参数：无。
        返回：按字典序排列的节点编号元组。
        调用位置：障碍记录和路径缓存。
        """

        return tuple(sorted((self.start, self.end)))


@dataclass(frozen=True)
class SearchCell:
    """功能：表示一个区域覆盖任务或单点检查任务。
    参数：几何尺寸、扫掠间距和检查延迟用于区分两类任务。
    返回：不可变搜索任务对象。
    调用位置：任务分配层。
    """

    cell_id: str  # 搜索单元唯一编号
    center: Point  # 搜索单元中心坐标
    priority: float  # 调度时使用的任务优先级，数值越大越优先
    task_type: str = "coverage"  # 任务类型：断路排查、任务点、区域覆盖或充电汇合。
    width_km: float = 1.6  # 区域覆盖矩形宽度，单位 km
    height_km: float = 1.2  # 区域覆盖矩形高度，单位 km
    sweep_spacing_km: float = 0.35  # 牛耕地相邻扫掠线间距，单位 km
    check_delay_min: float = 0.0  # 检查点附加停留时间，单位 min
    target_edge: tuple[str, str] | None = None  # 断路排查任务对应的道路边。
    target_node: str | None = None  # 充电汇合任务对应的道路节点。
    parent_cell_id: str | None = None  # 分段覆盖对应的原始任务编号。
    coverage_path: tuple[Point, ...] = ()  # 原始扫掠航迹的连续子段，不降低覆盖密度。

    @property
    def canonical_task_type(self) -> str:
        """功能：把旧版任务名称映射为 1.1 统一任务类型。
        参数：无，使用当前任务的 task_type。
        返回：统一任务类型字符串。
        调用位置：染色体编码、调度和仿真事件记录。
        """

        return TASK_TYPE_ALIASES.get(self.task_type, self.task_type)

    def inspection_path(self) -> tuple[Point, ...]:
        """功能：生成区域任务的牛耕地式覆盖航迹或检查点航迹。
        参数：无，使用当前任务中心、尺寸、扫掠间距和类型。
        返回：按访问顺序排列的检测航迹点元组。
        调用位置：调度器能耗评估、仿真执行和路径动画。
        """

        if self.coverage_path:
            return self.coverage_path
        if self.canonical_task_type != "coverage":
            return (self.center,)
        half_width = max(0.2, self.width_km / 2.0)  # 覆盖矩形半宽，最小 0.2 km。
        half_height = max(0.2, self.height_km / 2.0)  # 覆盖矩形半高，最小 0.2 km。
        spacing = max(0.12, self.sweep_spacing_km)  # 实际扫掠间距，最小 0.12 km。
        row_count = max(2, int(round((2.0 * half_height) / spacing)) + 1)  # 纵向扫掠行数。
        # rows 保存每条水平扫掠线的纵坐标。
        rows = [
            self.center.y - half_height + (2.0 * half_height) * index / (row_count - 1)
            for index in range(row_count)
        ]
        points: list[Point] = [Point(self.center.x - half_width, rows[0])]  # 从首条扫掠线左端开始。
        direction = 1.0  # 每行结束后的折返方向，正值表示从右侧绕行。
        for index, y_value in enumerate(rows):
            endpoint_x = self.center.x + half_width if direction > 0 else self.center.x - half_width
            points.append(Point(endpoint_x, y_value))
            if index == len(rows) - 1:
                break
            next_y = rows[index + 1]  # 下一条扫掠线的高度。
            radius = abs(next_y - y_value) / 2.0  # 相邻扫掠线之间的半圆折返半径。
            center_x = endpoint_x  # 半圆端点与直线段相切，向覆盖区外侧折返。
            for sample in range(1, 13):
                angle = -pi / 2.0 + pi * sample / 12.0  # 从当前车道切向连续转入下一条车道。
                points.append(Point(center_x + direction * radius * cos(angle), (y_value + next_y) / 2.0 + radius * sin(angle)))
            direction *= -1.0
        return tuple(points)

    @property
    def is_coverage(self) -> bool:
        """功能：判断当前任务是否需要完整区域覆盖。
        参数：无。
        返回：区域覆盖任务为 True，检查点任务为 False。
        调用位置：调度时间、能耗和地图图例计算。
        """

        return self.canonical_task_type == "coverage"

    @property
    def is_road_inspection(self) -> bool:
        """功能：判断当前任务是否为断路排查任务。
        参数：无。
        返回：断路排查任务为 True。
        调用位置：调度器构造 UAV 道路排查航线。
        """

        return self.canonical_task_type == "road_inspection"

    @property
    def is_point_search(self) -> bool:
        """功能：判断当前任务是否为任务点搜索任务。
        参数：无。
        返回：任务点搜索任务为 True。
        调用位置：任务执行和人员检测。
        """

        return self.canonical_task_type == "point_search"

    @property
    def is_charge_rendezvous(self) -> bool:
        """功能：判断当前任务是否为充电汇合动作。
        参数：无。
        返回：充电汇合动作时为 True。
        调用位置：统一染色体编码和执行事件。
        """

        return self.canonical_task_type == "charge_rendezvous"


@dataclass
class UAVState:
    """功能：保存无人机随仿真更新的状态。
    参数：编号、位置、电量、归属 UGV 和可用时刻。
    返回：可变无人机状态对象。
    调用位置：调度器和事件仿真器。
    """

    uav_id: str  # UAV 唯一编号
    position: Point  # UAV 当前二维位置
    battery_wh: float  # UAV 当前剩余电量，单位 Wh
    host_ugv_id: str | None = None  # 兼容旧数据的字段；1.1 中不作为固定归属约束
    available_time_min: float = 0.0  # UAV 完成当前计划后再次可用的绝对时刻，单位 min
    energy_history: list[tuple[float, float]] = field(default_factory=list)  # 时间与剩余电量的历史序列
    airborne: bool = False  # True 表示仍在空中，接续任务不得再次起飞或原地停机。
    landed_on_ugv_id: str | None = None  # 当前停靠车辆；随车辆移动，不是固定编组。
    search_task_count: int = 0  # 当前仿真中已完成的搜索任务数，用于滚动负载均衡。


@dataclass
class UGVState:
    """功能：保存地面车辆随仿真更新的状态。
    参数：编号、当前道路节点和可用时刻。
    返回：可变地面车辆状态对象。
    调用位置：汇合调度和道路执行器。
    """

    ugv_id: str  # UGV 唯一编号
    node_id: str  # UGV 当前所在道路节点编号
    available_time_min: float = 0.0  # UGV 及其充电接口再次可用的绝对时刻，单位 min
    route_history: list[str] = field(default_factory=list)  # UGV 实际经过的道路节点序列
    node_arrival_time_min: float = 0.0  # UGV 实际到达当前节点的时刻，不含后续充电占用


@dataclass(frozen=True)
class EnergyEstimate:
    """功能：描述一段任务的随机能耗估计。
    参数：均值、标准差和置信上界单位均为 Wh。
    返回：不可变能量评估对象。
    调用位置：高置信路径评估和安全约束。
    """

    mean_wh: float  # 任务能耗均值，单位 Wh
    std_wh: float  # 任务能耗标准差，单位 Wh
    upper_wh: float  # 给定置信度下的任务能耗上界，单位 Wh


@dataclass(frozen=True)
class UAVTaskPlan:
    """功能：保存单架 UAV 的覆盖与汇合计划。
    参数：包含搜索单元、两段航迹、能量和到达时刻。
    返回：不可变任务计划对象。
    调用位置：调度执行层。
    """

    uav_id: str  # 执行计划的 UAV 编号
    cell: SearchCell  # 分配的区域覆盖或检查点任务
    inspection_path: tuple[Point, ...]  # 任务内部扫掠或检查航迹
    outbound_path: tuple[Point, ...]  # UAV 当前位置到检测航迹首点的路径
    rendezvous_path: tuple[Point, ...]  # 检测航迹末点到汇合节点的路径
    rendezvous_node: str  # 搜索任务备用回收节点，或实际车辆回收节点
    energy: EnergyEstimate  # 含回收等待悬停的安全预算，搜索时另预留备用回收航程
    arrival_time_min: float  # UAV 完成任务或补能转场的计划时刻，单位 min
    score: float  # 所属工作组候选方案的综合评价分数
    reposition_only: bool = False  # True 表示仅安全转场充电，不登记任务覆盖
    flight_plan: "FlightPlan | None" = None  # 从自检到降落的完整飞行阶段计划
    hover_wait_min: float = 0.0  # 实际回收计划在车辆到达前的预计悬停时间，单位 min
    charge_after_landing: bool = True  # 回收后是否补能；最终回收无需充电
    charge_target_wh: float = 0.0  # 算法选择的充电目标；零表示不充电。
    charge_minutes: float = 0.0  # 算法规划的充电时长，单位 min。


@dataclass(frozen=True)
class ChromosomeGene:
    """功能：表示统一调度染色体中的一个任务基因。
    参数：任务类型、UAV、UGV、顺序和执行动作。
    返回：不可变染色体基因。
    调用位置：贪心分配器和后续可替换优化器接口。
    """

    gene_id: str  # 基因唯一编号。
    task_id: str  # 关联的任务或充电动作编号。
    task_type: str  # 四类统一任务类型。
    uav_id: str  # 执行或参与该任务的 UAV。
    ugv_id: str | None  # 当前滚动轮次动态选择的服务 UGV。
    sequence: int  # 该 UAV 在染色体中的执行顺序。
    action: str  # execute、assist 或 rendezvous。
    target_edge: tuple[str, str] | None = None  # 断路排查时的目标道路边。
    target_node: str | None = None  # 回收、车辆行驶或充电的道路节点。
    stage: int = 0  # 构造批次标签，仅用于展示；执行按每个平台的sequence推进。
    start_time_min: float = 0.0
    end_time_min: float = 0.0
    charge_minutes: float = 0.0
    charge_target_wh: float = 0.0
    energy_mean_wh: float = 0.0  # 该动作能耗，不重复计算备用回收预算。
    energy_upper_wh: float = 0.0
    distance_km: float = 0.0
    confidence: float = 0.95
    forecast_margin_wh: float | None = None
    committed: bool = False  # 当前已启动、不可抢占的动作标记。


@dataclass(frozen=True)
class UnifiedChromosome:
    """功能：保存一轮多 UAV、多 UGV 统一任务编码。
    参数：genes 为按 UAV 和执行顺序排列的任务基因。
    返回：可序列化的统一染色体对象。
    调用位置：ThreeLayerScheduler 输出和算法替换接口。
    """

    genes: tuple[ChromosomeGene, ...]
    strategy: str = "greedy"
    unassigned_task_ids: tuple[str, ...] = ()  # 无可行计划的任务必须显式列出。

    def mark_committed(self, gene_ids: set[str]) -> "UnifiedChromosome":
        """功能：标记当前已启动且不可抢占的动作基因。
        参数：gene_ids 为已启动基因编号集合，同一任务的回收与充电不混淆。
        返回：带 committed 标记的新染色体，不修改原个体。
        调用位置：滚动规划输入构造。
        """
        from dataclasses import replace
        return replace(self, genes=tuple(replace(gene, committed=gene.gene_id in gene_ids) for gene in self.genes))

    def to_dict(self) -> dict[str, object]:
        """功能：把染色体转换为结果 JSON 可直接写入的字典。
        参数：无。
        返回：染色体字典。
        调用位置：仿真结果导出。
        """

        from dataclasses import asdict

        return {
            "strategy": self.strategy,
            "unassigned_task_ids": list(self.unassigned_task_ids),
            "genes": [asdict(gene) for gene in self.genes],
        }


@dataclass(frozen=True)
class FlightPlan:
    """功能：描述一次 UAV 任务从自检到降落的完整飞行阶段。
    参数：各阶段航迹和检查状态。
    返回：不可变飞行计划。
    调用位置：空域路径规划器、能耗评估和仿真执行器。
    """

    preflight_check_passed: bool
    motor_check_passed: bool
    takeoff_path: tuple[Point, ...]
    outbound_path: tuple[Point, ...]
    mission_path: tuple[Point, ...]
    return_path: tuple[Point, ...]
    landing_path: tuple[Point, ...]

    @property
    def full_path(self) -> tuple[Point, ...]:
        """功能：拼接飞行阶段的二维轨迹并去除相邻重复点。
        参数：无。
        返回：完整飞行轨迹。
        调用位置：能耗评估、道路排查和路径结果记录。
        """

        points: list[Point] = []
        for segment in (self.takeoff_path, self.outbound_path, self.mission_path, self.return_path, self.landing_path):
            for point in segment:
                if not points or point != points[-1]:
                    points.append(point)
        return tuple(points)


@dataclass(frozen=True)
class UGVGroupPlan:
    """功能：保存一辆 UGV 与其 UAV 组的共同汇合方案。
    参数：道路路径、汇合节点、任务列表和评价分数。
    返回：不可变分组计划对象。
    调用位置：三层调度器和仿真执行器。
    """

    ugv_id: str  # 当前工作组的 UGV 编号
    rendezvous_node: str  # 组内共同充电汇合节点
    road_path: tuple[str, ...]  # UGV 前往汇合节点的道路节点序列
    tasks: tuple[UAVTaskPlan, ...]  # 组内各 UAV 的安全任务计划
    ugv_arrival_time_min: float  # UGV 到达汇合节点的计划时刻，单位 min
    score: float  # 工作组候选方案综合评价分数
    chromosome: UnifiedChromosome | None = None  # 本轮统一任务编码。


@dataclass
class EvaluationRecord:
    """功能：记录评价网络中的候选汇合方案。
    参数：车辆、节点、可行性、代价和拒绝原因。
    返回：可变评价记录对象。
    调用位置：调度诊断与结果导出。
    """

    round_index: int  # 产生该候选的滚动规划轮次
    ugv_id: str  # 候选所属 UGV 工作组编号
    rendezvous_node: str  # 被评价的道路汇合节点
    feasible: bool  # 当前节点是否至少保留一个安全 UAV 任务
    score: float | None  # 可行候选综合代价；不可行时为 None
    max_energy_upper_wh: float | None  # 候选内最大任务能耗上界，单位 Wh
    min_energy_margin_wh: float | None  # 候选内最小剩余能量裕度，单位 Wh
    confidence: float  # 计算能耗上界时使用的置信度
    reason: str  # 候选可行说明或拒绝原因
