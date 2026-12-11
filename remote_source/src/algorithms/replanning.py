# _*_coding:UTF-8_*_
"""
开发者: NBT
开发时间: 2026-11-18
文件名: replanning.py
功能说明: 仅按全局事件白名单与同一动作连续三窗能耗超限触发规划
版本号：2.0
"""

from __future__ import annotations

from config import SimulationConfig


class RiskResourceReplanner:
    """每窗更新观测，普通任务完成和道路中间顶点不触发求解。"""

    def __init__(self, config: SimulationConfig) -> None:
        """功能：建立每机每动作的连续超限计数和单次触发锁。
        参数：config 为当前仿真配置。
        返回：无。
        调用位置：事件执行器启动。
        """
        self.config = config
        self.exceed_streak: dict[str, int] = {}
        self.triggered: set[str] = set()
        self.current_action: dict[str, str] = {}

    def energy_reason(self, actor: str, remaining_upper_wh: float, reserve_margin_wh: float, baseline_remaining_wh: float, action_id: str | None = None, exceeds_limit: bool = False) -> str | None:
        """功能：同一动作连续三窗预测最终耗能超限时触发一次。
        参数：主体、Wh诊断值、动作编号和是否超出启动时预算。
        返回：触发原因或None；正常窗及动作切换重置连续计数。
        调用位置：每个已结算RLS窗口重新预测之后。
        """
        if not actor.startswith("UAV"):
            return None
        key = f"{actor}:{action_id or 'active'}"
        previous = self.current_action.get(actor)
        if previous != key:
            self.exceed_streak.pop(previous, None)
            self.triggered.discard(previous)
            self.current_action[actor] = key
        self.exceed_streak[key] = self.exceed_streak.get(key, 0) + 1 if exceeds_limit else 0
        if self.exceed_streak[key] >= 3 and key not in self.triggered:
            self.triggered.add(key)
            return "uav_rls_three_consecutive_exceed"
        return None

    def resource_reason(self, event: str, *, charging_service_point: bool = False, charging_started: bool = False) -> str | None:
        """功能：只接受新断路、完整服务点到达和开始充电事件。
        参数：已提交的事件名、服务点到达标记和开始充电标记。
        返回：触发原因或None。
        调用位置：执行器提交公共事件之后。
        """
        if event in {"obstacle_discovered", "obstacle_shared"}:
            return "road_knowledge_changed"
        if charging_started:
            return "charging_started"
        if charging_service_point:
            return "charging_service_point_arrival"
        return None
