# _*_coding:UTF-8_*_
"""
开发者: NBT
开发时间: 2026-11-10
文件名: energy_prediction_vehicle_adapter.py
功能说明: 使用本地5.0车辆TCN预测道路行驶逐秒功率与能耗
版本号：2.0
"""

from __future__ import annotations

import json
import math
from copy import deepcopy
from statistics import NormalDist
from pathlib import Path

import numpy as np

from config import ENERGY_MODEL_ROOT
from .energy_models.ugv_tcn import VehicleTCN
from .models import EnergyEstimate


class _VehicleRLS:
    """功能：保存单辆 UGV 的五秒窗口在线比例和偏置校正状态。"""

    def __init__(self) -> None:
        self.theta = np.asarray([0.0, 1.0], dtype=float)
        self.covariance = np.diag([0.01**2, 1.0])
        self.residual_var = 1.0
        self.residual_ema = 0.0
        self.update_count = 0

    def predict_wh(self, baseline_wh: float, windows: float = 1.0) -> float:
        """功能：按当前 RLS 状态修正本秒基线能耗。
        参数：baseline_wh 为 5.0 TCN 基线能耗。
        返回：在线校正后的能耗，单位 Wh。
        调用位置：predict_second。
        """

        return max(0.0, float(self.theta @ np.asarray([windows, baseline_wh])))

    def update(self, baseline_wh: float, actual_wh: float) -> dict[str, object]:
        """功能：使用已结算的五秒或动作尾窗能耗更新 RLS。
        参数：baseline_wh 为已发生窗口的离线预测能耗，actual_wh 为该窗口仿真计量能耗。
        返回：可写入事件的校正状态。
        调用位置：VehicleEnergyPredictor.update_online_rls。
        """

        # 在线长序列中偶发的异常观测不能污染协方差矩阵；RLS 状态始终保持
        # 有限、对称且有界，避免后续结果无法写入严格 JSON。
        baseline_wh = float(baseline_wh) if math.isfinite(float(baseline_wh)) else 0.0
        actual_wh = float(actual_wh) if math.isfinite(float(actual_wh)) else max(0.0, baseline_wh)
        baseline_wh = float(np.clip(baseline_wh, -1e6, 1e6))
        actual_wh = float(np.clip(actual_wh, -1e6, 1e6))
        self.theta = np.nan_to_num(self.theta, nan=0.0, posinf=0.0, neginf=0.0)
        self.theta[1] = float(np.clip(self.theta[1], 0.25, 1.75))
        self.covariance = np.nan_to_num(self.covariance, nan=0.0, posinf=1e6, neginf=-1e6)
        self.covariance = np.clip((self.covariance + self.covariance.T) / 2.0, -1e6, 1e6)
        phi = np.asarray([1.0, baseline_wh], dtype=float)
        denominator = float(0.96 + phi @ self.covariance @ phi)
        if not math.isfinite(denominator) or denominator <= 1e-12:
            denominator = 1e-12
        gain = self.covariance @ phi / denominator
        gain = np.nan_to_num(gain, nan=0.0, posinf=0.0, neginf=0.0)
        residual = float(actual_wh) - float(phi @ self.theta)
        self.theta += gain * residual
        self.theta[0] = np.clip(self.theta[0], -max(abs(actual_wh), 1e-3), max(abs(actual_wh), 1e-3))
        self.theta[1] = np.clip(self.theta[1], 0.25, 1.75)
        self.covariance = (self.covariance - np.outer(gain, phi) @ self.covariance) / 0.96
        self.covariance = np.nan_to_num(self.covariance, nan=0.0, posinf=1e6, neginf=-1e6)
        self.covariance = np.clip((self.covariance + self.covariance.T) / 2.0, -1e6, 1e6)
        self.residual_var = 0.85 * self.residual_var + 0.15 * residual * residual
        self.residual_ema = 0.85 * self.residual_ema + 0.15 * residual
        self.update_count += 1
        return self.state()

    def state(self) -> dict[str, object]:
        """功能：导出车辆在线校正状态。
        参数：无。
        返回：RLS 参数、残差和更新次数。
        调用位置：车辆事件记录。
        """

        return {
            "theta_bias_wh": float(self.theta[0]),
            "theta_scale": float(self.theta[1]),
            "residual_std_wh": math.sqrt(max(self.residual_var, 0.0)),
            "residual_ema_wh": float(self.residual_ema),
            "update_count": self.update_count,
        }


class VehicleEnergyPredictor:
    """功能：加载本项目内的5.0车辆TCN和标准化参数。
    参数：无。
    返回：可对UGV道路运动逐秒推理的对象。
    调用位置：SearchRescueSimulation初始化及车辆移动执行。
    """

    def __init__(self, device: str = "cpu") -> None:
        """功能：校验并加载5.0车辆模型权重及区间校准。
        参数：device为推理设备。
        返回：无。
        调用位置：SearchRescueSimulation初始化。
        """

        import torch

        self.torch = torch
        self.root = ENERGY_MODEL_ROOT / "ugv"
        checkpoint = torch.load(self.root / "vehicle_tcn_5.0.pt", map_location="cpu", weights_only=False)
        self.scaler = json.loads((self.root / "scaler_5.0.json").read_text(encoding="utf-8"))
        self.calibration = json.loads((self.root / "power_interval_calibration_5.0.json").read_text(encoding="utf-8"))
        self.features = list(checkpoint["features"])
        if self.features != self.scaler.get("features"):
            raise RuntimeError("5.0车辆TCN与scaler特征顺序不一致")
        params = checkpoint["params"]
        self.models = []
        for state in checkpoint["state_dicts"]:
            model = VehicleTCN(len(self.features), int(params["channels"]), int(params["kernel_size"]), float(params["dropout"]))
            model.load_state_dict(state)
            model.to(device).eval()
            self.models.append(model)
        self.device = device
        self._power_cache: dict[bytes, float] = {}
        self.context: dict[str, list[np.ndarray]] = {}
        self.rls_context: dict[str, _VehicleRLS] = {}
        self._route_cache: dict[tuple, EnergyEstimate] = {}

    def estimate_route(self, vehicle_id: str, road: object, route: tuple[str, ...], speed_kmh: float, confidence: float = 0.95) -> EnergyEstimate:
        """功能：使用同一车辆网络预测候选路线，不推进实车历史与 RLS。
        参数：车辆编号、道路图、路线、速度和单侧置信度。
        返回：共用网络与独立在线校正下的路线能耗区间。
        调用位置：算法离线及滚动多指标评价。
        """

        original_history = deepcopy(self.context.get(vehicle_id))
        original_rls = deepcopy(self.rls_context.get(vehicle_id))
        state_key = repr(original_rls.state()) if original_rls is not None else ""
        context_key = tuple(tuple(float(v) for v in row) for row in (original_history or []))
        profiles = tuple(tuple(sorted(road.edge_profile(a, b).items())) for a, b in zip(route[:-1], route[1:]))
        key = (vehicle_id, tuple(route), profiles, speed_kmh, confidence, state_key, context_key)
        if key in self._route_cache:
            return self._route_cache[key]
        mean = radius = 0.0
        calibrated = float(self.calibration.get("target_coverage", self.calibration.get("confidence", 0.95)))
        ratio = NormalDist().inv_cdf(confidence) / max(NormalDist().inv_cdf(calibrated), 1e-9)
        try:
            for first, last in zip(route[:-1], route[1:]):
                profile = road.edge_profile(first, last)
                seconds = road.edge_time_min(first, last, speed_kmh) * 60.0
                # 前五秒更新 SMA，之后恒定坡度道路边的网络输入不再改变。
                samples = [self.predict_second(vehicle_id, speed_kmh, 0.0, profile["slope_percent"]) for _ in range(min(5, max(1, math.ceil(seconds))))]
                for index, sample in enumerate(samples):
                    duration = min(1.0, max(0.0, seconds - index))
                    mean += sample["power_corrected_w"] * duration / 3600.0
                    radius += sample["power_interval_half_width_w"] * ratio * duration / 3600.0
                rest = max(0.0, seconds - len(samples))
                mean += samples[-1]["power_corrected_w"] * rest / 3600.0
                radius += samples[-1]["power_interval_half_width_w"] * ratio * rest / 3600.0
        finally:
            if original_history is None:
                self.context.pop(vehicle_id, None)
            else:
                self.context[vehicle_id] = original_history
            if original_rls is None:
                self.rls_context.pop(vehicle_id, None)
            else:
                self.rls_context[vehicle_id] = original_rls
        estimate = EnergyEstimate(mean, radius / max(NormalDist().inv_cdf(confidence), 1e-9), mean + radius)
        self._route_cache[key] = estimate
        return estimate

    def predict_second(self, vehicle_id: str, speed_kmh: float, acceleration_kmhps: float, grade_percent: float) -> dict[str, float]:
        """功能：用当前和历史道路运动状态预测车辆本秒功率。
        参数：vehicle_id为车辆编号，速度单位km/h，加速度单位km/h/s，坡度单位百分比。
        返回：TCN功率均值和5.0校准区间半宽，功率单位W。
        调用位置：车辆按秒通过道路边时。
        """

        speed = max(float(speed_kmh), 0.0)
        grade = float(np.clip(grade_percent, -30.0, 30.0))
        base = np.asarray([speed, acceleration_kmhps, grade], dtype=np.float32)
        previous = self.context.setdefault(vehicle_id, [])
        previous.append(base)
        previous[:] = previous[-5:]
        raw = np.asarray(previous, dtype=np.float32)
        padded = np.repeat(raw[:1], 5 - len(raw), axis=0) if len(raw) < 5 else np.empty((0, 3), dtype=np.float32)
        sma = np.vstack([padded, raw])
        row = np.asarray([*base, *sma.mean(axis=0), float(speed < 1.0)], dtype=np.float32)
        normalized = (row - np.asarray(self.scaler["mean"], dtype=np.float32)) / np.maximum(np.asarray(self.scaler["std"], dtype=np.float32), 1e-6)
        # 恒定道路工况产生相同网络输入，仅复用离线功率，RLS仍逐次计算。
        cache_key = normalized.tobytes()
        if cache_key not in self._power_cache:
            window = np.repeat(normalized[None, :], 10, axis=0)
            values = self.torch.from_numpy(window[None, ...]).to(self.device)
            with self.torch.no_grad():
                predictions = [float(model(values).cpu().numpy()[0] * self.scaler["target_std"] + self.scaler["target_mean"]) for model in self.models]
            self._power_cache[cache_key] = float(np.mean(predictions))
        mean = self._power_cache[cache_key]
        bins = self.calibration.get("conditional_intervals", [])
        edges = self.calibration.get("power_bins_abs_prediction_w", [])
        index = int(np.digitize(abs(mean), edges))
        half_width = float(bins[index]["half_width_w"]) if bins else float(self.calibration["quantile_w"])
        baseline_wh = max(0.0, mean) / 3600.0
        rls = self.rls_context.setdefault(vehicle_id, _VehicleRLS())
        corrected_wh = rls.predict_wh(baseline_wh, windows=1/5)
        return {
            "power_mean_w": max(0.0, mean),
            "power_corrected_w": corrected_wh * 3600.0,
            "power_interval_half_width_w": half_width,
            "online_lower_power_w": max(0.0, corrected_wh * 3600.0 - half_width),
            "online_upper_power_w": corrected_wh * 3600.0 + half_width,
        }

    def update_online_rls(self, vehicle_id: str, baseline_energy_wh: float, actual_energy_wh: float) -> dict[str, object]:
        """功能：在 UGV 每个已发生观测窗口结束后进行因果在线校正。
        参数：vehicle_id 为车辆编号，baseline_energy_wh 和 actual_energy_wh 为已结束窗口的能耗。
        返回：该车辆更新后的 RLS 状态和校准区间倍率。
        调用位置：SearchRescueSimulation._move_ugv。
        """

        state = self.rls_context.setdefault(vehicle_id, _VehicleRLS()).update(baseline_energy_wh, actual_energy_wh)
        state["calibration_source"] = "5.0 split-conformal local calibration"
        state["confidence"] = float(self.calibration.get("target_coverage", 0.9))
        return state

    def forecast_remaining_energy(self, vehicle_id: str, baseline_wh: float, seconds: float, confidence: float = .95) -> EnergyEstimate:
        """功能：按最新五秒RLS观测预测当前道路边的剩余能耗。
        参数：车辆、剩余网络基线Wh、秒数及置信度。
        返回：剩余能耗均值和校准上界，不读取未来计量。
        调用位置：车辆每个已结算观测窗后。
        """
        if seconds <= 1e-8:
            return EnergyEstimate(0, 0, 0)
        rls = self.rls_context.get(vehicle_id)
        mean = baseline_wh if rls is None else rls.predict_wh(baseline_wh, seconds/5)
        bins = self.calibration.get("conditional_intervals", [])
        width = max((float(item["half_width_w"]) for item in bins), default=float(self.calibration.get("quantile_w", 0)))
        calibrated = float(self.calibration.get("target_coverage", self.calibration.get("confidence", .95)))
        ratio = NormalDist().inv_cdf(confidence) / max(NormalDist().inv_cdf(calibrated), 1e-9)
        radius = width*ratio*seconds/3600
        return EnergyEstimate(mean, radius/max(NormalDist().inv_cdf(confidence), 1e-9), mean+radius)
