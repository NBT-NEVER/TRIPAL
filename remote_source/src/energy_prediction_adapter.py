# _*_coding:UTF-8_*_
# 开发者: NBT
# 文件名: energy_prediction_adapter.py
# 开发时间: 2026-09-22
# 文件名: energy_prediction_adapter.py
# 功能说明: 调用Energy-prediction 4.1规划TCN并生成UAV能耗置信区间
# 版本号：2.0

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

from config import ENERGY_MODEL_ROOT, SimulationConfig
from .models import EnergyEstimate

_BASE_CACHE: dict[tuple, tuple[float, float]] = {}
_PATH_CACHE: dict[tuple, tuple[float, float]] = {}


def action_profile(points: tuple | list, duration_s: float, cruise_mps: float) -> tuple:
    """功能：生成规划与执行共用的逐秒航向、转角、速度和积分步长。
    参数：二维航迹、总秒数与巡航速度；附加动作时间采用零水平速度。
    返回：四个同长数组，尾秒按实际时长积分。
    调用位置：离线路径预测与仿真环境执行。
    """

    lengths = np.asarray([a.distance_to(b) for a, b in zip(points[:-1], points[1:])])
    distance = float(lengths.sum())
    flight_s = distance * 1000 / max(cruise_mps, 0.1)
    total = max(float(duration_s), flight_s, 0.0)
    if total <= 0:
        return (np.zeros(0),) * 4
    count = int(math.ceil(total))
    weights = np.minimum(1.0, np.maximum(0.0, total - np.arange(count)))
    if not len(lengths) or distance <= 0:
        return np.zeros(count), np.zeros(count), np.zeros(count), weights
    traveled = np.minimum((np.arange(count) + weights / 2) / max(flight_s, 1e-9), 1) * distance
    indices = np.minimum(np.searchsorted(np.cumsum(lengths), traveled, side="right"), len(lengths) - 1)
    headings = np.asarray([math.degrees(math.atan2(points[i+1].x - points[i].x, points[i+1].y - points[i].y)) % 360 for i in indices])
    turns = np.r_[0.0, (np.diff(headings) + 180) % 360 - 180]
    speeds = np.where(np.arange(count) < flight_s, cruise_mps, 0.0)
    return headings, turns, speeds, weights


class EnergyPredictionAdapter:
    """只读加载 Energy-prediction 4.1 的 TCN 和不确定性校准结果。"""

    def __init__(self, config: SimulationConfig) -> None:
        """功能：加载4.1模型、scaler和区间校准文件。
        参数：config为仿真配置。
        返回：无。
        调用位置：EnergyEstimator初始化。
        """

        self.config = config
        self.root = Path(config.energy_model_root or ENERGY_MODEL_ROOT)
        self._root_key = str(self.root.resolve())
        self.default_model_id = "uav1"
        self.model_dirs = {f"uav{index}": self.root / "uav" / f"uav{index}" for index in range(1, 5)}
        # 旧版目录仍作为默认模型的兼容副本；运行时只读取本项目 model 目录。
        if not self.model_dirs[self.default_model_id].exists():
            self.model_dirs[self.default_model_id] = self.root / "uav"
        self._bundles: dict[str, dict[str, object]] = {}
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("使用Energy-prediction 4.1需要安装PyTorch") from exc
        self.torch = torch
        torch.set_num_threads(config.energy_cpu_threads)
        requested_device = str(config.energy_model_device).lower()
        if requested_device == "auto":
            requested_device = "cuda" if torch.cuda.is_available() else "cpu"
        if requested_device.startswith("cuda") and not torch.cuda.is_available():
            requested_device = "cpu"
        self.device = torch.device(requested_device)
        model_path = Path(__file__).resolve().parent / "energy_models" / "uav_model_4_1.py"
        spec = importlib.util.spec_from_file_location("energy_prediction_41_model", model_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"无法加载4.1模型结构：{model_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.model_module = module
        default = self._load_bundle(self.default_model_id)
        self.checkpoint_path = default["checkpoint_path"]
        self.scaler_path = default["scaler_path"]
        self.uncertainty_path = default["uncertainty_path"]
        self.rls_calibration_path = default["rls_calibration_path"]
        self.scaler = default["scaler"]
        self.checkpoint = default["checkpoint"]
        self.feature_columns = default["feature_columns"]
        self.window_steps = default["window_steps"]
        self.model = default["model"]
        self.uncertainty = default["uncertainty"]
        self.rls_calibration = default["rls_calibration"]
        self.training_rows = int(self.uncertainty.get("calibration_rows", 0))
        self.source = str(self.root)
        self.model_version = "Energy-prediction/4.1-planning-TCN-local"
        # 外部历史 JSON 的说明字段可能受旧终端编码影响，结果接口使用本项目固定 UTF-8 描述。
        self.interval_method = "4.1条件残差方差合成与任务级共形校准"
        self.online_context: dict[str, list[np.ndarray]] = {}
        self.online_steps: dict[str, int] = {}
        self.rls_context: dict[str, object] = {}
        self._series_power_cache: dict[tuple, float] = {}
        self._stationary_power: dict[str, np.ndarray] = {}

    @staticmethod
    def _normalize_model_id(model_id: str | None) -> str:
        """功能：把场景中的 UAV 编号转换为本地模型目录编号。
        参数：model_id 为 UAV-1、uav1 等编号。
        返回：uav1 至 uav4 之一。
        调用位置：模型选择和逐秒推理。
        """

        text = str(model_id or "uav1").lower().replace("-", "")
        if text.startswith("uav") and text[3:].isdigit() and 1 <= int(text[3:]) <= 4:
            return f"uav{int(text[3:])}"
        return "uav1"

    def _load_bundle(self, model_id: str) -> dict[str, object]:
        """功能：加载一个本地 4.1 UAV 模型及其配套校准文件。
        参数：model_id 为本地模型目录编号。
        返回：包含网络、标准化参数和区间校准的模型包。
        调用位置：初始化和按机型选择时。
        """

        model_id = self._normalize_model_id(model_id)
        if model_id in self._bundles:
            return self._bundles[model_id]
        directory = self.model_dirs[model_id]
        paths = {
            "checkpoint_path": directory / "best_planning_tcn_4.1.pt",
            "scaler_path": directory / "planning_scaler_4.1.json",
            "uncertainty_path": directory / "uncertainty_model_4.1.json",
            "rls_calibration_path": directory / "rls_interval_calibration_4.1.json",
        }
        for path in paths.values():
            if not path.exists():
                raise FileNotFoundError(f"本地 Energy-prediction 4.1文件不存在：{path}")
        scaler = json.loads(paths["scaler_path"].read_text(encoding="utf-8"))
        checkpoint = self.torch.load(paths["checkpoint_path"], map_location="cpu", weights_only=False)
        feature_columns = list(scaler["feature_columns"])
        if feature_columns != list(checkpoint.get("feature_columns", [])):
            raise RuntimeError(f"{model_id}模型权重与scaler的输入特征顺序不一致")
        model = self.model_module.build_model(
            len(feature_columns), tuple(checkpoint["channels"]),
            int(checkpoint["kernel_size"]), float(checkpoint["dropout"]),
        )
        model.load_state_dict(checkpoint["state_dict"])
        model.to(self.device).eval()
        bundle = {
            **paths,
            "scaler": scaler,
            "checkpoint": checkpoint,
            "feature_columns": feature_columns,
            "window_steps": int(checkpoint["window_steps"]),
            "model": model,
            "uncertainty": json.loads(paths["uncertainty_path"].read_text(encoding="utf-8")),
            "rls_calibration": json.loads(paths["rls_calibration_path"].read_text(encoding="utf-8")),
        }
        self._bundles[model_id] = bundle
        return bundle

    def predict_power_w(self, speed_mps: float, acceleration_mps2: float, wind_speed_mps: float, wind_direction_deg: float, heading_deg: float, turn_rate_deg_s: float, payload_g: float, context_id: str = "flight", model_id: str | None = None) -> float:
        """功能：按单步因果窗口预测4.1无人机瞬时功率。
        参数：当前运动、风场、航向转弯和载荷特征。
        返回：TCN当前步预测功率，单位W。
        调用位置：仿真器逐秒生成动力能耗并回传机载观测。
        """

        bundle = self._load_bundle(model_id or self.default_model_id)
        model_key = self._normalize_model_id(model_id)
        dt = 0.2
        speed = max(float(speed_mps), 0.0)
        east_speed = speed * math.sin(math.radians(heading_deg))
        north_speed = speed * math.cos(math.radians(heading_deg))
        key = f"{model_key}:{context_id}"
        history = self.online_context.setdefault(key, [])
        start_time = self.online_steps.get(key, 0) * 1.0
        for substep in range(5):
            t = start_time + (substep + 1) * dt
            x = east_speed * t
            y = north_speed * t
            history.append(np.asarray([t, max(start_time + 1.0, 1.0), x, y, 20.0, float(wind_speed_mps), math.radians(float(wind_direction_deg)), float(payload_g), 1.0, x, y, 20.0, float(wind_speed_mps), math.radians(float(wind_direction_deg))], dtype=np.float32))
        self.online_steps[key] = self.online_steps.get(key, 0) + 1
        window_steps = int(bundle["window_steps"])
        history[:] = history[-window_steps:]
        features = np.asarray(history, dtype=np.float32)
        scaler = bundle["scaler"]
        means = np.asarray(scaler["x_mean"], dtype=np.float32)
        stds = np.maximum(np.asarray(scaler["x_std"], dtype=np.float32), 1e-6)
        # 逐秒在线推理也遵守 4.1 的训练域约束，防止任务持续时间和坐标外推导致功率被截成零。
        features = np.clip(features, means - 4.0 * stds, means + 4.0 * stds)
        window = (features - means) / stds
        if len(window) < window_steps:
            window = np.vstack([np.repeat(window[:1], window_steps - len(window), axis=0), window])
        with self.torch.no_grad():
            prediction = bundle["model"](self.torch.from_numpy(window[-window_steps:][None, ...]).to(self.device)).detach().cpu().numpy()[0]
        # 急转弯的额外机动功率项独立叠加，离线模型与仿真真值使用相同物理补偿。
        turn_penalty = 1.0 + float(self.config.uav_turn_energy_weight) * min(abs(float(turn_rate_deg_s)) / 90.0, 1.0)
        return max(0.0, float(prediction * scaler["y_std"] + scaler["y_mean"]) * turn_penalty * self.config.uav_energy_consumption_factor)

    def predict_power_series(self, headings: np.ndarray, turns: np.ndarray, wind_speeds: np.ndarray, wind_directions: np.ndarray, model_id: str, speed_mps: float | np.ndarray | None = None, *, _start_second: int = 0) -> np.ndarray:
        """功能：批量推理独立的逐秒因果窗口，不暴露环境观测。
        参数：同长环境数组、机型编号；speed_mps=0 表示原地悬停而非巡航。
        返回：每秒功率数组；每个窗口只包含该秒及此前输入。
        调用位置：仿真环境私有真值生成器及因果等价测试。
        """
        bundle = self._load_bundle(model_id)
        count = len(headings)
        if count == 0:
            return np.zeros(0)
        # 长覆盖段的规划候选可能达到数万秒；分块并保留一个因果窗口重叠区，
        # 避免一次性创建完整特征矩阵和三维滑动窗口导致峰值内存不足。
        if count > 1024:
            window_steps = int(bundle["window_steps"])
            overlap = max(1, int(np.ceil(window_steps / 5))) + 1
            outputs = []
            for start in range(0, count, 512):
                end = min(count, start + 512)
                context_start = max(0, start - overlap)
                speed_chunk = None if speed_mps is None else (
                    float(speed_mps) if np.ndim(speed_mps) == 0 else np.asarray(speed_mps)[context_start:end]
                )
                chunk = self.predict_power_series(
                    np.asarray(headings)[context_start:end],
                    np.asarray(turns)[context_start:end],
                    np.asarray(wind_speeds)[context_start:end],
                    np.asarray(wind_directions)[context_start:end],
                    model_id,
                    speed_chunk,
                    _start_second=_start_second + context_start,
                )
                outputs.append(chunk[start - context_start:end - context_start])
            return np.concatenate(outputs).astype(float, copy=False)
        # 当前块以绝对动作时刻生成特征；三角和位移计算后再转换为网络的 float32。
        second = np.repeat(np.arange(_start_second, _start_second + count, dtype=np.float64), 5)
        t = second + np.tile(np.arange(1, 6, dtype=np.float64) * 0.2, count)
        heading = np.deg2rad(np.repeat(np.asarray(headings, dtype=np.float64), 5))
        speed = self.config.uav_speed_kmh / 3.6 if speed_mps is None else speed_mps
        speeds = np.full(count, float(speed)) if np.ndim(speed) == 0 else np.asarray(speed)
        speed_series = np.repeat(np.asarray(speeds, dtype=np.float64), 5)
        x = (speed_series * np.sin(heading) * t).astype(np.float32)
        y = (speed_series * np.cos(heading) * t).astype(np.float32)
        ws = np.repeat(np.asarray(wind_speeds, dtype=np.float32), 5)
        wd = np.deg2rad(np.repeat(np.asarray(wind_directions, dtype=np.float64), 5)).astype(np.float32)
        z = np.full(len(t), 20.0, dtype=np.float32)
        payload = np.full(len(t), self.config.energy_payload_g, dtype=np.float32)
        ones = np.ones(len(t), dtype=np.float32)
        features = np.column_stack((t.astype(np.float32), (second + 1.0).astype(np.float32), x, y, z, ws, wd, payload, ones, x, y, z, ws, wd)).astype(np.float32, copy=False)
        scaler = bundle["scaler"]
        mean = np.asarray(scaler["x_mean"], dtype=np.float32)
        std = np.maximum(np.asarray(scaler["x_std"], dtype=np.float32), 1e-6)
        values = (np.clip(features, mean - 4 * std, mean + 4 * std) - mean) / std
        size = int(bundle["window_steps"])
        padded = np.concatenate([np.repeat(values[:1], size - 1, axis=0), values])
        windows = np.lib.stride_tricks.sliding_window_view(padded, size, axis=0).transpose(0, 2, 1)[4::5]
        # 精确复用相同因果窗口；只缓存网络输出，不缓存在线校正或环境未来。
        cache = self._series_power_cache
        model_key = self._normalize_model_id(model_id)
        # 按块构造键和连续网络输入，避免长悬停预测一次复制所有三维窗口。
        # 键包含完整因果窗口；限制缓存数量不会改变模型或预测口径。
        power = np.empty(count, dtype=float)
        with self.torch.inference_mode():
            for start in range(0, count, 64):
                chunk = windows[start:start + 64]
                keys = [(model_key, window.tobytes()) for window in chunk]
                missing = {}
                for index, key in enumerate(keys):
                    if key not in cache:
                        missing.setdefault(key, index)
                if missing:
                    batch = self.torch.from_numpy(chunk[list(missing.values())].copy()).to(self.device)
                    predicted = bundle["model"](batch).cpu().numpy().reshape(-1)
                    cache.update((key, float(value)) for key, value in zip(missing, predicted))
                power[start:start + len(chunk)] = [cache[key] for key in keys]
                if len(cache) > 4096:
                    for key in list(cache)[:len(cache) - 4096]:
                        del cache[key]
        power = power * scaler["y_std"] + scaler["y_mean"]
        penalty = 1 + self.config.uav_turn_energy_weight * np.minimum(np.abs(turns) / 90.0, 1.0)
        return np.maximum(power * penalty * self.config.uav_energy_consumption_factor, 0.0)

    def estimate_path(self, points: tuple | list, search_duration_min: float, model_id: str | None = None, *, online: bool = True) -> EnergyEstimate:
        """功能：按与执行器一致的动作序列积分 TCN，并使用当前已观测 RLS 校正。
        参数：完整航迹、附加时间与原机型编号。
        返回：Wh 均值、标准差和配置置信度上界；不读取未来风场。
        调用位置：所有首动作及未来任务的网络能耗预测。
        """

        model = self._normalize_model_id(model_id)
        distance = sum(a.distance_to(b) for a, b in zip(points[:-1], points[1:]))
        duration = distance / self.config.uav_speed_kmh * 3600 + search_duration_min * 60
        if duration <= 0:
            return EnergyEstimate(0, 0, 0)
        key = (self._root_key, model, str(self.device), tuple((p.x, p.y) for p in points), search_duration_min, self.config.uav_speed_kmh, self.config.energy_wind_speed_mps, self.config.energy_wind_direction_deg, self.config.energy_payload_g, self.config.uav_energy_consumption_factor, self.config.uav_turn_energy_weight, self.config.confidence)
        if key not in _PATH_CACHE:
            bundle = self._load_bundle(model)
            if distance == 0:
                # 静态风、零位移时，时间和秒计数裁剪饱和后，整个因果窗口保持不变。
                # 缓存真实网络前缀及首个稳定功率，任意悬停时长仍按原逐秒预测积分。
                if model not in self._stationary_power:
                    scaler = bundle["scaler"]
                    time_limit = max(float(scaler["x_mean"][i]) + 4 * max(float(scaler["x_std"][i]), 1e-6) for i in (0, 1))
                    size = max(1, math.ceil(time_limit) + math.ceil(int(bundle["window_steps"]) / 5) + 2)
                    self._stationary_power[model] = self.predict_power_series(np.zeros(size), np.zeros(size), np.full(size, self.config.energy_wind_speed_mps), np.full(size, self.config.energy_wind_direction_deg), model, 0.0)
                powers = self._stationary_power[model]
                whole = math.floor(duration)
                mean = float((powers[:whole].sum() + max(0, whole - len(powers)) * powers[-1] + (duration - whole) * powers[min(whole, len(powers) - 1)]) / 3600)
            else:
                headings, turns, speeds, weights = action_profile(points, duration, self.config.uav_speed_kmh / 3.6)
                powers = self.predict_power_series(headings, turns, np.full(len(headings), self.config.energy_wind_speed_mps), np.full(len(headings), self.config.energy_wind_direction_deg), model, speeds)
                mean = float(powers @ weights / 3600)
            features = self._feature_sequence(distance, search_duration_min, bundle)
            uncertainty = bundle["uncertainty"]
            names = list(uncertainty.get("condition_features", []))
            design = np.column_stack([features[:, bundle["feature_columns"].index(name)] for name in names])
            design = (design - np.asarray(uncertainty["feature_mean"])) / np.maximum(np.asarray(uncertainty["feature_std"]), 1e-8)
            log_sigma = np.column_stack([np.ones(len(design)), design]) @ np.asarray(uncertainty["log_abs_error_coefficients"])
            sigma = np.maximum(np.exp(np.clip(log_sigma, -20, 20)) * math.sqrt(math.pi / 2) * float(uncertainty["sigma_scale"]), float(uncertainty.get("sigma_floor_w", 1)))
            std = float(np.linalg.norm(sigma * duration / len(features) / 3600))
            multiplier = float(uncertainty.get("task_energy_radius_multiplier", 1)) * self._z(self.config.confidence) / max(self._z(float(uncertainty.get("confidence", .95))), 1e-9)
            radius = multiplier * std * self.config.uav_energy_consumption_factor
            _PATH_CACHE[key] = mean, radius
        mean, radius = _PATH_CACHE[key]
        rls = self.rls_context.get(f"{model}:persistent") if online else None
        if rls is not None and rls.update_count:
            corrected = rls.predict_total_energy(mean, duration / 5)
            lower, upper = rls.interval(mean, self.config.confidence, horizon_windows=duration / 5)
            radius = max(radius, upper - corrected)
            mean = corrected
        return EnergyEstimate(mean, radius / max(self._z(self.config.confidence), 1e-9), mean + radius)

    def forecast_online_window(self, context_id: str, baseline_energy_wh: float, model_id: str, fraction: float = 1.0) -> tuple[float, float, float]:
        """功能：在当前观测窗结算前给出RLS预测和区间。
        参数：上下文、已知任务前预测、机型及尾窗比例。
        返回：更新前的均值、下界和上界，单位Wh。
        调用位置：仿真逐窗执行层。
        """
        key = f"{self._normalize_model_id(model_id)}:{context_id}"
        if key not in self.rls_context:
            bundle = self._load_bundle(model_id)
            c = bundle["rls_calibration"]
            self.rls_context[key] = self.model_module.DynamicEnergyRLS(
                forgetting_factor=float(c.get("best_forgetting_factor", 0.96)),
                initial_covariance=float(c.get("best_initial_covariance", 1.0)),
                interval_scale=float(c.get("interval_scale", 1.0)),
                initial_residual_std_wh=float(c.get("initial_residual_std_wh", 0.0)),
                window_interval_scale=float(c.get("window_interval_scale", 1.0)))
        rls = self.rls_context[key]
        lower, upper = rls.interval(baseline_energy_wh, self.config.confidence, horizon_windows=fraction, scale=rls.window_interval_scale)
        return rls.predict_energy(baseline_energy_wh, fraction), lower, upper

    def forecast_remaining_energy(self, baseline_energy_wh: float, duration_s: float, model_id: str) -> EnergyEstimate:
        """功能：用最新已提交RLS状态预测当前动作剩余部分。
        参数：动作启动前网络基线的剩余Wh、剩余秒数与机型。
        返回：更新后的均值、标准差和95%配置上界，不读取未发生计量。
        调用位置：执行器每5秒提交观测后。
        """
        if duration_s <= 1e-8:
            return EnergyEstimate(0, 0, 0)
        key = f"{self._normalize_model_id(model_id)}:persistent"
        rls = self.rls_context.get(key)
        if rls is None:
            return EnergyEstimate(baseline_energy_wh, 0, baseline_energy_wh)
        mean = rls.predict_total_energy(baseline_energy_wh, duration_s / 5.0)
        _, upper = rls.interval(baseline_energy_wh, self.config.confidence, horizon_windows=duration_s / 5.0)
        radius = max(0.0, upper - mean)
        return EnergyEstimate(max(0.0, mean), radius / max(self._z(self.config.confidence), 1e-9), max(0.0, mean) + radius)

    def update_online_rls(self, context_id: str, baseline_energy_wh: float, actual_energy_wh: float, model_id: str | None = None) -> dict[str, object]:
        """功能：仅使用已结束采样窗的数据更新无人机端RLS状态。
        参数：context_id为航次编号，baseline_energy_wh为该窗先验预测，actual_energy_wh为仿真器已结算能耗。
        返回：更新后的校正参数及残差状态。
        调用位置：每个完整一秒飞行采样窗结束时。
        """

        model_key = self._normalize_model_id(model_id)
        bundle = self._load_bundle(model_key)
        calibration = bundle["rls_calibration"]
        rls_key = f"{model_key}:{context_id}"
        if rls_key not in self.rls_context:
            self.rls_context[rls_key] = self.model_module.DynamicEnergyRLS(
                forgetting_factor=float(calibration.get("best_forgetting_factor", 0.96)),
                initial_covariance=float(calibration.get("best_initial_covariance", 1.0)),
                interval_scale=float(calibration.get("interval_scale", 1.0)),
                initial_residual_std_wh=float(calibration.get("initial_residual_std_wh", 0.0)),
                window_interval_scale=float(calibration.get("window_interval_scale", 1.0)),
            )
        return self.rls_context[rls_key].update_window(float(baseline_energy_wh), float(actual_energy_wh))

    @staticmethod
    def _z(confidence: float) -> float:
        """功能：将置信度转换为单侧正态分位数。
        参数：confidence为目标置信度。
        返回：标准正态分位数。
        调用位置：estimate。
        """

        return max(0.0, float(NormalDist().inv_cdf(float(confidence))))

    def _feature_sequence(self, distance_km: float, search_duration_min: float, bundle: dict[str, object]) -> np.ndarray:
        """功能：把仿真航程转换为4.1的十维任务前序列。
        参数：distance_km为完整航程，search_duration_min为检查点延迟。
        返回：未标准化的时间步乘十维特征数组。
        调用位置：estimate。
        """

        speed_mps = max(float(self.config.uav_speed_kmh) / 3.6, 0.1)
        flight_seconds = max(float(distance_km) / speed_mps * 1000.0, 0.2)
        total_seconds = max(flight_seconds + max(float(search_duration_min), 0.0) * 60.0, 0.2)
        count = min(max(1, int(math.ceil(total_seconds / 0.2))), 1200)
        time_s = np.linspace(0.0, max(total_seconds - 0.2, 0.0), count, dtype=np.float32)
        duration_s = np.full(count, total_seconds, dtype=np.float32)
        flight_count = max(1, int(round(count * flight_seconds / total_seconds)))
        progress = np.minimum(np.arange(count, dtype=np.float32) / max(flight_count - 1, 1), 1.0)
        east = progress * float(distance_km) * 1000.0
        zeros = np.zeros(count, dtype=np.float32)
        up = np.full(count, 20.0, dtype=np.float32)
        direction = math.radians(float(self.config.energy_wind_direction_deg))
        scaler = bundle["scaler"]
        feature_columns = bundle["feature_columns"]
        wind_east = np.full(count, float(self.config.energy_wind_speed_mps) * math.sin(direction), dtype=np.float32)
        wind_north = np.full(count, float(self.config.energy_wind_speed_mps) * math.cos(direction), dtype=np.float32)
        values = {
            "time_s": time_s, "task_duration_s": duration_s,
            "position_x_m": east, "position_y_m": zeros, "position_z_m": up,
            "wind_speed": np.full(count, float(self.config.energy_wind_speed_mps), dtype=np.float32),
            "wind_angle": np.full(count, direction, dtype=np.float32),
            "payload_g": np.full(count, float(self.config.energy_payload_g), dtype=np.float32),
            "planned": np.ones(count, dtype=np.float32),
            "position_x_m_sma": east, "position_y_m_sma": zeros, "position_z_m_sma": up,
            "wind_speed_sma": np.full(count, float(self.config.energy_wind_speed_mps), dtype=np.float32),
            "wind_angle_sma": np.full(count, direction, dtype=np.float32),
        }
        features = np.column_stack([values[name] for name in feature_columns]).astype(np.float32)
        # 地图坐标和任务时长可能超出4.1训练域；按训练均值±4σ截断，避免神经网络外推产生非物理功率。
        mean = np.asarray(scaler["x_mean"], dtype=np.float32)
        std = np.asarray(scaler["x_std"], dtype=np.float32)
        return np.clip(features, mean - 4.0 * std, mean + 4.0 * std)

    def _predict_power(self, features: np.ndarray, bundle: dict[str, object]) -> np.ndarray:
        """功能：按4.1时间窗规则预测逐0.2秒动力功率。
        参数：features为未标准化的十维特征。
        返回：非负功率数组，单位W。
        调用位置：estimate。
        """

        scaler = bundle["scaler"]
        mean = np.asarray(scaler["x_mean"], dtype=np.float32)
        std = np.maximum(np.asarray(scaler["x_std"], dtype=np.float32), 1e-6)
        window_steps = int(bundle["window_steps"])
        values = (features - mean) / std
        padded = np.concatenate([np.repeat(values[:1], window_steps - 1, axis=0), values])
        windows = np.lib.stride_tricks.sliding_window_view(padded, window_steps, axis=0).transpose(0, 2, 1)
        # 训练域裁剪后，相邻长时窗口可能完全相同；独立网络输出可精确复用。
        changed = np.r_[True, np.any(windows[1:] != windows[:-1], axis=(1, 2))]
        inverse = np.cumsum(changed) - 1
        batch = self.torch.from_numpy(windows[changed].copy()).to(self.device)
        with self.torch.no_grad():
            prediction = bundle["model"](batch).detach().cpu().numpy()[inverse]
        return np.maximum(prediction * float(scaler["y_std"]) + float(scaler["y_mean"]), 0.0)

    def estimate(self, distance_km: float, search_duration_min: float, model_id: str | None = None) -> EnergyEstimate:
        """功能：生成4.1 TCN能耗均值、标准差和目标置信上界。
        参数：distance_km为完整航程，search_duration_min为检查点延迟。
        返回：EnergyEstimate，单位Wh。
        调用位置：EnergyEstimator.estimate。
        """

        model_key = self._normalize_model_id(model_id)
        bundle = self._load_bundle(model_key)
        distance_key = round(float(distance_km), 2)
        delay_key = round(float(search_duration_min), 2)
        base_key = (self._root_key, model_key, str(self.device), self.config.uav_speed_kmh, self.config.energy_wind_speed_mps, self.config.energy_wind_direction_deg, self.config.energy_payload_g, distance_key, delay_key)
        if base_key in _BASE_CACHE:
            mean_wh, base_std = _BASE_CACHE[base_key]
        else:
            features = self._feature_sequence(distance_key, delay_key, bundle)
            total_seconds = max(distance_key / max(float(self.config.uav_speed_kmh) / 3.6, 0.1) * 1000.0 + delay_key * 60.0, 0.2)
            power = self._predict_power(features, bundle)
            dt_h = total_seconds / max(len(features), 1) / 3600.0
            mean_wh = max(0.0, float(np.sum(power) * dt_h))
            uncertainty = bundle["uncertainty"]
            names = list(uncertainty.get("condition_features", []))
            index = {name: bundle["feature_columns"].index(name) for name in names}
            design = np.column_stack([features[:, index[name]] for name in names])
            design = (design - np.asarray(uncertainty["feature_mean"], dtype=float)) / np.maximum(np.asarray(uncertainty["feature_std"], dtype=float), 1e-8)
            coefficients = np.asarray(uncertainty["log_abs_error_coefficients"], dtype=float)
            matrix = np.column_stack([np.ones(len(design)), design])
            sigma_power = np.exp(np.clip(matrix @ coefficients, -20.0, 20.0)) * math.sqrt(math.pi / 2.0) * float(uncertainty["sigma_scale"])
            sigma_power = np.maximum(sigma_power, float(uncertainty.get("sigma_floor_w", 1.0)))
            sigma_energy = sigma_power * (total_seconds / max(len(features), 1) / 3600.0)
            base_std = max(float(np.sqrt(np.sum(sigma_energy ** 2))), 1e-6)
            _BASE_CACHE[base_key] = (mean_wh, base_std)
        uncertainty = bundle["uncertainty"]
        calibrated_confidence = float(uncertainty.get("confidence", 0.95))
        multiplier = float(uncertainty.get("task_energy_radius_multiplier", 1.0)) * self._z(self.config.confidence) / max(self._z(calibrated_confidence), 1e-9)
        stress = float(self.config.uav_energy_consumption_factor)
        estimate = EnergyEstimate(mean_wh * stress, base_std * stress, max(mean_wh, mean_wh + multiplier * base_std) * stress)
        return estimate

    def sample(self, estimate: EnergyEstimate, rng: np.random.Generator) -> float:
        """功能：按4.1预测标准差抽样一次实际任务能耗。
        参数：estimate为预测结果，rng为随机数生成器。
        返回：非负实际能耗，单位Wh。
        调用位置：仿真执行层。
        """

        return max(0.0, float(rng.normal(estimate.mean_wh, estimate.std_wh)))
