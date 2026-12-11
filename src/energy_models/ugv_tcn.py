# _*_coding:UTF-8_*_
"""
开发者: NBT
开发时间: 2026-11-10
文件名: ugv_tcn.py
功能说明: 在1.1本地加载5.0车辆TCN并进行单步功率推理
版本号：2.0
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class CausalConv1d(nn.Module):
    """功能：实现只读取当前及历史信号的左填充卷积。
    参数：输入通道、输出通道、卷积核宽度和膨胀率。
    返回：因果卷积模块。
    调用位置：TCNBlock。
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(values, (self.padding, 0)))


class TCNBlock(nn.Module):
    """功能：构造5.0车辆TCN中的残差膨胀卷积块。
    参数：输入输出通道、核宽、膨胀率和Dropout。
    返回：残差卷积块。
    调用位置：VehicleTCN。
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.body = nn.Sequential(
            CausalConv1d(in_channels, out_channels, kernel_size, dilation), nn.ReLU(), nn.Dropout(dropout),
            CausalConv1d(out_channels, out_channels, kernel_size, dilation), nn.ReLU(), nn.Dropout(dropout),
        )
        self.skip = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.body(values) + self.skip(values))


class VehicleTCN(nn.Module):
    """功能：复现5.0车辆TCN权重对应的网络结构。
    参数：特征数、隐藏通道、卷积核宽和Dropout。
    返回：逐时间窗车辆功率模型。
    调用位置：车辆能耗适配器。
    """

    def __init__(self, feature_count: int, channels: int, kernel_size: int, dropout: float):
        super().__init__()
        self.blocks = nn.ModuleList()
        previous = feature_count
        for dilation in (1, 2, 4):
            self.blocks.append(TCNBlock(previous, channels, kernel_size, dilation, dropout))
            previous = channels
        self.head = nn.Conv1d(channels, 1, kernel_size=1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        signal = values.transpose(1, 2)
        for block in self.blocks:
            signal = block(signal)
        return self.head(signal)[:, :, -1].squeeze(1)
