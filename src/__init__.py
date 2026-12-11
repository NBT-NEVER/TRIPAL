# _*_coding:UTF-8_*_
"""
开发者: NBT
开发时间: 2026-08-18
文件名: __init__.py
功能说明: 暴露协同搜索与搜救仿真核心模块
版本号：1.0
"""

from .simulation import SearchRescueSimulation

# __all__ 限定从 src 包进行星号导入时公开的核心仿真入口。
__all__ = ["SearchRescueSimulation"]
