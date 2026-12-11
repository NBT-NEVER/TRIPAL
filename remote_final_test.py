# -*- coding: utf-8 -*-
"""开发者: NBT
开发时间: 2026-12-08
功能说明: 从 compare 已完成的城市测试归档刷新正式测试结果。
版本号：2.0
"""
from src.compare_results import export_completion_results


if __name__ == "__main__":
    summary = export_completion_results()
    print(f"已归档 {summary['completed_count']} 张地图，平均完工时间 {summary['mean_mission_completion_time_min']:.2f} min")
