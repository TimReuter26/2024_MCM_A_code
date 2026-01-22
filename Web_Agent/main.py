# main.py
import numpy as np
from simulation_engine import SimulationEngine
from visualization import plot_phase_plane, plot_time_series
from config import *


def print_simulation_summary(Res_Hosts, Res_Spawners, Res_SexRatio):
    """打印仿真结果核心统计信息"""
    print("\n==================== 仿真结果统计 ====================")
    print(f"平均宿主数量: {np.mean(Res_Hosts):.2f} (±{np.std(Res_Hosts):.2f})")
    print(f"平均产卵者数量: {np.mean(Res_Spawners):.2f} (±{np.std(Res_Spawners):.2f})")
    print(f"平均雄性比例: {np.mean(Res_SexRatio):.2f} (±{np.std(Res_SexRatio):.2f})")
    print(f"宿主数量最大值: {np.max(Res_Hosts):.2f}，最小值: {np.min(Res_Hosts):.2f}")
    print(f"产卵者数量最大值: {np.max(Res_Spawners):.2f}，最小值: {np.min(Res_Spawners):.2f}")
    print("======================================================\n")


if __name__ == "__main__":
    # 1. 初始化并运行仿真引擎
    engine = SimulationEngine()
    res_spawners, res_hosts, res_sexratio = engine.run_monte_carlo_simulation()

    # 2. 打印核心统计信息
    print_simulation_summary(res_hosts, res_spawners, res_sexratio)

    # 3. 绘制可视化图表
    print("绘制相平面轨迹图...")
    plot_phase_plane(res_hosts, res_spawners)

    print("绘制时序图...")
    plot_time_series(res_hosts, res_spawners, res_sexratio)

    print("所有仿真流程执行完毕！")