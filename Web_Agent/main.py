# main.py
import numpy as np
import os
import itertools
from datetime import datetime

from matplotlib import pyplot as plt

from simulation_engine import SimulationEngine
from visualization import plot_phase_plane, plot_time_series
from config import HYPER_PARAMS, PARAM_BOUNDS, N_sim, T_max, SIGMA_PARAMS

# ===================== 初始化文件夹 =====================
# 主图片文件夹
MAIN_PLOT_DIR = "simulation_plots_all_runs"
# 结果TXT文件
RESULT_TXT_PATH = f"simulation_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

# 创建文件夹
os.makedirs(MAIN_PLOT_DIR, exist_ok=True)


# ===================== 工具函数 =====================
def get_current_param_str(param_dict):
    """生成超参数取值的字符串（用于TXT注释）"""
    param_lines = []
    for key, val in sorted(param_dict.items()):
        param_lines.append(f"  {key} = {val}")
    return "\n".join(param_lines)


def print_simulation_summary(Res_Hosts, Res_Spawners, Res_SexRatio):
    """打印/返回单组仿真结果核心统计信息"""
    summary = {
        "avg_hosts": np.mean(Res_Hosts),
        "std_hosts": np.std(Res_Hosts),
        "max_hosts": np.max(Res_Hosts),
        "min_hosts": np.min(Res_Hosts),
        "avg_spawners": np.mean(Res_Spawners),
        "std_spawners": np.std(Res_Spawners),
        "max_spawners": np.max(Res_Spawners),
        "min_spawners": np.min(Res_Spawners),
        "avg_sexratio": np.mean(Res_SexRatio),
        "std_sexratio": np.std(Res_SexRatio)
    }
    # 生成打印字符串
    summary_str = f"""
===== 单组超参数仿真结果汇总 =====
平均宿主数量: {summary['avg_hosts']:.2f} (±{summary['std_hosts']:.2f})
平均产卵者数量: {summary['avg_spawners']:.2f} (±{summary['std_spawners']:.2f})
平均雄性比例: {summary['avg_sexratio']:.2f} (±{summary['std_sexratio']:.2f})
宿主数量最大值: {summary['max_hosts']:.2f}，最小值: {summary['min_hosts']:.2f}
产卵者数量最大值: {summary['max_spawners']:.2f}，最小值: {summary['min_spawners']:.2f}
======================================================
"""
    return summary, summary_str


# ===================== 核心遍历逻辑 =====================
# main.py 中 提取param_values后添加修复逻辑
if __name__ == "__main__":
    # 1. 提取超参数名称和取值列表
    param_names = list(HYPER_PARAMS.keys())
    param_values = [HYPER_PARAMS[name] for name in param_names]

    # 新增：自动修复非可迭代的参数值（封装为列表）
    from collections.abc import Iterable

    fixed_param_values = []
    for val in param_values:
        # 排除字符串（字符串是可迭代但非参数列表），其他非可迭代值封装为列表
        if isinstance(val, Iterable) and not isinstance(val, str):
            fixed_param_values.append(val)
        else:
            fixed_param_values.append([val])
    param_values = fixed_param_values  # 替换为修复后的列表

    # 2. 生成笛卡尔积（此时所有元素都是可迭代的）
    all_param_combinations = itertools.product(*param_values)
    total_combinations = np.prod([len(v) for v in param_values])
    print(f"总仿真组合数: {total_combinations}（注意：数量极大，建议先测试少量参数！）")

    # 3. 遍历每个组合
    with open(RESULT_TXT_PATH, "w", encoding="utf-8") as f:
        f.write(f"仿真结果汇总 - 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"总组合数: {total_combinations}\n\n")

        for run_idx, param_combination in enumerate(all_param_combinations):
            # 生成当前组合的参数字典
            current_params = dict(zip(param_names, param_combination))
            # 更新全局超参数（供SimulationEngine使用）
            for key, val in current_params.items():
                if key in HYPER_PARAMS:
                    HYPER_PARAMS[key] = val  # 覆盖为单个值
                if key in SIGMA_PARAMS:
                    SIGMA_PARAMS[key] = val  # 标准差参数同步更新

            print(f"\n===== 运行第 {run_idx + 1}/{total_combinations} 组仿真 =====")
            print(f"当前超参数:\n{get_current_param_str(current_params)}")

            # 写入TXT：当前组合信息
            f.write(f"\n==================== 第 {run_idx + 1} 组仿真 ====================\n")
            f.write(f"超参数取值:\n{get_current_param_str(current_params)}\n")

            # try:
            # 4. 初始化仿真引擎
            engine = SimulationEngine()

            # 5. 运行蒙特卡洛仿真
            spawners, hosts, sexratio = engine.run_monte_carlo_simulation()

            # 6. 计算/打印结果汇总
            summary, summary_str = print_simulation_summary(hosts, spawners, sexratio)
            print(summary_str)
            # 写入TXT：结果汇总
            f.write(f"仿真结果:\n{summary_str}\n")

            # 7. 保存图片（不显示）
            # 直接在大文件夹下保存图片，不再创建子文件夹
            # 使用有意义的文件名区分不同的仿真组合

            # 相平面图（关闭显示）
            phase_plane_path = os.path.join(MAIN_PLOT_DIR, f"phase_plane_run_{run_idx + 1:06d}.png")
            plot_phase_plane(hosts, spawners, save_path=phase_plane_path)
            plt.close()  # 关闭画布，释放内存

            # 时序图（关闭显示）
            time_series_path = os.path.join(MAIN_PLOT_DIR, f"time_series_run_{run_idx + 1:06d}.png")
            plot_time_series(hosts, spawners, sexratio, save_path=time_series_path)
            plt.close()  # 关闭画布，释放内存

            # 写入TXT：图片路径
            f.write(f"相平面图: {phase_plane_path}\n")
            f.write(f"时序图: {time_series_path}\n")
            print(f"图片已保存至: {MAIN_PLOT_DIR}")

            # except Exception as e:
            #    # 捕获异常，避免程序中断
            #    error_msg = f"第 {run_idx + 1} 组仿真出错: {str(e)}"
            #    print(error_msg)
            #    f.write(f"错误信息: {error_msg}\n")
            #    continue

    print(f"\n所有仿真完成！")
    print(f"结果已保存至: {os.path.abspath(RESULT_TXT_PATH)}")
    print(f"图片已保存至: {os.path.abspath(MAIN_PLOT_DIR)}")