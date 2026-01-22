# utils.py
import numpy as np
from config import *


def clip_value(value, min_val, max_val):
    """
    数值截断函数（替代Clip操作）
    :param value: 待截断值
    :param min_val: 最小值
    :param max_val: 最大值
    :return: 截断后的值
    """
    return max(min(value, max_val), min_val)


def init_result_matrices():
    """
    初始化仿真结果矩阵
    :return: Res_Spawners, Res_Hosts, Res_SexRatio
    """
    Res_Spawners = np.zeros((N_sim, T_max + 1))
    Res_Hosts = np.zeros((N_sim, T_max + 1))
    Res_SexRatio = np.zeros((N_sim, T_max + 1))
    return Res_Spawners, Res_Hosts, Res_SexRatio


def init_larvae_history(init_value=L_init, buffer_size=Buffer_Size):
    """
    初始化幼体历史缓冲区（预填充初始值防止索引越界）
    :param init_value: 初始幼体密度
    :param buffer_size: 缓冲区长度
    :return: 初始化后的历史缓冲区列表
    """
    return [init_value] * buffer_size


def update_larvae_history(history_list, new_value, buffer_size=Buffer_Size):
    """
    更新幼体历史缓冲区（保持固定长度）
    :param history_list: 原历史缓冲区
    :param new_value: 新的幼体密度值
    :param buffer_size: 缓冲区长度
    :return: 更新后的历史缓冲区
    """
    # 修复：避免修改原列表引用，创建新列表保证线程安全
    new_history = history_list.copy()
    new_history.append(new_value)
    if len(new_history) > buffer_size:
        new_history.pop(0)
    return new_history


def get_historical_larvae(history_list, t, tau_eff):
    """
    安全获取历史幼体密度（防止索引越界）
    :param history_list: 幼体历史缓冲区
    :param t: 当前时间步
    :param tau_eff: 有效时滞
    :return: L_past（历史幼体密度）
    """
    tau_round = round(tau_eff)
    idx = t - tau_round
    idx = clip_value(idx, 0, len(history_list) - 1)  # 边界保护
    return history_list[idx]


def get_config_params_text():
    """
    生成config.py中所有超参数的文本描述（用于可视化标注）
    :return: 格式化的超参数文本字符串
    """
    # 1. 基础生物参数
    param_text = []
    param_text.append("=== Biological Energy and Survival Parameters ===")

    # 处理可能为列表的参数
    Max_Survival_Parasite_display = Max_Survival_Parasite if isinstance(Max_Survival_Parasite,
                                                                        (list, tuple, np.ndarray)) else [
        Max_Survival_Parasite]
    Satiety_Threshold_display = Satiety_Threshold if isinstance(Satiety_Threshold, (list, tuple, np.ndarray)) else [
        Satiety_Threshold]

    param_text.append(f"Max_Survival_Parasite: {Max_Survival_Parasite_display}")
    param_text.append(f"Satiety_Threshold: {Satiety_Threshold_display}")
    param_text.append(f"Kill_Rate (mean/standard deviation): {Kill_Rate}/{sigma_kill_rate}")
    param_text.append(f"Refuge_Level: {Refuge_Level}")

    # 2. 宿主动力学参数
    param_text.append("\n=== Host Kinetics Parameters ===")
    param_text.append(f"r_host (mean/standard deviation): {r_host}/{sigma_r_host}")
    param_text.append(f"K_host: {K_host:.2e}")

    # 3. 生命周期与时滞参数
    param_text.append("\n=== Life Cycle and Time Lag Parameters ===")
    param_text.append(f"tau_base (mean/standard deviation): {tau_base}/{sigma_tau}")
    param_text.append(f"Fecundity (mean/standard deviation): {Fecundity}/{sigma_fecundity}")

    # 处理可能为列表的参数
    Theta_Allee_display = Theta_Allee if isinstance(Theta_Allee, (list, tuple, np.ndarray)) else [Theta_Allee]
    MetaRate_display = MetaRate if isinstance(MetaRate, (list, tuple, np.ndarray)) else [MetaRate]

    param_text.append(f"Theta_Allee: {Theta_Allee_display}")
    param_text.append(f"mu_larvae (mean/standard deviation): {mu_larvae}/{sigma_mu_larvae}")
    param_text.append(f"MetaRate: {MetaRate_display}")
    param_text.append(f"beta: {beta:.2e}")

    # 4. 性别决定参数
    param_text.append("\n=== Sex Determination Parameters ===")

    # 处理可能为列表的参数
    P_max_display = P_max if isinstance(P_max, (list, tuple, np.ndarray)) else [P_max]
    P_min_display = P_min if isinstance(P_min, (list, tuple, np.ndarray)) else [P_min]
    k_sex_display = k_sex if isinstance(k_sex, (list, tuple, np.ndarray)) else [k_sex]
    d_0_display = d_0 if isinstance(d_0, (list, tuple, np.ndarray)) else [d_0]

    param_text.append(f"P_max: {P_max_display}")
    param_text.append(f"P_min: {P_min_display}")
    param_text.append(f"k_sex: {k_sex_display}")
    param_text.append(f"d_0: {d_0_display}")

    # 5. 仿真控制参数
    param_text.append("\n=== Simulation Control Parameters ===")
    param_text.append(f"Background_Invasion: {Background_Invasion}")
    param_text.append(f"Buffer_Size: {Buffer_Size}")
    param_text.append(f"N_sim: {N_sim}")
    param_text.append(f"T_max: {T_max}")
    param_text.append(f"L_init: {L_init:.2e}")
    param_text.append(f"H0: {H0:.2e}")

    # 6. 参数边界
    param_text.append("\n=== Parameter Bounds ===")
    for p, (min_v, max_v) in PARAM_BOUNDS.items():
        param_text.append(f"{p}: [{min_v}, {max_v}]")

    return "\n".join(param_text)