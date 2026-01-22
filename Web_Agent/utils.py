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
    history_list.append(new_value)
    if len(history_list) > buffer_size:
        history_list.pop(0)
    return history_list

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