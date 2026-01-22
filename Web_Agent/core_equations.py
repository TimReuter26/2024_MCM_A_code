# core_equations.py
import numpy as np
from config import *


def clip(value, min_val, max_val):
    """数值截断函数（替代Clip操作）"""
    return max(min(value, max_val), min_val)


def host_potential_growth(H_t):
    """
    Step A: 宿主Logistic潜在增长（被捕食前）
    公式: H_pot = H_t + r_host * H_t * (1 - H_t/K_host)
    """
    H_pot = H_t + r_host * H_t * (1 - H_t / K_host)
    return H_pot


def delayed_recruitment(t, tau_base, sigma_tau, Larvae_History):
    """
    Step B: 寄生招募与随机时滞计算
    返回: tau_eff（有效时滞）、L_past（历史幼体密度）、J_t（入湖寄生者数量）
    """
    # 1. 计算随机时滞（截断在3-9之间）
    tau_eff = np.random.normal(tau_base, sigma_tau)
    tau_eff = clip(tau_eff, 3, 9)
    tau_round = round(tau_eff)

    # 2. 获取历史幼体密度（防止索引越界）
    idx = t - tau_round
    idx = clip(idx, 0, len(Larvae_History) - 1)  # 边界保护
    L_past = Larvae_History[idx]

    # 3. 计算入湖寄生者（Juveniles）
    J_t = L_past * (mu_larvae ** tau_eff) * MetaRate

    return tau_eff, L_past, J_t


def bioenergetic_game(J_t, H_pot):
    """
    Step C: 生物能量博弈（捕食、存活率、宿主更新）
    返回: H_t_plus_1（下一时间步宿主数量）、Surv_para（寄生期存活率）、Spawners_t（产卵者数量）
    """
    # 1. 计算总捕食需求
    Demand = J_t * Kill_Rate

    # 2. 实际捕食量（不超过宿主潜在数量）
    Eaten = min(H_pot, Demand)

    # 3. 更新宿主数量（不低于避难水平）
    H_t_plus_1 = max(H_pot - Eaten, Refuge_Level)

    # 4. 计算饱腹率（加小常数防止除零）
    Ratio = Eaten / (Demand + 1e-6)

    # 5. 计算寄生期存活率（线性截断）
    Surv_para = Max_Survival_Parasite * min(1.0, Ratio / Satiety_Threshold)

    # 6. 计算产卵者数量
    Spawners_t = J_t * Surv_para

    return H_t_plus_1, Surv_para, Spawners_t


def sex_determination_and_spawning(Spawners_t, L_past):
    """
    Step D: 性别决定与产卵计算（强制死亡逻辑在外部循环实现）
    返回: r_male（雄性比例）、Eggs（总产卵量）
    """
    # 1. 计算雄性比例（S型函数）
    r_male = P_min + (P_max - P_min) / (1 + np.exp(-k_sex * (L_past - d_0)))
    r_male = clip(r_male, P_min, P_max)  # 确保在上下限内

    # 2. 划分雌雄
    Males = Spawners_t * r_male
    Females = Spawners_t * (1 - r_male)

    # 3. Allee效应修正
    phi = Males / (Males + Theta_Allee)

    # 4. 总产卵量
    Eggs = Females * Fecundity * phi

    return r_male, Eggs


def larval_update(Eggs):
    """
    Step E: 幼体更新（含背景入侵保险丝）
    公式: L_next = Eggs/(1 + beta*Eggs) + Background_Invasion
    """
    L_next = Eggs / (1 + beta * Eggs) + Background_Invasion
    return L_next