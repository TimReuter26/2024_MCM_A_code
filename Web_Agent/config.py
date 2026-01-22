# config.py
import numpy as np

# ===================== 1. 生物能量与存活参数 =====================
Max_Survival_Parasite = [0.85, 0.9, 0.95]    # 原0.9，±0.05波动
Satiety_Threshold = [0.6, 0.7, 0.8]        # 原0.8，±0.05波动
k_steepness = 20.0               # Sigmoid函数陡峭程度
Kill_Rate = 6.2                              # 原0.15，±0.02波动
sigma_kill_rate = 1.5                        # 原0.02，±0.005波动
Refuge_Level = 500             # 原0.0，小幅波动

# ===================== 2. 宿主动力学参数 =====================
r_host = 0.30                                # 原1.0，±0.1波动
sigma_r_host = 0.03                          # 原0.1，±0.02波动
K_host = 1000000.0      # 原1e6，±1e5波动

# ===================== 3. 生命周期与时滞参数 =====================
tau_base = 5.0                               # 原6.0，±0.5波动
sigma_tau = 1.2                              # 原0.8，±0.1波动
Fecundity = 236000                           # 原6e4，±5e3波动
sigma_fecundity = 35000                      # 原5e3，±500波动
Theta_Allee = [50, 200, 500]                 # 原100，±10波动
mu_larvae = 0.70                             # 原0.9，±0.05波动
sigma_mu_larvae = 0.05                       # 原0.05，±0.005波动
MetaRate = [0.08, 0.1, 0.12]                 # 原0.1，±0.02波动
beta = 8e-6                    # 原1e-6，±2e-7波动

# ===================== 4. 性别决定参数 =====================
P_max = 0.78                  # 原0.78，±0.03波动
P_min = 0.56                   # 原0.56，±0.03波动
k_sex = [1e-5, 5e-5, 1e-4]                   # 原2e-7，±0.2e-7波动
d_0 = [2e5, 4e5, 8e5]                        # 原5e4，±0.5e4波动

# ===================== 5. 仿真控制参数 =====================
Background_Invasion = 5.0     # 原10，±2波动
Buffer_Size = 20                   # 原20，±2波动
N_sim = 100                                  # 蒙特卡洛次数（固定，不遍历）
T_max = 300                                  # 最大时间步（固定，不遍历）
L_init = 50000                     # [45000.0, 50000.0, 55000.0]         # 原5e4，±5e3波动
H0 = 9e5              # 原5e5，±5e4波动

# 超参数列表（用于遍历，仅包含需要遍历的参数）

HYPER_PARAMS = {
    "Max_Survival_Parasite": Max_Survival_Parasite,
    "Satiety_Threshold": Satiety_Threshold,
    "k_steepness": [k_steepness],               # 改为列表
    "Kill_Rate": [Kill_Rate],
    "sigma_kill_rate": [sigma_kill_rate],
    "Refuge_Level": [Refuge_Level],
    "r_host": [r_host],
    "sigma_r_host": [sigma_r_host],
    "K_host": [K_host],
    "tau_base": [tau_base],
    "sigma_tau": [sigma_tau],
    "Fecundity": [Fecundity],
    "sigma_fecundity": [sigma_fecundity],
    "Theta_Allee": Theta_Allee,
    "mu_larvae": [mu_larvae],
    "sigma_mu_larvae": [sigma_mu_larvae],
    "MetaRate": MetaRate,
    "beta": [beta],
    "P_max": [P_max],
    "P_min": [P_min],
    "k_sex": k_sex,
    "d_0": d_0,
    "Background_Invasion": [Background_Invasion],
    "Buffer_Size": [Buffer_Size],             # 改为列表
    "L_init": [L_init],                       # 改为列表
    "H0": [H0]                                # 改为列表
}

# 正态拟合边界（不变）
PARAM_BOUNDS = {
    "Kill_Rate": (0.05, 0.3),
    "r_host": (0.5, 2.0),
    "Fecundity": (40000.0, 80000.0),
    "mu_larvae": (0.7, 0.98)
}

# 有标准差的参数映射表（改为列表）
SIGMA_PARAMS = {
    "Kill_Rate": sigma_kill_rate,
    "r_host": sigma_r_host,
    "tau_base": sigma_tau,
    "Fecundity": sigma_fecundity,
    "mu_larvae": sigma_mu_larvae
}