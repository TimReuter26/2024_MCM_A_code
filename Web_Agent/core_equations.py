# core_equations.py
import numpy as np
from scipy.stats import norm
from config import *
from utils import clip_value


def host_potential_growth(H_t):
    """
    Step A: 宿主Logistic潜在增长（被捕食前）
    公式: H_pot = H_t + r_host * H_t * (1 - H_t/K_host)
    """
    # 处理列表类型的参数
    r_host_val = r_host[0] if isinstance(r_host, list) else r_host
    sigma_r_host_val = sigma_r_host[0] if isinstance(sigma_r_host, list) else sigma_r_host
    K_host_val = K_host[0] if isinstance(K_host, list) else K_host

    # 对r_host做正态拟合：生成随机值+截断
    r_host_rand = np.random.normal(r_host_val, sigma_r_host_val)
    r_host_rand = clip_value(r_host_rand, *PARAM_BOUNDS["r_host"])

    H_pot = H_t + r_host_rand * H_t * (1 - H_t / K_host_val)
    return H_pot


def distribute_larvae_to_future(t, L_new, tau_base, sigma_tau, mu_larvae, maturity_registry):
    """
    将新出生的幼体分配到未来各年份成熟
    采用推送模式，保证物质守恒

    Args:
        t: 当前年份
        L_new: 新出生的幼体数量
        tau_base: 平均成熟时间
        sigma_tau: 成熟时间标准差
        mu_larvae: 幼体存活率
        maturity_registry: 成熟注册表 {year: quantity}
    """
    # 处理列表类型的参数
    tau_base_val = tau_base[0] if isinstance(tau_base, list) else tau_base
    sigma_tau_val = sigma_tau[0] if isinstance(sigma_tau, list) else sigma_tau
    mu_larvae_val = mu_larvae[0] if isinstance(mu_larvae, list) else mu_larvae

    # 定义成熟时间窗口 (3-9年)
    ages = np.arange(3, 10)  # 3,4,5,6,7,8,9

    # 计算每个年龄成熟的概率权重 (基于正态分布PDF)
    # 注意：我们计算的是连续分布，但分配到离散年份
    weights = norm.pdf(ages, loc=tau_base_val, scale=sigma_tau_val)

    # 归一化，确保物质守恒
    weights = weights / weights.sum()

    # 将幼体分配到未来的年份
    for i, age in enumerate(ages):
        future_year = t + age
        # 计算这批幼体在未来该年份存活并变态的数量
        # 存活率是随时间累积的：mu_larvae ** age
        potential_recruits = L_new * weights[i] * (mu_larvae_val ** age)

        # 存入注册表
        maturity_registry[future_year] = maturity_registry.get(future_year, 0) + potential_recruits

def get_recruited_juveniles(t, maturity_registry):
    """
    获取今年已经"预定"成熟的寄生者数量

    Args:
        t: 当前年份
        maturity_registry: 成熟注册表

    Returns:
        J_t: 今年成熟的寄生者数量
    """
    # 获取今年预定的成熟数量
    J_t = maturity_registry.get(t, 0)

    # 获取后清理旧数据（可选，节省内存）
    if t in maturity_registry:
        del maturity_registry[t]

    return J_t


def delayed_recruitment(t, tau_base, sigma_tau, Larvae_History, maturity_registry=None):
    """
    Step B: 寄生招募与随机时滞计算（重构为推送模式）

    Args:
        t: 当前时间步
        tau_base: 基础时滞
        sigma_tau: 时滞标准差
        Larvae_History: 幼体历史（仍用于性别决定）
        maturity_registry: 成熟注册表（新增参数）

    Returns:
        tau_eff: 有效时滞（用于性别决定）
        L_past: 历史幼体密度（用于性别决定）
        J_t: 入湖寄生者数量
    """
    # 处理列表类型的参数
    tau_base_val = tau_base[0] if isinstance(tau_base, list) else tau_base
    sigma_tau_val = sigma_tau[0] if isinstance(sigma_tau, list) else sigma_tau

    # 为了向后兼容，如果maturity_registry为空，创建一个
    if maturity_registry is None:
        maturity_registry = {}

    # 1. 获取今年成熟的寄生者数量
    J_t = get_recruited_juveniles(t, maturity_registry)

    # 2. 为了性别决定，仍然需要生成一个随机时滞和对应的历史幼体密度
    # 生成随机时滞（截断在3-9之间）
    tau_eff = np.random.normal(tau_base_val, sigma_tau_val)
    tau_eff = clip_value(tau_eff, 3, 9)
    tau_round = round(tau_eff)

    # 获取历史幼体密度（防止索引越界）
    idx = t - tau_round
    idx = clip_value(idx, 0, len(Larvae_History) - 1)  # 边界保护
    L_past = Larvae_History[idx]

    return tau_eff, L_past, J_t

def bioenergetic_game(J_t, H_pot):
    """
    Step C: 生物能量博弈（使用Sigmoid函数代替线性函数）
    返回: H_t_plus_1（下一时间步宿主数量）、Surv_para（寄生者存活率）、Spawners_t（产卵者数量）
    """
    # 处理列表类型的参数：如果参数是列表，取第一个值
    Max_Survival_Parasite_val = Max_Survival_Parasite[0] if isinstance(Max_Survival_Parasite,
                                                                       list) else Max_Survival_Parasite
    Satiety_Threshold_val = Satiety_Threshold[0] if isinstance(Satiety_Threshold, list) else Satiety_Threshold
    k_steepness_val = k_steepness[0] if isinstance(k_steepness, list) else k_steepness
    Kill_Rate_val = Kill_Rate[0] if isinstance(Kill_Rate, list) else Kill_Rate
    sigma_kill_rate_val = sigma_kill_rate[0] if isinstance(sigma_kill_rate, list) else sigma_kill_rate
    Refuge_Level_val = Refuge_Level[0] if isinstance(Refuge_Level, list) else Refuge_Level

    # 对Kill_Rate做正态拟合：生成随机值+截断
    kill_rate_rand = np.random.normal(Kill_Rate_val, sigma_kill_rate_val)
    kill_rate_rand = clip_value(kill_rate_rand, *PARAM_BOUNDS["Kill_Rate"])

    Demand = J_t * kill_rate_rand
    Eaten = min(H_pot, Demand)
    H_t_plus_1 = max(H_pot - Eaten, Refuge_Level_val)
    Ratio = Eaten / (Demand + 1e-6)  # 防止除零

    # 使用Sigmoid函数计算寄生者存活率（陡峭型）
    # 公式: Surv_para = Max_Survival_Parasite / (1 + exp(-k_steep * (Ratio - Satiety_Threshold)))
    # 当Ratio < Satiety_Threshold时，存活率急剧下降
    # 当Ratio > Satiety_Threshold时，存活率接近Max_Survival_Parasite

    # 避免数值溢出，使用稳定的计算方式
    if Ratio >= 1.0:
        # Ratio>=1时，确保存活率达到最大值
        Surv_para = Max_Survival_Parasite_val
    else:
        # 计算Sigmoid函数值
        exponent = -k_steepness_val * (Ratio - Satiety_Threshold_val)
        # 限制指数范围，避免数值溢出
        exponent = np.clip(exponent, -50, 50)
        Surv_para = Max_Survival_Parasite_val / (1.0 + np.exp(exponent))

    # 确保存活率在合理范围内
    Surv_para = np.clip(Surv_para, 0.0, Max_Survival_Parasite_val)

    Spawners_t = J_t * Surv_para
    return H_t_plus_1, Surv_para, Spawners_t


def sex_determination_and_spawning(Spawners_t, L_past):
    """
    Step D: 性别决定与产卵计算（强制死亡逻辑在外部循环实现）
    返回: r_male（雄性比例）、Eggs（总产卵量）
    """
    # 处理列表类型的参数：如果k_sex是列表，取第一个值
    # 注意：在超参数遍历中，k_sex会被替换为单个值
    k_sex_val = k_sex[0] if isinstance(k_sex, list) else k_sex
    d_0_val = d_0[0] if isinstance(d_0, list) else d_0
    P_min_val = P_min[0] if isinstance(P_min, list) else P_min
    P_max_val = P_max[0] if isinstance(P_max, list) else P_max
    Theta_Allee_val = Theta_Allee[0] if isinstance(Theta_Allee, list) else Theta_Allee

    # 1. 计算雄性比例（S型函数）
    r_male = P_min_val + (P_max_val - P_min_val) / (1 + np.exp(-k_sex_val * (L_past - d_0_val)))
    r_male = clip_value(r_male, P_min_val, P_max_val)  # 确保在上下限内

    # 2. 划分雌雄
    Males = Spawners_t * r_male
    Females = Spawners_t * (1 - r_male)

    # 3. Allee效应修正（防止除零）
    phi = Males / (Males + Theta_Allee_val + 1e-6)

    # 对Fecundity做正态拟合：生成随机值+截断
    fecundity_rand = np.random.normal(Fecundity, sigma_fecundity)
    fecundity_rand = clip_value(fecundity_rand, *PARAM_BOUNDS["Fecundity"])

    # 4. 总产卵量
    Eggs = Females * fecundity_rand * phi
    return r_male, Eggs


def larval_update(Eggs):
    """
    Step E: 幼体密度更新（含背景入侵）
    """
    # 处理列表类型的参数
    beta_val = beta[0] if isinstance(beta, list) else beta
    Background_Invasion_val = Background_Invasion[0] if isinstance(Background_Invasion, list) else Background_Invasion

    L_next = Eggs / (1 + beta_val * Eggs) + Background_Invasion_val
    return L_next