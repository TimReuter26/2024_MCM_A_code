# simulation_engine.py
import numpy as np
from config import *
from core_equations import (
    host_potential_growth, delayed_recruitment,
    bioenergetic_game, sex_determination_and_spawning, larval_update,
    distribute_larvae_to_future  # 新增导入
)
from utils import (
    init_result_matrices, init_larvae_history,
    update_larvae_history, get_historical_larvae, clip_value
)


class SimulationEngine:
    def __init__(self):
        """初始化仿真引擎"""
        # 初始化结果存储
        self.Res_Spawners, self.Res_Hosts, self.Res_SexRatio = init_result_matrices()
        # 初始化核心状态
        self.H_t = H0  # 当前宿主数量
        self.L_current = L_init  # 当前幼体密度
        # 初始化成熟注册表（新增）
        self.maturity_registry = {}

        # 冷启动平衡：为前几年预先分配幼体
        self._initialize_maturity_registry()

    def _initialize_maturity_registry(self):
        """
        冷启动平衡：在仿真开始前，假设已有连续多年的幼体产生
        并按照相同的规则分配到了未来的年份
        """
        print("初始化成熟注册表（冷启动平衡）...")

        # 假设在仿真开始前9年，每年都有初始幼体密度
        for pre_year in range(-9, 0):
            # 使用初始幼体密度
            L_pre = L_init

            # 对mu_larvae做正态拟合
            mu_larvae_rand = np.random.normal(mu_larvae, sigma_mu_larvae)
            mu_larvae_rand = clip_value(mu_larvae_rand, *PARAM_BOUNDS["mu_larvae"])

            # 将这些历史幼体分配到未来
            distribute_larvae_to_future(
                t=pre_year,
                L_new=L_pre,
                tau_base=tau_base,
                sigma_tau=sigma_tau,
                mu_larvae=mu_larvae_rand,
                maturity_registry=self.maturity_registry
            )

        # 打印初始注册表状态
        registered_years = sorted([k for k in self.maturity_registry.keys() if k >= 0])
        if registered_years:
            print(
                f"已为未来 {len(registered_years)} 年预分配寄生者，最早: {registered_years[0]}, 最晚: {registered_years[-1]}")
        else:
            print("警告：成熟注册表为空，可能需要增加初始化年份")

    def run_monte_carlo_simulation(self):
        """
        执行蒙特卡洛主循环（适配正态采样的超参数）
        返回: 仿真结果矩阵（Spawners, Hosts, SexRatio）
        """
        print(f"启动蒙特卡洛仿真，共{N_sim}次迭代，时间步长{T_max}...")

        for sim in range(N_sim):
            # 重置单轮仿真的初始状态
            larva_hist = init_larvae_history()
            h_t = H0
            # 每轮仿真重置成熟注册表
            sim_maturity_registry = self.maturity_registry.copy() if sim == 0 else {}
            if sim > 0:
                # 后续仿真重新初始化注册表
                self._initialize_maturity_registry()
                sim_maturity_registry = self.maturity_registry.copy()

            # 时间步迭代（T_max+1 保证索引不越界）
            for t in range(T_max + 1):
                # Step A: 宿主自然增长（内部已实现r_host正态采样）
                H_pot = host_potential_growth(h_t)

                # Step B: 寄生招募与随机时滞（使用推送模式）
                tau_eff, L_past, J_t = delayed_recruitment(
                    t, tau_base, sigma_tau, larva_hist, sim_maturity_registry
                )

                # Step C: 生物能量博弈（内部已实现Kill_Rate正态采样）
                h_t_plus_1, surv_para, spawners_t = bioenergetic_game(J_t, H_pot)

                # Step D: 产卵与性别决定（内部已实现Fecundity正态采样）
                r_male, eggs = sex_determination_and_spawning(spawners_t, L_past)

                # Step E: 幼体更新
                L_next = larval_update(eggs)

                # 新步骤：将新出生的幼体分配到未来（推送模式核心）
                # 对mu_larvae做正态拟合
                mu_larvae_rand = np.random.normal(mu_larvae, sigma_mu_larvae)
                mu_larvae_rand = clip_value(mu_larvae_rand, *PARAM_BOUNDS["mu_larvae"])

                distribute_larvae_to_future(
                    t=t,
                    L_new=L_next,
                    tau_base=tau_base,
                    sigma_tau=sigma_tau,
                    mu_larvae=mu_larvae_rand,
                    maturity_registry=sim_maturity_registry
                )

                # 更新历史缓冲区（仍用于性别决定）
                larva_hist = update_larvae_history(larva_hist, L_next)

                # 记录当前步结果（防止索引越界）
                if t <= T_max:
                    self.Res_Spawners[sim, t] = spawners_t
                    self.Res_Hosts[sim, t] = h_t_plus_1
                    self.Res_SexRatio[sim, t] = r_male

                # 更新下一时间步宿主状态
                h_t = h_t_plus_1

            # 打印仿真进度
            if (sim + 1) % 20 == 0:
                print(f"已完成 {sim + 1}/{N_sim} 次蒙特卡洛仿真")

        print("蒙特卡洛仿真全部完成！")
        return self.Res_Spawners, self.Res_Hosts, self.Res_SexRatio