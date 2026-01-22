# simulation_engine.py
import numpy as np
from config import *
from core_equations import *
from utils import *


class SimulationEngine:
    def __init__(self):
        """初始化仿真引擎"""
        # 初始化结果存储
        self.Res_Spawners, self.Res_Hosts, self.Res_SexRatio = init_result_matrices()
        # 初始化核心状态
        self.H_t = H0  # 当前宿主数量
        self.L_current = L_init  # 当前幼体密度

    def run_monte_carlo_simulation(self):
        """执行蒙特卡洛主循环"""
        print(f"启动蒙特卡洛仿真，共{N_sim}次迭代，时间步长{T_max}...")

        for sim in range(N_sim):
            # 重置单轮仿真的初始状态
            larva_hist = init_larvae_history()
            h_t = H0

            # 时间步迭代
            for t in range(T_max + 1):
                # Step A: 宿主自然增长
                H_pot = host_potential_growth(h_t)

                # Step B: 寄生招募与随机时滞
                tau_eff = np.random.normal(tau_base, sigma_tau)
                tau_eff = clip_value(tau_eff, 3, 9)  # 截断随机时滞
                L_past = get_historical_larvae(larva_hist, t, tau_eff)
                J_t = L_past * (mu_larvae ** tau_eff) * MetaRate

                # Step C: 生物能量博弈
                h_t_plus_1, surv_para, spawners_t = bioenergetic_game(J_t, H_pot)

                # Step D: 产卵与性别决定（强制死亡：spawners_t 仅用于当前步计算，不传递到下一步）
                r_male, eggs = sex_determination_and_spawning(spawners_t, L_past)

                # Step E: 幼体更新与灭绝保险丝
                L_next = larval_update(eggs)

                # 更新历史缓冲区
                larva_hist = update_larvae_history(larva_hist, L_next)

                # 记录当前步结果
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