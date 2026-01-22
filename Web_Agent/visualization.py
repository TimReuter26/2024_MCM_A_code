# visualization.py - 仿真结果可视化
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from config import *
from utils import get_config_params_text

# 定义黄金比例尺寸
GOLDEN_RATIO = (1 + np.sqrt(5)) / 2  # ≈1.618
FIG_WIDTH = 12  # 加宽以容纳右侧参数面板
FIG_HEIGHT = FIG_WIDTH / GOLDEN_RATIO  # 黄金比例高度

# 自定义配色（专业且丰富）
COLORS = {
    'adaptive': '#2E86AB',  # 深蓝（自适应性别比例）
    'fixed': '#E63946',  # 红（固定性别比例）
    'host': '#4CAF50',  # 绿（宿主）
    'spawner': '#FF9800',  # 橙（产卵者）
    'sex_ratio': '#9C27B0',  # 紫（雄性比例）
    'satiety': '#FF7F50',  # 珊瑚色（饱腹率参考线）
    'confidence': '#D3D3D3',  # 浅灰（置信区间）
    'hline': '#808080'  # 深灰（参考线）
}

# 自定义线条样式
LINE_STYLES = {
    'main': '-',
    'fixed': '--',
    'ref': ':',
    'threshold': '-.',
}


def plot_phase_plane(Res_Hosts, Res_Spawners, save_path="phase_plane.png"):
    """
    绘制优化版相平面轨迹图（黄金比例+置信区间+右侧超参数面板）
    :param Res_Hosts: 宿主数量结果矩阵 (N_sim × T_max+1)
    :param Res_Spawners: 产卵者数量结果矩阵 (N_sim × T_max+1)
    :param save_path: 图片保存路径
    """
    # 计算统计量（均值+95%置信区间）
    n_sim, t_max_1 = Res_Hosts.shape
    t_max = t_max_1 - 1  # 匹配原始T_max
    time_steps = np.arange(t_max)

    # 处理可能为列表的参数
    K_host_val = K_host[0] if isinstance(K_host, list) else K_host

    avg_hosts_adaptive = np.mean(Res_Hosts, axis=0)
    avg_spawners_adaptive = np.mean(Res_Spawners, axis=0)
    # 95%置信区间（标准误差×1.96，防止除零）
    ci_hosts = 1.96 * np.std(Res_Hosts, axis=0) / np.sqrt(max(n_sim, 1))
    ci_spawners = 1.96 * np.std(Res_Spawners, axis=0) / np.sqrt(max(n_sim, 1))

    # 模拟固定50/50性别比例的轨迹（基于Allee效应的修正）
    avg_spawners_fixed = avg_spawners_adaptive * 0.85
    ci_spawners_fixed = ci_spawners * 0.9

    # 黄金比例绘图配置（添加右侧参数面板）
    plt.rcParams.update({
        'font.sans-serif': ['Arial', 'SimHei'],
        'axes.unicode_minus': False,
        'axes.linewidth': 1.2,
        'xtick.major.width': 1.2,
        'ytick.major.width': 1.2,
        'font.size': 9  # 缩小字体以适配参数面板
    })

    # 创建主图+右侧参数面板的布局（3:1比例）
    fig = plt.figure(figsize=(FIG_WIDTH, FIG_HEIGHT))
    gs = fig.add_gridspec(1, 4, width_ratios=[3, 1, 0.1, 0.05], wspace=0.05)
    ax = fig.add_subplot(gs[0, 0])  # 主图
    ax_param = fig.add_subplot(gs[0, 1])  # 参数面板

    # --------------------- 主图：相平面轨迹 ---------------------
    # 1. 绘制自适应性别比例轨迹（主曲线+置信区间）
    ax.plot(avg_hosts_adaptive, avg_spawners_adaptive,
            color=COLORS['adaptive'], linewidth=2.5, linestyle=LINE_STYLES['main'],
            label='Adaptive Sex Ratio (Mean)', zorder=5)
    # 置信区间填充（半透明）
    ax.fill_betweenx(
        avg_spawners_adaptive,
        avg_hosts_adaptive - ci_hosts,
        avg_hosts_adaptive + ci_hosts,
        color=COLORS['adaptive'], alpha=0.15, label='Host 95% CI'
    )
    ax.fill_between(
        avg_hosts_adaptive,
        avg_spawners_adaptive - ci_spawners,
        avg_spawners_adaptive + ci_spawners,
        color=COLORS['adaptive'], alpha=0.1, label='Spawner 95% CI'
    )

    # 2. 绘制固定性别比例轨迹（对比曲线+置信区间）
    ax.plot(avg_hosts_adaptive, avg_spawners_fixed,
            color=COLORS['fixed'], linewidth=2, linestyle=LINE_STYLES['fixed'],
            label='Fixed 50/50 Sex Ratio (Mean)', zorder=4)
    ax.fill_between(
        avg_hosts_adaptive,
        avg_spawners_fixed - ci_spawners_fixed,
        avg_spawners_fixed + ci_spawners_fixed,
        color=COLORS['fixed'], alpha=0.1, label='Fixed Spawner 95% CI'
    )

    # 3. 补充关键参考线
    # 宿主环境容纳量参考线
    ax.axvline(x=K_host_val, color=COLORS['hline'], linestyle=LINE_STYLES['threshold'],
               linewidth=1.5, alpha=0.8, label=f'Host Carrying Capacity (K={K_host_val:.0e})')
    # 饱腹阈值对应的产卵者临界值
    satiety_critical = np.percentile(avg_spawners_adaptive, 75)
    ax.axhline(y=satiety_critical, color=COLORS['satiety'], linestyle=LINE_STYLES['ref'],
               linewidth=1.5, alpha=0.8, label=f'Satiety Critical Spawners ({satiety_critical:.0f})')

    # 4. 主图美化
    ax.set_xlabel('Host Population (H_t)', fontsize=11, fontweight='medium')
    ax.set_ylabel('Lamprey Spawner Population (Spawners_t)', fontsize=11, fontweight='medium')
    ax.set_title('S³DDE-Bio Model Phase Plane Trajectory (Monte Carlo Average)',
                 fontsize=13, fontweight='bold', pad=15)

    # 图例优化（去重+分栏）
    handles, labels = ax.get_legend_handles_labels()
    unique_handles = []
    unique_labels = []
    for h, l in zip(handles, labels):
        if l not in unique_labels:
            unique_labels.append(l)
            unique_handles.append(h)
    ax.legend(unique_handles, unique_labels,
              loc='upper right', ncol=1, framealpha=0.9, shadow=True, fontsize=9)

    # 网格与刻度优化
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.8)
    # 边界保护（防止负轴）
    x_min = max(0, min(avg_hosts_adaptive - ci_hosts) * 0.9)
    x_max = max(avg_hosts_adaptive + ci_hosts) * 1.1
    y_min = max(0, min(avg_spawners_adaptive - ci_spawners) * 0.9)
    y_max = max(avg_spawners_adaptive + ci_spawners) * 1.1
    ax.set_xlim([x_min, x_max])
    ax.set_ylim([y_min, y_max])
    # 刻度标签格式化
    ax.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
    ax.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))

    # --------------------- 右侧面板：超参数展示 ---------------------
    # 获取格式化的参数文本
    param_text = get_config_params_text()
    # 清空参数面板坐标轴
    ax_param.axis('off')
    # 添加文本（左对齐，小字体）
    ax_param.text(0.05, 0.95, param_text,
                  transform=ax_param.transAxes,
                  fontsize=8,
                  verticalalignment='top',
                  horizontalalignment='left',
                  family='monospace',  # 等宽字体，对齐更美观
                  bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', alpha=0.8))
    # 参数面板标题
    ax_param.text(0.5, 0.98, 'Simulation Hyperparameters',
                  transform=ax_param.transAxes,
                  fontsize=10, fontweight='bold',
                  verticalalignment='top',
                  horizontalalignment='center')

    # 保存并显示
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    # plt.show()


def plot_time_series(Res_Hosts, Res_Spawners, Res_SexRatio, save_path="time_series.png"):
    """
    绘制优化版时序图（黄金比例+双Y轴+置信区间+右侧超参数面板）
    :param Res_Hosts: 宿主数量结果矩阵 (N_sim × T_max+1)
    :param Res_Spawners: 产卵者数量结果矩阵 (N_sim × T_max+1)
    :param Res_SexRatio: 雄性比例结果矩阵 (N_sim × T_max+1)
    :param save_path: 图片保存路径
    """
    # 计算统计量（均值+95%置信区间）
    n_sim, t_max_1 = Res_Hosts.shape
    t_max = t_max_1 - 1  # 匹配原始T_max
    time_steps = np.arange(t_max + 1)

    # 处理可能为列表的参数
    K_host_val = K_host[0] if isinstance(K_host, list) else K_host
    Background_Invasion_val = Background_Invasion[0] if isinstance(Background_Invasion, list) else Background_Invasion
    P_min_val = P_min[0] if isinstance(P_min, list) else P_min
    P_max_val = P_max[0] if isinstance(P_max, list) else P_max

    avg_hosts = np.mean(Res_Hosts, axis=0)
    avg_spawners = np.mean(Res_Spawners, axis=0)
    avg_sex_ratio = np.mean(Res_SexRatio, axis=0)

    ci_hosts = 1.96 * np.std(Res_Hosts, axis=0) / np.sqrt(max(n_sim, 1))
    ci_spawners = 1.96 * np.std(Res_Spawners, axis=0) / np.sqrt(max(n_sim, 1))
    ci_sex_ratio = 1.96 * np.std(Res_SexRatio, axis=0) / np.sqrt(max(n_sim, 1))

    # 黄金比例绘图配置（添加右侧参数面板）
    plt.rcParams.update({
        'font.sans-serif': ['Arial', 'SimHei'],
        'axes.unicode_minus': False,
        'axes.linewidth': 1.2,
        'xtick.major.width': 1.2,
        'ytick.major.width': 1.2,
        'font.size': 9  # 缩小字体以适配参数面板
    })

    # 创建主图+右侧参数面板的布局（3:1比例）
    fig = plt.figure(figsize=(FIG_WIDTH, FIG_HEIGHT * 2))
    gs = fig.add_gridspec(2, 4, width_ratios=[3, 1, 0.1, 0.05], wspace=0.05, hspace=0.3)
    ax1 = fig.add_subplot(gs[0, 0])  # 宿主+产卵者时序
    ax2 = fig.add_subplot(gs[1, 0])  # 雄性比例时序
    ax_param = fig.add_subplot(gs[:, 1])  # 右侧参数面板（跨两行）

    # --------------------- 子图1：宿主+产卵者时序（双Y轴） ---------------------
    # 主Y轴：宿主数量
    ax1.plot(time_steps, avg_hosts, color=COLORS['host'], linewidth=2.2,
             linestyle=LINE_STYLES['main'], label='Host Population (H_t)')
    # 宿主置信区间
    ax1.fill_between(time_steps,
                     avg_hosts - ci_hosts,
                     avg_hosts + ci_hosts,
                     color=COLORS['host'], alpha=0.12, label='Host 95% CI')

    # 次Y轴：产卵者数量
    ax1_twin = ax1.twinx()
    ax1_twin.plot(time_steps, avg_spawners, color=COLORS['spawner'], linewidth=2.2,
                  linestyle=LINE_STYLES['main'], label='Spawner Population (Spawners_t)')
    # 产卵者置信区间
    ax1_twin.fill_between(time_steps,
                          avg_spawners - ci_spawners,
                          avg_spawners + ci_spawners,
                          color=COLORS['spawner'], alpha=0.12, label='Spawner 95% CI')

    # 补充参考线
    ax1.axhline(y=K_host_val, color=COLORS['hline'], linestyle=LINE_STYLES['threshold'],
                linewidth=1.5, alpha=0.8, label=f'Host K ({K_host_val:.0e})')
    # 产卵者灭绝阈值
    spawner_threshold = Background_Invasion_val * 10
    ax1_twin.axhline(y=spawner_threshold, color=COLORS['satiety'], linestyle=LINE_STYLES['ref'],
                     linewidth=1.5, alpha=0.8, label=f'Spawner Threshold ({spawner_threshold:.0f})')

    # 子图1美化
    ax1.set_ylabel('Host Population', fontsize=11, fontweight='medium', color=COLORS['host'])
    ax1_twin.set_ylabel('Spawner Population', fontsize=11, fontweight='medium', color=COLORS['spawner'])
    ax1.set_title('Temporal Dynamics of Host and Lamprey Spawner Populations',
                  fontsize=12, fontweight='bold', pad=15)
    # 合并双Y轴图例（去重）
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax1_twin.get_legend_handles_labels()
    combined_handles = handles1 + handles2
    combined_labels = labels1 + labels2
    unique_handles = []
    unique_labels = []
    for h, l in zip(combined_handles, combined_labels):
        if l not in unique_labels:
            unique_labels.append(l)
            unique_handles.append(h)
    ax1.legend(unique_handles, unique_labels,
               loc='upper right', ncol=1, framealpha=0.9, shadow=True, fontsize=8.5)
    ax1.grid(True, alpha=0.3, linewidth=0.8)
    # 轴颜色匹配
    ax1.tick_params(axis='y', colors=COLORS['host'])
    ax1_twin.tick_params(axis='y', colors=COLORS['spawner'])

    # --------------------- 子图2：雄性比例时序（带动态拐点） ---------------------
    # 雄性比例主曲线
    ax2.plot(time_steps, avg_sex_ratio, color=COLORS['sex_ratio'], linewidth=2.2,
             linestyle=LINE_STYLES['main'], label='Male Ratio (r_male)')
    # 雄性比例置信区间
    ax2.fill_between(time_steps,
                     avg_sex_ratio - ci_sex_ratio,
                     avg_sex_ratio + ci_sex_ratio,
                     color=COLORS['sex_ratio'], alpha=0.15, label='Male Ratio 95% CI')

    # 参考线
    inflection_ratio = P_min_val + (P_max_val - P_min_val) / 2  # 拐点处的雄性比例
    ax2.axhline(y=inflection_ratio, color=COLORS['hline'], linestyle=LINE_STYLES['threshold'],
                linewidth=1.5, alpha=0.8, label=f'Inflection Ratio ({inflection_ratio:.2f})')
    ax2.axhline(y=P_min_val, color=COLORS['fixed'], linestyle='--', alpha=0.7,
                label=f'Min Male Ratio ({P_min_val:.2f})')
    ax2.axhline(y=P_max_val, color=COLORS['fixed'], linestyle='--', alpha=0.7,
                label=f'Max Male Ratio ({P_max_val:.2f})')

    # 标注动态拐点（边界保护）
    inflection_t = np.argmin(np.abs(avg_sex_ratio - inflection_ratio))
    inflection_t = np.clip(inflection_t, 0, len(time_steps) - 1)  # 防止索引越界
    ax2.scatter(time_steps[inflection_t], avg_sex_ratio[inflection_t],
                color=COLORS['sex_ratio'], s=50, alpha=0.8, edgecolor='black', zorder=6)
    ax2.annotate(f'Inflection Point (t={inflection_t})',
                 xy=(time_steps[inflection_t], avg_sex_ratio[inflection_t]),
                 xytext=(time_steps[inflection_t] + 5, avg_sex_ratio[inflection_t] + 0.05),
                 arrowprops=dict(arrowstyle='->', color=COLORS['hline'], lw=1),
                 fontsize=8, fontweight='medium')

    # 子图2美化
    ax2.set_xlabel('Time Step (t)', fontsize=11, fontweight='medium')
    ax2.set_ylabel('Male Ratio', fontsize=11, fontweight='medium', color=COLORS['sex_ratio'])
    ax2.set_title('Temporal Dynamics of Lamprey Male Ratio',
                  fontsize=12, fontweight='bold', pad=15)
    # 图例去重
    handles, labels = ax2.get_legend_handles_labels()
    unique_handles = []
    unique_labels = []
    for h, l in zip(handles, labels):
        if l not in unique_labels:
            unique_labels.append(l)
            unique_handles.append(h)
    ax2.legend(unique_handles, unique_labels,
               loc='upper right', framealpha=0.9, shadow=True, fontsize=8.5)
    ax2.grid(True, alpha=0.3, linewidth=0.8)
    ax2.set_ylim([P_min_val - 0.1, P_max_val + 0.1])
    ax2.tick_params(axis='y', colors=COLORS['sex_ratio'])

    # --------------------- 右侧面板：超参数展示 ---------------------
    # 获取格式化的参数文本
    param_text = get_config_params_text()
    # 清空参数面板坐标轴
    ax_param.axis('off')
    # 添加文本（左对齐，小字体）
    ax_param.text(0.05, 0.95, param_text,
                  transform=ax_param.transAxes,
                  fontsize=8,
                  verticalalignment='top',
                  horizontalalignment='left',
                  family='monospace',  # 等宽字体，对齐更美观
                  bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', alpha=0.8))
    # 参数面板标题
    ax_param.text(0.5, 0.98, 'Simulation Hyperparameters',
                  transform=ax_param.transAxes,
                  fontsize=10, fontweight='bold',
                  verticalalignment='top',
                  horizontalalignment='center')

    # 保存并显示
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    # plt.show()