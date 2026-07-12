import matplotlib
matplotlib.use('Agg')
from matplotlib import rcParams
rcParams['font.family'] = 'sans-serif'
rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'Microsoft YaHei']
rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

fm.fontManager.addfont('/home/courtfolly/.fonts/NotoSansCJKsc-Regular.otf')
rcParams['font.sans-serif'].insert(0, 'Noto Sans CJK SC')
print(f'中文字体: Noto Sans CJK SC')

"""
plot_broadcast_results.py — 广播源搜索全结果图表化

生成:
  1. vjp_norm_vs_rank.png — VJP norm 与排名改善的相关性 (简单加法)
  2. simple_vs_svd_comparison.png — 简单 vs SVD 对比 (k4/k8/k16/k32)
  3. alpha_scan_L15.png — alpha 参数扫描曲线
  4. broadcast_method_summary.png — 四合一总览
"""

import numpy as np
import json, os, sys

sys.path.insert(0, os.path.dirname(__file__))

COLORS = {
    'simple': '#E74C3C',
    'svd_k4': '#3498DB',
    'svd_k8': '#2ECC71',
    'svd_k16': '#9B59B6',
    'svd_k32': '#F39C12',
    'bg': '#F8F9FA',
    'grid': '#E0E0E0',
    'text': '#2C3E50',
}
MARKERS = ['o', 's', '^', 'D', 'v']

plt.rcParams.update({
    'figure.facecolor': COLORS['bg'],
    'axes.facecolor': COLORS['bg'],
    'axes.edgecolor': COLORS['grid'],
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.color': COLORS['grid'],
    'text.color': COLORS['text'],
    'font.size': 11,
})


# ============================================================
# 1. VJP norm vs 排名改善
# ============================================================
def plot_vjp_norm_vs_rank(output_dir):
    path = os.path.join(output_dir, 'vjp_broadcast_validation.json')
    if not os.path.exists(path):
        print(f"[警告] 未找到 {path}")
        return

    with open(path) as f:
        data = json.load(f)

    layers = [int(k[1:]) for k in data.keys()]
    jnorms = [data[k]['jnorm'] for k in data.keys()]
    ranks = [data[k]['rank_improv'] for k in data.keys()]
    groups = [data[k]['group'] for k in data.keys()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # (a) 散点图 + 拟合线
    ax1.scatter(jnorms, ranks, c=COLORS['simple'], s=100, zorder=5)
    for i, l in enumerate(layers):
        offset = 80 if ranks[i] > -1000 else -120
        ax1.annotate(f'L{l}', (jnorms[i], ranks[i]),
                     textcoords="offset points", xytext=(10, offset // 4),
                     fontsize=9, alpha=0.8)

    coeffs = np.polyfit(jnorms, ranks, 1)
    x_line = np.linspace(min(jnorms) - 200, max(jnorms) + 200, 100)
    y_line = coeffs[0] * x_line + coeffs[1]
    corr = np.corrcoef(jnorms, ranks)[0, 1]
    ax1.plot(x_line, y_line, '--', color=COLORS['simple'], alpha=0.5, linewidth=1.5)

    ax1.set_xlabel('J_l Norm', fontsize=12)
    ax1.set_ylabel('平均排名变化 Delta (负值=改善)', fontsize=11)
    ax1.set_title(f'VJP Norm vs 排名改善 (r = {corr:.4f})', fontsize=13, fontweight='bold')
    ax1.axhline(0, color='gray', linestyle=':', alpha=0.4)

    # (b) 分组柱状图
    group_order = ['高VJP norm', '中VJP norm', '低VJP norm']
    group_stats = {g: {'norms': [], 'ranks': []} for g in group_order}
    for idx, g in enumerate(groups):
        if g in group_stats:
            group_stats[g]['norms'].append(jnorms[idx])
            group_stats[g]['ranks'].append(ranks[idx])

    x_pos = np.arange(len(group_order))
    avg_ranks = [np.mean(group_stats[g]['ranks']) for g in group_order]
    avg_norms = [np.mean(group_stats[g]['norms']) for g in group_order]
    colors_bar = ['#3498DB', '#F39C12', '#E74C3C']

    bars1 = ax2.bar(x_pos - 0.2, avg_ranks, width=0.35, color=colors_bar, alpha=0.8, label='平均排名Delta')
    ax2_twin = ax2.twinx()
    bars2 = ax2_twin.bar(x_pos + 0.2, avg_norms, width=0.35, color='#2C3E50', alpha=0.4, label='平均J_norm')

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(['高VJP', '中VJP', '低VJP'], fontsize=11)
    ax2.set_ylabel('平均排名变化', fontsize=11, color=COLORS['simple'])
    ax2_twin.set_ylabel('平均 J_l Norm', fontsize=11, color='#2C3E50')
    ax2.set_title('分组对比: VJP Norm vs 排名改善效果', fontsize=13, fontweight='bold')

    for bar, val in zip(bars1, avg_ranks):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                 f'{val:.0f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    lines = [bars1, bars2]
    labels = ['平均排名Delta', '平均J_norm']
    ax2.legend(lines, labels, loc='upper right', fontsize=9)
    ax2.axhline(0, color='gray', linestyle=':', alpha=0.4)

    plt.tight_layout()
    outpath = os.path.join(output_dir, 'vjp_norm_vs_rank.png')
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"已生成: {outpath}")


# ============================================================
# 2. 简单 vs SVD 对比
# ============================================================
def plot_simple_vs_svd(output_dir):
    path = os.path.join(output_dir, 'svd_weighted_results.json')
    if not os.path.exists(path):
        print(f"[警告] 未找到 {path}")
        return

    with open(path) as f:
        data = json.load(f)

    layers = sorted([int(k[1:]) for k in data.keys()])
    k_values = [4, 8, 16, 32]
    methods = ['simple'] + [f'svd_k{k}' for k in k_values]
    method_labels = ['简单加法'] + [f'SVD-k{k}' for k in k_values]
    colors = [COLORS['simple']] + [COLORS[f'svd_k{k}'] for k in k_values]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (a) 排名改善对比
    ax = axes[0, 0]
    for idx, m in enumerate(methods):
        vals, ls = [], []
        for l in layers:
            key = f'L{l}'
            if key in data and m in data[key]:
                if m == 'simple':
                    vals.append(data[key][m]['rank_improv'])
                else:
                    vals.append(data[key]['svd'][m]['rank_improv'])
                ls.append(l)
        ax.plot(ls, vals, marker=MARKERS[idx], color=colors[idx],
                label=method_labels[idx], markersize=6, linewidth=1.5, alpha=0.85)
    ax.set_xlabel('广播源层', fontsize=11)
    ax.set_ylabel('平均排名变化 Delta', fontsize=11)
    ax.set_title('排名改善对比', fontsize=12, fontweight='bold')
    ax.axhline(0, color='gray', linestyle=':', alpha=0.4)
    ax.legend(fontsize=8, ncol=2)

    # (b) 正确率变化对比
    ax = axes[0, 1]
    for idx, m in enumerate(methods):
        vals, ls = [], []
        for l in layers:
            key = f'L{l}'
            if key in data and m in data[key]:
                if m == 'simple':
                    vals.append(data[key][m]['accuracy_delta'])
                else:
                    vals.append(data[key]['svd'][m]['accuracy_delta'])
                ls.append(l)
        ax.plot(ls, vals, marker=MARKERS[idx], color=colors[idx],
                label=method_labels[idx], markersize=6, linewidth=1.5, alpha=0.85)
    ax.set_xlabel('广播源层', fontsize=11)
    ax.set_ylabel('正确率变化 Delta %', fontsize=11)
    ax.set_title('正确率变化对比', fontsize=12, fontweight='bold')
    ax.axhline(0, color='gray', linestyle=':', alpha=0.4)
    ax.legend(fontsize=8, ncol=2)

    # (c) 排名改善 vs 正确率变化 散点图
    ax = axes[1, 0]
    for idx, m in enumerate(methods):
        ranks_v, accs_v = [], []
        for l in layers:
            key = f'L{l}'
            if key in data and m in data[key]:
                if m == 'simple':
                    ranks_v.append(data[key][m]['rank_improv'])
                    accs_v.append(data[key][m]['accuracy_delta'])
                else:
                    ranks_v.append(data[key]['svd'][m]['rank_improv'])
                    accs_v.append(data[key]['svd'][m]['accuracy_delta'])
        ax.scatter(ranks_v, accs_v, c=colors[idx], marker=MARKERS[idx],
                   label=method_labels[idx], s=60, alpha=0.7, edgecolors='white', linewidth=0.5)
    ax.set_xlabel('平均排名变化 Delta', fontsize=11)
    ax.set_ylabel('正确率变化 Delta %', fontsize=11)
    ax.set_title('排名改善 vs 正确率 (理想: 左上象限)', fontsize=12, fontweight='bold')
    ax.axhline(0, color='gray', linestyle=':', alpha=0.4)
    ax.axvline(0, color='gray', linestyle=':', alpha=0.4)
    ax.legend(fontsize=8, ncol=2)

    # (d) SVD 各 k 的获胜率
    ax = axes[1, 1]
    k_labels = [f'k={k}' for k in k_values]
    win_rates = []
    for k in k_values:
        better = sum(1 for r in data.values()
                     if r['svd'][f'k{k}']['accuracy_delta'] > r['simple']['accuracy_delta'])
        total = len(data)
        win_rates.append(better / total * 100)

    bar_colors = [COLORS[f'svd_k{k}'] for k in k_values]
    bars = ax.bar(k_labels, win_rates, color=bar_colors, alpha=0.8, width=0.5)
    for bar, val in zip(bars, win_rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f'{val:.0f}%', ha='center', fontsize=11, fontweight='bold')
    ax.set_ylabel('准确率优胜比例 (%)', fontsize=11)
    ax.set_title('SVD 各 k 优于简单加法的比例', fontsize=12, fontweight='bold')
    ax.set_ylim(0, 105)

    plt.tight_layout()
    outpath = os.path.join(output_dir, 'simple_vs_svd_comparison.png')
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"已生成: {outpath}")


# ============================================================
# 3. alpha 参数扫描
# ============================================================
def plot_alpha_scan(output_dir):
    path = os.path.join(output_dir, 'alpha_scan_L15.json')
    if not os.path.exists(path):
        print(f"[警告] 未找到 {path}")
        return

    with open(path) as f:
        data = json.load(f)

    alphas = sorted([float(a) for a in data.keys()])
    alphas_log = [f'{a:.4f}'.rstrip('0').rstrip('.') for a in alphas]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    methods = [('simple', '简单加法', COLORS['simple']),
               ('svd_k4', 'SVD k=4', COLORS['svd_k4']),
               ('svd_k8', 'SVD k=8', COLORS['svd_k8'])]

    # (a) 排名变化
    ax = axes[0]
    for mk, ml, mc in methods:
        vals = [data[str(a)][mk]['rank_improv'] for a in alphas]
        ax.plot(alphas, vals, marker='o', color=mc, label=ml, linewidth=1.8, markersize=6)
    ax.set_xscale('log')
    ax.set_xlabel('alpha (广播强度)', fontsize=11)
    ax.set_ylabel('平均排名变化 Delta', fontsize=11)
    ax.set_title('alpha 对排名的影响', fontsize=12, fontweight='bold')
    ax.axhline(0, color='gray', linestyle=':', alpha=0.4)
    ax.legend(fontsize=9)
    ax.set_xticks(alphas)
    ax.set_xticklabels(alphas_log, rotation=30, fontsize=8)

    # (b) 正确率变化
    ax = axes[1]
    for mk, ml, mc in methods:
        vals = [data[str(a)][mk]['accuracy_delta'] for a in alphas]
        ax.plot(alphas, vals, marker='o', color=mc, label=ml, linewidth=1.8, markersize=6)
    ax.set_xscale('log')
    ax.set_xlabel('alpha (广播强度)', fontsize=11)
    ax.set_ylabel('正确率变化 Delta %', fontsize=11)
    ax.set_title('alpha 对正确率的影响', fontsize=12, fontweight='bold')
    ax.axhline(0, color='gray', linestyle=':', alpha=0.4)
    ax.legend(fontsize=9)
    ax.set_xticks(alphas)
    ax.set_xticklabels(alphas_log, rotation=30, fontsize=8)

    # (c) 排名改善 vs 正确率权衡
    ax = axes[2]
    for mk, ml, mc in methods:
        ranks_v = [data[str(a)][mk]['rank_improv'] for a in alphas]
        accs_v = [data[str(a)][mk]['accuracy_delta'] for a in alphas]
        ax.plot(ranks_v, accs_v, marker='o', color=mc, label=ml, linewidth=1.5, alpha=0.7)
        for i, a in enumerate(alphas):
            ax.annotate(f'alpha={a}', (ranks_v[i], accs_v[i]),
                        textcoords="offset points", xytext=(5, 5),
                        fontsize=7, alpha=0.6)
    ax.set_xlabel('平均排名变化 Delta', fontsize=11)
    ax.set_ylabel('正确率变化 Delta %', fontsize=11)
    ax.set_title('排名改善 vs 正确率权衡', fontsize=12, fontweight='bold')
    ax.axhline(0, color='gray', linestyle=':', alpha=0.4)
    ax.axvline(0, color='gray', linestyle=':', alpha=0.4)
    ax.legend(fontsize=9)

    plt.tight_layout()
    outpath = os.path.join(output_dir, 'alpha_scan_L15.png')
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"已生成: {outpath}")


# ============================================================
# 4. 四合一总览面板
# ============================================================
def plot_summary_panel(output_dir):
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    # (a) 推荐广播源分析
    ax = axes[0, 0]
    ax.set_title('推荐广播源分析', fontsize=13, fontweight='bold')
    ax.text(0.5, 0.9, '最佳广播源: L15', transform=ax.transAxes,
            fontsize=18, fontweight='bold', ha='center', color=COLORS['svd_k4'])
    ax.text(0.5, 0.72, '推荐配置: SVD-k4, alpha=0.05', transform=ax.transAxes,
            fontsize=13, ha='center', color=COLORS['svd_k4'])
    ax.text(0.5, 0.55, '理由:', transform=ax.transAxes,
            fontsize=11, ha='center', fontweight='bold')
    ax.text(0.5, 0.42, '* J_l norm 最高 (5832)', transform=ax.transAxes,
            fontsize=10, ha='center')
    ax.text(0.5, 0.30, '* SVD投影过滤噪声维度', transform=ax.transAxes,
            fontsize=10, ha='center')
    ax.text(0.5, 0.18, '* 正确率保持不降 (0.0% delta)', transform=ax.transAxes,
            fontsize=10, ha='center')
    ax.text(0.5, 0.06, '* 平均排名改善 893 位', transform=ax.transAxes,
            fontsize=10, ha='center')
    ax.axis('off')

    # (b) 性能权衡图
    ax = axes[0, 1]
    methods = [('simple', '简单加法', COLORS['simple']),
               ('svd_k4', 'SVD k=4', COLORS['svd_k4']),
               ('svd_k8', 'SVD k=8', COLORS['svd_k8'])]
    alphas = ['0.01', '0.02', '0.05', '0.1', '0.2', '0.5']
    scan_path = os.path.join(output_dir, 'alpha_scan_L15.json')
    alpha_data = {}
    if os.path.exists(scan_path):
        with open(scan_path) as f:
            alpha_data = json.load(f)

    if alpha_data:
        for mk, ml, mc in methods:
            ranks_v, accs_v = [], []
            for a in alphas:
                if a in alpha_data and mk in alpha_data[a] and alpha_data[a][mk]['rank_improv'] is not None:
                    ranks_v.append(alpha_data[a][mk]['rank_improv'])
                    accs_v.append(alpha_data[a][mk]['accuracy_delta'])
            ax.plot(ranks_v, accs_v, marker='o', color=mc, label=ml, linewidth=1.5, alpha=0.7)
            for i, a in enumerate(alphas):
                if i < len(ranks_v):
                    ax.annotate(f'alpha={a}', (ranks_v[i], accs_v[i]),
                                fontsize=7, alpha=0.5)
        ax.set_xlabel('平均排名变化 Delta', fontsize=11)
        ax.set_ylabel('正确率变化 Delta %', fontsize=11)
        ax.set_title('性能权衡 (L15)', fontsize=12, fontweight='bold')
        ax.axhline(0, color='gray', linestyle=':', alpha=0.4)
        ax.axvline(0, color='gray', linestyle=':', alpha=0.4)
        ax.legend(fontsize=9)
    else:
        ax.text(0.5, 0.5, '缺少 alpha 扫描数据', transform=ax.transAxes,
                ha='center', fontsize=12, color='gray')
        ax.set_title('性能权衡 (待数据)', fontsize=12, fontweight='bold')

    # (c) VJP Norm 剖面 (重绘)
    ax = axes[1, 0]
    jlens_path = os.path.join(os.path.dirname(__file__), 'outputs16', 'jlens_16dir.pt')
    if os.path.exists(jlens_path):
        import torch
        jlens = torch.load(jlens_path, map_location='cpu')
        norms = [jlens[l].norm().item() for l in range(jlens.shape[0])]
        x = np.arange(len(norms))
        ax.plot(x, norms, color='#2C3E50', linewidth=2, marker='o', markersize=4)
        ax.annotate(f'L15 ({norms[15]:.0f})', (15, norms[15]),
                    textcoords="offset points", xytext=(15, 30),
                    fontsize=11, fontweight='bold', color=COLORS['svd_k4'],
                    arrowprops=dict(arrowstyle='->', color=COLORS['svd_k4'], lw=1.5))
        ax.set_xlabel('层', fontsize=11)
        ax.set_ylabel('||J_l||', fontsize=11)
        ax.set_title('VJP Jacobian Norm 剖面', fontsize=12, fontweight='bold')
        ax.set_xticks(range(0, 28, 2))
    else:
        ax.text(0.5, 0.5, '缺少 VJP 数据', ha='center', fontsize=12, color='gray')
        ax.set_title('VJP Norm (待数据)', fontsize=12, fontweight='bold')

    # (d) 实验总结
    ax = axes[1, 1]
    ax.axis('off')
    summary_lines = [
        "实验总结",
        "",
        "1. VJP Norm 与排名改善呈强负相关 (r=-0.89)",
        "    -> VJP norm 高的层作为广播源效果更好",
        "",
        "2. SVD 投影广播优于简单加法广播",
        "    -> 保留 J_l 主要方向，过滤噪声维度",
        "    -> 正确率损伤显著降低 (SVD-k4: -0.84% vs 简单: -1.96%)",
        "",
        "3. 最佳配置: L15 + SVD-k4 + alpha=0.05",
        "    -> 正确率保持 39.2% (不变)",
        "    -> 平均排名提升 893 位",
        "",
        "4. alpha 对效果影响较大",
        "    -> 太小 (<0.01) -> 几乎无效果",
        "    -> 太大 (>0.2) -> 排名反而恶化",
    ]
    y = 0.95
    for line in summary_lines:
        is_header = line.startswith("实验总结")
        is_empty = line == ""
        ax.text(0.05, y, line, transform=ax.transAxes,
                fontsize=9 if not is_header else 12,
                fontweight='bold' if is_header else 'normal',
                va='top')
        y -= 0.055 if is_empty else 0.045

    plt.tight_layout()
    outpath = os.path.join(output_dir, 'broadcast_method_summary.png')
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"已生成: {outpath}")


if __name__ == "__main__":
    output_dir = os.path.join(os.path.dirname(__file__), 'outputs')

    print("广播源搜索实验结果 - 图表化")
    print("=" * 50)

    plot_vjp_norm_vs_rank(output_dir)
    plot_simple_vs_svd(output_dir)
    plot_alpha_scan(output_dir)
    plot_summary_panel(output_dir)

    print("\n所有图表已生成!")
