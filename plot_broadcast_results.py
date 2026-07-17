import matplotlib
matplotlib.use('Agg')
from matplotlib import rcParams
rcParams['font.family'] = 'sans-serif'
rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'Microsoft YaHei']
rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 请确保系统中存在中文字体，系统会自动使用 fallback 字体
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
    svd_path = os.path.join(output_dir, 'svd_weighted_results.json')
    full_path = os.path.join(output_dir, 'simple_broadcast_full.json')
    if not os.path.exists(svd_path):
        print(f"[警告] 未找到 {svd_path}")
        return

    with open(svd_path) as f:
        data = json.load(f)
    full_data = {}
    if os.path.exists(full_path):
        with open(full_path) as f:
            full_data = json.load(f)

    svd_layers = sorted([int(k[1:]) for k in data.keys()])
    full_layers = sorted([int(k[1:]) for k in full_data.keys()]) if full_data else svd_layers
    methods = ['simple', 'svd_k4']
    method_labels = ['Simple (SVD样本层)', 'SVD-k4']
    colors = [COLORS['simple'], COLORS['svd_k4']]
    markers_map = {'simple': 'o', 'svd_k4': 's'}

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # (a) 排名改善对比 (Simple vs SVD-k4 散点 + 全量参考线)
    ax = axes[0, 0]
    if full_data:
        full_vals, full_ls = [], []
        for l in full_layers:
            key = f'L{l}'
            if key in full_data and full_data[key].get('rank_improv') is not None:
                full_vals.append(full_data[key]['rank_improv'])
                full_ls.append(l)
        ax.plot(full_ls, full_vals, marker='.', color='#BDC3C7', linewidth=1.0, alpha=0.5,
                label=f'Simple 全量 ({len(full_ls)}层)', linestyle='-', markersize=4)
    for m in methods:
        vals, ls = [], []
        for l in svd_layers:
            key = f'L{l}'
            if key in data and (m == 'simple' or 'svd' in data[key]):
                if m == 'simple':
                    vals.append(data[key][m]['rank_improv'])
                else:
                    vals.append(data[key]['svd'][m.replace('svd_', '')]['rank_improv'])
                ls.append(l)
        ax.scatter(ls, vals, c=colors[methods.index(m)], marker=markers_map[m], s=100,
                   label=f'{method_labels[methods.index(m)]} ({len(ls)}采样)', alpha=0.9, edgecolors='white', linewidth=0.8, zorder=5)
    ax.set_xlabel('广播源层', fontsize=12)
    ax.set_ylabel('平均排名变化 Δ', fontsize=12)
    ax.set_title('排名改善: Simple vs SVD-k4 (7层采样)', fontsize=13, fontweight='bold')
    ax.axhline(0, color='gray', linestyle=':', alpha=0.4)
    ax.legend(fontsize=9, loc='lower right')
    ax.tick_params(labelsize=10)

    # (b) 正确率变化对比 (Simple vs SVD-k4 散点 + 全量参考线)
    ax = axes[0, 1]
    if full_data:
        full_vals, full_ls = [], []
        for l in full_layers:
            key = f'L{l}'
            if key in full_data and full_data[key].get('accuracy_delta') is not None:
                full_vals.append(full_data[key]['accuracy_delta'])
                full_ls.append(l)
        ax.plot(full_ls, full_vals, marker='.', color='#BDC3C7', linewidth=1.0, alpha=0.5,
                label=f'Simple 全量 ({len(full_ls)}层)', linestyle='-', markersize=4)
    for m in methods:
        vals, ls = [], []
        for l in svd_layers:
            key = f'L{l}'
            if key in data and (m == 'simple' or 'svd' in data[key]):
                if m == 'simple':
                    vals.append(data[key][m]['accuracy_delta'])
                else:
                    vals.append(data[key]['svd'][m.replace('svd_', '')]['accuracy_delta'])
                ls.append(l)
        ax.scatter(ls, vals, c=colors[methods.index(m)], marker=markers_map[m], s=100,
                   label=f'{method_labels[methods.index(m)]} ({len(ls)}采样)', alpha=0.9, edgecolors='white', linewidth=0.8, zorder=5)
    ax.set_xlabel('广播源层', fontsize=12)
    ax.set_ylabel('正确率变化 Δ %', fontsize=12)
    ax.set_title('正确率变化: Simple vs SVD-k4 (7层采样)', fontsize=13, fontweight='bold')
    ax.axhline(0, color='gray', linestyle=':', alpha=0.4)
    ax.legend(fontsize=9, loc='lower right')
    ax.tick_params(labelsize=10)

    # (c) 排名改善 vs 正确率 散点 (Simple vs SVD-k4, 标注层号)
    ax = axes[1, 0]
    for m in methods:
        ranks_v, accs_v, layer_labels = [], [], []
        for l in svd_layers:
            key = f'L{l}'
            if key in data and (m == 'simple' or 'svd' in data[key]):
                if m == 'simple':
                    ranks_v.append(data[key][m]['rank_improv'])
                    accs_v.append(data[key][m]['accuracy_delta'])
                else:
                    ranks_v.append(data[key]['svd'][m.replace('svd_', '')]['rank_improv'])
                    accs_v.append(data[key]['svd'][m.replace('svd_', '')]['accuracy_delta'])
                layer_labels.append(f'L{l}')
        ax.scatter(ranks_v, accs_v, c=colors[methods.index(m)], marker=markers_map[m],
                   label=method_labels[methods.index(m)], s=130, alpha=0.8, edgecolors='white', linewidth=0.8, zorder=5)
        for i, lbl in enumerate(layer_labels):
            ax.annotate(lbl, (ranks_v[i], accs_v[i]),
                        textcoords="offset points", xytext=(5, 5), fontsize=8, alpha=0.7)
    ax.set_xlabel('平均排名变化 Δ', fontsize=12)
    ax.set_ylabel('正确率变化 Δ %', fontsize=12)
    ax.set_title('排名 vs 正确率: Simple vs SVD-k4 (7层)', fontsize=13, fontweight='bold')
    ax.axhline(0, color='gray', linestyle=':', alpha=0.4)
    ax.axvline(0, color='gray', linestyle=':', alpha=0.4)
    ax.legend(fontsize=9)
    ax.tick_params(labelsize=10)

    # (d) 全量 Simple 广播汇总 (18层柱状+正确率散点)
    ax = axes[1, 1]
    if full_data:
        full_vals, full_ls = [], []
        full_accs = []
        for l in full_layers:
            key = f'L{l}'
            if key in full_data:
                full_ls.append(l)
                full_vals.append(full_data[key].get('rank_improv', 0))
                full_accs.append(full_data[key].get('accuracy_delta', 0))
        # 双y轴: 左=排名改善, 右=正确率
        color_rank = '#3498DB'
        color_acc = '#E74C3C'
        ax.bar(full_ls, full_vals, color=color_rank, alpha=0.6, label='排名改善', width=0.6)
        ax.set_xlabel('广播源层', fontsize=12)
        ax.set_ylabel('平均排名变化 Δ', fontsize=12, color=color_rank)
        ax.tick_params(axis='y', labelcolor=color_rank)
        ax.axhline(0, color='gray', linestyle=':', alpha=0.4)
        ax.set_title('Simple 全量18层广播汇总', fontsize=13, fontweight='bold')
        # 高亮L12
        ax.axvspan(11.5, 12.5, color='#3498DB', alpha=0.08)
        ax.text(12, ax.get_ylim()[1]*0.9, 'L12', ha='center', fontsize=11, fontweight='bold', color=color_rank)
        # 双y轴
        ax2 = ax.twinx()
        ax2.scatter(full_ls, full_accs, color=color_acc, marker='o', s=40, alpha=0.8, label='正确率变化', zorder=5)
        for i, l in enumerate(full_ls):
            if full_accs[i] != 0:
                ax2.annotate(f'{full_accs[i]:+.1f}%', (l, full_accs[i]),
                            textcoords="offset points", xytext=(0, -12), fontsize=7, alpha=0.6, ha='center', color=color_acc)
        ax2.set_ylabel('正确率变化 Δ %', fontsize=12, color=color_acc)
        ax2.tick_params(axis='y', labelcolor=color_acc)
        ax2.axhline(0, color=color_acc, linestyle=':', alpha=0.3)
        ax2.legend(fontsize=8, loc='upper right')
        ax.set_xticks(full_ls)
    else:
        ax.text(0.5, 0.5, '缺少全量数据', ha='center', fontsize=14, color='gray', transform=ax.transAxes)
        ax.set_title('Simple 全量广播 (数据缺失)', fontsize=13, fontweight='bold')
    ax.tick_params(labelsize=10)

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

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    methods = [('simple', '简单加法', COLORS['simple']),
               ('svd_k4', 'SVD k=4', COLORS['svd_k4']),
               ('svd_k8', 'SVD k=8', COLORS['svd_k8'])]

    # (a) 排名变化
    ax = axes[0]
    for mk, ml, mc in methods:
        vals = [data[str(a)][mk]['rank_improv'] for a in alphas]
        ax.plot(alphas, vals, marker='o', color=mc, label=ml, linewidth=2.0, markersize=7)
    ax.set_xscale('log')
    ax.set_xlabel('α (广播强度)', fontsize=12)
    ax.set_ylabel('平均排名变化 Δ', fontsize=12)
    ax.set_title('α 对排名的影响 (L15为候选源)', fontsize=13, fontweight='bold')
    ax.axhline(0, color='gray', linestyle=':', alpha=0.4)
    ax.legend(fontsize=10)
    ax.set_xticks(alphas)
    ax.set_xticklabels(alphas_log, rotation=30, fontsize=9)
    ax.tick_params(axis='y', labelsize=10)

    # (b) 正确率变化
    ax = axes[1]
    for mk, ml, mc in methods:
        vals = [data[str(a)][mk]['accuracy_delta'] for a in alphas]
        ax.plot(alphas, vals, marker='o', color=mc, label=ml, linewidth=2.0, markersize=7)
    ax.set_xscale('log')
    ax.set_xlabel('α (广播强度)', fontsize=12)
    ax.set_ylabel('正确率变化 Δ %', fontsize=12)
    ax.set_title('α 对正确率的影响 (L15为候选源)', fontsize=13, fontweight='bold')
    ax.axhline(0, color='gray', linestyle=':', alpha=0.4)
    ax.legend(fontsize=10)
    ax.set_xticks(alphas)
    ax.set_xticklabels(alphas_log, rotation=30, fontsize=9)
    ax.tick_params(axis='y', labelsize=10)

    # (c) 排名改善 vs 正确率权衡
    ax = axes[2]
    for mk, ml, mc in methods:
        ranks_v = [data[str(a)][mk]['rank_improv'] for a in alphas]
        accs_v = [data[str(a)][mk]['accuracy_delta'] for a in alphas]
        ax.plot(ranks_v, accs_v, marker='o', color=mc, label=ml, linewidth=1.8, alpha=0.8)
        for i, a in enumerate(alphas):
            ax.annotate(f'α={a}', (ranks_v[i], accs_v[i]),
                        textcoords="offset points", xytext=(6, 6),
                        fontsize=9, alpha=0.7)
    ax.set_xlabel('平均排名变化 Δ', fontsize=12)
    ax.set_ylabel('正确率变化 Δ %', fontsize=12)
    ax.set_title('排名改善 vs 正确率权衡 (L15为候选源)', fontsize=13, fontweight='bold')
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
    ax.set_title('推荐广播源分析', fontsize=14, fontweight='bold')
    ax.text(0.5, 0.92, '最佳单源: L12', transform=ax.transAxes,
            fontsize=18, fontweight='bold', ha='center', color=COLORS['svd_k4'])
    ax.text(0.5, 0.78, '最佳双源: L12 + L13', transform=ax.transAxes,
            fontsize=15, fontweight='bold', ha='center', color='#27AE60')
    ax.text(0.5, 0.64, '推荐配置: SVD-k4, α=0.05', transform=ax.transAxes,
            fontsize=12, ha='center', color=COLORS['svd_k4'])
    ax.text(0.5, 0.48, '单源理由:', transform=ax.transAxes,
            fontsize=11, ha='center', fontweight='bold')
    ax.text(0.5, 0.38, '* 排名改善最大且正确率保持', transform=ax.transAxes,
            fontsize=10, ha='center')
    ax.text(0.5, 0.28, '* SVD投影过滤噪声维度', transform=ax.transAxes,
            fontsize=10, ha='center')
    ax.text(0.5, 0.18, '双源优势:', transform=ax.transAxes,
            fontsize=11, ha='center', fontweight='bold')
    ax.text(0.5, 0.08, '* L12+L13 接近可加性，正确率保持', transform=ax.transAxes,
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
                    ax.annotate(f'α={a}', (ranks_v[i], accs_v[i]),
                                fontsize=9, alpha=0.7)
        ax.set_xlabel('平均排名变化 Δ', fontsize=12)
        ax.set_ylabel('正确率变化 Δ %', fontsize=12)
        ax.set_title('α 权衡 (L15为候选源)', fontsize=13, fontweight='bold')
        ax.axhline(0, color='gray', linestyle=':', alpha=0.4)
        ax.axvline(0, color='gray', linestyle=':', alpha=0.4)
        ax.legend(fontsize=9)
    else:
        ax.text(0.5, 0.5, '缺少 alpha 扫描数据', transform=ax.transAxes,
                ha='center', fontsize=12, color='gray')
        ax.set_title('性能权衡 (待数据)', fontsize=12, fontweight='bold')

    # (c) VJP Norm 剖面 (重绘)
    ax = axes[1, 0]
    jlens_path = os.path.join(os.path.dirname(__file__), 'outputs', 'jlens_16dir.pt')
    if os.path.exists(jlens_path):
        import torch
        jlens = torch.load(jlens_path, map_location='cpu')
        norms = [jlens[l].norm().item() for l in range(jlens.shape[0])]
        x = np.arange(len(norms))
        ax.plot(x, norms, color='#2C3E50', linewidth=2, marker='o', markersize=4)
        # 标记L12(最优广播源)和L15(旧候选)
        peak_idx = int(np.argmax(norms[8:16]) + 8)
        ax.annotate(f'L12 ({norms[12]:.0f})', (12, norms[12]),
                    textcoords="offset points", xytext=(12, 25),
                    fontsize=12, fontweight='bold', color=COLORS['svd_k4'],
                    arrowprops=dict(arrowstyle='->', color=COLORS['svd_k4'], lw=1.5))
        ax.annotate(f'L15 ({norms[15]:.0f})', (15, norms[15]),
                    textcoords="offset points", xytext=(15, -35),
                    fontsize=10, color='#95A5A6',
                    arrowprops=dict(arrowstyle='->', color='#95A5A6', lw=1.0, ls='--'))
        ax.set_xlabel('层', fontsize=12)
        ax.set_ylabel('||J_l||', fontsize=12)
        ax.set_title('VJP Norm 剖面 (L12标记为最优)', fontsize=13, fontweight='bold')
        ax.set_xticks(range(0, 28, 2))
        ax.tick_params(labelsize=10)
    else:
        ax.text(0.5, 0.5, '缺少 VJP 数据', ha='center', fontsize=12, color='gray')
        ax.set_title('VJP Norm (待数据)', fontsize=12, fontweight='bold')

    # (d) 实验总结
    ax = axes[1, 1]
    ax.axis('off')
    summary_lines = [
        "实验总结",
        "",
        "1. 单源安全区: L8~L13",
        "    -> 唯一正确率不下降的广播源层",
        "",
        "2. 最优单源: L12",
        "    -> 排名改善最大 (-2295)，正确率保持",
        "",
        "3. 最优双源: L12+L13",
        "    -> 排名改善 -742 (20段)，正确率 +0.40%",
        "    -> 消融验证接近可加性",
        "",
        "4. SVD-k4 优于 Simple",
        "    -> 过滤噪声维度，正确率损伤更低",
        "",
        "5. α=0.05 是关键阈值",
        "    -> 超过此值开始损伤正确率",
        "",
        "6. 四源冗余，双源足够",
        "    -> 更多源不带来更好结果",
    ]
    y = 0.95
    for line in summary_lines:
        is_header = line.startswith("实验总结")
        is_empty = line == ""
        ax.text(0.05, y, line, transform=ax.transAxes,
                fontsize=9 if not is_header else 13,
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
