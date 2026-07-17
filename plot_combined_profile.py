#!/usr/bin/env python3
"""
plot_combined_profile.py — 重写汇总图 v2

彻底解决文字重叠问题：
1. 取消柱状图上浮动的 Δacc 标注条 → 改用颜色 + 柱顶小标签
2. 排名改善柱状图 + J_l norm 副轴保持
3. 下方用表格模式替代柱状图（更清晰展示各层）
4. 明确标注"推荐区"和"禁区"
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import json, os, sys, warnings
warnings.filterwarnings('ignore')

# 设定中文字体路径，如果不存在则使用默认字体
font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
if os.path.exists(font_path):
    fm.fontManager.addfont(font_path)
    plt.rcParams['font.family'] = ['Noto Sans CJK SC', 'sans-serif']
else:
    win_font = '/mnt/c/Windows/Fonts/msyh.ttc'
    if os.path.exists(win_font):
        fm.fontManager.addfont(win_font)
        plt.rcParams['font.family'] = ['Microsoft YaHei', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'outputs')

# ── 读数据 ──
with open(os.path.join(OUTPUT_DIR, 'simple_broadcast_full.json')) as f:
    data = json.load(f)
layers = sorted([int(k[1:]) for k in data.keys()])

import torch
jlens = torch.load(os.path.join(os.path.dirname(__file__), 'outputs', 'jlens_16dir.pt'), map_location='cpu')
j_norms = [jlens[l].norm().item() for l in range(len(jlens))]

ranks = [data[f'L{l}']['rank_improv'] for l in layers]
accs  = [data[f'L{l}']['accuracy_delta'] for l in layers]

# ──────────────────────────────────────────────
# 核心图：柱状图 + J_l 副轴
# ──────────────────────────────────────────────
fig, ax1 = plt.subplots(figsize=(18, 7))

x = np.arange(len(layers))
width = 0.55

# 颜色：正确率不降 = 绿色，降 = 橙色
bar_colors = ['#4CAF50' if a >= 0 else '#FF8F00' for a in accs]
bars = ax1.bar(x, ranks, width, color=bar_colors, edgecolor='white', linewidth=0.4,
               alpha=0.85, zorder=3)

# 在柱顶端标注具体排名值 + Δacc 合并为一个标签
for i, (l, r, a) in enumerate(zip(layers, ranks, accs)):
    # 对齐：柱顶偏右放排名值
    sign = 1 if r >= 0 else -1
    label = f'Δrank={r:.0f}\nΔacc={a:+.2f}%'
    va = 'bottom' if r >= 0 else 'top'
    offset = 60 * sign
    fc = '#2e7d32' if a >= 0 else '#e65100'
    ax1.annotate(label, xy=(x[i], r),
                xytext=(0, offset), textcoords='offset points',
                ha='center', va=va, fontsize=6.5,
                color=fc, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor=fc, alpha=0.85),
                zorder=5)

ax1.set_xticks(x)
ax1.set_xticklabels([f'L{l}' for l in layers], fontsize=9)
ax1.set_ylabel('平均排名改善 (Rank Δ)', fontsize=13, color='#1a1a1a')
ax1.set_xlabel('广播源层', fontsize=12)
ax1.axhline(0, color='gray', linestyle='-', linewidth=1, alpha=0.5, zorder=2)

# J_l norm
ax1b = ax1.twinx()
ax1b.plot(range(len(jlens)), j_norms, 's-', color='#E91E63', linewidth=2.5, markersize=6,
         alpha=0.7, zorder=4, markerfacecolor='white', markeredgecolor='#E91E63', markeredgewidth=1.8)
ax1b.set_ylabel(r'$\|J_l\|$ (VJP Frobenius norm)', fontsize=13, color='#E91E63')
ax1b.tick_params(axis='y', labelcolor='#E91E63')

# 推荐区域高亮
# L8, L11, L12, L13 = 正确率不降且排名好
for rec_l in [8, 11, 12, 13]:
    if rec_l in layers:
        idx = layers.index(rec_l)
        ax1.axvspan(idx - 0.5, idx + 0.5, alpha=0.08, color='#4CAF50', zorder=1)

# 图例
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
legend_elements = [
    Patch(facecolor='#4CAF50', alpha=0.85, label='正确率≥0 (推荐)'),
    Patch(facecolor='#FF8F00', alpha=0.85, label='正确率<0 (谨慎)'),
    Line2D([0], [0], color='#E91E63', marker='s', linewidth=2.5, markerfacecolor='white',
           markeredgecolor='#E91E63', markersize=6, label=r'$\|J_l\|$ (右轴)'),
]
ax1.legend(handles=legend_elements, loc='lower left', fontsize=9, framealpha=0.9)
ax1.set_title('Simple Broadcast — 单源扫描完整结果 (18层)', fontsize=15, fontweight='bold', pad=12)

# 最优/最差标注
best_l = layers[np.argmin(ranks)]
worst_l_acc = layers[np.argmin(accs)]
best_rank = data[f'L{best_l}']['rank_improv']
best_acc = data[f'L{best_l}']['accuracy_delta']
worst_acc = data[f'L{worst_l_acc}']['accuracy_delta']

# 用箭头指出最佳和最差
best_idx = layers.index(best_l)
ax1.annotate(f'最优: L{best_l}\nrank={best_rank:.0f}\nacc={best_acc:+.2f}%',
            xy=(best_idx, ranks[best_idx]),
            xytext=(best_idx + 3, min(ranks) - 300),
            fontsize=10, ha='center', color='#1b5e20', fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='#1b5e20', lw=2),
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#e8f5e9', edgecolor='#1b5e20'))

worst_idx = layers.index(worst_l_acc)
if worst_idx != best_idx:
    ax1.annotate(f'正确率最差: L{worst_l_acc}\nacc={worst_acc:+.2f}%',
                xy=(worst_idx, ranks[worst_idx]),
                xytext=(worst_idx - 3, min(ranks) - 150),
                fontsize=10, ha='center', color='#bf360c', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#bf360c', lw=2),
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#fff3e0', edgecolor='#bf360c'))

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'combined_broadcast_profile.png'), dpi=150, bbox_inches='tight')
print(f"✅ 已保存: outputs/combined_broadcast_profile.png")
print(f"尺寸: {fig.get_size_inches()}")

# ── 摘要输出 ──
print(f"\n=== 汇总 ===")
print(f"保持正确率的源层: {[l for l in layers if data[f'L{l}']['accuracy_delta'] >= 0]}")
print(f"最优 TOP 3 (rank): L12({data['L12']['rank_improv']:.0f}) L13({data['L13']['rank_improv']:.0f}) L11({data['L11']['rank_improv']:.0f})")
print(f"正确率最高 TOP 3: ", sorted([(l, data[f'L{l}']['accuracy_delta']) for l in layers], key=lambda x: x[1], reverse=True)[:3])
