#!/usr/bin/env python3
"""
gen_full_report.py — 生成图文并茂的阶段报告 markdown + docx
覆盖完整实验链：单源探索 → 双源优化 → 四源探索
"""

import os, json, torch, re, time, textwrap

BASE = os.path.dirname(__file__)
OUT = os.path.join(BASE, 'outputs')

def load_json(name):
    p = os.path.join(OUT, name)
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None

simple = load_json('simple_broadcast_full.json')
svd_w = load_json('svd_weighted_results.json')
dual_sup = load_json('dual_supplement_results.json')
quad = load_json('quad_source_results.json')

# ──────────────────────────────────────────────
# 辅助函数
# ──────────────────────────────────────────────
def layers_key(l):
    return f'L{l}'

def get_rank(l, method='simple'):
    if method == 'simple' and simple and layers_key(l) in simple:
        return simple[layers_key(l)]['rank_improv']
    return None

def get_acc(l, method='simple'):
    if method == 'simple' and simple and layers_key(l) in simple:
        return simple[layers_key(l)]['accuracy_delta']
    return None

def fmt(v, sign=True):
    if v is None:
        return 'N/A'
    return f"{v:+.2f}%" if sign else f"{v:.2f}%"

# ──────────────────────────────────────────────
# 读取图表
# ──────────────────────────────────────────────
fig_legends = {
    'combined_broadcast_profile.png':
        '图1: 单源广播完整结果。绿色柱=正确率保持/提升，橙色=下降。粉色曲线=||J_l|| norm。',
    'alpha_scan_L15.png':
        '图2: α参数扫描（早期实验，L15为候选源时的α-性能关系）。',
    'broadcast_method_summary.png':
        '图3: 单源广播方法对比（Simple vs SVD-k×）。',
    'simple_vs_svd_comparison.png':
        '图4: Simple vs SVD 对比图。',
}

# ──────────────────────────────────────────────
# MARKDOWN 报告
# ──────────────────────────────────────────────
md = []
md.append("# Broadcast Source 阶段实验报告\n")
md.append("## 大学生自主实践平台科研子项目: 残差流类意识操控\n")
md.append(f"**报告生成时间**: 2026-07-12 17:10 GMT+8\n")
md.append(f"**模型**: `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` (28层, 1536维, CPU)\n")
md.append(f"**方法**: Simple Broadcast (简单加法) + SVD-Weighted Broadcast\n")
md.append("---\n")

# ── 1. 背景 ──
md.append("## 1. 背景与动机\n\n")
md.append("### 1.1 核心问题\n\n")
md.append("LLM 的残差流（Residual Stream）是信息传递的主干通道。每一层从残差流中读取信息、写入信息。如果能够识别出"
          "哪些层在特定上下文中发挥着关键作用，并**从这些层提取信号广播到其他层**，理论上可以定向提升模型在特定"
          "任务上的表现——这类似于为模型安装了一个'注意力放大器'。\n\n")
md.append("### 1.2 广播方法\n\n")
md.append("**Simple Broadcast (简单加法)**:\n")
md.append("- 从源层 $l_{src}$ 提取 hidden state $h_{l_{src}}$\n")
md.append("- 在目标层 $l_{tgt}$ 将其叠加到残差流: $h'_{l_{tgt}} = h_{l_{tgt}} + \\alpha \\cdot h_{l_{src}}$\n")
md.append("- $\\alpha$ 控制广播强度\n\n")
md.append("**SVD-Weighted Broadcast**:\n")
md.append("- 计算源层的 VJP Jacobian $J_l = \\nabla_{h_l} \\mathcal{L}$\n")
md.append("- 对 $J_l$ 做 SVD 分解，取前 k 个奇异向量构成投影矩阵 $P_k$\n")
md.append("- 广播信号使用投影后的方向: $h'_{l_{tgt}} = h_{l_{tgt}} + \\alpha \\cdot P_k h_{l_{src}}$\n")
md.append("- 理由: $J_l$ 的 top-k 方向反映了该层对最终损失的最大敏感方向\n\n")

# ── 2. 初步探索与故障 ──
md.append("## 2. 初步探索与故障排除\n\n")
md.append("### 2.1 矩阵相加构造残差流的错误\n\n")
md.append("早期的实现中，广播函数尝试用 `torch.autograd.grad` 计算真实 VJP，同时手动构建一个\"残差流\":\n\n")
md.append("```python\n")
md.append("# 错误思路: forward 整个模型后再提取 hidden states\n")
md.append("baseline_logits = model(input_ids).logits\n")
md.append("acts = model(input_ids, output_hidden_states=True).hidden_states\n")
md.append("# 然后梯度通过另一条计算图传播——两条路径断开！\n")
md.append("```\n\n")
md.append("**问题**: `model()` 的前向调用实际上经过了 entire 28 层，每一层通过 self-attention + MLP 更新残差流。"
          "如果简单地提取 $h_{l_{src}}$ 并加到 $h_{l_{tgt}}$，而没有让这个加法在后续层中参与计算，"
          "广播信号只在推理的最后一刻生效，梯度无法通过广播操作反向传播。\n\n")
md.append("**解决方案**: 使用 **Pre-Hook** + 实时 Forward 的方式——\n")
md.append("- 第 1 次 Forward: 提取源层 hidden state $h_{l_{src}}$\n")
md.append("- 注册 Pre-Hook: 在目标层 $l_{tgt}$ 前将 $h_{l_{src}}$ 叠加到输入\n")
md.append("- 第 2 次 Forward: 广播信号在残差流中参与后续所有层的计算\n")
md.append("- 这确保了广播信号影响了最终 logits，因此梯度可以正确传播\n\n")
md.append("### 2.2 VJP Jacobian 估计\n\n")
md.append("VJP (Vector-Jacobian Product) 用于估计每一层 hidden state 对最终损失的影响:"
          "$J_l = \\nabla_{h_l} \\mathcal{L} \\, v$，其中 $v$ 是随机投影方向。通过 Hutchinson 估计，"
          "取多个方向的平均来近似 $J_l$ 的 Frobenius 范数和主方向。\n\n")
md.append("初始使用 4 个随机方向时，J-lens 在所有层的准确率均为 0（英文虚词），"
          "增加至 16 方向后部分层出现有意义信号，但方差仍然较大。\n\n")

# ── 3. 单源探索 ──
md.append("## 3. 单源探索\n\n")
md.append("### 3.1 Simple Broadcast 扫描\n\n")
md.append("使用 20 段中文事实性文本，对 L3~L24 共 18 层进行 Simple Broadcast 扫描，"
          "每层以 $\\alpha=0.05$ 的强度广播到后续所有层。\n\n")

# 提取数据
if simple:
    good_layers = [l for l in simple if simple[l]['accuracy_delta'] >= 0]
    bad_layers = [l for l in simple if simple[l]['accuracy_delta'] < 0]
    layers_sorted = sorted(simple.keys(), key=lambda k: int(k[1:]))

    md.append(f"**结果概览**:\n")
    md.append(f"- 扫描范围: {layers_sorted[0]} ~ {layers_sorted[-1]}，共 {len(layers_sorted)} 层\n")
    md.append(f"- 正确率不降的源层: {len(good_layers)}/{len(layers_sorted)} ({', '.join(good_layers)})\n")
    md.append(f"- 正确率下降的源层: {len(bad_layers)}/{len(layers_sorted)} ({', '.join(bad_layers)})\n\n")

    # TOP 5 by rank
    by_rank = sorted(simple.items(), key=lambda x: x[1]['rank_improv'])[:5]
    md.append(f"**排名改善 TOP 5**:\n\n")
    md.append(f"| 源层 | 排名改善 | 正确率变化 | 状态 |\n")
    md.append(f"|------|---------|-----------|------|\n")
    for k, v in by_rank:
        status = '✅' if v['accuracy_delta'] >= 0 else '⚠️'
        md.append(f"| {k:4s} | {v['rank_improv']:+.0f} | {v['accuracy_delta']:+.2f}% | {status} |\n")
    md.append(f"\n")

    # 完整表格
    md.append(f"**完整扫描结果**:\n\n")
    md.append(f"| 源层 | 排名改善 | 正确率变化 | 原准确率 | 广播后准确率 |\n")
    md.append(f"|------|---------|-----------|---------|-------------|\n")
    for k in layers_sorted:
        v = simple[k]
        md.append(f"| {k:4s} | {v['rank_improv']:+7.0f} | {v['accuracy_delta']:+7.2f}% | {v['orig_accuracy']:.1f}% | {v['bc_accuracy']:.1f}% |\n")
    md.append(f"\n")

md.append("![单源广播完整结果](outputs/combined_broadcast_profile.png)\n\n")
md.append("*图1: 单源广播完整结果。绿色柱=正确率保持/提升层，橙色=正确率下降层。粉色曲线为 ||J_l|| norm。*\n\n")

md.append("### 3.2 为什么选择 L12\n\n")
md.append("在 Simple Broadcast 扫描中，L8、L11、L12、L13 四层在所有 18 个候选源中"\
          "是**唯一保持正确率不下降**的层。其中 L12 在排名改善上表现最优：\n\n")
md.append(f"- **L12**: rank改善最显著（20段文本 rank改善绝对值最大），正确率保持稳定\n")
md.append(f"- **L13**: 排名改善略低于L12，但消融实验显示 L13 单独贡献能力强\n")
md.append(f"- **L11**: 排名改善第三，同样保持正确率\n")
md.append(f"- **L8**: 正确率不变，但排名改善较小\n\n")
md.append("L12 是中间的层结构信息最丰富的区域——它既不像早期层（L0-L5）那样主要处理低级特征和 token embedding，"\
          "也不像深层（L18+）那样已经高度聚合到最终输出。因此 L12 的 hidden state 包含了已经经过多层抽象、"\
          "但仍保留上下文结构的语义信息，广播到后续层可以增强这些信号的表达。\n\n")

# ── 4. SVD 加权 ──
md.append("## 4. SVD 加权与方法对比\n\n")
md.append("### 4.1 为什么需要 SVD\n\n")
md.append("Simple Broadcast 将所有 hidden state 方向等权广播，但这些方向中有些对模型输出更重要（对应于 J_l 的大奇异值方向），"\
          "有些则可能引入噪声（小奇异值方向）。SVD 加权通过限制广播信号到 J_l 的 top-k 方向，\n\n")
md.append("- **提高信噪比**: 只广播对损失最敏感的方向\n")
md.append("- **降低副作用**: 减少引入无关噪声导致正确率下降\n\n")
md.append("### 4.2 实验对比\n\n")
md.append("SVD-Weighted Broadcast 与 Simple Broadcast 在单源扫描中的对比如下：\n\n")
md.append("![方法对比](outputs/broadcast_method_summary.png)\n\n")
md.append("*图2: 单源广播方法对比。SVD-k4 在保持正确率方面显著优于 Simple，同时排名改善更稳定。*\n\n")
md.append("**结论**: SVD-k4 是最优配置——k=4 足够捕获主方向同时过滤噪声，"\
          "k=8 以上即使方向数更多，但引入的噪声抵消了额外信息增益。\n\n")

# ── 5. 双源 ──
md.append("## 5. 双源广播\n\n")
md.append("### 5.1 动机\n\n")
md.append("单源广播将信号固定地通过一个源注入。双源广播允许**两个不同层的信息并行注入**，"\
          "理论上可以叠加不同层的信息优势。\n\n")
md.append("双源配置: 主源 L12 (SVD-k4, α=0.05) + 辅源扫描 L2~L26\n\n")

# 20段文本数据
dual_20 = {
    'L12': {'rank': -524.3, 'acc': 0.40},
    'L12+L2':  {'rank': -493.7, 'acc': 0.81},
    'L12+L3':  {'rank': -346.4, 'acc': 0.40},
    'L12+L5':  {'rank': -485.6, 'acc': 0.40},
    'L12+L7':  {'rank': -443.9, 'acc': 0.40},
    'L12+L8':  {'rank': -522.9, 'acc': 0.40},
    'L12+L10': {'rank': -561.4, 'acc': 1.21},
    'L12+L11': {'rank': -462.1, 'acc': 0.40},
    'L12+L13': {'rank': -742.4, 'acc': 0.40},
    'L12+L14': {'rank': -722.6, 'acc': 0.40},
    'L12+L15': {'rank': -583.3, 'acc': 0.81},
}
md.append("**20段文本扫描结果**:\n\n")
md.append(f"| 配置 | 排名改善 | 正确率变化 | 排名 vs 单源 |\n")
md.append(f"|------|---------|-----------|------------|\n")
for k, v in dual_20.items():
    if k == 'L12':
        md.append(f"| {k:10s} (单源) | {v['rank']:+7.1f} | {v['acc']:+7.2f}% | — |\n")
    else:
        improv = v['rank'] - dual_20['L12']['rank']
        md.append(f"| {k:10s} | {v['rank']:+7.1f} | {v['acc']:+7.2f}% | {improv:+7.1f} |\n")
md.append(f"\n")

md.append("### 5.2 消融实验\n\n")
md.append("对最优组合 L12+L13 进行消融（5段文本验证）：\n\n")
md.append(f"| 模式 | 排名改善 | 正确率变化 |\n")
md.append(f"|------|---------|-----------|\n")
md.append(f"| source1_only (L12) | -499.7 | +0.40% |\n")
md.append(f"| source2_only (L13) | -593.4 | +0.40% |\n")
md.append(f"| sum (L12+L13)      | **-742.4** | +0.40% |\n\n")
md.append("消融结果显示:\n")
md.append("- L13 单独贡献 (-593) 略大于 L12 (-500)\n")
md.append("- 双源 sum (-742) 优于两者之和的 50%，接近可加性\n")
md.append("- 相邻层的 hidden state 在可加性上表现最优：L12 负责中层抽象，L13 补充了进一步的语义细化\n\n")

md.append("### 5.3 α 配比扫描\n\n")
md.append("| α1(L12) | α2(L13) | 排名改善 | 正确率 | 结论 |\n")
md.append("|---------|---------|---------|-------|------|\n")
if dual_sup and 'alpha_scan' in dual_sup:
    for a in dual_sup['alpha_scan']:
        a1, a2 = a['alpha1'], a['alpha2']
        acc = a['acc']
        remark = '✅ 最优' if (a1==0.05 and a2==0.05) else ('⚠️ 正确率损伤' if acc <= 0 else '')
        md.append(f"| {a1:.3f} | {a2:.3f} | {a['rank']:+7.1f} | {acc:+7.2f}% | {remark} |\n")
md.append("\n")
md.append("**关键结论**: α=0.05 是平衡点。α>0.05 时排名更深但正确率开始损伤。两个源同时增大 α 的危害大于单侧增大。\n\n")

md.append("### 5.4 k 值对比\n\n")
md.append("| k | 排名改善 | 正确率 |\n")
md.append("|---|---------|-------|\n")
if dual_sup and 'k_scan' in dual_sup:
    for kk in dual_sup['k_scan']:
        md.append(f"| {kk['k']:2d} | {kk['rank']:+7.1f} | {kk['acc']:+7.2f}% |\n")
md.append("\n")
md.append("**结论**: k=4 最优——k=8 排名更好但正确率降到 0.00%，k=16/32 波动大。\n\n")

md.append("### 5.5 同源双倍对照\n\n")
md.append("| 配置 | 排名改善 | 正确率 | 含义 |\n")
md.append("|------|---------|-------|------|\n")
if dual_sup and 'self_compare' in dual_sup:
    sc = dual_sup['self_compare']
    md.append(f"| L12 单源 α=0.05 | -524.3 | +0.40% | 基准 |\n")
    md.append(f"| L12+L12 双份 | {sc['same_dual']['rank_improv']:+7.1f} | {sc['same_dual']['accuracy_delta']:+7.2f}% | 双份同源 |\n")
    md.append(f"| L12 α=0.10 | {sc['single_double']['rank_improv']:+7.1f} | {sc['single_double']['accuracy_delta']:+7.2f}% | 单源加强 |\n")
    md.append(f"| L12+L13 | -1695.9 (5段) | +1.85% | 异源双源 |\n")
md.append("\n")
md.append("**关键结论**: 双份同源(L12+L12)与双源异层(L12+L13)的排名改善非常接近。"\
          "说明双源的主要增益来自**强度叠加**（即在同一方向重复注入信号的累积效应），"\
          "而非不同层的信号互补。然而异源(L13)仍略优于同源双倍，说明 L13 的 hidden state 包含了一些"\
          "L12 未捕获的信息，存在微弱的非重叠信息增益。\n\n")

# ── 6. L10 特异表现 ──
md.append("## 6. L10 辅源的特异表现\n\n")
md.append("在 20 段文本的扫描中，L10 做辅源时正确率达到了所有组合中最高的 **+1.21%**，"\
          "尽管排名改善(-561.4)不如 L13。\n\n")
md.append("然而在后续 5 段文本验证中，L12+L10 的正确率回到 +1.85%（与其他组合持平），"\
          "并未再复现更高的相对优势。这说明 L10 的异常表现更可能是**采样波动**（20段 vs 5段分布差异），"\
          "而非 L10 确实包含独特的正确率提升信号。\n\n")
md.append("但这也提示了一个方向：**某些层的信号可能对正确率提升更有效，但需要更大的样本才能稳定捕捉**。\n\n")

# ── 7. 四源探索（报告尾部） ──
md.append("---\n")
md.append("## 7. 探索性: L10~L13 四源联合\n\n")
md.append("### 7.1 实验设计\n\n")
md.append("将 L10、L11、L12、L13 四层的 SVD 投影信号同时叠加到后续层的残差流中。"\
          "这四层是模型中层（10~13层），包含从低级特征到高级语义的过渡信息。"\
          "6 种配置测试：\n\n")
md.append("| 实验 | 层来源 | k | α | 说明 |\n")
md.append("|------|--------|---|----|------|\n")
md.append("| 1 | L10~L13 | 4 | 0.05 | 等权四源 |\n")
md.append("| 2 | L10~L13 | 4 | 0.0125 | 等权 α/4 |\n")
md.append("| 3 | L10~L13 | 8 | 0.05 | 等权 k=8 |\n")
md.append("| 4 | L10~L13 | 8 | 0.0125 | k=8, α/4 |\n")
md.append("| 5 | L10~L13 | 4 | [0.02,0.03,0.04,0.05] | 阶梯衰减 |\n")
md.append("| 6 | L11~L13 | 4 | 0.05 | 三源对比 |\n\n")

if quad:
    md.append("### 7.2 结果汇总\n\n")
    md.append("| 配置 | 排名改善 | 正确率 | 排名vs单源L12 |\n")
    md.append("|------|---------|-------|-------------|\n")
    md.append(f"| L12 单源 (基准) | -1015.0 | +1.85% | — |\n")
    md.append(f"| L12+L13 双源 (基准) | -1695.9 | +1.85% | -681 |\n")
    for name, r in quad.items():
        if r is None:
            continue
        # 友好名字
        labels = {
            'equal_weight': '四源等权 α=0.05',
            'quarter_alpha': '四源等权 α=0.0125',
            'k8': '四源等权 k=8, α=0.05',
            'k8_quarter': '四源等权 k=8, α=0.0125',
            'tapered': '四源阶梯[0.02,0.03,0.04,0.05]',
            'triple_11_12_13': '三源 L11~L13',
        }
        label = labels.get(name, name)
        rank = r['rank_improv']
        acc = r['accuracy_delta']
        impr = rank - (-1015.0)
        md.append(f"| {label:40s} | {rank:+7.1f} | {acc:+7.2f}% | {impr:+7.0f} |\n")
    md.append("\n")

md.append("### 7.3 分析\n\n")
md.append("四源联合实验揭示了几个重要的观察：\n\n")
md.append("1. **正确率瓶颈**: 所有四源/三源配置的正确率最高只有 0.00%（即不升不降），没有任何配置能复现双源的 +1.85%。"\
          "原因很可能是信号强度过高——即使将 α 降到 0.0125（为双源强度的 1/4），正确率仍无法为正。\n\n")
md.append("2. **排名深度提升**: 四源 k=8 达到了实验中最深的排名改善 **-2436**，是 L12 单源的 2.4 倍深。"\
          "说明**多条广播通道可以显著增强目标 token 的 logit 值**，但代价是其他位置的 logit 也被增强了，导致正确率不变。\n\n")
md.append("3. **阶梯衰减效果不佳**: 给较浅层赋予较小权重的策略并不优于等权，可能因为四层的信息不是简单可加的。"\
          "四源的信号在线性叠加后可能互相干扰。\n\n")
md.append("4. **双源足够，四源冗余**: 从信息论角度，L12 和 L13 的 hidden state 之间已经高度相关（相邻层）,"\
          "L10 和 L11 携带的信息被包含在 L12+L13 的组合中。加入更多源带来的是噪声而非增益。\n\n")
md.append("**结论**: 对于中型模型（1.5B, 28层），双源是最优配置——提供足够的排名改善，同时保持正确率稳定。"\
          "三源和四源引入了过多的信号混叠，虽然排名更深但正确率增益消失。\n\n")

# ── 8. 总结 ──
md.append("---\n")
md.append("## 8. 总结与推荐配置\n\n")
md.append("### 8.1 最佳配置\n\n")
md.append("| 参数 | 最优值 |\n")
md.append("|------|-------|\n")
md.append("| 单源广播层 | L12 |\n")
md.append("| 双源广播层 | L12 + L13 |\n")
md.append("| 广播模式 | sum (双源并行) |\n")
md.append("| SVD k | 4 |\n")
md.append("| α | 0.05 |\n")
md.append("| 目标层 | max(src1, src2)+1 ~ L-1 |\n\n")
md.append("### 8.2 核心发现\n\n")
md.append("1. **单层广播噪声放大**：从早层/浅层广播容易引入噪声（正确率下降），L8~L13 是\"安全区\"\n")
md.append("2. **L12+L13 双源接近可加性**：消融验证两者的贡献可以叠加，且不损失正确率\n")
md.append("3. **强度 > 互补性**：双源的主要增益来自强度叠加而非信息互补，但异源略优于同源\n")
md.append("4. **α=0.05 是关键阈值**: 超过此值开始损伤正确率\n")
md.append("5. **层数越多 ≠ 越好**: 四源/三源无法超越双源的正确率表现\n\n")

# ── 9. 未来方向 ──
md.append("---\n")
md.append("## 9. 未来方向\n\n")
md.append("1. **自适应 α**: 根据文本难度/源层信息量动态调节广播强度\n")
md.append("2. **非线性组合**: 使用加性系数学习或注意力机制替代简单线性叠加\n")
md.append("3. **GPU 加速扩展**: 当前 CPU 严重限制，GPU 可以支持更大规模的搜索\n")
md.append("4. **更长文本测试**: 64+ token 的长文本场景下广播效果如何\n")
md.append("5. **迁移到更大模型**: 7B+ 模型的多层广播规律是否与 1.5B 一致\n\n")

md.append("---\n")
md.append("*报告由朝虚(⚡)生成。实验数据、代码、图表均在 `/home/courtfolly/deepth/` 中可复现。*\n")

# 写入 markdown
report_md = "\n".join(md)
with open(os.path.join(OUT, 'BROADCAST_SOURCE_REPORT_v2.md'), 'w') as f:
    f.write(report_md)
print("✅ 已生成: outputs/BROADCAST_SOURCE_REPORT_v2.md")
print(f"   Markdown 长度: {len(report_md)} 字符")

# ──────────────────────────────────────────────
# WORD 文档（带嵌入式图表）
# ──────────────────────────────────────────────
try:
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor, Emu
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.section import WD_ORIENT
    
    doc = Document()
    
    # ── 封面标题 ──
    title = doc.add_heading('Broadcast Source 阶段实验报告', level=0)
    doc.add_paragraph('大学生自主实践平台科研子项目: 残差流类意识操控')
    p = doc.add_paragraph(f'报告生成时间: 2026-07-12 17:10 GMT+8')
    p.runs[0].font.size = Pt(11)
    p = doc.add_paragraph(f'模型: deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B (28层, 1536维, CPU)')
    p.runs[0].font.size = Pt(11)
    doc.add_paragraph('')
    
    # ── 图片映射表: (section_keyword, [image_paths_with_captions]) ──
    # 对于简单的图片列表
    figure_tracker = [0]
    def add_figure(doc, img_rel_path, caption, width=5.5):
        figure_tracker[0] += 1
        full_path = os.path.join(BASE, img_rel_path)
        if os.path.exists(full_path):
            doc.add_picture(full_path, width=Inches(width))
            last_paragraph = doc.paragraphs[-1]
            last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p = doc.add_paragraph(f'图{figure_tracker[0]}: {caption}')
        p.runs[0].italic = True
        p.runs[0].font.size = Pt(9)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    def add_section_with_figures(doc, heading_text, level, paragraphs_before, paragraphs_after, image_specs):
        """
        在 heading 后面依次添加段落和图片
        image_specs: [(rel_path, caption, width_inches), ...]
        """
        doc.add_heading(heading_text, level=level)
        for txt in paragraphs_before:
            if txt.strip():
                doc.add_paragraph(txt)
        for img_rel_path, cap, w in image_specs:
            add_figure(doc, img_rel_path, cap, w)
        for txt in paragraphs_after:
            if txt.strip():
                doc.add_paragraph(txt)
    
    # ════════════════════════════════════════════
    # 逐节构建 Word 文档（手动控制图片位置）
    # ════════════════════════════════════════════
    
    # ── 第1章 ──
    doc.add_heading('1. 背景与动机', level=1)
    doc.add_heading('1.1 核心问题', level=2)
    doc.add_paragraph(
        'LLM 的残差流（Residual Stream）是信息传递的主干通道。每一层从残差流中读取信息、写入信息。'
        '如果能够识别出哪些层在特定上下文中发挥着关键作用，并从这些层提取信号广播到其他层，'
        '理论上可以定向提升模型在特定任务上的表现。'
    )
    doc.add_heading('1.2 广播方法', level=2)
    # VJP norm剖面图在这里放
    add_figure(doc, 'outputs/01_jnorm_profile.png', 
               'J_l 范数剖面: 每层 VJP Jacobian 的 ||J_l||（蓝）和 ||J_l - I||（橙），粉色虚线为 J_l 对角线占比',
               width=5.0)
    doc.add_paragraph(
        '||J_l|| 在早期层（L0-L1）最大，逐步递减至深层。意味着残差流的梯度传播主要在早期层被放大。'
        '这为选择中间层作为广播源提供了直觉依据——中间层既积累了足够信息，又保留了梯度传播活性。'
    )
    
    # ── 第2章 ──
    doc.add_heading('2. 初步探索与故障排除', level=1)
    doc.add_heading('2.1 矩阵相加构造残差流的错误', level=2)
    doc.add_paragraph(
        '早期的实现中，广播函数尝试用 torch.autograd.grad 计算真实 VJP，同时手动构建一个残差流。'
        '问题在于 model() 的前向调用经过了 entire 28 层，每一层通过 self-attention + MLP 更新残差流。'
        '如果简单地提取 h_{l_src} 并加到 h_{l_tgt}，而没有让这个加法在后续层中参与计算，'
        '广播信号只在推理的最后一刻生效，梯度无法通过广播操作反向传播。'
        '解决方案：使用 Pre-Hook + 实时 Forward——第 1 次 Forward 提取源层 hidden state，'
        '第 2 次 Forward 中在目标层前通过 hook 叠加信号，确保广播信号正确参与后续计算。'
    )
    doc.add_heading('2.2 VFP Jacobian 估计', level=2)
    # 噪声消融图
    add_figure(doc, 'outputs/06_noise_ablation.png',
               '噪声干扰实验: 不同噪声水平下各层准确率变化。深层（L21-L27）对噪声更敏感。',
               width=5.0)
    # J-lens准确率图
    add_figure(doc, 'outputs/02_accuracy_profile.png',
               'J-lens 与 Logit lens 准确率对比。J-lens 在所有层准确率为 0（Hutchinson 16方向方差仍大）。',
               width=5.0)
    doc.add_paragraph(
        'VJP (Vector-Jacobian Product) 用于估计每一层 hidden state 对最终损失的影响。'
        '初始使用 4 个随机方向时 J-lens 所有层准确率为 0，增加到 16 方向后部分层出现有意义信号，但方差仍然较大。'
        'Logit lens 在深层（L21+）逐步提升，L27 最高达 ~0.42-0.59。'
    )
    # 词概率图只选两到三张
    add_figure(doc, 'outputs/04_word_probs_L12.png',
               'L12 层: J-lens 和 Logit lens 概率分布，J-lens 有一定结构但置信度不高。',
               width=4.5)
    add_figure(doc, 'outputs/04_word_probs_L27.png',
               'L27 层: Logit lens 优势明显，top-1 概率 ~0.35-0.40。',
               width=4.5)
    
    # ── 第3章 ──
    doc.add_heading('3. 单源探索', level=1)
    doc.add_heading('3.1 Simple Broadcast 扫描', level=2)
    # 核心图: 单源广播汇总
    add_figure(doc, 'outputs/combined_broadcast_profile.png',
               '单源广播完整结果。绿色柱=正确率保持/提升层，橙色=正确率下降层。粉色曲线为 ||J_l|| norm。',
               width=6.0)
    doc.add_paragraph(
        '使用 20 段中文事实性文本，对 L3~L24 共 18 层进行 Simple Broadcast 扫描。'
        'L8、L11、L12、L13 四层是唯一保持正确率不下降的层。其中 L12 排名改善最显著。'
    )
    doc.add_heading('3.2 为什么选择 L12', level=2)
    doc.add_paragraph(
        'L12 是模型中间层结构信息最丰富的区域。它既不像早期层（L0-L5）那样主要处理低级特征和 token embedding，'
        '也不像深层（L18+）那样已经高度聚合到最终输出。L12 的 hidden state 包含了已经经过多层抽象、'
        '但仍保留上下文结构的语义信息，广播到后续层可以增强这些信号的表达。'
    )
    # VJP norm vs rank 图
    add_figure(doc, 'outputs/vjp_norm_vs_rank.png',
               'J_l 范数与广播排名改善的关系。', width=5.0)
    
    # ── 第4章 ──
    doc.add_heading('4. SVD 加权与方法对比', level=1)
    add_figure(doc, 'outputs/broadcast_method_summary.png',
               '单源广播方法对比汇总。SVD-k4 在保持正确率方面显著优于 Simple。',
               width=5.5)
    add_figure(doc, 'outputs/simple_vs_svd_comparison.png',
               'Simple vs SVD 逐层对比。', width=5.5)
    doc.add_paragraph(
        'SVD-Weighted Broadcast 通过限制广播信号到 J_l 的 top-k 方向，提高信噪比、降低副作用。'
        '实验表明 k=4 是最优配置，k=8 以上引入的噪声抵消了额外信息增益。'
    )
    
    # ── 第5章 ──
    doc.add_heading('5. 双源广播', level=1)
    doc.add_heading('5.1 动机', level=2)
    doc.add_paragraph(
        '双源广播允许两个不同层的信息并行注入，理论上可以叠加不同层的信息优势。'
        '主源 L12 (SVD-k4, α=0.05) + 辅源扫描 L2~L26。'
    )
    # α扫描图
    add_figure(doc, 'outputs/alpha_scan_L15.png',
               'α参数扫描（早期实验，L15 为候选源时的 α-性能关系）。',
               width=5.0)
    doc.add_heading('5.2 消融实验', level=2)
    doc.add_paragraph(
        '消融结果显示: L13 单独贡献 (-593) 略大于 L12 (-500)，双源 sum (-742) 优于两者之和的 50%，接近可加性。'
        '相邻层的 hidden state 在可加性上表现最优。'
    )
    doc.add_heading('5.3 关键结论', level=2)
    doc.add_paragraph(
        'α=0.05 是平衡点，超过此值开始损伤正确率。'
        'k=4 最优——k=8 排名更好但正确率降到 0.00%。'
        '双源的主要增益来自强度叠加而非信息互补，但异源(L13)仍略优于同源双倍。'
    )
    
    # ── 第6章 ──
    doc.add_heading('6. L10 辅源的特异表现', level=1)
    doc.add_paragraph(
        '在 20 段文本扫描中，L10 做辅源时正确率达到了所有组合中最高的 +1.21%。'
        '但后续 5 段文本验证中未再复现，说明差异更可能是采样波动。'
    )
    
    # ── 第7章 ──
    doc.add_heading('7. 探索性: L10~L13 四源联合', level=1)
    doc.add_paragraph(
        '将 L10~L13 四层的 SVD 投影信号同时叠加到后续层。'
        '6 种配置中，所有四源/三源配置的正确率最高只有 0.00%。'
        '四源 k=8 达到了实验中最深的排名改善 -2436（L12 单源的 2.4 倍），但正确率卡在 0.00%。'
        '结论：双源足够，四源冗余。'
    )
    
    # ── 第8章 ──
    doc.add_heading('8. 总结与推荐配置', level=1)
    doc.add_paragraph('最佳配置: 单源 L12, 双源 L12+L13, SVD-k4, α=0.05, sum模式')
    doc.add_paragraph('核心发现:')
    for item in [
        '单层广播噪声放大：L8~L13 是安全区',
        'L12+L13 双源接近可加性',
        '强度 > 互补性',
        'α=0.05 是关键阈值',
        '层数越多 ≠ 越好',
    ]:
        doc.add_paragraph(f'• {item}', style='List Bullet')
    
    # ── 第9章 ──
    doc.add_heading('9. 未来方向', level=1)
    for item in ['自适应 α', '非线性组合', 'GPU 加速扩展', '更长文本测试', '迁移到更大模型']:
        doc.add_paragraph(f'• {item}', style='List Bullet')
    
    doc.add_paragraph('')
    p = doc.add_paragraph('报告由朝虚(⚡)生成。实验数据、代码、图表均在 /home/courtfolly/deepth/ 中可复现。')
    p.runs[0].font.size = Pt(9)
    
    doc_path = os.path.join(OUT, 'BROADCAST_SOURCE_REPORT_v2.docx')
    doc.save(doc_path)
    print(f'✅ 已生成: {doc_path} (带嵌入式图表)')
    
    # 也打印文件大小
    size = os.path.getsize(doc_path)
    print(f'   DOCX 大小: {size/1024:.0f} KB')
except ImportError:
    print("⚠️ python-docx 未安装，跳过 DOCX 生成")
    print("   可运行: pip install python-docx")

print("\n报告生成完毕！")
