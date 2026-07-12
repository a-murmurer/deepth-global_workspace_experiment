"""
evaluate_intervention.py -- 后→前注入性能评估

评估 L27 输出替换早期层后，模型预测性能的变化。
不只看 top-1 准确率，还看:
  - 正确 token 排名的变化
  - 正确 token 概率增益
  - 正确 token logit 分值增益
  - 熵的变化 (预测置信度)

使用多段文本评估，统计平均。
"""

import torch
import torch.nn.functional as F
import numpy as np
import sys, os, time

sys.path.insert(0, os.path.dirname(__file__))
from deepth import HookedModel, set_seed
from intervene import ActivationIntervener


def evaluate_intervention_performance(
    hm,
    texts: list,
    source_layer: int = 27,
    verbose: bool = True
):
    """
    评估后→前注入对所有位置的性能影响。

    对每段文本，在每个位置独立测试：
      1. 获取 baseline 预测
      2. 将 source_layer 在该位置的输出注入到每个目标层
      3. 比较正确 token 的排名、概率、logit 变化

    返回: dict[target_layer] -> { 'rank_improve', 'prob_improve', 'logit_improve', 'entropy_change' }
    """
    L = hm.num_layers
    H = hm.hidden_size
    V = hm.vocab_size

    inter = ActivationIntervener(hm)

    # 聚合统计：每个目标层
    stats = {
        l: {
            'rank_changes': [],     # 正确 token 排名变化（负值=改善）
            'prob_changes': [],     # 正确 token 概率变化
            'logit_changes': [],    # 正确 token logit 变化
            'orig_ranks': [],
            'inter_ranks': [],
            'orig_correct': 0,
            'total_positions': 0
        }
        for l in range(L)
    }

    for text in texts:
        if verbose:
            print(f"\n处理文本: {text[:50]}...")

        tokens = hm.tokenize(text, max_length=64)
        input_ids = tokens['input_ids'].to(hm.device)
        attn = tokens['attention_mask'].to(hm.device)
        seq_len = int(attn.sum().item())

        # 获取 baseline
        baseline_acts, baseline_logits = inter.get_baseline(input_ids, attn)

        # 源层激活
        src_acts = baseline_acts[source_layer, 0, :seq_len].detach().to(torch.float32)
        H = baseline_acts.shape[-1]

        # 对每个预测位置遍历
        for pos in range(seq_len - 1):  # 每个位置都是下一个 token 的预测位置
            correct_id = input_ids[0, pos + 1].item()

            # baseline 数据
            orig_logits_at = baseline_logits[0, pos]
            orig_probs = F.softmax(orig_logits_at, dim=-1)
            orig_correct_logit = orig_logits_at[correct_id].item()
            orig_correct_prob = orig_probs[correct_id].item()
            orig_rank = (orig_logits_at > orig_correct_logit).sum().item()

            for l_target in range(L - 1):
                s = stats[l_target]
                s['total_positions'] += 1
                if orig_rank == 0:
                    s['orig_correct'] += 1

                # 注入并重新 forward
                inter._source_activations = src_acts
                inter.set_intervention(l_target, source_layer, pos)

                inter.hm.layer_activations = [None] * L
                with torch.no_grad():
                    new_logits = inter.hm.model(
                        input_ids=input_ids, attention_mask=attn,
                        output_hidden_states=False, return_dict=True
                    ).logits
                inter.clear_intervention()

                # 新的预测
                new_logits_at = new_logits[0, pos]
                new_probs = F.softmax(new_logits_at, dim=-1)
                new_correct_logit = new_logits_at[correct_id].item()
                new_correct_prob = new_probs[correct_id].item()
                new_rank = (new_logits_at > new_correct_logit).sum().item()

                # 变化量
                rank_change = new_rank - orig_rank  # 负值=改善
                prob_change = new_correct_prob - orig_correct_prob
                logit_change = new_correct_logit - orig_correct_logit

                s['rank_changes'].append(rank_change)
                s['prob_changes'].append(prob_change)
                s['logit_changes'].append(logit_change)
                s['orig_ranks'].append(orig_rank)
                s['inter_ranks'].append(new_rank)

    # 汇总
    summary = {}
    for l in range(L - 1):
        s = stats[l]
        n = len(s['rank_changes'])
        if n == 0:
            continue
        rank_improv = np.mean(s['rank_changes'])
        prob_improv = np.mean(s['prob_changes'])
        logit_improv = np.mean(s['logit_changes'])
        orig_pct = s['orig_correct'] / max(s['total_positions'], 1) * 100
        # 干预后正确率（rank=0 的比例）
        inter_correct = sum(1 for r in s['inter_ranks'] if r == 0)
        inter_pct = inter_correct / max(n, 1) * 100

        summary[l] = {
            'n': n,
            'rank_improv': rank_improv,
            'prob_improv': prob_improv,
            'logit_improv': logit_improv,
            'orig_accuracy': orig_pct,
            'inter_accuracy': inter_pct,
            'accuracy_change': inter_pct - orig_pct
        }

    return summary


def print_summary(summary: dict, hm):
    """打印评估结果"""
    L = max(summary.keys()) + 1

    print(f"\n{'='*80}")
    print(f"L27 → 各目标层 注入性能评估")
    print(f"{'='*80}")
    print(f"{'目标':>4} | {'样本数':>6} | {'正确率(原)':>8} | {'正确率(新)':>8} | {'正确率Δ':>8} | {'排名Δ':>8} | {'概率Δ':>8} | {'LogitΔ':>8}")
    print("-" * 80)

    # 按 rank_improv 排序（负值越大的在前面，即改善越大的）
    sorted_layers = sorted(summary.items(), key=lambda x: x[1]['rank_improv'])

    for l, s in sorted_layers:
        arrow = '⬆' if s['rank_improv'] < 0 else ('⬇' if s['rank_improv'] > 0 else '─')
        acc_arrow = '📈' if s['accuracy_change'] > 0 else ('📉' if s['accuracy_change'] < 0 else '')
        print(f"  L{l:2d} | {s['n']:6d} | {s['orig_accuracy']:7.1f}% | {s['inter_accuracy']:7.1f}% | "
              f"{s['accuracy_change']:+6.2f}% {acc_arrow} | "
              f"{s['rank_improv']:+6.2f} {arrow} | "
              f"{s['prob_improv']:+7.4f} | {s['logit_improv']:+7.2f}")

    # 最佳改善/最差影响层
    all_rank_improv = [s['rank_improv'] for s in summary.values()]
    all_acc_change = [s['accuracy_change'] for s in summary.values()]
    best_idx = np.argmin(all_rank_improv)
    worst_idx = np.argmax(all_rank_improv)

    # 把 key 按 rank_improv 排序
    items = sorted(summary.items(), key=lambda x: x[1]['rank_improv'])
    best_layer, best_s = items[0]
    worst_layer, worst_s = items[-1]

    print(f"\n{'='*80}")
    print("结论与分析")
    print(f"{'='*80}")
    print(f"  最佳改善层: L{best_layer} (排名改善 {best_s['rank_improv']:.2f}, 概率 +{best_s['prob_improv']:.4f})")
    print(f"  最差影响层: L{worst_layer} (排名恶化 {worst_s['rank_improv']:.2f}, 概率 {worst_s['prob_improv']:.4f})")

    # 所有层的平均
    avg_rank = np.mean(all_rank_improv)
    avg_prob = np.mean([s['prob_improv'] for s in summary.values()])
    avg_acc_change = np.mean(all_acc_change)
    print(f"\n  平均: 排名Δ = {avg_rank:+.2f}, 概率Δ = {avg_prob:+.6f}, 正确率Δ = {avg_acc_change:+.2f}%")

    # 有多少层改善了
    improved = sum(1 for s in summary.values() if s['rank_improv'] < 0)
    worsened = sum(1 for s in summary.values() if s['rank_improv'] > 0)
    unchanged = sum(1 for s in summary.values() if s['rank_improv'] == 0)
    print(f"  改善: {improved}层, 恶化: {worsened}层, 不变: {unchanged}层")


if __name__ == "__main__":
    t0 = time.time()
    set_seed(42)

    print("=" * 80)
    print("后→前注入性能评估")
    print("=" * 80)

    hm = HookedModel(local_files_only=True)

    # 测试文本集合
    texts = [
        "中国的首都是北京,它是一个拥有悠久历史的城市。",
        "地球围绕太阳公转,这是万有引力作用的结果。",
        "人工智能正在改变人类的生活方式。",
        "太阳从东方升起,这是自然规律。",
    ]

    print(f"\n文本数: {len(texts)}")

    summary = evaluate_intervention_performance(hm, texts, source_layer=27)
    print_summary(summary, hm)

    elapsed = time.time() - t0
    print(f"\n总耗时: {elapsed:.1f}s ({(elapsed/60):.1f}min)")
