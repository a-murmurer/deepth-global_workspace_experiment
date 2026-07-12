"""
validate_vjp_vs_broadcast.py -- VJP norm 与广播源效果的关联验证

核心问题: VJP-J_l norm 大的层，当作广播源时
对下游层的排名改善是否也更大？

策略:
  1. 加载已有的 jlens_16dir.pt
  2. 按 J_l norm 选出: 高norm层(源候选)、中norm层、低norm层
  3. 对每组候选层分别做加法广播 (broadcast_search)
  4. 比较: norm高低 vs 排名改善大小

预期: 如果 VJP norm 真的是"广播源"标志，
      则高norm层作为广播源时排名改善应好于中/低norm层。
"""

import torch
import torch.nn.functional as F
import numpy as np
import sys, os, time, json

sys.path.insert(0, os.path.dirname(__file__))
from deepth import HookedModel, set_seed
from broadcast_search import BroadcastBypass, evaluate_broadcast


def load_jlens(path: str):
    """加载 J_lens 并返回每层的 norm 和排序"""
    jlens = torch.load(path, map_location='cpu')
    L = jlens.shape[0]
    norms = [jlens[l].norm().item() for l in range(L)]
    diff_from_I = [(jlens[l] - torch.eye(1536)).norm().item() for l in range(L)]
    return jlens, norms, diff_from_I


def get_candidate_layers(norms: list, n_high: int = 3, n_mid: int = 2, n_low: int = 2):
    """
    按 norm 选出候选层。
    跳过 L0-L1(早期norm异常大可能是链式法则累积)和 L26-L27(太接近输出)。
    """
    lo = 2    # 跳过 L0-L1
    hi = 26   # 跳过 L27

    # 对 lo..hi 排名
    indices = list(range(lo, hi + 1))
    indices.sort(key=lambda i: norms[i], reverse=True)

    high_norm = indices[:n_high]
    low_norm = indices[-n_low:]
    # 中间层: 去掉两头，取中间
    mid_indices = indices[n_high:-n_low]
    if len(mid_indices) >= n_mid:
        step = max(1, len(mid_indices) // n_mid)
        mid_norm = mid_indices[::step][:n_mid]
    else:
        mid_norm = mid_indices

    return {
        'high_norm': {'layers': high_norm, 'label': '高VJP norm'},
        'mid_norm':  {'layers': mid_norm,  'label': '中VJP norm'},
        'low_norm':  {'layers': low_norm,  'label': '低VJP norm'},
    }


def run_validation(hm, texts, jlens, norms, alpha=0.05):
    """
    对每组候选层运行 broadcast_search 并汇总结果。
    """
    bc = BroadcastBypass(hm)
    candidates = get_candidate_layers(norms)
    
    all_results = {}
    
    for group_key, group_info in candidates.items():
        print(f"\n{'='*60}")
        print(f"组: {group_info['label']} (层: {group_info['layers']})")
        print(f"{'='*60}")
        
        for l_src in group_info['layers']:
            # 广播到下游所有层
            target_layers = list(range(l_src + 1, hm.num_layers - 1))
            # 如果目标层太多，采样
            if len(target_layers) > 6:
                step = max(1, len(target_layers) // 6)
                target_layers = target_layers[::step]
            
            t_start = time.time()
            r = evaluate_broadcast(hm, texts, bc, l_src, alpha, target_layers, verbose=False)
            elapsed = time.time() - t_start
            
            key = f"L{l_src}"
            all_results[key] = {
                'l_src': l_src,
                'group': group_info['label'],
                'jnorm': norms[l_src],
                'n_targets': len(target_layers),
                'orig_accuracy': r['orig_accuracy'] if r else None,
                'bc_accuracy': r['bc_accuracy'] if r else None,
                'accuracy_delta': r['accuracy_delta'] if r else None,
                'rank_improv': r['rank_improv'] if r else None,
                'prob_improv': r['prob_improv'] if r else None,
                'logit_improv': r['logit_improv'] if r else None,
                'n': r['n'] if r else 0,
                'elapsed': elapsed,
            }
            
            if r:
                print(f"  L{l_src:2d} (Jnorm={norms[l_src]:.0f}): "
                      f"排名Δ {r['rank_improv']:+6.2f} | "
                      f"正确率 {r['orig_accuracy']:5.1f}%→{r['bc_accuracy']:5.1f}% | "
                      f"正确率Δ {r['accuracy_delta']:+5.2f}% | "
                      f"耗时 {elapsed:.0f}s")
            else:
                print(f"  L{l_src:2d}: 无数据")
    
    return all_results


def print_summary(all_results, norms):
    print(f"\n{'='*70}")
    print(f"VJP norm vs 广播源效果 — 关联总结")
    print(f"{'='*70}")
    print(f"{'源层':>4} | {'Jnorm':>8} | {'组别':<14} | {'排名Δ':>8} | {'正确率Δ':>8} | {'耗时':>6}")
    print("-" * 70)
    
    items = sorted(all_results.items(), key=lambda x: x[1]['jnorm'], reverse=True)
    for key, r in items:
        arrow = '⬆' if r['rank_improv'] < 0 else ('⬇' if r['rank_improv'] > 0 else '─')
        print(f"  L{r['l_src']:2d} | {r['jnorm']:8.0f} | {r['group']:<14} | "
              f"{r['rank_improv']:+6.2f} {arrow} | "
              f"{r['accuracy_delta']:+6.2f}% | {r['elapsed']:5.0f}s")
    
    # 相关性分析
    rank_improves = [r['rank_improv'] for r in all_results.values()]
    jnorms = [r['jnorm'] for r in all_results.values()]
    if len(jnorms) > 1:
        corr = np.corrcoef(jnorms, rank_improves)[0, 1]
        print(f"\n相关性系数 (Jnorm × 排名Δ) = {corr:.4f}")
        if corr < -0.3:
            print("→ 负相关！Jnorm越高→排名改善越大 ✅ (支持'广播源假说')")
        elif corr > 0.3:
            print("→ 正相关！Jnorm越高→排名越差 ❌ (不支持'广播源假说')")
        else:
            print("→ 无明显相关 (需要更多数据或更大的方向数)")
    
    # 分组平均
    groups = {}
    for r in all_results.values():
        g = r['group']
        if g not in groups:
            groups[g] = {'norm': [], 'rank_improv': [], 'acc_delta': []}
        groups[g]['norm'].append(r['jnorm'])
        groups[g]['rank_improv'].append(r['rank_improv'])
        groups[g]['acc_delta'].append(r['accuracy_delta'])
    
    print(f"\n{'='*40}")
    print(f"分组平均:")
    for g, s in groups.items():
        print(f"  {g:<14}: Jnorm={np.mean(s['norm']):.0f} "
              f"排名Δ={np.mean(s['rank_improv']):+.2f} "
              f"正确率Δ={np.mean(s['acc_delta']):+.2f}%")


if __name__ == "__main__":
    t0 = time.time()
    set_seed(42)

    print("=" * 80)
    print("VJP norm vs 广播源效果 — 关联验证")
    print("=" * 80)

    # 加载 VJP 数据
    jlens_path = os.path.join(os.path.dirname(__file__), 'outputs16', 'jlens_16dir.pt')
    jlens, norms, diffs = load_jlens(jlens_path)
    print(f"\nJ_lens 已加载: {jlens.shape}")
    
    # 打印 norm 排名
    print(f"\nJ_l norm 排名 (L2-L26):")
    ranked = sorted([(l, norms[l]) for l in range(2, 27)], key=lambda x: x[1], reverse=True)
    for rank, (l, n) in enumerate(ranked, 1):
        print(f"  #{rank:2d} L{l:2d} = {n:.0f}")
    
    # 加载模型
    hm = HookedModel(local_files_only=True)
    
    # 测试文本
    texts = [
        "中国的首都是北京,它是一个拥有悠久历史的城市。",
        "地球围绕太阳公转,这是万有引力作用的结果。",
        "人工智能正在改变人类的生活方式。",
        "太阳从东方升起,这是自然规律。",
        "清华大学的校训是自强不息,厚德载物。",
    ]

    ALPHA = 0.05
    print(f"\n文本数: {len(texts)}, 广播强度 alpha = {ALPHA}")

    # 运行验证
    all_results = run_validation(hm, texts, jlens, norms, alpha=ALPHA)
    
    # 打印总结
    print_summary(all_results, norms)

    # 保存结果
    output_path = os.path.join(os.path.dirname(__file__), 'outputs', 'vjp_broadcast_validation.json')
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存到: {output_path}")

    elapsed = time.time() - t0
    print(f"\n总耗时: {elapsed:.1f}s ({(elapsed/60):.1f}min)")
