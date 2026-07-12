"""
alpha_scan_broadcast.py -- α 参数扫描

固定: 广播源 L15, 广播方式 SVD-k4
扫描: α ∈ [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]

目标: 找到排名改善最大且正确率不降或微涨的 α 值。
同时扫描 L15+SVD-k8, L15+简单加法 作为对比。
"""

import torch
import torch.nn.functional as F
import numpy as np
import sys, os, time, json
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from deepth import HookedModel, set_seed
from broadcast_search import BroadcastBypass, evaluate_broadcast
from validate_svd_weighted_broadcast import SVDWeightedBroadcastBypass, evaluate_svd_broadcast


def scan_alpha(hm, texts, jlens, l_src=15, alphas=None, target_layers=None):
    """对指定源层扫描多个 α 值"""

    if alphas is None:
        alphas = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
    if target_layers is None:
        target_layers = list(range(l_src + 1, hm.num_layers - 1))
        if len(target_layers) > 6:
            step = max(1, len(target_layers) // 6)
            target_layers = target_layers[::step]

    bc_simple = BroadcastBypass(hm)
    bc_svd = SVDWeightedBroadcastBypass(hm, jlens)
    
    # 预计算 SVD
    print(f"  预计算 SVD (L{l_src}) ...")
    for k in [4, 8]:
        bc_svd._get_projector(l_src, k)
    
    results = defaultdict(list)

    for alpha in alphas:
        # --- 简单加法 ---
        t0 = time.time()
        r_s = evaluate_broadcast(hm, texts, bc_simple, l_src, alpha, target_layers, verbose=False)
        ts = time.time() - t0
        
        # --- SVD-k4 ---
        t0 = time.time()
        r_k4 = evaluate_svd_broadcast(hm, texts, bc_svd, l_src, alpha, target_layers, k=4)
        tk4 = time.time() - t0
        
        # --- SVD-k8 ---
        t0 = time.time()
        r_k8 = evaluate_svd_broadcast(hm, texts, bc_svd, l_src, alpha, target_layers, k=8)
        tk8 = time.time() - t0

        results[alpha] = {
            'simple': {
                'rank_improv': r_s['rank_improv'] if r_s else None,
                'accuracy_delta': r_s['accuracy_delta'] if r_s else None,
                'orig_accuracy': r_s['orig_accuracy'] if r_s else None,
                'bc_accuracy': r_s['bc_accuracy'] if r_s else None,
                'prob_improv': r_s['prob_improv'] if r_s else None,
                'logit_improv': r_s['logit_improv'] if r_s else None,
                'rank_std': r_s['rank_std'] if r_s else None,
                'elapsed': ts,
            },
            'svd_k4': {
                'rank_improv': r_k4['rank_improv'] if r_k4 else None,
                'accuracy_delta': r_k4['accuracy_delta'] if r_k4 else None,
                'orig_accuracy': r_k4['orig_accuracy'] if r_k4 else None,
                'bc_accuracy': r_k4['bc_accuracy'] if r_k4 else None,
                'prob_improv': r_k4['prob_improv'] if r_k4 else None,
                'logit_improv': r_k4['logit_improv'] if r_k4 else None,
                'rank_std': r_k4['rank_std'] if r_k4 else None,
                'pct_improved': r_k4['pct_rank_improved'] if r_k4 else None,
                'elapsed': tk4,
            },
            'svd_k8': {
                'rank_improv': r_k8['rank_improv'] if r_k8 else None,
                'accuracy_delta': r_k8['accuracy_delta'] if r_k8 else None,
                'orig_accuracy': r_k8['orig_accuracy'] if r_k8 else None,
                'bc_accuracy': r_k8['bc_accuracy'] if r_k8 else None,
                'prob_improv': r_k8['prob_improv'] if r_k8 else None,
                'logit_improv': r_k8['logit_improv'] if r_k8 else None,
                'rank_std': r_k8['rank_std'] if r_k8 else None,
                'pct_improved': r_k8['pct_rank_improved'] if r_k8 else None,
                'elapsed': tk8,
            },
        }

        r_s_display = f"排名Δ{r_s['rank_improv']:+6.1f} 正确率{r_s['accuracy_delta']:+5.2f}%" if r_s else "N/A"
        r_k4_display = f"排名Δ{r_k4['rank_improv']:+6.1f} 正确率{r_k4['accuracy_delta']:+5.2f}%" if r_k4 else "N/A"
        r_k8_display = f"排名Δ{r_k8['rank_improv']:+6.1f} 正确率{r_k8['accuracy_delta']:+5.2f}%" if r_k8 else "N/A"
        
        print(f"  α={alpha:s}:" if isinstance(alpha, str) else f"  α={alpha:.4f}:")
        print(f"    简单: {r_s_display}")
        print(f"    k4:   {r_k4_display}")
        print(f"    k8:   {r_k8_display}")

    return dict(results)


if __name__ == "__main__":
    t0 = time.time()
    set_seed(42)

    L_SRC = 15
    ALPHAS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]

    print("=" * 80)
    print(f"α 参数扫描 — 广播源 L{L_SRC}")
    print("=" * 80)

    jlens_path = os.path.join(os.path.dirname(__file__), 'outputs16', 'jlens_16dir.pt')
    jlens = torch.load(jlens_path, map_location='cpu')
    norms = [jlens[l].norm().item() for l in range(jlens.shape[0])]

    hm = HookedModel(local_files_only=True)

    texts = [
        "中国的首都是北京,它是一个拥有悠久历史的城市。",
        "地球围绕太阳公转,这是万有引力作用的结果。",
        "人工智能正在改变人类的生活方式。",
        "太阳从东方升起,这是自然规律。",
        "清华大学的校训是自强不息,厚德载物。",
    ]

    print(f"\n广播源: L{L_SRC} (Jnorm={norms[L_SRC]:.0f})")
    print(f"扫描范围: {ALPHAS}")
    print(f"文本数: {len(texts)}")

    results = scan_alpha(hm, texts, jlens, l_src=L_SRC, alphas=ALPHAS)

    # 打印表格
    print(f"\n{'='*100}")
    print(f"α 扫描总结 (L{L_SRC})")
    print(f"{'='*100}")
    print(f"{'α':>6} | {'方法':<8} | {'排名Δ':>8} | {'准确率':>5}→{'':>5} | {'Δ':>6} | {'概率Δ':>8} | {'logitΔ':>8}")
    print("-" * 100)

    for alpha in ALPHAS:
        r = results[alpha]
        for method in ['simple', 'svd_k4', 'svd_k8']:
            d = r[method]
            if d['rank_improv'] is None:
                continue
            print(f"  {alpha:5s} | {method:<8} | "
                  f"{d['rank_improv']:+6.1f} | "
                  f"{d['orig_accuracy']:5.1f}→{d['bc_accuracy']:5.1f} | "
                  f"{d['accuracy_delta']:+5.2f}% | "
                  f"{d['prob_improv']*10000:+7.4f}% | "
                  f"{d['logit_improv']:+7.4f}")

    # 保存
    output_path = os.path.join(os.path.dirname(__file__), 'outputs', 'alpha_scan_L15.json')
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存: {output_path}")

    elapsed = time.time() - t0
    print(f"\n总耗时: {elapsed:.1f}s ({(elapsed/60):.1f}min)")
