#!/usr/bin/env python3
"""
dual_supplement.py — 双源补充实验（5段文本，轻量快速）

实验内容：
1. α配比扫描（L12+L13, SVD-k4）
2. k值对比（L12+L13, α=0.05）
3. 同源双倍对照
4. 不同类型源验证（同层区 vs 跨层区，L10正确率最佳）
"""

import torch, numpy as np, json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from deepth import HookedModel, set_seed
from dual_source_broadcast_v2 import DualSourceBroadcastBypass, evaluate_dual, scan_alpha_pair

t0 = time.time()
set_seed(42)

PRIMARY, SECONDARY, K, ALPHA = 12, 13, 4, 0.05

hm = HookedModel(local_files_only=True)
jlens = torch.load('outputs16/jlens_16dir.pt', map_location='cpu')
bc_dual = DualSourceBroadcastBypass(hm, jlens)

# 取前5段文本
all_texts = [l.strip() for l in open('test_texts.txt') if l.strip()]
texts = all_texts[:5]
print(f"文本数: {len(texts)}（5段轻量版）", flush=True)

results = {}

# ── 0. 单源基准 ──
print(f"\n{'='*60}", flush=True)
print("实验 0: 单源基准 (L12)", flush=True)
print(f"{'='*60}", flush=True)
r12 = evaluate_dual(hm, texts, bc_dual, src1=PRIMARY, src2=SECONDARY,
                     alpha1=ALPHA, alpha2=0, k1=K, k2=K, mode='source1_only')
print(f"  L12 α=0.05: rank={r12['rank_improv']:+6.1f}  acc={r12['accuracy_delta']:+.2f}%", flush=True)

r13 = evaluate_dual(hm, texts, bc_dual, src1=PRIMARY, src2=SECONDARY,
                     alpha1=0, alpha2=ALPHA, k1=K, k2=K, mode='source2_only')
print(f"  L13 α=0.05: rank={r13['rank_improv']:+6.1f}  acc={r13['accuracy_delta']:+.2f}%", flush=True)

r_both = evaluate_dual(hm, texts, bc_dual, src1=PRIMARY, src2=SECONDARY,
                        alpha1=ALPHA, alpha2=ALPHA, k1=K, k2=K, mode='sum')
print(f"  L12+L13:    rank={r_both['rank_improv']:+6.1f}  acc={r_both['accuracy_delta']:+.2f}%", flush=True)
results['baseline'] = {'r12': r12, 'r13': r13, 'both': r_both}

# ── 1. α配比扫描 ──
print(f"\n{'='*60}", flush=True)
print("实验 1: α配比扫描 (L12+L13, SVD-k4)", flush=True)
print(f"{'='*60}", flush=True)
sys.stdout.flush()

alphas = [(0.02, 0.02), (0.05, 0.05), (0.10, 0.10), (0.20, 0.20),
          (0.05, 0.10), (0.10, 0.05), (0.02, 0.05), (0.05, 0.02)]
alpha_results = []
for a1, a2 in alphas:
    mode = 'source2_only' if a1 == 0 else ('source1_only' if a2 == 0 else 'sum')
    r = evaluate_dual(hm, texts, bc_dual, src1=PRIMARY, src2=SECONDARY,
                      alpha1=a1, alpha2=a2, k1=K, k2=K, mode=mode)
    if r:
        alpha_results.append({'alpha1': a1, 'alpha2': a2, 'rank': r['rank_improv'],
                              'acc': r['accuracy_delta']})
        print(f"  α1={a1:.3f} α2={a2:.3f} sum  rank={r['rank_improv']:+6.1f}  acc={r['accuracy_delta']:+.2f}%", flush=True)
results['alpha_scan'] = alpha_results

# ── 2. k值对比 ──
print(f"\n{'='*60}", flush=True)
print("实验 2: k值对比 (L12+L13, α=0.05)", flush=True)
print(f"{'='*60}", flush=True)
sys.stdout.flush()
k_results = []
for kv in [4, 8, 16, 32]:
    r = evaluate_dual(hm, texts, bc_dual, src1=PRIMARY, src2=SECONDARY,
                      alpha1=ALPHA, alpha2=ALPHA, k1=kv, k2=kv, mode='sum')
    if r:
        k_results.append({'k': kv, 'rank': r['rank_improv'], 'acc': r['accuracy_delta']})
        print(f"  k={kv:2d}: rank={r['rank_improv']:+6.1f}  acc={r['accuracy_delta']:+.2f}%", flush=True)
results['k_scan'] = k_results

# ── 3. 同源双倍对照 ──
print(f"\n{'='*60}", flush=True)
print("实验 3: 同源双倍对照 (L12+L12 vs L12 α×2)", flush=True)
print(f"{'='*60}", flush=True)
sys.stdout.flush()
r_same = evaluate_dual(hm, texts, bc_dual, src1=PRIMARY, src2=PRIMARY,
                        alpha1=ALPHA, alpha2=ALPHA, k1=K, k2=K, mode='sum')
r_double = evaluate_dual(hm, texts, bc_dual, src1=PRIMARY, src2=SECONDARY,
                          alpha1=ALPHA*2, alpha2=0, k1=K, k2=K, mode='source1_only')
print(f"  L12+L12 (双份同源):  rank={r_same['rank_improv']:+6.1f}  acc={r_same['accuracy_delta']:+.2f}%", flush=True)
print(f"  L12 单源α=0.10:     rank={r_double['rank_improv']:+6.1f}  acc={r_double['accuracy_delta']:+.2f}%", flush=True)
results['self_compare'] = {'same_dual': r_same, 'single_double': r_double}

# ── 4. L10 辅源深度验证 ──
print(f"\n{'='*60}", flush=True)
print("实验 4: L10 辅源验证 (之前 acc=+1.21% 最高)", flush=True)
print(f"{'='*60}", flush=True)
sys.stdout.flush()
for src2 in [10, 8, 15]:
    for a2 in [0.02, 0.05, 0.10]:
        r = evaluate_dual(hm, texts, bc_dual, src1=PRIMARY, src2=src2,
                          alpha1=ALPHA, alpha2=a2, k1=K, k2=K, mode='sum')
        print(f"  L12(α={ALPHA})+L{src2}(α={a2:.3f}): rank={r['rank_improv']:+6.1f}  acc={r['accuracy_delta']:+.2f}%", flush=True)

# ── 5. L10+L2 等非L13区域验证 ──
print(f"\n{'='*60}", flush=True)
print("实验 5: 其他双源组合对比", flush=True)
print(f"{'='*60}", flush=True)
sys.stdout.flush()
for src2 in [2, 5, 20]:
    r = evaluate_dual(hm, texts, bc_dual, src1=PRIMARY, src2=src2,
                      alpha1=ALPHA, alpha2=ALPHA, k1=K, k2=K, mode='sum')
    print(f"  L12+L{src2}: rank={r['rank_improv']:+6.1f}  acc={r['accuracy_delta']:+.2f}%", flush=True)

# ── 保存结果 ──
with open('outputs/dual_supplement_results.json', 'w') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\n总耗时: {time.time()-t0:.0f}s", flush=True)
print("结果已保存: outputs/dual_supplement_results.json", flush=True)
