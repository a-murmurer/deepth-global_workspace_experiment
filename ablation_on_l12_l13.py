#!/usr/bin/env python3
"""L12+L13 双源消融与 alpha 扫描"""
import torch, torch.nn.functional as F, numpy as np, json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from deepth import HookedModel, set_seed
from broadcast_search import BroadcastBypass, evaluate_broadcast
from validate_svd_weighted_broadcast import SVDWeightedBroadcastBypass
from dual_source_broadcast_v2 import DualSourceBroadcastBypass, evaluate_dual, scan_alpha_pair, ablation_dual

t0 = time.time()
set_seed(42)
PRIMARY, SECONDARY, K, ALPHA = 12, 13, 4, 0.05

hm = HookedModel(local_files_only=True)
jlens = torch.load('outputs16/jlens_16dir.pt', map_location='cpu')
bc_dual = DualSourceBroadcastBypass(hm, jlens)
texts = [l.strip() for l in open('test_texts.txt') if l.strip()]

# 消融: source1_only / source2_only / sum
print("=== 消融 L12+L13 (SVD-k4, alpha=0.05) ===")
for mode in ['source1_only', 'source2_only', 'sum']:
    r = evaluate_dual(hm, texts, bc_dual,
                      src1=PRIMARY, src2=SECONDARY,
                      alpha1=ALPHA, alpha2=ALPHA,
                      k1=K, k2=K, mode=mode)
    print(f"  {mode:15s}: rank={r['rank_improv']:+6.1f}  acc={r['accuracy_delta']:+.2f}%")

# alpha 组合
print("\n=== Alpha 组合扫描 L12+L13 (SVD-k4) ===")
scan_alpha_pair(hm, texts, bc_dual, src1=PRIMARY, src2=SECONDARY, k1=K, k2=K)

# k 值对比
print("\n=== k 值对比 L12+L13 (alpha=0.05) ===")
for k_val in [4, 8, 16, 32]:
    r = evaluate_dual(hm, texts, bc_dual,
                      src1=PRIMARY, src2=SECONDARY,
                      alpha1=ALPHA, alpha2=ALPHA,
                      k1=k_val, k2=k_val, mode='sum')
    print(f"  k={k_val:2d}: rank={r['rank_improv']:+6.1f}  acc={r['accuracy_delta']:+.2f}%")

# 自对照: 双份同源
print("\n=== 自对照 ===")
r_12_only = evaluate_dual(hm, texts, bc_dual, src1=PRIMARY, src2=PRIMARY,
                           alpha1=ALPHA, alpha2=0, k1=K, k2=K, mode='source1_only')
r_12_double = evaluate_dual(hm, texts, bc_dual, src1=PRIMARY, src2=PRIMARY,
                             alpha1=ALPHA*2, alpha2=0, k1=K, k2=K, mode='source1_only')
r_12_same = evaluate_dual(hm, texts, bc_dual, src1=PRIMARY, src2=PRIMARY,
                           alpha1=ALPHA, alpha2=ALPHA, k1=K, k2=K, mode='sum')
print(f"  L12 单源 alpha=0.05:  rank={r_12_only['rank_improv']:+6.1f}  acc={r_12_only['accuracy_delta']:+.2f}%")
print(f"  L12 单源 alpha=0.10:  rank={r_12_double['rank_improv']:+6.1f}  acc={r_12_double['accuracy_delta']:+.2f}%")
print(f"  L12+L12 双份同源:     rank={r_12_same['rank_improv']:+6.1f}  acc={r_12_same['accuracy_delta']:+.2f}%")

print(f"\n总耗时: {time.time()-t0:.0f}s")
