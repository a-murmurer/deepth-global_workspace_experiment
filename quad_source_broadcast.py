#!/usr/bin/env python3
"""
quad_source_broadcast.py — L10~L13 四源联合广播

将 L10, L11, L12, L13 的 SVD 投影并行叠加到后续层。
尝试调节 k, α 寻找最佳配置。

纯探索性实验，结果无论优劣都写入报告尾部。
"""

import torch, numpy as np, json, os, sys, time, itertools
sys.path.insert(0, os.path.dirname(__file__))
from deepth import HookedModel, set_seed
from dual_source_broadcast_v2 import DualSourceBroadcastBypass, evaluate_dual

t0 = time.time()
set_seed(42)

# 四源: L10~L13
QUAD_SOURCES = [10, 11, 12, 13]
DEFAULT_K = 4
DEFAULT_ALPHA = 0.05

hm = HookedModel(local_files_only=True)
jlens_path = os.path.join(os.path.dirname(__file__), 'outputs', 'jlens_16dir.pt')
jlens = torch.load(jlens_path, map_location='cpu')
bc = DualSourceBroadcastBypass(hm, jlens)

all_texts = [l.strip() for l in open('test_texts.txt') if l.strip()]
texts = all_texts[:5]
print(f"文本数: {len(texts)}（5段）", flush=True)

# 预生成所有 SVD 投影器
print("\n预生成四源 SVD 投影器...", flush=True)
for src in QUAD_SOURCES:
    for k in [4, 8]:
        bc._get_projector(src, k)
print("完成", flush=True)

# ── QuadSourceBroadcastBypass: 四源累加广播 ──
class QuadSourceBroadcastBypass(DualSourceBroadcastBypass):
    def __init__(self, hooked_model, jlens):
        super().__init__(hooked_model, jlens)
        self._source_acts = []  # list of tensors

    def capture_quad(self, input_ids, attention_mask=None):
        baseline_acts, baseline_logits = self.forward_baseline(input_ids, attention_mask)
        seq_len = baseline_acts.shape[2]
        return baseline_acts, baseline_logits, seq_len

    def set_quad_broadcast(self, sources, target_layers,
                           alphas, ks):
        self.clear_broadcast()
        for l_tgt in target_layers:
            P_handlers = []
            def make_4way_hook(l_tgt, srcs, acts_list, P_list, a_list):
                def pre_hook(module, args):
                    hidden_states = args[0] if isinstance(args, (list, tuple)) else args
                    bs, seq, hd = hidden_states.shape
                    signal = torch.zeros(hd, dtype=hidden_states.dtype, device=hidden_states.device)
                    for s, acts, P, a in zip(srcs, acts_list, P_list, a_list):
                        s_vec = acts[:seq].to(torch.float32)
                        proj = (s_vec @ P.T).to(signal.dtype)
                        signal = signal + a * proj[:seq]
                    h_new = hidden_states + signal.unsqueeze(0)
                    return (h_new,) + args[1:] if isinstance(args, tuple) and len(args) > 1 else (h_new,)
                return pre_hook
            handle = self.hm.model.model.layers[l_tgt].register_forward_pre_hook(
                make_4way_hook(l_tgt, sources, self._source_acts,
                               [bc._get_projector(s, k) for s, k in zip(sources, ks)],
                               alphas)
            )
            self._handles.append(handle)

    def quad_broadcast(self, input_ids, attention_mask=None,
                       sources=QUAD_SOURCES,
                       alphas=None, ks=None,
                       target_layers=None):
        if alphas is None:
            alphas = [0.05] * len(sources)
        if ks is None:
            ks = [4] * len(sources)
        baseline_acts, baseline_logits, seq_len = self.capture_quad(input_ids, attention_mask)
        self._source_acts = []
        for i, src in enumerate(sources):
            self._source_acts.append(baseline_acts[src, 0, :seq_len].detach().to(torch.float32))
        if target_layers is None:
            target_layers = list(range(max(sources) + 1, self.L - 1))
        self.set_quad_broadcast(sources, target_layers, alphas, ks)
        self.hm.layer_activations = [None] * self.L
        with torch.no_grad():
            bc_logits = self.hm.model(
                input_ids=input_ids, attention_mask=attention_mask,
                output_hidden_states=False, return_dict=True
            ).logits
        self.clear_broadcast()
        return baseline_logits, bc_logits, baseline_acts


def evaluate_quad(hm, texts, bc_quad, sources, alphas, ks):
    from dual_source_broadcast_v2 import evaluate_dual as _dummy
    import torch.nn.functional as F
    import numpy as np
    all_rank_changes = []
    total, orig_correct, new_correct = 0, 0, 0
    for text in texts:
        tokens = hm.tokenize(text, max_length=64)
        input_ids = tokens['input_ids'].to(hm.device)
        attn = tokens['attention_mask'].to(hm.device)
        seq_len = int(attn.sum().item())
        bl, bcl, acts = bc_quad.quad_broadcast(input_ids, attn, sources, alphas, ks)
        for pos in range(seq_len - 1):
            cid = input_ids[0, pos + 1].item()
            orig_log = bl[0, pos]
            bc_log = bcl[0, pos]
            orig_correct += (orig_log.argmax().item() == cid)
            new_correct += (bc_log.argmax().item() == cid)
            orank = int((orig_log > orig_log[cid]).sum().item())
            brank = int((bc_log > bc_log[cid]).sum().item())
            all_rank_changes.append(brank - orank)
            total += 1
    if total == 0:
        return None
    return {
        'n': total,
        'orig_accuracy': orig_correct / total * 100,
        'bc_accuracy': new_correct / total * 100,
        'accuracy_delta': (new_correct - orig_correct) / total * 100,
        'rank_improv': np.mean(all_rank_changes),
        'rank_std': np.std(all_rank_changes) if len(all_rank_changes) > 1 else 0,
        'config': {
            'sources': sources,
            'alphas': alphas,
            'ks': ks,
        }
    }


bc_quad = QuadSourceBroadcastBypass(hm, jlens)

results = {}
sources_str = '+'.join([f'L{s}' for s in QUAD_SOURCES])

# ── 实验1: 等权四源 (k=4, α=0.05) ──
print(f"\n{'='*60}", flush=True)
print(f"四源实验 1: 等权 {sources_str}", flush=True)
print(f"  k=4, α=0.05 for all", flush=True)
print(f"{'='*60}", flush=True)
sys.stdout.flush()
r1 = evaluate_quad(hm, texts, bc_quad, QUAD_SOURCES,
                   alphas=[0.05]*4, ks=[4]*4)
if r1:
    print(f"  四源等权: rank={r1['rank_improv']:+6.1f}  acc={r1['accuracy_delta']:+.2f}%  "
          f"({r1['orig_accuracy']:.1f}% -> {r1['bc_accuracy']:.1f}%)", flush=True)
    results['equal_weight'] = r1

# ── 实验2: 降低 α 到四分之一 ──
print(f"\n{'='*60}", flush=True)
print(f"四源实验 2: 分权 α=0.0125 (0.05/4)", flush=True)
print(f"{'='*60}", flush=True)
sys.stdout.flush()
r2 = evaluate_quad(hm, texts, bc_quad, QUAD_SOURCES,
                   alphas=[0.0125]*4, ks=[4]*4)
if r2:
    print(f"  四源 α/4:  rank={r2['rank_improv']:+6.1f}  acc={r2['accuracy_delta']:+.2f}%", flush=True)
    results['quarter_alpha'] = r2

# ── 实验3: k=8 ──
print(f"\n{'='*60}", flush=True)
print(f"四源实验 3: k=8, α=0.05", flush=True)
print(f"{'='*60}", flush=True)
sys.stdout.flush()
r3 = evaluate_quad(hm, texts, bc_quad, QUAD_SOURCES,
                   alphas=[0.05]*4, ks=[8]*4)
if r3:
    print(f"  四源 k=8:   rank={r3['rank_improv']:+6.1f}  acc={r3['accuracy_delta']:+.2f}%", flush=True)
    results['k8'] = r3

# ── 实验4: k=8, 分权 α=0.05/4 ──
print(f"\n{'='*60}", flush=True)
print(f"四源实验 4: k=8, α=0.0125", flush=True)
print(f"{'='*60}", flush=True)
sys.stdout.flush()
r4 = evaluate_quad(hm, texts, bc_quad, QUAD_SOURCES,
                   alphas=[0.0125]*4, ks=[8]*4)
if r4:
    print(f"  四源 k=8 α/4: rank={r4['rank_improv']:+6.1f}  acc={r4['accuracy_delta']:+.2f}%", flush=True)
    results['k8_quarter'] = r4

# ── 实验5: 衰减权重（L10权重小，L13权重大） ──
print(f"\n{'='*60}", flush=True)
print(f"四源实验 5: 阶梯衰减 α=[0.02, 0.03, 0.04, 0.05]", flush=True)
print(f"{'='*60}", flush=True)
sys.stdout.flush()
r5 = evaluate_quad(hm, texts, bc_quad, QUAD_SOURCES,
                   alphas=[0.02, 0.03, 0.04, 0.05], ks=[4]*4)
if r5:
    print(f"  四源衰减:  rank={r5['rank_improv']:+6.1f}  acc={r5['accuracy_delta']:+.2f}%", flush=True)
    results['tapered'] = r5

# ── 实验6: 三源对比 (L11+L12+L13) ──
print(f"\n{'='*60}", flush=True)
print(f"三源实验 6: L11+L12+L13, α=0.05, k=4", flush=True)
print(f"{'='*60}", flush=True)
sys.stdout.flush()
r6 = evaluate_quad(hm, texts, bc_quad, [11, 12, 13],
                   alphas=[0.05]*3, ks=[4]*3)
if r6:
    print(f"  三源:      rank={r6['rank_improv']:+6.1f}  acc={r6['accuracy_delta']:+.2f}%", flush=True)
    results['triple_11_12_13'] = r6

# ── 保存 ──
with open('outputs/quad_source_results.json', 'w') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\n总耗时: {time.time()-t0:.0f}s", flush=True)
print("结果保存: outputs/quad_source_results.json", flush=True)

# 对比单源和双源
print(f"\n{'='*60}", flush=True)
print(f"汇总对比", flush=True)
print(f"{'='*60}", flush=True)
print(f"  L12 单源 (k=4, α=0.05):              rank={-1015.0:+.1f}  acc=+1.85% (5段数据参考)", flush=True)
print(f"  L12+L13 双源 (k=4, α=0.05):           rank={-1695.9:+.1f}  acc=+1.85% (5段数据参考)", flush=True)
for name, r in results.items():
    print(f"  {name:30s}: rank={r['rank_improv']:+7.1f}  acc={r['accuracy_delta']:+.2f}%", flush=True)
