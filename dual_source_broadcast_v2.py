#!/usr/bin/env python3
"""
dual_source_broadcast_v2.py — 双广播源实验 v2

主源: L12 (已更新为最优单源, 简单加法正确率不变)
辅源: 扫描 L2~L26, SVD-k4/k8 对比
文本: 20 段（减少随机波动）

主要问题:
  - 两个源各自 SVD 投影后叠加, 是否比单源更好?
  - 叠加是否几乎等于各自贡献的和?
  - 双源 vs 单源双倍强度: 哪个更好?
"""

import torch
import torch.nn.functional as F
import numpy as np
import json, os, sys, time

sys.path.insert(0, os.path.dirname(__file__))
from deepth import HookedModel, set_seed
from broadcast_search import BroadcastBypass, evaluate_broadcast
from validate_svd_weighted_broadcast import SVDWeightedBroadcastBypass


# ============================================================
# 双源并行广播器
# ============================================================
class DualSourceBroadcastBypass(BroadcastBypass):
    """
    并行双广播源旁路，支持 sum / source1_only / source2_only 模式。
    """

    def __init__(self, hooked_model: HookedModel, jlens: torch.Tensor):
        super().__init__(hooked_model)
        self.jlens = jlens
        self._projectors = {}
        self._source_acts1 = None
        self._source_acts2 = None
        self._proj1 = None
        self._proj2 = None
        self._alpha1 = 0.05
        self._alpha2 = 0.05
        self._mode = 'sum'

    def _get_projector(self, l_src: int, k: int):
        key = (l_src, k)
        if key in self._projectors:
            return self._projectors[key]
        J = self.jlens[l_src].to(torch.float32)
        _, _, Vh = torch.linalg.svd(J, full_matrices=False)
        V_k = Vh.T[:, :k]
        P_k = V_k @ V_k.T
        self._projectors[key] = P_k
        return P_k

    def capture_dual(self, input_ids, attention_mask=None):
        """一次 forward 捕获 baseline"""
        baseline_acts, baseline_logits = self.forward_baseline(input_ids, attention_mask)
        seq_len = baseline_acts.shape[2]
        return baseline_acts, baseline_logits, seq_len

    def set_dual_broadcast(self, src1: int, src2: int,
                           alpha1: float, alpha2: float,
                           target_layers: list,
                           k1: int = 4, k2: int = 4,
                           mode: str = 'sum'):
        self.clear_broadcast()
        self._alpha1 = alpha1
        self._alpha2 = alpha2
        self._mode = mode

        P1 = self._get_projector(src1, k1)
        P2 = self._get_projector(src2, k2)
        self._proj1 = P1
        self._proj2 = P2

        def make_dual_hook(l_target, acts1, acts2, P1, P2, a1, a2, mode):
            def pre_hook(module, args):
                hidden_states = args[0] if isinstance(args, (list, tuple)) else args
                bs, seq, hd = hidden_states.shape

                if mode == 'sum':
                    s1 = acts1[:seq].to(torch.float32)
                    s2 = acts2[:seq].to(torch.float32)
                    proj1 = (s1 @ P1.T).to(hidden_states.dtype)
                    proj2 = (s2 @ P2.T).to(hidden_states.dtype)
                    signal = a1 * proj1 + a2 * proj2
                elif mode == 'source1_only':
                    s1 = acts1[:seq].to(torch.float32)
                    signal = (a1 * (s1 @ P1.T)).to(hidden_states.dtype)
                elif mode == 'source2_only':
                    s2 = acts2[:seq].to(torch.float32)
                    signal = (a2 * (s2 @ P2.T)).to(hidden_states.dtype)

                h_new = hidden_states + signal.unsqueeze(0)
                return (h_new,) + args[1:] if isinstance(args, tuple) and len(args) > 1 else (h_new,)
            return pre_hook

        for l_tgt in target_layers:
            if l_tgt <= max(src1, src2):
                continue
            handle = self.hm.model.model.layers[l_tgt].register_forward_pre_hook(
                make_dual_hook(l_tgt, self._source_acts1, self._source_acts2,
                               P1, P2, alpha1, alpha2, mode)
            )
            self._handles.append(handle)

    def dual_broadcast(self, input_ids, attention_mask=None,
                       src1: int = 12, src2: int = 12,
                       alpha1: float = 0.05, alpha2: float = 0.05,
                       target_layers: list = None,
                       k1: int = 4, k2: int = 4,
                       mode: str = 'sum'):
        baseline_acts, baseline_logits, seq_len = self.capture_dual(input_ids, attention_mask)
        self._source_acts1 = baseline_acts[src1, 0, :seq_len].detach().to(torch.float32)
        if mode in ('sum', 'source2_only'):
            self._source_acts2 = baseline_acts[src2, 0, :seq_len].detach().to(torch.float32)
        else:
            self._source_acts2 = self._source_acts1
        if target_layers is None:
            target_layers = list(range(max(src1, src2) + 1, self.L - 1))
        self.set_dual_broadcast(src1, src2, alpha1, alpha2,
                                target_layers, k1, k2, mode)
        self.hm.layer_activations = [None] * self.L
        with torch.no_grad():
            bc_logits = self.hm.model(
                input_ids=input_ids, attention_mask=attention_mask,
                output_hidden_states=False, return_dict=True
            ).logits
        self.clear_broadcast()
        return baseline_logits, bc_logits, baseline_acts


# ============================================================
# 评估函数
# ============================================================
def evaluate_dual(hm, texts, bc_dual,
                  src1=12, src2=4,
                  alpha1=0.05, alpha2=0.05,
                  target_layers=None,
                  k1=4, k2=4,
                  mode='sum',
                  verbose=False):
    all_rank_changes = []
    all_prob_changes = []
    all_logit_changes = []
    total = 0
    orig_correct = 0
    new_correct = 0

    for text in texts:
        tokens = hm.tokenize(text, max_length=64)
        input_ids = tokens['input_ids'].to(hm.device)
        attn = tokens['attention_mask'].to(hm.device)
        seq_len = int(attn.sum().item())

        bl, bcl, acts = bc_dual.dual_broadcast(
            input_ids, attn,
            src1=src1, src2=src2,
            alpha1=alpha1, alpha2=alpha2,
            target_layers=target_layers,
            k1=k1, k2=k2, mode=mode)

        for pos in range(seq_len - 1):
            correct_id = input_ids[0, pos + 1].item()
            orig_log = bl[0, pos]
            bc_log = bcl[0, pos]
            orig_pred = orig_log.argmax().item()
            bc_pred = bc_log.argmax().item()
            orig_correct += (orig_pred == correct_id)
            new_correct += (bc_pred == correct_id)
            orig_rank = int((orig_log > orig_log[correct_id]).sum().item())
            bc_rank = int((bc_log > bc_log[correct_id]).sum().item())
            orig_prob = F.softmax(orig_log[correct_id], dim=-1).item()
            bc_prob = F.softmax(bc_log[correct_id], dim=-1).item()
            all_rank_changes.append(bc_rank - orig_rank)
            all_prob_changes.append(bc_prob - orig_prob)
            all_logit_changes.append(bc_log[correct_id].item() - orig_log[correct_id].item())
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
        'prob_improv': np.mean(all_prob_changes),
        'logit_improv': np.mean(all_logit_changes),
        'config': {
            'src1': src1, 'src2': src2,
            'k1': k1, 'k2': k2,
            'alpha1': alpha1, 'alpha2': alpha2,
            'mode': mode,
        }
    }


def scan_dual_sources(hm, texts, bc_dual,
                      primary=12,
                      alpha1=0.05, alpha2=0.05,
                      k1=4, k2=4,
                      mode='sum'):
    results = []
    for src2 in range(2, hm.num_layers - 1):
        if src2 == primary:
            continue
        r = evaluate_dual(hm, texts, bc_dual,
                          src1=primary, src2=src2,
                          alpha1=alpha1, alpha2=alpha2,
                          k1=k1, k2=k2, mode=mode)
        if r is not None:
            results.append(r)
        mode_tag = "+" if mode == 'sum' else "1o" if mode == 'source1_only' else "2o"
        acc_s = f"{r['accuracy_delta']:+.2f}%"
        rank_s = f"{r['rank_improv']:+6.1f}"
        print(f"  src2=L{src2:2d}  {mode_tag}  acc={acc_s}  rank={rank_s}  "
              f"({r['orig_accuracy']:.1f}% -> {r['bc_accuracy']:.1f}%)")
    return results


def ablation_dual(hm, texts, bc_dual, src_list, k=4, alpha=0.05):
    results = []
    for src2 in src_list:
        row = {'src2': src2}
        for mode in ['source1_only', 'source2_only', 'sum']:
            s1 = 12 if mode != 'source2_only' else src2
            s2 = src2 if mode != 'source1_only' else 12
            a1 = alpha if mode != 'source2_only' else alpha
            a2 = alpha if mode != 'source1_only' else alpha
            r = evaluate_dual(hm, texts, bc_dual,
                              src1=s1, src2=s2,
                              alpha1=a1, alpha2=a2,
                              k1=k, k2=k, mode=mode)
            if r is not None:
                row[mode] = {
                    'acc_delta': r['accuracy_delta'],
                    'rank_improv': r['rank_improv'],
                }
                print(f"    {mode:15s}: L{s1:2d} + L{s2:2d}  acc={r['accuracy_delta']:+.2f}%  rank={r['rank_improv']:+6.1f}", flush=True)
        results.append(row)
        print()
    return results


def scan_alpha_pair(hm, texts, bc_dual,
                    src1=12, src2=4,
                    k1=4, k2=4,
                    alphas=None):
    if alphas is None:
        alphas = [0.01, 0.02, 0.05, 0.1, 0.2]
    results = []
    for a1 in alphas:
        for a2 in alphas:
            r = evaluate_dual(hm, texts, bc_dual,
                              src1=src1, src2=src2,
                              alpha1=a1, alpha2=a2,
                              k1=k1, k2=k2, mode='sum')
            if r is not None:
                results.append({
                    'alpha1': a1, 'alpha2': a2,
                    'acc_delta': r['accuracy_delta'],
                    'rank_improv': r['rank_improv'],
                })
                print(f"  alpha1={a1:.3f} alpha2={a2:.3f}  ->  acc={r['accuracy_delta']:+.2f}%  rank={r['rank_improv']:+6.1f}", flush=True)
    return results


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    t0 = time.time()
    set_seed(42)

    PRIMARY = 12
    K = 4
    ALPHA = 0.05

    print("=" * 80)
    print("双广播源实验 v2")
    print(f"主源: L{PRIMARY} (单源最优, SVD-k{K}, alpha={ALPHA})")
    print("文本数: 20 段")
    print("=" * 80)

    hm = HookedModel(local_files_only=True)
    device = hm.device
    print(f"模型: {hm.num_layers} 层, {hm.hidden_size} 维, {device}")

    vjp_path = os.path.join(os.path.dirname(__file__), 'outputs16', 'jlens_16dir.pt')
    if not os.path.exists(vjp_path):
        vjp_path = os.path.join(os.path.dirname(__file__), 'outputs', 'jlens_8dir.pt')
    jlens = torch.load(vjp_path, map_location='cpu')
    print(f"VJP 数据: {jlens.shape}")

    bc_dual = DualSourceBroadcastBypass(hm, jlens)

    text_path = os.path.join(os.path.dirname(__file__), 'test_texts.txt')
    with open(text_path, 'r') as f:
        texts = [line.strip() for line in f if line.strip()]
    print(f"文本数: {len(texts)}\n")
    sys.stdout.flush()

    # 先验证 L12 单源 k4
    print(f"\n{'='*60}", flush=True)
    print(f"[校验] 单源 L{PRIMARY} 基准 (SVD-k{K}, alpha={ALPHA})", flush=True)
    print(f"{'='*60}", flush=True)
    sys.stdout.flush()
    r_single = evaluate_dual(hm, texts, bc_dual,
                             src1=PRIMARY, src2=PRIMARY,
                             alpha1=ALPHA, alpha2=0,
                             k1=K, k2=K, mode='source1_only')
    if r_single:
        print(f"  L{PRIMARY} 单源: rank={r_single['rank_improv']:+6.1f}  acc={r_single['accuracy_delta']:+.2f}%  "
              f"({r_single['orig_accuracy']:.1f}% -> {r_single['bc_accuracy']:.1f}%)", flush=True)

    # ========== 实验 1: 扫辅源 k4 ==========
    print(f"\n{'='*60}", flush=True)
    print(f"实验 1a: 扫辅源 (主源 L{PRIMARY}, 双源 SVD-k{K}, alpha={ALPHA})", flush=True)
    print(f"{'='*60}", flush=True)
    sys.stdout.flush()
    # 只扫几个有代表性的辅源（加速）
    src2_candidates = [2, 3, 5, 7, 8, 10, 11, 13, 14, 15, 18, 20, 25, 26]
    scan_results = []
    for src2 in src2_candidates:
        r = evaluate_dual(hm, texts, bc_dual,
                          src1=PRIMARY, src2=src2,
                          alpha1=ALPHA, alpha2=ALPHA,
                          k1=K, k2=K, mode='sum')
        if r is not None:
            scan_results.append(r)
        print(f"  src2=L{src2:2d}  sum  acc={r['accuracy_delta']:+.2f}%  rank={r['rank_improv']:+6.1f}", flush=True)
    sys.stdout.flush()

    best_by_rank = sorted(scan_results, key=lambda x: x['rank_improv'])[:5]
    best_by_acc = sorted(scan_results, key=lambda x: x['accuracy_delta'], reverse=True)[:5]

    print(f"\n按排名改善 TOP 5 (双源并行 SVD-k{K}, alpha={ALPHA})", flush=True)
    for r in best_by_rank:
        c = r['config']
        print(f"  L{c['src1']}+L{c['src2']:2d}  rank={r['rank_improv']:+6.1f}  acc={r['accuracy_delta']:+.2f}%", flush=True)

    print(f"\n按正确率保持 TOP 5 (双源并行 SVD-k{K}, alpha={ALPHA})", flush=True)
    for r in best_by_acc:
        c = r['config']
        print(f"  L{c['src1']}+L{c['src2']:2d}  rank={r['rank_improv']:+6.1f}  acc={r['accuracy_delta']:+.2f}%", flush=True)

    # ========== 实验 2: 消融 ==========
    top_src2 = [r['config']['src2'] for r in best_by_rank[:3]]
    print(f"\n{'='*60}", flush=True)
    print(f"实验 2: 消融双源 (主源 L{PRIMARY} + 辅源 {top_src2})", flush=True)
    print(f"{'='*60}", flush=True)
    sys.stdout.flush()
    ablation_dual(hm, texts, bc_dual, top_src2, k=K, alpha=ALPHA)

    # ========== 实验 3: alpha 组合 ==========
    best_src2 = top_src2[0]
    print(f"\n{'='*60}", flush=True)
    print(f"实验 3: alpha 组合扫描 (L{PRIMARY}+L{best_src2}, SVD-k{K})", flush=True)
    print(f"{'='*60}", flush=True)
    sys.stdout.flush()
    scan_alpha_pair(hm, texts, bc_dual, src1=PRIMARY, src2=best_src2, k1=K, k2=K)

    # ========== 实验 4: 同源双倍对照 ==========
    print(f"\n{'='*60}", flush=True)
    print(f"实验 4: 自对照 — L{PRIMARY}+L{PRIMARY} (双份同源) vs 单源双倍 alpha", flush=True)
    print(f"{'='*60}", flush=True)
    sys.stdout.flush()
    r_same_dual = evaluate_dual(hm, texts, bc_dual,
                                src1=PRIMARY, src2=PRIMARY,
                                alpha1=ALPHA, alpha2=ALPHA,
                                k1=K, k2=K, mode='sum')
    if r_same_dual:
        print(f"  L{PRIMARY}+L{PRIMARY} (双份同源): rank={r_same_dual['rank_improv']:+6.1f}  acc={r_same_dual['accuracy_delta']:+.2f}%", flush=True)
    r_single_alpha1 = evaluate_dual(hm, texts, bc_dual,
                                    src1=PRIMARY, src2=PRIMARY,
                                    alpha1=ALPHA*2, alpha2=0,
                                    k1=K, k2=K, mode='source1_only')
    if r_single_alpha1:
        print(f"  L{PRIMARY} 单源 alpha=0.10:          rank={r_single_alpha1['rank_improv']:+6.1f}  acc={r_single_alpha1['accuracy_delta']:+.2f}%", flush=True)
    print(f"  L{PRIMARY} 单源 alpha=0.05 (参考):     rank={r_single['rank_improv']:+6.1f}  acc={r_single['accuracy_delta']:+.2f}%", flush=True)

    # ========== 实验 5: 多 k 对比 ==========
    print(f"\n{'='*60}", flush=True)
    print(f"实验 5: k 值对比 (L{PRIMARY}+L{best_src2}, alpha={ALPHA})", flush=True)
    print(f"{'='*60}", flush=True)
    sys.stdout.flush()
    for k_val in [4, 8, 16, 32]:
        r_k = evaluate_dual(hm, texts, bc_dual,
                            src1=PRIMARY, src2=best_src2,
                            alpha1=ALPHA, alpha2=ALPHA,
                            k1=k_val, k2=k_val, mode='sum')
        if r_k:
            print(f"  k={k_val:2d}: rank={r_k['rank_improv']:+6.1f}  acc={r_k['accuracy_delta']:+.2f}%", flush=True)

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"总耗时: {elapsed:.1f}s ({(elapsed/60):.1f}min)")
    print(f"{'='*60}")

# ============================================================
# 独立运行的补测函数
# ============================================================
if __name__ == "__main__2":
    import sys
    sys.stdout.flush = lambda: None  # 防止干扰
    print("这里不会执行", flush=True)
