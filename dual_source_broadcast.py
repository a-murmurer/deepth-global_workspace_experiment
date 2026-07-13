#!/usr/bin/env python3
"""
dual_source_broadcast.py — 双广播源实验

主源: L15 (已确认最优, SVD-k4, α=0.05)
辅源: 从 L2~L26 中选取（α=0.05, SVD-k4）

策略:
  1. 并行双源广播: 两个源各自独立 SVD 投影, 注入到下游所有层
  2. 级联双源广播: 先 L15 广播, 在此基础上再做辅源广播
  
假设: 如果 L15 和辅源捕获了互补的激活方向, 叠加可能改善排名而不损伤正确率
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
    并行双广播源旁路。
    
    同时捕获两个源层的激活，各自做 SVD 投影后求和注入目标层。
    支持两种模式：
      - 'sum': h_t += α1×proj1 + α2×proj2  (并行, 默认)
      - 'concat': h_t += concat  (不做, 维度不对)
    """

    def __init__(self, hooked_model: HookedModel, jlens: torch.Tensor):
        super().__init__(hooked_model)
        self.jlens = jlens
        self._projectors = {}

        # 双源缓存
        self._source_acts1 = None  # 源1 激活
        self._source_acts2 = None  # 源2 激活
        self._proj1 = None         # 源1 投影矩阵
        self._proj2 = None         # 源2 投影矩阵
        self._alpha1 = 0.05
        self._alpha2 = 0.05
        self._mode = 'sum'

    def _get_projector(self, l_src: int, k: int):
        """获取 J_l 的 top-k 投影矩阵 P_k = V_k @ V_k^T"""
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
        """一次 forward 捕获两个源层的激活"""
        baseline_acts, baseline_logits = self.forward_baseline(input_ids, attention_mask)
        seq_len = baseline_acts.shape[2]
        return baseline_acts, baseline_logits, seq_len

    def set_dual_broadcast(self, src1: int, src2: int,
                           alpha1: float, alpha2: float,
                           target_layers: list,
                           k1: int = 4, k2: int = 4,
                           mode: str = 'sum'):
        """
        注册双源钩子。
        
        参数:
          src1, src2: 两个广播源层号
          alpha1, alpha2: 各自缩放
          target_layers: 目标层列表
          k1, k2: 各自 SVD 截断数
          mode: 'sum' 或 'source1_only' / 'source2_only' (用于消融对照)
        """
        self.clear_broadcast()
        self._source_acts1 = self._source_acts  # capture_dual 已存了第一个
        self._alpha1 = alpha1
        self._alpha2 = alpha2
        self._mode = mode

        # 预计算投影矩阵
        P1 = self._get_projector(src1, k1)
        P2 = self._get_projector(src2, k2)
        self._proj1 = P1
        self._proj2 = P2

        def make_dual_hook(l_target, acts1, acts2, P1, P2, a1, a2, mode):
            def pre_hook(module, args):
                hidden_states = args[0] if isinstance(args, (list, tuple)) else args
                bs, seq, hd = hidden_states.shape

                # 截断到序列长度
                s1 = acts1[:seq].to(torch.float32)  # (seq, H)
                s2 = acts2[:seq].to(torch.float32)

                if mode == 'sum':
                    # 各自投影后叠加
                    proj1 = (s1 @ P1.T).to(hidden_states.dtype)
                    proj2 = (s2 @ P2.T).to(hidden_states.dtype)
                    signal = a1 * proj1 + a2 * proj2
                elif mode == 'source1_only':
                    proj1 = (s1 @ P1.T).to(hidden_states.dtype)
                    signal = a1 * proj1
                elif mode == 'source2_only':
                    proj2 = (s2 @ P2.T).to(hidden_states.dtype)
                    signal = a2 * proj2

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
                       src1: int = 15, src2: int = 4,
                       alpha1: float = 0.05, alpha2: float = 0.05,
                       target_layers: list = None,
                       k1: int = 4, k2: int = 4,
                       mode: str = 'sum'):
        """
        双源广播主入口。
        
        返回:
          (baseline_logits, broadcast_logits, acts) — 和父类一致
        """
        baseline_acts, baseline_logits, seq_len = self.capture_dual(input_ids, attention_mask)

        # 缓存两个源层激活
        self._source_acts = baseline_acts[src1, 0, :seq_len].detach().to(torch.float32)
        self._source_acts2 = baseline_acts[src2, 0, :seq_len].detach().to(torch.float32)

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
                  src1=15, src2=4,
                  alpha1=0.05, alpha2=0.05,
                  target_layers=None,
                  k1=4, k2=4,
                  mode='sum',
                  verbose=False):
    """评估双广播源配置"""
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
            k1=k1, k2=k2,
            mode=mode,
        )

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


# ============================================================
# 扫描实验：固定主源 L15, 扫描辅源
# ============================================================
def scan_dual_sources(hm, texts, bc_dual,
                      primary=15,
                      alpha1=0.05, alpha2=0.05,
                      k1=4, k2=4,
                      mode='sum'):
    """扫描辅源 L2~L26, 固定主源为 primary"""
    results = []
    L = hm.num_layers

    for src2 in range(2, L - 1):
        if src2 == primary:
            continue

        r = evaluate_dual(hm, texts, bc_dual,
                          src1=primary, src2=src2,
                          alpha1=alpha1, alpha2=alpha2,
                          k1=k1, k2=k2, mode=mode)
        if r is not None:
            results.append(r)

        acc_s = f"{r['accuracy_delta']:+.2f}%"
        rank_s = f"{r['rank_improv']:+6.1f}"
        mode_tag = "+" if mode == 'sum' else "1o" if mode == 'source1_only' else "2o"
        print(f"  src2=L{src2:2d}  {mode_tag}  acc={acc_s}  rank={rank_s}  "
              f"({r['orig_accuracy']:.1f}% -> {r['bc_accuracy']:.1f}%)")

    return results


# ============================================================
# 消融实验：隔离双源各自的贡献
# ============================================================
def ablation_dual(hm, texts, bc_dual, src_list, k=4, alpha=0.05):
    """
    对每对 src_pair, 做三种评估:
      - source1_only: 只有主源
      - source2_only: 只有辅源
      - sum: 双源叠加
    """
    results = []
    for src2 in src_list:
        row = {'src2': src2}
        for mode in ['source1_only', 'source2_only', 'sum']:
            s1 = 15 if mode != 'source2_only' else src2
            s2 = src2 if mode != 'source1_only' else 15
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
                print(f"    {mode:15s}: L{s1:2d} + L{s2:2d}  acc={r['accuracy_delta']:+.2f}%  rank={r['rank_improv']:+6.1f}")
        results.append(row)
        print()
    return results


# ============================================================
# 最优 α 组合扫描
# ============================================================
def scan_alpha_pair(hm, texts, bc_dual,
                    src1=15, src2=4,
                    k1=4, k2=4,
                    alphas=None):
    """扫描 (α1, α2) 组合"""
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
                print(f"  α1={a1:.3f} α2={a2:.3f}  →  acc={r['accuracy_delta']:+.2f}%  rank={r['rank_improv']:+6.1f}")
    return results


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    t0 = time.time()
    set_seed(42)

    print("=" * 80)
    print("双广播源实验")
    print("主源: L15 (SVD-k4, α=0.05)")
    print("=" * 80)

    hm = HookedModel(local_files_only=True)
    device = hm.device
    print(f"模型: {hm.num_layers} 层, {hm.hidden_size} 维, {device}")

    # 加载 VJP 数据
    vjp_path = os.path.join(os.path.dirname(__file__), 'outputs16', 'jlens_16dir.pt')
    if not os.path.exists(vjp_path):
        print(f"未找到 {vjp_path}, 尝试 8 方向...")
        vjp_path = os.path.join(os.path.dirname(__file__), 'outputs', 'jlens_8dir.pt')
    jlens = torch.load(vjp_path, map_location='cpu')
    print(f"VJP 数据: {jlens.shape}")

    bc_dual = DualSourceBroadcastBypass(hm, jlens)

    # 从文件加载更多测试文本
    text_path = os.path.join(os.path.dirname(__file__), 'test_texts.txt')
    with open(text_path, 'r') as f:
        texts = [line.strip() for line in f if line.strip()]
    print(f"文本数: {len(texts)}\n")

    # ── 实验 1: 扫辅源 ──
    print(f"{'='*60}")
    print("实验 1: 扫辅源 (固定主源 L15, 双源 SVD-k4, α=0.05)")
    print(f"{'='*60}")
    scan_results = scan_dual_sources(
        hm, texts, bc_dual,
        primary=15, alpha1=0.05, alpha2=0.05,
        k1=4, k2=4, mode='sum'
    )

    # 统计
    best_by_rank = sorted(scan_results, key=lambda x: x['rank_improv'])[:5]
    best_by_acc = sorted(scan_results, key=lambda x: x['accuracy_delta'], reverse=True)[:5]

    print(f"\n{'='*60}")
    print("按排名改善排序 TOP 5 (双源并行 SVD-k4)")
    print(f"{'='*60}")
    for r in best_by_rank:
        c = r['config']
        print(f"  L{c['src1']}+L{c['src2']:2d}  →  rank={r['rank_improv']:+6.1f}  acc={r['accuracy_delta']:+.2f}%")

    print(f"\n按正确率保持排序 TOP 5 (双源并行 SVD-k4)")
    print(f"{'='*60}")
    for r in best_by_acc:
        c = r['config']
        print(f"  L{c['src1']}+L{c['src2']:2d}  →  rank={r['rank_improv']:+6.1f}  acc={r['accuracy_delta']:+.2f}%")

    # 找到双源中最好的几个辅源做消融
    top_src2 = [r['config']['src2'] for r in best_by_rank[:3]]

    # ── 实验 2: 消融 ──
    print(f"\n{'='*60}")
    print(f"实验 2: 消融双源 - 各自 vs 叠加")
    print(f"主源 L15 + 辅源 {top_src2}")
    print(f"{'='*60}")
    ablation_dual(hm, texts, bc_dual, top_src2, k=4, alpha=0.05)

    # ── 实验 3: α 组合扫描 (对最好的辅源) ──
    best_src2 = top_src2[0]
    print(f"\n{'='*60}")
    print(f"实验 3: α 组合扫描 (L15+L{best_src2}, SVD-k4)")
    print(f"{'='*60}")
    scan_alpha_pair(hm, texts, bc_dual, src1=15, src2=best_src2, k1=4, k2=4)

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"总耗时: {elapsed:.1f}s ({(elapsed/60):.1f}min)")
    print(f"{'='*60}")
