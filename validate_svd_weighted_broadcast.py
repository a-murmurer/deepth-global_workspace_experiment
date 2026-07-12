"""
validate_svd_weighted_broadcast.py -- SVD 加权广播

用 J_l 的 top-k 右奇异向量作为广播方向基:
  h_target += α × P_k · h_source
  
其中 P_k = V_k @ V_k^T 是投影矩阵（V_k 是 J_l 的 top-k 右奇异向量）。
这等价于: 取源层激活在 J_l 最有影响力的 k 个方向上的分量，
只广播这些分量的方向信息。

原理: J_l = U Σ V^T，右奇异向量 V 的每一列是 J_l 在输出空间的
"主影响方向"。取 top-k 意味着只保留最敏感的方向，过滤噪声维度。

预期: top-k 方向广播比简单加法更干净（噪声少），
  但比 full J_l 投影更稳定（只取主要方向）。
"""

import torch
import torch.nn.functional as F
import numpy as np
import sys, os, time, json

sys.path.insert(0, os.path.dirname(__file__))
from deepth import HookedModel, set_seed
from broadcast_search import BroadcastBypass, evaluate_broadcast


class SVDWeightedBroadcastBypass(BroadcastBypass):
    """
    SVD 加权广播旁路: h_target += α × V_k @ V_k^T · h_source
    
    用 J_l 的 top-k 右奇异向量构建投影矩阵。
    """

    def __init__(self, hooked_model: HookedModel, jlens: torch.Tensor):
        super().__init__(hooked_model)
        self.jlens = jlens  # (L, H, H) float32
        self._projectors = {}  # 缓存: {key: (P_k_matrix, k)}
        
    def _get_projector(self, l_src: int, k: int):
        """获取或计算 J_l 的 top-k 投影矩阵 P_k = V_k @ V_k^T"""
        key = (l_src, k)
        if key in self._projectors:
            return self._projectors[key]
        
        J = self.jlens[l_src].to(torch.float32)  # (H, H)
        
        # SVD
        U, S, Vh = torch.linalg.svd(J, full_matrices=False)
        # Vh的行是右奇异向量（转置后的V^T）
        V = Vh.T  # (H, H)，每列是一个右奇异向量
        
        # top-k
        V_k = V[:, :k]  # (H, k)
        P_k = V_k @ V_k.T  # (H, H)
        
        self._projectors[key] = P_k
        return P_k
    
    def set_svd_broadcast(self, l_src: int, alpha: float, target_layers: list, k: int = 8):
        """
        注册 SVD 加权广播钩子。
        k: 使用的右奇异向量数量
        """
        self.clear_broadcast()
        self._broadcast_config = {}
        
        P_k = self._get_projector(l_src, k)  # (H, H)
        
        def make_proj_hook(l_target, src_acts, P, alpha_val):
            def pre_hook(module, args):
                hidden_states = args[0] if isinstance(args, (list, tuple)) else args
                bs, seq, hd = hidden_states.shape
                
                # 源层激活投影到 top-k 方向
                src = src_acts[:seq].to(torch.float32)  # (seq, H)
                proj = (src @ P.T).to(hidden_states.dtype)  # (seq, H)
                
                # 注入
                h_new = hidden_states + alpha_val * proj.unsqueeze(0)
                return (h_new,) + args[1:] if isinstance(args, tuple) and len(args) > 1 else (h_new,)
            return pre_hook

        for l_tgt in target_layers:
            if l_tgt <= l_src:
                continue
            handle = self.hm.model.model.layers[l_tgt].register_forward_pre_hook(
                make_proj_hook(l_tgt, self._source_acts, P_k, alpha)
            )
            self._handles.append(handle)
            self._broadcast_config[l_tgt] = (alpha, l_src)

    def svd_broadcast(self, input_ids, attention_mask=None,
                      l_src: int = 4, alpha: float = 0.1,
                      target_layers: list = None, k: int = 8):
        """SVD 加权广播"""
        baseline_acts, baseline_logits = self.forward_baseline(input_ids, attention_mask)
        seq_len = baseline_acts.shape[2]
        self._source_acts = baseline_acts[l_src, 0, :seq_len].detach().to(torch.float32)

        if target_layers is None:
            target_layers = list(range(l_src + 1, self.L - 1))

        self.set_svd_broadcast(l_src, alpha, target_layers, k=k)

        self.hm.layer_activations = [None] * self.L
        with torch.no_grad():
            bc_logits = self.hm.model(
                input_ids=input_ids, attention_mask=attention_mask,
                output_hidden_states=False, return_dict=True
            ).logits

        self.clear_broadcast()
        return baseline_logits, bc_logits, baseline_acts

    def capture_and_broadcast(self, input_ids, attention_mask=None,
                              l_src=4, alpha=0.1, target_layers=None):
        """Override: 使用 SVD 加权广播"""
        return self.svd_broadcast(input_ids, attention_mask, l_src, alpha, target_layers)


def evaluate_svd_broadcast(
    hm, texts, bc_svd,
    l_src: int, alpha: float, target_layers: list, k: int = 8,
    verbose: bool = False
):
    """评估 SVD 加权广播配置"""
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

        bl, bcl, acts = bc_svd.svd_broadcast(
            input_ids, attn, l_src=l_src, alpha=alpha,
            target_layers=target_layers, k=k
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
        'prob_improv': np.mean(all_prob_changes),
        'logit_improv': np.mean(all_logit_changes),
        'rank_std': np.std(all_rank_changes) if len(all_rank_changes) > 1 else 0,
        'pct_rank_improved': sum(1 for r in all_rank_changes if r < 0) / max(total, 1) * 100,
    }


def run_svd_experiment(hm, texts, jlens, norms, alpha=0.05, k_values=None):
    """对比: 简单加法 vs SVD加权(k=4,8,16,32)"""
    from validate_vjp_vs_broadcast import get_candidate_layers
    
    if k_values is None:
        k_values = [4, 8, 16, 32]
    
    candidates = get_candidate_layers(norms)
    bc_simple = BroadcastBypass(hm)
    bc_svd = SVDWeightedBroadcastBypass(hm, jlens)
    
    # 预计算所有层的 SVD 方向（只算一次）
    print("预计算 SVD ...")
    for l_src in range(2, 27):
        for k in k_values:
            bc_svd._get_projector(l_src, k)
    print("  SVD 预计算完成")

    all_results = {}

    for group_key, group_info in candidates.items():
        print(f"\n{'='*60}")
        print(f"组: {group_info['label']} (层: {group_info['layers']})")
        print(f"{'='*60}")

        for l_src in group_info['layers']:
            target_layers = list(range(l_src + 1, hm.num_layers - 1))
            if len(target_layers) > 6:
                step = max(1, len(target_layers) // 6)
                target_layers = target_layers[::step]

            # --- 简单加法基准 ---
            t0 = time.time()
            r_simple = evaluate_broadcast(hm, texts, bc_simple, l_src, alpha, target_layers, verbose=False)
            t_simple = time.time() - t0
            
            # --- SVD 加权 (不同k) ---
            svd_results = {}
            for k in k_values:
                t0 = time.time()
                r = evaluate_svd_broadcast(hm, texts, bc_svd, l_src, alpha, target_layers, k=k)
                elapsed = time.time() - t0
                svd_results[f'k{k}'] = {
                    'rank_improv': r['rank_improv'],
                    'accuracy': r['orig_accuracy'],
                    'bc_accuracy': r['bc_accuracy'],
                    'accuracy_delta': r['accuracy_delta'],
                    'prob_improv': r['prob_improv'],
                    'logit_improv': r['logit_improv'],
                    'rank_std': r['rank_std'],
                    'pct_improved': r['pct_rank_improved'],
                    'elapsed': elapsed,
                }

            key = f"L{l_src}"
            all_results[key] = {
                'l_src': l_src,
                'group': group_info['label'],
                'jnorm': norms[l_src],
                'n_targets': len(target_layers),
                'simple': {
                    'rank_improv': r_simple['rank_improv'],
                    'accuracy': r_simple['orig_accuracy'],
                    'bc_accuracy': r_simple['bc_accuracy'],
                    'accuracy_delta': r_simple['accuracy_delta'],
                    'prob_improv': r_simple['prob_improv'],
                    'logit_improv': r_simple['logit_improv'],
                    'rank_std': r_simple['rank_std'],
                    'elapsed': t_simple,
                },
                'svd': svd_results,
            }

            # 打印
            print(f"\n  L{l_src:2d} (Jnorm={norms[l_src]:.0f}):")
            print(f"    简单:  排名Δ {r_simple['rank_improv']:+6.2f}  "
                  f"正确率 {r_simple['orig_accuracy']:5.1f}%→{r_simple['bc_accuracy']:5.1f}% "
                  f"(Δ{r_simple['accuracy_delta']:+5.2f}%)")
            for k in k_values:
                r = svd_results[f'k{k}']
                mark = '✅' if r['accuracy_delta'] > r_simple['accuracy_delta'] else '❌'
                print(f"    svd-k{k:2d}: 排名Δ {r['rank_improv']:+6.2f}  "
                      f"正确率 {r['accuracy']:5.1f}%→{r['bc_accuracy']:5.1f}% "
                      f"(Δ{r['accuracy_delta']:+5.2f}%) 改善{r['pct_improved']:.1f}% {mark}")

    return all_results


def print_summary(all_results, norms):
    print(f"\n{'='*100}")
    print(f"SVD加权广播 vs 简单加法广播 — 对比总结")
    print(f"{'='*100}")
    
    k_values = None
    for r in all_results.values():
        if 'svd' in r:
            k_values = sorted([int(k[1:]) for k in r['svd'].keys()])
            break
    
    header = f"{'源层':>4} | {'Jnorm':>8} | {'方法':<14} | {'排名Δ':>8} | {'正确率':>5}→{'':>5} | {'Δ':>6}"
    print(header)
    print("-" * 100)

    items = sorted(all_results.items(), key=lambda x: x[1]['jnorm'], reverse=True)
    for key, r in items:
        s = r['simple']
        lsrc = r['l_src']
        group = r['group']
        print(f"  L{lsrc:2d} | {r['jnorm']:8.0f} | {'简单加法':<14} | "
              f"{s['rank_improv']:+6.2f} | {s['accuracy']:5.1f}→{s['bc_accuracy']:5.1f} | {s['accuracy_delta']:+5.2f}%")
        for k in k_values:
            svd = r['svd'][f'k{k}']
            label = f'svd-k{k}'
            mark = '✅' if svd['accuracy_delta'] > s['accuracy_delta'] else ''
            print(f"  {'':>4} | {'':>8} | {label:<14} | "
                  f"{svd['rank_improv']:+6.2f} | {svd['accuracy']:5.1f}→{svd['bc_accuracy']:5.1f} | {svd['accuracy_delta']:+5.2f}% {mark}")

    # 统计: svd 各k值 vs 简单的胜出情况
    print(f"\n{'='*50}")
    print(f"SVD vs 简单加法 — 胜出统计:")
    print(f"{'k值':>6} | {'准确率优':>8} | {'排名优':>8} | {'准确率均Δ':>10} | {'排名均Δ':>10}")
    print("-" * 50)
    
    for k in k_values:
        better_acc = sum(1 for r in all_results.values() if r['svd'][f'k{k}']['accuracy_delta'] > r['simple']['accuracy_delta'])
        worse_acc = sum(1 for r in all_results.values() if r['svd'][f'k{k}']['accuracy_delta'] < r['simple']['accuracy_delta'])
        better_rank = sum(1 for r in all_results.values() if r['svd'][f'k{k}']['rank_improv'] < r['simple']['rank_improv'])
        avg_acc_delta = np.mean([r['svd'][f'k{k}']['accuracy_delta'] for r in all_results.values()])
        avg_rank_improv = np.mean([r['svd'][f'k{k}']['rank_improv'] for r in all_results.values()])
        total = len(all_results)
        acc_emoji = '✅' if better_acc > worse_acc else '❌'
        rank_emoji = '✅' if better_rank > (total - better_rank) else '❌'
        print(f"  k={k:2d} | {better_acc}/{worse_acc:<5} {acc_emoji} | "
              f"{better_rank}/{total-better_rank:<5} {rank_emoji} | "
              f"{avg_acc_delta:+8.2f}% | {avg_rank_improv:+8.2f}")


if __name__ == "__main__":
    t0 = time.time()
    set_seed(42)

    print("=" * 80)
    print("SVD加权广播 vs 简单加法广播 — 对比实验")
    print("=" * 80)

    # VJP 数据
    jlens_path = os.path.join(os.path.dirname(__file__), 'outputs16', 'jlens_16dir.pt')
    jlens = torch.load(jlens_path, map_location='cpu')
    norms = [jlens[l].norm().item() for l in range(jlens.shape[0])]
    print(f"\nJ_lens 已加载: {jlens.shape}")

    # 模型
    hm = HookedModel(local_files_only=True)

    texts = [
        "中国的首都是北京,它是一个拥有悠久历史的城市。",
        "地球围绕太阳公转,这是万有引力作用的结果。",
        "人工智能正在改变人类的生活方式。",
        "太阳从东方升起,这是自然规律。",
        "清华大学的校训是自强不息,厚德载物。",
    ]

    ALPHA = 0.05
    K_VALUES = [4, 8, 16, 32]
    print(f"\n文本数: {len(texts)}, alpha = {ALPHA}")
    print(f"k值: {K_VALUES}")

    all_results = run_svd_experiment(hm, texts, jlens, norms, alpha=ALPHA, k_values=K_VALUES)
    print_summary(all_results, norms)

    # 保存
    output_path = os.path.join(os.path.dirname(__file__), 'outputs', 'svd_weighted_results.json')
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存: {output_path}")

    elapsed = time.time() - t0
    print(f"\n总耗时: {elapsed:.1f}s ({(elapsed/60):.1f}min)")
