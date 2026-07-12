"""
validate_vjp_weighted_broadcast.py -- VJP 加权广播

核心改动 vs 简单加法广播:
  不是直接把 h_source × α 加到 h_target，而是:
    h_target += α × J_l_src · h_source
  
  其中 J_l_src 是源层的 VJP 雅可比矩阵。
  J_l_src · h_source = ∂h_L/∂h_l_src · h_source
  表示: "源层激活的这条信息，到了最后一层会变成什么方向"
  再用这个方向向量注入目标层 → 信息更"精准"

预期: 加权广播的噪声比简单加法小，对正确率的损伤更低，
  甚至可能提升正确率（如果 J_l 确实捕捉到了有用的方向信息）。
"""

import torch
import torch.nn.functional as F
import numpy as np
import sys, os, time, json

sys.path.insert(0, os.path.dirname(__file__))
from deepth import HookedModel, set_seed
from broadcast_search import BroadcastBypass


class WeightedBroadcastBypass(BroadcastBypass):
    """
    加权广播旁路: h_target += α × J_l_src · h_source
    
    使用 VJP 雅可比矩阵 J_l 将源层激活投影到输出空间方向，
    再注入目标层，减少简单加法带来的噪声。
    """

    def __init__(self, hooked_model: HookedModel, jlens: torch.Tensor):
        super().__init__(hooked_model)
        self.jlens = jlens  # (L, H, H) float32
        
    def set_weighted_broadcast(self, l_src: int, alpha: float, target_layers: list):
        """
        注册加权广播钩子:
          h_target_input += α × J_l_src · h_source_pos
        
        其中 J_l_src · h_source 把源层激活投影到输出空间方向。
        """
        self.clear_broadcast()
        self._broadcast_config = {}
        
        J_src = self.jlens[l_src].to(torch.float32)  # (H, H)
        
        def make_proj_hook(l_target, src_acts, J_mat, alpha_val):
            def pre_hook(module, args):
                hidden_states = args[0] if isinstance(args, (list, tuple)) else args
                bs, seq, hd = hidden_states.shape
                
                # 源层激活: (seq, H) → 投影
                # 源层激活: (seq, H)
                src = src_acts[:seq].to(torch.float32)
                # J_l 投影获得方向
                proj = (src @ J_mat.T)  # (seq, H)
                
                # 关键修复: 归一化投影方向到源层激活的幅度
                # 确保引入的信息能量与简单加法一致
                src_norm = src.norm(dim=-1, keepdim=True)  # (seq, 1)
                proj_norm = proj.norm(dim=-1, keepdim=True)  # (seq, 1)
                # 避免除零
                proj_norm = torch.where(proj_norm > 1e-8, proj_norm, torch.ones_like(proj_norm))
                proj_normalized = proj / proj_norm * src_norm  # (seq, H), 保持能量
                
                # 注入 (保持源层能量, 但方向由J_l引导)
                h_new = hidden_states + alpha_val * proj_normalized.unsqueeze(0).to(hidden_states.dtype)
                return (h_new,) + args[1:] if isinstance(args, tuple) and len(args) > 1 else (h_new,)
            return pre_hook

        for l_tgt in target_layers:
            if l_tgt <= l_src:
                continue
            handle = self.hm.model.model.layers[l_tgt].register_forward_pre_hook(
                make_proj_hook(l_tgt, self._source_acts, J_src, alpha)
            )
            self._handles.append(handle)
            self._broadcast_config[l_tgt] = (alpha, l_src)

    def weighted_broadcast(self, input_ids, attention_mask=None,
                           l_src: int = 4, alpha: float = 0.1,
                           target_layers: list = None):
        """加权广播: 先捕获源层激活, 再注册加权钩子, 第二次 forward"""
        baseline_acts, baseline_logits = self.forward_baseline(input_ids, attention_mask)
        seq_len = baseline_acts.shape[2]
        self._source_acts = baseline_acts[l_src, 0, :seq_len].detach().to(torch.float32)

        if target_layers is None:
            target_layers = list(range(l_src + 1, self.L - 1))

        self.set_weighted_broadcast(l_src, alpha, target_layers)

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
        """Override: 使用加权广播"""
        return self.weighted_broadcast(input_ids, attention_mask, l_src, alpha, target_layers)


def evaluate_weighted_broadcast(
    hm, texts, bc_weighted, jlens,
    l_src: int, alpha: float, target_layers: list,
    verbose: bool = False
):
    """评估特定加权广播配置的性能"""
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

        bl, bcl, acts = bc_weighted.weighted_broadcast(
            input_ids, attn, l_src=l_src, alpha=alpha,
            target_layers=target_layers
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


def run_weighted_experiment(hm, texts, jlens, norms, alpha=0.05):
    """对候选层运行加权广播实验，与简单加法对比"""
    from validate_vjp_vs_broadcast import get_candidate_layers
    from broadcast_search import evaluate_broadcast
    from broadcast_search import BroadcastBypass

    candidates = get_candidate_layers(norms)
    bc_simple = BroadcastBypass(hm)
    bc_weighted = WeightedBroadcastBypass(hm, jlens)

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

            # --- 简单加法 ---
            t0 = time.time()
            r_simple = evaluate_broadcast(hm, texts, bc_simple, l_src, alpha, target_layers, verbose=False)
            t_simple = time.time() - t0

            # --- VJP加权广播 ---
            t0 = time.time()
            r_weighted = evaluate_weighted_broadcast(hm, texts, bc_weighted, jlens, l_src, alpha, target_layers)
            t_weighted = time.time() - t0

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
                'weighted': {
                    'rank_improv': r_weighted['rank_improv'],
                    'accuracy': r_weighted['orig_accuracy'],
                    'bc_accuracy': r_weighted['bc_accuracy'],
                    'accuracy_delta': r_weighted['accuracy_delta'],
                    'prob_improv': r_weighted['prob_improv'],
                    'logit_improv': r_weighted['logit_improv'],
                    'rank_std': r_weighted['rank_std'],
                    'pct_improved': r_weighted['pct_rank_improved'],
                    'elapsed': t_weighted,
                },
            }

            print(f"  L{l_src:2d} (Jnorm={norms[l_src]:.0f}):")
            print(f"    简单加法: 排名Δ {r_simple['rank_improv']:+6.2f}  "
                  f"正确率 {r_simple['orig_accuracy']:5.1f}%→{r_simple['bc_accuracy']:5.1f}% "
                  f"(Δ{r_simple['accuracy_delta']:+5.2f}%)")
            print(f"    VJP加权: 排名Δ {r_weighted['rank_improv']:+6.2f}  "
                  f"正确率 {r_weighted['orig_accuracy']:5.1f}%→{r_weighted['bc_accuracy']:5.1f}% "
                  f"(Δ{r_weighted['accuracy_delta']:+5.2f}%) "
                  f"改善位置 {r_weighted['pct_rank_improved']:.1f}%")

    return all_results


def print_summary(all_results, norms):
    print(f"\n{'='*90}")
    print(f"VJP加权广播 vs 简单加法广播 — 对比总结")
    print(f"{'='*90}")
    print(f"{'源层':>4} | {'Jnorm':>8} | {'组别':<12} | {'方法':<8} | {'排名Δ':>8} | {'正确率':>5}→{'':>5} | {'Δ':>6}")
    print("-" * 90)

    items = sorted(all_results.items(), key=lambda x: x[1]['jnorm'], reverse=True)
    for key, r in items:
        s = r['simple']
        w = r['weighted']
        lsrc = r['l_src']
        group = r['group']
        print(f"  L{lsrc:2d} | {r['jnorm']:8.0f} | {group:<12} | 简单    | "
              f"{s['rank_improv']:+6.2f} | {s['accuracy']:5.1f}→{s['bc_accuracy']:5.1f} | {s['accuracy_delta']:+5.2f}%")
        print(f"  {'':>4} | {'':>8} | {'':<12} | VJP加权  | "
              f"{w['rank_improv']:+6.2f} | {w['accuracy']:5.1f}→{w['bc_accuracy']:5.1f} | {w['accuracy_delta']:+5.2f}%")
        print(f"  {'':>4} | {'':>8} | {'':<12} | {'':<8} | {'':>8} | 改善位置: {w['pct_improved']:5.1f}%")

    # 对比统计
    print(f"\n{'='*50}")
    print(f"方法对比:")
    simple_rank = np.mean([r['simple']['rank_improv'] for r in all_results.values()])
    weighted_rank = np.mean([r['weighted']['rank_improv'] for r in all_results.values()])
    simple_acc = np.mean([r['simple']['accuracy_delta'] for r in all_results.values()])
    weighted_acc = np.mean([r['weighted']['accuracy_delta'] for r in all_results.values()])

    print(f"  简单加法: 平均排名Δ={simple_rank:+.2f}, 平均正确率Δ={simple_acc:+.2f}%")
    print(f"  VJP加权:  平均排名Δ={weighted_rank:+.2f}, 平均正确率Δ={weighted_acc:+.2f}%")
    print(f"  差异(加权-简单): 排名Δ={weighted_rank-simple_rank:+.2f}, 正确率Δ={weighted_acc-simple_acc:+.2f}%")

    # 胜出统计
    better_rank = sum(1 for r in all_results.values() if r['weighted']['rank_improv'] < r['simple']['rank_improv'])
    worse_rank = sum(1 for r in all_results.values() if r['weighted']['rank_improv'] > r['simple']['rank_improv'])
    better_acc = sum(1 for r in all_results.values() if r['weighted']['accuracy_delta'] > r['simple']['accuracy_delta'])
    worse_acc = sum(1 for r in all_results.values() if r['weighted']['accuracy_delta'] < r['simple']['accuracy_delta'])
    total = len(all_results)
    print(f"\n  排名改善: 加权更优 {better_rank}/{total}, 简单更优 {worse_rank}/{total}")
    print(f"  正确率:   加权更优 {better_acc}/{total}, 简单更优 {worse_acc}/{total}")


if __name__ == "__main__":
    t0 = time.time()
    set_seed(42)

    print("=" * 80)
    print("VJP加权广播 vs 简单加法广播 — 对比实验")
    print("=" * 80)

    # VJP 数据
    jlens_path = os.path.join(os.path.dirname(__file__), 'outputs16', 'jlens_16dir.pt')
    jlens = torch.load(jlens_path, map_location='cpu')
    norms = [jlens[l].norm().item() for l in range(jlens.shape[0])]
    print(f"\nJ_lens 已加载: {jlens.shape}")

    # 模型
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

    all_results = run_weighted_experiment(hm, texts, jlens, norms, alpha=ALPHA)
    print_summary(all_results, norms)

    # 保存
    output_path = os.path.join(os.path.dirname(__file__), 'outputs', 'weighted_broadcast_results.json')
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存: {output_path}")

    elapsed = time.time() - t0
    print(f"\n总耗时: {elapsed:.1f}s ({(elapsed/60):.1f}min)")
