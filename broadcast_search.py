"""
broadcast_search.py -- 广播源层搜索实验

目标：依次以 L2~L26 为广播源，将源层的输出通过并行残差旁路
(加法 + alpha 缩放) 广播到其下游的兄弟层，评估哪种配置
能最接近或改善模型原始性能。

方法：
  - 对每个候选广播源层 l_src (2..25)
  - 广播到目标层组（如: 按间隔采样）
  - 评估广播后的正确 token 命中率、排名变化
  - 最终给出推荐配置
"""

import torch
import torch.nn.functional as F
import numpy as np
import sys, os, time

sys.path.insert(0, os.path.dirname(__file__))
from deepth import HookedModel, set_seed


class BroadcastBypass:
    """
    并行残差旁路广播器。

    在每层 block 的开头，检测是否有来自源层的广播信号需要加入。
    实现方式：使用 pre-forward hook 在层的前向传播前修改输入。
    """

    def __init__(self, hooked_model: HookedModel):
        self.hm = hooked_model
        self.L = hooked_model.num_layers
        self.H = hooked_model.hidden_size
        self.model = hooked_model.model

        # 源层激活缓存 + 广播配置
        self._source_acts = None          # 源层各位置激活 (seq, H)
        self._broadcast_config = {}        # {target_layer: (alpha, source_layer)}
        self._handles = []                 # hook 句柄列表

    def forward_baseline(self, input_ids, attention_mask=None):
        """前向传播获取 baseline 激活和 logits"""
        self.hm.layer_activations = [None] * self.L
        with torch.no_grad():
            logits = self.hm.model(
                input_ids=input_ids, attention_mask=attention_mask,
                output_hidden_states=False, return_dict=True
            ).logits
        activations = torch.stack(self.hm.layer_activations, dim=0)
        return activations, logits

    def set_broadcast(self, l_src: int, alpha: float, target_layers: list):
        """
        注册广播钩子：将 l_src 的输出（带缩放 alpha）加到目标层的输入。

        注意：
          - 必须在 forward 之前调用
          - 需要先调用 capture_source_activations 捕获源层激活
          - 广播在每层 block 的 pre-forward 阶段进行
        """
        self.clear_broadcast()
        self._broadcast_config = {}

        def make_broadcast_hook(l_target, src_acts, alpha_val):
            def pre_hook(module, args):
                hidden_states = args[0] if isinstance(args, (list, tuple)) else args
                bs, seq, hd = hidden_states.shape
                if isinstance(src_acts, list):
                    # 多个源层？在这里简化——只取对应层的
                    pass
                # 广播信号 = alpha * h_source[pos]
                src = src_acts.unsqueeze(0).to(hidden_states.dtype)  # (1, seq, H)
                h_new = hidden_states + alpha_val * src[:, :seq, :]
                return (h_new,) + args[1:] if isinstance(args, tuple) and len(args) > 1 else (h_new,)
            return pre_hook

        for l_tgt in target_layers:
            if l_tgt <= l_src:
                continue  # 只广播到下游
            handle = self.hm.model.model.layers[l_tgt].register_forward_pre_hook(
                make_broadcast_hook(l_tgt, self._source_acts, alpha)
            )
            self._handles.append(handle)
            self._broadcast_config[l_tgt] = (alpha, l_src)

    def capture_and_broadcast(self, input_ids, attention_mask=None,
                              l_src: int = 4, alpha: float = 0.1,
                              target_layers: list = None):
        """
        两次 forward:
          - 第一次: 捕获 l_src 层的激活
          - 第二次: 注册广播钩子，重新 forward

        返回: (baseline_logits, broadcast_logits, baseline_acts)
        """
        # 第一次 forward，捕获源层激活
        baseline_acts, baseline_logits = self.forward_baseline(input_ids, attention_mask)
        seq_len = baseline_acts.shape[2]
        self._source_acts = baseline_acts[l_src, 0, :seq_len].detach().to(torch.float32)

        if target_layers is None:
            target_layers = list(range(l_src + 1, self.L - 1))

        # 注册广播钩子
        self.set_broadcast(l_src, alpha, target_layers)

        # 第二次 forward
        self.hm.layer_activations = [None] * self.L
        with torch.no_grad():
            bc_logits = self.hm.model(
                input_ids=input_ids, attention_mask=attention_mask,
                output_hidden_states=False, return_dict=True
            ).logits

        self.clear_broadcast()
        return baseline_logits, bc_logits, baseline_acts

    def clear_broadcast(self):
        for h in self._handles:
            h.remove()
        self._handles = []
        self._broadcast_config = {}


def evaluate_broadcast(
    hm, texts: list, bc: BroadcastBypass,
    l_src: int, alpha: float, target_layers: list,
    verbose: bool = False
):
    """
    评估特定广播配置的性能。
    返回: { 'accuracy_delta', 'rank_change', 'prob_change', 'logit_change' }
    """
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

        # 获取 baseline + 广播结果
        bl, bcl, acts = bc.capture_and_broadcast(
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
        'rank_std': np.std(all_rank_changes) if len(all_rank_changes) > 1 else 0
    }


def search_best_source(
    hm, texts: list, bc: BroadcastBypass,
    alpha: float = 0.1,
    source_range: tuple = (2, 26),
    broadcast_every: int = 3  # 每隔几层广播一次
):
    """
    扫描所有候选广播源层，找到最佳配置。
    """
    results = []
    L = hm.num_layers

    for l_src in range(source_range[0], source_range[1] + 1):
        # 构建目标层列表：每隔 broadcast_every 层取一个
        target_layers = [t for t in range(l_src + 1, L - 1)]

        if len(target_layers) == 0:
            continue

        # 如果目标层太多，采样减少计算量
        if len(target_layers) > 8:
            step = max(1, len(target_layers) // 8)
            target_layers = target_layers[::step]

        r = evaluate_broadcast(hm, texts, bc, l_src, alpha, target_layers, verbose=False)
        if r is not None:
            r['l_src'] = l_src
            r['n_targets'] = len(target_layers)
            results.append(r)

        print(f"  L{l_src:2d}: 广播到 {len(target_layers)} 层 | "
              f"原正确率 {r['orig_accuracy']:5.1f}% → {r['bc_accuracy']:5.1f}% | "
              f"排名Δ {r['rank_improv']:+6.2f}")

    return results


if __name__ == "__main__":
    t0 = time.time()
    set_seed(42)

    print("=" * 80)
    print("广播源层搜索实验")
    print("=" * 80)

    hm = HookedModel(local_files_only=True)
    bc = BroadcastBypass(hm)

    # 测试文本
    texts = [
        "中国的首都是北京,它是一个拥有悠久历史的城市。",
        "地球围绕太阳公转,这是万有引力作用的结果。",
        "人工智能正在改变人类的生活方式。",
        "太阳从东方升起,这是自然规律。",
    ]

    print(f"\n文本数: {len(texts)}")

    # 参数
    ALPHA = 0.05  # 广播强度
    print(f"\n广播强度 alpha = {ALPHA}")

    print(f"\n扫描广播源 L2 ~ L26...")
    results = search_best_source(hm, texts, bc, alpha=ALPHA, source_range=(2, 26))

    if results:
        # 按准确率变化排序
        results.sort(key=lambda x: x['accuracy_delta'], reverse=True)

        print(f"\n{'='*80}")
        print(f"最佳广播源 TOP 5")
        print(f"{'='*80}")
        for r in results[:5]:
            print(f"  L{r['l_src']:2d} (广播到 {r['n_targets']} 层) → "
                  f"正确率 {r['orig_accuracy']:5.1f}% → {r['bc_accuracy']:5.1f}% | "
                  f"排名Δ {r['rank_improv']:+6.2f} | 概率Δ {r['prob_improv']:+7.5f}")

        print(f"\n最差 TOP 3")
        for r in results[-3:]:
            print(f"  L{r['l_src']:2d} → {r['orig_accuracy']:5.1f}% → {r['bc_accuracy']:5.1f}% | 排名Δ {r['rank_improv']:+6.2f}")

    elapsed = time.time() - t0
    print(f"\n总耗时: {elapsed:.1f}s ({(elapsed/60):.1f}min)")
