"""
intervene.py -- 激活干预实验 v2

核心思路: 使用 hook 替换机制在模型前向传播过程中直接干预。

方法:
  1. 第一次 forward: 捕获所有层激活 (baseline)
  2. 第二次 forward: 在目标层 l_target 注册一个"替换 hook"
     当该层运行完后，将其输出替换为源层 l_source 在该位置的输出
  3. 模型继续正常 forward 到最后一层
  4. 对比两次 forward 的 logits 变化

这种方式更稳健，因为模型内部的 position_embeddings、causal mask 等都自动处理。

作者: 朝虚 (Zhaoxu)
"""

import torch
import torch.nn.functional as F
import numpy as np
import sys, os, time
import copy

sys.path.insert(0, os.path.dirname(__file__))
from deepth import HookedModel, rms_norm, set_seed


class ActivationIntervener:
    """
    激活干预器：在模型前向传播过程中替换特定层的输出。

    Example:
        inter = ActivationIntervener(hm)
        # 一次性获取 baseline 激活 + 干预后的结果
        baseline_acts, baseline_logits = inter.get_baseline(input_ids, attn)
        inter.set_intervention(l_target=4, l_source=27, pos=-1)
        _, intervent_logits = inter.get_baseline(input_ids, attn)  # 带了干预钩子
    """

    def __init__(self, hooked_model: HookedModel):
        self.hm = hooked_model
        self.L = hooked_model.num_layers
        self.H = hooked_model.hidden_size
        self.qwenmodel = hooked_model.model.model  # Qwen2Model

        self.intervener_hook_handle = None  # 保存干预钩子的引用
        self._source_activations = None     # 源层激活缓存

    def get_baseline(self, input_ids, attention_mask=None):
        """正向传播，捕获所有层激活"""
        self.hm.layer_activations = [None] * self.L
        with torch.no_grad():
            logits = self.hm.model(
                input_ids=input_ids, attention_mask=attention_mask,
                output_hidden_states=False, return_dict=True
            ).logits
        activations = torch.stack(self.hm.layer_activations, dim=0)
        return activations, logits

    def set_intervention(self, l_target: int, l_source: int, pos: int):
        """
        注册干预钩子：将 l_target 层在 pos 位置的输出替换为 l_source 层的对应位置输出。

        注意：必须在 forward 之前调用，而且这需要两次 forward:
          - 第一次：捕获源层激活
          - 第二次：用替换钩子 re-forward
        """

        def make_replace_hook(src_acts, pos_idx):
            """创建一个替换钩子闭包"""
            def hook(module, input, output):
                hidden = output[0] if isinstance(output, tuple) else output
                # 原始输出
                h_new = hidden.clone()
                # 替换指定位置
                src_h = src_acts[pos_idx:pos_idx+1]  # (1, H) -- keep batch dim
                h_new[:, pos_idx:pos_idx+1] = src_h.to(h_new.dtype)
                if isinstance(output, tuple):
                    return (h_new,) + output[1:]
                return h_new
            return hook

        handle = self.qwenmodel.layers[l_target].register_forward_hook(
            make_replace_hook(self._source_activations, pos)
        )

        # 注册干预钩子
        # 清除旧钩子并注册新钩子
        self.clear_intervention()
        self.intervener_hook_handle = self.qwenmodel.layers[l_target].register_forward_hook(
            make_replace_hook(self._source_activations, pos)
        )

    def clear_intervention(self):
        """清除干预钩子"""
        if self.intervener_hook_handle is not None:
            self.intervener_hook_handle.remove()
            self.intervener_hook_handle = None

    def intervene(self, input_ids, attention_mask=None,
                  l_source: int = 27, l_target: int = 4,
                  positions: list = None) -> dict:
        """
        执行一次完整的干预实验。

        1. 先获取 baseline 和源层所有激活
        2. 再获取源层在目标位置的激活
        3. 重新 forward 并注入源层激活到目标层
        4. 返回对比结果
        """
        seq_len = int(attention_mask.sum().item()) if attention_mask is not None else input_ids.shape[1]
        if positions is None:
            positions = [-1]

        # Step 1: 第一次 forward (baseline + 源层激活)
        baseline_acts, baseline_logits = self.get_baseline(input_ids, attention_mask)

        # Step 2: 获取源层在所有位置的激活
        self._source_activations = baseline_acts[l_source, 0, :seq_len].detach().to(torch.float32)

        results = {}
        for pos in positions:
            if pos < 0:
                pos = seq_len + pos
            if pos < 0 or pos >= seq_len:
                continue

            # Step 3: 注册干预钩子 + re-forward
            self.set_intervention(l_target, l_source, pos)
            self.hm.layer_activations = [None] * self.L
            with torch.no_grad():
                intervened_logits = self.hm.model(
                    input_ids=input_ids, attention_mask=attention_mask,
                    output_hidden_states=False, return_dict=True
                ).logits
            self.clear_intervention()

            # Step 4: 对比
            orig_logits_pos = baseline_logits[0, pos]
            inter_logits_pos = intervened_logits[0, pos]

            # 计算变化
            orig_pred = orig_logits_pos.argmax().item()
            inter_pred = inter_logits_pos.argmax().item()
            orig_top5 = torch.topk(F.softmax(orig_logits_pos, dim=-1), 5)
            inter_top5 = torch.topk(F.softmax(inter_logits_pos, dim=-1), 5)
            correct_id = input_ids[0, pos].item()

            kl = F.kl_div(
                torch.log(F.softmax(inter_logits_pos, dim=-1) + 1e-10),
                F.softmax(orig_logits_pos, dim=-1),
                reduction='sum'
            ).item()

            # 干预层的原始激活（用于分析）
            h_target_orig = baseline_acts[l_target, 0, pos].to(torch.float32)
            h_source_vec = self._source_activations[pos].to(torch.float32)

            results[pos] = {
                'orig_pred': orig_pred,
                'inter_pred': inter_pred,
                'correct_id': correct_id,
                'orig_is_correct': orig_pred == correct_id,
                'inter_is_correct': inter_pred == correct_id,
                'pred_changed': inter_pred != orig_pred,
                'kl': kl,
                'orig_top5_ids': orig_top5.indices.tolist(),
                'inter_top5_ids': inter_top5.indices.tolist(),
                'h_target_norm': h_target_orig.norm().item(),
                'h_source_norm': h_source_vec.norm().item(),
                'cosine_sim': F.cosine_similarity(
                    h_target_orig.unsqueeze(0),
                    h_source_vec.unsqueeze(0)
                ).item()
            }

        return results

    def pretty_print(self, results: dict, input_ids, tokenizer, seq_len: int):
        """美化打印结果"""
        tokens = [tokenizer.decode([idx.item()]).strip() for idx in input_ids[0, :seq_len]]

        for pos, r in sorted(results.items()):
            correct_tok = tokenizer.decode([r['correct_id']]).strip() if r['correct_id'] > 0 else "N/A"
            orig_tok = tokenizer.decode([r['orig_pred']]).strip()
            inter_tok = tokenizer.decode([r['inter_pred']]).strip()

            print(f"\n  位置 {pos}: \"{tokens[pos]}\"")
            print(f"    正确: \"{correct_tok}\"")
            print(f"    原始: \"{orig_tok}\" {'✅' if r['orig_is_correct'] else '❌'}")
            print(f"    干预: \"{inter_tok}\" {'✅' if r['inter_is_correct'] else '❌'}")
            print(f"    预测改变: {'✅' if r['pred_changed'] else '❌'}")
            print(f"    KL(干预||原始) = {r['kl']:.4f}")
            print(f"    余弦相似度(h_target, h_source) = {r['cosine_sim']:.4f}")

            # Top-5 对比
            print(f"    原始 Top-5:")
            top5_orig = [tokenizer.decode([idx]).strip() for idx in r['orig_top5_ids']]
            for tok in top5_orig:
                print(f"      \"{tok}\"")
            print(f"    干预后 Top-5:")
            top5_inter = [tokenizer.decode([idx]).strip() for idx in r['inter_top5_ids']]
            for tok in top5_inter:
                print(f"      \"{tok}\"")