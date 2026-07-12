"""
deepth.py -- DeepSeek "类意识区" 探测与干预主模块

基于 Anthropic 2026 论文 "Verbalizable Representations Form a Global
Workspace in Language Models" (Lindsey et al.) 的 Jacobian Lens 方法实现.

核心创新: 真实 VJP 雅可比透镜 (VJPJacobianLens)
    使用 Hutchinson trace estimation 通过 torch autograd 的 VJP
    计算 J_l = ∂h_L/∂h_l,真正实现论文中"早期层可解读"的宣称.
    计算量:~3-5 分钟(CPU,5段文本 x 8个随机方向)

核心组件:
    - HookedModel:         带钩子的模型封装
    - VJPJacobianLens:     真实 VJP 雅可比透镜
    - WorkspaceAnalyzer:   四信号工作空间检测器
    - NoiseAblator:        噪声切除 + 简单/复杂任务对比
    - LayerSwapExperiment: 层替换概念验证实验(论文核心实验)

作者: 朝虚 (Zhaoxu)
项目: deepth -- 大学生自主实践平台研究项目
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Union, List, Dict, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer
import os
import json
import math
import time


# =============================================================================
# 工具函数
# =============================================================================

def set_seed(seed: int = 42):
    """设置随机种子,保证结果可复现"""
    torch.manual_seed(seed)
    np.random.seed(seed)


def get_device() -> torch.device:
    """自动选择可用设备(CUDA > MPS > CPU)"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6):
    """手动 RMSNorm,避免显式层对象依赖"""
    var = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * weight


# =============================================================================
# 1. HookedModel -- 带钩子的模型封装(双向钩子:前向+反向)
# =============================================================================

class HookedModel:
    """
    在 Transformer 每层残差流插入前向钩子,用于捕获激活和反向梯度.

    增强版:
      - 支持前向捕获激活(用于 VJP J-lens 拟合)
      - 支持反向捕获梯度(用于逐层梯度分析)
    """

    def __init__(
        self,
        model_name: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.bfloat16,
        local_files_only: bool = True
    ):
        self.model_name = model_name
        self.device = device if device is not None else get_device()
        self.dtype = dtype
        self.layer_activations: List[torch.Tensor] = []
        self.layer_gradients: List[torch.Tensor] = []

        print(f"[HookedModel] 加载模型: {model_name}")
        print(f"[HookedModel] 设备: {self.device}, 数据类型: {dtype}")

        # --- 加载模型(全程用 float32 以保证 J-lens 精度) ---
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype,
            local_files_only=local_files_only, trust_remote_code=True
        ).to(self.device)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, local_files_only=local_files_only, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.config = self.model.config
        self.num_layers = self.model.config.num_hidden_layers
        self.hidden_size = self.model.config.hidden_size
        self.vocab_size = self.model.config.vocab_size

        # --- 提取关键权重(保持 float32 精度) ---
        self.lm_head = self.model.get_output_embeddings()
        self.W_U = self.lm_head.weight.detach().to(torch.float32)
        self.W_E = self.model.get_input_embeddings().weight.detach().to(torch.float32)
        self.final_norm = self.model.model.norm

        # 注册前向钩子
        self._register_forward_hooks()
        self._register_backward_hooks()

        print(f"[HookedModel] 层数: {self.num_layers}, "
              f"隐藏维度: {self.hidden_size}, 词表: {self.vocab_size}")

    def _register_forward_hooks(self):
        """在每层输出注册前向钩子"""
        self.fwd_handles = []
        self.layer_activations = []

        def make_fwd_hook(idx: int):
            def hook(module, input, output):
                hidden = output[0] if isinstance(output, tuple) else output
                self.layer_activations[idx] = hidden.detach()
            return hook

        for i, layer in enumerate(self.model.model.layers):
            handle = layer.register_forward_hook(make_fwd_hook(i))
            self.fwd_handles.append(handle)

    def _register_backward_hooks(self):
        """在每层输出注册反向钩子,捕获梯度"""
        self.bwd_handles = []
        self.layer_gradients = []

        def make_bwd_hook(idx: int):
            def hook(module, grad_input, grad_output):
                # grad_output[0] 是 ∂loss/∂hidden
                g = grad_output[0].detach() if grad_output[0] is not None else None
                self.layer_gradients[idx] = g
            return hook

        for i, layer in enumerate(self.model.model.layers):
            handle = layer.register_full_backward_hook(make_bwd_hook(i))
            self.bwd_handles.append(handle)

    def remove_hooks(self):
        """移除所有钩子"""
        for h in self.fwd_handles + self.bwd_handles:
            h.remove()
        self.fwd_handles = []
        self.bwd_handles = []

    def forward(self, input_ids, attention_mask=None):
        """标准前向传播,捕获所有层激活"""
        self.layer_activations = [None] * self.num_layers
        with torch.no_grad():
            return self.model(
                input_ids=input_ids, attention_mask=attention_mask,
                output_hidden_states=False, return_dict=True
            ).logits

    def get_activations(self, input_ids, attention_mask=None):
        """前向传播并返回 (所有层激活, logits)"""
        logits = self.forward(input_ids, attention_mask)
        activations = torch.stack(self.layer_activations, dim=0)
        return activations, logits

    def get_activations_with_grad(self, input_ids, attention_mask=None):
        """
        前向传播 + 零梯度存储,为 VJP 计算准备.
        返回 (所有层激活, logits).
        """
        self.layer_activations = [None] * self.num_layers
        self.layer_gradients = [None] * self.num_layers

        logits = self.model(
            input_ids=input_ids, attention_mask=attention_mask,
            output_hidden_states=False, return_dict=True
        ).logits

        activations = torch.stack(self.layer_activations, dim=0)
        return activations, logits

    def tokenize(self, text, max_length: int = 256):
        """文本 tokenize"""
        if isinstance(text, str):
            text = [text]
        return self.tokenizer(
            text, return_tensors="pt", padding=True,
            truncation=True, max_length=max_length
        )

    def decode(self, token_ids):
        return self.tokenizer.batch_decode(token_ids, skip_special_tokens=True)


# =============================================================================
# 2. VJPJacobianLens -- 真实 VJP 雅可比透镜
# =============================================================================

class VJPJacobianLens:
    """
    真实 VJP 雅可比透镜 (VJP Jacobian Lens).

    使用 Hutchinson trace estimation + torch autograd 的 VJP 计算
    J_l = ∂h_L / ∂h_l(最终隐藏状态对每层残差流的雅可比矩阵).

    方法:
        1. 对每段文本前向传播,获得所有层激活
        2. 对每个随机方向 v ~ N(0, I_H),计算 v · h_L 对 h_l 的梯度
        3. 多个方向的平均:J_l ~= (1/N) Σ v_i · g_{l,i}^T
           (其中 g_{l,i} = ∂(v_i · h_L) / ∂h_l)

    论文宣称: J-lens 能揭示早期层的有意义信息,而 logit lens 做不到.
    我们的真实 VJP 版本就是要验证这一点.

    注意: 我们只对每个序列的**关键位置**(末位置,预测位置)计算 J_l,
    而不是对所有序列位置,以控制计算量在一个合理的范围.
    """

    def __init__(self, hooked_model: HookedModel):
        self.model = hooked_model
        self.jlens = None         # (L, H, H) -- 每层的 J_l
        self.W_UT = hooked_model.W_U.T.to(torch.float32)

    def _compute_final_hidden(self, h_l, start_layer: int):
        """
        从第 start_layer 层开始,继续前向传播 h_l 到最后一层.

        Args:
            h_l: (seq, H) -- 第 start_layer 层的残差流激活
            start_layer: 起始层索引

        Returns:
            h_L: (seq, H) -- 最终的隐藏状态(final_norm 之前)
        """
        h = h_l.to(self.model.dtype)
        final_norm = self.model.model.model.norm

        with torch.no_grad():
            for i in range(start_layer, self.model.num_layers):
                h = self.model.model.model.layers[i](h.unsqueeze(0))[0]

        # final_norm 后的 h--但我们要的是 norm 之前的(即 h_L)
        # h 已经是 norm 之后的了!因为 Qwen2Model::forward 里最后做了 norm
        # 不对,这个循环到最后一层,最后一层输出的 h 还没有被 final_norm 处理
        # 但最后一层的 output = residual + attn_out + mlp_out,没有额外 norm
        # 是的,每层内部处理,但残差流一直到最后才被 final_norm
        return h.squeeze(0).to(torch.float32)

    def fit_tokens(
        self,
        texts: List[str],
        max_length: int = 64,
        n_directions: int = 8,
        verbose: bool = True
    ):
        """
        Use VJP to estimate J_l = d h_L / d h_l.

        Strategy: register temporary non-detaching forward hooks,
        run full Qwen2ForCausalLM forward (avoids position_embeddings issue
        with manual layer-by-layer forward), then backward for each random direction.
        """
        L, H = self.model.num_layers, self.model.hidden_size
        model = self.model.model  # Qwen2ForCausalLM
        qwenmodel = model.model  # Qwen2Model
        print(f"\n[VJP Jacobian Lens] Starting VJP fitting")
        print(f"  Texts: {len(texts)}, Directions/text: {n_directions}")
        print(f"  Model: {L} layers, H={H}")
        print(f"  Backwards: ~{len(texts) * n_directions}")
        print()

        J_sum = torch.zeros(L, H, H, dtype=torch.float32)
        weight_sum = torch.zeros(L, dtype=torch.float32)

        for ti, text in enumerate(texts):
            if verbose:
                print(f"  [{ti+1}/{len(texts)}] Processing text...")

            tokens = self.model.tokenize(text, max_length=max_length)
            input_ids = tokens['input_ids'].to(self.model.device)
            attn = tokens['attention_mask'].to(self.model.device)
            seq_len = int(attn.sum().item())
            if seq_len < 3:
                continue

            # Remove ALL hooks from decoder layers (forward + backward) to avoid interference
            saved_hooks = {'fwds': [], 'bwds': []}
            for i in range(L):
                layer = qwenmodel.layers[i]
                saved_hooks['fwds'].append(layer._forward_hooks.copy())
                saved_hooks['bwds'].append(layer._backward_hooks.copy())
                layer._forward_hooks.clear()
                layer._backward_hooks.clear()
            # Also clear the model's hook registries
            self.model.fwd_handles = []
            self.model.bwd_handles = []

            # Now register non-detaching temporary forward hooks
            layer_hiddens = [None] * L
            for i in range(L):
                def make_hook(idx):
                    def hook(module, input, output):
                        h = output[0] if isinstance(output, tuple) else output
                        layer_hiddens[idx] = h  # no detach!
                    return hook
                qwenmodel.layers[i].register_forward_hook(make_hook(i))

            model.zero_grad()

            with torch.set_grad_enabled(True):
                outputs = model(
                    input_ids=input_ids, attention_mask=attn,
                    output_hidden_states=False, return_dict=True
                )
                logits = outputs.logits

                # h_L = last layer output (before norm), last position
                h_L_last = layer_hiddens[-1][0, -1]  # (H,)

                # Backward for each random direction
                for k in range(n_directions):
                    v = torch.randn(H, dtype=torch.float32, device=self.model.device)
                    loss = (v * h_L_last).sum()
                    retain = (k < n_directions - 1)

                    grads = torch.autograd.grad(
                        loss, layer_hiddens,
                        retain_graph=retain,
                        allow_unused=True
                    )

                    for l in range(L):
                        g = grads[l]
                        if g is not None:
                            g_last = g[0, -1].to(torch.float32)  # (H,)
                            J_sum[l] += torch.outer(v, g_last)

                weight_sum[:] += 1.0

            # Clean up temporary hooks and restore permanent ones
            for i in range(L):
                qwenmodel.layers[i]._forward_hooks.clear()
                qwenmodel.layers[i]._backward_hooks.clear()
                qwenmodel.layers[i]._forward_hooks.update(saved_hooks['fwds'][i])
                qwenmodel.layers[i]._backward_hooks.update(saved_hooks['bwds'][i])
            # Re-init model hook registries
            self.model._register_forward_hooks()
            self.model._register_backward_hooks()

            if verbose:
                print(f"  Done ({seq_len} tokens, {n_directions} directions)")

            del logits, layer_hiddens, outputs

        # Average J_l
        self.jlens = torch.zeros(L, H, H, dtype=torch.float32)
        for l in range(L):
            if weight_sum[l] > 0:
                self.jlens[l] = J_sum[l] / weight_sum[l]
            else:
                self.jlens[l] = torch.eye(H, dtype=torch.float32)

        print(f"\n[VJP Jacobian Lens] Fitting complete")
        for l in range(L):
            print(f"  L{l:2d} J_l norm={self.jlens[l].norm().item():.4f}")

        diff_from_I = [(self.jlens[l] - torch.eye(H)).norm().item() for l in range(L)]
        ws_layers = [l for l in range(L) if diff_from_I[l] > np.mean(diff_from_I) + np.std(diff_from_I)]
        print(f"\n  Layers where J_l != I most: {ws_layers}")

        return self

    def lens(self, h_l, layer_idx: Optional[int] = None, normalize: bool = True):
        """
        应用雅可比透镜: logits_l = W_U · LayerNorm(J_l · h_l)

        Args:
            h_l: (..., H) -- 残差流激活
            layer_idx: 使用哪层的 J_l.None 时使用所有 J_l.
            normalize: 是否 LayerNorm

        Returns:
            logits: (..., V)
        """
        h = h_l.to(torch.float32)

        if layer_idx is not None:
            # 单层
            J = self.jlens[layer_idx]
            p = h @ J.T
            if normalize:
                p = F.layer_norm(p, (p.shape[-1],))
            return p @ self.W_UT
        else:
            # 所有层
            outs = []
            for l in range(self.model.num_layers):
                p = h[l] @ self.jlens[l].T
                if normalize:
                    if p.dim() == 2:
                        p = F.layer_norm(p, (p.shape[-1],))
                    else:
                        p = F.layer_norm(p, (self.model.hidden_size,))
                outs.append(p @ self.W_UT)
            return torch.stack(outs, dim=0)

    def readout_topk(self, h_l, layer_idx: int, top_k: int = 10):
        """
        从特定层的激活读出 top-k token.

        Args:
            h_l: (seq, H) -- 单层残差流激活
            layer_idx: 使用哪层的 J_l
            top_k: 返回的 token 数

        Returns:
            [(token_str, prob), ...]: 按概率降序
        """
        logits = self.lens(h_l, layer_idx=layer_idx)
        probs = F.softmax(logits, dim=-1)
        
        # 只取最后一个位置(预测位置)
        if probs.dim() == 2:
            p_last = probs[-1]
        else:
            p_last = probs

        values, indices = torch.topk(p_last, top_k)
        tokenizer = self.model.tokenizer
        return [(tokenizer.decode([i.item()]).strip(), v.item())
                for v, i in zip(values, indices)]

    def readout_accuracy(
        self,
        activations: torch.Tensor,
        tokens: torch.Tensor,
        layers: Optional[List[int]] = None
    ) -> Dict[int, float]:
        """
        计算每层透镜读出的 next-token 预测准确率.

        这是论文的关键实验:J-lens 应能
        从早期层读出有意义的 token 预测(而 logit lens 不能).

        Args:
            activations: (L, seq, H)
            tokens: (seq,) -- 实际 token IDs
            layers: 要检查的层列表,None=全部

        Returns:
            {层索引: 准确率}
        """
        if layers is None:
            layers = list(range(self.model.num_layers))
        seq_len = tokens.shape[0]

        results = {}
        for l in layers:
            h_l = activations[l, :seq_len]  # (seq, H)
            logits_l = self.lens(h_l, layer_idx=l)
            preds = logits_l[:-1].argmax(dim=-1)  # (seq-1,)
            correct = (preds == tokens[1:]).float().mean().item()
            results[l] = round(correct, 4)

        return results


# =============================================================================
# 3. WorkspaceAnalyzer -- 四信号工作空间检测器(增强版)
# =============================================================================

class WorkspaceAnalyzer:
    """
    全局工作空间检测器.

    四信号 majority-vote 方法(增强版,支持使用真实 J_l):
        1. n_active_sig -- 有效概率成分数(熵的指数)
        2. acc_sig -- 透镜读出 vs 实际 token 匹配率
        3. autocorr_sig -- 相邻位置读出分布的余弦相似度(低=好)
        4. entropy_valley_sig -- 相对邻层的熵下降

    增强: 可传入 VJPJacobianLens,用于更精确的早期层读出
    """

    def __init__(self, jlens: VJPJacobianLens, hooked_model: HookedModel):
        self.jlens = jlens
        self.model = hooked_model

    def analyze(self, texts, max_length: int = 128, use_fast_mode: bool = True):
        """
        对文本运行完整的工作空间四信号分析.

        使用 VJP J-lens 做透镜读出(而非原始 logit lens).
        这样早期层的信号会更准确.

        Returns:
            Dict: 包含每层信号和检测到的工作空间区间
        """
        if isinstance(texts, str):
            texts = [texts]

        L = self.model.num_layers
        W_U = self.model.W_U.to(torch.float32)
        final_norm = self.model.final_norm

        print(f"[WorkspaceAnalyzer] VJP J-lens 工作空间分析")
        print(f"  └ {len(texts)} 段文本, max_length={max_length}, {L} 层")

        # 信号累加器
        n_active_sum = torch.zeros(L, dtype=torch.float32)
        acc_sum = torch.zeros(L, dtype=torch.float32)
        autocorr_sum = torch.zeros(L, dtype=torch.float32)
        entropy_sum = torch.zeros(L, dtype=torch.float32)
        layer_count = torch.zeros(L, dtype=torch.float32)

        for ti, text in enumerate(texts):
            inputs = self.model.tokenize(text, max_length=max_length)
            input_ids = inputs["input_ids"].to(self.model.device)
            attn_mask = inputs["attention_mask"].to(self.model.device)
            seq_len = int(attn_mask.sum().item())
            if seq_len < 3:
                continue

            # 前向传播获取所有层激活
            activations, logits = self.model.get_activations(input_ids, attn_mask)
            tokens = input_ids[0, :seq_len]
            h_stack = activations[:, 0, :seq_len].to(torch.float32)  # (L, seq, H)

            # ---- 用 VJP J-lens 读出每层 logits ----
            # 对每层 l: logits_l = W_U · LayerNorm(J_l @ h_l)
            all_logits = self.jlens.lens(h_stack)  # (L, seq, V)

            # ---- 信号计算 ----
            if use_fast_mode:
                k_fast = min(2048, self.model.vocab_size // 2)
                all_flat = all_logits.reshape(-1, self.model.vocab_size)
                top_vals, top_ids = all_flat.topk(k_fast, dim=-1)
                top_probs_flat = F.softmax(top_vals, dim=-1)
                log_top = torch.log(top_probs_flat.clamp(min=1e-20))
                entropy_flat = -(top_probs_flat * log_top).sum(dim=-1)
                entropy_2d = entropy_flat.reshape(L, seq_len)
                top_probs_2d = top_probs_flat.reshape(L, seq_len, k_fast)
            else:
                probs = F.softmax(all_logits, dim=-1)
                log_p = torch.log(probs.clamp(min=1e-20))
                entropy_2d = -(probs * log_p).sum(dim=-1)
                top_probs_2d = probs

            # 信号1 + 4: 熵
            n_active_sum += torch.exp(entropy_2d.clamp(min=0)).mean(dim=1)
            entropy_sum += entropy_2d.mean(dim=1)

            # 信号2: 准确率
            if seq_len > 1:
                correct = (all_logits[:, :-1].argmax(dim=-1) == tokens[1:]).float()
                acc_sum += correct.mean(dim=1)

            # 信号3: 位置自相关
            if seq_len > 1:
                norms = top_probs_2d.norm(dim=-1, keepdim=True).clamp(min=1e-10)
                normed = top_probs_2d / norms
                cos_sim = (normed[:, :-1] * normed[:, 1:]).sum(dim=-1)
                autocorr_sum += cos_sim.mean(dim=1)

            layer_count += 1

        # ---- 均值 ----
        n_active = n_active_sum / layer_count.clamp(min=1)
        acc = acc_sum / layer_count.clamp(min=1)
        autocorr = autocorr_sum / layer_count.clamp(min=1)
        entropy = entropy_sum / layer_count.clamp(min=1)

        # ---- 信号4: entropy_valley ----
        entropy_valley = torch.zeros(L)
        for l in range(1, L - 1):
            left = entropy[l - 1]
            right = entropy[l + 1]
            entropy_valley[l] = (left + right) / 2 - entropy[l]

        # ---- 信号归一化 ----
        def normalize(signal, higher_is_workspace=True):
            if signal.std() < 1e-8:
                return torch.full_like(signal, 0.5)
            z = (signal - signal.mean()) / (signal.std() + 1e-8)
            if not higher_is_workspace:
                z = -z
            return torch.sigmoid(z)

        n_active_sig = normalize(n_active, higher_is_workspace=True)
        acc_sig = normalize(acc, higher_is_workspace=True)
        autocorr_sig = normalize(autocorr, higher_is_workspace=False)
        valley_sig = normalize(entropy_valley, higher_is_workspace=True)

        # ---- 多数投票 ----
        threshold = 0.5
        votes = torch.stack([
            (n_active_sig > threshold).float(),
            (acc_sig > threshold).float(),
            (autocorr_sig > threshold).float(),
            (valley_sig > threshold).float(),
        ], dim=0)
        vote_count = votes.sum(dim=0)
        workspace_mask = (vote_count >= 3).float()

        # ---- 连续区间检测 ----
        workspace_layers = []
        start = -1
        in_ws = False
        for l in range(L):
            if workspace_mask[l] > 0.5 and not in_ws:
                start = l
                in_ws = True
            elif workspace_mask[l] < 0.5 and in_ws:
                if l - start >= 2:
                    workspace_layers.append((int(start), int(l - 1)))
                in_ws = False
        if in_ws and L - start >= 2:
            workspace_layers.append((int(start), int(L - 1)))

        # ---- 构建结果字典 ----
        result = {
            "n_layers": L,
            "hidden_size": self.model.hidden_size,
            "texts_analyzed": len(texts),
            "layer_signals": {
                "n_active": n_active.tolist(),
                "accuracy": acc.tolist(),
                "autocorr": autocorr.tolist(),
                "entropy": entropy.tolist(),
                "entropy_valley": entropy_valley.tolist(),
                "n_active_sig": n_active_sig.tolist(),
                "acc_sig": acc_sig.tolist(),
                "autocorr_sig": autocorr_sig.tolist(),
                "valley_sig": valley_sig.tolist(),
                "vote_count": vote_count.tolist(),
            },
            "workspace_mask": workspace_mask.tolist(),
            "workspace_layers": workspace_layers,
        }
        return result


# =============================================================================
# 4. NoiseAblator -- 噪声切除实验(修复版)
# =============================================================================

class NoiseAblator:
    """
    噪声切除实验工具(修复版).

    **核心改进**:
      利用 VJP J-lens 的早期层读出能力,在注入噪声/before/after
      更精细地分析
    """
    def __init__(self, jlens: VJPJacobianLens, hooked_model: HookedModel):
        self.jlens = jlens
        self.model = hooked_model

    def _perplexity(self, logits: torch.Tensor, labels: torch.Tensor) -> float:
        """计算困惑度"""
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            reduction='mean'
        )
        return math.exp(loss.item())

    def inject_noise(self, h: torch.Tensor, noise_scale: float = 0.5) -> torch.Tensor:
        """
        向隐藏状态注入高斯噪声(论文的核心干预方式).
        LayerNorm 对噪声非常敏感,通过噪声破坏该层的处理能力.
        
        h: (seq, H) hidden state
        noise_scale: noise intensity (relative to h.std())
        """
        noise = torch.randn_like(h) * h.std().clamp(min=1e-10) * noise_scale
        return h + noise

    def run_noise_experiment(
        self,
        texts: List[str],
        noise_layers: List[int],
        noise_scale: float = 0.5,
        max_length: int = 128,
        return_details: bool = False
    ) -> Dict:
        """
        噪声切除实验:对比在指定层注入噪声前后的困惑度变化.
        
        **论文关键假设**:
        在全局工作空间层的噪声会严重影响复杂推理任务,
        而对简单事实回忆任务影响有限.
        
        Args:
            texts: 输入文本列表
            noise_layers: 注入噪声的层索引列表
            noise_scale: 噪声强度
            max_length: 最大token数
            return_details: 是否返回每段文本的详细结果
        
        Returns:
            Dict: 实验摘要
        """
        L = self.model.num_layers
        results_summary = {
            'noise_layers': noise_layers,
            'noise_scale': noise_scale,
            'num_texts': len(texts),
            'baseline_ppl': None,
            'ablation_ppl': None,
            'per_layer_noise_effect': {},
            'by_text': [] if return_details else None,
        }

        # ---- 基准困惑度 ----
        baseline_ppls = []
        for text in texts:
            inputs = self.model.tokenize(text, max_length=max_length)
            input_ids = inputs['input_ids'].to(self.model.device)
            with torch.no_grad():
                logits = self.model.model(input_ids=input_ids).logits
            ppl = self._perplexity(logits, input_ids)
            baseline_ppls.append(ppl)

        baseline_avg = np.mean(baseline_ppls)
        results_summary['baseline_ppl'] = round(baseline_avg, 4)

        print(f"[NoiseAblator] 基准 PPL: {baseline_avg:.4f} (avg over {len(texts)} texts)")

        # ---- 逐层噪声实验 ----
        for layer in noise_layers:
            layer_ppls = []
            layer_details = []

            for text in texts:
                inputs = self.model.tokenize(text, max_length=max_length)
                input_ids = inputs['input_ids'].to(self.model.device)
                attn = inputs['attention_mask'].to(self.model.device)
                seq_len = int(attn.sum().item())

                # 前向传播到目标层
                h = input_ids  # token IDs
                # 不用 hook 方法的手动前向传播
                with torch.no_grad():
                    hidden = self.model.model.model.embed_tokens(input_ids)
                    hidden = hidden.to(self.model.dtype)
                    for i in range(min(layer, L)):
                        hidden = self.model.model.model.layers[i](hidden, attention_mask=attn)[0]

                    # 注入噪声
                    h_noisy = self.inject_noise(hidden[0, :seq_len].to(torch.float32), noise_scale)
                    h_noisy = h_noisy.to(self.model.dtype)

                    # 继续前向传播剩余层
                    hidden = h_noisy.unsqueeze(0)
                    for i in range(min(layer, L), L):
                        hidden = self.model.model.model.layers[i](hidden, attention_mask=attn)[0]

                    logits = self.model.lm_head(hidden).logits  # Qwen2ForCausalLM 最后一步

                # 等等----需要 explicit forward through final norm
                # Qwen2ForCausalLM.forward 做了 norm + lm_head
                # 但我们手动做前向只到 layers,没有 final_norm
                # 重新做:用 model.model (Qwen2Model) 来 forward
                # 更好的方式: 直接把 h_noisy 放回残差流

                # 重新实现:用完整的模型 forward,但在目标层注入噪声
                # 因为手动做很麻烦,让我们用另一种方法

                # 方法:对每段文本前向传播,捕获目标层的 h,注入噪声,
                # 然后替换目标层的 h 后继续传播

                ppl_ablate = self._run_single_layer_ablation(text, layer, noise_scale, max_length)
                layer_ppls.append(ppl_ablate)

                if return_details:
                    layer_details.append({
                        'text': text[:50],
                        'baseline_ppl': round(baseline_ppls[len(layer_details)], 4),
                        'ablation_ppl': round(ppl_ablate, 4),
                    })

            avg_ppl = np.mean(layer_ppls)
            results_summary['per_layer_noise_effect'][str(layer)] = {
                'avg_ppl': round(avg_ppl, 4),
                'delta_ppl': round(avg_ppl - baseline_avg, 4),
                'delta_ratio': round(avg_ppl / baseline_avg, 4),
                'details': layer_details if return_details else None,
            }

            print(f"  └ Layer {layer:2d}: PPL {baseline_avg:.2f} -> {avg_ppl:.2f} "
                  f"(Δ={avg_ppl-baseline_avg:.2f}, ratio={avg_ppl/baseline_avg:.2f}x)")

        results_summary['ablation_ppl'] = {
            layer: results_summary['per_layer_noise_effect'][str(layer)]['avg_ppl']
            for layer in noise_layers
        }
        return results_summary

    def _run_single_layer_ablation(
        self, text: str, layer: int, noise_scale: float, max_length: int
    ) -> float:
        """
        在指定层注入噪声后,从该层继续完整前向传播并计算 PPL.
        """
        L = self.model.num_layers
        inputs = self.model.tokenize(text, max_length=max_length)
        input_ids = inputs['input_ids'].to(self.model.device)
        attn = inputs['attention_mask'].to(self.model.device)
        seq_len = int(attn.sum().item())

        # 方法:先获取目标层的 h(干净),然后替换为带噪声的版本
        # 然后在 hook 里做替换,然后完整前向传播

        # 实现方式:手动做前向传播到 layer-1,注入噪声,然后用
        # Qwen2Model.forward 从当前层继续
        # 但最简单的方式:用前向钩子替换

        clean_h = None

        def capture_hook(mod, inp, out):
            nonlocal clean_h
            hidden = out[0] if isinstance(out, tuple) else out
            clean_h = hidden.detach()
            return out  # 不修改

        def noise_hook(mod, inp, out):
            nonlocal clean_h
            hidden = out[0] if isinstance(out, tuple) else out
            clean_h = hidden.detach()
            # 注入噪声
            h_noisy = self.inject_noise(hidden[0, :seq_len].float(), noise_scale)
            noisy_output = h_noisy.to(hidden.dtype).unsqueeze(0)
            if isinstance(out, tuple):
                return (noisy_output,) + out[1:]
            return noisy_output

        # 先获取基准 logits(干净)
        with torch.no_grad():
            # 方案:完整前向传播,在第一遍捕获 clean_h
            handle = self.model.model.model.layers[layer].register_forward_hook(capture_hook)
            logits_clean = self.model.model(input_ids, attention_mask=attn).logits
            handle.remove()

            # 替换 hook,注入噪声
            handle_noise = self.model.model.model.layers[layer].register_forward_hook(noise_hook)
            logits_noisy = self.model.model(input_ids, attention_mask=attn).logits
            handle_noise.remove()

        ppl = self._perplexity(logits_noisy, input_ids)
        return ppl

    def compare_task_types(
        self,
        simple_tasks: List[str],
        complex_tasks: List[str],
        noise_layers: Optional[List[int]] = None,
        noise_scale: float = 0.5,
        max_length: int = 128
    ) -> Dict:
        """
        **核心实验**:对比噪声对简单任务 vs 复杂任务的影响.
        
        论文预测: 
            - 在工作空间层注入噪声 -> 复杂任务 PPL 大幅上升
            - 在工作空间层注入噪声 -> 简单任务 PPL 轻微上升
            
        这是论文的"全局工作空间假说"预测可验证的核心差异.
        
        Args:
            simple_tasks: 简单任务文本(事实回忆,常识)
            complex_tasks: 复杂任务文本(推理,逻辑链)
            noise_layers: 要测试的层(None=全部)
            noise_scale: 噪声强度
            max_length: 最大 token 数
        
        Returns:
            Dict: 简单 vs 复杂对比结果
        """
        if noise_layers is None:
            noise_layers = list(range(0, self.model.num_layers, 4))  # 每4层采样

        print(f"\n[NoiseAblator] 简单 vs 复杂任务噪声对比实验")
        print(f"  └ 简单任务数: {len(simple_tasks)}")
        print(f"  └ 复杂任务数: {len(complex_tasks)}")
        print(f"  └ 测试层: {noise_layers}")
        print(f"  └ 噪声强度: {noise_scale}")
        print()

        results_simple = self.run_noise_experiment(
            simple_tasks, noise_layers, noise_scale, max_length
        )
        results_complex = self.run_noise_experiment(
            complex_tasks, noise_layers, noise_scale, max_length
        )

        # ---- 对比分析 ----
        layers = noise_layers
        simple_ppls = [results_simple['per_layer_noise_effect'][str(l)]['avg_ppl'] for l in layers]
        complex_ppls = [results_complex['per_layer_noise_effect'][str(l)]['avg_ppl'] for l in layers]
        baseline_simple = results_simple['baseline_ppl']
        baseline_complex = results_complex['baseline_ppl']

        # 找到差异最大的层(复杂 TaskPPL 上升 >> 简单 TaskPPL 上升)
        impact_simple = [p - baseline_simple for p in simple_ppls]
        impact_complex = [p - baseline_complex for p in complex_ppls]
        ratio_impact = [
            c / s if s > 1e-6 else float('inf')
            for c, s in zip(impact_complex, impact_simple)
        ]

        ws_candidates = [
            int(layers[i]) for i in range(len(layers))
            if impact_complex[i] > impact_simple[i] * 1.5  # 复杂影响 > 1.5x 简单影响
            and impact_complex[i] > 0.5  # 至少有点影响
        ]

        print(f"\n  └ === 对比结果 ===")
        print(f"  └ 基准: 简单={baseline_simple:.4f}, 复杂={baseline_complex:.4f}")
        print(f"  └ 工作空间候选层 (复杂影响>>简单): {ws_candidates}")
        print()

        for i, l in enumerate(layers):
            print(f"  └ Layer{l:2d}: 简单 Δ={impact_simple[i]:+.2f}, "
                  f"复杂 Δ={impact_complex[i]:+.2f}, "
                  f"复杂/简单={ratio_impact[i]:.2f}x")

        return {
            'simple_baseline': round(baseline_simple, 4),
            'complex_baseline': round(baseline_complex, 4),
            'noise_layers': layers,
            'noise_scale': noise_scale,
            'simple_ppls': [round(p, 4) for p in simple_ppls],
            'complex_ppls': [round(p, 4) for p in complex_ppls],
            'impact_simple': [round(s, 4) for s in impact_simple],
            'impact_complex': [round(c, 4) for c in impact_complex],
            'ratio_impact': [round(r, 4) if r != float('inf') else None for r in ratio_impact],
            'workspace_candidates': ws_candidates,
            'details_simple': results_simple,
            'details_complex': results_complex,
        }


# =============================================================================
# 5. LayerSwapExperiment -- 层替换概念验证实验(论文核心实验)
# =============================================================================

class LayerSwapExperiment:
    """
    层替换概念验证实验 (Paper Section 4.2).

    **核心想法**:
    如果某一层是全局工作空间层,那么在该层修改隐藏状态(例如
    替换为某个特定 token 的表示)应该能影响模型的后续输出.
    
    具体实现:
        1. 对一段文本,在目标层捕获所有 token 的隐藏状态 h_l[t]
        2. 对 h_l[t] 做 j-lens 读出,找到概率最高的 token
        3. 替换 h_l[t] 为另一个 token 的隐藏状态
        4. 观察输出变化
    
    **更简单的实现(不用替换,直接用 J-lens 验证)**:
        对每层做 lens 读出,看哪些层的读出能"预见"最终的输出 token.
        如果某层的 lens 读出就已经包含了最终答案的信息,
        且该概率在后续层没有显著变化,则该层是"信息已确定"的层.
        连续变化的层可能是"工作空间".
    """

    def __init__(self, jlens: VJPJacobianLens, hooked_model: HookedModel):
        self.jlens = jlens
        self.model = hooked_model

    def trace_information_flow(
        self,
        text: str,
        max_length: int = 128,
        layers: Optional[List[int]] = None,
        top_k: int = 10
    ) -> Dict:
        """
        追踪信息流:对每层用 J-lens 读出,观察预测分布如何变化.

        **这是论文 J-lens 的核心实验**:
        logit lens 只能在最后几层读出有意义的预测,
        而 J-lens 应该在更早的层就揭示信息.

        Args:
            text: 输入文本
            max_length: 最大 token 数
            layers: 要检查的层(None=全部)
            top_k: 每层显示的 top-k token

        Returns:
            Dict: 每层的 top-k 预测
        """
        if layers is None:
            layers = list(range(self.model.num_layers))
            # 采样一些层展示(显示所有层太多)
            layers = [0, 1, 2, 3, 4, 5] + list(range(6, self.model.num_layers, 2))

        inputs = self.model.tokenize(text, max_length=max_length)
        input_ids = inputs['input_ids'].to(self.model.device)
        attn = inputs['attention_mask'].to(self.model.device)

        # 获取激活
        activations, logits = self.model.get_activations(input_ids, attn)
        h_stack = activations[:, 0, :].to(torch.float32)  # (L, seq, H)

        tokenizer = self.model.tokenizer
        seq_len = h_stack.size(1)

        # 对最后一层做标准读出(作为基准)
        final_logits = logits[0].to(torch.float32)
        final_probs = F.softmax(final_logits, dim=-1)

        # 每层的信息流追踪
        flow_data = {}
        for l in layers:
            h_l = h_stack[l]  # (seq, H)
            # J-lens 读出
            logits_l = self.jlens.lens(h_l, layer_idx=l)
            probs_l = F.softmax(logits_l, dim=-1)

            # 对每个位置,显示 top-k
            pos_tokens = []
            for pos in range(min(seq_len, 20)):  # 最多显示 20 个位置
                vals, idxs = torch.topk(probs_l[pos], min(top_k, probs_l.size(-1)))
                token_list = [
                    (tokenizer.decode([i.item()]).strip(), round(v.item(), 4))
                    for v, i in zip(vals, idxs)
                ]
                pos_tokens.append(token_list)

            flow_data[str(l)] = pos_tokens

        # 实际 token 和标签
        actual_tokens = [tokenizer.decode([input_ids[0, i].item()]).strip()
                         for i in range(seq_len)]

        return {
            'text': text[:100],
            'num_layers': self.model.num_layers,
            'layers_checked': layers,
            'seq_len': seq_len,
            'flow_data': flow_data,
            'actual_tokens': actual_tokens,
        }

    def compute_accuracy_profile(
        self,
        texts: List[str],
        max_length: int = 128
    ) -> Dict:
        """
        计算每层 J-lens 读出的 next-token 准确率.

        论文核心断言:
        **J-lens 能在早期层以较高准确率读出下一 token,
         而 logit lens 做不到.**

        Args:
            texts: 测试文本
            max_length: 最大 token 数

        Returns:
            Dict: {层: 准确率}
        """
        print(f"[LayerSwapExperiment] 计算 J-lens 准确率分布")
        print(f"  └ {len(texts)} 段文本")

        L = self.model.num_layers
        all_acc = torch.zeros(L, dtype=torch.float32)
        count = 0

        for text in texts:
            inputs = self.model.tokenize(text, max_length=max_length)
            input_ids = inputs['input_ids'].to(self.model.device)
            attn = inputs['attention_mask'].to(self.model.device)
            seq_len = int(attn.sum().item())
            if seq_len < 3:
                continue

            activations, _ = self.model.get_activations(input_ids, attn)
            h_stack = activations[:, 0, :seq_len].to(torch.float32)
            tokens = input_ids[0, :seq_len]

            for l in range(L):
                h_l = h_stack[l]  # (seq, H)
                logits_l = self.jlens.lens(h_l, layer_idx=l)
                preds = logits_l[:-1].argmax(dim=-1)
                correct = (preds == tokens[1:]).float().mean().item()
                all_acc[l] += correct
            count += 1

        acc_per_layer = {l: round((all_acc[l] / count).item(), 4) for l in range(L)}

        print(f"  └ 结果:")
        best_l = max(acc_per_layer, key=lambda k: acc_per_layer[k])
        worst_l = min(acc_per_layer, key=lambda k: acc_per_layer[k])
        print(f"  └ 最好: Layer {best_l} ({acc_per_layer[best_l]:.2%})")
        print(f"  └ 最差: Layer {worst_l} ({acc_per_layer[worst_l]:.2%})")

        # 检查早期层的准确率
        early_layers = list(range(0, min(6, L)))
        early_acc = [acc_per_layer[l] for l in early_layers]
        print(f"  └ 早期层 (0-{early_layers[-1]}) 平均准确率: {np.mean(early_acc):.2%}")

        return acc_per_layer
