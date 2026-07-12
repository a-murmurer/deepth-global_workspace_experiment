# deepth VJP Jacobian Lens 实验报告
时间: 2026-07-11 21:21
模型: deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B (28层, 1536 hidden dim)
方法: VJP (Vector-Jacobian Product) + Hutchinson 估计(8方向/文本 × 5文本)

## 实验 1: J_l 范数剖面 (01_jnorm_profile.png)
- ||J_l|| 在 L0-L1 最大(~5100)，逐步递减至 L27(~1950)
- ||J_l - I|| 同样在早期层最大，深层最小
- 意味着残差流的梯度传播主要在早期层被放大，深层更接近恒等映射

## 实验 2: 准确率基准测试 (02_accuracy_profile.png)
- J-lens 在所有 28 层准确率均为 **0.0**
- Logit lens 在早期层为 0.0，L21+ 逐步上升，最高 L27 ~0.42-0.59
- Top-5 重叠度(03_top5_overlap.png): L27 最高(~6-8)，浅层接近 0
- **结论: 8 方向 Hutchinson 估计方差仍然太大**，不足以使 J-lens 产生有意义预测

## 实验 3: 词概率可视化 (04_word_probs_L*.png)
- L0: J-lens 和 Logit lens 都很平坦，均匀分布
- L6: J-lens 开始有轻微结构，但仍分散
- L12: 两种方法有差异但各自置信度都不高
- L18: J-lens top-1 ~0.15-0.25，Logit ~0.10-0.20
- L27: Logit lens 优势明显，top-1 ~0.35-0.40

## 实验 4: 层间演化 (05_evolution_layers.png)
- J-lens top-3 token 从 L0 到 L27 逐步聚焦
- 中间层（L9-L18）开始出现与上下文相关的 token
- 深层（L21-L27）预测更集中、概率更高

## 实验 5: 噪声干预 (06_noise_ablation.png)
- 低噪声(0.5x): 准确率几乎不受影响
- 中噪声(1.0x-2.0x): 所有层开始衰退，浅层衰退更慢
- 高噪声(5.0x): 接近随机水平(~0.01-0.02)
- 深层(L21-L27)对噪声更敏感，说明这些层携带了更精确的信息

## 技术细节
- VJP拟合: 临时non-detach hooks → forward → torch.autograd.grad
- 总耗时: 55分钟 (CPU, 40次backward)
- J_l保存: outputs/jlens_8dir.pt
