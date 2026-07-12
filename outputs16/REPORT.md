# deepth VJP Jacobian Lens 16方向实验报告
时间: 2026-07-11 23:28
模型: deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B (28层, 1536d)
VJP拟合: 5文本 × 16方向 = 80次backward, 6951s (115.9min)

## 1. J_l 范数剖面 (01)
||J_l||: L0~5100→L27~1950; ||J_l - I||: 同步递减

## 2. 准确率对比 (02,03)
- J-lens 平均准确率: 0.000 (最低 0.000 L0, 最高 0.000 L1)
- Logit lens 平均准确率: 0.086
- Top-5 重叠度: 0.0

## 3. 词概率分布 (04)
- 每层 top-10 token 概率可视化

## 4. 层间演化 (05)
- 10关键层 top-3 token 演变

## 5. 噪声切除 (06)
- 高斯噪声 0~5x std 下准确率衰退
