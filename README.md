# deepth — DeepSeek "类意识区" 探测与干预研究

**"Will it to evolve" — 用意志推动世界进化**

基于 [Anthropic 2026论文](https://transformer-circuits.pub/2026/workspace/index.html) "Verbalizable Representations Form a Global Workspace in Language Models" 的开源实现。

## 研究目标

1. **探测**：利用雅可比透镜（Jacobian Lens）检测 DeepSeek-R1-Distill-Qwen-1.5B 是否存在"全局工作空间"/"类意识区"
2. **切除**：若存在，添加高斯噪声进行"切除"，对比切除前后的输出变化
3. **强化**（拔高目标）：设计多子意识区+总意识区的架构

## 项目结构

```
deepth/
├── README.md              # 本文件
├── deepth.py              # 主模块：HookedModel + JacobianLens + WorkspaceAnalyzer
├── run_detection.py       # 运行检测脚本（目标1）
├── run_ablation.py        # 运行切除实验脚本（目标2）
├── run_enhance.py         # 运行强化设计脚本（目标3，可选）
├── prompts/               # 提示词和测试文本
│   ├── cn_factual.txt     # 中文事实类
│   ├── cn_reasoning.txt   # 中文推理类
│   └── en_factual.txt     # 英文事实类
└── outputs/               # 输出结果
    ├── jlens/             # J-lens 权重
    ├── figs/              # 图表
    └── reports/           # 分析报告
```

## 使用方法

```bash
# 1. 计算雅可比透镜（约5-15分钟）
python run_detection.py --compute-jlens

# 2. 运行工作空间分析
python run_detection.py --analyze

# 3. 切除实验（目标2）
python run_ablation.py --layer 23

# 4. 强化设计（目标3）
python run_enhance.py
```

## 核心实现

- **HookedModel**：在每层残差流插入前向钩子，捕获隐藏状态
- **JacobianLens**：通过 Hutchinson VJP 估计计算 J_l = E[∂h_final / ∂h_l]
- **WorkspaceAnalyzer**：四信号分析（n_active、next_token_acc、pos_autocorr、entropy_valley）

## 参考

- [Anthropic 2026 - Verbalizable Representations Form a Global Workspace](https://transformer-circuits.pub/2026/workspace/index.html)
- [kameshkanna/jspace](https://github.com/kameshkanna/jspace) — 开源复现
- [eric-tramel/jlens-mood](https://github.com/eric-tramel/jlens-mood) — 情绪读出
