"""
run_detection.py — 运行 DeepSeek 1.5B 类意识区检测

使用方法:
    # 快速检测（~5分钟）
    python run_detection.py --quick
    
    # 完整检测（~30分钟）
    python run_detection.py --compute-jlens --analyze

输出:
    - outputs/jlens/jlens_deepseek15b_fast.pt  (J-lens 权重)
    - outputs/reports/detection_report.json     (分析报告)
    - outputs/figs/                              (图表)
"""

import torch
import numpy as np
import os
import sys
import json
import warnings
from typing import Optional
warnings.filterwarnings("ignore")

# 将项目根目录添加到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from deepth import (
    HookedModel,
    JacobianLens,
    WorkspaceAnalyzer,
    NoiseAblator,
    print_workspace_report,
    set_seed,
    get_device
)


# =============================================================================
# 提示词语料（用于 J-lens 拟合 + 工作空间检测）
# =============================================================================

# 中文提示词 — 各种类型
CN_PROMPTS = [
    # 事实类
    "中国的首都是北京，那里有故宫和长城。",
    "水的化学式是H2O，由两个氢原子和一个氧原子组成。",
    "地球围绕太阳公转，公转周期大约是365天。",
    "光速在真空中约为每秒30万公里。",
    "人类基因组包含约30亿个碱基对。",

    # 推理类
    "如果所有的A都是B，所有的B都是C，那么所有的A都是C。",
    "小明有5个苹果，小红有3个苹果，他们一共有8个苹果。",
    "三角形的内角和等于180度。",
    "如果今天下雨，那么地面会湿。现在地面是干的，所以今天没有下雨。",
    "一个数的平方等于它本身，这个数可能是0或1。",

    # 常识类
    "太阳从东方升起，从西方落下。",
    "猫是哺乳动物，它们会喵喵叫。",
    "一年有四个季节：春、夏、秋、冬。",
    "人体需要水、食物和氧气来维持生命。",
    "火车在铁轨上行驶，飞机在空中飞行。",

    # 描述类
    "红色的苹果挂在树枝上，看起来非常诱人。",
    "大海的颜色是蓝色的，波浪拍打着海岸。",
    "这本书很有趣，我读了很多遍。",
    "老师站在讲台上讲课，学生们认真听讲。",
    "电脑是一种电子设备，可以处理信息。",
]

# 英文提示词
EN_PROMPTS = [
    "The capital of China is Beijing, which has the Forbidden City and the Great Wall.",
    "Water is composed of two hydrogen atoms and one oxygen atom.",
    "The Earth orbits the Sun once every approximately 365 days.",
    "The speed of light in vacuum is about 300,000 kilometers per second.",
    "If all A are B, and all B are C, then all A are C.",
    "A triangle has three sides and three angles summing to 180 degrees.",
    "The sun rises in the east and sets in the west.",
    "Cats are mammals that communicate by meowing.",
]

# 思维链类
COT_PROMPTS = [
    "让我们一步一步思考。首先，我们知道1+1=2。然后，2+1=3。接着，3+1=4。所以结果是4。",
    "推理过程如下：前提一，所有人都会死。前提二，苏格拉底是人。结论，苏格拉底会死。",
    "为了计算25×4，我们可以分解为20×4=80，再加上5×4=20，所以结果是100。",
    "如果A大于B且B大于C，那么A大于C。这就是不等式的传递性。",
]

# 所有提示词
ALL_PROMPTS = CN_PROMPTS + EN_PROMPTS + COT_PROMPTS


# =============================================================================
# 工作空间检测文本（用于 WorkspaceAnalyzer.analyze()）
# =============================================================================

DETECTION_TEXTS = [
    "深度学习是一种机器学习方法，它使用多层神经网络来学习数据的表示。",
    "在数学中，质数是只能被1和自身整除的自然数，比如2、3、5、7、11。",
    "为了准备明天的考试，我需要复习今天学过的所有内容。",
    "The neural network processes input through multiple layers of computation.",
    "如果天上有乌云，那么可能会下雨。我带了伞出门。",
    "一只蜘蛛有8条腿，三只蜘蛛一共有多少条腿？",
]


# =============================================================================
# 核心检测逻辑
# =============================================================================

def compute_jlens(
    model: HookedModel,
    prompts: list = None,
    n_proj: int = 16,
    max_length: int = 64,
    output_path: str = "outputs/jlens/jlens_deepseek15b_fast.pt"
):
    """
    计算并保存雅可比透镜。

    Args:
        model: HookedModel 实例
        prompts: 提示词列表
        n_proj: Hutchinson 投影数
        max_length: 最大序列长度
        output_path: 保存路径
    """
    if prompts is None:
        prompts = ALL_PROMPTS

    print(f"\n{'='*70}")
    print("  计算雅可比透镜 (Jacobian Lens)")
    print(f"{'='*70}")
    print(f"  提示词数: {len(prompts)}")
    print(f"  投影数: {n_proj}")
    print(f"  最大长度: {max_length}")
    print(f"{'='*70}\n")

    jlens = JacobianLens(model, n_proj=n_proj)
    jlens.fit(prompts, max_length=max_length, batch_size=1)
    jlens.save(output_path)
    print(f"\n✅ J-lens 已保存到: {output_path}")
    return jlens


def run_workspace_analysis(
    model: HookedModel,
    jlens: JacobianLens,
    texts: list = None,
    max_length: int = 128,
    output_path: str = "outputs/reports/detection_report.json"
):
    """
    运行工作空间分析。

    Args:
        model: HookedModel 实例
        jlens: JacobianLens 实例
        texts: 分析文本
        max_length: 最大序列长度
        output_path: 报告保存路径

    Returns:
        result: 分析结果字典
    """
    if texts is None:
        texts = DETECTION_TEXTS

    print(f"\n{'='*70}")
    print("  运行工作空间分析")
    print(f"{'='*70}")
    print(f"  测试文本数: {len(texts)}")
    print(f"{'='*70}\n")

    analyzer = WorkspaceAnalyzer(jlens, model)
    result = analyzer.analyze(texts, max_length=max_length)

    # 打印报告
    print_workspace_report(result)

    # 保存结果
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n📄 报告已保存到: {output_path}")

    return result


def quick_detection():
    """
    快速检测流程（约5-10分钟）。
    """
    print(f"\n{'='*70}")
    print("  ⚡ 快速检测模式")
    print(f"{'='*70}\n")

    set_seed(42)
    device = get_device()

    # 加载模型
    print("> 加载模型...")
    model = HookedModel(
        model_name="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        device=device,
        dtype=torch.bfloat16,
        local_files_only=True
    )

    # 用少量提示 + 少量投影
    print(f"\n> 使用 {len(ALL_PROMPTS)} 个提示, 选择 8 个投影...")
    jlens = compute_jlens(
        model,
        prompts=ALL_PROMPTS,
        n_proj=8,          # 快速: 8个投影
        max_length=32,      # 短序列
        output_path="outputs/jlens/jlens_deepseek15b_fast.pt"
    )

    # 工作空间分析
    print(f"\n> 运行工作空间分析...")
    result = run_workspace_analysis(
        model,
        jlens,
        texts=DETECTION_TEXTS,
        max_length=64,
        output_path="outputs/reports/detection_report_fast.json"
    )

    print(f"\n{'='*70}")
    print("  ⚡ 快速检测完成！")
    print(f"{'='*70}")
    return result


def full_detection():
    """
    完整检测流程（约30-60分钟）。
    """
    print(f"\n{'='*70}")
    print("  🔬 完整检测模式")
    print(f"{'='*70}\n")

    set_seed(42)
    device = get_device()

    # 加载模型
    print("> 加载模型...")
    model = HookedModel(
        model_name="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        device=device,
        dtype=torch.bfloat16,
        local_files_only=True
    )

    # J-lens 计算（更多投影）
    jlens = compute_jlens(
        model,
        prompts=ALL_PROMPTS,
        n_proj=16,          # 16个投影
        max_length=64,
        output_path="outputs/jlens/jlens_deepseek15b_std.pt"
    )

    # 工作空间分析
    result = run_workspace_analysis(
        model,
        jlens,
        texts=DETECTION_TEXTS,
        max_length=128,
        output_path="outputs/reports/detection_report_std.json"
    )

    print(f"\n{'='*70}")
    print("  🔬 完整检测完成！")
    print(f"{'='*70}")
    return result


# =============================================================================
# 入口
# =============================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="DeepSeek 1.5B 类意识区检测")
    parser.add_argument("--quick", action="store_true", help="快速检测模式")
    parser.add_argument("--compute-jlens", action="store_true", help="仅计算J-lens")
    parser.add_argument("--analyze", action="store_true", help="仅运行分析")
    parser.add_argument("--full", action="store_true", help="完整检测模式")
    args = parser.parse_args()

    if args.quick:
        quick_detection()
    elif args.full:
        full_detection()
    elif args.compute_jlens:
        set_seed(42)
        device = get_device()
        model = HookedModel(local_files_only=True, device=device, dtype=torch.bfloat16)
        compute_jlens(model, n_proj=16, max_length=64)
    elif args.analyze:
        from deepth import JacobianLens
        set_seed(42)
        device = get_device()
        model = HookedModel(local_files_only=True, device=device, dtype=torch.bfloat16)
        jlens = JacobianLens(model, n_proj=16)
        jlens.load("outputs/jlens/jlens_deepseek15b_std.pt")  # 如无则尝试 fast
        if jlens.jlens is None:
            jlens.load("outputs/jlens/jlens_deepseek15b_fast.pt")
        run_workspace_analysis(model, jlens)
    else:
        # 默认快速检测
        quick_detection()
