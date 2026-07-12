"""
run_workspace_detection.py — 运行工作空间检测流水线

检测 DeepSeek-R1-Distill-Qwen-1.5B 的"类意识区"。

流程:
    1. 加载模型
    2. 初始化解析式 J-lens
    3. 运行 WorkspaceAnalyzer 四信号分析
    4. 保存并打印检测报告

结果存储在 outputs/reports/ 目录下。

作者: 朝虚 (Zhaoxu)
"""

import torch
import sys
import json
import time
import warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')

from deepth import (
    HookedModel, AnalyticJLens, WorkspaceAnalyzer,
    print_workspace_report, set_seed, get_device
)

# =============================================================================
# 配置
# =============================================================================

OUTPUT_DIR = "outputs/reports"

# 测试文本（中英文混合，涵盖事实、推理、常识）
TEST_TEXTS = [
    # --- 中文事实 ---
    "中国的首都是北京，那里有故宫和长城。",
    "水的化学式是H2O，由两个氢原子和一个氧原子组成。",
    "地球围绕太阳公转，公转周期大约是365天。",
    "光速在真空中约为每秒30万公里。",

    # --- 中文推理 ---
    "如果所有的A都是B，所有的B都是C，那么所有的A都是C。",
    "小明有5个苹果，小红有3个苹果，他们一共有8个苹果。",
    "三角形的内角和等于180度。",

    # --- 中文常识 ---
    "太阳从东方升起，从西方落下。",
    "猫是哺乳动物，它们会喵喵叫。",
    "一年有四个季节：春、夏、秋、冬。",

    # --- 英文 ---
    "The capital of China is Beijing, which has the Forbidden City.",
    "Water is composed of two hydrogen atoms and one oxygen atom.",
    "The Earth orbits the Sun once every approximately 365 days.",

    # --- 思维链 (Chain-of-Thought) ---
    "让我们一步一步思考。首先，1+1=2。然后，2+1=3。所以结果是3。",
    "如果天上有乌云，那么可能会下雨。我带了伞出门。",
    "深度学习是一种机器学习方法，它使用多层神经网络来学习数据的表示。",
]


def main():
    print("=" * 76)
    print("  DeepSeek-R1-Distill-Qwen-1.5B 类意识区探测")
    print("  方法: 解析式 J-lens + 四信号 Workspace 检测")
    print("=" * 76)

    set_seed(42)
    device = get_device()

    # [1] 加载模型
    print("\n[1/4] 加载模型...")
    t0 = time.time()
    model = HookedModel(local_files_only=True, device=device, dtype=torch.bfloat16)
    print(f"  ⏱ {time.time() - t0:.1f}s")

    # [2] 初始化解析式 J-lens
    print("\n[2/4] 初始化解析式 J-lens...")
    t0 = time.time()
    jlens = AnalyticJLens(model)
    jlens.fit()
    print(f"  ⏱ {time.time() - t0:.1f}s")

    # [3] 运行 Workspace 分析
    print(f"\n[3/4] 运行 Workspace 分析 ({len(TEST_TEXTS)} 段文本)...")
    t0 = time.time()
    analyzer = WorkspaceAnalyzer(jlens, model)
    result = analyzer.analyze(TEST_TEXTS, max_length=128)
    print(f"  ⏱ {time.time() - t0:.1f}s")

    # [4] 保存报告 + 打印
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    report_path = f"{OUTPUT_DIR}/detection_report.json"
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"  📄 报告已保存: {report_path}")

    print_workspace_report(result)

    print("\n✅ 检测完成")


if __name__ == "__main__":
    main()
