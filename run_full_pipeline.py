"""
run_full_pipeline.py — 一次性运行类意识区探测 + 噪声切除对比实验

流程:
    1. 加载模型 (< 2s)
    2. 初始化解析式 J-lens (< 0.1s)
    3. 运行 WorkspaceAnalyzer 四信号分析 (< 8s)
    4. 对检测到的工作空间层运行高斯噪声切除
    5. 对比切除前后的模型输出

用法:
    python3 run_full_pipeline.py

作者: 朝虚 (Zhaoxu)
"""

import sys, json, torch, time, warnings, os
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')

from deepth import (
    HookedModel, AnalyticJLens, WorkspaceAnalyzer, NoiseAblator,
    print_workspace_report, set_seed, get_device
)

OUTPUT_DIR = "outputs/reports"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 3 段最具代表性的文本（中英推理 + 事实）
TEST_TEXTS = [
    "中国的首都是北京，那里有故宫和长城。",
    "地球围绕太阳公转，公转周期大约是365天。",
    "Deep learning is a method that uses neural networks.",
    "如果所有的A都是B，所有的B都是C，那么所有的A都是C。",
    "小明有5个苹果，小红有3个苹果，他们一共有8个苹果。",
]

# 测试噪声切除的完整句子（要比测试文本长，以便观察差异）
ABLATION_TEXTS = [
    "中国的首都是北京，那里有故宫和长城。北京是中国的政治和文化中心。",
    "地球围绕太阳公转，公转轨道呈椭圆形，公转周期大约是365.25天。",
    "In machine learning, deep neural networks learn hierarchical features.",
]


def report_ws(result):
    """从结果中提取工作区间"""
    return result["workspace_layers"]


def main():
    print("=" * 76)
    print("  DeepSeek-R1-Distill-Qwen-1.5B 类意识区完整探测流水线")
    print("  步骤 1-3: J-lens 工作空间检测 | 步骤 4: 高斯噪声切除验证")
    print("=" * 76)

    all_t0 = time.time()
    set_seed(42)
    device = get_device()

    # ============================================================
    # Step 1: 加载模型
    # ============================================================
    print(f"\n{'─'*40}\n  [1/4] 加载模型\n{'─'*40}")
    t0 = time.time()
    model = HookedModel(local_files_only=True, device=device, dtype=torch.bfloat16)
    print(f"  ⏱ 模型加载: {time.time()-t0:.1f}s")

    # ============================================================
    # Step 2: 初始化解析式 J-lens
    # ============================================================
    print(f"\n{'─'*40}\n  [2/4] 初始化解析式 J-lens\n{'─'*40}")
    t0 = time.time()
    jlens = AnalyticJLens(model)
    jlens.fit()
    print(f"  ⏱ 透镜初始化: {time.time()-t0:.1f}s")

    # ============================================================
    # Step 3: 运行工作空间分析
    # ============================================================
    print(f"\n{'─'*40}\n  [3/4] 工作空间分析\n{'─'*40}")
    t0 = time.time()
    analyzer = WorkspaceAnalyzer(jlens, model)
    result = analyzer.analyze(TEST_TEXTS, max_length=128, use_fast_mode=True)
    print(f"  ⏱ 四信号分析: {time.time()-t0:.1f}s")

    # 保存报告
    report_path = f"{OUTPUT_DIR}/detection_report.json"
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"  📄 报告: {report_path}")

    print_workspace_report(result)

    ws_layers = result["workspace_layers"]
    if not ws_layers:
        print("\n❌ 未检测到工作空间区域，跳过噪声切除实验。")
        print("=" * 76)
        return

    # ============================================================
    # Step 4: 高斯噪声切除对比实验
    # ============================================================
    print(f"\n{'─'*40}\n  [4/4] 高斯噪声切除验证\n{'─'*40}")
    t0 = time.time()
    ablator = NoiseAblator(model)

    ablation_results = []

    for ws_start, ws_end in ws_layers:
        target = list(range(ws_start, ws_end + 1))
        label = f"L{ws_start}→L{ws_end}"

        for scale in [0.1, 0.5, 1.0, 3.0]:
            for text in ABLATION_TEXTS:
                r = ablator.ablate(text, target_layers=target,
                                   noise_scale=scale, max_length=128)
                r["workspace_region"] = label
                ablation_results.append(r)

    # 汇总打印
    print(f"\n{'='*76}")
    print("  📊 噪声切除实验结果汇总")
    print(f"{'='*76}")

    current_region = None
    for r in ablation_results:
        if r["workspace_region"] != current_region:
            current_region = r["workspace_region"]
            print(f"\n  ▸ 区域 {current_region}:")

        print(f"    噪声 σ={r['noise_scale']:.1f} | "
              f"差异 token: {r['diff_tokens']:3d} | "
              f"PPL: {r['orig_perplexity']:.1f} → {r['abl_perplexity']:.1f} "
              f"(×{r['ppl_change']:.2f})")

    # 保存详细结果
    ablation_path = f"{OUTPUT_DIR}/ablation_results.json"
    with open(ablation_path, 'w', encoding='utf-8') as f:
        json.dump(ablation_results, f, ensure_ascii=False, indent=2,
                  default=str)
    print(f"\n  📄 详细结果: {ablation_path}")

    print(f"\n{'─'*40}")
    print(f"  ⏱ 总耗时: {time.time()-all_t0:.1f}s")
    print(f"{'─'*40}")

    print("\n✅ 检测 + 切除实验完成")
    print("=" * 76)


if __name__ == "__main__":
    main()
