#!/usr/bin/env python3
"""
deepth VJP Jacobian Lens: 完整拟合 + 可视化报告生成
生成多张图表(J_l norm曲线, 准确率对比, 词概率可视化, 层间演化)
"""
import warnings; warnings.filterwarnings('ignore')
import torch, sys, os, time, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

os.environ['MPLBACKEND'] = 'Agg'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from deepth import HookedModel, VJPJacobianLens, rms_norm
import torch.nn.functional as F

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

OUTPUT = "outputs"
os.makedirs(OUTPUT, exist_ok=True)

MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
HIDDEN = 1536
N_LAYERS = 28
VOCAB = 151936

TEXTS = [
    "中国的首都是北京,它是一个拥有悠久历史的城市。",
    "地球围绕太阳公转,这是万有引力作用的结果。",
    "Deep learning is a method that allows computers to learn from data.",
    "如果所有的A都是B,且所有的B都是C,那么所有的A都是C。",
    "小明有5个苹果,又买了3个,现在他一共有多少个苹果?",
]

# ────────────────── 1. FIT ──────────────────
print("="*60, flush=True)
print("= deepth VJP Jacobian Lens - 完整拟合+可视化", flush=True)
print("="*60, flush=True)

hm = HookedModel(MODEL, dtype=torch.bfloat16, local_files_only=True)
print(f"Model loaded. Device: {hm.device}", flush=True)

jl = VJPJacobianLens(hm)

t0 = time.time()
print(f"\n[Fit] Starting at {time.strftime('%H:%M:%S')}", flush=True)
jl.fit_tokens(texts=TEXTS, max_length=32, n_directions=8, verbose=True)
elapsed = time.time() - t0
print(f"\n[Fit] COMPLETE in {elapsed:.0f}s ({elapsed/60:.1f} min)", flush=True)
torch.save(jl.jlens, f"{OUTPUT}/jlens_8dir.pt")
print(f"[Save] jlens_8dir.pt saved", flush=True)

# ────────────────── 2. J_l NORM PROFILE ──────────────────
print("\n" + "="*60, flush=True)
print("= 2/5 J_l norm 剖面分析", flush=True)
print("="*60, flush=True)

jnorm = torch.tensor([jl.jlens[l].norm().item() for l in range(N_LAYERS)])
jdiff = torch.tensor([(jl.jlens[l] - torch.eye(HIDDEN)).norm().item() for l in range(N_LAYERS)])

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(range(N_LAYERS), jnorm.numpy(), 'b-o', markersize=3)
plt.xlabel('Layer'); plt.ylabel('||J_l||')
plt.title('Jacobian Matrix Norm per Layer')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(range(N_LAYERS), jdiff.numpy(), 'r-s', markersize=3)
plt.xlabel('Layer'); plt.ylabel('||J_l - I||')
plt.title('Deviation from Identity')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT}/01_jnorm_profile.png", dpi=150)
plt.close()
print(f"  Saved: outputs/01_jnorm_profile.png", flush=True)

# ────────────────── 3. ACCURACY BENCHMARK ──────────────────
print("\n" + "="*60, flush=True)
print("= 3/5 准确率基准测试", flush=True)
print("="*60, flush=True)

results = []
all_ll = np.zeros((len(TEXTS), N_LAYERS))
all_jl = np.zeros((len(TEXTS), N_LAYERS))
all_overlap = np.zeros((len(TEXTS), N_LAYERS))

NEEDED_LAYERS = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27]

for ti, text in enumerate(TEXTS):
    inputs = hm.tokenize(text, max_length=64)
    input_ids = inputs['input_ids'].to(hm.device)
    attn = inputs['attention_mask'].to(hm.device)
    seq_len = int(attn.sum().item())

    activations, logits = hm.get_activations(input_ids, attn)
    h_stack = activations[:, 0, :].to(torch.float32)
    tokens = input_ids[0]

    row = {'text': text[:50], 'seq_len': seq_len, 'layers': {}}
    for l in range(N_LAYERS):
        h_l = h_stack[l]

        # J-lens
        logits_jl = jl.lens(h_l, layer_idx=l)
        pred_jl = logits_jl[:-1].argmax(dim=-1)
        acc_jl = (pred_jl == tokens[1:seq_len]).float().mean().item()

        # Logit lens
        h_norm = rms_norm(h_l.to(torch.float32), hm.model.model.norm.weight)
        logits_ll = h_norm @ hm.W_U.T
        pred_ll = logits_ll[:-1].argmax(dim=-1)
        acc_ll = (pred_ll == tokens[1:seq_len]).float().mean().item()

        # Top-5 overlap
        top5_jl = logits_jl[:-1].topk(5).indices
        top5_ll = logits_ll[:-1].topk(5).indices
        ov = 0
        for p in range(seq_len - 1):
            ov += len(set(top5_jl[p].tolist()) & set(top5_ll[p].tolist()))
        avg_ov = ov / (seq_len - 1)

        all_jl[ti, l] = acc_jl
        all_ll[ti, l] = acc_ll
        all_overlap[ti, l] = avg_ov

        if l in NEEDED_LAYERS:
            row['layers'][l] = {'jl_acc': round(acc_jl, 4), 'll_acc': round(acc_ll, 4), 'top5_ov': round(avg_ov, 2)}

    results.append(row)
    print(f"  [{ti+1}/5] {text[:40]}...  seq_len={seq_len}", flush=True)
    for l in NEEDED_LAYERS:
        v = row['layers'][l]
        diff = "JL↑" if v['jl_acc'] > v['ll_acc'] + 0.05 else ("=" if abs(v['jl_acc'] - v['ll_acc']) < 0.05 else "LL↑")
        print(f"    L{l:2d}: J-lens={v['jl_acc']:.3f}  Logit={v['ll_acc']:.3f}  Ov={v['top5_ov']:.1f}  {diff}", flush=True)

# 准确率曲线
plt.figure(figsize=(12, 6))
avg_jl = all_jl.mean(axis=0)
avg_ll = all_ll.mean(axis=0)
std_jl = all_jl.std(axis=0)
std_ll = all_ll.std(axis=0)

plt.plot(range(N_LAYERS), avg_jl, 'b-o', label='J-lens', markersize=4)
plt.fill_between(range(N_LAYERS), avg_jl - std_jl, avg_jl + std_jl, alpha=0.15, color='blue')
plt.plot(range(N_LAYERS), avg_ll, 'r-s', label='Logit lens', markersize=4)
plt.fill_between(range(N_LAYERS), avg_ll - std_ll, avg_ll + std_ll, alpha=0.15, color='red')
plt.xlabel('Layer'); plt.ylabel('Accuracy (next-token prediction)')
plt.title('J-lens vs Logit lens: Accuracy Across Layers')
plt.legend(); plt.grid(True, alpha=0.3)
plt.savefig(f"{OUTPUT}/02_accuracy_profile.png", dpi=150)
plt.close()
print(f"  Saved: outputs/02_accuracy_profile.png", flush=True)

# Top-5 overlap 热图
plt.figure(figsize=(10, 6))
avg_ov = all_overlap.mean(axis=0)
plt.bar(range(N_LAYERS), avg_ov, color='purple', alpha=0.7)
plt.xlabel('Layer'); plt.ylabel('Avg Top-5 Overlap')
plt.title('J-lens vs Logit lens: Top-5 Prediction Overlap')
plt.grid(True, alpha=0.3, axis='y')
plt.savefig(f"{OUTPUT}/03_top5_overlap.png", dpi=150)
plt.close()
print(f"  Saved: outputs/03_top5_overlap.png", flush=True)

# ────────────────── 4. WORD PROBABILITY VISUALIZATION ──────────────────
print("\n" + "="*60, flush=True)
print("= 4/5 词概率可视化 (J-space 读出的 top-10)", flush=True)
print("="*60, flush=True)

def plot_token_probs(text, h_stack, jl, hm, layer):
    """对单个文本的最后一个位置，画 J-lens vs Logit lens top-10 概率对比"""
    h_l = h_stack[layer]

    # J-lens
    logits_jl = jl.lens(h_l, layer_idx=layer)
    probs_jl = F.softmax(logits_jl[-1:], dim=-1)[0]

    # Logit lens
    h_norm = rms_norm(h_l.to(torch.float32), hm.model.model.norm.weight)
    logits_ll = h_norm @ hm.W_U.T
    probs_ll = F.softmax(logits_ll[-1:], dim=-1)[0]

    topk = 10
    v_jl, i_jl = torch.topk(probs_jl, topk)
    v_ll, i_ll = torch.topk(probs_ll, topk)

    tokens_jl = [hm.tokenizer.decode([i.item()]).strip() for i in i_jl]
    tokens_ll = [hm.tokenizer.decode([i.item()]).strip() for i in i_ll]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    colors_jl = plt.cm.Blues(np.linspace(0.4, 0.9, topk))
    colors_ll = plt.cm.Oranges(np.linspace(0.4, 0.9, topk))

    ax1.barh(range(topk), v_jl.detach().cpu().numpy()[::-1], color=colors_jl[::-1])
    ax1.set_yticks(range(topk))
    ax1.set_yticklabels(tokens_jl[::-1])
    ax1.set_xlabel('Probability')
    ax1.set_title(f'J-lens (Layer {layer})')
    ax1.invert_yaxis()

    ax2.barh(range(topk), v_ll.detach().cpu().numpy()[::-1], color=colors_ll[::-1])
    ax2.set_yticks(range(topk))
    ax2.set_yticklabels(tokens_ll[::-1])
    ax2.set_xlabel('Probability')
    ax2.set_title(f'Logit lens (Layer {layer})')
    ax2.invert_yaxis()

    plt.suptitle(f'Top-10 Token Predictions at Last Position\nText: "{text[:50]}..."', fontsize=12)
    plt.tight_layout()
    return fig

# 选第一个文本"中国的首都是北京..."详细可视化
text0 = TEXTS[0]
inputs = hm.tokenize(text0, max_length=64)
input_ids = inputs['input_ids'].to(hm.device)
attn = inputs['attention_mask'].to(hm.device)
seq_len = int(attn.sum().item())
activations, logits = hm.get_activations(input_ids, attn)
h_stack = activations[:, 0, :].to(torch.float32)

VIS_LAYERS = [0, 6, 12, 18, 27]
for l in VIS_LAYERS:
    fig = plot_token_probs(text0, h_stack, jl, hm, l)
    fig.savefig(f"{OUTPUT}/04_word_probs_L{l}.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: outputs/04_word_probs_L{l}.png", flush=True)

# 层间演变动画风格图：同一文本，所有 need 层展示 top-3 token 的 str + prob 变化
topk_evol = 3
plt.figure(figsize=(16, 6))
for ti, l in enumerate(NEEDED_LAYERS):
    h_l = h_stack[l]

    logits_jl = jl.lens(h_l, layer_idx=l)
    probs_jl = F.softmax(logits_jl[-1:], dim=-1)[0]

    v, i = torch.topk(probs_jl, topk_evol)
    tokens = [hm.tokenizer.decode([idx.item()]).strip() for idx in i]

    for k in range(topk_evol):
        offset = ti * 0.15 + k * 0.05
        plt.text(ti, v[k].item() + offset, f'"{tokens[k]}"', fontsize=7,
                 ha='center', va='bottom', rotation=30)

    plt.bar(ti, v[0].item(), color='steelblue', alpha=0.7, width=0.6)
    plt.bar(ti, v[1].item(), bottom=v[0].item(), color='lightblue', alpha=0.5, width=0.6)
    # For k=2, draw separately as a thinner bar on the side
    plt.bar(ti + 0.35, v[2].item(), color='cornflowerblue', alpha=0.4, width=0.3)

plt.xticks(range(len(NEEDED_LAYERS)), [f'L{l}' for l in NEEDED_LAYERS])
plt.xlabel('Layer'); plt.ylabel('Probability')
plt.title(f'J-lens Top-3 Token Evolution Across Layers\nText: "{text0[:40]}..."')
plt.grid(True, alpha=0.3, axis='y')
plt.savefig(f"{OUTPUT}/05_evolution_layers.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: outputs/05_evolution_layers.png", flush=True)

# ────────────────── 5. NOISE ABLATION ──────────────────
print("\n" + "="*60, flush=True)
print("= 5/5 噪声切除实验 (高斯噪声干预每层J-lens)", flush=True)
print("="*60, flush=True)

NOISE_TEXTS = [
    "地球围绕太阳公转,这是万有引力作用的结果。",
    "如果所有的A都是B,且所有的B都是C,那么所有的A都是C。",
]

noise_results = []
for text in NOISE_TEXTS:
    inputs = hm.tokenize(text, max_length=64)
    input_ids = inputs['input_ids'].to(hm.device)
    attn = inputs['attention_mask'].to(hm.device)
    seq_len = int(attn.sum().item())
    activations, logits = hm.get_activations(input_ids, attn)
    h_stack = activations[:, 0, :].to(torch.float32)
    tokens = input_ids[0]

    noise_levels = [0.0, 0.5, 1.0, 2.0, 5.0]
    noise_data = []

    for nl in noise_levels:
        row = {'noise_std': nl, 'layers': {}}
        for l in range(N_LAYERS):
            h_noisy = h_stack[l].clone()
            if nl > 0:
                h_std = h_noisy.std(dim=-1, keepdim=True)
                h_noisy = h_noisy + torch.randn_like(h_noisy) * nl * h_std

            logits_jl = jl.lens(h_noisy, layer_idx=l)
            preds = logits_jl[:-1].argmax(dim=-1)
            acc = (preds == tokens[1:seq_len]).float().mean().item()
            row['layers'][l] = acc
        noise_data.append(row)

    noise_results.append({'text': text[:40], 'data': noise_data})
    print(f"  [{noise_results[-1]['text']}]", flush=True)
    for nl in noise_levels:
        accs = [noise_data[len(noise_levels) - noise_levels.index(nl) - 1]['layers'][l] for l in NEEDED_LAYERS]
        # fix: noise_data order matches noise_levels
        rd = noise_data[noise_levels.index(nl)]
        shown = [rd['layers'][l] for l in NEEDED_LAYERS]
        print(f"    noise={nl:3.1f}: " + " ".join(f"L{l}={shown[i]:.2f}" for i, l in enumerate(NEEDED_LAYERS)), flush=True)

# 噪声-准确率曲线
plt.figure(figsize=(10, 6))
for ti, text in enumerate(NOISE_TEXTS):
    plt.subplot(1, 2, ti+1)
    nd = noise_results[ti]['data']
    for l in NEEDED_LAYERS:
        accs = [d['layers'][l] for d in nd]
        plt.plot([d['noise_std'] for d in nd], accs, 'o-', label=f'L{l}', markersize=4)
    plt.xlabel('Gaussian noise std (x layer_std)')
    plt.ylabel('J-lens Accuracy')
    plt.title(f'Noise Ablation\n{noise_results[ti]["text"]}...')
    plt.legend(fontsize=7, ncol=2)
    plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f"{OUTPUT}/06_noise_ablation.png", dpi=150)
plt.close()
print(f"  Saved: outputs/06_noise_ablation.png", flush=True)

# ────────────────── REPORT ──────────────────
print("\n" + "="*60, flush=True)
print("= 报告生成", flush=True)
print("="*60, flush=True)

report = f"""# deepth VJP Jacobian Lens 实验报告
时间: {time.strftime('%Y-%m-%d %H:%M')}
模型: deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B (28层, 1536 hidden dim)
方法: VJP (Vector-Jacobian Product) 真实梯度计算 + Hutchinson 估计(8方向/文本 × 5文本)

## 实验 1: J_l 范数剖面
- ||J_l|| 及其与单位阵差异 ||J_l - I|| 随层变化
- 图表: outputs/01_jnorm_profile.png

## 实验 2: 准确率基准测试
- J-lens vs Logit lens 在各层的 next-token 预测准确率
- Top-5 预测重叠度（指示语义相似性）
- 图表: outputs/02_accuracy_profile.png, outputs/03_top5_overlap.png

### 5段文本逐层结果
"""
for r in results:
    report += f"\n**文本:** {r['text']} (seq_len={r['seq_len']})\n| Layer | J-lens Acc | Logit Acc | Top-5 Overlap |\n|-------|-----------|----------|--------------|\n"
    for l, v in sorted(r['layers'].items()):
        report += f"| L{l} | {v['jl_acc']:.4f} | {v['ll_acc']:.4f} | {v['top5_ov']:.1f} |\n"

report += f"""
## 实验 3: 词概率可视化
- J-lens 在 L0, L6, L12, L18, L27 读出的 top-10 token 概率分布
- Logit lens 在对应层的对比
- 图表: outputs/04_word_probs_L*.png

## 实验 4: 层间演化
- 选定的关键层(L0-L27, 间隔3层) top-3 token 演变
- 图表: outputs/05_evolution_layers.png

## 实验 5: 噪声干预实验
- 在每层残差流加入不同强度高斯噪声(0.5x, 1.0x, 2.0x, 5.0x 层标准差)
- 观察 J-lens 准确率衰退
- 图表: outputs/06_noise_ablation.png

### 技术细节
- VJP 拟合: 每文本注册临时non-detach hooks → forward → 对每个随机方向v执行torch.autograd.grad
- 损失: loss = (v · h_L_last).sum()
- Hutchinson估计: J_l ≈ (1/N) Σ v · (J_l^T · v)^T = (1/N) Σ v · grad^T
"""
with open(f"{OUTPUT}/REPORT.md", "w") as f:
    f.write(report)
print(f"  Saved: outputs/REPORT.md", flush=True)

print("\n" + "="*60, flush=True)
print("= ALL DONE!", flush=True)
print("="*60, flush=True)
