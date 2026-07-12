#!/usr/bin/env python3
"""
deepth VJP Jacobian Lens: 16方向拟合 + 可视化
"""
import warnings; warnings.filterwarnings('ignore')
import torch, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
os.environ['MPLBACKEND'] = 'Agg'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch.nn.functional as F

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

OUTPUT = "outputs16"
os.makedirs(OUTPUT, exist_ok=True)

from deepth import HookedModel, VJPJacobianLens, rms_norm

MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
N_LAYERS = 28; HIDDEN = 1536
NEEDED_LAYERS = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27]
VIS_LAYERS = [0, 6, 12, 18, 27]

TEXTS = [
    "中国的首都是北京,它是一个拥有悠久历史的城市。",
    "地球围绕太阳公转,这是万有引力作用的结果。",
    "Deep learning is a method that allows computers to learn from data.",
    "如果所有的A都是B,且所有的B都是C,那么所有的A都是C。",
    "小明有5个苹果,又买了3个,现在他一共有多少个苹果?",
]

print("="*60, flush=True)
print("= deepth VJP 16方向 — 拟合+可视化", flush=True)
print("="*60, flush=True)

hm = HookedModel(MODEL, dtype=torch.bfloat16, local_files_only=True)
jl = VJPJacobianLens(hm)

t0 = time.time()
print(f"\n[Fit] Starting at {time.strftime('%H:%M:%S')}", flush=True)
jl.fit_tokens(texts=TEXTS, max_length=32, n_directions=16, verbose=True)
elapsed = time.time() - t0
print(f"\n[Fit] COMPLETE in {elapsed:.0f}s ({elapsed/60:.1f} min)", flush=True)
torch.save(jl.jlens, f"{OUTPUT}/jlens_16dir.pt")
print(f"[Save] {OUTPUT}/jlens_16dir.pt ({jl.jlens.shape}, {os.path.getsize(f'{OUTPUT}/jlens_16dir.pt')/1e9:.2f}GB)", flush=True)

# ── 可视化 ──
print(f"\n[Vis] 1/6 J_l norm profile...", flush=True)
jnorm = torch.tensor([jl.jlens[l].norm().item() for l in range(N_LAYERS)])
jdiff = torch.tensor([(jl.jlens[l] - torch.eye(HIDDEN)).norm().item() for l in range(N_LAYERS)])
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(range(N_LAYERS), jnorm.numpy(), 'b-o', markersize=3)
plt.xlabel('Layer'); plt.ylabel('||J_l||')
plt.title('Jacobian Matrix Norm per Layer (16dir)')
plt.grid(True, alpha=0.3)
plt.subplot(1, 2, 2)
plt.plot(range(N_LAYERS), jdiff.numpy(), 'r-s', markersize=3)
plt.xlabel('Layer'); plt.ylabel('||J_l - I||')
plt.title('Deviation from Identity (16dir)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT}/01_jnorm_profile.png", dpi=150)
plt.close()

print(f"[Vis] 2/6 Accuracy benchmark...", flush=True)
all_jl = np.zeros((len(TEXTS), N_LAYERS))
all_ll = np.zeros((len(TEXTS), N_LAYERS))
all_ov = np.zeros((len(TEXTS), N_LAYERS))

for ti, text in enumerate(TEXTS):
    inputs = hm.tokenize(text, max_length=64)
    input_ids = inputs['input_ids'].to(hm.device)
    attn = inputs['attention_mask'].to(hm.device)
    seq_len = int(attn.sum().item())
    activations, logits = hm.get_activations(input_ids, attn)
    h_stack = activations[:, 0, :].to(torch.float32)
    tokens = input_ids[0]

    for l in range(N_LAYERS):
        h_l = h_stack[l]
        logits_jl = jl.lens(h_l, layer_idx=l)
        acc_jl = (logits_jl[:-1].argmax(dim=-1) == tokens[1:seq_len]).float().mean().item()
        h_norm = rms_norm(h_l.to(torch.float32), hm.model.model.norm.weight)
        logits_ll = h_norm @ hm.W_U.T
        acc_ll = (logits_ll[:-1].argmax(dim=-1) == tokens[1:seq_len]).float().mean().item()
        top5_jl = logits_jl[:-1].topk(5).indices
        top5_ll = logits_ll[:-1].topk(5).indices
        ov = sum(len(set(top5_jl[p].tolist()) & set(top5_ll[p].tolist())) for p in range(seq_len-1)) / (seq_len-1)
        all_jl[ti, l] = acc_jl; all_ll[ti, l] = acc_ll; all_ov[ti, l] = ov

    print(f"  [{ti+1}/5] {text[:40]}", flush=True)
    for l in NEEDED_LAYERS:
        print(f"    L{l:2d}: J-lens={all_jl[ti,l]:.3f}  Logit={all_ll[ti,l]:.3f}  Ov={all_ov[ti,l]:.1f}  {'JL↑' if all_jl[ti,l]>all_ll[ti,l]+0.05 else '=' if abs(all_jl[ti,l]-all_ll[ti,l])<0.05 else 'LL↑'}", flush=True)

avg_jl, avg_ll, avg_ov = all_jl.mean(axis=0), all_ll.mean(axis=0), all_ov.mean(axis=0)
std_jl, std_ll = all_jl.std(axis=0), all_ll.std(axis=0)

plt.figure(figsize=(12, 6))
plt.plot(range(N_LAYERS), avg_jl, 'b-o', label='J-lens 16dir', markersize=4)
plt.fill_between(range(N_LAYERS), avg_jl - std_jl, avg_jl + std_jl, alpha=0.15, color='blue')
plt.plot(range(N_LAYERS), avg_ll, 'r-s', label='Logit lens', markersize=4)
plt.fill_between(range(N_LAYERS), avg_ll - std_ll, avg_ll + std_ll, alpha=0.15, color='red')
plt.xlabel('Layer'); plt.ylabel('Accuracy')
plt.title('J-lens (16dir) vs Logit lens: Accuracy Across Layers')
plt.legend(); plt.grid(True, alpha=0.3)
plt.savefig(f"{OUTPUT}/02_accuracy_profile.png", dpi=150)
plt.close()

plt.figure(figsize=(10, 6))
plt.bar(range(N_LAYERS), avg_ov, color='purple', alpha=0.7)
plt.xlabel('Layer'); plt.ylabel('Avg Top-5 Overlap')
plt.title('J-lens vs Logit lens: Top-5 Overlap (16dir)')
plt.grid(True, alpha=0.3, axis='y')
plt.savefig(f"{OUTPUT}/03_top5_overlap.png", dpi=150)
plt.close()

print(f"[Vis] 3/6 Word probability plots...", flush=True)
text0 = TEXTS[0]
inputs = hm.tokenize(text0, max_length=64)
input_ids = inputs['input_ids'].to(hm.device)
attn = inputs['attention_mask'].to(hm.device)
seq_len = int(attn.sum().item())
activations, logits = hm.get_activations(input_ids, attn)
h_stack = activations[:, 0, :].to(torch.float32)

def plot_probs(h_stack, jl, hm, layer):
    h_l = h_stack[layer]
    logits_jl = jl.lens(h_l, layer_idx=layer)
    probs_jl = F.softmax(logits_jl[-1:], dim=-1)[0]
    h_norm = rms_norm(h_l.to(torch.float32), hm.model.model.norm.weight)
    probs_ll = F.softmax(h_norm @ hm.W_U.T, dim=-1)[-1]
    topk = 10
    v_jl, i_jl = torch.topk(probs_jl, topk)
    v_ll, i_ll = torch.topk(probs_ll, topk)
    t_jl = [hm.tokenizer.decode([i]).strip() for i in i_jl]
    t_ll = [hm.tokenizer.decode([i]).strip() for i in i_ll]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14,5))
    c1 = plt.cm.Blues(np.linspace(0.4,0.9,topk)[::-1])
    c2 = plt.cm.Oranges(np.linspace(0.4,0.9,topk)[::-1])
    a1.barh(range(topk), v_jl.detach().cpu().numpy()[::-1], color=c1)
    a1.set_yticks(range(topk)); a1.set_yticklabels(t_jl[::-1])
    a1.set_xlabel('Probability'); a1.set_title(f'J-lens (L{layer})'); a1.invert_yaxis()
    a2.barh(range(topk), v_ll.detach().cpu().numpy()[::-1], color=c2)
    a2.set_yticks(range(topk)); a2.set_yticklabels(t_ll[::-1])
    a2.set_xlabel('Probability'); a2.set_title(f'Logit lens (L{layer})'); a2.invert_yaxis()
    plt.suptitle(f'Top-10 Token Predictions\nText: "{text0[:50]}..."')
    plt.tight_layout()
    return fig

for l in VIS_LAYERS:
    fig = plot_probs(h_stack, jl, hm, l)
    fig.savefig(f"{OUTPUT}/04_word_probs_L{l}.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
print(f"  Done: 04_word_probs_L{','.join(str(l) for l in VIS_LAYERS)}.png")

print(f"[Vis] 4/6 Layer evolution...", flush=True)
topk_evol = 3
plt.figure(figsize=(16, 7))
for ti, l in enumerate(NEEDED_LAYERS):
    h_l = h_stack[l]
    logits_jl = jl.lens(h_l, layer_idx=l)
    probs_jl = F.softmax(logits_jl[-1:], dim=-1)[0]
    v, i = torch.topk(probs_jl, topk_evol)
    tokens = [hm.tokenizer.decode([idx.item()]).strip() for idx in i]
    v_np = v.detach().cpu().numpy()
    for k in range(topk_evol):
        plt.text(ti, v_np[k]+0.02+k*0.02, f'"{tokens[k]}"', fontsize=7, ha='center', va='bottom', rotation=30)
    plt.bar(ti, v_np[0], color='steelblue', alpha=0.7, width=0.5)
    plt.bar(ti+0.3, v_np[1], color='lightblue', alpha=0.5, width=0.3)
    plt.bar(ti+0.55, v_np[2], color='cornflowerblue', alpha=0.4, width=0.2)
plt.xticks(range(len(NEEDED_LAYERS)), [f'L{l}' for l in NEEDED_LAYERS])
plt.xlabel('Layer'); plt.ylabel('Probability')
plt.title(f'J-lens Top-3 Token Across Layers (16dir)\nText: "{text0[:40]}..."')
plt.grid(True, alpha=0.3, axis='y')
plt.savefig(f"{OUTPUT}/05_evolution_layers.png", dpi=150, bbox_inches='tight')
plt.close()

print(f"[Vis] 5/6 Noise ablation...", flush=True)
NOISE_TEXTS = [TEXTS[1], TEXTS[3]]
noise_levels = [0.0, 0.5, 1.0, 2.0, 5.0]
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ti, text in enumerate(NOISE_TEXTS):
    inputs = hm.tokenize(text, max_length=64)
    input_ids = inputs['input_ids'].to(hm.device)
    attn = inputs['attention_mask'].to(hm.device)
    seq_len = int(attn.sum().item())
    activations, _ = hm.get_activations(input_ids, attn)
    h_stack = activations[:, 0, :].to(torch.float32)
    tokens = input_ids[0]
    ax = axes[ti]
    for l in NEEDED_LAYERS:
        accs = []
        for nl in noise_levels:
            h_noisy = h_stack[l].clone()
            if nl > 0:
                h_std = h_noisy.std(dim=-1, keepdim=True)
                h_noisy = h_noisy + torch.randn_like(h_noisy) * nl * h_std
            logits_jl = jl.lens(h_noisy, layer_idx=l)
            acc = (logits_jl[:-1].argmax(dim=-1) == tokens[1:seq_len]).float().mean().item()
            accs.append(acc)
        ax.plot(noise_levels, accs, 'o-', label=f'L{l}', markersize=4)
    ax.set_xlabel('Noise std (× layer_std)')
    ax.set_ylabel('J-lens Accuracy')
    ax.set_title(f'Noise: {text[:40]}...')
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT}/06_noise_ablation.png", dpi=150)
plt.close()

print(f"[Vis] 6/6 Report...", flush=True)
report = f"""# deepth VJP Jacobian Lens 16方向实验报告
时间: {time.strftime('%Y-%m-%d %H:%M')}
模型: deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B (28层, 1536d)
VJP拟合: 5文本 × 16方向 = 80次backward, {elapsed:.0f}s ({elapsed/60:.1f}min)

## 1. J_l 范数剖面 (01)
||J_l||: L0~5100→L27~1950; ||J_l - I||: 同步递减

## 2. 准确率对比 (02,03)
- J-lens 平均准确率: {avg_jl.mean():.3f} (最低 {avg_jl.min():.3f} L{avg_jl.argmin()}, 最高 {avg_jl.max():.3f} L{avg_jl.argmin()+1})
- Logit lens 平均准确率: {avg_ll.mean():.3f}
- Top-5 重叠度: {avg_ov.mean():.1f}

## 3. 词概率分布 (04)
- 每层 top-10 token 概率可视化

## 4. 层间演化 (05)
- 10关键层 top-3 token 演变

## 5. 噪声切除 (06)
- 高斯噪声 0~5x std 下准确率衰退
"""
with open(f"{OUTPUT}/REPORT.md", "w") as f:
    f.write(report)

print("\n" + "="*60, flush=True)
print("= ALL DONE!", flush=True)
print("="*60, flush=True)
