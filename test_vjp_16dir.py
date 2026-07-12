import warnings
warnings.filterwarnings('ignore')
import torch
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deepth import HookedModel, VJPJacobianLens, rms_norm

# Force unbuffered stdout
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
hm = HookedModel(MODEL, dtype=torch.bfloat16, local_files_only=True)
print("Model loaded OK", flush=True)

jl = VJPJacobianLens(hm)

# 5 texts, 16 directions each
texts = [
    "中国的首都是北京,它是一个拥有悠久历史的城市。",
    "地球围绕太阳公转,这是万有引力作用的结果。",
    "Deep learning is a method that allows computers to learn from data.",
    "如果所有的A都是B,且所有的B都是C,那么所有的A都是C。",
    "小明有5个苹果,又买了3个,现在他一共有多少个苹果?",
]

t0 = time.time()
print(f"Starting VJP fit at {time.strftime('%H:%M:%S')}...", flush=True)
jl.fit_tokens(texts=texts, max_length=32, n_directions=8, verbose=True)
elapsed = time.time() - t0
print(f"\n=== Fitting complete in {elapsed:.0f}s ({elapsed/60:.1f} min) ===", flush=True)

# Save J_l matrix
torch.save(jl.jlens, "jlens_16dir.pt")
print(f"Saved jlens to jlens_16dir.pt (shape={jl.jlens.shape})", flush=True)

# Accuracy benchmark
print("\n=== Accuracy Benchmark ===", flush=True)
for text in texts:
    inputs = hm.tokenize(text, max_length=64)
    input_ids = inputs['input_ids'].to(hm.device)
    attn = inputs['attention_mask'].to(hm.device)
    seq_len = int(attn.sum().item())

    activations, logits = hm.get_activations(input_ids, attn)
    h_stack = activations[:, 0, :].to(torch.float32)
    tokens = input_ids[0]

    print(f"\nText: {text[:50]}", flush=True)
    for l in [0, 7, 14, 21, 27]:
        h_l = h_stack[l]

        # J-lens
        logits_jl = jl.lens(h_l, layer_idx=l)
        preds = logits_jl[:-1].argmax(dim=-1)
        acc = (preds == tokens[1:seq_len]).float().mean().item()

        # Logit lens
        h_float = h_l.to(torch.float32)
        normed = rms_norm(h_float, hm.model.model.norm.weight)
        logits_ll = normed @ hm.W_U.T
        acc_ll = (logits_ll[:-1].argmax(dim=-1) == tokens[1:seq_len]).float().mean().item()

        # Top-5 overlap
        top5_jl = logits_jl[:-1].topk(5).indices
        top5_ll = logits_ll[:-1].topk(5).indices
        overlap = 0
        for pos in range(seq_len-1):
            overlap += len(set(top5_jl[pos].tolist()) & set(top5_ll[pos].tolist()))
        avg_overlap = overlap / (seq_len - 1)

        diff = "GREEN" if acc > acc_ll + 0.1 else ("GRAY" if abs(acc-acc_ll) < 0.05 else "RED")
        print(f"  L{l:2d}: J-lens={acc:.3f}  Logit={acc_ll:.3f}  Top5Overlap={avg_overlap:.1f}  {diff}", flush=True)

print("\nDone!", flush=True)
