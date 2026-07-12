"""
test_vjp.py -- VJP Jacobian Lens quick test
"""
import warnings
warnings.filterwarnings('ignore')
import torch
import time
import sys
sys.path.insert(0, '/home/courtfolly/deepth')
from deepth import HookedModel, VJPJacobianLens, rms_norm

MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"

TEST_TEXTS = [
    "中国的首都是北京,它是一个有着悠久历史的城市。",
    "地球围绕太阳公转,这是万有引力作用的结果。",
]

print("=" * 60)
print("VJP Jacobian Lens Quick Test")
print("=" * 60)

# Step 1: Load model
print("\n[1] Loading model...")
hm = HookedModel(model_name=MODEL_NAME, dtype=torch.bfloat16, local_files_only=True)
jl = VJPJacobianLens(hm)

# Step 2: VJP fitting (2 texts x 4 directions = 8 backwards)
print("\n[2] VJP fitting (2 texts, 4 directions/text)...")
t0 = time.time()
jl.fit_tokens(texts=TEST_TEXTS, max_length=32, n_directions=4, verbose=True)
t1 = time.time()
print(f"\n  Fitting took: {t1-t0:.1f}s")

# Step 3: Check J_l vs I
print("\n[3] J_l vs Identity check...")
L, H = hm.num_layers, hm.hidden_size
for l in [0, 1, 2, 3, 7, 14, 21, 27]:
    diff = (jl.jlens[l] - torch.eye(H)).norm().item()
    print(f"  Layer {l:2d}: ||J_l - I|| = {diff:.4f}")

non_I = sum(((jl.jlens[l] - torch.eye(H)).norm().item() > 0.5) for l in range(L))
print(f"  {non_I}/{L} layers have ||J_l - I|| > 0.5")

# Step 4: J-lens vs logit lens accuracy comparison
print("\n[4] J-lens vs Logit Lens accuracy...")
for text in TEST_TEXTS:
    inputs = hm.tokenize(text, max_length=64)
    input_ids = inputs['input_ids'].to(hm.device)
    attn = inputs['attention_mask'].to(hm.device)
    
    activations, logits = hm.get_activations(input_ids, attn)
    h_stack = activations[:, 0, :].to(torch.float32)
    tokens = input_ids[0]
    seq_len = int(attn.sum().item())
    
    print(f"\n  Text: {text[:40]}...")
    
    for l in [0, 1, 2, 3, 4, 5, 7, 14, 27]:
        h_l = h_stack[l]
        
        # J-lens
        logits_jl = jl.lens(h_l, layer_idx=l)
        preds_jl = logits_jl[:-1].argmax(dim=-1)
        acc_jl = (preds_jl == tokens[1:seq_len]).float().mean().item()
        
        # Logit lens
        h_float = h_l.to(torch.float32)
        normed = rms_norm(h_float, hm.model.model.norm.weight)
        logits_ll = normed @ hm.W_U.T
        preds_ll = logits_ll[:-1].argmax(dim=-1)
        acc_ll = (preds_ll == tokens[1:seq_len]).float().mean().item()
        
        indicator = " GREEN" if acc_jl > acc_ll + 0.05 else (" GRAY" if abs(acc_jl - acc_ll) < 0.05 else " RED")
        print(f"    L{l:2d}: J-lens={acc_jl:.3f}  Logit={acc_ll:.3f}{indicator}")

print("\nDone!")
PYEOF
