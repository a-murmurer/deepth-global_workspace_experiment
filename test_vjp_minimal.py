"""
test_vjp_minimal.py -- VJP with 1 text, 2 directions only
"""
import warnings
warnings.filterwarnings('ignore')
import torch, time
import sys
sys.path.insert(0, '/home/courtfolly/deepth')
from deepth import HookedModel, VJPJacobianLens, rms_norm

MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"

print("=" * 60)
print("VJP Minimal Test (1 text, 2 directions)")
print("=" * 60)

hm = HookedModel(model_name=MODEL_NAME, dtype=torch.bfloat16, local_files_only=True)
jl = VJPJacobianLens(hm)

# 1 text, 2 directions only
print("\n[1] VJP fit (1 text, 2 directions)...")
t0 = time.time()
jl.fit_tokens(
    texts=["中国的首都是北京,它是一个有着悠久历史的城市。"],
    max_length=16,  # shorter
    n_directions=2,
    verbose=True
)
t1 = time.time()
print(f"\n  Took: {t1-t0:.1f}s")

# Check early layers
L, H = hm.num_layers, hm.hidden_size
print(f"\n[2] J_l vs I:")
for l in [0, 3, 7, 14, 27]:
    diff = (jl.jlens[l] - torch.eye(H)).norm().item()
    print(f"  L{l:2d}: ||J_l - I|| = {diff:.4f}")

print("\nDone!")
PYEOF
