"""
快速测试: Qwen2Model output_hidden_states 是否保留 grad_fn.
"""
import warnings
warnings.filterwarnings('ignore')
import torch
from deepth import HookedModel

hm = HookedModel("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", dtype=torch.bfloat16, local_files_only=True)
text = "中国的首都是北京。"
inputs = hm.tokenize(text, max_length=32)
input_ids = inputs['input_ids'].to(hm.device)
attn = inputs['attention_mask'].to(hm.device)

# Test 1: 用 model.model (Qwen2Model) forward with output_hidden_states
hm.model.zero_grad()
with torch.set_grad_enabled(True):
    # 不对。。。 hm.model 是 Qwen2ForCausalLM, 用 hm.model.model 是 Qwen2Model
    out = hm.model.model(
        input_ids=input_ids, attention_mask=attn,
        output_hidden_states=True, return_dict=True
    )
    hs = out.hidden_states  # tuple of (bs, seq, H)
    last = out.last_hidden_state  # (bs, seq, H), norm'd
    print(f"hidden_states: {len(hs)} elements")
    for i in range(min(3, len(hs))):
        print(f"  h_{i}: shape={hs[i].shape}, requires_grad={hs[i].requires_grad}, grad_fn={hs[i].grad_fn is not None}")
    print(f"  last: shape={last.shape}, requires_grad={last.requires_grad}, grad_fn={last.grad_fn is not None}")

    # Test 2: h_L = norm 之前的 layer 27 的输出
    h_L_before_norm = hs[-1]  # 这个可能已经 norm 了？
    print(f"\n  hs[-1] (norm'd? we need to check):")
    print(f"    hs[-1].requires_grad={hs[-1].requires_grad}")
    print(f"    hs[-1].grad_fn={hs[-1].grad_fn}")
    
    # 让我们直接取 hs[-2] (第 27 层的输出,即被 norm 之前的)
    h_27_raw = hs[-2] if len(hs) > 1 else None
    if h_27_raw is not None:
        print(f"\n  hs[-2] (layer 27 output, before final_norm):")
        print(f"    requires_grad={h_27_raw.requires_grad}")
        print(f"    grad_fn={h_27_raw.grad_fn}")
    
    # Test 3: 所有 hs 都带 grad_fn?
    for i, h in enumerate(hs):
        if h.grad_fn is not None:
            print(f"  hs[{i}]: HAS grad_fn")
            break
    else:
        print("  NONE of hidden_states have grad_fn")

    # Test 4: 用 register_hook + no detach
    hm2 = HookedModel("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", dtype=torch.bfloat16, local_files_only=True)
    # 重新注册 hook, 不 detach
    for handle in hm2.fwd_handles:
        handle.remove()
    hm2.fwd_handles = []
    hm2.layer_activations = [None] * hm2.num_layers
    
    def make_no_detach_hook(idx):
        def hook(module, input, output):
            hidden = output[0] if isinstance(output, tuple) else output
            hm2.layer_activations[idx] = hidden  # no detach!
        return hook
    
    for i in range(hm2.num_layers):
        handle = hm2.model.model.layers[i].register_forward_hook(make_no_detach_hook(i))
        hm2.fwd_handles.append(handle)
    
    out2 = hm2.model(input_ids=input_ids, attention_mask=attn)
    for i in range(min(3, hm2.num_layers)):
        h = hm2.layer_activations[i]
        print(f"\n  NO_DETACH h_{i}: shape={h.shape}, requires_grad={h.requires_grad}, grad_fn={h.grad_fn is not None}")
    
    # 做 backward 测试
    h_L_last = hm2.layer_activations[-1][0, -1]  # (H,)
    v = torch.randn(h_L_last.shape[0])
    loss = (v * h_L_last).sum()
    grads = torch.autograd.grad(loss, hm2.layer_activations[:5], retain_graph=True, allow_unused=True)
    for i, g in enumerate(grads):
        if g is not None:
            print(f"  Grad h_{i}: shape={g.shape}")
        else:
            print(f"  Grad h_{i}: None")

print("\n✅ 测试完成")
PYEOF