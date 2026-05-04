# Phase 0: 搭环境 + 加载模型 + 提取残差流激活 + print shape
# 目标：确认一切能跑，看到激活的 shape

# ============================================================
# Cell 1: 安装依赖（Colab 里跑一次就行）
# ============================================================
# !pip install transformer_lens transformers torch einops jaxtyping

# ============================================================
# Cell 2: 加载 Pythia-1.4B
# ============================================================
import torch
import transformer_lens as tl

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

model = tl.HookedTransformer.from_pretrained("pythia-1.4b", device=device)
print(f"Model loaded: {model.cfg.model_name}")
print(f"Layers: {model.cfg.n_layers}")       # 应该是 24
print(f"d_model: {model.cfg.d_model}")        # 应该是 2048
print(f"n_heads: {model.cfg.n_heads}")
print(f"vocab_size: {model.cfg.d_vocab}")

# ============================================================
# Cell 3: 跑一个简单的 forward pass，提取残差流
# ============================================================
test_text = "The puppy was lost in the rain for three days. Everyone was worried sick."

# 跑 forward pass，缓存所有中间激活
logits, cache = model.run_with_cache(test_text)

print(f"\nlogits shape: {logits.shape}")  # [1, seq_len, vocab_size]
print(f"Tokens: {model.to_str_tokens(test_text)}")
print(f"Num tokens: {len(model.to_str_tokens(test_text))}")

# 提取特定层的残差流
target_layer = model.cfg.n_layers * 2 // 3  # 约 2/3 深度 = 第 16 层
resid = cache[f"blocks.{target_layer}.hook_resid_post"]
print(f"\nTarget layer: {target_layer}")
print(f"Residual stream shape: {resid.shape}")  # [1, seq_len, d_model]

# ============================================================
# Cell 4: 验证——对残差流做 mean pooling（跳过前 N 个 token）
# ============================================================
skip_tokens = 5  # 论文用 50，我们文本短先用 5
mean_activation = resid[0, skip_tokens:, :].mean(dim=0)
print(f"\nMean activation shape: {mean_activation.shape}")  # [d_model] = [2048]
print(f"Mean activation norm: {mean_activation.norm():.4f}")

# ============================================================
# Cell 5: 快速 logit lens 测试
# ============================================================
# 看看每一层的残差流 unembed 之后预测什么 token
print("\n=== Logit Lens: top predictions at each layer ===")
for layer_idx in [0, 8, 16, 23]:
    resid_at_layer = cache[f"blocks.{layer_idx}.hook_resid_post"]
    # 取最后一个 token 的残差流
    last_token_resid = resid_at_layer[0, -1, :]
    # unembed
    logits_at_layer = model.unembed(model.ln_final(last_token_resid.unsqueeze(0).unsqueeze(0)))
    top_tokens = logits_at_layer[0, 0].topk(5)
    top_words = [model.to_single_str_token(t.item()) for t in top_tokens.indices]
    print(f"Layer {layer_idx:2d}: {top_words}")

print("\n✅ Phase 0 完成！模型加载正常，残差流提取正常。")
print(f"   下一步：Phase 1 — 造情绪数据集，提取情绪向量")
