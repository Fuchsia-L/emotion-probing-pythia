"""Phase 3: Activation Steering — 往模型中间层注入情绪向量，看生成文本的变化

Env vars:
  EMOTION_PROBE_DATA_DIR     — base data dir (default: ./data)
  EMOTION_PROBE_PHASE1_CKPT  — phase 1 checkpoint path
                                (default: $EMOTION_PROBE_DATA_DIR/emotion_probing_phase1.pt)
  EMOTION_PROBE_OUT_DIR      — output dir for steering results
                                (default: ./results/figures_steering)
"""

import os
import torch
import transformer_lens as tl

DATA_DIR = os.environ.get("EMOTION_PROBE_DATA_DIR", "./data")
PHASE1_CHECKPOINT = os.environ.get(
    "EMOTION_PROBE_PHASE1_CKPT",
    os.path.join(DATA_DIR, "emotion_probing_phase1.pt"),
)
OUT_DIR = os.environ.get("EMOTION_PROBE_OUT_DIR", "./results/figures_steering")

device = "cpu"
model = tl.HookedTransformer.from_pretrained("pythia-410m", device=device)

data = torch.load(PHASE1_CHECKPOINT, weights_only=False)
emotion_vectors_clean = data["emotion_vectors_clean"]
TARGET_LAYER = data["target_layer"]
EMOTIONS = data["emotions"]

neutral_prompts = [
    "The woman walked into the room and",
    "He picked up the phone and said",
    "After opening the door, she noticed",
    "The man sat down at the table and",
    "Looking out the window, he thought about",
    "Two coworkers met in the hallway and one of them said,",
    "The letter arrived on a Tuesday morning and it",
    "When the meeting ended, everyone",
    "The child ran toward the gate because",
    "He stared at the screen for a long time before",
]

ALPHAS = [0.5, 1, 2, 4, 8]
MAX_NEW_TOKENS = 50


def steer_generate(prompt, emotion, alpha, normalize=True):
    vec = emotion_vectors_clean[emotion].to(device)
    if normalize:
        vec = vec / vec.norm()
    steering_vec = alpha * vec

    def hook_fn(activation, hook):
        activation[:, :, :] += steering_vec
        return activation

    hook_name = f"blocks.{TARGET_LAYER}.hook_resid_post"
    input_ids = model.to_tokens(prompt)

    with torch.no_grad():
        tokens = input_ids.clone()
        for _ in range(MAX_NEW_TOKENS):
            with model.hooks(fwd_hooks=[(hook_name, hook_fn)]):
                logits = model(tokens)
            next_token = logits[0, -1, :].argmax(dim=-1, keepdim=True)
            tokens = torch.cat([tokens, next_token.unsqueeze(0)], dim=-1)
            if next_token.item() == model.tokenizer.eos_token_id:
                break

    full_text = model.to_string(tokens[0])
    generated = full_text[len(model.to_string(input_ids[0])):]
    return generated.strip()


# ============================================================
# 跑实验
# ============================================================
os.makedirs(OUT_DIR, exist_ok=True)

for mode_name, do_normalize in [("normalized", True), ("raw", False)]:
    print(f"\n{'='*60}")
    print(f"  MODE: {mode_name}")
    print(f"{'='*60}")

    out_path = os.path.join(OUT_DIR, f"results_{mode_name}.txt")
    with open(out_path, "w", encoding="utf-8") as f:

        # baseline: α=0，只跑一次
        f.write(f"{'='*60}\n")
        f.write(f"  BASELINE (α=0, no steering)\n")
        f.write(f"{'='*60}\n\n")
        print("\n--- baseline (α=0) ---")
        for i, prompt in enumerate(neutral_prompts):
            gen = steer_generate(prompt, EMOTIONS[0], 0, normalize=do_normalize)
            f.write(f"  [{i}] {prompt} >> {gen}\n")
            if i < 3:
                print(f"  {prompt} >> {gen[:60]}...")

        # 每个情绪 × 每个系数
        for emotion in EMOTIONS:
            f.write(f"\n{'='*60}\n")
            f.write(f"  {emotion.upper()}\n")
            f.write(f"{'='*60}\n")
            print(f"\n--- {emotion} ---")

            for alpha in ALPHAS:
                f.write(f"\n  α = {alpha}\n")
                f.write(f"  {'-'*40}\n")
                for i, prompt in enumerate(neutral_prompts):
                    gen = steer_generate(prompt, emotion, alpha, normalize=do_normalize)
                    f.write(f"  [{i}] {prompt} >> {gen}\n")
                    if i == 0:
                        preview = gen[:70].replace('\n', ' ')
                        print(f"  α={alpha:>4}: {preview}...")

    print(f"\nSaved: {out_path}")

print("\n✅ Phase 3 完成！")
