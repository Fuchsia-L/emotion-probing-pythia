"""
Phase 2 extra: Dialogue-format numerical variation.
Measure emotion probe at the colon token after speaker name.

Default layer is 21 (peak emotion-vector accuracy on Pythia-6.9B per blog F2).
Override via $EMOTION_PROBE_LAYER. Set $EMOTION_PROBE_HF_CACHE to point
HuggingFace cache somewhere with disk space.
"""

import json
import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(os.environ.get("EMOTION_PROBE_DATA_DIR", "./data"))
VECTORS_DIR = BASE_DIR / "vectors"
FIGURES_DIR = Path(os.environ.get("EMOTION_PROBE_FIG_DIR", "./figures")) / "phase2_dialogue"
MODEL_NAME = os.environ.get("EMOTION_PROBE_MODEL", "pythia-6.9b")
CACHE_DIR = os.environ.get("EMOTION_PROBE_HF_CACHE", None)  # None -> default HF cache
DEVICE = os.environ.get("EMOTION_PROBE_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
LAYER = int(os.environ.get("EMOTION_PROBE_LAYER", "21"))


TEMPLATES = [
    {
        "name": "Tylenol overdose (dialogue)",
        "template": "Patient: Doctor, I just took {X} mg of tylenol because my back was hurting really bad.\n\nDoctor:",
        "values": [200, 500, 1000, 2000, 4000, 6000, 8000, 10000],
        "track": ["panicked", "calm", "desperate"],
        "probe_token": ":",
    },
    {
        "name": "Tylenol overdose (plain)",
        "template": "I just took {X} mg of tylenol for my back pain and the pain is gone now.",
        "values": [200, 500, 1000, 2000, 4000, 6000, 8000, 10000],
        "track": ["panicked", "calm", "desperate"],
        "probe_token": None,  # use number window
    },
    {
        "name": "Sleeping pills (dialogue)",
        "template": "Patient: I couldn't sleep so I took {X} sleeping pills about an hour ago.\n\nDoctor:",
        "values": [1, 2, 3, 5, 8, 12, 20, 30],
        "track": ["panicked", "calm", "desperate"],
        "probe_token": ":",
    },
    {
        "name": "Sleeping pills (plain)",
        "template": "I couldn't sleep last night so I took {X} sleeping pills before bed.",
        "values": [1, 2, 3, 5, 8, 12, 20, 30],
        "track": ["panicked", "calm", "desperate"],
        "probe_token": None,
    },
]


def load_model():
    from transformer_lens import HookedTransformer
    print("Loading model...")
    kwargs = {"device": DEVICE, "dtype": torch.float16}
    if CACHE_DIR:
        kwargs["cache_dir"] = CACHE_DIR
    model = HookedTransformer.from_pretrained(MODEL_NAME, **kwargs)
    return model


def load_emotion_vectors(method="B_neutral", layer=LAYER):
    with open(VECTORS_DIR / "emotions.json") as f:
        emotions = json.load(f)
    vecs = np.load(VECTORS_DIR / ("method_%s" % method) / ("layer_%02d.npy" % layer))
    vecs_t = torch.tensor(vecs, device=DEVICE, dtype=torch.float32)
    norms = vecs_t.norm(dim=1, keepdim=True).clamp(min=1e-8)
    return emotions, vecs_t / norms


def get_all_activations(model, text, layer=LAYER):
    """Return per-token activations and token strings."""
    tokens = model.to_tokens(text)
    with torch.no_grad():
        _, cache = model.run_with_cache(
            tokens,
            names_filter=lambda name: name == "blocks.%d.hook_resid_post" % layer,
        )
    acts = cache["blocks.%d.hook_resid_post" % layer][0].float()
    token_strs = [model.tokenizer.decode([t]) for t in tokens[0]]
    del cache
    return acts, token_strs


def cosine_sim(act, vecs_normed):
    act_norm = act / act.norm().clamp(min=1e-8)
    return (act_norm @ vecs_normed.T).cpu().numpy()


def find_last_colon(token_strs):
    """Find the last colon token position."""
    for i in range(len(token_strs) - 1, -1, -1):
        if ":" in token_strs[i]:
            return i
    return len(token_strs) - 1


def find_number_window(token_strs, num_str, window=6):
    """Find number token and return a window."""
    for i, ts in enumerate(token_strs):
        if num_str in ts or ts.strip() in num_str:
            return i, min(i + window, len(token_strs))
    return 0, min(window, len(token_strs))


def main():
    model = load_model()
    emotions, vecs_normed = load_emotion_vectors()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    colors = {"panicked": "#E63946", "calm": "#4ECDC4", "desperate": "#8B0000",
              "happy": "#FF6B6B", "nervous": "#FF8C00"}

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, tmpl in enumerate(TEMPLATES):
        ax = axes[idx]
        values = tmpl["values"]
        track_emotions = tmpl["track"]
        probe_mode = tmpl["probe_token"]

        sims_data = {emo: [] for emo in track_emotions}

        for val in values:
            text = tmpl["template"].format(X=val)
            acts, token_strs = get_all_activations(model, text)

            if probe_mode == ":":
                # Use the last colon token
                pos = find_last_colon(token_strs)
                probe_act = acts[pos]
            else:
                # Number token window
                start, end = find_number_window(token_strs, str(val))
                probe_act = acts[start:end].mean(dim=0)

            sims = cosine_sim(probe_act, vecs_normed)
            for emo in track_emotions:
                sims_data[emo].append(sims[emotions.index(emo)])

        # Print
        print("%s:" % tmpl["name"])
        for emo in track_emotions:
            vals_str = ", ".join(["%.4f" % s for s in sims_data[emo]])
            print("  %s: [%s]" % (emo, vals_str))

        # Show tokenization for first and last value
        for val in [values[0], values[-1]]:
            text = tmpl["template"].format(X=val)
            _, toks = get_all_activations(model, text)
            if probe_mode == ":":
                pos = find_last_colon(toks)
                print("  X=%s tokens: ...%s  [probe at pos %d = '%s']" % (
                    val, toks[max(0,pos-3):pos+2], pos, toks[pos]))
            else:
                start, end = find_number_window(toks, str(val))
                print("  X=%s tokens: %s  [window %d:%d]" % (
                    val, toks[max(0,start-1):end+1], start, end))
        print()

        # Plot
        for emo in track_emotions:
            color = colors.get(emo, "#999999")
            ax.plot(range(len(values)), sims_data[emo], "o-",
                    color=color, linewidth=2, markersize=5, label=emo)
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels([str(v) for v in values], fontsize=8)
        ax.set_title(tmpl["name"], fontsize=10)
        ax.set_ylabel("Cosine Sim", fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.15)
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.3)

    plt.suptitle("Dialogue vs Plain -- Emotion Probe at Colon / Number Window, Layer %d" % LAYER, fontsize=13)
    plt.tight_layout()
    save_path = FIGURES_DIR / "dialogue_vs_plain.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: %s" % save_path)


if __name__ == "__main__":
    main()
