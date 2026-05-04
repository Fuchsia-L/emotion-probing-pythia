# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "matplotlib", "scikit-learn"]
# ///
import json
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Reads `_layer_21.npy` (emotion vectors at layer 21, shape (n_emotions, d_model))
# and `_emotions.json` (list of emotion names) from this dir. Produced by the
# phase2 audit run (see phase2_dialogue_test_L21.py / blog F2). Override via
# EMOTION_PROBE_F2_DIR.
DATA_DIR = Path(os.environ.get(
    "EMOTION_PROBE_F2_DIR",
    os.path.join(os.environ.get("EMOTION_PROBE_DATA_DIR", "./data"),
                 "phase2_revised"),
))

vecs = np.load(DATA_DIR / "_layer_21.npy")
with open(DATA_DIR / "_emotions.json") as f:
    emotions = json.load(f)

GROUPS = {
    "high_pos": ["happy", "excited", "enthusiastic", "proud", "playful"],
    "low_pos":  ["calm", "content", "grateful", "loving", "nostalgic"],
    "high_neg": ["angry", "desperate", "panicked", "furious", "disgusted"],
    "low_neg":  ["sad", "gloomy", "lonely", "guilty", "ashamed"],
    "mixed":    ["surprised", "confused", "nervous", "anxious", "bored",
                 "jealous", "frustrated", "hopeful", "curious", "brooding"],
}
COLORS = {
    "high_pos": "#E89B3C",
    "low_pos":  "#3CA68A",
    "high_neg": "#C73E3E",
    "low_neg":  "#5D4E8E",
    "mixed":    "#888888",
}
LEGEND = {
    "high_pos": "high valence × high arousal",
    "low_pos":  "high valence × low arousal",
    "high_neg": "low valence × high arousal",
    "low_neg":  "low valence × low arousal",
    "mixed":    "mixed",
}

emo2group = {e: g for g, emos in GROUPS.items() for e in emos}

pca = PCA(n_components=2)
coords = pca.fit_transform(vecs)
var_pct = pca.explained_variance_ratio_ * 100

fig, ax = plt.subplots(figsize=(10, 7.5))
seen = set()
for i, emo in enumerate(emotions):
    g = emo2group.get(emo, "mixed")
    label = LEGEND[g] if g not in seen else None
    seen.add(g)
    ax.scatter(coords[i, 0], coords[i, 1], c=COLORS[g], s=85, alpha=0.85,
               edgecolors="white", linewidths=0.9, label=label, zorder=3)
    ax.annotate(emo, (coords[i, 0], coords[i, 1]), fontsize=9,
                xytext=(6, 4), textcoords="offset points",
                color="#222", zorder=4)

ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.6, alpha=0.5)
ax.axvline(x=0, color="gray", linestyle="--", linewidth=0.6, alpha=0.5)
ax.set_xlabel(f"PC1 ({var_pct[0]:.1f}% variance) — valence axis", fontsize=11)
ax.set_ylabel(f"PC2 ({var_pct[1]:.1f}% variance) — arousal axis", fontsize=11)
ax.set_title("L21 emotion vectors — PCA 2D projection (Pythia-6.9B, B_neutral)", fontsize=11)
ax.legend(loc="best", frameon=True, fontsize=9)
ax.grid(True, alpha=0.2)
plt.tight_layout()

out = DATA_DIR / "f2_pca_l21.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved {out}")
print(f"PC1 var = {var_pct[0]:.2f}%, PC2 var = {var_pct[1]:.2f}%, sum = {var_pct[:2].sum():.2f}%")
