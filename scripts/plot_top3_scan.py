# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "matplotlib"]
# ///
import csv
import os
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt

# Reads `target_rank.csv` (long-format CSV with columns
# layer,start_token,scenario_idx,target_emotion,target_rank — produced by the
# phase2 audit run; see phase2_dialogue_test_L21.py / blog F2).
# Override directory via EMOTION_PROBE_F2_DIR.
DATA_DIR = Path(os.environ.get(
    "EMOTION_PROBE_F2_DIR",
    os.path.join(os.environ.get("EMOTION_PROBE_DATA_DIR", "./data"),
                 "phase2_revised"),
))

ranks = defaultdict(list)
with open(DATA_DIR / "target_rank.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        ranks[(int(row["layer"]), int(row["start_token"]))].append(int(row["target_rank"]))

layers = sorted({k[0] for k in ranks})
top3_s0 = [100 * sum(1 for r in ranks[(L, 0)] if r <= 3) / len(ranks[(L, 0)]) for L in layers]
top3_s50 = [100 * sum(1 for r in ranks[(L, 50)] if r <= 3) / len(ranks[(L, 50)]) for L in layers]

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(layers, top3_s0, "o-", color="#1B7B6B", linewidth=2.2, markersize=5,
        label="full-text mean (start=0)")
ax.plot(layers, top3_s50, "s-", color="#C24D2C", linewidth=2.2, markersize=5,
        label="skip first 50 tokens (start=50)")
ax.axhline(y=10, color="gray", linestyle="--", linewidth=1, alpha=0.7, label="chance = 10%")

ax.axvspan(26, 30, alpha=0.12, color="#1B7B6B", zorder=0)
ax.text(28, 72, "late-layer\nplateau", ha="center", va="center", fontsize=9,
        color="#1B7B6B", style="italic")

ax.set_xlabel("Layer", fontsize=11)
ax.set_ylabel("Top-3 accuracy (%)", fontsize=11)
ax.set_title("Implicit emotion top-3 readability across layers (n=15, Pythia-6.9B)", fontsize=11)
ax.set_xticks(range(0, 32, 2))
ax.set_ylim(0, 80)
ax.set_xlim(-0.5, 31.5)
ax.legend(loc="lower right", frameon=True, fontsize=9)
ax.grid(True, alpha=0.25)
plt.tight_layout()

out = DATA_DIR / "layer_scan_top3.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved {out}")
print(f"top3 @ start=0  L14={top3_s0[14]:.0f}%  L26-30={[round(x) for x in top3_s0[26:31]]}")
print(f"top3 @ start=50 L14={top3_s50[14]:.0f}%  L15={top3_s50[15]:.0f}%  L31={top3_s50[31]:.0f}%")
