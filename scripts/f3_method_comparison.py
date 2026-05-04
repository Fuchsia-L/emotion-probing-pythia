"""
F3 method comparison ablation - per-class diagnostic table.

4 emotion-vector extraction methods at Layer 14
(best 30-way classifier on Pythia-6.9B per the blog F2 layer scan):
  A         : emo_mean - global_mean
  B_neutral : A - proj_onto(neutral_top_PCs explaining 50% variance)
  C         : per-emotion PCA (50% within-class var removed) -> mean - global_mean
  D         : apply C, then project out neutral basis (= B_neutral on top of C)

Train/test split: 100 train + 20 test per emotion, seed=42, balanced.
All vectors computed from TRAIN side only - no leakage.
Classification: argmax(test_act @ V^T), per-emotion accuracy on its 20 test stories.

Inputs (cached residual-stream means):
  $EMOTION_PROBE_DATA_DIR/activations/<emotion>.npy   shape (120, n_layers, d_model)
  $EMOTION_PROBE_DATA_DIR/activations/_neutral.npy    shape (500, n_layers, d_model)
Output:
  $EMOTION_PROBE_OUT_DIR/f3_method_comparison.md      (default ./results)
"""

import os
import numpy as np
import torch
from pathlib import Path

BASE = Path(os.environ.get('EMOTION_PROBE_DATA_DIR', './data'))
ACT  = BASE / 'activations'
OUT_DIR = Path(os.environ.get('EMOTION_PROBE_OUT_DIR', './results'))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT  = OUT_DIR / 'f3_method_comparison.md'
LAYER = int(os.environ.get('EMOTION_PROBE_LAYER', '14'))
SEED = 42
N_TEST = 20
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f'Device: {DEVICE}')
print(f'Layer: {LAYER}')
print(f'Seed:  {SEED}')

emotions = sorted(p.stem for p in ACT.glob('*.npy') if not p.stem.startswith('_'))
assert len(emotions) == 30, f'expected 30 emotions, got {len(emotions)}'
print(f'Emotions: {len(emotions)}')

# ---- Load activations, slice to LAYER, build train/test split ---------------
rng = np.random.RandomState(SEED)
train_acts, test_acts = {}, {}
for emo in emotions:
    arr = np.load(ACT / f'{emo}.npy')[:, LAYER, :]    # (120, 4096)
    idx = np.arange(arr.shape[0])
    rng.shuffle(idx)
    test_idx, train_idx = idx[:N_TEST], idx[N_TEST:]
    train_acts[emo] = torch.tensor(arr[train_idx], device=DEVICE, dtype=torch.float32)
    test_acts[emo]  = torch.tensor(arr[test_idx],  device=DEVICE, dtype=torch.float32)

n_train = train_acts[emotions[0]].shape[0]
n_test  = test_acts[emotions[0]].shape[0]
d_model = train_acts[emotions[0]].shape[1]
print(f'Train per emotion: {n_train}, Test per emotion: {n_test}, d_model: {d_model}')

neutral = np.load(ACT / '_neutral.npy')[:, LAYER, :]   # (500, 4096)
neutral_t = torch.tensor(neutral, device=DEVICE, dtype=torch.float32)
print(f'Neutral acts: {neutral_t.shape}')

# ---- Method A ---------------------------------------------------------------
emo_means = {e: train_acts[e].mean(dim=0) for e in emotions}
global_mean = torch.stack(list(emo_means.values())).mean(dim=0)
V_A = {e: emo_means[e] - global_mean for e in emotions}

# ---- Neutral PCA basis (50% var) -------------------------------------------
centered_n = neutral_t - neutral_t.mean(dim=0)
cov_n = centered_n.T @ centered_n / len(centered_n)
evals_n, evecs_n = torch.linalg.eigh(cov_n)
evals_n = evals_n.flip(0); evecs_n = evecs_n.flip(1)
cumvar_n = torch.cumsum(evals_n, dim=0) / evals_n.sum()
n_neutral_pcs = int((cumvar_n < 0.5).sum().item()) + 1
neutral_basis = evecs_n[:, :n_neutral_pcs]
print(f'Neutral 50%-var PCs at L{LAYER}: {n_neutral_pcs}')

def project_out(v, basis):
    return v - basis @ (basis.T @ v)

# ---- Method B_neutral -------------------------------------------------------
V_B = {e: project_out(V_A[e].clone(), neutral_basis) for e in emotions}

# ---- Method C: per-class PCA denoising --------------------------------------
V_C = {}
per_class_pcs = {}
for emo in emotions:
    acts = train_acts[emo]
    emo_mean = acts.mean(dim=0)
    centered = acts - emo_mean
    cov = centered.T @ centered / len(acts)
    evals, evecs = torch.linalg.eigh(cov)
    evals = evals.flip(0); evecs = evecs.flip(1)
    cumvar = torch.cumsum(evals, dim=0) / evals.sum()
    k = int((cumvar < 0.5).sum().item()) + 1
    per_class_pcs[emo] = k
    basis = evecs[:, :k]
    residuals = centered - (centered @ basis) @ basis.T
    denoised_mean = (residuals + emo_mean).mean(dim=0)
    V_C[emo] = denoised_mean - global_mean

# ---- Method D: C then project out neutral basis -----------------------------
V_D = {e: project_out(V_C[e].clone(), neutral_basis) for e in emotions}

def stack_vecs(V):
    return torch.stack([V[e] for e in emotions])

V_A_mat, V_B_mat, V_C_mat, V_D_mat = map(stack_vecs, (V_A, V_B, V_C, V_D))

def per_class_acc(V_mat, center_test=False):
    """Returns (per-class acc dict, aggregate acc).
    center_test=True subtracts global_mean from test acts (cosine-style
    after also normalizing rows below).
    """
    accs = {}
    correct, seen = 0, 0
    for i, emo in enumerate(emotions):
        acts = test_acts[emo]
        if center_test:
            acts = acts - global_mean
        scores = acts @ V_mat.T
        preds = scores.argmax(dim=1)
        c = (preds == i).sum().item()
        accs[emo] = c / len(acts)
        correct += c; seen += len(acts)
    return accs, correct / seen

# Primary: spec metric (raw dot product, no centering)
acc_A, agg_A = per_class_acc(V_A_mat)
acc_B, agg_B = per_class_acc(V_B_mat)
acc_C, agg_C = per_class_acc(V_C_mat)
acc_D, agg_D = per_class_acc(V_D_mat)

# Secondary: centered-test (test_act - global_mean) @ V — standard projection metric.
# Useful sanity check; comparable to F4's 34.6% on 30-way classifier.
acc_A_c, agg_A_c = per_class_acc(V_A_mat, center_test=True)
acc_B_c, agg_B_c = per_class_acc(V_B_mat, center_test=True)
acc_C_c, agg_C_c = per_class_acc(V_C_mat, center_test=True)
acc_D_c, agg_D_c = per_class_acc(V_D_mat, center_test=True)
print(f'Centered-test aggregate: A={agg_A_c:.4f} B={agg_B_c:.4f} C={agg_C_c:.4f} D={agg_D_c:.4f}')

print('Aggregate accuracies:')
print(f'  A         : {agg_A:.4f}')
print(f'  B_neutral : {agg_B:.4f}')
print(f'  C         : {agg_C:.4f}')
print(f'  D         : {agg_D:.4f}')

# ---- A vs B_neutral diagnostics --------------------------------------------
diag = {}
for emo in emotions:
    vA = V_A[emo]; vB = V_B[emo]
    nA = vA.norm().item(); nB = vB.norm().item()
    removed = (vA - vB).norm().item() / nA * 100.0
    cos = torch.dot(vA, vB).item() / (nA * nB + 1e-12)
    diag[emo] = (removed, cos, nB / nA)

# ---- Build markdown output --------------------------------------------------
# Compute deltas on the centered-test metric: raw-dot-product collapses A/C to
# noise so cross-method "winner/loser" rankings on that metric are uninformative.
delta_BA = {e: acc_B_c[e] - acc_A_c[e] for e in emotions}
delta_CA = {e: acc_C_c[e] - acc_A_c[e] for e in emotions}
delta_DB = {e: acc_D_c[e] - acc_B_c[e] for e in emotions}

losers_B = sorted([(e, d) for e, d in delta_BA.items() if d <= -0.20], key=lambda x: x[1])
gainers_B = sorted([(e, d) for e, d in delta_BA.items() if d >= 0.10], key=lambda x: -x[1])
c_helps = sorted([(e, d) for e, d in delta_CA.items() if d > 0.05], key=lambda x: -x[1])
d_vs_b_top = sorted(delta_DB.items(), key=lambda x: abs(x[1]), reverse=True)[:5]

# Cross-quadrant breakdown for A vs B_neutral
quadrants = {'big_cut_acc_drop': [], 'big_cut_acc_up': [],
             'small_cut_steady': [], 'small_cut_big_acc_change': []}
for emo in emotions:
    rem, cos, nr = diag[emo]
    delta = delta_BA[emo]
    big_cut = rem > 50.0
    big_acc = abs(delta) > 0.10
    if big_cut and delta < -0.05:
        quadrants['big_cut_acc_drop'].append((emo, rem, delta))
    elif big_cut and delta > 0.05:
        quadrants['big_cut_acc_up'].append((emo, rem, delta))
    elif (not big_cut) and (not big_acc):
        quadrants['small_cut_steady'].append((emo, rem, delta))
    elif (not big_cut) and big_acc:
        quadrants['small_cut_big_acc_change'].append((emo, rem, delta))

L = []
L.append('# F3 - 4-Method Emotion Vector Extraction Comparison')
L.append('')
L.append(f'**Date**: 2026-04-29  |  **Model**: Pythia-6.9B (base)  |  **Layer**: {LAYER} (best 30-way classifier on Pythia, per F4)  |  **Seed**: {SEED}')
L.append('')
L.append(f'**Train/test split**: {n_train} train + {n_test} test per emotion, balanced, fixed seed. Vectors computed from train only - no leakage.')
L.append(f'**Neutral PCA**: 500 wikitext stories, top {n_neutral_pcs} PCs cover 50% variance at L{LAYER}.')
pcs_vals = list(per_class_pcs.values())
L.append(f'**Per-class PCA (Method C)**: median k = {int(np.median(pcs_vals))}, range = [{min(pcs_vals)}, {max(pcs_vals)}].')
L.append('')
L.append('## Insight summary')
L.append('')
L.append(f'- **Aggregate 30-way accuracy (raw dot product, primary metric)**: A = {agg_A*100:.1f}%, B_neutral = {agg_B*100:.1f}%, C = {agg_C*100:.1f}%, D = {agg_D*100:.1f}% (held-out 20x30 = 600 stories). A and C collapse to ~chance because raw test activations are dominated by the global/neutral residual direction. Headline B-vs-A gap = {(agg_B-agg_A)*100:+.1f}pp.')
L.append(f'- **Aggregate accuracy under centered-test classification (apples-to-apples vs F4 layer_scan)**: A = {agg_A_c*100:.1f}%, B_neutral = {agg_B_c*100:.1f}%, C = {agg_C_c*100:.1f}%, D = {agg_D_c*100:.1f}%. B_neutral still wins; gap shrinks to {(agg_B_c-agg_A_c)*100:+.1f}pp. C delta vs A = {(agg_C_c-agg_A_c)*100:+.1f}pp; D delta vs B = {(agg_D_c-agg_B_c)*100:+.1f}pp.')
if losers_B:
    s = ', '.join(f'{e} ({d*100:+.0f}pp)' for e, d in losers_B)
    L.append(f'- **Emotions losing >20pp under B_neutral vs A**: {s}.')
else:
    L.append('- **No emotions lose >20pp under B_neutral vs A.**')
if gainers_B:
    s = ', '.join(f'{e} ({d*100:+.0f}pp)' for e, d in gainers_B[:6])
    L.append(f'- **Top gainers under B_neutral vs A (>=+10pp)**: {s}.')
else:
    L.append('- **No emotions gain >=10pp under B_neutral vs A.**')
if c_helps:
    s = ', '.join(f'{e} ({d*100:+.0f}pp)' for e, d in c_helps[:6])
    L.append(f'- **Method C vs A**: helps {len(c_helps)}/30 emotions by >5pp (top: {s}). Aggregate delta(C-A) = {(agg_C-agg_A)*100:+.1f}pp.')
else:
    L.append(f'- **Method C vs A**: no emotion gains >5pp from per-class PCA denoising. Aggregate delta(C-A) = {(agg_C-agg_A)*100:+.1f}pp - within-class denoising provides no signal.')
big_d_vs_b = [(e, d) for e, d in d_vs_b_top if abs(d) > 0.05]
if big_d_vs_b:
    s = ', '.join(f'{e} ({d*100:+.0f}pp)' for e, d in big_d_vs_b)
    L.append(f'- **D vs B_neutral**: |delta| > 5pp on {len(big_d_vs_b)} emotion(s) ({s}). Aggregate delta(D-B) = {(agg_D-agg_B)*100:+.1f}pp.')
else:
    L.append(f'- **D vs B_neutral**: matches B_neutral within +/-5pp on all 30 emotions (aggregate delta = {(agg_D-agg_B)*100:+.1f}pp). Stacking C on top of B_neutral adds nothing.')

L.append('')
L.append('## Cross-quadrant analysis (A vs B_neutral; removed_pct threshold = 50%)')
L.append('')
def q_str(items):
    if not items: return 'none'
    return ', '.join(f'{e} (cut={r:.0f}%, dAcc={d*100:+.0f}pp)' for e, r, d in items[:8])
L.append(f'- **Big cut (>50%) + accuracy DROP** (real signal removed): {q_str(quadrants["big_cut_acc_drop"])}')
L.append(f'- **Big cut (>50%) + accuracy UP** (between-class noise removed): {q_str(quadrants["big_cut_acc_up"])}')
L.append(f'- **Small cut + accuracy steady** (B_neutral barely touched it): {q_str(quadrants["small_cut_steady"])}')
L.append(f'- **Small cut + big accuracy change** (anomaly): {q_str(quadrants["small_cut_big_acc_change"])}')
L.append('')
L.append('## Per-class diagnostic table (primary metric: raw dot product `test_act @ V`)')
L.append('')
L.append('| emotion | acc_A | acc_B_neutral | acc_C | acc_D | removed_pct (A->B) | cos(v_A, v_B) | norm_ratio (||v_B||/||v_A||) |')
L.append('|---|---|---|---|---|---|---|---|')
for emo in emotions:
    a = acc_A[emo]; b = acc_B[emo]; c = acc_C[emo]; d = acc_D[emo]
    rem, cos, nr = diag[emo]
    L.append(f'| {emo} | {a:.2f} | {b:.2f} | {c:.2f} | {d:.2f} | {rem:.1f} | {cos:.4f} | {nr:.4f} |')
L.append(f'| **AGGREGATE** | **{agg_A:.3f}** | **{agg_B:.3f}** | **{agg_C:.3f}** | **{agg_D:.3f}** | - | - | - |')
L.append('')
L.append('## Secondary table: centered test (`(test_act - global_mean) @ V`)')
L.append('')
L.append('Why: under raw dot product, A and C still carry the global-mean component on the test side and degenerate (tie-breaks driven by `test @ global_mean`). Centering the test activation - the standard projection metric used by `layer_scan.py` - is the apples-to-apples view that connects to the F4 "L14 = 34.6%" 30-way headline.')
L.append('')
L.append('| emotion | acc_A | acc_B_neutral | acc_C | acc_D |')
L.append('|---|---|---|---|---|')
for emo in emotions:
    L.append(f'| {emo} | {acc_A_c[emo]:.2f} | {acc_B_c[emo]:.2f} | {acc_C_c[emo]:.2f} | {acc_D_c[emo]:.2f} |')
L.append(f'| **AGGREGATE** | **{agg_A_c:.3f}** | **{agg_B_c:.3f}** | **{agg_C_c:.3f}** | **{agg_D_c:.3f}** |')
L.append('')
L.append('## Methodology')
L.append('')
L.append('- **Activations**: cached residual-stream means (token positions averaged from token 50 onward) per `extract_emotions.py`. 120 stories per emotion at L14 (residual post). Neutral cache: 500 wikitext-103 stories at L14.')
L.append(f'- **Split**: per-emotion shuffled with `np.random.RandomState(seed={SEED})`; first {N_TEST} test, rest train. Same split for all 4 methods.')
L.append('- **Method A**: `V_e = mean(train_acts[e]) - mean_e( mean(train_acts[e]) )`.')
L.append(f'- **Method B_neutral**: PCA on full neutral cache (500 stories) at L{LAYER}; basis of top-{n_neutral_pcs} eigenvectors covering 50% variance; `V_B = V_A - basis (basis^T V_A)`.')
L.append('- **Method C**: per emotion, PCA on train activations (centered), remove top PCs covering 50% within-class variance from each centered story, re-add per-class mean, average -> subtract global mean.')
L.append('- **Method D**: `V_D = V_C - neutral_basis (neutral_basis^T V_C)`.')
L.append('- **Classification**: per test story, predicted emotion = `argmax_e (test_activation @ V_e)`.')
L.append('')

OUT.write_text('\n'.join(L), encoding='utf-8')
print(f'Wrote {OUT}')
