# Methods

Self-contained reference for the four emotion-vector extraction methods used
across phases 1-3 and the F3 ablation, plus the activation-steering scaling
formula. Notation matches the blog (Section 1 — Setup, plus appendix). The
HTML write-up at https://writing.epoch0.org/01-pythia-postmortem is the
primary source; this is the math sheet.

## Setup

For an emotion class `e` we have `N` short stories `{x_e^i}`. We run the base
model and cache the residual stream after block `L`:

```
h_e^i = MeanPool(  resid_post[L]( x_e^i ) [skip:] , axis=token )    in R^d
```

`skip` is the number of leading tokens dropped before averaging (default 50;
shorter texts fall back to keeping everything past token `min(skip, n-10)`).

Aggregate per-class:

```
mu_e        = (1/N) sum_i h_e^i
mu_global   = (1/E) sum_e mu_e          # E = number of emotion classes
```

A separate neutral corpus (wikitext-103 paragraphs) gives `{n^j}`, treated the
same way, producing centred matrix `N_c = N - mean(N)` and its top-k principal
components `B = [b_1, ..., b_k]` chosen so that the cumulative eigenvalue
ratio first crosses 0.5 (50% of variance).

## Method A — class mean minus grand mean

```
v_A^e = mu_e  -  mu_global
```

The base "difference of means" probe. Cheap. Carries whatever residual
direction is correlated with *being a story at all* (fluency, narrative
register), which dominates raw dot-product comparisons.

## Method B_neutral — A with neutral PCs projected out

```
v_B^e = v_A^e  -  B (B^T v_A^e)
```

Subtract the projection of `v_A^e` onto the top-k neutral PCs. Removes the
"any English narrative" direction. This is the version used for every
classification headline in the blog.

## Method C — per-emotion within-class denoising

For each emotion `e`, take the train-side activations `H_e = [h_e^1, ...,
h_e^N]`, centre them, and compute their own top-k_e PCs `B_e` (50% within-
class variance):

```
H_e_centred       = H_e - mu_e
H_e_residual      = H_e_centred - B_e (B_e^T H_e_centred)
mu_e_denoised     = mean( H_e_residual + mu_e )
v_C^e             = mu_e_denoised - mu_global
```

The intent is to strip per-class noise. Empirically (F3 table) it doesn't help
once you've already removed neutral noise.

## Method D — C followed by B_neutral projection

```
v_D^e = v_C^e - B (B^T v_C^e)
```

Stack-the-tricks variant. Tracks `B_neutral` within +/-5pp on every class —
i.e. C buys nothing on top of neutral subtraction.

## Classification metric

```
score_e(x) = h_x  .  v_e            # raw dot product (primary)
pred(x)    = argmax_e  score_e(x)
```

For apples-to-apples comparison with `layer_scan.py`-style numbers (centred
test activation), use:

```
score_e_centred(x) = (h_x - mu_global) . v_e
```

The centred metric is what shrinks A/B from "A collapses, B wins by 30pp" to
"both work, B wins by ~7pp". The blog reports both — the spec metric (raw)
is the headline; the centred metric is the sanity check.

## Activation steering (Phase 3)

Inject a unit-normalised emotion direction at hook `blocks.{L}.hook_resid_post`
during generation:

```
v_unit = v_e / || v_e ||
delta  = alpha * || resid_at_L || * v_unit         # scaling-invariant alpha
resid'[:, t, :] = resid[:, t, :] + delta           # all positions
```

Without the `||resid||` factor (set `normalize=False` in `phase3_steering.py`),
`alpha` becomes layer-magnitude-dependent and useful values shift across
layers. With it, an `alpha` in roughly `[0.5, 8]` covers gentle nudge to
overt intrusion across all layers.

In the shipped `phase3_steering.py` the `normalize` flag selects between
`v_unit` (`True`) and the raw vector (`False`). The blog's reported sweep
uses `normalize=True`.

## Layer choice

Throughout: `L = 14` for Pythia-6.9B 30-way classification (best aggregate
top-1), `L = 21` for the F2 PCA visualisation (sharpest valence/arousal
separation), `L = 16` for the early phase-1 demo on Pythia-1.4B (2/3 depth
heuristic). See blog F2 for the full layer scan.
