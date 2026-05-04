# emotion-probing-pythia

Replication notes for **Anthropic (2026), *Emotion Concepts in Language
Models*** on Pythia-6.9B-base. Pythia is a fully open, autoregressive LM
trained on the Pile — no instruction tuning, no RLHF — so this is the
"does the same thing happen on a base model?" version of the original
analysis (which targeted Anthropic's production assistants).

This repo is the **scratch work behind a single blog post**, not a polished
artifact. Every figure here corresponds to a numbered finding (F1-F13) in
the write-up; some replicate cleanly, some only suggest the original effect,
and a few reframe what the original paper claimed. Use it as you'd use a
research notebook: code that runs, raw stories that produced the numbers,
and pointers to where the interpretation is.

Full write-up (Chinese, with the figures in this repo embedded inline):
**https://writing.epoch0.org/01-pythia-postmortem**

## Findings overview

The blog organises 13 numbered findings into three buckets. Brief headlines:

**Robust (replicate cleanly)**

- **F1** — Per-emotion residual-stream means on 30 emotion classes give a
  linearly separable code at mid layers. Layer-14 30-way top-1 accuracy
  ~35% (chance 3.3%).
- **F2** — PCA of emotion vectors at L21 reveals a clean 2D
  valence × arousal layout consistent with Russell's circumplex.
- **F3** — `B_neutral` (subtract top neutral PCs from class-mean-minus-grand-
  mean) beats raw difference of means by ~7pp aggregate; per-class PCA
  denoising adds nothing on top.

**Suggestive (effect present, weaker than original or sample-size limited)**

- **F4** — Sensory/action emotion sub-direction is detectable but inconsistent
  across layers.
- **F5-F8** — Implicit emotion top-3 readability rises through mid-layers
  and plateaus L26-30. The "skip first 50 tokens" trick was probably
  measuring tail-bias, not implicit emotion (full-text mean does as well or
  better).
- **F9-F11** — Activation steering with `α · ||resid|| · v_unit` produces
  intelligible emotion-tinted continuations on a 410M model, but the
  emotion-fidelity ceiling is much lower than what the original paper showed
  on a tuned production model.

**Reframed (original claim doesn't survive on Pythia base)**

- **F12-F13** — "Numerical token window" probes (Tylenol mg, sleeping pills,
  etc.) only weakly track the underlying scalar on Pythia-base, and the
  three-way dialogue/plain/single-token format comparison shows the dialogue
  format inflates results in a way the blog walks back. Treat the original
  paper's numerical-cue claims as conditional on instruction tuning.

Bucket-by-bucket and figure-by-figure detail is in the blog. Don't read this
list as a result table — it's a table of contents into the post.

## Repo layout

```
emotion-probing-pythia/
├── README.md
├── LICENSE                       # MIT
├── requirements.txt
├── .env.example
├── .gitignore
├── SANITIZATION_REPORT.md        # what was stripped vs the private repo
├── data/
│   ├── stories/                  # 30 emotion × 120 stories + neutral pilot
│   │                             # (Claude-generated, no overt emotion words)
│   └── NEUTRAL_500.md            # how to regenerate the wikitext-103 corpus
├── scripts/
│   ├── phase0_setup.py           # smoke test: load pythia, hook a residual
│   ├── phase1_emotion_vectors.py # 6-way demo on pythia-1.4b — fits checkpoint
│   ├── phase2_validation.py      # hold-out + dose-response + PCA figure
│   ├── phase2_dialogue_test_L21.py  # F12 dialogue/plain probe at L21
│   ├── phase3_steering.py        # F9-F11 activation injection sweep
│   ├── f3_method_comparison.py   # 4-method ablation table on cached acts
│   ├── plot_f2_pca_l21.py        # rebuild the F2 PCA figure
│   ├── plot_top3_scan.py         # rebuild the F5 layer-scan figure
│   ├── count_implicit_tokens.py  # tokenization sanity (no model load)
│   └── check_numerical_tokenization.py  # ditto for F12 templates
├── figures/                      # 5 selected figures used in the blog
└── docs/
    └── METHODS.md                # math sheet for the 4 extraction methods
```

## How to reproduce

The blog ran on a lab box with 4× RTX 4090. The 6.9B experiments need a
single 24GB GPU plus tens of GB of disk for the HF cache; the 1.4B/410M
demo phases run on CPU in minutes.

1. **Environment**

   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   cp .env.example .env       # then fill in any overrides you need
   ```

2. **Data prep**

   The 30-emotion story corpus and the 115-snippet neutral pilot ship in
   `data/stories/`. To rebuild the full 500-snippet wikitext-103 neutral
   corpus that `f3_method_comparison.py` expects, follow
   `data/NEUTRAL_500.md`. To regenerate the stories themselves, set
   `ANTHROPIC_API_KEY` and adapt `phase0_setup.py` (the original generation
   loop lived in `early-iteration/scripts/emotion_stories_gen.py` in the
   private notebook — not shipped here).

3. **Phases 1-3 (small-model demo)**

   ```bash
   python scripts/phase1_emotion_vectors.py    # writes phase1.pt
   python scripts/phase2_validation.py         # writes confusion_matrix /
                                               # heatmap / emotion_pca /
                                               # dose_response into figures/
   python scripts/phase3_steering.py           # writes results/figures_steering/
   ```

4. **6.9B experiments (need cached activations)**

   `f3_method_comparison.py` and `phase2_dialogue_test_L21.py` need a
   pre-computed activation cache (one `.npy` per emotion + `_neutral.npy`,
   shape `(N, n_layers, d_model)`). Build it with a transformer-lens loop
   that mirrors the script's expectations, or read the
   `early-iteration/scripts/extract_emotions.py`-style code referenced in
   the blog.

5. **Figure rebuilds**

   `plot_f2_pca_l21.py` and `plot_top3_scan.py` read intermediate artifacts
   (`_layer_21.npy`, `_emotions.json`, `target_rank.csv`) produced by the
   audit run — they don't load the model themselves and finish in seconds.

## Limitations

Quoted from the blog's §7 — read the post for the full version:

> Pythia-6.9B-base is not the model the original paper studied. Several
> claims that look like clean wins on a tuned production assistant (numerical
> dose-response, sharp implicit emotion detection at low n) only weakly
> reproduce here. Treat that as evidence about *which findings are
> instruction-tuning artifacts* rather than evidence against the original
> paper. The 30-class clean separability and the 2D valence/arousal
> structure, on the other hand, are robust on the base model.

Other things to keep in mind: n=15 implicit-emotion scenarios (under-powered
for the per-emotion claims), a single seed for the train/test split in F3,
and the activation-steering sweep is qualitative — there's no scored
emotion-classification of the generated continuations.

## License & contact

MIT — see `LICENSE`.

Questions / corrections: open an issue or reach me at
[github.com/Fuchsia-L](https://github.com/Fuchsia-L).
