# Sanitization Report

Drafted by the worker subagent on 2026-05-04. The audit subagent's report,
when it lands, supersedes this on any disagreement.

Source: `D:\_AI\new_home\emotion_probing\` (untouched — copy-only operations).
Destination: this repo.

## (a) Skipped files / directories

Everything below was deliberately **not** copied:

- `.claude/`, `.vscode/` — personal IDE config
- `codex_query_*.json`, `codex_response_*.json` — private audit logs
- `experiment_audit_*.md`, `worksheet_*.md` — private research notes
- `blog_v5_zh.md`, `blog_v5_zh_pre_iris.md`, `blog_v5_deploy/`,
  `blog_v5_styled/` — blog drafts and deploy bundle (the published version
  is linked from README; we don't ship the source)
- `emotion_probing_phase1.pt` — 577 KB raw activation checkpoint;
  trivially reproducible by running phase1
- `apathy_train.json`, `calm_v2.json`, `01.json`, `surprise_train.json` —
  early-iteration JSONs of unclear provenance
- `figures_apathy/`, `figures_surprise/`, `figures_3format/`,
  `figures_L20/`, `figures_L21/`, `figures_L22/`, `figures_phase2_revised/`,
  `f4_sensory_action/` — half-finished branches and superseded figure
  bundles. The 5 figures actually used in the blog were copied from
  `blog_v5_deploy/figures/`.
- `early-iteration/` — entire directory **except** `data/stories/*.json`,
  which was copied wholesale (3600 stories across 30 emotions plus
  `_all_stories.json` and `neutral_texts.json`)
- `steering_results/` — generation logs, may include user-identifiable
  prompts; not safe to ship without manual review
- `f4_*.py` scripts (`f4_sensory_action_extract.py`,
  `_analysis.py`, `_figs2.py`, `f4_clean_figure.py`) — F4 results were
  re-bucketed into the "Suggestive" bucket in the blog and the figures
  weren't selected; scripts skipped to keep the repo focused on the 10
  scripts that produce shipped figures
- `run_local.py`, `run_swap_experiment.py` — local-machine orchestration
  glue, not part of the headline reproduction path
- `*.pt`, `*.pth`, `*.bin`, large `*.npy` — model weights and dense
  activation caches

## (b) String replacements

Grep-replacement table for the 10 shipped scripts:

| Pattern (old) | Replacement | Files touched |
|---|---|---|
| `D:/_AI/new_home/emotion_probing/01.json` | `${EMOTION_PROBE_DATA_DIR}/stories/<emotion>.json`, loader rewritten to read per-emotion JSONs | `phase1_emotion_vectors.py` |
| `D:/_AI/new_home/emotion_probing/emotion_probing_phase1.pt` | `${EMOTION_PROBE_PHASE1_CKPT}` (default `${EMOTION_PROBE_DATA_DIR}/emotion_probing_phase1.pt`) | `phase1_emotion_vectors.py`, `phase2_validation.py`, `phase3_steering.py` |
| `D:/_AI/new_home/emotion_probing/figures/...png` | `${EMOTION_PROBE_FIG_DIR}/...png` (default `./figures`) | `phase2_validation.py` |
| `D:/_AI/new_home/emotion_probing/figures_steering/` | `${EMOTION_PROBE_OUT_DIR}/figures_steering/` (default `./results/figures_steering`) | `phase3_steering.py` |
| `D:\_AI\new_home\emotion_probing\figures_phase2_revised` (raw string) | `${EMOTION_PROBE_F2_DIR}` (default `${EMOTION_PROBE_DATA_DIR}/phase2_revised`) | `plot_f2_pca_l21.py`, `plot_top3_scan.py` |
| `/data/LSY/emotion_probing` | `${EMOTION_PROBE_DATA_DIR}` (default `./data`) | `f3_method_comparison.py`, `phase2_dialogue_test_L21.py` |
| `/data/LSY/hf_cache`, `/data/LSY/torch_cache`, `/data/LSY/tmp`, `/data/LSY/models` | removed (`os.environ.setdefault` block deleted; users set HF_HOME etc themselves) | `f3_method_comparison.py`, `phase2_dialogue_test_L21.py` |
| `cuda:1` (hard-coded device) | `cuda` (auto-detect) or `${EMOTION_PROBE_DEVICE}` | `f3_method_comparison.py`, `phase2_dialogue_test_L21.py` |
| `"Lux said to Iris,"` (in neutral steering prompts) | `"Two coworkers met in the hallway and one of them said,"` | `phase3_steering.py` |
| `"afraid"` emotion key | `"anxious"` (matches the 30 ships emotion names) | `phase1_emotion_vectors.py`, `phase2_validation.py` |

Also added per-script env-var docstrings, made the confusion-matrix / score-
matrix in `phase2_validation.py` size to `len(EMOTIONS)` instead of hard-
coded 6.

The `phase2_dialogue_test_L21.py` file was renamed from the
`early-iteration/scripts/phase2_dialogue_test.py` source; layer constant
changed from 14 → 21 to match the L21 designation in Iris's spec
(see QUESTIONS below).

## (c) Reviewer questions

Things the worker isn't 100% sure about — flagged for the audit pass:

**QUESTION 1 — phase2_dialogue_test_L21.py layer choice.** The original
script used `LAYER = 14`. Iris's spec named the file
`phase2_dialogue_test_L21.py`. The worker set `LAYER = 21` (overridable via
`EMOTION_PROBE_LAYER`) on the assumption the L21 in the filename refers to
the layer being probed (matches the `figures/dialogue_3format.png` layout,
which is an L21 plot per the blog). Confirm 21 is the intended default; if
14 is correct, swap the constant or rename the file.

**QUESTION 2 — phase1 6 emotion list.** The original used
`["happy", "sad", "afraid", "calm", "desperate", "angry"]` but `afraid.json`
isn't in the 30-emotion shipped corpus (Pythia run used `anxious`,
`nervous`, `panicked` instead). Worker swapped `afraid → anxious` to keep
the demo runnable. If you'd rather keep `afraid` for fidelity to the
original blog phase1, ship a hand-written `afraid.json` or change the
loader behaviour.

**QUESTION 3 — neutral corpus.** Iris's spec asked for a
`data/neutral_500.txt` placeholder pointing at wikitext-103. The worker
shipped:
- `data/stories/neutral_texts.json` (115 entries, 53 KB) — kept because it
  was already in the early-iteration corpus and is small
- `data/NEUTRAL_500.md` — placeholder + regen instructions
Confirm both should ship, or whether you want only the placeholder.

**QUESTION 4 — character "Iris" in story corpus.** A handful of generated
stories happen to use "Iris" as a character name (it's a common female /
flower name). Six standalone occurrences across `gloomy.json`, `hopeful.json`,
`jealous.json`, and `_all_stories.json`. None are PII — they're Claude /
Gemini auto-generation choices. Flagged in case Iris wants them rewritten
out of an abundance of caution (the worker's call: leave them — a stranger
seeing "Iris" in a generated story has no way to connect it to the
maintainer; deleting would be theatre).

**QUESTION 5 — dependency pins.** `requirements.txt` is loose (`torch>=2.0`
etc) per spec. `transformer-lens` 2.x signatures have changed across
patch releases; if reproducibility matters more than ease-of-install, pin
to whatever version the blog actually ran on (worker doesn't know that
version offhand).

## (d) Final-grep verification (PASS)

Run from inside `D:\_PROJECTS\emotion-probing-pythia\` after sanitisation:

| Pattern | Files matched outside `data/stories/` | Status |
|---|---|---|
| `LSY` | 0 | PASS |
| `10\.95\.66` | 0 | PASS |
| `sk-ant-` | 0 | PASS |
| `sk-4e2a` | 0 | PASS |
| `D:\\_AI\\` (raw backslash form) | 0 | PASS |
| `D:/_AI/` (forward slash form) | 0 | PASS |
| `/data/LSY/` | 0 | PASS |
| `\\bIris\\b` (case-sensitive, word-boundary) in scripts | 0 | PASS |
| `\\bLux\\b` (case-sensitive, word-boundary) in scripts | 0 | PASS |
| `\\bFuchsia\\b` (case-sensitive, word-boundary) in scripts | 0 | PASS |
| same three patterns in `data/stories/` | 6 occurrences (Iris-as-character) | INFO (see QUESTION 4) |

Backup note: the source directory `D:\_AI\new_home\emotion_probing\` was
**only read from** — no moves, deletes, or in-place edits. Original
artefacts intact.
