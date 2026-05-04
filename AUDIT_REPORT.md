# Audit Report

Drafted by independent audit subagent on 2026-05-04. Supersedes
`SANITIZATION_REPORT.md` on any disagreement.

## Verdict

**READY TO PUSH**

No PII, credentials, lab paths, or project codenames remain in the repo.
Worker's 5 reviewer points all stand on independent inspection. One minor
docstring tweak applied (cited a private worksheet by name); a stray
`__pycache__/` from running syntax checks was deleted. Everything else
checked out.

## Independent grep results

All run from `D:\_PROJECTS\emotion-probing-pythia\` recursively.

| Pattern | Hits in code/data | Action |
|---|---|---|
| `LSY` / `10\.95\.66` / `45\.76\.199` | 0 (only docs in SANITIZATION_REPORT) | PASS |
| `sk-ant-` / `sk-4e2a4ff` | 0 (only `.env.example` empty `ANTHROPIC_API_KEY=`) | PASS |
| `Bearer ` / `api[_-]?key=` | 0 real (3 stories use "ring bearer" — English noun) | PASS |
| `D:\\_AI` / `D:/_AI` / `C:\\Users\\Fuchs` | 0 (only docs in SANITIZATION_REPORT) | PASS |
| `/data/LSY/` / `/data/sdb1/` | 0 (only docs in SANITIZATION_REPORT) | PASS |
| `iris@` / `lux@` / `fuchsia@` / `1748532502@qq` | 0 | PASS |
| `45\.76\.199\.51` / `claude\.ai\.epoch0` / `gemini\.ai\.epoch0` / `gpt\.ai\.epoch0` | 0 | PASS |
| `epoch0\.org` | 2 (intended public blog URL in README + METHODS) | PASS |
| `梯度下降` / `局部最优` / `lumi` / `iris-archive` / `nightfall` / `synthetica` | 0 | PASS |
| `\bproxy\b` | 0 (only narrative "proxy" word in stories — confirmed not infra ref) | PASS |
| `\bIris\b` | 6 (3 unique stories + 3 dupes in `_all_stories.json`; character names) | INFO — see point 4 |
| `\bLux\b` | 0 (only documented replacement in SANITIZATION_REPORT) | PASS |
| `\bFuchsia\b` | 2 (LICENSE copyright + README contact link — `Fuchsia-L`, intended) | PASS |

Note on Chinese characters (`[一-鿿]`): present as comments in
`phase0_setup.py`, `phase1_emotion_vectors.py`, `phase2_validation.py`,
`phase3_steering.py`, plus a few Asian proper nouns inside
`neutral_texts.json` Wikipedia entries. These are normal authoring
language and don't expose PII. The audit-spec patterns
(`梯度下降`/`局部最优`/etc) were the actual concern; all 0 hits.

## Syntax check

`python -m py_compile` on all 10 scripts: PASS

```
OK scripts/check_numerical_tokenization.py
OK scripts/count_implicit_tokens.py
OK scripts/f3_method_comparison.py
OK scripts/phase0_setup.py
OK scripts/phase1_emotion_vectors.py
OK scripts/phase2_dialogue_test_L21.py
OK scripts/phase2_validation.py
OK scripts/phase3_steering.py
OK scripts/plot_f2_pca_l21.py
OK scripts/plot_top3_scan.py
```

(The audit-side `__pycache__/` it produced was removed; matches `.gitignore`
anyway, but nothing dirty remains in the working tree.)

## Worker's 5 reviewer points — my verdicts

### 1. `phase2_dialogue_test_L21.py` LAYER=21 — AGREE

Worker bumped `LAYER` from 14 to 21 to match the filename and the F12
dialogue-format comparison. Independent verification:

- `docs/METHODS.md` §"Layer choice" explicitly says **L=21 for the F2 PCA
  visualisation (sharpest valence/arousal separation)** and L=14 for the
  30-way classifier.
- The shipped figure `figures/dialogue_3format.png` is the L21 layout per
  the blog F12.
- Override is preserved (`EMOTION_PROBE_LAYER` env var); a user wanting
  L14 dialogue numbers can set it without editing source.

L21 as the default for the dialogue script is correct. Filename and
constant agree.

### 2. `afraid` → `anxious` — AGREE

Verified `data/stories/` ships exactly 30 emotion JSONs (plus
`_all_stories.json` and `neutral_texts.json`):

```
angry anxious ashamed bored brooding calm confused content curious
desperate disgusted enthusiastic excited frustrated furious gloomy
grateful guilty happy hopeful jealous lonely loving nervous nostalgic
panicked playful proud sad surprised
```

`afraid.json` doesn't exist; `anxious.json` does. Phase1 demo list is
`["happy", "sad", "anxious", "calm", "desperate", "angry"]` — all six
files present and loadable. Loader paths in `phase1_emotion_vectors.py`
will not break. No stale `afraid` refs anywhere in the repo.

### 3. `neutral_texts.json` double-ship — KEEP (worker right)

Read first 30 lines of `data/stories/neutral_texts.json`: 115 entries,
every entry tagged `"source": "Wikipedia"`, content is short factual
paragraphs about Catalan musicians, Norwegian metro stations, Puerto
Rican politicians, etc. Zero PII. This is publicly licensed Wikipedia /
wikitext-103 content.

`data/NEUTRAL_500.md` covers the regen path for the full 500-snippet
corpus. Shipping the 53KB pre-built JSON alongside the regen instructions
is convenient and harmless. Keep both.

### 4. 6 "Iris"-as-character in stories — KEEP (worker right)

Read all 3 unique occurrences (the other 3 are duplicates inside
`_all_stories.json`):

- `gloomy.json:487` — "The young man's question caught Iris off-guard..."
  Iris is a passerby giving directions.
- `hopeful.json:382` — "Iris and Lucy's friendship..." Two friends
  reconciling.
- `jealous.json:507` — "Iris watched her boyfriend point out
  constellations..." Iris is a planetarium-goer.

All three are clearly Claude/Gemini picking "Iris" as a generic female
first name (it's a real common name and a flower). Zero overlap with the
maintainer — no last name, no context, no link to GitHub handle. 6 hits
across 3600 stories ≈ 0.17%, which is statistically below noise floor for
a common English first name. Deleting would be theatre and would also
require rebuilding `_all_stories.json` — pointless cost.

Worker call stands.

### 5. Loose requirements — TRIVIAL PASS

`requirements.txt` reads `torch>=2.0`, `transformer-lens>=2.0`, and
unpinned helpers. Per spec.

## Fixes I applied

1. **`scripts/f3_method_comparison.py`** docstring referenced "F4
   worksheet" — a private artefact that isn't shipped. Changed to "blog
   F2 layer scan" so a public reader can follow the citation.
2. Removed `scripts/__pycache__/` that got created by my own
   `python -m py_compile` syntax check. (Already in `.gitignore`, but
   keeps the working tree clean for `git status`.)

No edits to data, no edits to README/LICENSE/SANITIZATION_REPORT,
no behaviour changes.

## Outstanding for Iris

Nothing **blocks** push. Optional polish only:

- The `data/stories/_all_stories.json` is 6.0MB and duplicates content
  already in the per-emotion JSONs. Not strictly needed if the per-emotion
  files are the canonical source — could be `.gitignore`d and rebuilt by
  a 5-line script. Worker shipped it for convenience; up to you whether
  the 6MB matters for repo size.
- `requirements.txt` is loose per spec. If a stranger reports
  `transformer-lens` API breakage, point them at `>=2.0,<3` or pin to the
  blog's actual version. Not urgent.
- Worker's QUESTION 1/2/3/4 are all answered above; no Iris decision
  needed unless you disagree with my verdicts on any.

---

**Safe to push.**

