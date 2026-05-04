# Neutral text corpus for the F2 / F3 ablation

The blog's F3 ablation builds a neutral PCA basis from 500 wikitext-103
snippets. **The full 500-snippet corpus is not shipped in this repo** — it
trips on the dataset's CC-BY-SA terms (which require attribution + carrying
the SA license forward) and is also too bulky to drop into a code repo.

What you'll find here:

- **`data/stories/neutral_texts.json`** — the 115-snippet pilot subset that
  was actually used during early-iteration phase 1. Kept for fast smoke
  tests.

To regenerate the full 500-snippet `_neutral.npy` activations (needed by
`scripts/f3_method_comparison.py`):

```python
from datasets import load_dataset
ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
# Filter to single paragraphs ~80-200 words, no headers ('= Title =' lines)
import json, re
out = []
for row in ds:
    t = row["text"].strip()
    if not t or t.startswith("=") or len(t.split()) < 80 or len(t.split()) > 200:
        continue
    out.append({"source": "wikitext-103-raw-v1/test", "text": t})
    if len(out) == 500:
        break
json.dump(out, open("./data/stories/neutral_500.json", "w"), indent=2)
```

Then point `f3_method_comparison.py` at the activations cache produced by
running the model over those 500 snippets (cf. the
`extract_emotions.py`-style loop in the blog `§1 Setup`).

License of the resulting subset: **CC-BY-SA-3.0** (inherits from
wikitext-103). Don't redistribute the cached `_neutral.npy` without
attribution + same license.
