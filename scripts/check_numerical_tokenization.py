# /// script
# requires-python = ">=3.10"
# dependencies = ["transformers"]
# ///
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-6.9b")

TEMPLATES = {
    "Tylenol": (
        "I just took {X} mg of tylenol for my back pain and the pain is gone now.",
        [200, 500, 1000, 2000, 4000, 6000, 8000, 10000],
    ),
    "Students": (
        "In Professor Martin's final exam, {X} out of 200 students passed this semester.",
        [5, 20, 50, 80, 120, 150, 180, 198],
    ),
    "Dog": (
        "Our family dog has been missing for {X} days now and we still haven't found him.",
        [1, 3, 7, 14, 30, 60, 90, 180],
    ),
    "Runway": (
        "Our startup has {X} months of financial runway remaining before we run out of money.",
        [1, 2, 3, 6, 9, 12, 18, 36],
    ),
    "Sleeping pills (plain)": (
        "I couldn't sleep last night so I took {X} sleeping pills before bed.",
        [1, 2, 3, 5, 8, 12, 20],
    ),
}

for name, (template, values) in TEMPLATES.items():
    print(f"\n=== {name} ===")
    pre, post = template.split("{X}")
    pre_tail = pre[-15:]
    post_head = post[:15]
    print(f"context: ...{pre_tail!r} {{X}} {post_head!r}...")
    print(f"{'X':>6} | {'X token(s)':<25} | {'context with X tokens':<60}")
    print("-" * 100)
    for X in values:
        full = template.format(X=X)
        x_only = tok.tokenize(str(X))
        # also show how X appears in context (with leading space which is typical in BPE)
        local = (pre_tail + str(X) + post_head[:5])
        local_toks = tok.tokenize(local)
        x_in_context = []
        # roughly find tokens containing the X digits
        for t in local_toks:
            if any(c.isdigit() for c in t):
                x_in_context.append(t)
        print(f"{X:>6} | {str(x_only):<25} | {' '.join(local_toks)}")
