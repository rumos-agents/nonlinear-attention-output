"""Paired-by-seed comparison of one round-2 tier (test loss), plus the same gaps at 1x for context.

usage: compare_tier.py runs4x webxl   (or runs16x webxl)
"""
import glob
import json
import sys

import numpy as np
from scipy import stats

d_dir, data = sys.argv[1], sys.argv[2]
V = ["base", "ffn_big", "gate", "mlp_res", "mlp", "mlp_b"]


def load(pattern):
    R = {}
    for p in glob.glob(pattern):
        j = json.load(open(p))
        prev = R.setdefault(j["variant"], {}).get(j["seed"])
        assert prev is None, f"two runs for {j['variant']} seed {j['seed']}: {prev['run']}, {j['run']}"
        R[j["variant"]][j["seed"]] = j
    return R


R = load(f"{d_dir}/*_{data}_*.json")
R1 = load("runs/web_*.json")

print(f"| variant | n | test loss (mean ± sd) | test ppl | ms/step |")
print("|---|---|---|---|---|")
for v in V:
    if v not in R:
        continue
    t = np.array([R[v][s]["final_test_loss"] for s in sorted(R[v])])
    ms = np.mean([R[v][s]["ms_per_step"] for s in R[v]])
    print(f"| {v} | {len(t)} | {t.mean():.4f} ± {t.std(ddof=1):.4f} | {np.exp(t.mean()):.2f} | {ms:.0f} |")


def paired(R, a, b, seeds=None):
    s = sorted(set(R.get(a, {})) & set(R.get(b, {})))
    if seeds is not None:
        s = [k for k in s if k in seeds]
    d = np.array([R[a][k]["final_test_loss"] - R[b][k]["final_test_loss"] for k in s])
    if len(d) < 2:
        return None
    ci = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), ci, stats.ttest_1samp(d, 0.0).pvalue, int((d < 0).sum()), len(d)


PAIRS = [(v, "base") for v in V[1:]] + [(v, "ffn_big") for v in ["gate", "mlp_res", "mlp", "mlp_b"]] + \
        [("gate", "mlp_res"), ("mlp_b", "mlp")]
rows = []
for a, b in PAIRS:
    r = paired(R, a, b)
    if r:
        rows.append((a, b, *r))
# Holm over all comparisons in this tier.
m = len(rows)
order = sorted(range(m), key=lambda i: rows[i][4])
holm, run = [0.0] * m, 0.0
for rank, i in enumerate(order):
    run = max(run, min(1.0, (m - rank) * rows[i][4]))
    holm[i] = run
print(f"\n| A | B | Δ (A−B) nats, 95% CI | p | Holm p | seeds A<B | same gap at 1x (seeds 0-2) | 1x (5 seeds) |")
print("|---|---|---|---|---|---|---|---|")
for i, (a, b, mu, ci, p, w, n) in enumerate(rows):
    r1 = paired(R1, a, b, seeds={0, 1, 2})
    r5 = paired(R1, a, b)
    print(f"| {a} | {b} | {mu:+.4f} ± {ci:.4f} | {p:.2g} | {holm[i]:.2g} | {w}/{n} | "
          f"{r1[0]:+.4f} | {r5[0]:+.4f} (p {r5[2]:.2g}) |")

print("\nfinal diagnostics, seed-mean (frac_off = GELU units in off region; attn_rel = |attn out|/|resid|)")
for v in ["mlp", "mlp_b", "mlp_res", "gate"]:
    if v not in R:
        continue
    ds = [R[v][s].get("diag_final") or {} for s in R[v]]
    keys = sorted({k for d in ds for k in d})
    for stat in ["frac_off", "attn_rel"]:
        vals = [np.mean([d[f"L{i}_{stat}"] for d in ds if f"L{i}_{stat}" in d]) for i in range(6)
                if any(f"L{i}_{stat}" in d for d in ds)]
        if vals:
            print(f"{v:8s} {stat:9s} " + " ".join(f"{x:.2f}" for x in vals))
