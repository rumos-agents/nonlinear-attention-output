"""Extra paired comparisons (by seed) on the main runs' test loss, beyond the vs-base/vs-ffn_big table.

Also reports how many main-table comparisons survive Holm-Bonferroni across both datasets.
"""
import csv
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

rows = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "results/summary.csv")))
L = defaultdict(dict)
for r in rows:
    L[(r["data"], r["variant"])][int(r["seed"])] = float(r["test_loss"])

PAIRS = [("gate", "mlp_res"), ("mlp", "lin2"), ("mlp_res", "base"), ("gate", "ffn_big"),
         ("mlp_res", "ffn_big"), ("mlp", "ffn_big"), ("lin2", "ffn_big"), ("ffn_big", "base"),
         ("gate", "base"), ("mlp", "base"), ("lin2", "base")]
out = []
for d in ["enwik8", "web"]:
    for a, b in PAIRS:
        s = sorted(set(L[(d, a)]) & set(L[(d, b)]))
        diff = np.array([L[(d, a)][k] - L[(d, b)][k] for k in s])
        t = stats.ttest_1samp(diff, 0.0)
        w = stats.wilcoxon(diff).pvalue if len(diff) >= 5 else float("nan")
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        ci = stats.t.ppf(0.975, len(diff) - 1) * se
        out.append((d, a, b, len(diff), diff.mean(), ci, t.pvalue, w, (diff < 0).sum()))

# Holm-Bonferroni over every comparison listed.
ps = sorted(range(len(out)), key=lambda i: out[i][6])
m = len(out)
holm = [None] * m
running = 0.0
for rank, i in enumerate(ps):
    running = max(running, min(1.0, (m - rank) * out[i][6]))
    holm[i] = running

print("| data | A | B | n | mean Δloss (A−B), 95% CI | t-test p | Holm p | Wilcoxon p | seeds A<B |")
print("|---|---|---|---|---|---|---|---|---|")
for i, (d, a, b, n, mu, ci, p, w, wins) in enumerate(out):
    print(f"| {d} | {a} | {b} | {n} | {mu:+.4f} ± {ci:.4f} | {p:.2g} | {holm[i]:.2g} | {w:.2g} | {wins}/{n} |")
