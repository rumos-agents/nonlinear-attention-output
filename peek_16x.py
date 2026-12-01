"""Interim look at 16x while it runs: per-seed gaps vs base / ffn_big across tiers (1x, 4x, 16x)
for the seeds that have finished at 16x, plus the 16x val-curve gaps over training (seed-mean)."""
import glob
import json

import numpy as np

V = ["ffn_big", "gate", "mlp_res", "mlp", "mlp_b"]
TIERS = [("1x", "runs/web_*.json"), ("4x", "runs4x/*.json"), ("16x", "runs16x/*.json")]


def load(pattern):
    R = {}
    for p in glob.glob(pattern):
        j = json.load(open(p))
        prev = R.setdefault(j["variant"], {}).get(j["seed"])
        assert prev is None, f"two runs for {j['variant']} seed {j['seed']}: {prev['run']}, {j['run']}"
        R[j["variant"]][j["seed"]] = j
    return R


T = {t: load(p) for t, p in TIERS}
done16 = sorted(set.intersection(*[set(T["16x"].get(v, {})) for v in ["base"] + V]))
print("seeds finished at 16x for all variants:", done16)
for ref in ["base", "ffn_big"]:
    print(f"\nΔ test loss vs {ref} (nats), seeds {done16}; per-seed values in brackets")
    print("| variant | 1x | 4x | 16x |")
    print("|---|---|---|---|")
    for v in V:
        if v == ref:
            continue
        cells = []
        for t, _ in TIERS:
            R = T[t]
            d = [R[v][s]["final_test_loss"] - R[ref][s]["final_test_loss"] for s in done16
                 if s in R.get(v, {}) and s in R.get(ref, {})]
            cells.append(f"{np.mean(d):+.4f}" if d else "–")
        print(f"| {v} | " + " | ".join(cells) + " |")

print("\nabsolute test loss / ppl at 16x (seed-mean over finished seeds):")
for v in ["base"] + V:
    t = [T["16x"][v][s]["final_test_loss"] for s in done16]
    print(f"  {v:8s} {np.mean(t):.4f}  ppl {np.exp(np.mean(t)):.2f}")


def curve(path):
    out = {}
    for row in open(path).read().splitlines()[1:]:
        f = row.split(",")
        if f[4]:
            out[int(f[0])] = float(f[4])
    return out


print("\n16x val-loss gap vs base over training (seed-mean of finished seeds):")
steps = [5000, 10000, 20000, 40000, 60000, 80000]
print("step  | " + " | ".join(f"{v:>8s}" for v in V))
C = {v: [curve(f"runs16x/{T['16x'][v][s]['run']}.csv") for s in done16] for v in ["base"] + V}
for st in steps:
    b = np.mean([c[st] for c in C["base"] if st in c] or [np.nan])
    print(f"{st:5d} | " + " | ".join(f"{np.mean([c[st] for c in C[v] if st in c] or [np.nan]) - b:+8.4f}"
                                     for v in V))
