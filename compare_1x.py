"""1x web: matched-init arms (mlp_m, mlp_b) vs the round-1 arms, paired by seed on test loss (5 seeds).
Also prints the mlp_m LR sweep (val, seed 100) and its step-0 / final attention diagnostics."""
import glob
import json

import numpy as np
from scipy import stats

R = {}
for p in glob.glob("runs/web_*.json"):
    j = json.load(open(p))
    R.setdefault(j["variant"], {})[j["seed"]] = j

print("mlp_m LR sweep (val loss, seed 100):")
for p in sorted(glob.glob("sweep/sweep_web_mlp_[mb]_*.json")):
    j = json.load(open(p))
    print(f"  {j['variant']} lr {j['lr']:g}: {j['final_val_loss']:.4f}")

print("\n| variant | n | test loss | test ppl | lr |")
print("|---|---|---|---|---|")
for v in ["base", "ffn_big", "gate", "mlp_res", "mlp", "lin2", "mlp_m", "mlp_b"]:
    t = np.array([R[v][s]["final_test_loss"] for s in sorted(R[v])])
    print(f"| {v} | {len(t)} | {t.mean():.4f} ± {t.std(ddof=1):.4f} | {np.exp(t.mean()):.2f} "
          f"| {R[v][0]['lr']:g} |")

print("\n| A | B | mean Δ (A−B) nats, 95% CI | t-test p | seeds A<B |")
print("|---|---|---|---|---|")
for a, b in [(a, b) for a in ["mlp_m", "mlp_b"] for b in ["mlp", "base", "ffn_big", "gate", "mlp_res"]]:
    s = sorted(set(R[a]) & set(R[b]))
    d = np.array([R[a][k]["final_test_loss"] - R[b][k]["final_test_loss"] for k in s])
    ci = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    p = stats.ttest_1samp(d, 0.0).pvalue
    print(f"| {a} | {b} | {d.mean():+.4f} ± {ci:.4f} | {p:.2g} | {(d < 0).sum()}/{len(d)} |")

# Learning-curve gap vs base (val, mean over seeds) to see whether the early lag is gone.
def curve(v):
    acc = {}
    for s in R[v]:
        for row in open(f"runs/{R[v][s]['run']}.csv").read().splitlines()[1:]:
            f = row.split(",")
            acc.setdefault(int(f[0]), []).append(float(f[4]))
    return acc

hdr = open(f"runs/{R['base'][0]['run']}.csv").readline().strip()
print(f"\ncsv header: {hdr}")
cb, cm, cmm, cmb = curve("base"), curve("mlp"), curve("mlp_m"), curve("mlp_b")
print("step | mlp−base | mlp_m−base | mlp_b−base  (val loss, seed-mean)")
for st in [250, 500, 1000, 2000, 3000, 4000, 5000]:
    if st in cb and st in cm and st in cmm and st in cmb:
        b = np.mean(cb[st])
        print(f"{st:5d} | {np.mean(cm[st]) - b:+.4f} | {np.mean(cmm[st]) - b:+.4f} | {np.mean(cmb[st]) - b:+.4f}")

print("\nfinal diagnostics per layer, seed-mean (frac_off = share of GELU units in the off region)")
for v in ["mlp_m", "mlp_b"]:
    d = [R[v][s]["diag_final"] for s in R[v]]
    print(v, " ".join(f"L{i}:off={np.mean([x[f'L{i}_frac_off'] for x in d]):.2f},"
                       f"rel={np.mean([x[f'L{i}_attn_rel'] for x in d]):.2f}" for i in range(6)))
