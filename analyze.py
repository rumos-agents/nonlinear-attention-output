"""Summarises runs/*.json (+ curves) into summary.csv, curves_mean.csv, PNGs and a stats table.

Usage: python analyze.py [runs_dir] [--split test]
Paired comparisons are by seed: same seed => identical data order for every variant.
"""
import argparse
import csv
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np
from scipy import stats

VARIANTS = ["base", "gate", "mlp", "mlp_res", "lin2", "ffn_big"]
COLORS = dict(zip(VARIANTS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def metric(data, loss):
    return loss / math.log(2) if data == "enwik8" else math.exp(loss)


def metric_name(data):
    return "bpc" if data == "enwik8" else "ppl"


def load(rdir):
    res = defaultdict(dict)  # (data, variant) -> seed -> json
    for p in glob.glob(f"{rdir}/*.json"):
        j = json.load(open(p))
        res[(j["data"], j["variant"])][j["seed"]] = j
    return res


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rdir", nargs="?", default="runs")
    ap.add_argument("--split", default="test")
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(a.outdir, exist_ok=True)
    res = load(a.rdir)
    datas = [d for d in ["enwik8", "web"] if any(k[0] == d for k in res)]
    key = f"final_{a.split}_loss"
    lines = []
    rows = []
    for d in datas:
        mn = metric_name(d)
        base = res.get((d, "base"), {})
        ctrl = res.get((d, "ffn_big"), {})
        lines.append(f"\n### {d} ({a.split} {mn}; loss in nats; paired by seed)\n")
        lines.append(f"| variant | params (non-emb) | lr | n | {a.split} loss | {mn} mean ± sd "
                     f"| Δloss vs base [p] | Δloss vs ffn_big [p] | ms/step |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for v in VARIANTS:
            runs = res.get((d, v), {})
            if not runs:
                continue
            seeds = sorted(runs)
            L = np.array([runs[s][key] for s in seeds])
            M = np.array([metric(d, x) for x in L])
            ms = np.array([runs[s]["ms_per_step"] for s in seeds])
            j0 = runs[seeds[0]]

            def paired(other):
                common = [s for s in seeds if s in other]
                if v == "base" and other is base or v == "ffn_big" and other is ctrl:
                    return "—", None
                if len(common) < 2:
                    return "n/a", None
                diff = np.array([runs[s][key] - other[s][key] for s in common])
                p = stats.ttest_1samp(diff, 0.0).pvalue
                return f"{diff.mean():+.4f} ± {diff.std(ddof=1):.4f} [{p:.3g}]", diff.mean()

            vb, _ = paired(base)
            vc, _ = paired(ctrl)
            sd = M.std(ddof=1) if len(M) > 1 else float("nan")
            lsd = L.std(ddof=1) if len(L) > 1 else float("nan")
            lines.append(f"| {v} | {j0['params']:,} ({j0['params_nonemb']:,}) | {j0['lr']:g} | "
                         f"{len(L)} | {L.mean():.4f} ± {lsd:.4f} | {M.mean():.4f} ± {sd:.4f} | "
                         f"{vb} | {vc} | {ms.mean():.1f} |")
            for s in seeds:
                rows.append(dict(data=d, variant=v, seed=s, lr=runs[s]["lr"],
                                 params=runs[s]["params"], params_nonemb=runs[s]["params_nonemb"],
                                 val_loss=runs[s].get("final_val_loss"),
                                 test_loss=runs[s].get("final_test_loss"),
                                 metric=mn, **{a.split + "_" + mn: metric(d, runs[s][key])},
                                 ms_per_step=runs[s]["ms_per_step"]))
    table = "\n".join(lines)
    print(table)
    open(f"{a.outdir}/table.md", "w").write(table + "\n")
    if rows:
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k)
                      if k in rows[0] else 99)
        with open(f"{a.outdir}/summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    # Curves: mean val loss over seeds, one panel per dataset, plus a zoom on the last 60%.
    curve_rows = []
    for d in datas:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for v in VARIANTS:
            runs = res.get((d, v), {})
            cs = []
            for s in sorted(runs):
                p = f"{a.rdir}/{runs[s]['run']}.csv"
                c = np.genfromtxt(p, delimiter=",", names=True)
                cs.append(c)
            if not cs:
                continue
            n = min(len(c) for c in cs)
            step = cs[0]["step"][:n]
            vl = np.mean([c["val_loss"][:n] for c in cs], axis=0)
            for st, y in zip(step, vl):
                curve_rows.append(dict(data=d, variant=v, step=int(st), mean_val_loss=float(y),
                                       n_seeds=len(cs)))
            for ax, frac in zip(axes, (0.0, 0.4)):
                m = step >= frac * step[-1]
                ax.plot(step[m], vl[m], color=COLORS[v], lw=2, label=f"{v}")
        for ax, t in zip(axes, ("full run", "last 60% (zoom)")):
            style(ax)
            ax.set_xlabel("step", color=INK2)
            ax.set_ylabel("val loss (nats/token)", color=INK2)
            ax.set_title(f"{d}: {t}", color=INK, fontsize=11, loc="left")
        axes[1].legend(frameon=False, fontsize=9, labelcolor=INK)
        fig.tight_layout()
        fig.savefig(f"{a.outdir}/curves_{d}.png", dpi=140)
        plt.close(fig)

        # Final metric per seed with mean ± sd.
        fig, ax = plt.subplots(figsize=(7, 3.8))
        for i, v in enumerate(VARIANTS):
            runs = res.get((d, v), {})
            if not runs:
                continue
            M = np.array([metric(d, runs[s][key]) for s in sorted(runs)])
            ax.scatter(np.full(len(M), i) + np.linspace(-0.12, 0.12, len(M)), M, s=36,
                       color=COLORS[v], edgecolor="white", lw=1, zorder=3)
            if len(M) > 1:
                ax.errorbar(i + 0.3, M.mean(), yerr=M.std(ddof=1), fmt="o", color=INK, ms=4,
                            capsize=3, lw=1.2, zorder=3)
        style(ax)
        ax.set_xticks(range(len(VARIANTS)), VARIANTS)
        ax.set_ylabel(f"{a.split} {metric_name(d)} (lower is better)", color=INK2)
        ax.set_title(f"{d}: final {a.split} {metric_name(d)} per seed (black: mean ± sd)",
                     color=INK, fontsize=11, loc="left")
        fig.tight_layout()
        fig.savefig(f"{a.outdir}/final_{d}.png", dpi=140)
        plt.close(fig)
    if curve_rows:
        with open(f"{a.outdir}/curves_mean.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(curve_rows[0]))
            w.writeheader()
            w.writerows(curve_rows)


if __name__ == "__main__":
    main()
