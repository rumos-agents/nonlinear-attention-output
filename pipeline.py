"""End-to-end queue: LR sweep (val-selected, grid extended at edges) -> multi-seed main runs.

python pipeline.py --wait_pid N --steps '{"enwik8": 2700, "web": 5000}'
Resumable: runner.py skips any job whose result JSON exists, so re-launching continues.
"""
import argparse
import glob
import json
import math
import os
import subprocess
import sys
import time

VARIANTS = ["base", "gate", "mlp", "mlp_res", "lin2", "ffn_big"]
DATAS = ["enwik8", "web"]
PY = sys.executable


def sh(*args):
    print(">>", " ".join(args), time.strftime("%F %T"), flush=True)
    rc = subprocess.call(list(args))
    print(f"<< rc={rc}", flush=True)
    return rc


def sweep_results():
    r = {}
    for p in glob.glob("sweep/*.json"):
        j = json.load(open(p))
        v = j.get("final_val_loss", float("nan"))
        # A diverged run (NaN/inf) counts as worst, so it can never be selected.
        r.setdefault((j["data"], j["variant"]), {})[j["lr"]] = v if math.isfinite(v) else float("inf")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait_pid", type=int, default=0)
    ap.add_argument("--steps", default='{"enwik8": 2700, "web": 5000}')
    ap.add_argument("--seeds", default='{"enwik8": 10, "web": 5}')
    ap.add_argument("--max_extend", type=int, default=3)
    a = ap.parse_args()
    steps = json.loads(a.steps)
    print("PIPELINE START", time.strftime("%F %T"), flush=True)

    if a.wait_pid:
        while os.path.exists(f"/proc/{a.wait_pid}"):
            print(f"waiting for pid {a.wait_pid} {time.strftime('%F %T')}", flush=True)
            time.sleep(300)

    lrs = [5e-4, 1e-3, 2e-3]
    sh(PY, "make_jobs.py", "sweep", "--steps", a.steps, "--lrs", json.dumps(lrs))
    sh(PY, "runner.py", "jobs_sweep.jsonl")

    # Extend the grid outward for any (data, variant) whose best LR sits at an edge.
    for it in range(a.max_extend):
        r = sweep_results()
        extra = []
        for d in DATAS:
            for v in VARIANTS:
                g = r.get((d, v), {})
                if not g:
                    continue
                best = min(g, key=g.get)
                if best == max(g):
                    extra.append((d, v, best * 2))
                elif best == min(g):
                    extra.append((d, v, best / 2))
        print(f"extend round {it}: {extra}", flush=True)
        if not extra:
            break
        with open("jobs_sweep_ext.jsonl", "w") as f:
            for d, v, lr in extra:
                f.write(json.dumps(dict(variant=v, data=d, seed=100, lr=lr, steps=steps[d],
                                        warmup=steps[d] // 10, micro=128 if d == "enwik8" else 32,
                                        eval_splits="val", out="sweep", tag="sweep_")) + "\n")
        sh(PY, "runner.py", "jobs_sweep_ext.jsonl")

    r = sweep_results()
    best = {d: {v: min(r[(d, v)], key=r[(d, v)].get) for v in VARIANTS if (d, v) in r}
            for d in DATAS}
    edge = [(d, v) for d in DATAS for v in VARIANTS if (d, v) in r
            and best[d][v] in (min(r[(d, v)]), max(r[(d, v)]))]
    json.dump({"best_lr": best, "grid": {f"{d}/{v}": r[(d, v)] for (d, v) in r},
               "still_at_edge": edge}, open("best_lr.json", "w"), indent=1)
    print("BEST LR", json.dumps(best), "edge:", edge, flush=True)
    all_lrs = sorted({lr for g in r.values() for lr in g})
    with open("sweep_table.md", "w") as f:
        for d in DATAS:
            f.write(f"\n### LR sweep, {d} (final val loss, nats; seed 100)\n\n")
            f.write("| variant | " + " | ".join(f"{lr:g}" for lr in all_lrs) + " |\n")
            f.write("|---|" + "---|" * len(all_lrs) + "\n")
            for v in VARIANTS:
                g = r.get((d, v), {})
                cells = [(f"**{g[lr]:.4f}**" if lr == best[d].get(v) else f"{g[lr]:.4f}")
                         if lr in g else "" for lr in all_lrs]
                f.write(f"| {v} | " + " | ".join(cells) + " |\n")

    sh(PY, "make_jobs.py", "main", "--steps", a.steps, "--best_lr", json.dumps(best),
       "--seeds", a.seeds)
    sh(PY, "runner.py", "jobs_main.jsonl")
    sh(PY, "analyze.py", "runs", "--split", "test", "--outdir", "results")
    print("PIPELINE DONE", time.strftime("%F %T"), flush=True)


if __name__ == "__main__":
    main()
