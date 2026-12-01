"""Round 2: training-length study (1x / 4x / 16x tokens on web) incl. a matched-init mlp arm.

Revised 2026-11-11 ~13:15: the first matched-init arm (mlp_m: W_1 scaled to pre-act std 1, tiny W_2)
finished 1x with layer-0 GELU units 100% dead in all 8 runs (+0.07 nats vs base). It keeps its 1x
results but is replaced from P1 on by mlp_b (W_1 at GPT-2 init, only W_2 scaled to match base).

P1  1x  (web, 5000 steps): LR sweep for mlp_b on val (seed 100), then 5 paired seeds -> runs/.
P2  4x  LR check (webxl, 20000 steps, seed 100, val): base, mlp, mlp_b at {2e-3, 4e-3}; a variant
        whose best is the low edge also gets lr/2 (repeatedly). If all three agree, that LR is used
        for every variant; otherwise ffn_big, gate, mlp_res get the same check and each variant uses
        its own best. (Upper edge is not extended: at 1x, 8e-3 was worse than 4e-3 for every
        variant, and the optimal LR does not grow with training length.)
P3  4x  main: 6 variants x seeds 0-2 -> runs4x/ (checkpoints saved).
P4  16x main (webxl, 80000 steps = 2.6B tokens), same LRs -> runs16x/.
Resumable: runner.py skips jobs whose result JSON exists.
"""
import glob
import json
import math
import os
import subprocess
import sys
import time

from runner import run_name

PY = sys.executable
V6 = ["base", "ffn_big", "gate", "mlp_res", "mlp", "mlp_b"]
CHECK = ["base", "mlp", "mlp_b"]
STEPS = {"1x": 5000, "4x": 20000, "16x": 80000}
EVAL_EVERY = {"1x": 250, "4x": 500, "16x": 2000}


def sh(*args):
    print(">>", " ".join(args), time.strftime("%F %T"), flush=True)
    rc = subprocess.call(list(args))
    print(f"<< rc={rc}", flush=True)
    return rc


def job(variant, data, tier, seed, lr, out, tag, final="val,test", ckpt=False):
    j = dict(variant=variant, data=data, seed=seed, lr=lr, steps=STEPS[tier],
             warmup=STEPS[tier] // 10, micro=32, eval_every=EVAL_EVERY[tier],
             eval_splits=final, out=out, tag=tag)
    if ckpt:
        j["save_ckpt"] = True
    return j


def run_jobs(name, jobs, require_all=False):
    with open(name, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    sh(PY, "runner.py", name)
    missing = [run_name(j) for j in jobs if not os.path.exists(f"{j['out']}/{run_name(j)}.json")]
    if missing and require_all:
        # An LR choice made from an incomplete grid could launch the main runs at the wrong LR, and
        # a later relaunch would add a second set at another LR beside them. Stop instead; the
        # watchdog relaunches and runner.py re-runs only the missing jobs.
        print(f"INCOMPLETE {name}: {len(missing)} missing {missing}; stopping", flush=True)
        sys.exit(3)
    return missing


def grid(out, data):
    """{variant: {lr: final val loss}} from a sweep directory (diverged runs count as +inf)."""
    r = {}
    for p in glob.glob(f"{out}/*.json"):
        j = json.load(open(p))
        if j["data"] != data:
            continue
        v = j.get("final_val_loss", float("nan"))
        r.setdefault(j["variant"], {})[j["lr"]] = v if math.isfinite(v) else float("inf")
    return r


def tune(variants, data, tier, out, tag, lrs, extend_up=True, max_rounds=3):
    """Sweep lrs for each variant; extend outward (x2 / /2) while the best sits at a grid edge."""
    run_jobs(f"jobs_{tag}grid.jsonl", [job(v, data, tier, 100, lr, out, tag, final="val")
                                       for lr in lrs for v in variants], require_all=True)
    for it in range(max_rounds):
        g = grid(out, data)
        extra = []
        for v in variants:
            best = min(g[v], key=g[v].get)
            if best == min(g[v]):
                extra.append((v, best / 2))
            elif extend_up and best == max(g[v]):
                extra.append((v, best * 2))
        print(f"{tag} extend round {it}: {extra}", flush=True)
        if not extra:
            break
        run_jobs(f"jobs_{tag}ext{it}.jsonl", [job(v, data, tier, 100, lr, out, tag, final="val")
                                              for v, lr in extra], require_all=True)
    g = grid(out, data)
    return {v: min(g[v], key=g[v].get) for v in variants}, g


def main():
    print("PIPELINE2 START", time.strftime("%F %T"), flush=True)
    state = {}

    # P1: 1x tier, only the new arm is missing (old arms: runs/, 5 seeds, all lr 4e-3).
    best1, g1 = tune(["mlp_b"], "web", "1x", "sweep", "sweep_", [2e-3, 4e-3, 8e-3])
    state["lr_1x_mlp_b"], state["grid_1x_mlp_b"] = best1["mlp_b"], g1["mlp_b"]
    print("P1 best", best1, flush=True)
    run_jobs("jobs_1x_mlp_b.jsonl", [job("mlp_b", "web", "1x", s, best1["mlp_b"], "runs", "")
                                     for s in range(5)])

    # P2: LR check at 4x.
    bestc, gc = tune(CHECK, "webxl", "4x", "sweep4x", "sweep4x_", [2e-3, 4e-3], extend_up=False)
    if len(set(bestc.values())) == 1:
        lr = next(iter(bestc.values()))
        lrs = {v: lr for v in V6}
        state["lr_rule"] = f"check variants agree on {lr:g}; used for all"
    else:
        rest = [v for v in V6 if v not in CHECK]
        bestr, gr = tune(rest, "webxl", "4x", "sweep4x", "sweep4x_", [2e-3, 4e-3], extend_up=False)
        lrs = {**bestc, **bestr}
        state["lr_rule"] = "check variants disagreed; per-variant LR for all 6"
    state["lr_4x_16x"] = lrs
    state["grid_4x"] = {v: g for v, g in grid("sweep4x", "webxl").items()}
    json.dump(state, open("round2_state.json", "w"), indent=1)
    print("P2 LRs", json.dumps(lrs), state["lr_rule"], flush=True)

    # P3 / P4: main tiers, variants interleaved within each seed.
    run_jobs("jobs_4x.jsonl", [job(v, "webxl", "4x", s, lrs[v], "runs4x", "x4_", ckpt=True)
                               for s in range(3) for v in V6])
    run_jobs("jobs_16x.jsonl", [job(v, "webxl", "16x", s, lrs[v], "runs16x", "x16_", ckpt=True)
                                for s in range(3) for v in V6])
    print("PIPELINE2 DONE", time.strftime("%F %T"), flush=True)


if __name__ == "__main__":
    main()
