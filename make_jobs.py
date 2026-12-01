"""Writes job lists (JSONL) for runner.py."""
import argparse
import json

VARIANTS = ["base", "gate", "mlp", "mlp_res", "lin2", "ffn_big"]
MICRO = {"enwik8": 128, "web": 32}  # web: 50k-vocab logits need grad accumulation on 10 GB


def write(path, jobs):
    with open(path, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(path, len(jobs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["smoke", "tput", "sweep", "main"])
    ap.add_argument("--steps", type=json.loads, default={"enwik8": 2600, "web": 6000})
    ap.add_argument("--lrs", type=json.loads, default=[5e-4, 1e-3, 2e-3])
    ap.add_argument("--best_lr", type=json.loads, default=None,
                    help='{"enwik8": {"base": 1e-3, ...}, "web": {...}}')
    ap.add_argument("--seeds", type=json.loads, default={"enwik8": 10, "web": 5})
    a = ap.parse_args()

    if a.phase == "smoke":
        jobs = [dict(variant=v, data=d, seed=0, lr=1e-3, steps=50, warmup=10, eval_every=50,
                     eval_windows=256, micro=MICRO[d], out="smoke", tag="smoke_")
                for d in ["enwik8", "web"] for v in VARIANTS]
        write("jobs_smoke.jsonl", jobs)
    elif a.phase == "tput":
        # Steady-state ms/step: second eval interval (steps 200-400) excludes compile time.
        jobs = [dict(variant=v, data=d, seed=0, lr=1e-3, steps=400, warmup=40, eval_every=200,
                     eval_windows=256, micro=MICRO[d], eval_splits="", out="tput", tag="tput_")
                for d in ["enwik8", "web"] for v in VARIANTS]
        write("jobs_tput.jsonl", jobs)
    elif a.phase == "sweep":
        # Same schedule length as the main runs, seed 100 (not reused in main), final on val only.
        jobs = [dict(variant=v, data=d, seed=100, lr=lr, steps=a.steps[d],
                     warmup=a.steps[d] // 10, micro=MICRO[d], eval_splits="val", out="sweep",
                     tag="sweep_")
                for d in ["enwik8", "web"] for lr in a.lrs for v in VARIANTS]
        write("jobs_sweep.jsonl", jobs)
    else:
        # Interleave variants within each seed so any drift in GPU conditions hits all arms alike.
        jobs = [dict(variant=v, data=d, seed=s, lr=a.best_lr[d][v], steps=a.steps[d],
                     warmup=a.steps[d] // 10, micro=MICRO[d], out="runs")
                for d in ["enwik8", "web"] for s in range(a.seeds[d]) for v in VARIANTS]
        write("jobs_main.jsonl", jobs)


if __name__ == "__main__":
    main()
