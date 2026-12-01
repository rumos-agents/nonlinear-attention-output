"""Runs train.py jobs from a JSONL file one at a time; resumable and failure-tolerant.

Each line is a dict of train.py args. A job is skipped if its result JSON already exists.
--wait_pid: do not start until that process has exited (checked via /proc, not pgrep).
"""
import argparse
import json
import os
import subprocess
import sys
import time


def run_name(j):
    return f"{j.get('tag', '')}{j['data']}_{j['variant']}_lr{float(j['lr']):g}_s{j['seed']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--wait_pid", type=int, default=0)
    ap.add_argument("--gpu_mib", type=int, default=int(os.environ.get("NLWO_GPU_MIB", "0")),
                    help="if >0, run each job under ~/llm/gpu-run with this VRAM reservation")
    a = ap.parse_args()

    if a.wait_pid:
        while os.path.exists(f"/proc/{a.wait_pid}"):
            print(f"waiting for pid {a.wait_pid} {time.strftime('%F %T')}", flush=True)
            time.sleep(300)

    os.makedirs("logs", exist_ok=True)
    jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]
    print(f"QUEUE START {a.jobs} n={len(jobs)} {time.strftime('%F %T')}", flush=True)
    for i, j in enumerate(jobs):
        out = j.get("out", "runs")
        name = run_name(j)
        if os.path.exists(f"{out}/{name}.json"):
            print(f"[{i+1}/{len(jobs)}] skip {name}", flush=True)
            continue
        cmd = [sys.executable, "train.py"]
        if a.gpu_mib > 0:
            cmd = [os.path.expanduser("~/llm/gpu-run"), "--name", "nonlinear-wo",
                   "--mib", str(a.gpu_mib), "--"] + cmd
        for k, v in j.items():
            if v is True:
                cmd.append(f"--{k}")
            elif v is not False:
                cmd += [f"--{k}", str(v)]
        t = time.time()
        with open(f"logs/{name}.log", "w") as lf:
            rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT)
        ok = rc == 0 and os.path.exists(f"{out}/{name}.json")
        print(f"[{i+1}/{len(jobs)}] {'ok' if ok else 'FAIL rc=%d' % rc} {name} "
              f"{time.time()-t:.0f}s {time.strftime('%F %T')}", flush=True)
    print(f"QUEUE DONE {a.jobs} {time.strftime('%F %T')}", flush=True)


if __name__ == "__main__":
    main()
