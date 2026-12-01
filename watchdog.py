"""Keeps round 2 moving without anyone watching. Checks every 5 min:

- pipeline2.py not running and round 2 incomplete -> relaunch launch_pipeline2.sh (resumable:
  finished runs are skipped). At most MAX_RELAUNCH times, so a deterministic crash cannot loop.
- pipeline2.py running but no run log written for STALL_MIN minutes -> the current train.py is
  hung; kill it (runner records FAIL and continues; a later relaunch re-runs the missing job).
Complete = "PIPELINE2 DONE" in pipeline2.log and all 18 + 18 long-run result JSONs present.
Processes are found via /proc cmdlines (never pattern-matching our own command line).
"""
import glob
import os
import signal
import subprocess
import time

HOME = os.path.expanduser("~/nonlinear_wo")
MAX_RELAUNCH = 5
STALL_MIN = 45
LOG = f"{HOME}/watchdog.log"


def say(msg):
    with open(LOG, "a") as f:
        f.write(f"{time.strftime('%F %T')} {msg}\n")


def procs():
    out = []
    for p in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            argv = open(p, "rb").read().split(b"\0")
        except OSError:
            continue
        argv = [a.decode(errors="replace") for a in argv if a]
        if argv:
            out.append((int(p.split("/")[2]), argv))
    return out


def find(script):
    return [pid for pid, argv in procs()
            if os.path.basename(argv[0]).startswith("python") and script in argv[1:3]]


def complete():
    log = open(f"{HOME}/pipeline2.log").read() if os.path.exists(f"{HOME}/pipeline2.log") else ""
    n4 = len(glob.glob(f"{HOME}/runs4x/x4_*_s[0-2].json"))
    n16 = len(glob.glob(f"{HOME}/runs16x/x16_*_s[0-2].json"))
    return "PIPELINE2 DONE" in log and n4 >= 18 and n16 >= 18, n4, n16


def main():
    relaunches = 0
    say(f"watchdog start pid {os.getpid()}")
    while True:
        done, n4, n16 = complete()
        running = find("pipeline2.py")
        if done:
            say(f"round 2 complete (4x {n4}/18, 16x {n16}/18); watchdog exits")
            return
        if not running:
            if relaunches >= MAX_RELAUNCH:
                say(f"pipeline2 not running, relaunch cap {MAX_RELAUNCH} reached; giving up")
                return
            relaunches += 1
            say(f"pipeline2 not running and incomplete (4x {n4}, 16x {n16}); relaunch #{relaunches}")
            with open(f"{HOME}/pipeline2.log", "a") as lf:
                subprocess.Popen(["bash", f"{HOME}/launch_pipeline2.sh"], cwd=HOME, stdout=lf,
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 start_new_session=True)
        else:
            logs = glob.glob(f"{HOME}/logs/*.log")
            newest = max((os.path.getmtime(p) for p in logs), default=time.time())
            if time.time() - newest > STALL_MIN * 60:
                for pid in find("train.py"):
                    say(f"no log output for {STALL_MIN} min; killing hung train.py pid {pid}")
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except OSError:
                        pass
        time.sleep(300)


if __name__ == "__main__":
    main()
