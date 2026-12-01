#!/bin/bash
# Runs the 50-step smoke test of every variant, then a 400-step throughput check.
cd ~/nonlinear_wo
.venv/bin/python make_jobs.py smoke
.venv/bin/python runner.py jobs_smoke.jsonl
.venv/bin/python make_jobs.py tput
.venv/bin/python runner.py jobs_tput.jsonl
echo "SMOKE DONE $(date -Is)"
