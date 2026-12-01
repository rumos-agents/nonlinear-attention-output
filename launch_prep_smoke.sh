#!/bin/bash
# Waits for setup, tokenizes data, then runs the 50-step smoke test of every variant.
cd ~/nonlinear_wo
until grep -q "SETUP DONE" setup.log; do sleep 15; done
echo "PREP START $(date -Is)"
.venv/bin/python prep_data.py all || { echo "PREP FAILED"; exit 1; }
ls -l data/*.bin
.venv/bin/python make_jobs.py smoke
.venv/bin/python runner.py jobs_smoke.jsonl
echo "PHASE1 DONE $(date -Is)"
