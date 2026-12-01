#!/bin/bash
# Full experiment (tichubot paused by the user's OK; user said not to relaunch it afterwards).
# Each train.py runs under ~/llm/gpu-run (reservation 4500 MiB) so llmd keeps out of the way.
cd ~/nonlinear_wo
echo "=== nonlinear_wo start $(date -Is)"
NLWO_GPU_MIB=4500 .venv/bin/python pipeline.py
echo "=== nonlinear_wo pipeline exit $? $(date -Is)"
