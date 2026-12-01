#!/bin/bash
# Round 2 (training-length study). Each train.py runs under ~/llm/gpu-run (7000 MiB reservation,
# round 1 measured a 6.8 GB peak) so llmd keeps out of the way.
cd ~/nonlinear_wo
echo "=== round2 start $(date -Is)"
NLWO_GPU_MIB=7000 .venv/bin/python pipeline2.py
echo "=== round2 pipeline exit $? $(date -Is)"
