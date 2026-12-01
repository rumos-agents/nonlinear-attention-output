#!/bin/bash
# Downloads FineWeb-Edu shards 002-004 and builds data/webxl_train.bin (~3B tokens).
set -e
cd ~/nonlinear_wo/data/raw
HF=https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT
for f in 002_00000.parquet 003_00000.parquet 004_00000.parquet; do
  if [ ! -f $f ]; then
    curl -sSfL -o $f.part $HF/$f
    mv $f.part $f
  fi
done
ls -l
cd ~/nonlinear_wo
.venv/bin/python prep_data.py webxl
ls -l data/
echo "PREPXL DONE $(date -Is)"
