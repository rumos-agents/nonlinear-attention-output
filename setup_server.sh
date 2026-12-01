#!/bin/bash
# Creates the project venv on rumo-server (user-level only) and downloads raw data.
set -e
cd ~/nonlinear_wo
echo "SETUP START $(date -Is)"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
fi
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q torch numpy tiktoken pyarrow matplotlib scipy
.venv/bin/python -c "import torch; print('torch', torch.__version__, torch.version.cuda, torch.cuda.is_available())"
mkdir -p data/raw
cd data/raw
[ -f enwik8.zip ] || curl -sSfL -o enwik8.zip http://mattmahoney.net/dc/enwik8.zip
[ -f enwik8 ] || unzip -o -q enwik8.zip
ls -l enwik8
HF=https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT
for f in 000_00000.parquet 001_00000.parquet; do
  if [ ! -f $f ]; then
    curl -sSfL -o $f.part $HF/$f
    mv $f.part $f
  fi
done
ls -l
echo "SETUP DONE $(date -Is)"
