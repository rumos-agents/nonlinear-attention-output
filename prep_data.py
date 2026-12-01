"""Builds memmappable token files.

enwik8: raw bytes, standard 90M/5M/5M split, vocab 256 (uint8).
web:    FineWeb-Edu sample-10BT, GPT-2 BPE via tiktoken (uint16), EOT between docs.
        train = shard 000; val/test = first 5M / next 5M tokens of shard 001 (disjoint docs).
"""
import argparse
import os

import numpy as np

RAW = "data/raw"
OUT = "data"


def prep_enwik8():
    with open(f"{RAW}/enwik8", "rb") as f:
        b = np.frombuffer(f.read(), dtype=np.uint8)
    assert len(b) == 100_000_000, len(b)
    n = 90_000_000
    m = 5_000_000
    for name, arr in [("train", b[:n]), ("val", b[n:n + m]), ("test", b[n + m:])]:
        arr.tofile(f"{OUT}/enwik8_{name}.bin")
        print("enwik8", name, len(arr), flush=True)


def iter_docs(path):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    for i in range(pf.num_row_groups):
        for t in pf.read_row_group(i, columns=["text"]).column("text").to_pylist():
            yield t


def tokenize_to(path_in, files, max_tokens_list):
    """Streams docs from path_in into a sequence of output files, each capped at a token count."""
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token
    docs = iter_docs(path_in)
    for fname, cap in zip(files, max_tokens_list):
        n = 0
        with open(fname + ".part", "wb") as f:
            done = False
            while not done:
                batch = []
                for _ in range(2048):
                    try:
                        batch.append(next(docs))
                    except StopIteration:
                        done = True
                        break
                if not batch:
                    break
                toks = enc.encode_ordinary_batch(batch, num_threads=8)
                for t in toks:
                    t.append(eot)
                    if cap is not None and n + len(t) > cap:
                        # Docs are kept whole; the file stops just under the cap.
                        done = True
                        break
                    a = np.asarray(t, dtype=np.uint16)
                    a.tofile(f)
                    n += len(a)
                if n and n % 50_000_000 < 3_000_000:
                    print(fname, n, flush=True)
        os.replace(fname + ".part", fname)
        print("web", fname, n, flush=True)


def prep_web():
    tokenize_to(f"{RAW}/000_00000.parquet", [f"{OUT}/web_train.bin"], [None])
    tokenize_to(f"{RAW}/001_00000.parquet", [f"{OUT}/web_val.bin", f"{OUT}/web_test.bin"],
                [5_000_000, 5_000_000])


def prep_webxl():
    """Long-run train set: shard 000 (= web_train.bin) + shards 002-004. Val/test stay web_val/test."""
    import shutil
    parts = [f"{OUT}/web_train.bin"]
    for sh in ["002", "003", "004"]:
        out = f"{OUT}/web_shard{sh}.bin"
        if not os.path.exists(out):
            tokenize_to(f"{RAW}/{sh}_00000.parquet", [out], [None])
        parts.append(out)
    with open(f"{OUT}/webxl_train.bin.part", "wb") as f:
        for p in parts:
            with open(p, "rb") as g:
                shutil.copyfileobj(g, f, 64 << 20)
    os.replace(f"{OUT}/webxl_train.bin.part", f"{OUT}/webxl_train.bin")
    for split in ["val", "test"]:
        if not os.path.exists(f"{OUT}/webxl_{split}.bin"):
            os.symlink(f"web_{split}.bin", f"{OUT}/webxl_{split}.bin")
    n = os.path.getsize(f"{OUT}/webxl_train.bin") // 2
    print("webxl train tokens", n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["enwik8", "web", "webxl", "all"])
    a = ap.parse_args()
    if a.which in ("enwik8", "all"):
        prep_enwik8()
    if a.which in ("web", "all"):
        prep_web()
    if a.which == "webxl":
        prep_webxl()
    print("PREP DONE", flush=True)
