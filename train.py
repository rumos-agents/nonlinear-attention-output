"""Small pre-LN GPT with a swappable attention output projection.

h = concat of head outputs softmax(QK^T)V, x = normed block input.
  base:    o = W_O h
  gate:    o = W_O (h * sigmoid(x W_g))              (Qiu et al. 2025, G1 elementwise gate)
  mlp:     o = W_2 GELU(W_1 h), W_1, W_2 d x d
  mlp_res: o = W_O h + W_2 GELU(W_1 h), W_1 d x d/2, W_2 d/2 x d zero-init
  lin2:    o = W_2 W_1 h, both d x d (same shape as mlp, no nonlinearity)
  mlp_m:   mlp with a data-calibrated init: W_1 scaled so pre-activations have std 1 (GELU in its
           nonlinear range), W_2 scaled per layer so the branch output matches the std that base's
           W_O h has at init (removes the ~5x weaker start that plain GPT-2 init gives mlp)
  mlp_b:   mlp with a balanced matched init: W_1 keeps the GPT-2 init (std 0.02), only W_2 is
           scaled per layer to match base's W_O h std (round 2: mlp_m's huge W_1 / tiny W_2 led to
           all layer-0 GELU units dying, so its comparison measured that pathology)
  ffn_big: base, FFN hidden 4d + d/2 (spends the same +d^2 params on the FFN)

Writes <out>/<run>.csv (curve, appended + flushed), <out>/<run>_diag.csv (internal stats at
each eval) and <out>/<run>.json (final); --save_ckpt also writes <out>/ckpt/<run>.pt.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VARIANTS = ["base", "gate", "mlp", "mlp_res", "lin2", "ffn_big", "mlp_m", "mlp_b"]
# webxl: ~3B-token train set (FineWeb-Edu shards 000+002-004); val/test are the same files as web.
DATA = {"enwik8": (np.uint8, 256), "web": (np.uint16, 50257), "webxl": (np.uint16, 50257)}


class Attn(nn.Module):
    def __init__(self, d, nh, variant, n_layer):
        super().__init__()
        self.nh, self.variant = nh, variant
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        out_std = 0.02 / math.sqrt(2 * n_layer)
        # _init_std marks layers that write into the residual stream (GPT-2 scaled init).
        if variant in ("base", "ffn_big", "gate", "mlp_res"):
            self.wo = nn.Linear(d, d, bias=False)
            self.wo._init_std = out_std
        if variant == "gate":
            self.wg = nn.Linear(d, d, bias=False)
        if variant in ("mlp", "lin2", "mlp_m", "mlp_b"):
            self.w1 = nn.Linear(d, d, bias=False)
            self.w2 = nn.Linear(d, d, bias=False)
            self.w2._init_std = out_std
        if variant == "mlp_res":
            self.w1 = nn.Linear(d, d // 2, bias=False)
            self.w2 = nn.Linear(d // 2, d, bias=False)
            self.w2._init_std = 0.0

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.nh, C // self.nh).transpose(1, 2) for t in (q, k, v))
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h.transpose(1, 2).contiguous().view(B, T, C)
        v_ = self.variant
        if v_ in ("base", "ffn_big"):
            return self.wo(h)
        if v_ == "gate":
            return self.wo(h * torch.sigmoid(self.wg(x)))
        if v_ in ("mlp", "mlp_m", "mlp_b"):
            return self.w2(F.gelu(self.w1(h)))
        if v_ == "lin2":
            return self.w2(self.w1(h))
        if v_ == "mlp_res":
            return self.wo(h) + self.w2(F.gelu(self.w1(h)))
        raise ValueError(v_)


class Block(nn.Module):
    def __init__(self, d, nh, variant, n_layer):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = Attn(d, nh, variant, n_layer)
        self.ln2 = nn.LayerNorm(d)
        hid = 4 * d + (d // 2 if variant == "ffn_big" else 0)
        self.fc = nn.Linear(d, hid, bias=False)
        self.proj = nn.Linear(hid, d, bias=False)
        self.proj._init_std = 0.02 / math.sqrt(2 * n_layer)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.proj(F.gelu(self.fc(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, vocab, ctx, d, n_layer, nh, variant):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, nh, variant, n_layer) for _ in range(n_layer)])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight  # tied
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
            elif isinstance(m, nn.Linear) and m is not self.head:
                std = getattr(m, "_init_std", 0.02)
                if std == 0.0:
                    nn.init.zeros_(m.weight)
                else:
                    nn.init.normal_(m.weight, std=std)

    def forward(self, idx, tgt):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.lnf(x)).float()
        return F.cross_entropy(logits.view(-1, logits.size(-1)), tgt.reshape(-1))


@torch.no_grad()
def calibrate_mlp_m(model, x, y, d, out_std, scale_w1=True):
    """Layer by layer (each needs a fresh forward, earlier layers change later inputs)."""
    model.eval()
    info = []
    for li, blk in enumerate(model.blocks):
        at = blk.attn
        cap = {}
        hk = at.w1.register_forward_hook(lambda m, i, o: cap.__setitem__("h", i[0].detach().float()))
        model(x, y)
        hk.remove()
        h = cap["h"]
        if scale_w1:
            at.w1.weight.mul_(1.0 / at.w1(h).std())
        target = out_std * math.sqrt(d) * h.pow(2).mean().sqrt()  # std of W_O h for W_O ~ N(0, out_std^2)
        br = at.w2(F.gelu(at.w1(h)))
        at.w2.weight.mul_(target / br.std())
        info.append(dict(layer=li, h_rms=h.pow(2).mean().sqrt().item(), target_std=target.item(),
                         w1_std=at.w1.weight.std().item(), w2_std=at.w2.weight.std().item()))
    model.train()
    return info


@torch.no_grad()
def diagnostics(model, x, y):
    """Per layer: attention-branch rms relative to residual rms; GELU pre-activation stats; gate stats."""
    model.eval()
    cap, hooks = {}, []
    for li, blk in enumerate(model.blocks):
        hooks.append(blk.register_forward_pre_hook(
            lambda m, i, li=li: cap.__setitem__(("res", li), i[0].float().pow(2).mean().sqrt().item())))
        hooks.append(blk.attn.register_forward_hook(
            lambda m, i, o, li=li: cap.__setitem__(("attn", li), o.float().pow(2).mean().sqrt().item())))
        if hasattr(blk.attn, "w1"):
            hooks.append(blk.attn.w1.register_forward_hook(
                lambda m, i, o, li=li: cap.__setitem__(("pre", li), o.float())))
        if hasattr(blk.attn, "wg"):
            hooks.append(blk.attn.wg.register_forward_hook(
                lambda m, i, o, li=li: cap.__setitem__(("gate", li), torch.sigmoid(o.float()))))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        model(x, y)
    for hk in hooks:
        hk.remove()
    out = {}
    for li in range(len(model.blocks)):
        out[f"L{li}_attn_rel"] = cap[("attn", li)] / cap[("res", li)]
        if ("pre", li) in cap:
            z = cap[("pre", li)]
            out[f"L{li}_pre_std"] = z.std().item()
            out[f"L{li}_frac_off"] = (z < -1).float().mean().item()     # mostly off: |GELU| < 0.16, |slope| < 0.13
            out[f"L{li}_frac_lin"] = (z.abs() < 0.5).float().mean().item()  # near-linear region
        if ("gate", li) in cap:
            g = cap[("gate", li)]
            out[f"L{li}_gate_mean"] = g.mean().item()
            out[f"L{li}_gate_lt0.1"] = (g < 0.1).float().mean().item()
    model.train()
    return out


@torch.no_grad()
def effective_ranks(model):
    """exp(entropy of normalised singular values) of each attention-output matrix (and W2 W1 for lin2)."""
    def erank(w):
        sv = torch.linalg.svdvals(w.float())
        p = sv / sv.sum()
        return math.exp(-(p * torch.log(p.clamp_min(1e-12))).sum().item())
    out = {}
    for li, blk in enumerate(model.blocks):
        at = blk.attn
        for name in ("wo", "w1", "w2", "wg"):
            if hasattr(at, name):
                out[f"L{li}_{name}"] = erank(getattr(at, name).weight)
        if at.variant == "lin2":
            out[f"L{li}_w2w1"] = erank(at.w2.weight @ at.w1.weight)
    return out


def count_params(model):
    n = sum(p.numel() for p in model.parameters())
    n_emb = model.tok.weight.numel() + model.pos.weight.numel()
    return n, n - n_emb


def get_batch(data, idx_starts, ctx, dev):
    x = np.stack([data[i:i + ctx] for i in idx_starts]).astype(np.int64)
    y = np.stack([data[i + 1:i + 1 + ctx] for i in idx_starts]).astype(np.int64)
    return (torch.from_numpy(x).pin_memory().to(dev, non_blocking=True),
            torch.from_numpy(y).pin_memory().to(dev, non_blocking=True))


@torch.no_grad()
def evaluate(model, data, ctx, bs, dev, max_windows=None):
    """Mean loss over non-overlapping ctx windows (all of them unless max_windows)."""
    model.eval()
    nw = (len(data) - 1) // ctx
    if max_windows:
        nw = min(nw, max_windows)
    starts = np.arange(nw) * ctx
    tot, cnt = 0.0, 0
    for i in range(0, nw, bs):
        s = starts[i:i + bs]
        x, y = get_batch(data, s, ctx, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, y)
        tot += loss.item() * len(s)
        cnt += len(s)
    model.train()
    return tot / cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--data", choices=list(DATA), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--micro", type=int, default=0, help="micro-batch for grad accumulation (0 = bs)")
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_windows", type=int, default=2048)
    ap.add_argument("--eval_splits", default="val,test")
    ap.add_argument("--no_compile", action="store_true")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--tag", default="")
    ap.add_argument("--save_ckpt", action="store_true")
    a = ap.parse_args()

    a.micro = a.micro or a.bs
    assert a.bs % a.micro == 0
    run = f"{a.tag}{a.data}_{a.variant}_lr{a.lr:g}_s{a.seed}"
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dtype, vocab = DATA[a.data]
    tr = np.memmap(f"data/{a.data}_train.bin", dtype=dtype, mode="r")
    va = np.memmap(f"data/{a.data}_val.bin", dtype=dtype, mode="r")
    te = np.memmap(f"data/{a.data}_test.bin", dtype=dtype, mode="r")
    tokens_needed = a.steps * a.bs * a.ctx

    torch.manual_seed(a.seed)
    model = GPT(vocab, a.ctx, a.d, a.layers, a.heads, a.variant).to(dev)
    n_all, n_nonemb = count_params(model)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd},
                             {"params": nodecay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), fused=True)
    fwd = model if a.no_compile else torch.compile(model)

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        p = (s - a.warmup) / max(1, a.steps - a.warmup)
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    # Data order depends only on the seed, so every variant sees identical batches for a seed.
    # Each step draws bs windows without replacement from a permutation of disjoint chunks,
    # so a run covers (steps*bs*ctx)/len(train) of an epoch with no token seen twice.
    rng = np.random.default_rng(1000 + a.seed)
    off = int(rng.integers(0, a.ctx))
    n_chunks = (len(tr) - 1 - off) // a.ctx
    # The binding limit is the number of disjoint windows, not len(tr): if it were short, mb would
    # be truncated and the loop below would silently keep reusing its last batch.
    assert a.steps * a.bs <= n_chunks, \
        f"would exceed 1 epoch: need {a.steps * a.bs} windows, train has {n_chunks}"
    perm = rng.permutation(n_chunks)[: a.steps * a.bs] * a.ctx + off

    csv_path = f"{a.out}/{run}.csv"
    with open(csv_path, "w") as f:
        f.write("step,tokens,lr,train_loss,val_loss,ms_per_step,elapsed_s\n")
    print(f"RUN {run} params={n_all} nonemb={n_nonemb}", flush=True)

    t0 = time.time()
    t_int = time.time()
    tr_acc, tr_n, train_time = 0.0, 0, 0.0
    n_acc = a.bs // a.micro
    mb = [perm[i:i + a.micro] for i in range(0, a.steps * a.bs, a.micro)]
    x, y = get_batch(tr, mb[0], a.ctx, dev)
    calib = None
    if a.variant in ("mlp_m", "mlp_b"):
        # In-place weight rescale; torch.compile traces lazily on the first training call.
        calib = calibrate_mlp_m(model, x, y, a.d, 0.02 / math.sqrt(2 * a.layers),
                                scale_w1=a.variant == "mlp_m")
        print("CALIB", json.dumps(calib), flush=True)
    # Fixed val batch for internal diagnostics, logged at step 0 and at every eval.
    dx, dy = get_batch(va, np.arange(a.micro) * a.ctx, a.ctx, dev)
    diag_path = f"{a.out}/{run}_diag.csv"
    d0 = diagnostics(model, dx, dy)
    diag_keys = sorted(d0)
    with open(diag_path, "w") as f:
        f.write("step," + ",".join(diag_keys) + "\n")
        f.write("0," + ",".join(f"{d0[k]:.5g}" for k in diag_keys) + "\n")
    for s in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(s)
        step_loss = 0.0
        for k in range(n_acc):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = fwd(x, y) / n_acc
            nxt = s * n_acc + k + 1
            if nxt < len(mb):
                x, y = get_batch(tr, mb[nxt], a.ctx, dev)
            loss.backward()
            step_loss += loss.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        tr_acc += step_loss
        tr_n += 1
        last = s + 1 == a.steps
        if (s + 1) % a.eval_every == 0 or last or s + 1 == 50:
            tl = (tr_acc / tr_n).item()
            torch.cuda.synchronize()
            dt = time.time() - t_int
            train_time += dt
            ms = 1000 * dt / tr_n
            vl = evaluate(model, va, a.ctx, a.micro, dev, a.eval_windows)
            if not math.isfinite(tl):
                print("NONFINITE loss, stopping", flush=True)
                break
            with open(csv_path, "a") as f:
                f.write(f"{s+1},{(s+1)*a.bs*a.ctx},{lr_at(s):.6g},{tl:.5f},{vl:.5f},{ms:.2f},"
                        f"{time.time()-t0:.1f}\n")
            print(f"step {s+1} train {tl:.4f} val {vl:.4f} {ms:.1f}ms/step", flush=True)
            dg = diagnostics(model, dx, dy)
            with open(diag_path, "a") as f:
                f.write(f"{s+1}," + ",".join(f"{dg.get(k, float('nan')):.5g}" for k in diag_keys) + "\n")
            tr_acc, tr_n = 0.0, 0
            t_int = time.time()

    res = dict(run=run, **vars(a), params=n_all, params_nonemb=n_nonemb,
               train_time_s=train_time, wall_s=time.time() - t0,
               ms_per_step=1000 * train_time / a.steps,
               epoch_frac=tokens_needed / len(tr), gpu=torch.cuda.get_device_name(),
               calib=calib, erank=effective_ranks(model), diag_final=diagnostics(model, dx, dy))
    if a.save_ckpt:
        os.makedirs(f"{a.out}/ckpt", exist_ok=True)
        torch.save(model.state_dict(), f"{a.out}/ckpt/{run}.pt")
    for split in a.eval_splits.split(","):
        if split:
            res[f"final_{split}_loss"] = evaluate(model, {"val": va, "test": te}[split],
                                                  a.ctx, a.micro, dev)
    if a.data == "enwik8":
        for k in [k for k in res if k.startswith("final_")]:
            res[k.replace("_loss", "_bpc")] = res[k] / math.log(2)
    else:
        for k in [k for k in res if k.startswith("final_")]:
            res[k.replace("_loss", "_ppl")] = math.exp(res[k])
    with open(f"{a.out}/{run}.json", "w") as f:
        json.dump(res, f, indent=1)
    print("FINAL", json.dumps({k: v for k, v in res.items() if k.startswith("final")}), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
