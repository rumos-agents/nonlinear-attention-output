# Does a nonlinear attention output projection help? — Results

**Question.** In a small causal transformer LM, does putting something nonlinear between the
concatenated attention heads `h` and the residual stream (instead of the plain linear `W_O h`)
improve the model — beyond what the same extra parameters would buy if spent on the FFN?

**Answer (two datasets, 10 / 5 paired seeds, per-variant tuned LR):**

| variant (o = …) | enwik8 Δ vs ffn_big | web Δ vs ffn_big | verdict |
|---|---|---|---|
| **gate**: `W_O (h ⊙ σ(x W_g))` | **−0.0031 nats, Holm p = 0.024 (9/10 seeds)** | **−0.0332 nats, Holm p = 0.0014 (5/5)** | **helps, on both** |
| mlp_res: `W_O h + W_2 GELU(W_1 h)` | −0.0052, Holm p = 0.006 (10/10) | −0.0011, p = 0.73 (2/5) | helps on enwik8 only; ties the control on web |
| mlp: `W_2 GELU(W_1 h)` (replaces W_O) | +0.0084, worse (0/10) | +0.0231, worse (0/5) | **hurts** — worse than plain base too |
| lin2: `W_2 W_1 h` (linear, same shape as mlp) | +0.0147, worse | +0.0570, worse | hurts most |

So: **yes, but not because of "more nonlinear layers" as such.** The robust win is the
input-conditioned multiplicative gate (Qiu et al. 2025): it beats both the baseline and the
parameter-matched FFN control on both datasets with p < 0.03 after multiple-comparison correction.
A GELU-MLP *added* next to the linear path (mlp_res) helps on character-level enwik8 but is
indistinguishable from simply enlarging the FFN on BPE web text. *Replacing* W_O with an MLP is
harmful. Within the two-matrix design the GELU itself does help (mlp beats lin2 on both datasets,
Holm p ≤ 0.017), but routing the attention output through two stacked matrices costs more than
the nonlinearity gains.

## Setup

- **Model:** pre-LN GPT, d=384, 6 layers, 6 heads, ctx 256, learned positions, tied embeddings, no
  dropout, no biases in linear layers (LayerNorms keep theirs). GPT-2 init (std 0.02; residual-writing layers 0.02/√(2L); mlp_res's W_2 zero).
  `x` = the LayerNorm'd block input, `h` = concat of `softmax(QKᵀ)V` heads.
- **Variants:** base; gate; mlp; mlp_res (W_1 d×d/2, W_2 d/2×d); lin2 (added as a control: same
  shapes as mlp, no GELU, to separate "nonlinearity" from "an extra matrix"); ffn_big (FFN hidden
  4d + d/2). All non-base variants add exactly 6·d² = 884,736 params (11,511,552 non-embedding vs
  base 10,626,816).
- **Data** (all runs < 1 epoch, no token seen twice):
  - enwik8, bytes, standard 90M/5M/5M split; 2,700 steps × 128 × 256 = 88.5M chars (0.98 epoch); metric bits/char.
  - "web" = FineWeb-Edu sample-10BT, GPT-2 BPE; train = shard 000 (752M tokens), val/test = 5M/5M
    tokens of shard 001; 5,000 steps × 32,768 = 164M tokens (0.22 epoch); metric perplexity.
- **Training:** AdamW (β 0.9/0.95, wd 0.1 on matrices), 10% linear warmup, cosine to 10%, grad clip
  1.0, bf16 autocast, torch.compile; web uses 4×32 gradient accumulation (same 128-seq step).
- **Fairness controls:** data order depends only on the seed, so for each seed every variant sees
  identical batches → comparisons are paired by seed. **LR tuned per variant** on the val split with
  a separate seed (100), grid {5e-4, 1e-3, 2e-3} extended ×2 while the optimum sat at an edge (it
  did, twice); final optima are all interior (`sweep_table.md`, `best_lr.json`). Final numbers are on
  the **test** split, never used for selection.
- **Hardware:** one RTX 3080 (rumo-server), dedicated during the runs → ms/step is clean.

## Main results (test split)

### enwik8 — 10 seeds

| variant | lr | test bpc, mean ± sd | Δ loss vs base [p] | Δ loss vs ffn_big [p] | ms/step |
|---|---|---|---|---|---|
| base | 4e-3 | 1.5183 ± 0.0029 | — | +0.0029 [0.006] | 62.1 |
| gate | 2e-3 | 1.5096 ± 0.0030 | −0.0061 [4e-6] | **−0.0031 [0.003]** | 67.8 |
| mlp | 2e-3 | 1.5262 ± 0.0029 | +0.0055 [2e-4] | +0.0084 [7e-6] | 66.9 |
| mlp_res | 4e-3 | **1.5066 ± 0.0037** | −0.0081 [8e-5] | **−0.0052 [5e-4]** | 68.2 |
| lin2 | 2e-3 | 1.5353 ± 0.0027 | +0.0117 [2e-7] | +0.0147 [9e-8] | 65.8 |
| ffn_big | 4e-3 | 1.5141 ± 0.0033 | −0.0029 [0.006] | — | 65.9 |

### web (FineWeb-Edu, GPT-2 tokens) — 5 seeds

| variant | lr | test ppl, mean ± sd | Δ loss vs base [p] | Δ loss vs ffn_big [p] | ms/step |
|---|---|---|---|---|---|
| base | 4e-3 | 60.83 ± 0.25 | — | +0.0116 [0.012] | 161.9 |
| gate | 4e-3 | **58.17 ± 0.15** | −0.0448 [4e-5] | **−0.0332 [1e-4]** | 168.3 |
| mlp | 4e-3 | 61.54 ± 0.60 | +0.0115 [0.13] | +0.0231 [0.004] | 167.1 |
| mlp_res | 4e-3 | 60.06 ± 0.35 | −0.0127 [0.037] | −0.0011 [0.73] | 168.6 |
| lin2 | 4e-3 | 63.65 ± 0.34 | +0.0454 [1e-4] | +0.0570 [6e-6] | 165.8 |
| ffn_big | 4e-3 | 60.13 ± 0.22 | −0.0116 [0.012] | — | 165.4 |

Δ = mean paired difference in test loss (nats/token; negative = better); p = two-sided paired
t-test over seeds. Full table with 95% CIs, Holm-corrected p over all 22 comparisons, Wilcoxon p
and per-seed win counts: `results/extra_tests.md`. (With n=5 the Wilcoxon test cannot go below
p=0.0625 even at 5/5 wins, so the t-test is the primary test.) gate vs mlp_res: tie on enwik8
(+0.0021, Holm p=0.21), gate clearly better on web (−0.032, Holm p=0.006).

![enwik8 final](results/final_enwik8.png)
![web final](results/final_web.png)
![web curves](results/curves_web.png)
![enwik8 curves](results/curves_enwik8.png)

(On the web curves, mlp_res lies almost exactly on top of ffn_big.)

## Caveats

- **Small scale.** ~11M non-embedding params, under 1 epoch, ≤164M tokens. Effects can change with
  scale; Qiu et al. report the gate's gain persisting at 1.7B dense / 15B MoE.
- **Wall-clock cost.** The +d² variants run 6–10% slower per step than base on enwik8 (ffn_big +6%,
  gate +9%, mlp_res +10%) and 2–4% slower on web (ffn_big +2%, gate +4%). Comparisons here are at
  equal steps/tokens and equal params, not equal wall time. Against ffn_big, gate costs ~2–3% more
  time per step; its web margin (0.033 nats) is several times what the end-of-run slope
  (~0.027 nats per 500 steps, i.e. ~0.008 for 150 extra steps) would give for 2–3% more steps, whereas mlp_res's enwik8 margin is
  small enough that wall-clock matching could erode it.
- **The mlp variant may be partly an optimization problem.** lin2 (no nonlinearity at all) is even
  worse, so stacking two matrices in place of W_O itself hurts with this init/LR; a different init
  (e.g. near-identity) might rescue it. As specified, it loses.
- LR was tuned on a single seed; the per-variant optima differ (gate, mlp, lin2 prefer 2e-3 on
  enwik8, the others 4e-3), and the multi-seed differences are larger than the single-seed sweep
  noise would suggest, so this is unlikely to drive the conclusions — but the sweep's ranking
  (gate first on enwik8) did not fully hold up at 10 seeds (mlp_res first, gate second, tied).

## Files

- `train.py` (model + `--variant` flag), `prep_data.py`, `make_jobs.py`, `runner.py`, `pipeline.py`,
  `analyze.py`, `extra_tests.py`; launch scripts `setup_server.sh`, `launch_*.sh`.
- `runs/` — per-run loss curve CSV (step, train loss, val loss, ms/step) + final JSON (main runs).
- `sweep/`, `sweep_table.md`, `best_lr.json` — LR sweep; `smoke/`, `tput/` — smoke & throughput checks.
- `results/` — `table.md`, `extra_tests.md`, `summary.csv` (per seed), `curves_mean.csv`, PNGs.
- `logs/`, `pipeline.log` — raw logs.

Reproduce (on a CUDA box): `bash setup_server.sh && python prep_data.py all && python pipeline.py`.
