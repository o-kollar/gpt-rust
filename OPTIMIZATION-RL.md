# Optimization + GRPO-lite RL (historical report)

> Dated work log, kept as evidence: rounds below describe the code as it was
> then (test counts, `4.1/4.2-gpt` checkpoints, legacy migration). Current
> state: single `5.0-gpt` / `5.0-gpt-q8|q4` format only, legacy loaders
> dropped, dense + embedNorm + MTP defaults, syntax pre-tokenization,
> 31 tests, audio subcommands added. README/USAGE are current-state docs.

Originally an optimized copy of `gpt-rust-v4`; merged back as the mainline
engine, including the `rl` command.

## Benchmarks (AMD EPYC, AVX-512, 4 vCPU but ~1.5-core CPU quota; interleaved runs)

Inference, greedy, 2000 samples, 22,000 tokens, patterns-agent.bin:
- original: 19,491 / 19,708 / 19,849 tok/s (median 19,708; parent baseline 17,093 under other conditions)
- optimized: 26,676 / 29,239 / 29,359 tok/s (median 29,239, +48%)
- greedy output byte-identical (20 samples diffed)

Training, 300 steps, batch 16x96, Muon, seed 42 (config in task report):
- original: 65.6 ms/step, 23,403 tok/s; ce 6.3080/1.1190/1.0967/1.0992, val 1.0980
- optimized: 58.3 / 58.0 ms/step, 26,341 / 26,466 tok/s (+12%); ce 6.3080/1.1217/1.0974/1.0983, val 1.0982
  (tiny loss drift from parallel-GEMM summation order + AVX-512 reduction order)

Tests: 12 passed (11 original + reward ordering).

## What changed
- `src/kernels.rs`
  - Small-m GEMM dispatch: AVX-512 kernels were gated to m>=6 & work>=262k, so every
    inference GEMV (m=1) fell back to AVX2. Now AVX-512 for all sizes on AVX-512 tier (+45% inference alone).
  - New AVX-512 NT GEMV (LM head), vec_dot/vec_axpy AVX-512.
  - AVX-512 RMSNorm fwd/bwd (was scalar): training 62.6 -> 58.3 ms/step.
  - AVX-512 attention fwd/bwd for head_dim=16 (roughly neutral, kept).
  - Parallel row-split GEMM via rayon for work >= 8M MACs (GPT_PAR=0 / GPT_PAR_MIN to tune):
    +3% training; lower thresholds hurt (quota ~1.5 cores, sys overhead).
  - Env-gated profiling: GPT_PROFILE=1 prints per-kernel time/calls after train/rl.
- `.cargo/config.toml`: target-cpu=native (small/noisy gain; binary becomes machine-specific,
  scalar code may use AVX-512 — remove for portable builds, runtime dispatch still covers kernels).
- `src/model.rs`: `forward_backward_pg` — PPO-clipped policy-gradient + KL-to-reference
  surrogate gradient; CE path unchanged. `inf_logits` made pub for reference probs.
- `src/rl.rs` + `src/main.rs`: `rl`/`grpo` command (below).

## What didn't help
- Parallel GEMM below 8M MAC threshold: slower (rayon overhead + CPU quota).
- Transposed-K attention scores: slower than hsum dot version, reverted.
- target-cpu=native alone: ~+4% inference, ~0 training, within noise.
- Profile (100 steps): sgemm_nn 32%, tn 18%, nt 17%, attn fwd+bwd 23%, rest small.
  Muon = 88 matrices x 5 Newton-Schulz x 3 GEMMs = 1320 small GEMMs/step, inside sgemm totals.
  Remaining: Muon batched/symmetric NS, GQA-fused attention, canon/gate vectorization.

## RL: GRPO-lite
`gpt-rust rl --loadCheckpoint=sft.bin --tokenizerPath=tok.json --trainingFile=data.txt
  --numSteps=100 --batchSize=8 --rlGroup=8 --rlEpochs=2 --lr=0.0001
  --rlClip=0.2 --rlKl=0.01 --rlTemp=1.0 --reward=format|exact|contains --savePath=rl.bin`

Group sampling per prompt, advantage (r-mean)/std in group, PPO-clipped surrogate
(ratio vs behaviour logp, clip 0.2), KL penalty to frozen reference copy
(surrogate gradient beta*(p-p_ref), k1 KL estimate logged), reward/KL/length logging,
greedy held-out eval before/after. No value network (GRPO). Reward hooks:
`format` = structured SHOW/CHAPTERS/KEEP/SAY field match + format bonuses - length penalty;
`exact`, `contains` generic. Prompts split on `=>` (fallback: half/half).

Verified on patterns-agent SFT (seed 42, 100 held-out prompts):
greedy reward 0.4984 -> 0.9207 (+0.422), sampled reward 0.45 -> 0.92, KL est 0.66,
12s for 100 steps. Checkpoint: `../patterns-agent-rl.bin`, same format, loadable by inference/eval/quantize.
Limits: on-policy only, text-computable rewards, lr sensitive (5e-4 diverged, 1e-4 works),
behaviour logp at sampling temperature (exact ratio at temp=1).

## Round 2: parallel Muon + GQA-fused attention; harder GRPO task

Training 300 steps, batch 16x96, Muon, seed 42, interleaved:
- before (round-1 binary): 58.99 / 59.45 / 59.24 ms/step, val_ce 1.0980
- after: 50.17 / 50.12 / 51.30 ms/step (~30.4k tok/s, -15% time), val_ce 1.0981
- attribution (300 steps x2): both off 61.25/61.28, Muon-parallel only 53.52/53.91,
  GQA-attn only 58.38/59.03, both on 50.30/50.65 ms/step.
- loss trajectory: ce@100 1.1190 vs 1.1200 before, ce@300 ~1.097, val 1.0981 vs 1.0980.
- tests: 14/14 pass (incl. muon_ns5 equivalence, numeric reward).

What changed:
- `src/model.rs` step_muon: Adam spans first, then Muon matrices in parallel across
  rayon (88 independent matrices, thread-local workspaces, per-matrix math unchanged;
  GPT_MUON_PAR=0 disables). This was the win (-12%): coarse tasks beat splitting GEMMs.
- `src/kernels.rs` attn_gqa2_fwd/bwd: group-2 Q heads share KV head (hd=16 AVX-512):
  K/V loaded once, backward one dk/dv RMW instead of two (-4%; GPT_ATTN_OLD=1 disables).
- Fused symmetric Newton-Schulz (`muon_ns5`, syrk half-MACs, GPT_MUON_FUSED=1):
  implemented + equivalence-tested but measured SLOWER (59 -> ~85 ms/step) than the
  register-blocked GEMM path at r=32..64 (dot version hsum-bound; blocked version
  single-accumulator latency + axpy RMW). Kept opt-in, default off. Honest negative.
- GRPO harder task merged from the GRPO budget example (see [examples/grpo_budget/RESULTS.md](examples/grpo_budget/RESULTS.md)):
  numeric reward (exact LEFT 1.0 + STEP 0.1 + format 0.05), --rlEvalFile held-out,
  --rlAdvStd flag. Budget subtraction SFT exact 10.0% -> best GRPO (nostd, lr2e-4)
  12.5% greedy but sampled reward down: noise, not a reliable win. No collapse/hacking.
  Checkpoints kept in ../gpt-rust-grpo-work/grpo_budget/*.bin (not copied, 16MB each).

## Dense vs MoE at ~1M scale (patterns-tools, embd96 L4, 1500 steps, seed 42)

| config | params | active MLP | val_ce@1200 | train tok/s | inf tok/s |
|---|---|---|---|---|---|
| MoE E4 top1 inner384 | 1.92M | 2 | 0.3820 | 13,431 | 4,702 |
| dense inner768 (active-matched) | 1.03M | 2 | 0.3723 | 14,543 | 5,268 |
| dense inner1536 (total-matched) | 1.92M | 4 | 0.3753 | 8,434 | 2,704 |
| MoE E2 top1 inner384 | 1.03M | 2 | 0.3783 | 13,089 | 4,836 |
| dense inner384 | 0.59M | 1 | 0.3797 | 22,803 | 8,326 |

MoE does not help at this scale: active-matched dense wins val loss with half
the params, faster train+inference. Even 0.59M dense nearly matches MoE4.
Dense is now the default (n_experts=1, top_k=0); `--dense=true` forces it
(no router/aux/z loss), MoE remains opt-in via --n_experts/--top_k.
Old MoE checkpoints still loaded then (config stored in checkpoint); legacy formats ≤ `4.2-gpt` have since been dropped.
AVX-512 SwiGLU fwd/bwd: act kernels 0.686s -> 0.406s per 200 steps,
training 47.5 -> ~44 ms/step, val identical (0.5199).

## Architecture ablation: structured vs prose (why defaults differ by use)

Structured tool-calling data (patterns-tools, dense embd96 L4 inner768, 1500 steps,
seed 42, val_ce@1200, baseline 0.3723, noise ±0.002):
embedNorm -0.0058, MTP(0.2) -0.0038, combined+qkNorm-off 0.3633 (-0.0090);
canonConv +0.0044, unetSkip +0.0030, valueResidual +0.0049, x0Residual +0.0076,
slidingWindow +0.0118 (all hurt), attnGate/logitCap/qkNorm/tieWeights noise.
Replicated embedNorm/MTP on seed 43.

HOWTO prose/drama + algorithmic recall ablation (different data, opposite result):
canonConv -0.117, embedNorm -0.097, attnGate=head -0.042, slidingWindow -0.055,
unetSkip -0.002, all-v4 combined -0.239; canon+gate+embedNorm+WSD together
took algo recall 36% -> 100% (synergy).

Conclusion for both uses: dense default; embedNorm + MTP default on (help both,
MTP training-only); MoE/canon/gates kept behind flags — enable for
prose/general LM, leave off for structured/tool-calling.
U-Net skip, value/x0 residuals and sliding-window attention were then
REMOVED entirely: negligible-or-negative in both ablations (unet -0.002
prose/+0.003 structured, residuals +0.005/+0.008 structured, window -0.055
prose but +0.012 structured and breaks recall beyond the window).
Flags/config/kernels deleted; checkpoints were then 4.1-gpt / 4.1-gpt-q8|q4
(legacy with those features off migrated, with them on rejected). Since
superseded: only `5.0-gpt` / `5.0-gpt-q8|q4` load today.

## Long context (4k): GQA-fused decode, Q8 KV, chunked prefill, RoPE scaling

Config: dense embd96 L4 nh4 nkv2 hd24 inner768 (mlpMult=8), vocab384
(patterns-tools tokenizer/data), 1,042,560 params. AMD EPYC AVX-512,
4 vCPU / ~1.5-core quota. Bench method (`bench-ctx`): prefill ctx−128
prompt tokens (timed separately), then 127 greedy decode steps at
positions ctx−128..ctx−2 (steady decode near full context). Legacy =
pre-change loop (per-Q-head, scores/exps arrays, shared KV re-read grp=2
times; `--fusedAttn=false --prefillChunk=1`, greedy output verified
identical to the pre-change binary). Two runs each; ranges shown.
Prefill GEMMs may use rayon row-split (existing ≥8M-MAC threshold);
decode is single-token/single-thread.

Baseline train at blockSize=4096 (stream, batch1): 7.69 s/step,
533 tok/s, ce 6.08→5.40 in 2 steps. Training attention at hd24 is not
the hd16 GQA-fused training kernel; 4k training is attention-bound.

| ctx | legacy decode tok/s | fused f32 decode | fused q8 decode | legacy prefill tok/s | chunked prefill f32 | chunked prefill q8 |
|---|---|---|---|---|---|---|
| 512 | 4085–4139 | 4643–4711 (+15%) | 3735–3819 | 6050–6347 | 14543–17351 | 10909–11223 |
| 1024 | 2430–2435 | 2902–2938 (+20%) | 2432–2459 | 2968–4063 | 7383–10280 | 5893–5953 |
| 2048 | 1321–1325 | 1624–1662 (+25%) | 1302–1336 | 2410–2422 | 3759–6168 | 2975–3034 |
| 4096 | 656–671 | 811–869 (+24%) | 685–712 | 1289–1292 | 1826–3536 | 1414–1508 |

(Chunked-prefill range spans per-query online-softmax attention vs the
final GEMM-form attention `scores=QK^T, out=PV` per head, default on,
`GPT_PREFILL_GEMM=0` disables: 3536 vs 1830 tok/s at ctx4096, i.e.
2.7× decode-only prefill. Greedy hash identical in all modes.)

What changed:
- **GQA-fused decode attention (default on)**: per KV head, K/V rows read
  once for the Q-head group; context tiled in 64-token blocks with online
  softmax (running max/sum, rescaled accumulators) — no scores/exps
  arrays sized by context. hd24 dot/axpy/scale kernels are 16+8 AVX-512
  (no scalar tail). `--fusedAttn=false` or `GPT_FUSED_ATTN=0` restores
  the legacy loop for A/B. Also used by the quantized model's decode.
- **Q8 KV cache (`--kvCache=q8`, opt-in)**: per-token/per-KV-head scales,
  i8 K/V, dequantised on the fly in attention (AVX-512 `pmovsxbd`).
  Memory: f32 `2·L·block·kv_dim·4` = 6,291,456 B at block4096;
  q8 `2·L·block·kv_dim + 2·L·block·n_kv_head·4` = 1,835,008 B (3.43×
  smaller; formula == actual allocated bytes, asserted in tests).
  Drift at ctx4096 (lockstep vs f32, 65 greedy steps): max |Δlogit|
  0.00024, mean 0.000055, argmax agreement 65/65, greedy hash identical.
  **But slower than fused f32 at every ctx here** (685–712 vs 811–869
  tok/s at 4096): at embd96/4k the f32 KV (6 MB) is cache-resident, so
  dequant cost beats the bandwidth saving. Kept opt-in for memory;
  expect it to win only when KV no longer fits cache (much larger
  model/context). Quantized-weight models still use an f32 KV cache.
- **Chunked prefill (default `--prefillChunk=256`)**: batched GEMM
  forward over prompt chunks writing K/V into the cache; only the last
  position's logits are computed. Falls back to decode-step prefill for
  canon-conv models (per-token ring state) or `--prefillChunk=1`.
  Parity vs decode-only prefill is unit-tested (f32 + q8).
- **RoPE scaling**: config fields `rope_scale` (serde default 1.0) +
  `rope_interp`; `--ropeScale=s` = NTK-aware theta scaling
  (10000 → 10000·s^(hd/(hd−2)); s=8, hd24 → theta 96647),
  `--ropeScale=s --ropeInterp=true` = position interpolation (pos/s).
  Tables are sized `block_size`. `--ctxSize=N` overrides block_size on
  load (with optional rope flags) to extend a short-context checkpoint.
  Checkpoints then: default RoPE saved exact `4.1-gpt`/`4.1-gpt-q8|q4`
  wire format; non-default RoPE saved `4.2-*`; both loaded (4.1 migrated).
  Since superseded by the single `5.0-gpt` format.
- **MQA (`--n_kv_head=1`, config only)**: same 512-context training
  (200 steps, batch2, seed42, stream): val_ce 1.5132 vs GQA2 1.6655 —
  single short run, init/RNG stream differ with param count
  (1,024,128 vs 1,042,560), so treat as "no quality loss observed",
  not a win. Decode at ctx4096: 919 vs 855 tok/s (+7%), KV bytes halved
  (3,145,728 f32; 917,504 q8). MQA+q8 decode 688 tok/s (same q8 caveat).

RoPE extrapolation (model trained at block512, 200 steps, val_ce 1.6655;
`bench-ctx --benchEval=true --ctxSize=4096`, CE by position bucket over a
4096-token stream of patterns-tools text):

| pos bucket | unscaled | NTK s=8 | NTK s=4 | PI s=8 |
|---|---|---|---|---|
| 0–512 | 1.697 | 1.758 | 1.730 | 2.115 |
| 512–1024 | 1.731 | 1.770 | 1.750 | 2.116 |
| 1024–2048 | 1.808 | 1.819 | 1.811 | 2.053 |
| 2048–4096 | 1.966 | 1.990 | 1.972 | 2.133 |

Honest read: unscaled RoPE already extrapolates gracefully on this
weak-long-range-dependence stream; NTK slightly hurts (short positions
pay, long positions gain nothing), PI is flat across buckets but much
worse absolutely (position-resolution loss, no fine-tuning). Scaling is
kept opt-in, **not** default. A synthetic needle-recall attempt
(secret-code word + filler, block512, 300 steps, val_ce 0.029) did not
learn greedy recall even at short filler (0/8; answer-token signal too
diluted by filler prediction), so no recall claim is made — the CE
buckets above are the extrapolation evidence, and they are weak
evidence because this stream has little long-range dependence.

### Honest limits (1M context is not reachable with this design)
- KV memory scales linearly and is fully resident: at block=1M this
  config needs 1.54 GB f32 KV (448 MB q8; MQA 768/224 MB), plus RoPE
  tables 96 MB. No paging, eviction, sliding window (removed earlier),
  or sparse attention.
- Decode is O(ctx) per token with no approximation: at 1M, attention is
  ~768M MAC + 1.54 GB KV read per token → order 10 tok/s ceiling on
  this CPU even fused/q8. Prefill is O(ctx²): ~384 TMAC of attention at
  1M → hours. Training at 1M is out of the question (7.7 s/step already
  at 4k batch1; attention activations scale quadratically).
- Chunked-prefill GEMM scores buffer is chunk×ctx f32 (256×4096 = 4 MB
  here; 256×1M would be 1 GB — shrink `--prefillChunk` at huge ctx).
- Practical envelope after this round: 4k context comfortable
  (~850 decode tok/s, ~3.5k prefill tok/s, 6 MB KV), 16–64k plausible
  with q8 KV + MQA + NTK and patience; 1M needs a different design
  (sparse/sliding attention, KV paging/quantisation to 4-bit or less,
  and probably a GPU).
