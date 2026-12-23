# `gpt-rust` — Architecture, Ablations & Benchmarks

> Historical benchmark record: the v2–v4 architecture/ablation results below
> are as measured then and kept as evidence. Current defaults and formats
> have since changed (dense default, embedNorm + MTP on, syntax
> pre-tokenization, byte-fallback BPE with registrable specials, single
> `5.0-gpt` checkpoint format, audio subcommands) — README/USAGE are the
> current-state docs.

A zero-Python, pure-Rust LLM training, evaluation, quantization, and inference engine engineered from scratch for maximum capability **per parameter, per byte, and per CPU second** across drama, narrative prose, real source code, and algorithmic retrieval tasks.

v4 built directly on v2 (hand-tuned `AVX-512F`/`AVX2+FMA`/Scalar SIMD, fast `BinaryHeap` BPE, GQA/RoPE/SwiGLU/MoE) and v3 (ReLU², DeepSeek-V3 aux-free sigmoid MoE, logit soft-capping, Muon optimizer, standalone Q8 VNNI + Q4 AVX2 quantization) with these architecture & training upgrades:

| v4 Feature | Flag | Purpose | Deployed Cost |
|---|---|---|---|
| **Canon-A + Canon-C** (`k=4` causal depthwise Conv1d on `ln1`/`ln2`, zero-init residual `y = x + Σ w_j·x_{t-j}`) | `--canonConv=4` | Instant local n-gram mixing prior to Attention and MLP/MoE; O(1) ring buffer during KV-cache decode | +0.5–1% params, ~0–4% runtime |
| **Gated Attention (SDPA Output Gate)** | `--attnGate=head\|full` | Learnable input-dependent `sigmoid(W·ln1 + b)` gate (`b` init `+1.0`) suppressing attention sinks and sharpening sparse retrieval | `head`: +4 floats/token/layer (+0.5% params); `full`: +`d` |
| **Embedding RMSNorm** | `--embedNorm=true` | Pre-`x₀` RMSNorm on token embeddings; conditions residual scale and Q/K/V projections | `+d` params (`+64`!) |
| **Multi-Token Prediction (MTP) Aux Head** | `--mtpWeight=0.2` | Training-only 1-step `t+2` lookahead head (`u = ln_f[t] + wte[tok[t+1]]`) | **0 bytes at Q8/Q4 deployment** |
| **Warmup-Stable-Decay (WSD) + Grad Accum** | `--lrSchedule=wsd --decayFrac=0.25 --gradAccum=N` | Holds peak LR across the middle plateau before cosine annealing, accelerating phase transitions & grokking | 0 params |

Checkpoint compatibility (current): only `5.0-gpt` / `5.0-gpt-q8|q4` load.
Legacy formats (≤ `4.2-gpt`, including the `4.1-gpt` era below) were dropped
and are rejected with a clear message — retrain, or use an older build.
U-Net skip, value/x0 residuals, and sliding-window attention were likewise
removed after ablation showed no benefit worth keeping.

---

## Project Layout

```text
gpt-rust/
├── README.md            # Overview, quickstart, feature guidance
├── USAGE.md             # Practical usage guide
├── HOWTO.md             # This guide: architecture, ablations, benchmarks
├── OPTIMIZATION-RL.md   # Optimization + GRPO notes
├── Cargo.toml           # release: opt-level=3, lto=true, codegen-units=1, panic="abort"
├── examples/            # tokenizer_ab, grpo_budget, audio_tools
└── src/
    ├── kernels.rs       # AVX-512/VNNI, AVX2+FMA & scalar kernels
    ├── tokenizer.rs     # Byte-fallback BPE, specials, pre-tokenization
    ├── model.rs         # Transformer, MTP, Canon, AttnGate, MoE, Muon, 5.0-gpt
    ├── quant.rs         # Q8/Q4 quantized inference
    ├── rl.rs            # GRPO reinforcement learning
    ├── mel.rs           # Hand-written WAV/FFT/log-mel front-end
    ├── audio.rs         # Voice -> tool call (mel prefix embeddings)
    └── main.rs          # CLI (train-tokenizer, train, eval, quantize, inference,
                         #      rl, bench-ctx, audio-train/eval/infer)
```

---

## Build & Verify

```bash

# Build optimized release binary (0 warnings)
cargo build --release

# Run unit tests (31: grad checks, KV-cache parity, tokenizer, mel, ...)
# across all 3 SIMD dispatch tiers:
cargo test --release
GPT_SIMD=avx2 cargo test --release
GPT_SIMD=scalar cargo test --release
```

Tests pass across `AVX-512F+VNNI`, `AVX2+FMA`, and `Scalar`, with **0 compiler warnings**.

---

## Quick Start

```bash
BIN=./target/release/gpt-rust

# 1. Train a BPE tokenizer
$BIN train-tokenizer --trainingFile=data.txt --tokenizer=tok.json --vocabSize=512

# 2. Train recommended v4 Fine-Grained MoE (2L d=64, 1 shared + 7 sparse top-2)
$BIN train \
  --trainingFile=data.txt --tokenizer=tok.json --stream=true \
  --n_embd=64 --n_head=4 --n_kv_head=2 --n_layer=2 \
  --blockSize=64 --batchSize=16 --numSteps=1200 --seed=42 \
  --n_experts=8 --top_k=2 --mlpMult=2.0 --mlpAct=relu2 \
  --moeGate=sigmoid --biasGamma=0.005 \
  --canonConv=4 --attnGate=head --embedNorm=true \
  --opt=muon --lr=0.008 --muonLr=0.025 \
  --lrSchedule=wsd --decayFrac=0.25 --warmup=0.05 --wd=0.01 --zLoss=0.001 \
  --savePath=model_v4.bin

# 3. Quantize to Q8 (near-lossless, VNNI accelerated) or Q4 (tiny footprint, AVX2)
$BIN quantize --loadCheckpoint=model_v4.bin --savePath=model_v4_q8.bin --bits=8
$BIN quantize --loadCheckpoint=model_v4.bin --savePath=model_v4_q4.bin --bits=4

# 4. Evaluate (auto-detects FP32 / Q8 / Q4)
$BIN eval --loadCheckpoint=model_v4_q8.bin --trainingFile=data.txt --tokenizer=tok.json --stream=true

# 5. Fast KV-cache text generation
$BIN inference --loadCheckpoint=model_v4_q8.bin --tokenizer=tok.json \
  --prompt="The king " --numSamples=4 --genLength=64 --temp=0.75 --topP=0.9
```

For deeper dense models (e.g., `4L d=64` on smaller datasets or code), swap `--n_experts=1 --top_k=0 --mlpMult=4.0 --n_layer=4 --lr=0.01 --muonLr=0.035`.

> **Note:** U-Net skip, value/x0 residuals and sliding-window attention were
> removed (see README). Historical ablation rows below that mention them are
> kept as the evidence record; the flags no longer exist.

---

## Benchmarks (Single-Core Ice Lake Xeon, AVX-512F + VNNI)

### 1. v4 Feature Ablations (`shakespeare.txt` 1.1 MB, `v=512`, `bs=16`, `block=64`)

**`4L d=64 Dense ReLU² m=4` (400 steps, baseline `213,702` params):**

| Run | Extra Params | `val_ce` | Δ vs v3 | PPL | BPB | Time | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `D0` v3 Base | — | 3.6129 | — | 37.08 | 2.728 | 12.75s | 32,133 |
| `D1` **`+ canonConv=4`** | +2,048 | **3.4957** | **−0.1172** | 32.97 | 2.640 | 13.43s | 30,499 |
| `D5` **`+ embedNorm`** | **+64** | **3.5162** | **−0.0967** | 33.66 | 2.655 | 12.86s | 31,843 |
| `D6` `+ attnWindow=16 / G=2` | 0 | 3.5581 | −0.0548 | 35.10 | 2.687 | **12.32s** | **33,246** |
| `D2` `+ attnGate=head` | +1,040 | 3.5706 | −0.0423 | 35.54 | 2.697 | 13.71s | 29,864 |
| `D8` `+ lrSchedule=wsd (0.25)` | 0 | 3.5820 | −0.0309 | 35.95 | 2.705 | 12.55s | 32,639 |
| `D3` `+ attnGate=full` | +16,640 | 3.6020 | −0.0109 | 36.67 | 2.720 | 14.75s | 27,772 |
| `D4` `+ unetSkip` | +2 | 3.6108 | −0.0021 | 37.00 | 2.727 | 12.69s | 32,282 |
| `D7` `+ mtpWeight=0.2` | +4,096* | 3.6538 | +0.0409 | 38.62 | 2.759 | 13.75s | 29,792 |
| `D9` `canon + gateH + unet` | +3,090 | **3.4315** | **−0.1814** | 30.92 | 2.591 | 13.39s | 30,594 |
| `D10` `canon + gateF + unet` | +18,690 | **3.4208** | **−0.1921** | 30.59 | 2.583 | 14.55s | 28,144 |
| `D11` All v4 (`head`, `mtp`, `wsd`) | +7,250 | **3.3736** | **−0.2393** | **29.18** | **2.548** | 15.51s | 26,403 |

*\*MTP projection is training-only and excluded from Q8/Q4 deployment checkpoints.*

**`2L d=64 Fine-Grained MoE 1+7 ReLU² m=2` (450 steps, baseline `320,770` params):**

| Run | Extra Params | `val_ce` | Δ vs v3 | PPL | BPB | `moe_cv` | Time | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0` v3 Base | — | 3.5781 | — | 35.81 | 2.702 | 0.019 | 11.32s | 40,690 |
| `M1` **`+ canonConv=4`** | +1,024 | **3.4387** | **−0.1394** | 31.15 | 2.597 | 0.033 | 10.86s | 42,414 |
| `M4` **`+ embedNorm`** | **+64** | **3.4913** | **−0.0868** | 32.83 | 2.637 | 0.020 | **10.53s** | **43,755** |
| `M6` **`+ lrSchedule=wsd (0.25)`** | 0 | **3.4951** | **−0.0830** | 32.95 | 2.640 | 0.021 | 10.68s | 43,129 |
| `M2` `+ attnGate=head` | +520 | 3.5637 | −0.0144 | 35.30 | 2.691 | 0.026 | 10.73s | 42,952 |
| `M5` `+ mtpWeight=0.2` | +4,096* | 3.5685 | −0.0096 | 35.46 | 2.695 | 0.022 | 11.62s | 39,674 |
| `M3` `+ attnGate=full` | +8,320 | 3.5685 | −0.0096 | 35.46 | 2.695 | 0.018 | 11.22s | 41,053 |
| `M8` `canon + gateF + embedNorm` | +9,408 | **3.3538** | **−0.2243** | **28.61** | **2.533** | **0.010** | 12.35s | 37,300 |

---

### 2. Multi-Domain Generalization Proof (Drama, Prose, Real Source Code, Algorithmic Recall)

Every architecture was trained identically across **four completely different domains** (`seed=42`, same step count per domain):

| Domain | `v2` `2L64` SwiGLU MoE 1+3 | `v3` `2L64` ReLU² MoE 1+7 | **`v4` `2L64` MoE 1+7** | **`v4` `4L64` Dense** | `v4` `4L64` Hybrid W16/G2 |
|---|---:|---:|---:|---:|---:|
| **Shakespeare** (1.1 MB drama, 450 st) | 3.5943 (PPL 36.39) | 3.5781 (PPL 35.81) | **3.3472** (PPL **28.42**, `cv=0.010`) | 3.3569 (PPL 28.70) | 3.3641 (PPL 28.91) |
| **Alice in Wonderland** (148 KB prose, 200 st) | 3.4551 (PPL 31.66) | 3.4230 (PPL 30.66) | 3.0211 (PPL 20.51) | 3.0008 (PPL 20.10) | **2.9852** (PPL **19.79**) |
| **Rust Source Code** (309 KB `src/*.rs`, 300 st) | 3.3313 (PPL 27.97) | 3.4307 (PPL 30.90) | 3.0894 (PPL 21.96, `cv=0.007`) | **2.9542** (PPL **19.19**) | 2.9960 (PPL 20.01) |
| **Algo KV-Recall** (char-level `a=7 ... \| ?a=`, 600 st)* | 1.1157 (**10%**) | 0.9986 (**29%**) | **0.8755 (100%!)** | **0.9479 (100%!)** | 1.1161 (**8%**) |

*\*Random chance on digits `0–9` is `10%`. **All-3-query test** (50 unseen lines × 3 queries = **150 greedy `temp=0` lookups**):*
- `v2` `2L64` SwiGLU MoE 1+3 (`420.7k` p): `q1=5/50  q2=5/50  q3=8/50` → **18/150 (12.0%)**
- `v3` `2L64` ReLU² MoE 1+7 (`290.1k` p): `q1=18/50 q2=14/50 q3=13/50` → **45/150 (30.0%)**
- **`v4` `2L64` MoE 1+7** (`291.7k` p, −31% params vs v2): **`q1=50/50 q2=50/50 q3=50/50` → 150/150 (100.0%)**
- **`v4` `4L64` Dense** (`186.2k` p, 2.26× smaller than v2): **`q1=50/50 q2=50/50 q3=50/50` → 150/150 (100.0%)**

**Why did v4 hit 100% while Hybrid W16/G2 got 8%?**
1. Causal ablation on `algo.txt` (600 st, 50 unseen prompts) shows **true synergy**, not a single-feature trick: `v3_base` 36%, `+canon_k4` 38%, `+attnGate_head` 36%, `+embedNorm` 34%, `+wsd` 30% — **all four together** snap cleanly through the induction phase transition to **100.0%**.
2. `window=16` drops recall to `8%` because bindings can lie >16 tokens before `?k=`, proving full global attention (or a window exceeding max recall distance) is essential for general-purpose retrieval.

---

### 3. ~34s Full Shakespeare Hero Showdown (`v=512`, `bs=16`, `block=64`, FP32 / Q8 / Q4)

| Model | Format | Size | Params | `val_ce` | PPL | BPB | `moe_cv` | Eval tok/s | Gen tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hero_v2` (2L64 SwiGLU MoE 1+3) | FP32 | 5.29 MB | 451,328 | 3.3466 | 28.41 | 2.527 | — | 31,509 | 15,236 |
| `hero_v2` | Q8 | 487.0 KB | 451,328 | 3.3461 | 28.40 | 2.527 | — | 26,760 | 20,938 |
| `hero_v2` | Q4 | 278.7 KB | 451,328 | 3.3787 | 29.33 | 2.551 | — | 14,453 | 14,932 |
| `hero_v3_den` (2L64 ReLU² m=6) | FP32 | 1.83 MB | 156,036 | 3.3030 | 27.19 | 2.494 | 0.000 | 74,688 | 49,246 |
| `hero_v3_den` | Q8 | 168.5 KB | 156,036 | 3.3041 | 27.22 | 2.495 | 0.000 | 47,719 | 38,838 |
| `hero_v3_moe8` (2L64 ReLU² MoE 1+7) | FP32 | 3.76 MB | 320,770 | 3.2641 | 26.16 | 2.465 | 0.005 | 56,177 | 35,921 |
| `hero_v3_moe8` | Q8 | 347.7 KB | 320,770 | 3.2639 | 26.15 | 2.465 | 0.005 | 44,351 | 37,796 |
| **`hero_v4_moe8_gH`** (`+C+GH+EN+WSD`) | FP32 | 3.78 MB | 322,378 | **3.2000** | **24.53** | **2.417** | **0.005** | **53,756** | **41,600** |
| **`hero_v4_moe8_gH`** | **Q8** | **352.7 KB** | 322,378 | **3.1990** | **24.51** | **2.416** | **0.005** | **39,505** | **35,110** |
| **`hero_v4_moe8_gH`** | **Q4** | **203.7 KB** | 322,378 | **3.2255** | **25.17** | **2.436** | **0.005** | **27,084** | 19,980 |
| `hero_v4_moe8_gF` (`+C+GF+EN+WSD`) | FP32 | 3.87 MB | 330,178 | 3.2011 | 24.56 | 2.417 | 0.005 | 49,960 | 38,660 |
| `hero_v4_moe8_gF` | Q8 | 361.6 KB | 330,178 | 3.2017 | 24.58 | 2.418 | 0.005 | 40,040 | 31,279 |
| `hero_v4_4L64_den` (`+C+GH+EN+UN+WSD`) | FP32 | 2.54 MB | 216,856 | 3.2674 | 26.24 | 2.468 | 0.000 | 46,454 | 33,963 |
| `hero_v4_4L64_den` | Q8 | 242.0 KB | 216,856 | 3.2682 | 26.26 | 2.468 | 0.000 | 30,079 | 28,424 |
| `hero_v4_4L64_den` | Q4 | **143.3 KB** | 216,856 | 3.3000 | 27.11 | 2.492 | 0.000 | 19,967 | 15,848 |
| `hero_v4_4L128_moe8` (2L128 MoE 1+7) | FP32 | 14.28 MB | 1,218,186 | 3.3895 | 29.65 | 2.560 | 0.006 | 21,837 | 7,671 |
| `hero_v4_4L128_moe8` | Q8 | 1.26 MB | 1,218,186 | 3.3901 | 29.67 | 2.560 | 0.006 | 26,769 | **24,285** |

**Key headlines:**
- **`hero_v4_moe8_gH` Q8** (`352.7 KB`, **`15.0×` smaller** than v2 FP32 `5.29 MB`) delivers **`val_ce = 3.1990` (PPL `24.51`, BPB `2.416`)** — **`−0.1471 CE`** vs `hero_v2`, **`−0.0649 CE`** vs `hero_v3_moe8`, and **`2.30×` faster** generation than `hero_v2` FP32.
- Even **4-bit Q4** (`203.7 KB`, **`26.0×` smaller** than `hero_v2`) scores **`3.2255`**, beating **32-bit FP32 v3 (`3.2641`)** and **FP32 v2 (`3.3466`)**!
- On the larger **`2L128 MoE 1+7`** (`1.22M` params), **Q8 (`1.26 MB`) runs `3.17×` faster than FP32** (`7,671 → 24,285 gen tok/s`) with only `+0.0006 CE`.

### Cross-Tier SIMD Parity (`hero_v4_moe8_gH`, 25,599 val tokens)

| Format | `GPT_SIMD=avx512` | `GPT_SIMD=avx2` | `GPT_SIMD=scalar` |
|---|---|---|---|
| **Q8 (`4.0-gpt-q8`)** | `3.1990` (44,535 tok/s) | `3.1990` (19,734 tok/s) | `3.1990` (16,531 tok/s) |
| **Q4 (`4.0-gpt-q4`)** | `3.2255` (27,870 tok/s) | `3.2255` (30,307 tok/s) | `3.2255` (5,190 tok/s) |

Bit-consistent to 4 decimal places across all 3 SIMD tiers.

### Backward Compatibility Verified (historical — legacy loaders since dropped)

> These formats no longer load in current builds (only `5.0-gpt` /
> `5.0-gpt-q8|q4`); kept as the record of the v4-era verification.

| Checkpoint | Format | `val_ce` | PPL |
|---|---|---:|---:|
| `/tmp/bench_data/base_shake.bin` | `v1.0-gpt` | 4.9845 | 146.14 |
| `/tmp/bench_data/new_shake_best.bin` | `v2.0-gpt` | 3.2209 | 25.05 |
| `/tmp/bench_data/hero_v3_moe8.bin` | `v3.0-gpt` | 3.2641 | 26.16 |
| `/tmp/bench_data/hero_v3_moe8_q8.bin` | `3.0-gpt-q8` | 3.2639 | 26.15 |

---

## Sample Output (`hero_v4_moe8_gH_q8.bin`, 352.7 KB, `temp=0.75, top_p=0.9`)

```text
sample  1: [The king ]in that bound service of our hands?
sample  2: [The king ]of all Romeo, and clamentens before:
sample  3: [The king ]and bate and victory cheer,
sample  4: [The king ]in the turn cost, because in accusation
```

---

## Complete CLI Reference

- **Subcommands:** `train-tokenizer`, `train`, `eval`, `quantize`, `inference`, `rl`, `bench-ctx`, `audio-train`, `audio-eval`, `audio-infer` (full reference: USAGE.md)
- **Long context:** `--kvCache=f32|q8|both`, `--fusedAttn=true|false` (env `GPT_FUSED_ATTN=0`), `--prefillChunk=256`, `--ropeScale=1.0` (NTK), `--ropeInterp=false` (position interpolation), `--ctxSize=0` (override block_size on load). At embd96 L4, ctx4096: fused decode ~850 tok/s (+24% vs legacy), chunked prefill ~3.5k tok/s (2.7× decode-only), Q8 KV 1.84 MB vs 6.29 MB f32 but slower decode here (memory opt-in). Full table + RoPE/MQA results + honest 1M limits in OPTIMIZATION-RL.md.
- **Model:** `--n_embd`, `--n_head`, `--n_kv_head`, `--n_layer`, `--blockSize`, `--rmsnormGamma`, `--qkNorm`, `--tieWeights`
- **MoE & MLP:** `--n_experts`, `--top_k`, `--mlpMult`, `--mlpAct=swiglu|relu2`, `--moeGate=softmax|sigmoid`, `--biasGamma`, `--auxLoss`, `--zLoss`, `--routerGrad`
- **Architecture options:** `--logitCap`, `--canonConv=0|4`, `--attnGate=none|head|full`, `--embedNorm` (default on), `--mtpWeight` (default 0.2)
- **Optimizer & Schedule:** `--opt=adamw|muon`, `--lr`, `--muonLr` (`0` = auto `3×`), `--muonMom`, `--ema`, `--numSteps`, `--batchSize`, `--gradAccum`, `--lrSchedule=cosine|linear|wsd`, `--warmup`, `--decayFrac`, `--beta1`, `--beta2`, `--wd`, `--gradClip`, `--stream`
- **Quantization:** `--bits=8|4` (with `quantize`), auto-detected in `eval` and `inference`
- **Runtime Override:** `GPT_SIMD=avx512|avx2|scalar`
