# `gpt-rust` — Usage Guide

A practical, step-by-step guide to building, running, training, evaluating, and quantizing models with `gpt-rust`.

> For architecture ablations, multi-domain benchmarks, and SIMD internals, see **`HOWTO.md`**.

---

## Table of Contents

1. [What's in This Package](#1-whats-in-this-package)
2. [Requirements & Build](#2-requirements--build)
3. [Run a Checkpoint](#3-run-a-checkpoint)
4. [Train Your Own Model (End-to-End)](#4-train-your-own-model-end-to-end)
5. [Recommended Presets](#5-recommended-presets)
6. [Quantize, Evaluate & Generate](#6-quantize-evaluate--generate)
7. [Resume, Checkpoints & Logging](#7-resume-checkpoints--logging)
8. [Complete CLI Flag Reference](#8-complete-cli-flag-reference)
9. [Choosing the Right Flags & Common Gotchas](#9-choosing-the-right-flags--common-gotchas)
10. [Runtime SIMD Control & Tests](#10-runtime-simd-control--tests)

---

## 1. What's in This Package

```text
gpt-rust/
├── README.md                        # Overview, quickstart, feature guidance
├── USAGE.md                         # This guide
├── HOWTO.md                         # Architecture, ablations & benchmarks
├── OPTIMIZATION-RL.md               # Optimization + GRPO notes, honest negatives
├── Cargo.toml / Cargo.lock          # Rust dependencies & release config
├── examples/                        # tokenizer_ab, grpo_budget, audio_tools,
│                                    # multiturn, audio_multiturn
│                                    # (each: data gen, run script, RESULTS.md)
└── src/                             # Complete pure-Rust engine
    ├── kernels.rs                   # AVX-512/VNNI, AVX2+FMA & scalar kernels
    ├── tokenizer.rs                 # Byte-fallback BPE, specials, pre-tokenization
    ├── model.rs                     # Transformer, Muon/AdamW, 5.0-gpt checkpoints
    ├── quant.rs                     # Q8/Q4 quantized inference engine
    ├── rl.rs                        # GRPO reinforcement learning
    ├── mel.rs                       # Hand-written WAV/FFT/log-mel front-end
    ├── audio.rs                     # Voice -> tool call (mel prefix embeddings) + audio-grpo
    ├── multiturn.rs                 # Multi-turn text agent, <think> traces, mt-grpo
    ├── audiomt.rs                   # Multi-turn audio (spoken turns + tool results)
    └── main.rs                      # CLI entry point
```

---

## 2. Requirements & Build

- **Rust toolchain** (edition 2021; developed/tested with recent stable `rustc`/`cargo`).
- **CPU:** x86-64 with AVX-512F/VNNI or AVX2+FMA recommended; any architecture works via the automatic scalar fallback.

```bash
git clone https://github.com/o-kollar/gpt-rust.git
cd gpt-rust
cargo build --release

# Shortcut variable used throughout this guide
BIN=./target/release/gpt-rust
```

Verify everything builds and passes:

```bash
cargo test --release
```

---

## 3. Run a Checkpoint

No pretrained checkpoints are bundled in this repository (checkpoints are
gitignored). Train one in section 4, or use a checkpoint you already have.
Always pair a checkpoint with the **exact** tokenizer JSON used to train it.

```bash
$BIN inference \
  --loadCheckpoint=model.bin \
  --tokenizer=tok.json \
  --prompt="The king " \
  --numSamples=4 \
  --genLength=64 \
  --temp=0.75 \
  --topP=0.9 \
  --seed=42
```

FP32, Q8 and Q4 checkpoint formats are auto-detected.

---

## 4. Train Your Own Model (End-to-End)

### Step 1 — Prepare a plain-text corpus

Put your UTF-8 text in `data.txt`:
- **Continuous text** (books, articles, plays, source code) → train with `--stream=true`.
- **One item per line** (names, short prompts, key-value records, Q&A lines) → train with `--stream=false`.

### Step 2 — Train a BPE tokenizer

```bash
$BIN train-tokenizer \
  --trainingFile=data.txt \
  --tokenizer=tok.json \
  --vocabSize=512
```

Suggested `--vocabSize`:
- Tiny dataset (< 150 KB): `320`
- Medium dataset (150 KB – 2 MB): `384` – `512`
- Larger dataset (> 2 MB): `512` – `2048`

The minimum is `258`: IDs `0..=255` are reserved for every possible byte,
`256` is `<BOS>`, and `257` is `<EOS>`. Learned BPE merges start at `258`.
This byte fallback makes encoding lossless for unseen UTF-8 (for example
Slovak diacritics or emoji absent from the training corpus). Ordinary
`encode` treats literal `<BOS>` / `<EOS>` text as bytes; special tokens are
only parsed by the explicit `encode_with_special_tokens` API, and merges never
cross a special-token boundary. Old format-v1 tokenizer JSON still loads, but
encoding a byte absent from its original corpus now errors instead of silently
dropping it — retrain the tokenizer to get byte fallback.

Register custom special tokens (for reasoning, tool calls, tool results, …)
when training the tokenizer:

```bash
$BIN train-tokenizer \
  --trainingFile=data.txt \
  --tokenizer=tok.json \
  --vocabSize=768 \
  --specialTokens='<think>,</think>,<tool_call>,</tool_call>,<tool_result>,</tool_result>'
```

`<BOS>` and `<EOS>` are always IDs `256` and `257`; custom specials follow in
the order listed, then learned merges. The flag is comma-separated and can be
repeated, so special-token names cannot contain commas. Put the literal
markers in your training lines — dataset encoding, inference prompts and RL
prompts parse registered specials into their single IDs, BPE merges never cross
them, and normal decoding renders custom specials (only BOS/EOS are skipped),
so generated `<tool_call>…</tool_call>` markup stays visible. In Rust,
`BpeTokenizer::train_with_special_tokens(...)` does the same at training time,
and `register_special_token(name)` appends one to an existing tokenizer
(idempotently) — do that before training a model, since an existing checkpoint
has no embedding row for a newly appended ID.

New tokenizers default to syntax-aware boundary pre-tokenization
(`--preTokenizer=syntax`): BPE merges never cross word/identifier, number,
whitespace, punctuation, or special-token boundaries; a single leading space
may join the following word/number, symbol runs such as `=>` stay together,
decimal/date-like numbers stay together, and structured chunks keep trailing
`(`, `=`, `,` or `)` (`tool(`, `arg=`, `value)`). `--preTokenizer=boundary`
is the stricter variant (digit runs capped at 3, punctuation single), and
`--preTokenizer=none` is legacy whole-segment BPE, mainly for A/B comparisons. The choice is stored
in tokenizer JSON (`pre_tokenizer`) and applied automatically on load. See
[examples/tokenizer_ab](examples/tokenizer_ab/RESULTS.md) for the measured
tradeoff on synthetic tool-calling data.

*(If `--tokenizer=tok.json` does not exist yet during `train`, `gpt-rust` will train one automatically — calling `train-tokenizer` explicitly keeps it reusable and predictable.)*

### Step 3 — Train the model

```bash
$BIN train \
  --trainingFile=data.txt \
  --tokenizer=tok.json \
  --stream=true \
  --n_embd=64 --n_head=4 --n_kv_head=2 --n_layer=2 \
  --blockSize=64 --batchSize=16 --numSteps=1200 --seed=42 \
  --n_experts=8 --top_k=2 --mlpMult=2.0 --mlpAct=relu2 \
  --moeGate=sigmoid --biasGamma=0.005 \
  --canonConv=4 --attnGate=head --embedNorm=true \
  --opt=muon --lr=0.008 --muonLr=0.025 \
  --lrSchedule=wsd --decayFrac=0.25 --warmup=0.05 --wd=0.01 --zLoss=0.001 \
  --logEvery=50 --evalEvery=200 \
  --savePath=my_v4.bin
```

### Step 4 — Quantize for fast, tiny deployment

```bash
# Q8 (recommended): ~10× smaller than FP32, virtually zero quality loss
$BIN quantize --loadCheckpoint=my_v4.bin --savePath=my_v4_q8.bin --bits=8

# Q4 (ultra-compact): ~18× smaller than FP32, small quality trade-off
$BIN quantize --loadCheckpoint=my_v4.bin --savePath=my_v4_q4.bin --bits=4
```

### Step 5 — Evaluate and generate

```bash
# Held-out validation loss (CE), perplexity (PPL), and bits-per-byte (BPB)
$BIN eval \
  --loadCheckpoint=my_v4_q8.bin \
  --trainingFile=data.txt \
  --tokenizer=tok.json \
  --stream=true

# Generate samples
$BIN inference \
  --loadCheckpoint=my_v4_q8.bin \
  --tokenizer=tok.json \
  --prompt="Your prompt " \
  --numSamples=4 --genLength=64 --temp=0.75 --topP=0.9
```

---

## 5. Recommended Presets

> Presets A–D are the measured v4-era prose/code configurations from
> [HOWTO.md](HOWTO.md) (MoE + canon/gate, explicit flags). Current defaults
> differ: dense MLP, embedNorm on, MTP 0.2 — see README's feature table for
> which to enable per use (canon/gates help prose, hurt structured data).

### Preset A — General-Purpose Default (`v4 2L64 MoE 1+7`, ~322k params)
Best quality on medium/larger corpora (~500 KB+) and **100% (150/150)** on algorithmic associative recall.

```bash
$BIN train \
  --trainingFile=data.txt --tokenizer=tok.json --stream=true \
  --n_embd=64 --n_head=4 --n_kv_head=2 --n_layer=2 \
  --blockSize=64 --batchSize=16 --numSteps=1200 --seed=42 \
  --n_experts=8 --top_k=2 --mlpMult=2.0 --mlpAct=relu2 \
  --moeGate=sigmoid --biasGamma=0.005 \
  --canonConv=4 --attnGate=head --embedNorm=true \
  --opt=muon --lr=0.008 --muonLr=0.025 \
  --lrSchedule=wsd --decayFrac=0.25 --warmup=0.05 --wd=0.01 --zLoss=0.001 \
  --savePath=model_moe_v4.bin
```

### Preset B — Small Datasets, Source Code, or Tiniest Model (`v4 4L64 Dense`, ~217k params)
Outperformed MoE on Alice in Wonderland (`148 KB`) and Rust source code (`309 KB`), still **100%** on associative recall, and compresses down to **242 KB Q8 / 143 KB Q4**.

```bash
$BIN train \
  --trainingFile=data.txt --tokenizer=tok.json --stream=true \
  --n_embd=64 --n_head=4 --n_kv_head=2 --n_layer=4 \
  --blockSize=64 --batchSize=16 --numSteps=900 --seed=42 \
  --n_experts=1 --top_k=0 --mlpMult=4.0 --mlpAct=relu2 \
  --canonConv=4 --attnGate=head --embedNorm=true \
  --opt=muon --lr=0.01 --muonLr=0.035 \
  --lrSchedule=wsd --decayFrac=0.25 --warmup=0.05 --wd=0.01 --zLoss=0.001 \
  --savePath=model_dense_v4.bin
```

### Preset C — Line-by-Line / Short Documents (`--stream=false`)
For names, short sentences, or structured recall tasks where each line is an independent example:

```bash
$BIN train \
  --trainingFile=lines.txt --tokenizer=tok.json --stream=false \
  --n_embd=64 --n_head=4 --n_kv_head=2 --n_layer=2 \
  --blockSize=48 --batchSize=16 --numSteps=600 --seed=42 \
  --n_experts=8 --top_k=2 --mlpMult=2.0 --mlpAct=relu2 \
  --moeGate=sigmoid --biasGamma=0.005 \
  --canonConv=4 --attnGate=head --embedNorm=true \
  --opt=muon --lr=0.008 --muonLr=0.025 \
  --lrSchedule=wsd --decayFrac=0.25 --warmup=0.05 --wd=0.01 --zLoss=0.001 \
  --savePath=model_lines_v4.bin
```

### Preset D — Scaling Up (`2L128 MoE 1+7`, ~1.22M params)
For larger corpora and longer training budgets. Always quantize to Q8 afterwards (`1.26 MB`, **3.17× faster** decode than FP32).

```bash
$BIN train \
  --trainingFile=big_data.txt --tokenizer=tok.json --stream=true \
  --n_embd=128 --n_head=4 --n_kv_head=2 --n_layer=2 \
  --blockSize=64 --batchSize=16 --gradAccum=2 --numSteps=2000 --seed=42 \
  --n_experts=8 --top_k=2 --mlpMult=2.0 --mlpAct=relu2 \
  --moeGate=sigmoid --biasGamma=0.005 \
  --canonConv=4 --attnGate=head --embedNorm=true \
  --opt=muon --lr=0.006 --muonLr=0.02 \
  --lrSchedule=wsd --decayFrac=0.25 --warmup=0.05 --wd=0.01 --zLoss=0.001 \
  --savePath=model_128_v4.bin
```

---

## 6. Quantize, Evaluate & Generate

### Quantize
```bash
$BIN quantize --loadCheckpoint=model.bin --savePath=model_q8.bin --bits=8
$BIN quantize --loadCheckpoint=model.bin --savePath=model_q4.bin --bits=4
```
- Accepts current FP32 checkpoints (`5.0-gpt` only; legacy formats were dropped).
- Training-only Multi-Token Prediction (`--mtpWeight`) weights are automatically omitted from quantized files (**0 bytes overhead** at deployment).

### Evaluate
```bash
$BIN eval \
  --loadCheckpoint=model_q8.bin \
  --trainingFile=data.txt \
  --tokenizer=tok.json \
  --stream=true
```
Reports:
- `val_ce` — average cross-entropy loss (lower is better).
- `ppl` — perplexity `exp(val_ce)` (lower is better).
- `bpb` — bits per UTF-8 byte (lower is better; comparable across different tokenizer vocab sizes!).
- `tok/s` — validation throughput.

The validation split uses a **fixed deterministic seed**, so comparing multiple runs on the same `data.txt` is always apples-to-apples. Match `--stream=true|false` to how you trained.

### Inference (Text Generation)
```bash
$BIN inference \
  --loadCheckpoint=model_q8.bin \
  --tokenizer=tok.json \
  --prompt="First Citizen:" \
  --numSamples=4 \
  --genLength=80 \
  --temp=0.75 \
  --topP=0.9 \
  --sampleTopK=0 \
  --seed=42
```
- `--temp=0` → greedy decoding (always picks the highest-probability token).
- `--temp=0.6`–`0.8` + `--topP=0.9` → balanced, coherent output.
- `--temp=1.0+` → more varied / creative (higher risk of gibberish).
- `--sampleTopK=40` → restrict sampling to the top 40 tokens (note: use `--sampleTopK`, **not** `--top_k`, which controls MoE routing!).
- `--genLength=0` → defaults to the model's `block_size`.

---

## 7. Resume, Checkpoints & Logging

- **Periodic saves:** add `--saveEvery=500` to emit `my_v4_step500.bin`, `my_v4_step1000.bin`, etc.
- **Control verbosity:** `--logEvery=50` (training log interval), `--evalEvery=200` (`0` = auto ~5 evals during training + final).
- **Disable final save** (for quick experiments): `--saveOnComplete=false`.
- **Checkpoint format:** only the current `5.0-gpt` FP32 format and `5.0-gpt-q8|q4` quantized formats load. Legacy checkpoint loaders (≤ `4.2-gpt`) were dropped.
- **Resume training** from an existing FP32 checkpoint: pass `--loadCheckpoint=my_v4_step500.bin` alongside your `train` command.

---

## 8. Complete CLI Flag Reference

All flags use **`--key=value`** syntax (with an `=` sign — do not use spaces).

### Subcommands
| Subcommand | Purpose |
|---|---|
| `train-tokenizer` | Train and save a BPE tokenizer JSON |
| `train` | Train a model from scratch (or from `--loadCheckpoint`) |
| `eval` | Evaluate `val_ce`, `ppl`, `bpb` on a held-out split (FP32 / Q8 / Q4) |
| `quantize` | Convert an FP32 checkpoint to standalone Q8 or Q4 |
| `inference` | Fast KV-cache text generation (FP32 / Q8 / Q4) |
| `bench-ctx` | Long-context bench: prefill/decode tok/s at ctx 512–4096, Q8-KV drift (`--kvCache=both`), CE by position bucket (`--benchEval=true`) |
| `rl` (alias `grpo`) | GRPO fine-tune from an SFT checkpoint; rewards `format\|exact\|contains\|numeric\|tool`, flags `--rlGroup/--rlEpochs/--rlClip/--rlKl/--rlTemp/--rlEvalFile/--rlAdvStd` |
| `audio-train` | Train voice -> tool-call model (mel prefix embeddings; see Audio below) |
| `audio-eval` | Evaluate audio model on val + held-out splits of a manifest |
| `audio-infer` | One wav file -> predicted `CALL tool(args)` |
| `audio-grpo` | KL-anchored GRPO on audio model (`--kl=0.01` default; measured flat vs SFT) |
| `mt-train`/`mt-eval`/`mt-grpo`/`mt-infer`/`mt-sample` | Multi-turn text agent with `<think>` traces (see below) |
| `amt-train`/`amt-eval`/`amt-infer` | Multi-turn audio: spoken turns + text tool results |

### Audio commands (voice -> tool call)

Spoken command in, tool call out. Hand-written WAV decode + FFT + log-mel
(80 bins, 25 fps, CMVN) in `src/mel.rs`; mel frames are projected into
prefix embeddings the decoder attends to before generating
`CALL tool(args)`. No extra dependencies; inference is the binary plus
checkpoint + projection file. Audio code is inert unless these subcommands
are used — text training/inference are unchanged.

```bash
# Train (manifest: JSONL with split/text/call/lang/voice/wav; see example)
$BIN audio-train --manifest=data/manifest.jsonl --steps=5000 --batch=16 \
  --lr=0.003 --ckpt=audio_model.bin --proj=audio_proj.bin
# Evaluate val + held-out
$BIN audio-eval --manifest=data/manifest.jsonl \
  --ckpt=audio_model.bin --proj=audio_proj.bin
# Infer one wav (any sample rate/channels; resampled to 16 kHz mono)
$BIN audio-infer --wav=command.wav --ckpt=audio_model.bin --proj=audio_proj.bin
```

Defaults: `--manifest=data/manifest.jsonl`, `--ckpt=audio_model.bin`,
`--proj=audio_proj.bin`, `--steps=3000`, `--batch=16`, `--lr=0.003`.
Model shape is fixed in `src/audio.rs` (embd128, 4 layers, byte vocab 260).
Full example with synthetic EN/SK data generation and measured accuracy:
[examples/audio_tools](examples/audio_tools/RESULTS.md).
`audio-train --think=true` exists for ablation only — measured -10.5 val
exact vs direct CALL; keep it off. `audio-grpo` (KL to frozen SFT,
`--kl=0.01`) measured flat; unanchored GRPO is harmful on prefix models.

### Multi-turn commands

Text agent (`mt-*`): synthetic EN/SK dialogues generated fresh each step;
history + tool results -> `<think>` trace -> `CALL`/`ASK`/`ANSWER`.

```bash
$BIN mt-sample --seed=1
$BIN mt-train --steps=3000 --batch=8 --think=true --ckpt=mt_model_sft.bin
$BIN mt-eval --ckpt=mt_model_sft.bin --think=true
$BIN mt-grpo --steps=250 --prompts=6 --group=8 --kl=0.02 --ckpt=mt_model_sft.bin --out-ckpt=mt_model_grpo.bin
$BIN mt-infer --ckpt=mt_model_sft.bin --history='flights to Rome on Friday under 300|CALL search_flights(to=rome,date=friday,max_price=300)|flights F111=240 F222=180 F333=290|book the cheapest one'
```

Think vs no-think: val 86.0/70.9% turn exact, held-out 42.9/30.7%.
GRPO flat. Limits: synthetic, gold-history eval, numeric comparison weak.
[examples/multiturn](examples/multiturn/RESULTS.md).

Audio dialogues (`amt-*`): spoken turns (mel prefixes) interleaved with
text tool results, direct action per turn, no think trace.

```bash
python3 examples/audio_tools/gen_mt.py  # piper-tts; needs audio_tools data first
$BIN amt-train --steps=9000 --batch=8 --lr=0.003 --ckpt=amt_model.bin --proj=amt_proj.bin
$BIN amt-eval --ckpt=amt_model.bin --proj=amt_proj.bin
$BIN amt-infer --ckpt=amt_model.bin --proj=amt_proj.bin --wavs=turn1.wav,turn2.wav --results='limit groceries set=50 eur'
```

Val 75.4% turn / 60.0% dialogue is inflated (cached follow-up clips);
held-out 24.6% / 6.3% is the honest number.
[examples/audio_multiturn](examples/audio_multiturn/RESULTS.md).

### Model Architecture
| Flag | Default | Description |
|---|---|---|
| `--n_embd` | `16` | Hidden dimension (use multiples of 64 for best AVX-512 alignment) |
| `--n_head` | `4` | Query attention heads |
| `--n_kv_head` | `2` | Key/value heads (GQA; must divide `--n_head`) |
| `--n_layer` | `1` | Number of transformer blocks |
| `--blockSize` | `16` | Maximum context length |
| `--rmsnormGamma` | `true` | Learnable RMSNorm scale parameters |
| `--qkNorm` | `true` | QK-Norm on attention queries/keys |
| `--tieWeights` | `true` | Tie `lm_head` weights with token embeddings |

### MLP & MoE
| Flag | Default | Description |
|---|---|---|
| `--n_experts` | `1` | `1` = dense MLP (default); `>1` for DeepSeek-style MoE (1 shared + `N-1` sparse). `--dense=true` forces dense |
| `--top_k` | `0` | Active sparse experts per token (`0` for dense; e.g. `2` with `--n_experts=8`) |
| `--mlpMult` | `4.0` | Inner MLP expansion factor (use `2.0` for MoE 1+7, `4.0`–`6.0` for dense) |
| `--mlpAct` | `swiglu` | MLP activation: `swiglu` (default) or `relu2` (used in v3/v4 prose presets) |
| `--moeGate` | `softmax` | Router gating: `softmax` or `sigmoid` (aux-loss-free balancing) |
| `--biasGamma` | `0.005` | Bias update rate for `sigmoid` aux-free MoE balancing |
| `--auxLoss` | `0.01` | Load-balancing auxiliary loss weight (for `softmax` MoE) |
| `--zLoss` | `0.001` | Router logit z-loss stabilization weight |
| `--routerGrad` | `true` | Enable exact router gradient flow |
| `--smartInit` | `true` | Depth-scaled residual projection initialization |

### Architecture Options
| Flag | Default | Description |
|---|---|---|
| `--logitCap` | `0.0` | Soft-cap final logits via `cap * tanh(z/cap)` (`0` = off) |
| `--canonConv` | `0` | Causal depthwise Conv1d kernel size on `ln1`/`ln2` (`4` helps prose, hurts structured data) |
| `--attnGate` | `none` | SDPA output gate: `none` (default), `head` (prose), or `full` |
| `--embedNorm` | `true` | Pre-`x₀` RMSNorm on embeddings (default on; helps both prose and structured) |
| `--mtpWeight` | `0.2` | Training-only 1-step lookahead (`t+2`) aux loss weight (default `0.2`, zero inference cost) |

### Optimizer, Schedule & Training
| Flag | Default | Description |
|---|---|---|
| `--opt` | `adamw` | Optimizer: `adamw` (default) or `muon` (used in prose presets) |
| `--lr` | `0.01` | Peak AdamW learning rate |
| `--muonLr` | `0` | Peak Muon LR (`0` = auto `3 × --lr`) |
| `--muonMom` | `0.95` | Muon Nesterov momentum |
| `--ema` | `0.0` | Exponential moving average decay (e.g. `0.995`; `0` = off) |
| `--numSteps` | `1000` | Number of optimizer steps |
| `--batchSize` | `1` | Sequences per micro-batch |
| `--gradAccum` | `1` | Micro-batches accumulated per optimizer step |
| `--lrSchedule` | `cosine` | Schedule: `cosine` (default), `linear`, or `wsd` (used in prose presets) |
| `--warmup` | `0.05` | Fraction of steps for linear warmup |
| `--decayFrac` | `0.20` | Final decay fraction for `wsd` (recommended: `0.25`) |
| `--minLrRatio` | `0.1` | Floor LR as a fraction of peak LR |
| `--beta1` / `--beta2` | `0.9` / `0.98` | AdamW beta parameters |
| `--wd` | `0.01` | Weight decay (not applied to 1D norms/biases) |
| `--gradClip` | `1.0` | Global gradient norm clip (`0` = off) |
| `--valSplit` | `0.05` | Fraction of lines held out for validation |
| `--stream` | `false` | `true` for continuous text; `false` for one-doc-per-line |
| `--seed` | random | Fixed RNG seed for reproducible runs |
| `--threads` | `0` | Rayon thread count (`0` = auto) |

### GRPO (`rl`)
| Flag | Default | Description |
|---|---|---|
| `--reward` | `format` | Verifiable reward: `format`, `exact`, `contains`, `numeric`, or `tool` |
| `--rlGroup` | `8` | Samples per prompt group |
| `--rlEpochs` | `2` | Inner PPO epochs per step |
| `--rlClip` | `0.2` | PPO clip epsilon |
| `--rlKl` | `0.01` | KL-to-reference penalty weight |
| `--rlTemp` | `1.0` | Sampling temperature |
| `--rlMaxLen` | `24` | Max completion tokens |
| `--rlEval` | `100` | Held-out prompts for before/after greedy eval |
| `--rlEvalFile` | `""` | Separate held-out prompt file (never sampled for training) |
| `--rlAdvStd` | `true` | Normalize advantages by group std (`false` = raw `r − mean`) |

`rl` also uses `--loadCheckpoint` (SFT policy, required), `--tokenizer`,
`--trainingFile` (prompts, split on `=>`), `--numSteps`, `--batchSize`
(prompts/step), `--lr`, `--seed`, and `--savePath`.

### Long Context
| Flag | Default | Description |
|---|---|---|
| `--kvCache` | `f32` | KV-cache storage for FP32 checkpoints: `f32`, `q8` (per-token/head scales, 3.4× smaller KV, slower at embd96/4k — memory opt-in), `both` (bench-ctx drift mode). Quantized-weight models always use f32 KV |
| `--fusedAttn` | `true` | GQA-fused online-softmax decode attention; `false` (or env `GPT_FUSED_ATTN=0`) restores the legacy per-Q-head loop for A/B |
| `--prefillChunk` | `256` | Chunked-prefill chunk size in tokens (`1` = decode-step prefill; canon-conv models always decode-prefill). Env `GPT_PREFILL_GEMM=0` disables GEMM-form prefill attention |
| `--ropeScale` | `1.0` | RoPE context-extension factor: NTK-aware theta scaling `10000·s^(hd/(hd−2))` |
| `--ropeInterp` | `false` | With `--ropeScale=s`: position interpolation (`pos/s`) instead of NTK |
| `--ctxSize` | `0` | Override checkpoint `block_size` on load (`0` = keep); combine with `--ropeScale` to extend a short-context checkpoint, e.g. `--ctxSize=4096 --ropeScale=8` |
| `--benchEval` | `false` | `bench-ctx` only: report CE/ppl by position bucket instead of decode tok/s |
| `--benchTokens` | `0` | `bench-ctx --benchEval` position count (`0` = block_size) |

Example — extend a block512 checkpoint to 4k and bench it:
```bash
$BIN bench-ctx --loadCheckpoint=model512.bin --tokenizer=tok.json --trainingFile=data.txt --ctxSize=4096 --ropeScale=8
$BIN bench-ctx --loadCheckpoint=model4k.bin --tokenizer=tok.json --trainingFile=data.txt --kvCache=both
$BIN inference --loadCheckpoint=model512.bin --tokenizer=tok.json --ctxSize=4096 --ropeScale=8 --kvCache=q8 --prompt="..."
```
Measured numbers and 1M-context limits: see OPTIMIZATION-RL.md.

### Data, I/O, Quantization & Sampling
| Flag | Default | Description |
|---|---|---|
| `--trainingFile` | `input.txt` | Path to training/eval text file |
| `--tokenizer` | `./tokenizer.json` | Path to tokenizer JSON |
| `--vocabSize` | `512` | Target vocabulary size for `train-tokenizer` (minimum 258) |
| `--specialTokens` | *(none)* | Comma-separated custom special tokens to register, e.g. `<think>,</think>,<tool_call>,</tool_call>`; repeatable |
| `--preTokenizer` | `syntax` | `syntax` (default), `boundary` for stricter boundaries, `none` for legacy whole-segment BPE |
| `--savePath` | `./gpt_checkpoint.bin` | Output path for `train` or `quantize` |
| `--loadCheckpoint` | `""` | Input checkpoint path for `eval`, `inference`, `quantize`, or resume |
| `--saveEvery` | `0` | Save intermediate checkpoint every N steps (`0` = off) |
| `--saveOnComplete` | `true` | Save final checkpoint at end of training |
| `--logEvery` | `1` | Log training metrics every N steps |
| `--evalEvery` | `0` | Run validation every N steps (`0` = auto) |
| `--bits` | `8` | Quantization bit-width for `quantize`: `8` (Q8) or `4` (Q4) |
| `--prompt` | `""` | Seed text for `inference` |
| `--numSamples` | `20` | Number of samples to generate |
| `--genLength` | `0` | Max tokens to generate per sample (`0` = `blockSize`) |
| `--temp` | `0.5` | Sampling temperature (`0` = greedy) |
| `--topP` | `1.0` | Nucleus sampling threshold |
| `--sampleTopK` | `0` | Top-K token sampling cap (`0` = off) |

*(Case-insensitive aliases like `--block_size`, `--n_experts`, `--mlp_act`, `--top_p`, `--lr_schedule`, etc. are also accepted.)*

---

## 9. Choosing the Right Flags & Common Gotchas

- **Always use `--key=value`:** `--temp 0.8` is ignored; write `--temp=0.8`.
- **Check your subcommand spelling:** an unrecognized subcommand prints help (and defaults to `train` if the training file exists). Spell `train-tokenizer`, `train`, `eval`, `quantize`, `inference`, `rl`, `bench-ctx`, `audio-*`, `mt-*`, or `amt-*` accurately.
- **`--top_k` vs `--sampleTopK`:** `--top_k` is the number of active MoE experts per token. Use `--sampleTopK` for generation sampling.
- **Avoid `--attnGate=full` unless experimenting:** `--attnGate=head` matched its quality (`3.2000` vs `3.2011`) with fewer parameters and faster decoding.
- **Removed features:** U-Net skip, value/x0 residuals and sliding-window attention were removed after ablation; their flags no longer exist. Legacy checkpoints (≤ `4.2-gpt`) no longer load; new saves are `5.0-gpt` / `5.0-gpt-q8|q4`.
- **Use aligned widths (`--n_embd=64`, `128`, …):** widths like `48` are slower due to non-64-byte SIMD/cacheline alignment.
- **Tokenizer mismatch:** if you train a new model on new data, use its matching `tok.json` for `eval` and `inference`.
- **On small datasets (`< ~500 KB`):** prefer **Preset B** (`4L64 Dense`) over MoE. On larger corpora (`~1 MB+`), **Preset A** (`2L64 MoE 1+7`) pulls ahead.
- **Small batch Muon speed:** Muon has a small fixed step cost; keep `--batchSize=16 --blockSize=64` (or `--gradAccum=2`) so it stays well amortized.

---

## 10. Runtime SIMD Control & Tests

Override automatic CPU detection at any time via `GPT_SIMD`:

```bash
GPT_SIMD=avx512 $BIN eval --loadCheckpoint=model.bin --trainingFile=data.txt --tokenizer=tok.json --stream=true
GPT_SIMD=avx2   $BIN eval --loadCheckpoint=model.bin --trainingFile=data.txt --tokenizer=tok.json --stream=true
GPT_SIMD=scalar $BIN eval --loadCheckpoint=model.bin --trainingFile=data.txt --tokenizer=tok.json --stream=true
```

Run the unit tests across all three tiers:

```bash
cargo test --release
GPT_SIMD=avx2   cargo test --release
GPT_SIMD=scalar cargo test --release
```

All 31 tests (SIMD GEMMs, Q8/Q4 quantization kernels, BPE byte-fallback/specials/pre-tokenization, gradient checks, KV-cache parity, fused-vs-legacy + Q8-KV decode, chunked-prefill parity, RoPE scaling tables, WAV/FFT/log-mel) pass.
