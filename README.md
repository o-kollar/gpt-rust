# gpt-rust

A GPT transformer engine written from scratch in pure Rust: GQA + dense MLP (MoE opt-in) + RoPE + BPE, AVX-512/AVX2+FMA runtime dispatch, zero-alloc fused training, KV-cache inference, Q8/Q4 quantization, Muon/AdamW, and GRPO reinforcement learning.

No ML frameworks. CPU only.

## Highlights

- Lossless byte-fallback BPE: all 256 bytes plus explicit `<BOS>` / `<EOS>` plus registerable custom specials such as `<think>` / `<tool_call>`, syntax-aware boundary pre-tokenization by default (minimum vocab 258), so unseen UTF-8 round-trips instead of being dropped
- Training and inference in one binary: `train-tokenizer`, `train`, `eval`, `quantize`, `inference`, `rl` (GRPO), `bench-ctx` (long-context bench), `audio-train`/`audio-eval`/`audio-infer`/`audio-grpo` (voice -> tool call), `mt-*` (multi-turn text agent), `amt-*` (multi-turn audio)
- Long context (≥4k): GQA-fused online-softmax decode attention (default), optional Q8 KV cache (`--kvCache=q8`, 3.4× smaller KV, slower at this scale), chunked GEMM prefill (`--prefillChunk=256`), RoPE NTK/position-interpolation scaling (`--ropeScale`, `--ropeInterp`, `--ctxSize` override on load). Numbers + honest limits: [OPTIMIZATION-RL.md](OPTIMIZATION-RL.md#long-context-4k-gqa-fused-decode-q8-kv-chunked-prefill-rope-scaling)
- AVX-512 kernels with runtime dispatch, parallel Muon, GQA-fused attention
- GRPO: group sampling, group-relative advantages, PPO-clipped objective, KL penalty to a frozen reference, pluggable verifiable rewards (format / exact / contains / numeric / tool)
- Benchmarks and honest negative results in [OPTIMIZATION-RL.md](OPTIMIZATION-RL.md)
- Audio input (opt-in subcommands, text path untouched): hand-written WAV decode + FFT + log-mel front-end feeding mel prefix embeddings into the same decoder — spoken command in, `CALL tool(args)` out. Proof numbers: 63.0% exact / 90.5% tool on seen phrasings, 29.0% / 46.2% held-out (unseen templates/voice) — works, not usable yet. [examples/audio_tools](examples/audio_tools/RESULTS.md)
- Multi-turn text agent with reasoning (`mt-train/eval/grpo/infer/sample`): dialogue history + tool results -> `<think>` state trace -> `CALL`/`ASK`/`ANSWER`, EN/SK synthetic dialogues. Think vs no-think: val turn exact 86.0% vs 70.9%, held-out 42.9% vs 30.7%, dialogue success ~2x — traces are a scratchpad for copying/comparing tool-result values. Not a usable agent yet (synthetic, gold-history eval, numeric comparison weak). [examples/multiturn](examples/multiturn/RESULTS.md)
- Multi-turn audio (`amt-train/eval/infer`): spoken turns interleaved with text tool results, direct `CALL` per turn (no think — audio think ablation was -10.5 val). Val turn 75.4% / dialogue 60.0% (inflated: cached follow-up clips), held-out 24.6% / 6.3% honest. [examples/audio_multiturn](examples/audio_multiturn/RESULTS.md)
- GRPO hardening: KL anchoring to frozen SFT reference is required for prefix models — unanchored GRPO collapsed held-out (vision proof 28.0% -> 21.8%; KL run 29.2%). KL gradient is masked to completion tokens and reference probs respect prefix embeddings (`eval_loss_batch`). `audio-grpo` and `mt-grpo` ship KL-on by default; both measured flat vs SFT (polishes reachable answers, does not teach new generalization).

## Quick start

```bash
cargo build --release
./target/release/gpt-rust --help

# Train a tokenizer + model on your text (one document per line,
# or continuous text with --stream=true), then generate
BIN=./target/release/gpt-rust
$BIN train-tokenizer --trainingFile=data.txt --tokenizer=tok.json --vocabSize=512
$BIN train --trainingFile=data.txt --tokenizer=tok.json \
  --n_embd=96 --n_layer=4 --blockSize=64 --batchSize=32 \
  --numSteps=6000 --seed=42 --savePath=model.bin
$BIN inference --loadCheckpoint=model.bin --tokenizer=tok.json \
  --prompt="The king " --numSamples=4 --genLength=64 --temp=0.75
```

No pretrained checkpoints are bundled; checkpoints and generated data are
gitignored.

## Documentation

- [USAGE.md](USAGE.md) — practical guide: training, presets, quantization, full CLI reference
- [HOWTO.md](HOWTO.md) — architecture, feature ablations, multi-domain benchmarks
- [OPTIMIZATION-RL.md](OPTIMIZATION-RL.md) — optimization and GRPO notes, including negative results
- [examples/tokenizer_ab](examples/tokenizer_ab/RESULTS.md) — pre-tokenization A/B (none vs boundary vs syntax) on synthetic tool-calling data
- [examples/grpo_budget](examples/grpo_budget/RESULTS.md) — GRPO example with correctness reward (`run.sh` runs the full pipeline)
- [examples/audio_tools](examples/audio_tools/RESULTS.md) — voice -> tool call: synthetic EN/SK data, audio-prefix training, honest accuracy (`run.sh` runs the full pipeline)
- [examples/multiturn](examples/multiturn/RESULTS.md) — multi-turn text agent + `<think>` ablation + GRPO, measured
- [examples/audio_multiturn](examples/audio_multiturn/RESULTS.md) — multi-turn spoken dialogues, measured (val-inflation caveat)

Note: `.cargo/config.toml` sets `target-cpu=native` for maximum speed on the build machine; remove it for portable binaries.

## Which features for which use?

Defaults: **dense MLP, embedNorm on, MTP 0.2 (training-only)**. Everything else
is opt-in, because the evidence genuinely differs by data type:

| Feature | Flag | Prose / general LM (HOWTO) | Structured / tool-calling (ablation) | Recommendation |
|---|---|---|---|---|
| Dense MLP | default (`--dense=true`) | — | beats MoE at ~1M (0.372 vs 0.382, faster) | **default** |
| MoE | `--n_experts=4 --top_k=2` | capacity at larger scale | no benefit at ~1M, half params dense wins | opt-in, larger scale |
| embedNorm | `--embedNorm=true` | −0.097 val_ce | −0.006 val_ce | **default on** |
| MTP | `--mtpWeight=0.2` | mixed alone, part of −0.239 combined | −0.004, zero inference cost | **default on** |
| Canon conv | `--canonConv=4` | **−0.117**, algo recall synergy | +0.004 (hurts) | prose on, structured off |
| Attention gate | `--attnGate=head` | −0.042 | noise | prose on, structured off |
| Logit cap / qkNorm | `--logitCap/--qkNorm` | stability | noise | as needed |

Removed after ablation (no benefit in either setting worth the code):
U-Net skip (−0.002 prose / +0.003 structured), value/x0 residuals
(+0.005/+0.008 structured), sliding-window attention (−0.055 prose but
+0.012 structured and breaks recall beyond the window). Their flags are
gone. Checkpoint formats up to `4.2-gpt` are no longer supported; new saves
are `5.0-gpt` / `5.0-gpt-q8|q4`.

Full numbers: [OPTIMIZATION-RL.md](OPTIMIZATION-RL.md) and [HOWTO.md](HOWTO.md).
