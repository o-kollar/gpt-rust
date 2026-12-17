#!/usr/bin/env bash
# Harder GRPO task: Patterns budget two-step subtraction, correctness reward.
# Run from anywhere; paths resolve to repo root. Env overrides: SFT_STEPS, RL_STEPS, RL_LR, RL_TEMP, RL_KL, TAG
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
cd "$(dirname "$0")/../.."
BIN=./target/release/gpt-rust
D=examples/grpo_budget
TAG=${TAG:-nostd}
python3 $D/gen_data.py
$BIN train-tokenizer --trainingFile=$D/train.txt --tokenizerPath=$D/tok.json --vocabSize=33  # digits atomic; no BPE merge across => boundary (vocab64 pilot: format_rate=0)
$BIN train --trainingFile=$D/train.txt --tokenizerPath=$D/tok.json \
  --n_embd=128 --n_head=4 --n_kv_head=2 --n_layer=3 --blockSize=48 \
  --n_experts=2 --top_k=1 --numSteps=${SFT_STEPS:-1800} --batchSize=32 \
  --lr=0.003 --seed=42 --valSplit=0 --logEvery=200 --numSamples=0 \
  --savePath=$D/sft.bin 2>&1 | tee $D/sft.log
# SFT held-out eval only (0 GRPO steps)
$BIN rl --loadCheckpoint=$D/sft.bin --tokenizerPath=$D/tok.json \
  --trainingFile=$D/train.txt --rlEvalFile=$D/heldout.txt \
  --numSteps=0 --batchSize=8 --reward=numeric --seed=42 --rlTemp=${RL_TEMP:-1.0} \
  --savePath=$D/eval_only.bin 2>&1 | tee $D/sft_eval.log
$BIN rl --loadCheckpoint=$D/sft.bin --tokenizerPath=$D/tok.json \
  --trainingFile=$D/train.txt --rlEvalFile=$D/heldout.txt \
  --numSteps=${RL_STEPS:-120} --batchSize=6 --rlGroup=8 --rlEpochs=2 \
  --rlClip=0.2 --rlKl=${RL_KL:-0.01} --rlTemp=${RL_TEMP:-1.0} --rlMaxLen=16 \
  --lr=${RL_LR:-0.0002} --rlAdvStd=${RL_ADVSTD:-false} --reward=numeric --seed=42 --logEvery=10 \
  --savePath=$D/grpo_${TAG}.bin 2>&1 | tee $D/grpo_${TAG}.log
