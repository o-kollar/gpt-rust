#!/usr/bin/env bash
# A/B: whole-segment BPE (none) vs boundary-aware pre-tokenization.
# Same data, vocab, specials, model, seed and steps; only pre-tokenizer differs.
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
cd "$(dirname "$0")/../.."
BIN=./target/release/gpt-rust
D=examples/tokenizer_ab
STEPS=${STEPS:-2500}
VOCAB=${VOCAB:-640}  # boundary exhausts repeated pairs at 640 on this corpus; equal actual vocab
python3 $D/gen_data.py
for mode in none boundary syntax; do
  $BIN train-tokenizer --trainingFile=$D/train.txt --tokenizerPath=$D/tok_$mode.json \
    --vocabSize=$VOCAB --preTokenizer=$mode \
    --specialTokens='<think>,</think>,<tool_call>,</tool_call>' > $D/tok_$mode.log
  $BIN train --trainingFile=$D/train.txt --tokenizerPath=$D/tok_$mode.json \
    --n_embd=96 --n_head=4 --n_kv_head=2 --n_layer=4 --blockSize=64 \
    --dense=true --numSteps=$STEPS --batchSize=32 --lr=0.003 --seed=42 \
    --valSplit=0 --logEvery=500 --numSamples=0 --savePath=$D/model_$mode.bin \
    2>&1 | tee $D/train_$mode.log
  $BIN rl --loadCheckpoint=$D/model_$mode.bin --tokenizerPath=$D/tok_$mode.json \
    --trainingFile=$D/train.txt --rlEvalFile=$D/heldout.txt \
    --numSteps=0 --batchSize=8 --reward=tool --seed=42 --rlTemp=1.0 --rlMaxLen=40 \
    --savePath=$D/eval_$mode.bin 2>&1 | tee $D/eval_$mode.log
done
python3 $D/measure.py $D/tok_none.json $D/tok_boundary.json $D/tok_syntax.json
