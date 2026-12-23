#!/usr/bin/env bash
# Voice -> tool call: generate synthetic EN/SK commands with Piper TTS,
# train the audio-prefix model, evaluate val + held-out.
# Needs: python3 with numpy + piper-tts, Piper voices in piper/voices/
# (see RESULTS.md). Synthesis is slow (~19 min for 2400 clips on a
# throttled CPU); set SKIP_GEN=1 to reuse existing data/.
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
cd "$(dirname "$0")"
BIN=../../target/release/gpt-rust
STEPS=${STEPS:-5000}
(cd ../.. && cargo build --release)
if [ "${SKIP_GEN:-0}" != "1" ]; then
  python3 gen_data.py
fi
$BIN audio-train --steps=$STEPS --batch=16 --lr=0.003
$BIN audio-eval
