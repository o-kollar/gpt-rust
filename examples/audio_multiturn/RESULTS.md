# Qπ multi-turn audio — proof

Spoken EN/SK turns + text tool results between turns → direct
`CALL`/`ASK`/`ANSWER` per turn, **no think trace** (audio think ablation:
−10.5 val). Pure Rust inference (binary + `amt_model.bin` 11.65 MB +
`amt_proj.bin` 41 KB, hand-written WAV/mel). ~1.03M params.
Integrated into gpt-rust (`src/audiomt.rs`, CLI in `main.rs`,
`Proj` shared from `audio.rs`; data gen: `examples/audio_tools/gen_mt.py`).

## Design

    <audio>[mel frames]</audio> CALL tool(args) <eos> <tool>result text
    <audio>[mel frames]</audio> CALL/ASK/ANSWER <eos> ...

- Interleaved mel prefix embeddings at arbitrary positions (prefix mask),
  byte vocab 261, decoder as Qπ Audio: 4 layers, n_embd 128, block 768.
- Loss only on action tokens + eos. Augmentation as single-turn audio
  (SpecAugment/gain/warp/freq-shift) per spoken turn.
- Eval per-turn greedy with gold history; dialogue success = all turns exact.

## Data

Dialogues built by `gen_mt.py`: turn 1 reuses single-turn Piper clips
(8 Garmin+Patterns tools); follow-up/clarification clips synthesized with
Piper in the same voice (551 unique clips, cached by voice+text).
2–3 turns, EN/SK ~50/50. Turn kinds: initial, period/category/type/
limit/amount change, correction, switch tool, thanks, recall result,
limit-from-result, clarification (`ASK(category|type|amount)` → spoken
slot fill → CALL). Tool results are synthetic text
(e.g. `spending groceries this_week total=150 eur`).

Splits: train 1,840 dialogues/3,990 turns, val 460/995, held-out 460/1,001
(unseen initial + follow-up paraphrase templates; EN held voice joe).

**Caveat:** follow-up clips are cached by (voice, text), so val follow-up
phrases are often the *identical recording* seen in train — val follow-up
scores (thanks 164/164, clarify-ask 60/60) are inflated. Held-out uses
unseen templates and is the honest generalization number. Initial-turn
clips are distinct recordings per split.

## Results (SFT, batch 8, lr 0.003 cosine, seed 42)

| run | val turn | val tool | val dialogue | held turn | held tool | held dialogue |
|---|---:|---:|---:|---:|---:|---:|
| v1 4,000 steps | 65.4% | 84.0% | 47.0% | 24.0% | 43.7% | 6.7% |
| **v2 9,000 steps** | **75.4%** | **92.2%** | **60.0%** | **24.6%** | **45.1%** | **6.3%** |

Longer training lifts val only; held-out flat — memorization, same pattern
as Audio GRPO. Keep v2 checkpoint (`amt_model.bin`); v1 kept as
`amt_model_v1.bin`.

Per-kind v2 val: clarify ask 60/60, clarify fill 59/60, thanks 164/164,
switch_tool 139/149, correction_period 38/43, period_change 26/43,
category_change 9/22, type_change 7/16, amount_change 3/10,
limit_from_result 2/12, recall_result 0/3, initial 238/400.
Held-out: initial 104/400, switch 27/155, thanks 22/153,
clarify fill 38/60, clarify ask 5/60.

## Vs single-turn baseline

Single-turn no-think audio: val 68.5/90.5, held 31.0/47.0 exact/tool.
Multi-turn model's initial turns: val **59.5%** (238/400), held **26.0%**
(104/400) — multi-turn training dilutes single-turn accuracy (~−9/−5 pts)
at this scale/data. Follow-up state copying (change one slot, keep the
rest) is the weak spot — the same binding wall as text no-think
(book_ordinal 1/56) and Vision. Clarification flow itself works in val
(ask 100%, fill 98%) but collapses on held paraphrases (ask 5/60).

## Verdict / limits

- Plumbing proven: interleaved spoken turns + text results, stateful
  follow-ups, clarification, pure Rust. Val dialogue success 60%.
- Not usable yet: held-out turn 24.6%, dialogue 6.3%. Paraphrase/voice
  generalization is the wall, compounded per turn.
- Next levers: fresh follow-up recordings per dialogue (no clip cache
  reuse), template/voice diversity (Patterns v2 recipe), oversample
  slot-change turns, think trace *only* on follow-up turns (state copy
  is where text think helped; audio think hurt perception turns),
  self-history rollout eval (own errors compound; gold-history here).

## Commands

    cargo build --release
    python3 examples/audio_tools/gen_mt.py  # piper-tts; reuses audio_tools clips
    ./target/release/gpt-rust amt-train --steps=9000 --batch=8 --lr=0.003 --ckpt=amt_model.bin --proj=amt_proj.bin
    ./target/release/gpt-rust amt-eval --ckpt=amt_model.bin --proj=amt_proj.bin
    ./target/release/gpt-rust amt-infer --ckpt=amt_model.bin --proj=amt_proj.bin --wavs=examples/audio_tools/data/wav/val/00195.wav,examples/audio_tools/data_mt/wav/ce96d590741f.wav --results='limit groceries set=50 eur'
    # turn1: CALL set_limit(category=shopping,amount=150)  (gold groceries/50)
    # turn2: CALL get_sleep(period=today)                  (gold, follow-up works)

Logs: `train.log` (v1), `train_v2.log`, `eval_v2.log`.
