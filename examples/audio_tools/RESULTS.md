# Audio tools example: voice -> tool call (pure Rust inference)

Date: 2026-12-23. Spoken EN/SK commands -> log-mel prefix embeddings ->
gpt-rust decoder -> `CALL tool(args)`. No PyTorch anywhere; Piper/numpy
are data-generation only.

## Inference dependencies (explicit)

Inference needs **only**:
- the Rust binary `target/release/gpt-rust`
- `audio_model.bin` (11.65 MB checkpoint) + `audio_proj.bin` (41 KB projection)
- system libc/libm/libgcc (ldd-verified; no other shared libraries)

WAV decoding, resampling, FFT, mel filterbank, CMVN, transformer decode:
all hand-written Rust in `src/mel.rs` + `src/audio.rs` + existing engine.
**No new crates were added** (Cargo.toml unchanged).

```bash
cd examples/audio_tools
../../target/release/gpt-rust audio-infer --wav=command.wav
# CALL get_sleep(period=yesterday)
```

## Method

- 8 tools (`tools.json`): get_sleep(period), get_hrv(period),
  get_activities(type,limit), get_recovery(), get_safe_to_spend(),
  ask_spending(target,period), get_subscriptions(), set_limit(category,amount).
- Data: template-generated EN+SK commands (8 train templates/tool/lang,
  4 held-out templates/tool/lang, disjoint), synthesized with Piper TTS.
  Voices: EN lessac/amy/ryan (train), EN joe (held-out only, unseen voice),
  SK lili (only Slovak Piper voice; seen in train).
  Augmentation at synthesis: length/noise scales, speed 0.92-1.08 (resample),
  gain, additive noise 18-32 dB SNR on 50%, silence padding.
  At training: SpecAugment freq/time masks, gain, time-warp 0.88-1.14,
  freq-shift ±2 bins.
- Counts: **1600 train / 400 val / 400 held-out** clips (200/50/50 per tool,
  50/50 EN/SK). Cut from planned 6400 train: Piper synthesis on this
  throttled CPU ran ~2 clips/s aggregate; 2400 clips took ~19 min.
- Features: log-mel 80 bins, 16 kHz, win 400, hop 160, hand-written radix-2
  FFT, HTK mel filterbank, 4x mean-pool to 25 fps (avg 66.5 frames/clip),
  per-bin CMVN. Same Rust code for training and inference.
- Model: gpt-rust decoder embd128, 4 layers, heads 4/kv2, block 256,
  byte vocab 260 (256 bytes + `<audio>` `</audio>` `<EOS>` + placeholder),
  1,028,224 params incl. audio projection (80->128 + bias).
  Sequence: `<audio> [mel frame embeddings] </audio> CALL tool(args) <EOS>`,
  loss only on CALL tokens (masked CE).
- Code: `src/mel.rs` (WAV/FFT/log-mel), `src/audio.rs`
  (audio-train/audio-eval/audio-infer), prefix hooks in `src/model.rs`
  (prefix embeddings replacing token lookup, masked CE, decode by embedding;
  all inert for text commands), command routing in `src/main.rs`.
- Training: batch 16 packed, AdamW lr 0.003 cosine, 5000 steps (50 epochs),
  ~10.6 min train loop on this CPU. Loss 5.92 -> ~0.03 (augmented).

## Results (greedy decode, exact string match)

| split | n | exact call | tool acc | EN exact | SK exact |
|---|---:|---:|---:|---:|---:|
| val (seen templates/voices) | 400 | **63.0%** | **90.5%** | 117/200 | 135/200 |
| held-out (unseen templates; EN unseen voice) | 400 | **29.0%** | **46.2%** | 38/200 | 78/200 |

First run without time-warp/freq-shift augmentation, 3000 steps:
val 53.2%/80.0%, held-out 28.5%/45.2%. Augmentation + longer training
helped val a lot, held-out barely — paraphrase generalization is the wall,
same lesson as text v1->v2.

Hand-picked end-to-end from wav (EN = unseen joe voice):
- "how did i sleep last night" -> `CALL get_sleep(period=yesterday)` OK
- "how much can i spend today" -> `CALL get_safe_to_spend()` OK
- "show my last five cycling activities" -> `CALL get_sleep(period=this_week)` X
- "ako som spal minulú noc" -> `CALL get_sleep(period=yesterday)` OK
- "koľko som minul na potraviny tento týždeň" -> `CALL ask_spending(target=shopping,period=this_we` (truncated, wrong target) X

Sample val predictions: "ukáž hrv za tento týždeň" -> exact;
"hey, limit shopping to 300 euros" -> set_limit(category=transport,amount=200)
(tool right, args wrong); "moje najnovšie päť na behanie" ->
set_limit(...) instead of get_activities (tool wrong).
Held-out failures skew to get_sleep/get_activities as default guesses and
arg confusion (category/amount/period), plus occasional truncation
(no EOS before 48-char cap).

## Honest verdict

Proof works: spoken command -> mel prefix -> CALL, pure Rust inference,
SK+EN, 90.5% tool accuracy on seen phrasing styles. It is **not usable**
yet: 29% exact on unseen phrasings/unseen EN voice. Bottlenecks, in order:
1. Data volume/diversity: 1600 clips, 8 templates/tool/lang, 1 SK voice.
   Text v2 needed 51k examples for 84% exact; audio needs the same treatment
   (more templates, more voices incl. real recordings, distilled paraphrases).
2. Single Slovak voice = SK held-out still same speaker; real SK speakers
   will drop accuracy further.
3. 25 fps pooling + linear projection is a weak acoustic front-end;
   a small conv stem or 50 fps would help discrimination.
4. No constrained decoding: truncations and invalid arg combos possible;
   schema-constrained decoding would fix format errors for free.

Note: numbers above are from the original proof run. On integration, the
loss-mask offset was fixed to follow the time-warped frame count (it used
the unwarped count, so masked positions drifted under warp augmentation);
retraining with the fix is unmeasured.

## Next steps

- Scale data 10-30x (synthesis is the cost; batch on faster CPU or
  pre-render overnight), template diversity like Patterns v2, hard negatives.
- Record real voice commands as eval (real-speaker test).
- Constrained decoding over tool schema; GRPO on exact-call reward.
- Conv stem / delta features; try embd192.
- Merge with text tool-caller checkpoint (shared decoder, two input modes).

## Reproduce

Data generation needs Python with `numpy` + `piper-tts` and Piper voices in
`piper/voices/` (en_US-lessac-medium, en_US-amy-medium, en_US-ryan-medium,
en_US-joe-medium, sk_SK-lili-medium; .onnx + .onnx.json each, from the
Piper voices release). Generated `data/`, `piper/`, checkpoints are gitignored.

```bash
bash examples/audio_tools/run.sh   # gen data -> train -> eval
# or manually, from examples/audio_tools/:
python3 gen_data.py
../../target/release/gpt-rust audio-train --steps=5000 --batch=16 --lr=0.003
../../target/release/gpt-rust audio-eval
../../target/release/gpt-rust audio-infer --wav=command.wav
```
