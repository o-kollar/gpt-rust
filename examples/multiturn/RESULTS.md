# Qπ Multi-turn + Reasoning — proof

Text-only multi-turn agent: dialogue history (user / assistant / tool results)
→ short `<think>` state trace → `CALL …` / `ASK(…)` / `ANSWER(…)`.
Pure Rust inference (binary + 11.65 MB checkpoint), EN/SK, ~1.02M params.
Integrated into gpt-rust (`src/multiturn.rs`, CLI in `main.rs`,
KL-masking fix in `model.rs`: KL gradient only on completion tokens).

## Design

```
<user> bytes <asst> <think>state trace</think>CALL tool(args) <eos>
<tool> result bytes <user> follow-up <asst> …
```

- Byte vocab 260 (256 bytes + `<user> <asst> <tool> <eos>`; think tags are
  literal bytes). Decoder as Qπ Audio/Vision: 4 layers, n_embd 128,
  4 heads / 2 KV heads, block 768, embedNorm, tied weights.
- Loss only on assistant tokens (think + action + eos).
- Think traces are templated state summaries, e.g.
  `keep city=rome nights=3 max=150; date friday->saturday`,
  `H540=166 H382=217 H661=163; min=H661 163`.
- Eval is per-turn greedy generation with gold history (teacher-forced
  history, generated reply): turn exact = action string match;
  dialogue success = every turn exact.

## Data

Synthetic dialogues generated fresh in Rust every training step (no fixed
train set — Audio GRPO lesson). 2–5 turns, EN/SK ~50/50. Scenarios:
flights, hotels, clarification (ambiguous → `ASK` → user fills slot),
weather→reminder switch, finance (category/period changes), health,
reminders. Turn kinds: initial, refine cheaper/date, correction,
compare, book cheapest/ordinal, clarify ask/fill, switch tool,
category/period change, longer/move, thanks.

Eval sets (fixed seeds): val 200 dialogues / 650 turns (new dialogues,
train templates/entities); held-out 200 / 674 = 100 unseen paraphrase
templates + 100 unseen entities (Lisbon/Dublin/Krakow/Porto, held
reminder items).

## Results (SFT, 3,000 steps, batch 8, lr 0.003 cosine)

| model | val turn | val dialogue | held turn | held dialogue |
|---|---|---|---|---|
| **think** | **86.0%** (559/650) | **61.0%** | **42.9%** (289/674) | **18.0%** |
| no-think | 70.9% (461/650) | 33.5% | 30.7% (207/674) | 9.5% |

Think traces are the single biggest lever measured in the Qπ family so
far: **+15.1 pts val, +12.2 held-out, dialogue success ~2×**. Where:
book_ordinal 56/56 vs 1/56, book_cheapest 19/71 vs 0/71, compare 9/26
vs 0/26, refine_cheaper 16/34 vs 0/34 — anything needing to copy/compare
values from tool results. State-tracking kinds (initial, correction,
clarify, switch, period/category change) are ~100% val in both.

Weak even with think (val): book_cheapest 19/71, compare 9/26,
refine_cheaper 16/34 — numeric comparison/arithmetic (cheapest price,
cheapest−20) is the wall, same binding flavour as Vision. Held-out
collapses mostly on initial turns with unseen entities/templates
(86/186) and refine_cheaper 0/47; held-template 155/332, held-entity
134/342.

## GRPO (from think SFT, KL β=0.02)

250 steps × 6 fresh prompts × group 8 (12,000 completions), epochs 2,
lr 1e-4, clip 0.2, temp 1.0. Reward exact 1.0, else verb 0.15 +
arg-token F1 ×0.25, unterminated halved. Prompt = gold history up to a
random assistant turn; shared KV prefill per prompt.

Result: **flat** — val 86.0→85.7%, held 42.9→42.6%, dialogue
61.0→59.5% / 18.0→17.0% (within noise, SE ≈1.4–1.9 pts). KL anchoring
kept it safe (no Vision-style held-out collapse), but only ~12% of
groups were "active" (reward variance): the byte policy is sharp, easy
turns sample exact 8/8, hard numeric turns (refine_cheaper sampled
exact 5.4%, compare 17.7%, book_cheapest 21.7%) almost never sample the
right answer, so advantage signal is sparse. Same lesson as Audio/Vision:
GRPO polishes what's already reachable; it doesn't teach comparison.
Keep SFT checkpoint `mt_model_sft.bin` (backup `mt_model_sft_backup.bin`).

## Verdict / limits

- Multi-turn state tracking + clarification works on synthetic dialogues;
  reasoning traces demonstrably help a 1M model, mainly as a scratchpad
  for copying/comparing tool-result values.
- Not usable as a real agent yet: synthetic templates only, closed tool
  set, gold-history eval (own errors don't compound in the metric),
  held-out paraphrase/entity generalization ~43%, numeric comparison weak.
- Next levers: template/entity diversity (Patterns v2 recipe), oversample
  numeric turns, longer/richer think traces for arithmetic (explicit
  pairwise compare), self-history rollout eval, then integrate into
  gpt-rust next to audio/vision.

## Commands

```
cargo build --release
./target/release/gpt-rust mt-sample --seed=1
./target/release/gpt-rust mt-train --steps=3000 --batch=8 --think=true --ckpt=mt_model_sft.bin
./target/release/gpt-rust mt-train --steps=3000 --batch=8 --think=false --ckpt=mt_model_nothink.bin
./target/release/gpt-rust mt-eval --ckpt=mt_model_sft.bin --think=true
./target/release/gpt-rust mt-grpo --steps=250 --prompts=6 --group=8 --kl=0.02 --ckpt=mt_model_sft.bin --out-ckpt=mt_model_grpo.bin
./target/release/gpt-rust mt-infer --ckpt=mt_model_sft.bin --history='flights to Rome on Friday under 300|CALL search_flights(to=rome,date=friday,max_price=300)|flights F111=240 F222=180 F333=290|book the cheapest one'
# -> <think>F111=240 F222=180 F333=290; min=F222 180</think>CALL book_flight(id=F222)
```

Logs: `train_think.log`, `train_nothink.log`, `grpo.log`.
