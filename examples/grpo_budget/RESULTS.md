# Harder GRPO task: Patterns budget two-step subtraction

> Historical result (pre byte-fallback tokenizer). Reproduce caveat:
> `run.sh` trains a vocab-33 tokenizer, but current gpt-rust enforces
> minimum vocab 258 (256 byte tokens + BOS/EOS), so the script no longer
> runs as-is; retraining at vocab ≥258 is unmeasured and numbers below
> would change. Kept as the GRPO evidence record.

Task: `PAY 287 BILLS 96 SAVE 57 => STEP 191 LEFT 134`
(STEP=PAY-BILLS intermediate, LEFT=STEP-SAVE final). Reward `numeric`
(src/rl.rs): 1.0 exact LEFT + 0.1 exact STEP + 0.05 exact format
- 0.0005/char. Format-only gaming caps at ~0.042; correct ~1.14.
Strict parse: number must follow LEFT/ANS (stray numbers don't count).

Data (gen_data.py, seed 42): PAY 140-340, BILLS 35-125, SAVE 15-95,
LEFT>=12; 6000 train / 400 held-out, disjoint tuples, same distribution;
units-borrow in 78%/76% of rows. Held-out never in SFT or GRPO sampling
(--rlEvalFile). Tokenizer: BPE vocab 33 trained on train.txt only
(digits atomic). Model from scratch: embd128 head4/kv2 layer3 block48
experts2 top1, 1,332,800 params. SFT: 1800 steps batch32 lr0.003 cosine
seed42, CE 3.58 -> 0.44, 236s (CPU shared with parent job).

## Pilot failure worth knowing (vocab 64)
BPE merged across the prompt boundary: tokens " => STEP", " => STEP 1".
encode(prompt ending "=>") at RL time != SFT tokenization -> policy
off-distribution: greedy exact 0.25%, format_rate 0.000, gen "9 LEFT 16".
Fix used here: vocab 33 (no boundary merge, digits atomic). Warning
comment added in rl.rs parse_pairs. Check existing format-task tokenizer
for the same issue before trusting its prompt encoding.

## Results (held-out 400 greedy; sampled = 64 prompts x4 @temp1.0, paired seed)
SFT:            reward 0.2300 exact 10.00% format 100.0% len 14.9
                sampled reward 0.2047 exact 8.59% format 99.2%
                (implied STEP acc ~88%: reward = .10 + .1*STEP + .05 - .008)
GRPO main       120 steps, 6 prompts x group8, epochs2, clip.2, KL.01,
  std-adv lr2e-4: reward 0.2013 exact 8.50% format 100% len14.9, sampled 0.1908/7.42%
GRPO nostd      same but --rlAdvStd=false (advantage r-mean):
  lr2e-4:         reward 0.2372 exact 12.50% format 99.75% len14.9, sampled 0.1758/7.81%
GRPO nostd lr5e-4: reward 0.1542 exact 6.50%, sampled 0.1133/3.91%, KL~0.22
Each GRPO run ~85-115s incl. before/after evals. Sampled train reward
flat ~0.19-0.23 all runs; active groups 3-6/6; KL est 0.02-0.11
(lr2e-4 runs), 0.16-0.25 (lr5e-4).

Examples SFT -> nostd-lr2e-4 (first held-out rows):
  198-83-87:  ref STEP115 LEFT28  gen 116/33 -> (see grpo_nostd.log)
  271-117-50: ref 154/104         gen 154/102
  190-66-56:  ref 124/68          gen 124/69
  307-122-58: ref 185/127         gen 185/124
Near-misses dominate: STEP usually exact, LEFT off by 1-6.

## Verdict / diagnosis
GRPO does NOT reliably improve exact arithmetic here. Best variant
(nostd lr2e-4) +2.5pp greedy exact (40->50/400) but sampled reward
down -0.029: within noise, not a real win. Why:
1. Sparse exact signal: sampled exact 8.6% -> ~half of groups of 8 have
   no exact answer; their advantage is only STEP-shaping/length noise.
   Std-normalization amplifies that noise to exact-group scale (main run
   hurt); r-mean advantage (nostd) helps slightly.
2. No partial credit for near-miss LEFT (off-by-1 == off-by-50 == 0),
   so no gradient toward closer digits; bottleneck is 2nd subtraction.
3. Diffuse credit: same advantage on format/STEP/LEFT tokens, /gen_len.
4. Small batch (6 prompts/step, 720 draws) + Adam state inherited from SFT.
Next levers (not tried, variant budget spent): digit-position partial
credit for LEFT (e.g. +0.05/correct digit, still <<1.0 exact), stronger
SFT first (more steps/data -> exact 25%+ densifies groups), group 16 /
prompts 16 per step, temp 0.8 (note ratio inexactness at temp!=1).

## Collapse / hacking check
No collapse, no gaming: format_rate 98.4-100% in all runs, len constant
14.9 tokens, no repetition/degenerate examples, reward tracks exact acc
(format-only ceiling 0.042 << observed 0.15-0.24). Failure mode is
stagnation/noise, not reward hacking. KL bounded at lr2e-4.

## Files
`gen_data.py` (generates train.txt/heldout.txt), `run.sh` (full pipeline,
defaults = nostd lr2e-4), this file. Generated data, tokenizer, logs and
checkpoints are gitignored. CLI: `--reward=numeric --rlEvalFile=... --rlAdvStd=false`.
