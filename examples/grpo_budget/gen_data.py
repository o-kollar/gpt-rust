#!/usr/bin/env python3
"""Synthetic Patterns-budget GRPO task: two-step subtraction.

Line format (prompt split on => by rl.rs):
  PAY 287 BILLS 96 SAVE 57 => STEP 191 LEFT 134
STEP = PAY-BILLS (intermediate), LEFT = STEP-SAVE (final answer).
Reward (rl.rs reward_numeric): 1.0 exact LEFT + 0.1 exact STEP + 0.05 format
- tiny length penalty. Format-only gaming caps at ~0.04.

Train/held-out are disjoint (pay,bills,save) tuples, same distribution.
Seed fixed; regenerate with: python3 gen_data.py
"""
import random, os

SEED = 42
N_TRAIN, N_HELDOUT = 6000, 400
rng = random.Random(SEED)
seen, rows = set(), []
while len(rows) < N_TRAIN + N_HELDOUT:
    pay = rng.randint(140, 340)
    bills = rng.randint(35, 125)
    save = rng.randint(15, 95)
    step, left = pay - bills, pay - bills - save
    if left < 12 or step < 40:
        continue
    key = (pay, bills, save)
    if key in seen:
        continue
    seen.add(key)
    rows.append((pay, bills, save, step, left))
rng.shuffle(rows)
train, heldout = rows[:N_TRAIN], rows[N_TRAIN:]
assert not ({r[:3] for r in train} & {r[:3] for r in heldout}), "overlap!"

here = os.path.dirname(os.path.abspath(__file__))
for name, part in [("train.txt", train), ("heldout.txt", heldout)]:
    with open(os.path.join(here, name), "w") as f:
        for pay, bills, save, step, left in part:
            f.write(f"PAY {pay} BILLS {bills} SAVE {save} => STEP {step} LEFT {left}\n")

def stats(part, name):
    lefts = [r[4] for r in part]
    borrow = sum(1 for p, b, s, st, l in part
                 if p % 10 < b % 10 or st % 10 < s % 10) / len(part)
    print(f"{name}: n={len(part)} LEFT range {min(lefts)}-{max(lefts)} "
          f"mean {sum(lefts)/len(lefts):.1f} units-borrow in {borrow:.0%} of rows")
stats(train, "train"); stats(heldout, "heldout")
print("examples:", [f"PAY {p} BILLS {b} SAVE {s} => STEP {st} LEFT {l}"
                     for p, b, s, st, l in heldout[:3]])
