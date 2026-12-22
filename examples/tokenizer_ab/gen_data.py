#!/usr/bin/env python3
"""Synthetic EN/SK tool-calling data for tokenizer A/B.

Train and held-out use disjoint paraphrase templates; held-out also uses
unseen merchants and amounts. No real financial data.
"""
import random
from pathlib import Path

rng = random.Random(42)
out = Path(__file__).parent
categories = ["groceries", "eating_out", "transport", "shopping", "bills", "health", "fun", "cash"]
periods = ["this_week", "last_week", "this_month", "last_month", "last_30_days"]
merchants_train = ["tesco", "lidl", "kaufland", "billa", "bolt", "wolt", "netflix", "spotify"]
merchants_held = ["freshmarket", "yeme", "alza", "mall", "gymbeam", "dr_max"]

# (train templates, heldout templates, call builder)
def make(kind, held):
    cat, per = rng.choice(categories), rng.choice(periods)
    merch = rng.choice(merchants_held if held else merchants_train)
    amount = rng.choice([37, 83, 129, 264, 518, 940] if held else [25, 50, 75, 100, 150, 200, 300, 500])
    days = rng.choice([3, 5, 9, 14, 21] if held else [7, 10, 14, 30])
    if kind == 0:
        q = rng.choice([
            f"how much did I spend on {cat} {per.replace('_',' ')}",
            f"koľko som minul na {cat} {per}",
            f"show my {cat} spending for {per}",
        ] if not held else [
            f"what did {cat} cost me {per.replace('_',' ')}",
            f"pozri výdavky {cat} za {per}",
            f"total for {cat}, period {per}, please",
        ])
        call = f"get_spend(category={cat},period={per})"
    elif kind == 1:
        q = rng.choice([
            f"how much did I pay at {merch} {per.replace('_',' ')}",
            f"koľko som zaplatil v {merch} {per}",
        ] if not held else [
            f"what went to {merch} {per.replace('_',' ')}",
            f"súčet platieb {merch} za {per}",
        ])
        call = f"get_merchant_spend(merchant={merch},period={per})"
    elif kind == 2:
        q = rng.choice(["show my subscriptions", "aké mám predplatné", "list recurring payments"] if not held else
                       ["which subscriptions do I pay", "vypíš opakované platby", "recurring charges please"])
        call = "list_subscriptions()"
    elif kind == 3:
        q = rng.choice(["when do I usually blow my salary", "kedy zvyknem minúť výplatu", "show my danger window"] if not held else
                       ["which days are risky for my spending", "kedy míňam najviac po výplate", "where is my blowout window"])
        call = "get_danger_window()"
    elif kind == 4:
        q = rng.choice([f"forecast my balance for {per}", f"predpoveď na {per}", f"will I make it {per.replace('_',' ')}"] if not held else
                       [f"how will {per} end for my money", f"ako dopadne {per}", f"project my spending {per.replace('_',' ')}"])
        call = f"forecast(period={per})"
    elif kind == 5:
        q = rng.choice([f"what bills are due in {days} days", f"aké účty ma čakajú do {days} dní"] if not held else
                       [f"upcoming bills within {days} days", f"čo musím zaplatiť do {days} dní"])
        call = f"get_bills(days={days})"
    elif kind == 6:
        q = rng.choice([f"set a {cat} limit of {amount} euros", f"nastav limit {cat} na {amount} eur"] if not held else
                       [f"cap {cat} at {amount} euros", f"limit pre {cat}: {amount} eur"])
        call = f"set_limit(category={cat},amount={amount})"
    else:
        q = rng.choice([f"compare {cat} spending {per.replace('_',' ')} with usual", f"porovnaj {cat} {per} s bežným"] if not held else
                       [f"is {cat} higher than usual {per.replace('_',' ')}", f"je {cat} za {per} nad priemerom"])
        call = f"compare_spend(category={cat},period={per})"
    return f"USER {q} => <tool_call>{call}</tool_call>"

train = [make(i % 8, False) for i in range(12000)]
held = [make(i % 8, True) for i in range(800)]
rng.shuffle(train); rng.shuffle(held)
(out / "train.txt").write_text("\n".join(train) + "\n")
(out / "heldout.txt").write_text("\n".join(held) + "\n")
print(f"train={len(train)} heldout={len(held)}")
