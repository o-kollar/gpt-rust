#!/usr/bin/env python3
"""Multi-turn audio dialogues: reuse single-turn clips as turn 1, synthesize
follow-up / clarification clips with Piper in the same voice."""
import json, os, random, re, wave, hashlib
import numpy as np
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.abspath(__file__))
AUDIO = ROOT  # single-turn clips/manifest from gen_data.py in this dir
PERIODS = ["today", "yesterday", "this_week", "last_week"]
P_EN = {"today": "today", "yesterday": "yesterday", "this_week": "this week", "last_week": "last week"}
P_SK = {"today": "dnes", "yesterday": "včera", "this_week": "tento týždeň", "last_week": "minulý týždeň"}
CATS = ["groceries", "dining", "transport", "shopping"]
C_EN = {"groceries": "groceries", "dining": "dining", "transport": "transport", "shopping": "shopping", "health": "health"}
C_SK = {"groceries": "potraviny", "dining": "reštaurácie", "transport": "dopravu", "shopping": "nákupy", "health": "zdravie"}
TYPES = ["cycling", "running", "walking"]
T_EN = {"cycling": "cycling", "running": "running", "walking": "walking"}
T_SK = {"cycling": "cyklistické", "running": "bežecké", "walking": "chôdzové"}
AMOUNTS = [50, 100, 150, 200, 300, 500]
NUM_SK = {3: "tri", 5: "päť", 10: "desať", 50: "päťdesiat", 100: "sto", 150: "stopäťdesiat",
          200: "dvesto", 300: "tristo", 500: "päťsto"}
LIMITS = [3, 5, 10]

# follow-up templates: (train, heldout) per kind per lang; {p}{c}{t}{n} slots
F = {
 "period_change": {
  "en": (["and {p}", "what about {p}", "same for {p}", "now {p}"], ["how about {p} instead", "{p} please", "check {p} too"]),
  "sk": (["a {p}", "čo {p}", "to isté {p}", "teraz {p}"], ["radšej {p}", "{p} prosím", "skontroluj aj {p}"])},
 "correction_period": {
  "en": (["no, {p}", "sorry, {p}", "i meant {p}"], ["actually {p}", "not that, {p}"]),
  "sk": (["nie, {p}", "prepáč, {p}", "myslel som {p}"], ["vlastne {p}", "nie to, {p}"])},
 "category_change": {
  "en": (["and {c}", "what about {c}", "same for {c}", "now {c}"], ["how about {c} instead", "{c} please", "check {c} too"]),
  "sk": (["a {c}", "čo {c}", "to isté na {c}", "teraz {c}"], ["radšej {c}", "{c} prosím", "skontroluj aj {c}"])},
 "correction_category": {
  "en": (["no, {c}", "sorry, {c}", "i meant {c}"], ["actually {c}", "not that, {c}"]),
  "sk": (["nie, {c}", "prepáč, {c}", "myslel som {c}"], ["vlastne {c}", "nie to, {c}"])},
 "type_change": {
  "en": (["and {t}", "what about {t}", "same for {t}"], ["how about {t} instead", "{t} please"]),
  "sk": (["a {t}", "čo {t}", "to isté {t}"], ["radšej {t}", "{t} prosím"])},
 "limit_change": {
  "en": (["show {n} instead", "make it {n}", "only {n} please"], ["{n} is enough", "change to {n}"]),
  "sk": (["ukáž radšej {n}", "sprav {n}", "len {n} prosím"], ["stačí {n}", "zmeň na {n}"])},
 "amount_change": {
  "en": (["make it {n} euros", "change to {n}", "{n} instead"], ["{n} euros please", "set {n} then"]),
  "sk": (["sprav {n} eur", "zmeň na {n}", "radšej {n}"], ["{n} eur prosím", "nastav {n}"])},
 "thanks": {
  "en": (["thanks, that is all", "perfect thanks", "great, done"], ["thank you, enough", "okay that is it"]),
  "sk": (["ďakujem, to je všetko", "super ďakujem", "dobre, hotovo"], ["vďaka, stačí", "ok, to je ono"])},
 "recall_result": {
  "en": (["how much was that again", "what was the total", "repeat the amount"], ["remind me of the number", "and the total was"]),
  "sk": (["koľko to bolo", "aký bol súčet", "zopakuj sumu"], ["pripomeň mi číslo", "a súčet bol"])},
 "limit_from_result": {
  "en": (["set a limit of that amount", "cap it at that", "make that the limit"], ["use that as the limit", "limit it to the same"]),
  "sk": (["nastav limit na tú sumu", "zastropuj to na toľko", "sprav z toho limit"], ["použi to ako limit", "obmedz to na to isté"])},
}
# switch-tool short phrases per target tool
SW = {
 "get_sleep": {"en": (["and my sleep", "how about sleep"], ["sleep too please"]), "sk": (["a môj spánok", "čo spánok"], ["aj spánok prosím"])},
 "get_hrv": {"en": (["and my hrv", "how about hrv"], ["hrv too please"]), "sk": (["a moje hrv", "čo hrv"], ["aj hrv prosím"])},
 "get_recovery": {"en": (["and my recovery", "am i recovered"], ["recovery too"]), "sk": (["a moja regenerácia", "som zregenerovaný"], ["aj regeneráciu"])},
 "get_safe_to_spend": {"en": (["and safe to spend", "how much can i spend"], ["spending allowance too"]), "sk": (["a koľko môžem minúť", "bezpečná suma"], ["aj limit míňania"])},
 "get_subscriptions": {"en": (["and my subscriptions", "subscriptions too"], ["recurring payments please"]), "sk": (["a moje predplatné", "aj predplatné"], ["opakované platby prosím"])},
}
# clarification: ambiguous initial -> ASK(slot) -> fill -> CALL
CLARIFY = [
  # (kind, ask, ambiguous en/sk train, held, fill templates)
  ("clarify_spending", "ASK(category)",
   {"en": ["how much did i spend", "show my spending", "what did i spend"],
    "sk": ["koľko som minul", "ukáž moje míňanie", "čo som minul"]},
   {"en": ["my spending please", "total spent"], "sk": ["moje výdavky prosím", "celkom minuté"]}),
  ("clarify_activities", "ASK(type)",
   {"en": ["show my activities", "my recent workouts", "list activities"],
    "sk": ["ukáž moje aktivity", "moje nedávne tréningy", "vypíš aktivity"]},
   {"en": ["activities please", "my workouts"], "sk": ["aktivity prosím", "moje cvičenia"]}),
  ("clarify_limit", "ASK(amount)",
   {"en": ["set a limit for groceries", "cap my groceries", "limit groceries spending"],
    "sk": ["nastav limit na potraviny", "obmedz potraviny", "limit na míňanie potravín"]},
   {"en": ["groceries limit please", "cap groceries"], "sk": ["limit potravín prosím", "zastropuj potraviny"]}),
]

def parse_call(call):
    m = re.match(r"CALL (\w+)\((.*)\)", call)
    args = {}
    if m.group(2):
        for a in m.group(2).split(","):
            k, v = a.split("=")
            args[k] = v
    return m.group(1), args

def fmt_call(tool, args):
    order = ["target", "category", "type", "period", "limit", "amount"]
    parts = [f"{k}={args[k]}" for k in order if k in args]
    return f"CALL {tool}({','.join(parts)})"

def result_text(tool, args, rng):
    if tool == "ask_spending":
        total = rng.choice(AMOUNTS)
        return f"spending {args['target']} {args['period']} total={total} eur", total
    if tool in ("get_sleep", "get_hrv"):
        return f"{tool[4:]} {args['period']} score={rng.randint(55,95)}", None
    if tool == "get_activities":
        return f"activities {args['type']} count={args['limit']} km={rng.randint(20,300)}", None
    if tool == "set_limit":
        return f"limit {args['category']} set={args['amount']} eur", None
    return f"{tool} ok value={rng.randint(10,99)}", None

def pick(rng, options, exclude):
    return rng.choice([o for o in options if o != exclude])

def followup(rng, lang, held, tool, args, total):
    """Return (kind, text, action, new_tool, new_args) or None."""
    kinds = ["thanks", "switch_tool"]
    if "period" in args: kinds += ["period_change", "correction_period"]
    if tool == "ask_spending": kinds += ["category_change", "correction_category", "recall_result", "limit_from_result"]
    if tool == "set_limit": kinds += ["category_change", "amount_change"]
    if tool == "get_activities": kinds += ["type_change", "limit_change"]
    kind = rng.choice(kinds)
    P = P_EN if lang == "en" else P_SK
    C = C_EN if lang == "en" else C_SK
    T = T_EN if lang == "en" else T_SK
    def tpl(k):
        return rng.choice(F[k][lang][1 if held else 0])
    if kind == "thanks":
        return kind, tpl(kind), "ANSWER(done)", tool, args
    if kind == "switch_tool":
        tgt = pick(rng, list(SW.keys()), tool)
        text = rng.choice(SW[tgt][lang][1 if held else 0])
        na = {"period": args.get("period", "today")} if tgt in ("get_sleep", "get_hrv") else {}
        return kind, text, fmt_call(tgt, na), tgt, na
    if kind in ("period_change", "correction_period"):
        na = dict(args); na["period"] = pick(rng, PERIODS, args["period"])
        return kind, tpl(kind).format(p=P[na["period"]]), fmt_call(tool, na), tool, na
    if kind in ("category_change", "correction_category"):
        key = "target" if tool == "ask_spending" else "category"
        na = dict(args); na[key] = pick(rng, CATS, args[key])
        return kind, tpl(kind).format(c=C[na[key]]), fmt_call(tool, na), tool, na
    if kind == "type_change":
        na = dict(args); na["type"] = pick(rng, TYPES, args["type"])
        return kind, tpl(kind).format(t=T[na["type"]]), fmt_call(tool, na), tool, na
    if kind == "limit_change":
        na = dict(args); na["limit"] = str(pick(rng, LIMITS, int(args["limit"])))
        n = na["limit"] if lang == "en" else NUM_SK[int(na["limit"])]
        return kind, tpl(kind).format(n=n), fmt_call(tool, na), tool, na
    if kind == "amount_change":
        na = dict(args); na["amount"] = str(pick(rng, AMOUNTS, int(args["amount"])))
        n = na["amount"] if lang == "en" else NUM_SK[int(na["amount"])]
        return kind, tpl(kind).format(n=n), fmt_call(tool, na), tool, na
    if kind == "recall_result":
        return kind, tpl(kind), f"ANSWER({total})", tool, args
    if kind == "limit_from_result":
        na = {"category": args["target"], "amount": str(total)}
        return kind, tpl(kind), fmt_call("set_limit", na), "set_limit", na
    return None

def build_dialogues(rows, split, held, seed, n_clarify):
    rng = random.Random(seed)
    dialogues = []
    for r in rows:
        tool, args = parse_call(r["call"])
        res, total = result_text(tool, args, rng)
        turns = [{"wav": r["wav"], "text": r["text"], "kind": "initial", "action": r["call"], "result": res}]
        fu = followup(rng, r["lang"], held, tool, args, total)
        kind, text, action, tool2, args2 = fu
        res2, total2 = (result_text(tool2, args2, rng) if action.startswith("CALL") else ("", None))
        turns.append({"text": text, "kind": kind, "action": action, "result": res2, "voice": r["voice"], "lang": r["lang"]})
        if rng.random() < 0.3 and action.startswith("CALL"):
            fu2 = followup(rng, r["lang"], held, tool2, args2, total2 if total2 else total)
            if fu2:
                k3, t3, a3, _, _ = fu2
                turns.append({"text": t3, "kind": k3, "action": a3, "result": "", "voice": r["voice"], "lang": r["lang"]})
        dialogues.append({"split": split, "lang": r["lang"], "voice": r["voice"], "turns": turns})
    # clarification dialogues (fully synthesized)
    voices_en = ["en_US-joe-medium"] if held else ["en_US-lessac-medium", "en_US-amy-medium", "en_US-ryan-medium"]
    for i in range(n_clarify):
        kind, ask, amb_train, amb_held = CLARIFY[i % len(CLARIFY)]
        lang = "en" if i % 2 == 0 else "sk"
        voice = rng.choice(voices_en) if lang == "en" else "sk_SK-lili-medium"
        amb = rng.choice((amb_held if held else amb_train)[lang])
        if kind == "clarify_spending":
            cat = rng.choice(CATS); per = rng.choice(PERIODS)
            fill = (C_EN if lang == "en" else C_SK)[cat]
            call = fmt_call("ask_spending", {"target": cat, "period": per})
            # period not spoken: default this_week in gold? keep period=this_week fixed
            call = fmt_call("ask_spending", {"target": cat, "period": "this_week"})
        elif kind == "clarify_activities":
            typ = rng.choice(TYPES)
            fill = (T_EN if lang == "en" else T_SK)[typ]
            call = fmt_call("get_activities", {"type": typ, "limit": "5"})
        else:
            amt = rng.choice(AMOUNTS)
            fill = str(amt) if lang == "en" else NUM_SK[amt]
            call = fmt_call("set_limit", {"category": "groceries", "amount": str(amt)})
        tool, args = parse_call(call)
        res, _ = result_text(tool, args, rng)
        dialogues.append({"split": split, "lang": lang, "voice": voice, "turns": [
            {"text": amb, "kind": kind, "action": ask, "result": "", "voice": voice, "lang": lang},
            {"text": fill, "kind": "clarify_fill", "action": call, "result": res, "voice": voice, "lang": lang},
        ]})
    rng.shuffle(dialogues)
    return dialogues

_voice_cache = {}
def synth(job):
    from piper import PiperVoice
    from piper.config import SynthesisConfig
    text, voice_name, path, seed = job
    if os.path.exists(path):
        return path
    rng = random.Random(seed)
    if voice_name not in _voice_cache:
        _voice_cache[voice_name] = PiperVoice.load(os.path.join(AUDIO, "piper/voices", voice_name + ".onnx"))
    voice = _voice_cache[voice_name]
    cfg = SynthesisConfig(length_scale=rng.uniform(0.9, 1.15), noise_scale=rng.uniform(0.5, 0.8),
                          noise_w_scale=rng.uniform(0.7, 1.0))
    chunks = list(voice.synthesize(text, syn_config=cfg))
    audio = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
    sr = chunks[0].sample_rate
    speed = rng.uniform(0.92, 1.08)
    n_out = int(len(audio) * 16000 / sr / speed)
    audio = np.interp(np.linspace(0, len(audio) - 1, n_out), np.arange(len(audio)), audio).astype(np.float32)
    audio *= rng.uniform(0.6, 1.0)
    if rng.random() < 0.5:
        snr = rng.uniform(18, 32)
        pw = np.mean(audio ** 2) + 1e-9
        audio = audio + np.random.RandomState(seed).randn(len(audio)).astype(np.float32) * np.sqrt(pw / 10 ** (snr / 10))
    pad = int(rng.uniform(0.02, 0.25) * 16000)
    audio = np.clip(np.concatenate([np.zeros(pad, np.float32), audio, np.zeros(pad, np.float32)]), -1, 1)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes((audio * 32767).astype(np.int16).tobytes())
    return path

if __name__ == "__main__":
    rows = [json.loads(l) for l in open(os.path.join(AUDIO, "data/manifest.jsonl"))]
    all_d = []
    for split, held, seed, nclar in [("train", False, 101, 240), ("val", False, 102, 60), ("heldout", True, 103, 60)]:
        subset = [r for r in rows if r["split"] == split]
        d = build_dialogues(subset, split, held, seed, nclar)
        print(split, len(d), "dialogues", sum(len(x["turns"]) for x in d), "turns")
        all_d += d
    # assign wav paths for synthesized turns (cache by voice+text+variant)
    jobs = {}
    for d in all_d:
        for t in d["turns"]:
            if "wav" not in t:
                h = hashlib.md5(f"{t['voice']}|{t['text']}".encode()).hexdigest()[:12]
                t["wav"] = f"data_mt/wav/{h}.wav"
                jobs[t["wav"]] = (t["text"], t["voice"], os.path.join(ROOT, t["wav"]),
                                  int(h[:8], 16))
    print("unique synth clips", len(jobs))
    with Pool(4) as pool:
        for i, _ in enumerate(pool.imap_unordered(synth, list(jobs.values()), chunksize=16)):
            if i % 200 == 0: print("synth", i)
    with open(os.path.join(ROOT, "data_mt/manifest.jsonl"), "w") as f:
        for d in all_d:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print("done")
