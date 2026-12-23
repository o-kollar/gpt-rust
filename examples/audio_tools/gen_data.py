#!/usr/bin/env python3
"""Generate synthetic voice-command dataset with Piper TTS (data-gen only)."""
import json, os, random, wave, io, sys
import numpy as np
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.abspath(__file__))
VOICES = {
    "en": ["en_US-lessac-medium", "en_US-amy-medium", "en_US-ryan-medium"],
    "en_heldout": ["en_US-joe-medium"],
    "sk": ["sk_SK-lili-medium"],
}
PERIODS = ["today", "yesterday", "this_week", "last_week"]
PERIOD_EN = {"today": ["today", "this morning"], "yesterday": ["yesterday", "last night"],
             "this_week": ["this week", "the past week"], "last_week": ["last week", "the previous week"]}
PERIOD_SK = {"today": ["dnes", "dnešnú noc"], "yesterday": ["včera", "minulú noc"],
             "this_week": ["tento týždeň", "za tento týždeň"], "last_week": ["minulý týždeň", "za minulý týždeň"]}
TYPES = ["cycling", "running", "walking"]
TYPE_EN = {"cycling": ["cycling", "bike", "cycling activities"], "running": ["running", "runs", "running activities"],
           "walking": ["walking", "walks", "walking activities"]}
TYPE_SK = {"cycling": ["cyklistické", "na bicykli", "cyklo"], "running": ["bežecké", "behy", "na behanie"],
           "walking": ["chôdzové", "prechádzky", "na chôdzu"]}
CATS = ["groceries", "dining", "transport", "shopping"]
CAT_EN = {"groceries": ["groceries", "food shopping", "supermarket"], "dining": ["dining", "restaurants", "eating out"],
          "transport": ["transport", "travel", "getting around"], "shopping": ["shopping", "purchases", "buying things"],
          "health": ["health", "healthcare", "medical"]}
CAT_SK = {"groceries": ["potraviny", "jedlo z obchodu", "nákupy potravín"], "dining": ["reštaurácie", "jedlo vonku", "stravovanie"],
          "transport": ["dopravu", "cestovanie", "doprava"], "shopping": ["nákupy", "nakupovanie", "veci"],
          "health": ["zdravie", "zdravotníctvo", "lekára"]}
LIMITS = [3, 5, 10]
AMOUNTS = [50, 100, 150, 200, 300, 500]
NUM_SK = {3: "tri", 5: "päť", 10: "desať", 50: "päťdesiat", 100: "sto", 150: "stopäťdesiat",
          200: "dvesto", 300: "tristo", 500: "päťsto"}
FILLER_EN = ["", "", "please ", "hey, ", "um, ", "okay, "]
FILLER_SK = ["", "", "prosím ", "hej, ", "no, ", "dobre, "]

# (train_templates, heldout_templates) per tool per lang; {p}=period {t}=type {n}=number {c}=category
T = {
"get_sleep": {
 "en": (["how did i sleep {p}", "show my sleep {p}", "how was my sleep {p}", "sleep report for {p}",
         "tell me about my sleep {p}", "did i sleep well {p}", "my sleep stats {p}", "how long did i sleep {p}"],
        ["what was my sleep like {p}", "give me the sleep numbers {p}", "check how i slept {p}", "sleep quality {p} please"]),
 "sk": (["ako som spal {p}", "ukáž mi spánok {p}", "aký bol môj spánok {p}", "spánok {p}",
         "povedz mi o mojom spánku {p}", "spal som dobre {p}", "moje štatistiky spánku {p}", "ako dlho som spal {p}"],
        ["aký som mal spánok {p}", "daj mi čísla o spánku {p}", "skontroluj ako som spal {p}", "kvalita spánku {p} prosím"])},
"get_hrv": {
 "en": (["what is my hrv {p}", "show hrv {p}", "my heart rate variability {p}", "hrv status {p}",
         "how is my hrv {p}", "check my hrv {p}", "hrv report {p}", "tell me my hrv {p}"],
        ["give me hrv numbers {p}", "is my hrv balanced {p}", "look at my heart rate variability {p}", "hrv reading {p}"]),
 "sk": (["aké je moje hrv {p}", "ukáž hrv {p}", "moja variabilita srdcového tepu {p}", "stav hrv {p}",
         "ako je na tom moje hrv {p}", "skontroluj moje hrv {p}", "hrv report {p}", "povedz mi moje hrv {p}"],
        ["daj mi čísla hrv {p}", "je moje hrv vyvážené {p}", "pozri moju variabilitu tepu {p}", "hodnota hrv {p}"])},
"get_activities": {
 "en": (["show my last {n} {t} activities", "list {n} recent {t}", "my latest {n} {t}", "show {n} {t} sessions",
         "recent {t} activities top {n}", "give me {n} last {t}", "what were my last {n} {t}", "display {n} {t} workouts"],
        ["pull up {n} of my {t}", "i want to see {n} recent {t}", "fetch my {n} newest {t}", "{n} latest {t} please"]),
 "sk": (["ukáž moje posledné {n} {t} aktivity", "vypíš {n} nedávnych {t}", "moje najnovšie {n} {t}", "ukáž {n} {t} tréningy",
         "nedávne {t} aktivity top {n}", "daj mi {n} posledných {t}", "aké boli moje posledné {n} {t}", "zobraz {n} {t} cvičenia"],
        ["nájdi {n} mojich {t}", "chcem vidieť {n} nedávnych {t}", "prines moje {n} najnovšie {t}", "{n} najnovších {t} prosím"])},
"get_recovery": {
 "en": (["how is my recovery", "am i recovered", "show my recovery status", "recovery check",
         "how recovered am i", "body battery status", "am i ready to train", "check my readiness"],
        ["give me a recovery update", "how is my body battery", "should i train hard today", "readiness report please"]),
 "sk": (["ako je moja regenerácia", "som zregenerovaný", "ukáž stav regenerácie", "kontrola regenerácie",
         "ako som zregenerovaný", "stav body battery", "som pripravený trénovať", "skontroluj moju pripravenosť"],
        ["daj mi update o regenerácii", "ako je moja body battery", "mám dnes tvrdo trénovať", "report o pripravenosti prosím"])},
"get_safe_to_spend": {
 "en": (["how much can i spend today", "what is safe to spend", "show safe to spend", "how much money can i spend",
         "what can i spend today", "safe spending amount", "how much is left to spend", "check my safe to spend"],
        ["give me my spending allowance", "how much room do i have in the budget", "what is my daily spending limit", "spending budget for today"]),
 "sk": (["koľko môžem dnes minúť", "koľko je bezpečné minúť", "ukáž bezpečnú sumu na míňanie", "koľko peňazí môžem minúť",
         "čo môžem dnes minúť", "bezpečná suma na míňanie", "koľko mi ostáva na míňanie", "skontroluj koľko môžem minúť"],
        ["daj mi môj limit na míňanie", "koľko priestoru mám v rozpočte", "aký je môj denný limit míňania", "rozpočet na míňanie na dnes"])},
"ask_spending": {
 "en": (["how much did i spend on {c} {p}", "spending on {c} {p}", "what did {c} cost me {p}", "show {c} spending {p}",
         "how much for {c} {p}", "my {c} expenses {p}", "total spent on {c} {p}", "check {c} costs {p}"],
        ["give me the {c} total {p}", "how expensive was {c} {p}", "look up {c} spending {p}", "{c} bill {p} please"]),
 "sk": (["koľko som minul na {c} {p}", "míňanie na {c} {p}", "čo ma stálo {c} {p}", "ukáž výdavky na {c} {p}",
         "koľko za {c} {p}", "moje výdavky na {c} {p}", "celkom minuté na {c} {p}", "skontroluj náklady na {c} {p}"],
        ["daj mi súčet za {c} {p}", "aké drahé bolo {c} {p}", "nájdi výdavky na {c} {p}", "účet za {c} {p} prosím"])},
"get_subscriptions": {
 "en": (["show my subscriptions", "list subscriptions", "what subscriptions do i have", "my recurring payments",
         "show recurring charges", "which subscriptions am i paying", "subscription list", "check my subscriptions"],
        ["give me all my subscriptions", "what am i subscribed to", "recurring bills please", "look up my subscriptions"]),
 "sk": (["ukáž moje predplatné", "vypíš predplatné", "aké predplatné mám", "moje opakované platby",
         "ukáž opakované poplatky", "ktoré predplatné platím", "zoznam predplatného", "skontroluj moje predplatné"],
        ["daj mi všetky moje predplatné", "čo mám predplatené", "opakované účty prosím", "nájdi moje predplatné"])},
"set_limit": {
 "en": (["set {c} limit to {n} euros", "limit {c} to {n} euros", "set a limit of {n} euros for {c}",
         "cap {c} spending at {n} euros", "change {c} limit to {n}", "make the {c} limit {n} euros",
         "{c} budget limit {n} euros", "set monthly {c} limit {n} euros"],
        ["put a {n} euro cap on {c}", "i want {c} limited to {n} euros", "adjust {c} limit to {n} euros", "{c} limit should be {n} euros"]),
 "sk": (["nastav limit na {c} na {n} eur", "obmedz {c} na {n} eur", "nastav limit {n} eur pre {c}",
         "zastropuj míňanie na {c} na {n} eur", "zmeň limit na {c} na {n}", "sprav limit na {c} {n} eur",
         "rozpočtový limit na {c} {n} eur", "nastav mesačný limit na {c} {n} eur"],
        ["daj strop {n} eur na {c}", "chcem {c} obmedzené na {n} eur", "uprav limit na {c} na {n} eur", "limit na {c} má byť {n} eur"])},
}
TOOLS = list(T.keys())

def make_example(rng, tool, lang, heldout):
    templates = T[tool][lang][1 if heldout else 0]
    tpl = rng.choice(templates)
    text, call = tpl, None
    if tool in ("get_sleep", "get_hrv"):
        p = rng.choice(PERIODS)
        text = text.format(p=rng.choice((PERIOD_EN if lang == "en" else PERIOD_SK)[p]))
        call = f"CALL {tool}(period={p})"
    elif tool == "get_activities":
        t, n = rng.choice(TYPES), rng.choice(LIMITS)
        text = text.format(t=rng.choice((TYPE_EN if lang == "en" else TYPE_SK)[t]),
                           n=n if lang == "en" else NUM_SK[n])
        call = f"CALL get_activities(type={t},limit={n})"
    elif tool == "ask_spending":
        c, p = rng.choice(CATS), rng.choice(PERIODS)
        text = text.format(c=rng.choice((CAT_EN if lang == "en" else CAT_SK)[c]),
                           p=rng.choice((PERIOD_EN if lang == "en" else PERIOD_SK)[p]))
        call = f"CALL ask_spending(target={c},period={p})"
    elif tool == "set_limit":
        c, n = rng.choice(CATS + ["health"]), rng.choice(AMOUNTS)
        text = text.format(c=rng.choice((CAT_EN if lang == "en" else CAT_SK)[c]),
                           n=n if lang == "en" else NUM_SK[n])
        call = f"CALL set_limit(category={c},amount={n})"
    else:
        call = f"CALL {tool}()"
    filler = rng.choice(FILLER_EN if lang == "en" else FILLER_SK)
    return filler + text, call

def build_split(name, per_tool, heldout, seed):
    rng = random.Random(seed)
    rows = []
    for tool in TOOLS:
        for i in range(per_tool):
            lang = "en" if i % 2 == 0 else "sk"
            text, call = make_example(rng, tool, lang, heldout)
            if lang == "en":
                voice = rng.choice(VOICES["en_heldout"] if heldout else VOICES["en"])
            else:
                voice = VOICES["sk"][0]
            rows.append({"split": name, "tool": tool, "lang": lang, "text": text,
                         "call": call, "voice": voice, "seed": rng.randrange(1 << 30)})
    rng.shuffle(rows)
    for i, r in enumerate(rows):
        r["idx"] = i
        r["wav"] = f"data/wav/{name}/{i:05d}.wav"
    return rows

_voice_cache = {}
def synth(job):
    from piper import PiperVoice
    from piper.config import SynthesisConfig
    r = job
    rng = random.Random(r["seed"])
    if r["voice"] not in _voice_cache:
        _voice_cache[r["voice"]] = PiperVoice.load(os.path.join(ROOT, "piper/voices", r["voice"] + ".onnx"))
    voice = _voice_cache[r["voice"]]
    cfg = SynthesisConfig(length_scale=rng.uniform(0.9, 1.15),
                          noise_scale=rng.uniform(0.5, 0.8),
                          noise_w_scale=rng.uniform(0.7, 1.0))
    chunks = list(voice.synthesize(r["text"], syn_config=cfg))
    audio = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
    sr = chunks[0].sample_rate
    # resample to 16k (linear; also serves as speed/pitch augmentation)
    speed = rng.uniform(0.92, 1.08)
    n_out = int(len(audio) * 16000 / sr / speed)
    audio = np.interp(np.linspace(0, len(audio) - 1, n_out), np.arange(len(audio)), audio).astype(np.float32)
    audio *= rng.uniform(0.6, 1.0)
    if rng.random() < 0.5:  # noise at 18-32 dB SNR
        snr = rng.uniform(18, 32)
        p = np.mean(audio ** 2) + 1e-9
        audio = audio + np.random.RandomState(r["seed"]).randn(len(audio)).astype(np.float32) * np.sqrt(p / 10 ** (snr / 10))
    pad = int(rng.uniform(0.02, 0.25) * 16000)
    audio = np.concatenate([np.zeros(pad, np.float32), audio, np.zeros(pad, np.float32)])
    audio = np.clip(audio, -1, 1)
    path = os.path.join(ROOT, r["wav"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes((audio * 32767).astype(np.int16).tobytes())
    return r["idx"]

if __name__ == "__main__":
    splits = [("train", 200, False, 42), ("val", 50, False, 43), ("heldout", 50, True, 44)]
    all_rows = []
    for name, per_tool, heldout, seed in splits:
        rows = build_split(name, per_tool, heldout, seed)
        all_rows += rows
        print(name, len(rows), flush=True)
    with Pool(4) as pool:
        for i, _ in enumerate(pool.imap_unordered(synth, all_rows, chunksize=16)):
            if i % 500 == 0:
                print("synth", i, "/", len(all_rows), flush=True)
    with open(os.path.join(ROOT, "data/manifest.jsonl"), "w") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("done", len(all_rows))
