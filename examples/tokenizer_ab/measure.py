#!/usr/bin/env python3
"""Measure tokens/doc for a tokenizer JSON, replicating Rust encode."""
import json, sys, time
from pathlib import Path

def split_pre_tokens(b: bytes, syntax=False):
    chunks, i = [], 0
    word = lambda x: x >= 0x80 or x == 95 or 65 <= x <= 90 or 97 <= x <= 122
    cont = lambda x: word(x) or 48 <= x <= 57
    while i < len(b):
        start, x = i, b[i]
        if x == 32 and i + 1 < len(b) and (word(b[i+1]) or 48 <= b[i+1] <= 57):
            i += 1
            if 48 <= b[i] <= 57:
                n = 0
                while i < len(b) and 48 <= b[i] <= 57 and (syntax or n < 3): i += 1; n += 1
            else:
                while i < len(b) and cont(b[i]): i += 1
        elif word(x):
            while i < len(b) and cont(b[i]): i += 1
        elif 48 <= x <= 57:
            n = 0
            while i < len(b) and 48 <= b[i] <= 57 and (syntax or n < 3): i += 1; n += 1
        elif x in b" \t\r\n\x0b\x0c":
            while i < len(b) and b[i] in b" \t\r\n\x0b\x0c": i += 1
        else:
            i += 1 if x < 0x80 else 4 if x >= 0xF0 else 3 if x >= 0xE0 else 2 if x >= 0xC0 else 1
            i = min(i, len(b))
            if syntax and x < 128 and chr(x) in "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~":
                while i < len(b) and i-start < 3 and b[i] < 128 and chr(b[i]) in "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~":
                    i += 1
        if syntax:
            while True:
                chunk=b[start:i]
                if any(48<=c<=57 for c in chunk) and i+1 < len(b) and b[i] in b".,-/" and 48<=b[i+1]<=57 and 48<=chunk[-1]<=57:
                    i += 1; n=0
                    while i < len(b) and 48<=b[i]<=57 and (syntax or n<3): i+=1; n+=1
                else: break
            if i < len(b):
                chunk=b[start:i]; last=chunk[-1]
                if (cont(last) or 48<=last<=57) and b[i] in b"(=,)": i += 1
        chunks.append(b[start:i])
    return chunks

class Tok:
    def __init__(self, path):
        d = json.loads(Path(path).read_text())
        self.merges = {(a,b): (rank,new) for rank,(a,b,new) in enumerate(d["merges"])}
        self.specials = sorted(d["special_tokens"], key=lambda x: -len(x[0]))
        self.boundary = d.get("pre_tokenizer") in ("boundary", "syntax")
        self.syntax = d.get("pre_tokenizer") == "syntax"
    def chunk(self, b):
        ids = list(b)  # byte IDs are identity in format v2
        while len(ids) >= 2:
            best = None
            for i in range(len(ids)-1):
                m = self.merges.get((ids[i],ids[i+1]))
                if m and (best is None or m[0] < best[0]): best = (m[0], ids[i], ids[i+1], m[1])
            if best is None: break
            _,a,bb,new = best; out=[]; i=0
            while i < len(ids):
                if i+1 < len(ids) and ids[i]==a and ids[i+1]==bb: out.append(new); i+=2
                else: out.append(ids[i]); i+=1
            ids=out
        return ids
    def encode(self, text):
        ids, rest = [], text
        while rest:
            hits = [(rest.find(name), name, sid) for name,sid in self.specials if rest.find(name) >= 0]
            if not hits:
                ids += self.ordinary(rest); break
            pos,name,sid = min(hits, key=lambda h:(h[0],-len(h[1])))
            ids += self.ordinary(rest[:pos]); ids.append(sid); rest = rest[pos+len(name):]
        return ids
    def ordinary(self, text):
        b = text.encode()
        if not self.boundary: return self.chunk(b)
        ids=[]
        for c in split_pre_tokens(b, self.syntax): ids += self.chunk(c)
        return ids

for tok_path in sys.argv[1:]:
    label = tok_path.rsplit("_",1)[-1].removesuffix(".json")
    tok = Tok(tok_path)
    for name in ["train", "heldout"]:
        lines = Path(f"examples/tokenizer_ab/{name}.txt").read_text().splitlines()
        t0=time.perf_counter(); total=sum(len(tok.encode(l))+2 for l in lines); dt=time.perf_counter()-t0
        nbytes=sum(len(l.encode()) for l in lines)
        print(f"{label} {name}: tokens/doc={total/len(lines):.2f} bytes/token={nbytes/total:.2f} encode_docs/s={len(lines)/dt:.0f}")
