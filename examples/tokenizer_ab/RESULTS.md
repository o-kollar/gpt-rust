# Tokenizer pre-tokenization A/B

Question: does boundary-aware pre-tokenization help a small tool-calling model
generalize, compared with legacy whole-segment BPE?

## Setup

- Synthetic EN/SK tool-calling data (`gen_data.py`, seed 42): 12,000 train,
  800 held-out. Held-out uses disjoint paraphrase templates, unseen merchants,
  and unseen amounts/days. No real financial data.
- Format: `USER ... => <tool_call>tool(args)</tool_call>`, with
  `<think>`, `</think>`, `<tool_call>`, `</tool_call>` registered as specials.
- Same actual vocab (640), model (embd 96, 4 layers, dense, 624,768 params),
  seed (42), batch (32), and SFT steps (2,500) for all three arms. Only
  `--preTokenizer=none|boundary|syntax` differs. Vocab 640 is where boundary BPE
  exhausts repeated pairs on this corpus, so all arms use the full vocab.
- Held-out score is greedy `reward=tool` over 800 prompts
  (0.45 correct tool + 0.45 argument F1 + 0.10 exact call), evaluated with
  `rl --numSteps=0`. Reproduce with `bash examples/tokenizer_ab/run.sh`.

## Results (2026-12-22, one seed)

| | none | boundary | syntax |
| --- | ---: | ---: | ---: |
| Train tokens/doc | 13.09 | 22.12 | 18.31 |
| Held-out tokens/doc | 23.84 | 29.96 | 25.84 |
| Train bytes/token | 7.47 | 4.42 | 5.34 |
| Held-out bytes/token | 4.06 | 3.23 | 3.74 |
| Python encode docs/s (held-out) | 2,931 | 8,416 | 7,166 |
| SFT wall time, 2,500 steps | 46.6 s | 79.3 s | 65.1 s |
| Held-out greedy tool reward | 0.0000 | 0.2312 | 0.2651 |
| Held-out sampled tool reward | 0.0000 | 0.1776 | 0.2454 |

## Reading

Whole-segment BPE compresses repeated training templates much harder, but it
glues prompt structure to content. On paraphrased held-out prompts it often
continued the prompt instead of emitting a call, e.g. generating
`=> <tool_call>get_merchant_spend(...)` after the prompt's own `=>`, scoring
zero tool reward. Boundary pre-tokenization produced longer sequences and
slower SFT, but emitted well-formed `<tool_call>...</tool_call>` completions
and scored 0.2312 greedy reward. It still frequently chose the wrong tool or
arguments, so this is a generalization/format win, not a solved task.

Caveats: one seed, synthetic templates, and equal steps rather than equal
training tokens/compute (boundary sequences are longer). The compression
penalty is real; for pure prose modelling, `--preTokenizer=none` may still be
preferable. The `syntax` variant recovers much of the compression inside the
boundaries (symbol runs, decimal/date numbers, `tool(` / `arg=` / `value)`
chunks): held-out tokens/doc fell from 29.96 to 25.84 while greedy reward rose
from 0.2312 to 0.2651, so `syntax` is now the default pre-tokenizer.
