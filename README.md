# gpt-rust

A GPT transformer engine written from scratch in pure Rust: GQA + MoE + RoPE + BPE, AVX-512/AVX2+FMA runtime dispatch, zero-alloc fused training, KV-cache inference, Q8/Q4 quantization, Muon/AdamW, and GRPO reinforcement learning.

No ML frameworks. CPU only.

## Highlights

- Training and inference in one binary: `train-tokenizer`, `train`, `eval`, `quantize`, `inference`, `rl` (GRPO)
- AVX-512 kernels with runtime dispatch, parallel Muon, GQA-fused attention
- GRPO: group sampling, group-relative advantages, PPO-clipped objective, KL penalty to a frozen reference, pluggable verifiable rewards (format / exact / contains / tool)
- Benchmarks and honest negative results in [OPTIMIZATION-RL.md](OPTIMIZATION-RL.md)

## Quick start

```bash
cargo build --release
./target/release/gpt-rust --help
```

See [USAGE.md](USAGE.md) and [HOWTO.md](HOWTO.md) for training, inference, quantization and RL commands.

Note: `.cargo/config.toml` sets `target-cpu=native` for maximum speed on the build machine; remove it for portable binaries.
