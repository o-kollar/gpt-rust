// ============================================================================
// GPT-RUST — ULTRA-OPTIMIZED CPU ENGINE (2026)
// GQA + DeepSeek-Style MoE (1 shared + top-k sparse) + RoPE + SwiGLU + BPE
//
// Systems optimizations:
//   • Direct fused transformer engine (no dynamic autograd tape/cloning)
//   • Zero per-step heap allocations (reusable 64B-aligned Workspace)
//   • Contiguous 64B-aligned ParamStore (data, grad, m, v)
//   • Hand-tuned AVX-512F / AVX2+FMA runtime-dispatched SGEMM, SwiGLU,
//     fast_exp, SoftmaxCE, RMSNorm, AdamW (with portable scalar fallback)
//   • Ragged packed-batch training (zero padding wasted FLOPs)
//   • Batched active-only sparse MoE GEMMs (zero unused-expert work)
//   • O(T) forward-only KV-cache inference
//   • Incremental heap-based BPE training + O(1) lookup table + in-place encode
//
// Model performance upgrades:
//   • Exact MoE router gradients (softmax-renorm Jacobian over top-k experts)
//   • Switch/DeepSeek load-balancing aux loss + optional router z-loss
//   • Learnable RMSNorm gamma + optional QK-Norm
//   • Optional weight tying (lm_head = wte^T)
//   • Scaled init with GPT-2 depth-scaled residual projections
//   • Cosine LR schedule with warmup + AdamW (decoupled, no WD on 1D norms)
//   • Deterministic held-out validation split + CE / PPL / BPB metrics
// ============================================================================

mod audio;
mod audiomt;
mod kernels;
mod mel;
mod model;
mod multiturn;
mod quant;
mod rl;
mod tokenizer;

use kernels::{fast_exp_scalar, print_profile, simd_name, vec_max};
use model::{compute_inner_dim, kv_cache_bytes, AdamW, KvCache, KvCacheKind, ModelConfig, Workspace, GPT};
use quant::{QKvCache, QWorkspace, QuantizedModel};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;
use tokenizer::{BpeTokenizer, PreTokenizer};

// ============================================================================
// CLI CONFIGURATION
// ============================================================================

#[derive(Clone)]
struct Config {
    // Model
    n_embd: usize,
    n_head: usize,
    n_kv_head: usize,
    n_layer: usize,
    block_size: usize,
    n_experts: usize,
    top_k: usize,
    dense: bool,
    mlp_mult: f32,
    use_rmsnorm_gamma: bool,
    use_qk_norm: bool,
    tie_weights: bool,
    router_grad: bool,
    smart_init: bool,
    aux_loss: f32,
    z_loss: f32,
    mlp_act: String,
    moe_aux_free: bool,
    bias_gamma: f32,
    logit_cap: f32,
    canon_k: usize,
    attn_gate: u8,
    rope_scale: f32,
    rope_interp: bool,
    kv_cache: String, // "f32" | "q8" | "both" (both = bench-ctx drift mode)
    fused_attn: bool,
    ctx_size: usize, // 0 = checkpoint block_size; else override on load
    prefill_chunk: usize,
    bench_eval: bool,
    bench_tokens: usize,
    use_embed_norm: bool,
    mtp_weight: f32,
    // Training
    num_steps: usize,
    batch_size: usize,
    grad_accum: usize,
    learning_rate: f32,
    opt_mode: String, // "adamw" | "muon"
    muon_lr: f32,
    muon_mom: f32,
    ema_decay: f32,
    beta1: f32,
    beta2: f32,
    weight_decay: f32,
    warmup_frac: f32,
    decay_frac: f32,
    lr_schedule: String, // "cosine" | "linear" | "wsd"
    min_lr_ratio: f32,
    grad_clip: f32,
    val_split: f32,
    eval_every: usize,
    stream_mode: bool,
    seed: Option<u64>,
    threads: usize,
    // Quantize
    quant_bits: u8,
    // Inference
    temperature: f32,
    sample_top_k: usize,
    top_p: f32,
    num_samples: usize,
    gen_length: usize,
    prompt: String,
    // Data & Tokenizer
    training_file: String,
    tokenizer_path: String,
    target_vocab_size: usize,
    special_tokens: Vec<String>,
    pre_tokenizer: String,
    // Checkpoint & Logging
    save_path: String,
    load_checkpoint: String,
    save_every: usize,
    save_on_complete: bool,
    log_every: usize,
    command: String,
    // RL (GRPO-lite)
    rl_group: usize, rl_epochs: usize, rl_clip: f32, rl_kl: f32, rl_temp: f32,
    rl_max_len: usize, rl_reward: String, rl_eval: usize, rl_eval_file: String, rl_adv_std: bool,
}

impl Config {
    fn default_config() -> Self {
        Config {
            n_embd: 16,
            n_head: 4,
            n_kv_head: 2,
            n_layer: 1,
            block_size: 16,
            n_experts: 1,
            top_k: 0,
            dense: false,
            mlp_mult: 4.0,
            use_rmsnorm_gamma: true,
            use_qk_norm: true,
            tie_weights: true,
            router_grad: true,
            smart_init: true,
            aux_loss: 0.01,
            z_loss: 0.001,
            mlp_act: "swiglu".to_string(),
            moe_aux_free: false,
            bias_gamma: 0.005,
            logit_cap: 0.0,
            canon_k: 0,
            attn_gate: 0,
            rope_scale: 1.0,
            rope_interp: false,
            kv_cache: "f32".to_string(),
            fused_attn: true,
            ctx_size: 0,
            prefill_chunk: 256,
            bench_eval: false,
            bench_tokens: 0,
            use_embed_norm: true, // default: helps prose (-0.097) and structured (-0.006)
            mtp_weight: 0.2, // default: training-only, zero inference cost
            num_steps: 1000,
            batch_size: 1,
            grad_accum: 1,
            learning_rate: 0.01,
            opt_mode: "adamw".to_string(),
            muon_lr: 0.0, // 0 => auto 3x adamw lr
            muon_mom: 0.95,
            ema_decay: 0.0,
            beta1: 0.9,
            beta2: 0.98,
            weight_decay: 0.01,
            warmup_frac: 0.05,
            decay_frac: 0.20,
            lr_schedule: "cosine".to_string(),
            min_lr_ratio: 0.1,
            grad_clip: 1.0,
            val_split: 0.05,
            eval_every: 0, // 0 = auto (~5 evals during run + final)
            stream_mode: false,
            seed: None,
            threads: 0,
            quant_bits: 8,
            temperature: 0.5,
            sample_top_k: 0,
            top_p: 1.0,
            num_samples: 20,
            gen_length: 0,
            prompt: String::new(),
            training_file: "input.txt".to_string(),
            tokenizer_path: "./tokenizer.json".to_string(),
            target_vocab_size: 512,
            special_tokens: Vec::new(),
            pre_tokenizer: "syntax".to_string(),
            save_path: "./gpt_checkpoint.bin".to_string(),
            load_checkpoint: String::new(),
            save_every: 0,
            save_on_complete: true,
            log_every: 1,
            command: String::new(),
            rl_group: 8, rl_epochs: 2, rl_clip: 0.2, rl_kl: 0.01, rl_temp: 1.0,
            rl_max_len: 24, rl_reward: "format".to_string(), rl_eval: 100, rl_eval_file: String::new(), rl_adv_std: true,
        }
    }

    fn parse_bool(val: &str, default: bool) -> bool {
        match val.to_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => true,
            "false" | "0" | "no" | "off" => false,
            _ => default,
        }
    }

    fn from_args() -> Self {
        let mut c = Self::default_config();
        for arg in env::args().skip(1) {
            if !arg.starts_with("--") {
                if c.command.is_empty() {
                    c.command = arg.to_lowercase();
                }
                continue;
            }
            let arg = arg.trim_start_matches("--");
            if let Some((key, val)) = arg.split_once('=') {
                match key.to_lowercase().as_str() {
                    "nembd" | "n_embd" => c.n_embd = val.parse().unwrap_or(c.n_embd),
                    "nhead" | "n_head" => c.n_head = val.parse().unwrap_or(c.n_head),
                    "nkvhead" | "n_kv_head" => c.n_kv_head = val.parse().unwrap_or(c.n_kv_head),
                    "nlayer" | "n_layer" => c.n_layer = val.parse().unwrap_or(c.n_layer),
                    "blocksize" | "block_size" => c.block_size = val.parse().unwrap_or(c.block_size),
                    "nexperts" | "n_experts" => c.n_experts = val.parse().unwrap_or(c.n_experts),
                    "dense" => c.dense = Self::parse_bool(val, true),
                    "topk" | "top_k" => c.top_k = val.parse().unwrap_or(c.top_k),
                    "mlpmult" | "mlp_mult" => c.mlp_mult = val.parse().unwrap_or(c.mlp_mult),
                    "rmsnormgamma" | "rmsnorm_gamma" => c.use_rmsnorm_gamma = Self::parse_bool(val, c.use_rmsnorm_gamma),
                    "qknorm" | "qk_norm" => c.use_qk_norm = Self::parse_bool(val, c.use_qk_norm),
                    "tieweights" | "tie_weights" => c.tie_weights = Self::parse_bool(val, c.tie_weights),
                    "routergrad" | "router_grad" => c.router_grad = Self::parse_bool(val, c.router_grad),
                    "smartinit" | "smart_init" => c.smart_init = Self::parse_bool(val, c.smart_init),
                    "auxloss" | "aux_loss" => c.aux_loss = val.parse().unwrap_or(c.aux_loss),
                    "zloss" | "z_loss" => c.z_loss = val.parse().unwrap_or(c.z_loss),
                    "mlpact" | "mlp_act" => c.mlp_act = val.to_lowercase(),
                    "moegate" | "moe_gate" => c.moe_aux_free = val.to_lowercase() == "sigmoid" || val.to_lowercase() == "auxfree",
                    "moeauxfree" | "moe_aux_free" => c.moe_aux_free = Self::parse_bool(val, c.moe_aux_free),
                    "biasgamma" | "bias_gamma" => c.bias_gamma = val.parse().unwrap_or(c.bias_gamma),
                    "logitcap" | "logit_cap" => c.logit_cap = val.parse().unwrap_or(c.logit_cap),
                    "canonconv" | "canon_conv" | "canonk" | "canon_k" => c.canon_k = val.parse().unwrap_or(c.canon_k),
                    "attngate" | "attn_gate" => {
                        c.attn_gate = match val.to_lowercase().as_str() {
                            "head" | "1" => 1,
                            "full" | "2" => 2,
                            _ => 0,
                        }
                    }
                    "embednorm" | "embed_norm" => c.use_embed_norm = Self::parse_bool(val, c.use_embed_norm),
                    "ropescale" | "rope_scale" => c.rope_scale = val.parse().unwrap_or(c.rope_scale),
                    "ropeinterp" | "rope_interp" => c.rope_interp = Self::parse_bool(val, c.rope_interp),
                    "kvcache" | "kv_cache" => c.kv_cache = val.to_lowercase(),
                    "fusedattn" | "fused_attn" => c.fused_attn = Self::parse_bool(val, c.fused_attn),
                    "ctxsize" | "ctx_size" => c.ctx_size = val.parse().unwrap_or(c.ctx_size),
                    "prefillchunk" | "prefill_chunk" => c.prefill_chunk = val.parse().unwrap_or(c.prefill_chunk),
                    "bencheval" | "bench_eval" => c.bench_eval = Self::parse_bool(val, c.bench_eval),
                    "benchtokens" | "bench_tokens" => c.bench_tokens = val.parse().unwrap_or(c.bench_tokens),
                    "mtpweight" | "mtp_weight" | "mtp" => c.mtp_weight = val.parse().unwrap_or(c.mtp_weight),
                    "gradaccum" | "grad_accum" => c.grad_accum = val.parse().unwrap_or(c.grad_accum).max(1),
                    "decayfrac" | "decay_frac" => c.decay_frac = val.parse().unwrap_or(c.decay_frac),
                    "opt" | "optimizer" => c.opt_mode = val.to_lowercase(),
                    "muonlr" | "muon_lr" => c.muon_lr = val.parse().unwrap_or(c.muon_lr),
                    "muonmom" | "muon_mom" => c.muon_mom = val.parse().unwrap_or(c.muon_mom),
                    "ema" | "emadecay" | "ema_decay" => c.ema_decay = val.parse().unwrap_or(c.ema_decay),
                    "bits" | "quantbits" | "quant_bits" => c.quant_bits = val.parse().unwrap_or(c.quant_bits),
                    "numsteps" | "num_steps" => c.num_steps = val.parse().unwrap_or(c.num_steps),
                    "batchsize" | "batch_size" => c.batch_size = val.parse().unwrap_or(c.batch_size).max(1),
                    "learningrate" | "lr" => c.learning_rate = val.parse().unwrap_or(c.learning_rate),
                    "beta1" => c.beta1 = val.parse().unwrap_or(c.beta1),
                    "beta2" => c.beta2 = val.parse().unwrap_or(c.beta2),
                    "weightdecay" | "wd" => c.weight_decay = val.parse().unwrap_or(c.weight_decay),
                    "warmup" | "warmupfrac" | "warmup_frac" => c.warmup_frac = val.parse().unwrap_or(c.warmup_frac),
                    "lrschedule" | "lr_schedule" => c.lr_schedule = val.to_lowercase(),
                    "minlrratio" | "min_lr_ratio" => c.min_lr_ratio = val.parse().unwrap_or(c.min_lr_ratio),
                    "gradclip" | "grad_clip" => c.grad_clip = val.parse().unwrap_or(c.grad_clip),
                    "valsplit" | "val_split" => c.val_split = val.parse().unwrap_or(c.val_split),
                    "evalevery" | "eval_every" => c.eval_every = val.parse().unwrap_or(c.eval_every),
                    "stream" | "pack" => c.stream_mode = Self::parse_bool(val, c.stream_mode),
                    "seed" => c.seed = val.parse().ok(),
                    "threads" => c.threads = val.parse().unwrap_or(c.threads),
                    "temperature" | "temp" => c.temperature = val.parse().unwrap_or(c.temperature),
                    "sampletopk" | "sample_top_k" => c.sample_top_k = val.parse().unwrap_or(c.sample_top_k),
                    "topp" | "top_p" => c.top_p = val.parse().unwrap_or(c.top_p),
                    "numsamples" | "num_samples" => c.num_samples = val.parse().unwrap_or(c.num_samples),
                    "genlength" | "gen_length" => c.gen_length = val.parse().unwrap_or(c.gen_length),
                    "prompt" => c.prompt = val.to_string(),
                    "trainingfile" | "training_file" => c.training_file = val.to_string(),
                    "tokenizerpath" | "tokenizer_path" | "tokenizer" => c.tokenizer_path = val.to_string(),
                    "targetvocabsize" | "target_vocab_size" | "vocabsize" | "vocab_size" => {
                        c.target_vocab_size = val.parse().unwrap_or(c.target_vocab_size)
                    }
                    "specialtokens" | "special_tokens" | "specialtoken" | "special_token" => {
                        // Comma-separated; repeat the flag to add more.
                        // Token names therefore cannot contain commas.
                        c.special_tokens.extend(
                            val.split(',').map(|name| name.trim().to_string()).filter(|name| !name.is_empty()),
                        )
                    }
                    "pretokenizer" | "pre_tokenizer" => c.pre_tokenizer = val.to_lowercase(),
                    "savepath" | "save_path" => c.save_path = val.to_string(),
                    "loadcheckpoint" | "load_checkpoint" => c.load_checkpoint = val.to_string(),
                    "saveevery" | "save_every" => c.save_every = val.parse().unwrap_or(c.save_every),
                    "saveoncomplete" | "save_on_complete" => c.save_on_complete = Self::parse_bool(val, c.save_on_complete),
                    "logevery" | "log_every" => c.log_every = val.parse().unwrap_or(c.log_every).max(1),
                    "rlgroup" | "rl_group" | "group" => c.rl_group = val.parse().unwrap_or(c.rl_group).max(2),
                    "rlepochs" | "rl_epochs" => c.rl_epochs = val.parse().unwrap_or(c.rl_epochs).max(1),
                    "rlclip" | "rl_clip" | "clip" => c.rl_clip = val.parse().unwrap_or(c.rl_clip),
                    "rlkl" | "rl_kl" | "klbeta" | "kl_beta" => c.rl_kl = val.parse().unwrap_or(c.rl_kl),
                    "rltemp" | "rl_temp" => c.rl_temp = val.parse().unwrap_or(c.rl_temp),
                    "rlmaxlen" | "rl_max_len" => c.rl_max_len = val.parse().unwrap_or(c.rl_max_len).max(1),
                    "reward" | "rlreward" | "rl_reward" => c.rl_reward = val.to_lowercase(),
                    "rleval" | "rl_eval" => c.rl_eval = val.parse().unwrap_or(c.rl_eval),
                    "rlevalfile" | "rl_eval_file" => c.rl_eval_file = val.to_string(),
                    "rladvstd" | "rl_adv_std" => c.rl_adv_std = Self::parse_bool(val, c.rl_adv_std),
                    _ => {}
                }
            }
        }
        if c.dense {
            c.n_experts = 1;
            c.top_k = 0;
            c.aux_loss = 0.0;
            c.z_loss = 0.0;
        }
        c
    }
}

// ============================================================================
// DATA SPLIT & EVALUATION
// ============================================================================

struct Dataset {
    train_docs: Vec<Vec<usize>>,
    val_docs: Vec<Vec<usize>>,
    val_bytes: usize,
    tokenizer: BpeTokenizer,
    stream_train: Vec<usize>,
    stream_val: Vec<usize>,
}

fn build_dataset(text: &str, tokenizer: BpeTokenizer, val_split: f32, stream_mode: bool) -> Dataset {
    let lines: Vec<&str> = text.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
    let total_docs = lines.len();

    let mut idxs: Vec<usize> = (0..total_docs).collect();
    // Deterministic validation split so ablations always compare on identical held-out docs
    let mut split_rng = StdRng::seed_from_u64(0xC0FFEE_2026);
    for i in (1..idxs.len()).rev() {
        let j = split_rng.gen_range(0..=i);
        idxs.swap(i, j);
    }

    let n_val = if val_split > 0.0 && total_docs >= 20 {
        ((total_docs as f32 * val_split).round() as usize).clamp(1, total_docs / 2)
    } else {
        0
    };

    let mut train_docs = Vec::with_capacity(total_docs - n_val);
    let mut val_docs = Vec::with_capacity(n_val);
    let mut val_bytes = 0usize;
    let mut stream_train = Vec::new();
    let mut stream_val = Vec::new();

    if stream_mode {
        // Stream split: preserve contiguous order of text!
        let split_line = total_docs.saturating_sub(n_val);
        for (li, line) in lines.iter().enumerate() {
            let mut toks = Vec::with_capacity(line.len() + 2);
            toks.push(tokenizer.bos_id);
            toks.extend(tokenizer.encode_with_special_tokens(line));
            toks.push(tokenizer.eos_id);
            if li < split_line {
                stream_train.extend_from_slice(&toks);
                train_docs.push(toks);
            } else {
                val_bytes += line.len() + 1;
                stream_val.extend_from_slice(&toks);
                val_docs.push(toks);
            }
        }
    } else {
        for (pos, &di) in idxs.iter().enumerate() {
            let line = lines[di];
            let mut toks = Vec::with_capacity(line.len() + 2);
            toks.push(tokenizer.bos_id);
            toks.extend(tokenizer.encode_with_special_tokens(line));
            toks.push(tokenizer.eos_id);
            if pos < n_val {
                val_bytes += line.len() + 1;
                val_docs.push(toks);
            } else {
                train_docs.push(toks);
            }
        }
    }

    Dataset {
        train_docs,
        val_docs,
        val_bytes,
        tokenizer,
        stream_train,
        stream_val,
    }
}

/// Evaluate exact mean cross-entropy loss (and BPB) on held-out docs (capped at max_docs for speed).
fn eval_model(
    model: &GPT,
    ws: &mut Workspace,
    docs: &[Vec<usize>],
    stream_tokens: &[usize],
    stream_mode: bool,
    val_bytes: usize,
    max_docs: usize,
) -> (f32, f32, usize) {
    let bs = model.cfg.block_size;
    let mut in_buf = Vec::with_capacity(bs * 32);
    let mut tgt_buf = Vec::with_capacity(bs * 32);
    let mut off_buf = Vec::with_capacity(33);
    off_buf.push(0);

    let mut total_loss = 0.0f32;
    let mut total_toks = 0usize;

    if stream_mode && stream_tokens.len() > bs {
        let max_chunks = max_docs.max(1);
        let mut chunks_done = 0usize;
        let mut pos = 0usize;
        while pos + 1 < stream_tokens.len() && chunks_done < max_chunks {
            let n = bs.min(stream_tokens.len() - 1 - pos);
            in_buf.extend_from_slice(&stream_tokens[pos..pos + n]);
            tgt_buf.extend_from_slice(&stream_tokens[pos + 1..pos + 1 + n]);
            off_buf.push(in_buf.len());
            pos += n;
            chunks_done += 1;
            if off_buf.len() >= 17 {
                total_loss += model.eval_loss_batch(&in_buf, &tgt_buf, &off_buf, ws);
                total_toks += in_buf.len();
                in_buf.clear();
                tgt_buf.clear();
                off_buf.clear();
                off_buf.push(0);
            }
        }
        if !in_buf.is_empty() {
            total_loss += model.eval_loss_batch(&in_buf, &tgt_buf, &off_buf, ws);
            total_toks += in_buf.len();
        }
        let mean_ce = if total_toks > 0 { total_loss / total_toks as f32 } else { 0.0 };
        let bpb = if val_bytes > 0 && chunks_done * bs >= stream_tokens.len().saturating_sub(1) {
            total_loss / (val_bytes as f32 * std::f32::consts::LN_2)
        } else {
            0.0
        };
        return (mean_ce, bpb, total_toks);
    }

    let n_eval = docs.len().min(max_docs);
    for doc in &docs[..n_eval] {
        if doc.len() < 2 {
            continue;
        }
        let n = bs.min(doc.len() - 1);
        in_buf.extend_from_slice(&doc[..n]);
        tgt_buf.extend_from_slice(&doc[1..n + 1]);
        off_buf.push(in_buf.len());
        if off_buf.len() >= 33 {
            total_loss += model.eval_loss_batch(&in_buf, &tgt_buf, &off_buf, ws);
            total_toks += in_buf.len();
            in_buf.clear();
            tgt_buf.clear();
            off_buf.clear();
            off_buf.push(0);
        }
    }
    if !in_buf.is_empty() {
        total_loss += model.eval_loss_batch(&in_buf, &tgt_buf, &off_buf, ws);
        total_toks += in_buf.len();
    }
    let mean_ce = if total_toks > 0 { total_loss / total_toks as f32 } else { 0.0 };
    let bpb = if val_bytes > 0 && n_eval == docs.len() {
        total_loss / (val_bytes as f32 * std::f32::consts::LN_2)
    } else {
        0.0
    };
    (mean_ce, bpb, total_toks)
}

// ============================================================================
// LEARNING RATE SCHEDULE
// ============================================================================

fn lr_at_step(step: usize, config: &Config) -> f32 {
    let total = config.num_steps.max(1);
    let warmup = ((total as f32) * config.warmup_frac).round() as usize;
    let peak = config.learning_rate;
    let min_lr = peak * config.min_lr_ratio;

    if warmup > 0 && step < warmup {
        return peak * (step + 1) as f32 / warmup as f32;
    }
    let progress = if total > warmup {
        ((step - warmup) as f32 / (total - warmup) as f32).clamp(0.0, 1.0)
    } else {
        1.0
    };
    match config.lr_schedule.as_str() {
        "linear" => peak * (1.0 - step as f32 / total as f32),
        "wsd" => {
            let decay_steps = ((total as f32) * config.decay_frac).round() as usize;
            let stable_end = total.saturating_sub(decay_steps);
            if step < stable_end {
                peak
            } else {
                let dp = ((step - stable_end) as f32 / decay_steps.max(1) as f32).clamp(0.0, 1.0);
                let cos_val = 0.5 * (1.0 + (std::f32::consts::PI * dp).cos());
                min_lr + (peak - min_lr) * cos_val
            }
        }
        _ => {
            // Cosine decay from peak -> min_lr
            let cos_val = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
            min_lr + (peak - min_lr) * cos_val
        }
    }
}

// ============================================================================
// COMMAND: train-tokenizer
// ============================================================================

fn run_train_tokenizer(config: &Config) {
    println!("\n{}", "=".repeat(70));
    println!("   BPE TOKENIZER TRAINING (Fast Incremental Heap-BPE)");
    println!("{}\n", "=".repeat(70));

    if !Path::new(&config.training_file).exists() {
        eprintln!("Training file '{}' not found.", config.training_file);
        eprintln!("Usage: gpt-rust train-tokenizer --trainingFile=input.txt --vocabSize=512");
        std::process::exit(1);
    }
    let text = fs::read_to_string(&config.training_file).expect("Failed to read training file");
    let special_refs: Vec<&str> = config.special_tokens.iter().map(|name| name.as_str()).collect();
    let tokenizer = BpeTokenizer::train_with_options(
        &text,
        config.target_vocab_size,
        &special_refs,
        PreTokenizer::parse(&config.pre_tokenizer),
    );
    tokenizer.save(&config.tokenizer_path);

    println!("\n--- encoding examples ---");
    for line in text.lines().filter(|l| !l.trim().is_empty()).take(5) {
        let ids = tokenizer.encode_with_special_tokens(line.trim());
        let decoded = tokenizer.decode(&ids);
        println!("  \"{}\" -> {} tokens -> \"{}\"", line.trim(), ids.len(), decoded);
    }
    println!();
}

// ============================================================================
// COMMAND: train
// ============================================================================

fn run_train(config: &Config) {
    println!("\n{}", "=".repeat(70));
    println!("   GPT + GQA + MoE — ULTRA-OPTIMIZED CPU ENGINE ({})", simd_name());
    println!("{}\n", "=".repeat(70));

    if !Path::new(&config.training_file).exists() {
        eprintln!("Training file '{}' not found.", config.training_file);
        std::process::exit(1);
    }
    if !Path::new(&config.tokenizer_path).exists() {
        eprintln!("Error: tokenizer file '{}' not found.", config.tokenizer_path);
        eprintln!("Train a tokenizer first: gpt-rust train-tokenizer --trainingFile=input.txt --vocabSize=512");
        std::process::exit(1);
    }

    let text = fs::read_to_string(&config.training_file).expect("Failed to read training file");
    let tokenizer = BpeTokenizer::load(&config.tokenizer_path);
    let data = build_dataset(&text, tokenizer, config.val_split, config.stream_mode);

    let total_train_toks: usize = data.train_docs.iter().map(|d| d.len()).sum();
    let total_val_toks: usize = data.val_docs.iter().map(|d| d.len()).sum();
    println!(
        "Docs: {} train ({} tok) | {} val ({} tok, {} bytes) | vocab={}",
        data.train_docs.len(),
        total_train_toks,
        data.val_docs.len(),
        total_val_toks,
        data.val_bytes,
        data.tokenizer.vocab_size()
    );

    let mut rng = match config.seed {
        Some(s) => StdRng::seed_from_u64(s),
        None => StdRng::from_entropy(),
    };

    let (mut gpt, mut opt, start_step) = if !config.load_checkpoint.is_empty()
        && Path::new(&config.load_checkpoint).exists()
    {
        let (mut m, mut o, s) = GPT::load_checkpoint_file(&config.load_checkpoint, config.smart_init);
        apply_ctx_overrides(&mut m, config);
        o.lr = config.learning_rate;
        o.beta1 = config.beta1;
        o.beta2 = config.beta2;
        o.weight_decay = config.weight_decay;
        (m, o, s)
    } else {
        let inner_dim = compute_inner_dim(config.n_embd, config.mlp_mult);
        let cfg = ModelConfig {
            vocab_size: data.tokenizer.vocab_size(),
            n_embd: config.n_embd,
            n_head: config.n_head,
            n_kv_head: config.n_kv_head,
            n_layer: config.n_layer,
            block_size: config.block_size,
            n_experts: config.n_experts,
            top_k: config.top_k,
            inner_dim,
            use_rmsnorm_gamma: config.use_rmsnorm_gamma,
            use_qk_norm: config.use_qk_norm,
            tie_weights: config.tie_weights,
            router_grad: config.router_grad,
            aux_loss_weight: config.aux_loss,
            z_loss_weight: config.z_loss,
            eps_norm: 1e-5,
            mlp_act: config.mlp_act.clone(),
            moe_aux_free: config.moe_aux_free,
            logit_cap: config.logit_cap,
            canon_k: config.canon_k,
            attn_gate: config.attn_gate,
            use_embed_norm: config.use_embed_norm,
            mtp_weight: config.mtp_weight,
            rope_scale: config.rope_scale,
            rope_interp: config.rope_interp,
        };
        let m = GPT::new(cfg, config.smart_init, &mut rng);
        let o = AdamW::new(m.layout.total, config.learning_rate, config.beta1, config.beta2, config.weight_decay);
        (m, o, 0)
    };
    let _ = start_step;

    let c = &gpt.cfg;
    println!(
        "Model: embd={} head={}/{} (grp={}) layer={} bs={} inner={} experts={}(1+{}) top_k={}",
        c.n_embd, c.n_head, c.n_kv_head, c.group_size(), c.n_layer, c.block_size,
        c.inner_dim, c.n_experts, c.n_sparse(), c.top_k
    );
    println!(
        "Upgrades: act={} canon_k={} attn_gate={} emb_norm={} mtp={} gate={} cap={}",
        c.mlp_act, c.canon_k,
        match c.attn_gate { 1 => "head", 2 => "full", _ => "none" },
        c.use_embed_norm, c.mtp_weight,
        if c.moe_aux_free { "sigmoid-auxfree" } else { "softmax" },
        c.logit_cap
    );
    let use_muon = config.opt_mode == "muon";
    let muon_lr_base = if config.muon_lr > 0.0 { config.muon_lr } else { config.learning_rate * 3.0 };
    println!(
        "Train: opt={} steps={} batch={}x{} lr={}{} sched={} warmup={} wd={} ema={} params={}",
        config.opt_mode, config.num_steps, config.batch_size, config.grad_accum, config.learning_rate,
        if use_muon { format!(" muon_lr={}", muon_lr_base) } else { String::new() },
        config.lr_schedule, config.warmup_frac, config.weight_decay, config.ema_decay, gpt.total_params()
    );
    println!("Engine: Fused zero-alloc tensor engine + {} + packed batches\n", simd_name());

    let mut ws = Workspace::new(&gpt.cfg);
    let mut muon_ws = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut ema_params: Option<Vec<f32>> = if config.ema_decay > 0.0 && config.ema_decay < 1.0 {
        Some(gpt.params[..].to_vec())
    } else {
        None
    };
    let eval_every = if config.eval_every > 0 {
        config.eval_every
    } else {
        (config.num_steps / 5).max(50)
    };

    // Pre-allocate reusable batch packing vectors (zero per-step alloc!)
    let mut in_buf: Vec<usize> = Vec::with_capacity(config.batch_size * c.block_size);
    let mut tgt_buf: Vec<usize> = Vec::with_capacity(config.batch_size * c.block_size);
    let mut off_buf: Vec<usize> = Vec::with_capacity(config.batch_size + 1);

    let num_docs = data.train_docs.len();
    let mut doc_order: Vec<usize> = (0..num_docs).collect();
    let mut order_cursor = num_docs; // forces initial shuffle

    let t0 = Instant::now();
    let mut toks_processed = 0usize;
    let mut ce_accum = 0.0f32;
    let mut ce_count = 0usize;

    let stream_len = data.stream_train.len();
    let block_sz = gpt.cfg.block_size;

    let ga = config.grad_accum.max(1);
    let ga_scale = 1.0 / ga as f32;

    for step in 0..config.num_steps {
        let prev_load: Vec<Vec<usize>> = if gpt.cfg.moe_aux_free {
            ws.expert_load_accum.clone()
        } else {
            Vec::new()
        };
        gpt.zero_grad();
        let mut last_ce = 0.0f32;
        let mut last_aux = 0.0f32;
        for _mb in 0..ga {
            in_buf.clear();
            tgt_buf.clear();
            off_buf.clear();
            off_buf.push(0);

            if config.stream_mode && stream_len > block_sz + 1 {
                for _ in 0..config.batch_size {
                    let start = rng.gen_range(0..(stream_len - block_sz - 1));
                    in_buf.extend_from_slice(&data.stream_train[start..start + block_sz]);
                    tgt_buf.extend_from_slice(&data.stream_train[start + 1..start + 1 + block_sz]);
                    off_buf.push(in_buf.len());
                }
            } else {
                let mut added = 0usize;
                while added < config.batch_size {
                    if order_cursor >= num_docs {
                        for i in (1..doc_order.len()).rev() {
                            let j = rng.gen_range(0..=i);
                            doc_order.swap(i, j);
                        }
                        order_cursor = 0;
                    }
                    let doc = &data.train_docs[doc_order[order_cursor]];
                    order_cursor += 1;
                    if doc.len() < 2 {
                        continue;
                    }
                    let n = block_sz.min(doc.len() - 1);
                    in_buf.extend_from_slice(&doc[..n]);
                    tgt_buf.extend_from_slice(&doc[1..n + 1]);
                    off_buf.push(in_buf.len());
                    added += 1;
                }
            }

            toks_processed += in_buf.len();
            let sl = gpt.forward_backward(&in_buf, &tgt_buf, &off_buf, &mut ws, ga_scale);
            last_ce += sl.ce_loss * ga_scale;
            last_aux += sl.aux_loss * ga_scale;
        }
        let sl_ce_loss = last_ce;
        let sl_aux_loss = last_aux;
        if gpt.cfg.moe_aux_free && gpt.cfg.top_k > 0 {
            let delta_load: Vec<Vec<usize>> = ws.expert_load_accum.iter().zip(prev_load.iter())
                .map(|(cur, prv)| cur.iter().zip(prv.iter()).map(|(a, b)| a - b).collect())
                .collect();
            AdamW::update_router_biases(&mut gpt, &delta_load, config.bias_gamma);
        }
        gpt.clip_grad(config.grad_clip);

        // Optimizer step (Muon or AdamW) with cosine/linear/wsd warmup schedule
        let lr_t = lr_at_step(step, config);
        if use_muon {
            let ratio = lr_t / config.learning_rate.max(1e-12);
            let mlr_t = muon_lr_base * ratio;
            opt.step_muon(
                &mut gpt, lr_t, mlr_t, config.muon_mom,
                &mut muon_ws.0, &mut muon_ws.1, &mut muon_ws.2, &mut muon_ws.3, &mut muon_ws.4,
            );
        } else {
            opt.step(&mut gpt, Some(lr_t));
        }

        if let Some(ema) = ema_params.as_mut() {
            let d_ema = config.ema_decay;
            let om = 1.0 - d_ema;
            let p = &gpt.params[..];
            for i in 0..p.len() {
                ema[i] = d_ema * ema[i] + om * p[i];
            }
        }

        ce_accum += sl_ce_loss;
        ce_count += 1;

        if (step + 1) % config.log_every == 0 || step == 0 {
            let elapsed = t0.elapsed().as_secs_f64();
            let avg_ce = ce_accum / ce_count.max(1) as f32;
            let tok_s = toks_processed as f64 / elapsed.max(1e-9);
            println!(
                "step {:4} / {:4} | ce {:.4} (avg {:.4}) | aux {:.3} | lr {:.5} | {:.0} tok/s | {:.3}s",
                step + 1, config.num_steps, sl_ce_loss, avg_ce, sl_aux_loss, lr_t, tok_s, elapsed
            );
            ce_accum = 0.0;
            ce_count = 0;
        }

        if !data.val_docs.is_empty() && (step + 1) % eval_every == 0 && step + 1 < config.num_steps {
            let (vce, vbpb, vtok) = eval_model(
                &gpt, &mut ws, &data.val_docs, &data.stream_val, config.stream_mode, data.val_bytes, 1000,
            );
            let cv = ws.expert_balance_cv();
            ws.reset_expert_stats();
            if vbpb > 0.0 {
                println!(
                    "  [EVAL step {:4}] val_ce={:.4}  ppl={:.2}  bpb={:.3}  tok={}  moe_cv={:.3}",
                    step + 1, vce, vce.exp(), vbpb, vtok, cv
                );
            } else {
                println!(
                    "  [EVAL step {:4}] val_ce={:.4}  ppl={:.2}  tok={}  moe_cv={:.3}",
                    step + 1, vce, vce.exp(), vtok, cv
                );
            }
        }

        if config.save_every > 0 && (step + 1) % config.save_every == 0 {
            let cp = config.save_path.replace(".bin", &format!("_step{}.bin", step + 1));
            gpt.save_checkpoint(
                &cp,
                serde_json::json!({"step": step + 1, "ce_loss": sl_ce_loss}),
                opt.t,
                &opt,
            );
        }
    }

    let tt = t0.elapsed().as_secs_f64();
    let tok_s = toks_processed as f64 / tt.max(1e-9);
    let ms_step = tt * 1000.0 / config.num_steps.max(1) as f64;
    println!(
        "\nTraining done in {:.3}s ({:.3} ms/step, {} tokens, {:.0} tok/s)",
        tt, ms_step, toks_processed, tok_s
    );

    print_profile();
    if !data.val_docs.is_empty() {
        let (vce, vbpb, vtok) = eval_model(
            &gpt, &mut ws, &data.val_docs, &data.stream_val, config.stream_mode, data.val_bytes, usize::MAX,
        );
        let cv = ws.expert_balance_cv();
        if vbpb > 0.0 {
            println!(
                "FINAL VAL: val_ce={:.4} | ppl={:.2} | bpb={:.3} | val_tok={} | moe_cv={:.3}",
                vce, vce.exp(), vbpb, vtok, cv
            );
        } else {
            println!(
                "FINAL VAL: val_ce={:.4} | ppl={:.2} | val_tok={} | moe_cv={:.3}",
                vce, vce.exp(), vtok, cv
            );
        }
        if let Some(ema) = ema_params.take() {
            let saved = gpt.params[..].to_vec();
            gpt.params[..].copy_from_slice(&ema);
            let (ece, ebpb, etok) = eval_model(
                &gpt, &mut ws, &data.val_docs, &data.stream_val, config.stream_mode, data.val_bytes, usize::MAX,
            );
            if ebpb > 0.0 {
                println!(
                    "FINAL EMA: val_ce={:.4} | ppl={:.2} | bpb={:.3} | val_tok={}",
                    ece, ece.exp(), ebpb, etok
                );
            } else {
                println!(
                    "FINAL EMA: val_ce={:.4} | ppl={:.2} | val_tok={}",
                    ece, ece.exp(), etok
                );
            }
            if ece > vce {
                gpt.params[..].copy_from_slice(&saved);
            } else {
                println!("  -> Keeping EMA weights (improved val_ce by {:.4})", vce - ece);
            }
        }
        println!();
    }

    if config.save_on_complete {
        gpt.save_checkpoint(
            &config.save_path,
            serde_json::json!({
                "steps": config.num_steps,
                "time_s": tt,
                "tok_per_s": tok_s,
                "simd": simd_name(),
                "completed": true
            }),
            opt.t,
            &opt,
        );
    }

    if config.num_samples > 0 {
        println!("--- inference (KV-cache, temp={}, top_k={}, top_p={}) ---",
            config.temperature, config.sample_top_k, config.top_p);
        generate_samples(&gpt, &data.tokenizer, config, &mut ws, &mut rng);
    }
}

// ============================================================================
// COMMAND: eval (supports both v2.0 and legacy v1.0 checkpoints!)
// ============================================================================

fn run_quantize(config: &Config) {
    if config.load_checkpoint.is_empty() {
        eprintln!("Error: --loadCheckpoint is required for quantize.");
        std::process::exit(1);
    }
    let bits = if config.quant_bits == 4 { 4u8 } else { 8u8 };
    let (gpt, _opt, _step) = GPT::load_checkpoint_file(&config.load_checkpoint, false);
    let t0 = Instant::now();
    let qm = QuantizedModel::from_gpt(&gpt, bits);
    let dt = t0.elapsed().as_secs_f64();
    let out_fp = if config.save_path == "./gpt_checkpoint.bin" {
        config.load_checkpoint.replace(".bin", &format!("_q{}.bin", bits))
    } else {
        config.save_path.clone()
    };
    println!("Quantized {} -> Q{} in {:.3}s", config.load_checkpoint, bits, dt);
    qm.save(&out_fp);
}

fn eval_quant_model(
    qm: &QuantizedModel,
    docs: &[Vec<usize>],
    stream_tokens: &[usize],
    stream_mode: bool,
    val_bytes: usize,
) -> (f32, f32, usize) {
    let bs = qm.cfg.block_size;
    let mut kv = QKvCache::new(&qm.cfg);
    let mut ws = QWorkspace::new(&qm.cfg);
    let mut total_loss = 0.0f32;
    let mut total_toks = 0usize;
    if stream_mode && stream_tokens.len() > bs {
        let mut pos = 0usize;
        while pos + 1 < stream_tokens.len() {
            let n = bs.min(stream_tokens.len() - 1 - pos);
            total_loss += qm.eval_loss_seq(&stream_tokens[pos..pos + n], &stream_tokens[pos + 1..pos + 1 + n], &mut kv, &mut ws);
            total_toks += n;
            pos += n;
        }
    } else {
        for doc in docs {
            if doc.len() < 2 { continue; }
            let n = bs.min(doc.len() - 1);
            total_loss += qm.eval_loss_seq(&doc[..n], &doc[1..n + 1], &mut kv, &mut ws);
            total_toks += n;
        }
    }
    let ce = if total_toks > 0 { total_loss / total_toks as f32 } else { 0.0 };
    let bpb = if val_bytes > 0 { total_loss / (val_bytes as f32 * std::f32::consts::LN_2) } else { 0.0 };
    (ce, bpb, total_toks)
}

fn generate_samples_q(
    qm: &QuantizedModel,
    tokenizer: &BpeTokenizer,
    config: &Config,
    rng: &mut impl Rng,
) {
    let gen_length = if config.gen_length > 0 { config.gen_length } else { qm.cfg.block_size };
    let has_prompt = !config.prompt.is_empty();
    let prompt_tokens: Vec<usize> = if has_prompt {
        let mut toks = vec![tokenizer.bos_id];
        toks.extend(tokenizer.encode_with_special_tokens(&config.prompt));
        toks
    } else {
        vec![]
    };
    let mut kv = QKvCache::new(&qm.cfg);
    let mut ws = QWorkspace::new(&qm.cfg);
    let t0 = Instant::now();
    let mut total_gen_toks = 0usize;
    let bs = qm.cfg.block_size;

    for sample_idx in 0..config.num_samples {
        let mut tokens = if has_prompt { prompt_tokens.clone() } else { vec![tokenizer.bos_id] };
        kv.reset();
        let start_prefill = tokens.len().saturating_sub(bs);
        let mut last_tok_pred = 0usize;
        for (p, &tok) in tokens[start_prefill..].iter().enumerate() {
            let logits = qm.decode_step(tok, p, &mut kv, &mut ws);
            if p + 1 == tokens.len() - start_prefill {
                last_tok_pred = sample_token(logits, config.temperature, config.sample_top_k, config.top_p, rng);
            }
        }
        for step in 0..gen_length {
            let next_tok = if step == 0 {
                last_tok_pred
            } else {
                let last_t = *tokens.last().unwrap();
                let pos = kv.len;
                let logits = if pos < bs {
                    qm.decode_step(last_t, pos, &mut kv, &mut ws)
                } else {
                    kv.reset();
                    let wstart = tokens.len() - bs;
                    for (wp, &wt) in tokens[wstart..].iter().enumerate() {
                        let _ = qm.decode_step(wt, wp, &mut kv, &mut ws);
                    }
                    qm.decode_step(last_t, bs - 1, &mut kv, &mut ws)
                };
                sample_token(logits, config.temperature, config.sample_top_k, config.top_p, rng)
            };
            if next_tok == tokenizer.bos_id || next_tok == tokenizer.eos_id { break; }
            tokens.push(next_tok);
            total_gen_toks += 1;
        }
        if has_prompt {
            let cont = tokenizer.decode(&tokens[prompt_tokens.len()..]);
            println!("sample {:2}: [{}]{}", sample_idx + 1, config.prompt, cont);
        } else {
            let generated = tokenizer.decode(&tokens[1..]);
            println!("sample {:2}: {}", sample_idx + 1, generated);
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "[Generated {} tokens in {:.4}s ({:.0} tok/s, Q{} KV-cache)]",
        total_gen_toks, dt, total_gen_toks as f64 / dt.max(1e-9), qm.bits
    );
}

fn run_eval(config: &Config) {
    if config.load_checkpoint.is_empty() {
        eprintln!("Error: --loadCheckpoint is required for eval.");
        std::process::exit(1);
    }
    let text = fs::read_to_string(&config.training_file).expect("Failed to read training file");
    let tokenizer = BpeTokenizer::load(&config.tokenizer_path);
    let data = build_dataset(&text, tokenizer, config.val_split, config.stream_mode);
    if let Some(mut qm) = QuantizedModel::try_load(&config.load_checkpoint) {
        qm.set_context(config.ctx_size,
                       if config.rope_scale != 1.0 { Some(config.rope_scale) } else { None },
                       if config.rope_interp { Some(true) } else { None });
        let t0 = Instant::now();
        let (vce, vbpb, vtok) = eval_quant_model(&qm, &data.val_docs, &data.stream_val, config.stream_mode, data.val_bytes);
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "EVAL Q{} ckpt={} | val_ce={:.4} | ppl={:.2} | bpb={:.3} | tok={} | time={:.3}s ({:.0} tok/s)",
            qm.bits, config.load_checkpoint, vce, vce.exp(), vbpb, vtok, dt, vtok as f64 / dt.max(1e-9)
        );
        return;
    }
    let (mut gpt, _opt, step) = GPT::load_checkpoint_file(&config.load_checkpoint, false);
    apply_ctx_overrides(&mut gpt, config);
    let mut ws = Workspace::new(&gpt.cfg);
    let t0 = Instant::now();
    let (vce, vbpb, vtok) = eval_model(
        &gpt, &mut ws, &data.val_docs, &data.stream_val, config.stream_mode, data.val_bytes, usize::MAX,
    );
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "EVAL ckpt={} (step {}) | val_ce={:.4} | ppl={:.2} | bpb={:.3} | tok={} | time={:.3}s ({:.0} tok/s)",
        config.load_checkpoint, step, vce, vce.exp(), vbpb, vtok, dt, vtok as f64 / dt.max(1e-9)
    );
}

// ============================================================================
// SAMPLING (Temperature + Top-K + Top-P Nucleus) WITH KV-CACHE
// ============================================================================

fn sample_token(logits: &[f32], temperature: f32, top_k: usize, top_p: f32, rng: &mut impl Rng) -> usize {
    let vocab = logits.len();
    if temperature <= 1e-6 {
        let mut best_i = 0;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i;
    }

    let inv_t = 1.0 / temperature;
    let mx = vec_max(logits) * inv_t;
    let mut probs: Vec<(usize, f32)> = Vec::with_capacity(vocab);
    let mut sum = 0.0f32;
    for (i, &l) in logits.iter().enumerate() {
        let e = fast_exp_scalar(l * inv_t - mx);
        if e > 0.0 {
            probs.push((i, e));
            sum += e;
        }
    }
    if probs.is_empty() || sum <= 0.0 {
        return 0;
    }
    let inv_s = 1.0 / sum;
    for p in &mut probs {
        p.1 *= inv_s;
    }

    if top_k > 0 && top_k < probs.len() {
        probs.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        probs.truncate(top_k);
        let s: f32 = probs.iter().map(|p| p.1).sum();
        let inv = 1.0 / s.max(1e-12);
        for p in &mut probs { p.1 *= inv; }
    }

    if top_p < 1.0 && top_p > 0.0 {
        if top_k == 0 || top_k >= vocab {
            probs.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        }
        let mut cum = 0.0f32;
        let mut cut = probs.len();
        for (idx, p) in probs.iter().enumerate() {
            cum += p.1;
            if cum >= top_p {
                cut = idx + 1;
                break;
            }
        }
        probs.truncate(cut);
        let s: f32 = probs.iter().map(|p| p.1).sum();
        let inv = 1.0 / s.max(1e-12);
        for p in &mut probs { p.1 *= inv; }
    }

    let mut rv: f32 = rng.gen();
    let last_tok = probs[probs.len() - 1].0;
    for (tok, p) in probs {
        rv -= p;
        if rv <= 0.0 {
            return tok;
        }
    }
    last_tok
}

fn generate_samples(
    gpt: &GPT,
    tokenizer: &BpeTokenizer,
    config: &Config,
    ws: &mut Workspace,
    rng: &mut impl Rng,
) {
    let gen_length = if config.gen_length > 0 { config.gen_length } else { gpt.cfg.block_size };
    let has_prompt = !config.prompt.is_empty();
    let prompt_tokens: Vec<usize> = if has_prompt {
        let mut toks = vec![tokenizer.bos_id];
        toks.extend(tokenizer.encode_with_special_tokens(&config.prompt));
        toks
    } else {
        vec![]
    };

    let mut kv = make_kv_cache(gpt, config);
    let t0 = Instant::now();
    let mut total_gen_toks = 0usize;

    for sample_idx in 0..config.num_samples {
        let mut tokens = if has_prompt {
            prompt_tokens.clone()
        } else {
            vec![tokenizer.bos_id]
        };

        // Prefill prompt / BOS into KV-cache (chunked; see --prefillChunk)
        kv.clear();
        let bs = gpt.cfg.block_size;
        let start_prefill = tokens.len().saturating_sub(bs);
        let logits = gpt.prefill(&tokens[start_prefill..], 0, &mut kv, ws);
        let last_logits_tok = sample_token(logits, config.temperature, config.sample_top_k, config.top_p, rng);

        for step in 0..gen_length {
            let next_tok = if step == 0 {
                last_logits_tok
            } else {
                let last_t = *tokens.last().unwrap();
                let pos = kv.len;
                let logits = if pos < bs {
                    gpt.decode_step(last_t, pos, &mut kv, ws)
                } else {
                    // Sliding window re-prefill if generating past block_size:
                    // prefill last bs-1 tokens, then decode the final one.
                    kv.clear();
                    if bs >= 2 {
                        let wstart = tokens.len() - bs;
                        let _ = gpt.prefill(&tokens[wstart..tokens.len() - 1], 0, &mut kv, ws);
                    }
                    gpt.decode_step(last_t, bs - 1, &mut kv, ws)
                };
                sample_token(logits, config.temperature, config.sample_top_k, config.top_p, rng)
            };

            if next_tok == tokenizer.bos_id || next_tok == tokenizer.eos_id {
                break;
            }
            tokens.push(next_tok);
            total_gen_toks += 1;
        }

        if has_prompt {
            let cont = tokenizer.decode(&tokens[prompt_tokens.len()..]);
            println!("sample {:2}: [{}]{}", sample_idx + 1, config.prompt, cont);
        } else {
            let generated = tokenizer.decode(&tokens[1..]);
            println!("sample {:2}: {}", sample_idx + 1, generated);
        }
    }

    let dt = t0.elapsed().as_secs_f64();
    println!(
        "[Generated {} tokens in {:.4}s ({:.0} tok/s, KV-cache kv={} fused={})]",
        total_gen_toks,
        dt,
        total_gen_toks as f64 / dt.max(1e-9),
        kv.kind.name(),
        kv.fused
    );
}

// ============================================================================
// COMMAND: inference
// ============================================================================

fn run_inference(config: &Config) {
    println!("\n{}", "=".repeat(70));
    println!("   GPT INFERENCE MODE (KV-Cache + {})", simd_name());
    println!("{}\n", "=".repeat(70));

    if config.load_checkpoint.is_empty() {
        eprintln!("Error: --loadCheckpoint is required for inference.");
        std::process::exit(1);
    }
    if !Path::new(&config.tokenizer_path).exists() {
        eprintln!("Error: tokenizer file '{}' not found.", config.tokenizer_path);
        std::process::exit(1);
    }
    let tokenizer = BpeTokenizer::load(&config.tokenizer_path);
    let mut rng = match config.seed {
        Some(s) => StdRng::seed_from_u64(s),
        None => StdRng::from_entropy(),
    };
    if let Some(mut qm) = QuantizedModel::try_load(&config.load_checkpoint) {
        qm.set_context(config.ctx_size,
                       if config.rope_scale != 1.0 { Some(config.rope_scale) } else { None },
                       if config.rope_interp { Some(true) } else { None });
        if config.kv_cache == "q8" {
            println!("Note: --kvCache=q8 applies to f32 checkpoints; quantized-model KV cache is f32.");
        }
        println!(
            "Temperature: {} | top_k: {} | top_p: {} | Q{} quantized",
            config.temperature, config.sample_top_k, config.top_p, qm.bits
        );
        if !config.prompt.is_empty() {
            println!("Prompt: \"{}\"\n--- inference (Q{} prompt continuation) ---", config.prompt, qm.bits);
        } else {
            println!("\n--- inference (Q{} unconditional generation) ---", qm.bits);
        }
        generate_samples_q(&qm, &tokenizer, config, &mut rng);
        return;
    }
    let (mut gpt, _opt, _step) = GPT::load_checkpoint_file(&config.load_checkpoint, false);
    apply_ctx_overrides(&mut gpt, config);
    let mut ws = Workspace::new(&gpt.cfg);

    println!(
        "Temperature: {} | top_k: {} | top_p: {}",
        config.temperature, config.sample_top_k, config.top_p
    );
    if !config.prompt.is_empty() {
        println!("Prompt: \"{}\"\n--- inference (prompt continuation) ---", config.prompt);
    } else {
        println!("\n--- inference (unconditional generation) ---");
    }
    generate_samples(&gpt, &tokenizer, config, &mut ws, &mut rng);
}


/// Apply --ctxSize/--ropeScale/--ropeInterp overrides to a loaded model.
/// Only non-default flag values override the checkpoint config.
fn apply_ctx_overrides(gpt: &mut GPT, config: &Config) {
    let scale = if config.rope_scale != 1.0 { Some(config.rope_scale) } else { None };
    let interp = if config.rope_interp { Some(true) } else { None };
    if config.ctx_size > 0 || scale.is_some() || interp.is_some() {
        gpt.set_context(config.ctx_size, scale, interp);
        println!("Context override: block_size={} rope_scale={} rope_interp={} theta={:.1}",
                 gpt.cfg.block_size, gpt.cfg.rope_scale, gpt.cfg.rope_interp, gpt.cfg.rope_theta());
    }
}

fn make_kv_cache(gpt: &GPT, config: &Config) -> KvCache {
    let mut kv = KvCache::new_with(&gpt.cfg, KvCacheKind::parse(&config.kv_cache));
    kv.fused = config.fused_attn && model::fused_attn_enabled();
    kv.prefill_chunk = config.prefill_chunk;
    kv
}

fn argmax(logits: &[f32]) -> usize {
    let mut best = 0usize;
    for i in 1..logits.len() { if logits[i] > logits[best] { best = i; } }
    best
}

/// Token stream for bench-ctx: tokenized training file (line docs joined with
/// EOS, like --stream) if it exists, else a deterministic LCG over vocab.
fn bench_token_stream(config: &Config, vocab: usize, need: usize) -> Vec<usize> {
    if Path::new(&config.training_file).exists() && Path::new(&config.tokenizer_path).exists() {
        let text = fs::read_to_string(&config.training_file).expect("bench-ctx: read training file");
        let tok = BpeTokenizer::load(&config.tokenizer_path);
        let mut out = Vec::with_capacity(need + 1024);
        for line in text.lines().map(|l| l.trim()).filter(|l| !l.is_empty()) {
            out.push(tok.bos_id);
            out.extend(tok.encode_with_special_tokens(line));
            out.push(tok.eos_id);
            if out.len() >= need { break; }
        }
        if out.len() >= need { out.truncate(need); return out; }
        // Repeat to reach `need` (repeated-text perplexity / decode prompt).
        let base = out.clone();
        while out.len() < need { out.extend_from_slice(&base); }
        out.truncate(need);
        return out;
    }
    let mut state: u64 = 0x1234_5678_9abc_def0;
    (0..need).map(|_| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 33) as usize) % vocab
    }).collect()
}

// ============================================================================
// COMMAND: bench-ctx — long-context decode/prefill bench + Q8 drift + CE buckets
//   Method: for each ctx in {512,1024,2048,4096} <= block_size, prefill
//   ctx-128 prompt tokens (timed separately), then greedy-decode 128 tokens
//   at positions ctx-128..ctx-1 (steady-state decode near full context).
//   --kvCache=both adds an f32-vs-q8 lockstep drift run at max ctx.
//   --benchEval=true instead reports CE/ppl by position bucket over a long
//   token stream (RoPE extrapolation check).
// ============================================================================
fn run_bench_ctx(config: &Config) {
    if config.load_checkpoint.is_empty() {
        eprintln!("Error: --loadCheckpoint is required for bench-ctx.");
        std::process::exit(1);
    }
    if QuantizedModel::try_load(&config.load_checkpoint).is_some() {
        eprintln!("bench-ctx needs an f32 checkpoint (quantized-model KV is f32-only; use inference for Q8/Q4 weights).");
        std::process::exit(1);
    }
    let (mut gpt, _opt, _step) = GPT::load_checkpoint_file(&config.load_checkpoint, false);
    apply_ctx_overrides(&mut gpt, config);
    let c = &gpt.cfg;
    println!("bench-ctx: embd={} head={}/{} (grp={}) layer={} block={} inner={} vocab={} rope_scale={} interp={} theta={:.1}",
             c.n_embd, c.n_head, c.n_kv_head, c.group_size(), c.n_layer, c.block_size, c.inner_dim,
             c.vocab_size, c.rope_scale, c.rope_interp, c.rope_theta());
    println!("KV bytes formula: f32=2*L*block*kv_dim*4={} | q8=2*L*block*kv_dim+2*L*block*n_kv_head*4={}",
             kv_cache_bytes(c, KvCacheKind::F32), kv_cache_bytes(c, KvCacheKind::Q8));
    let mut ws = Workspace::new(&gpt.cfg);
    let block = gpt.cfg.block_size;

    if config.bench_eval {
        let need = if config.bench_tokens > 0 { config.bench_tokens } else { block };
        let n = need.min(block);
        let toks = bench_token_stream(config, gpt.cfg.vocab_size, n + 1);
        let mut kv = make_kv_cache(&gpt, config);
        println!("bench-eval: {} positions, kv={} fused={} (CE of next token by position bucket)",
                 n, kv.kind.name(), kv.fused);
        let buckets = [(0usize, 512usize), (512, 1024), (1024, 2048), (2048, 4096), (4096, usize::MAX)];
        let mut sums = [0.0f64; 5];
        let mut counts = [0usize; 5];
        let t0 = Instant::now();
        for pos in 0..n {
            let logits = gpt.decode_step(toks[pos], pos, &mut kv, &mut ws);
            let mx = vec_max(logits);
            let se: f32 = logits.iter().map(|&l| fast_exp_scalar(l - mx)).sum();
            let ce = ((se.ln() + mx) - logits[toks[pos + 1]]) as f64;
            for (bi, &(lo, hi)) in buckets.iter().enumerate() {
                if pos >= lo && pos < hi { sums[bi] += ce; counts[bi] += 1; }
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        for (bi, &(lo, hi)) in buckets.iter().enumerate() {
            if counts[bi] > 0 {
                let ce = sums[bi] / counts[bi] as f64;
                println!("  pos {:5}..{:<5} n={:5} ce={:.4} ppl={:.2}", lo, hi.min(block), counts[bi], ce, ce.exp());
            }
        }
        let tot: f64 = sums.iter().sum();
        let cnt: usize = counts.iter().sum();
        println!("  overall ce={:.4} ppl={:.2} | {:.0} tok/s decode-eval", tot / cnt as f64, (tot / cnt as f64).exp(), cnt as f64 / dt);
        return;
    }

    let decode_len = 128usize.min(block / 2).max(1);
    let stream = bench_token_stream(config, gpt.cfg.vocab_size, block + decode_len + 16);
    // Warmup (caches/branch predictors) — not timed.
    {
        let mut kv = make_kv_cache(&gpt, config);
        let _ = gpt.prefill(&stream[..64.min(block)], 0, &mut kv, &mut ws);
    }
    for &ctx in &[512usize, 1024, 2048, 4096] {
        if ctx > block { continue; }
        let prefill_len = ctx - decode_len;
        let mut kv = make_kv_cache(&gpt, config);
        let t0 = Instant::now();
        let logits = gpt.prefill(&stream[..prefill_len], 0, &mut kv, &mut ws).to_vec();
        let prefill_dt = t0.elapsed().as_secs_f64();
        let mut next = argmax(&logits);
        let mut gen: Vec<usize> = Vec::with_capacity(decode_len);
        let t1 = Instant::now();
        for i in 0..decode_len {
            gen.push(next);
            if i + 1 < decode_len {
                let pos = prefill_len + i;
                next = argmax(gpt.decode_step(next, pos, &mut kv, &mut ws));
            }
        }
        let decode_dt = t1.elapsed().as_secs_f64();
        // Note: decode loop above runs decode_len-1 decode_steps producing
        // decode_len greedy tokens (first from prefill logits); tok/s uses steps.
        let steps = (decode_len - 1).max(1);
        let mut hash: u64 = 0xcbf29ce484222325;
        for &t in &gen { hash = (hash ^ t as u64).wrapping_mul(0x100000001b3); }
        println!("ctx={:5} kv={} fused={} prefillChunk={} | prefill {} tok {:.3}s ({:.0} tok/s) | decode {} steps {:.3}s ({:.0} tok/s, {:.2} ms/tok) | kv_bytes={} | greedy_hash={:016x} first16={:?}",
                 ctx, kv.kind.name(), kv.fused, kv.prefill_chunk,
                 prefill_len, prefill_dt, prefill_len as f64 / prefill_dt.max(1e-9),
                 steps, decode_dt, steps as f64 / decode_dt.max(1e-9),
                 decode_dt * 1000.0 / steps as f64, kv.memory_bytes(), hash, &gen[..16.min(gen.len())]);
    }

    if config.kv_cache == "both" {
        let ctx = block.min(4096);
        let steps = 64usize.min(ctx / 2);
        let prefill_len = ctx - steps;
        let mut kv_f = KvCache::new_with(&gpt.cfg, KvCacheKind::F32);
        kv_f.fused = config.fused_attn; kv_f.prefill_chunk = config.prefill_chunk;
        let mut kv_q = KvCache::new_with(&gpt.cfg, KvCacheKind::Q8);
        kv_q.fused = config.fused_attn; kv_q.prefill_chunk = config.prefill_chunk;
        let mut ws_q = Workspace::new(&gpt.cfg);
        let lf = gpt.prefill(&stream[..prefill_len], 0, &mut kv_f, &mut ws).to_vec();
        let lq = gpt.prefill(&stream[..prefill_len], 0, &mut kv_q, &mut ws_q).to_vec();
        let mut next = argmax(&lf);
        let (mut max_d, mut sum_d, mut agree) = (0.0f32, 0.0f64, 0usize);
        let mut pairs = 0usize;
        let cmp = |a: &[f32], b: &[f32], max_d: &mut f32, sum_d: &mut f64| {
            for (x, y) in a.iter().zip(b.iter()) {
                let d = (x - y).abs();
                if d > *max_d { *max_d = d; }
                *sum_d += d as f64;
            }
        };
        cmp(&lf, &lq, &mut max_d, &mut sum_d);
        pairs += lf.len();
        if argmax(&lf) == argmax(&lq) { agree += 1; }
        for i in 0..steps {
            let pos = prefill_len + i;
            let lf = gpt.decode_step(next, pos, &mut kv_f, &mut ws).to_vec();
            let lq = gpt.decode_step(next, pos, &mut kv_q, &mut ws_q).to_vec();
            cmp(&lf, &lq, &mut max_d, &mut sum_d);
            pairs += lf.len();
            if argmax(&lf) == argmax(&lq) { agree += 1; }
            next = argmax(&lf);
        }
        println!("q8-drift ctx={} steps={} (lockstep, f32-greedy tokens fed to both): max|dlogit|={:.5} mean|dlogit|={:.6} argmax_agree={}/{} | kv_bytes f32={} q8={} ({:.2}x smaller)",
                 ctx, steps + 1, max_d, sum_d / pairs as f64, agree, steps + 1,
                 kv_f.memory_bytes(), kv_q.memory_bytes(),
                 kv_f.memory_bytes() as f64 / kv_q.memory_bytes() as f64);
    }
}


fn run_rl_cmd(config: &Config) {
    if config.load_checkpoint.is_empty() { eprintln!("Error: --loadCheckpoint is required for rl (SFT policy)."); std::process::exit(1); }
    let tokenizer = BpeTokenizer::load(&config.tokenizer_path);
    let text = fs::read_to_string(&config.training_file).expect("rl: cannot read training file");
    let lines: Vec<String> = text.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect();
    let (mut model, mut opt, _step) = GPT::load_checkpoint_file(&config.load_checkpoint, false);
    let (reference, _ropt, _rstep) = GPT::load_checkpoint_file(&config.load_checkpoint, false);
    let rl_cfg = rl::RlConfig {
        steps: config.num_steps, prompts_per_step: config.batch_size, group: config.rl_group,
        epochs: config.rl_epochs, clip_eps: config.rl_clip, kl_beta: config.rl_kl,
        temperature: config.rl_temp, max_len: config.rl_max_len, lr: config.learning_rate,
        reward: config.rl_reward.clone(), seed: config.seed.unwrap_or(42),
        log_every: config.log_every, eval_prompts: config.rl_eval, adv_std: config.rl_adv_std,
    };
    let eval_lines: Vec<String> = if config.rl_eval_file.is_empty() {
        Vec::new()
    } else {
        fs::read_to_string(&config.rl_eval_file).expect("rl: cannot read rlEvalFile")
            .lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect()
    };
    rl::run_rl(&mut model, &reference, &mut opt, &tokenizer, &lines, &eval_lines, &rl_cfg);
    model.save_checkpoint(&config.save_path, serde_json::json!({"rl": "grpo-lite", "reward": config.rl_reward}), opt.t, &opt);
    println!("RL checkpoint saved to {}", config.save_path);
    print_profile();
}

// ============================================================================
// MAIN
// ============================================================================

fn main() {
    let config = Config::from_args();
    if config.threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(config.threads)
            .build_global();
    }

    match config.command.as_str() {
        "mt-train" | "mt-eval" | "mt-grpo" | "mt-infer" | "mt-sample" => {
            multiturn::run(&std::env::args().collect::<Vec<_>>())
        }
        "amt-train" | "amt-eval" | "amt-infer" => {
            audiomt::run(&std::env::args().collect::<Vec<_>>())
        }
        "audio-train" | "audio-eval" | "audio-infer" | "audio-grpo" => {
            audio::run(&std::env::args().collect::<Vec<_>>())
        }
        "train-tokenizer" | "train_tokenizer" | "bpe" => run_train_tokenizer(&config),
        "train" => run_train(&config),
        "rl" | "grpo" | "train-rl" => run_rl_cmd(&config),
        "eval" => run_eval(&config),
        "quantize" | "quant" => run_quantize(&config),
        "inference" | "generate" | "infer" => run_inference(&config),
        "bench-ctx" | "bench_ctx" => run_bench_ctx(&config),
        _ => {
            println!("\n{}", "=".repeat(70));
            println!("   GPT + GQA + MoE + RoPE + BPE — Ultra-Optimized Rust ({})", simd_name());
            println!("{}", "=".repeat(70));
            println!("\nUsage: gpt-rust <command> [options]\n");
            println!("Commands:");
            println!("  train-tokenizer   Train a BPE tokenizer (fast incremental heap-BPE)");
            println!("  train             Train the GPT model (fused zero-alloc engine)");
            println!("  eval              Evaluate a checkpoint (5.0-gpt / 5.0-gpt-q8|q4) on val split");
            println!("  quantize          Export compact standalone Q8/Q4 deployment checkpoint");
            println!("  inference         Generate text from a checkpoint (O(T) KV-cache)");
            println!("  bench-ctx         Long-context bench: prefill/decode tok/s at ctx 512..4096, Q8 drift (--kvCache=both), CE buckets (--benchEval=true)");
            println!("  rl                GRPO-lite RL fine-tune from SFT checkpoint (--reward=format|exact|contains|numeric|tool --rlGroup=8 --rlEpochs=2 --rlClip=0.2 --rlKl=0.01 --rlTemp=1.0 --rlEvalFile=heldout.txt)");
            println!("  audio-train       Train voice->tool-call model (--manifest=data/manifest.jsonl --steps=3000 --batch=16 --lr=0.003 --ckpt=audio_model.bin --proj=audio_proj.bin)");
            println!("  audio-eval        Evaluate audio model on val + held-out splits (--manifest=data/manifest.jsonl --ckpt=audio_model.bin --proj=audio_proj.bin)");
            println!("  audio-infer       Spoken command wav -> CALL tool(args) (--wav=command.wav --ckpt=audio_model.bin --proj=audio_proj.bin)");
            println!("  audio-grpo        GRPO (KL-anchored) on audio model (--steps=400 --kl=0.01 --ckpt=audio_model_sft.bin --proj=audio_proj_sft.bin)");
            println!("  mt-train/eval/grpo/infer/sample  Multi-turn text agent with <think> traces (mt-train --think=true; mt-grpo --kl=0.02)");
            println!("  amt-train/eval/infer  Multi-turn audio: spoken turns + text tool results, direct CALL (no think)\n");
            println!("Key Options:");
            println!("  Model:      --n_embd=16 --n_head=4 --n_kv_head=2 --n_layer=1 --blockSize=16");
            println!("  Dense default (1 expert, no router/aux; --dense=true forces it) | MoE opt-in: --n_experts=4 --top_k=2 --moeGate=softmax|sigmoid");
            println!("              --auxLoss=0.01 --zLoss=0.001 --routerGrad=true");
            println!("  Arch:       --mlpAct=swiglu|relu2 --mlpMult=4.0");
            println!("              --canonConv=0(off; e.g. 4) --attnGate=none(default)|head|full --embedNorm=true(default)");
            println!("              --mtpWeight=0.2(default, training-only) --logitCap=0.0");
            println!("              --rmsnormGamma=true --qkNorm=true --tieWeights=true");
            println!("  Optimizer:  --opt=adamw|muon --lr=0.01 --muonLr=0(auto=3x) --muonMom=0.95 --ema=0.0");
            println!("  Training:   --numSteps=1000 --batchSize=1 --gradAccum=1 --lrSchedule=cosine|linear|wsd");
            println!("              --warmup=0.05 --decayFrac=0.2 --beta1=0.9 --beta2=0.98 --wd=0.01 --gradClip=1.0 --stream=false");
            println!("  Quantize:   --loadCheckpoint=ckpt.bin --savePath=ckpt_q8.bin --bits=8|4");
            println!("  Eval/Data:  --trainingFile=input.txt --valSplit=0.05 --evalEvery=0 --seed=(random; rl defaults 42)");
            println!("  Tokenizer:  --tokenizerPath=./tokenizer.json --vocabSize=512 --specialTokens=<think>,</think>,<tool_call>,</tool_call> --preTokenizer=syntax(default)|boundary|none");
            println!("  Inference:  --temperature=0.5 --sampleTopK=0 --topP=1.0 --numSamples=20 --genLength=0 --prompt=\"\"");
            println!("  Long ctx:   --kvCache=f32|q8|both --fusedAttn=true|false (env GPT_FUSED_ATTN=0) --prefillChunk=256 (1=decode-only)");
            println!("              --ropeScale=1.0 (NTK-aware theta scaling) --ropeInterp=false (position interpolation) --ctxSize=0 (override block_size on load)");
            println!("  Checkpoint: --savePath=./gpt_checkpoint.bin --saveEvery=0 --loadCheckpoint=");
            println!("  Logging:    --logEvery=1");

            if Path::new(&config.training_file).exists() {
                println!("\n[Defaulting to train mode since {} exists]", config.training_file);
                if !Path::new(&config.tokenizer_path).exists() {
                    run_train_tokenizer(&config);
                }
                run_train(&config);
            }
        }
    }
}
