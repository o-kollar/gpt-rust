// Voice -> tool call: mel prefix embeddings into the gpt-rust decoder.
// Sequence: <audio> [mel] </audio> [<think>reasoning</think>] CALL tool(args) <EOS>
// Loss only on completion tokens (think+CALL in think mode). Char/byte vocab: 0..255 bytes, 256=<audio>,
// 257=</audio>, 258=<EOS>, 259=<pad/placeholder for audio frames>.
use crate::mel::{wav_to_mel, MEL_BINS};
use crate::kernels::fast_exp_scalar;
use crate::model::{compute_inner_dim, AdamW, KvCache, ModelConfig, PgLoss, Workspace, GPT};
use crate::rl::reward_tool;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::HashMap;
use std::fs;
use std::time::Instant;

const AUDIO_START: usize = 256;
const AUDIO_END: usize = 257;
const EOS: usize = 258;
const PLACEHOLDER: usize = 259;
const VOCAB: usize = 260;
pub(crate) const EMBD: usize = 128;

#[derive(Clone)]
struct Example {
    split: String,
    text: String,
    call: String,
    lang: String,
    voice: String,
    mel: Vec<f32>, // [frames * MEL_BINS]
}

fn load_manifest(path: &str) -> Vec<Example> {
    let raw = fs::read_to_string(path).expect("manifest");
    let mut out = Vec::new();
    for line in raw.lines() {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        let wav = v["wav"].as_str().unwrap();
        let bytes = fs::read(wav).unwrap_or_else(|e| panic!("{wav}: {e}"));
        let mel = wav_to_mel(&bytes).unwrap();
        out.push(Example {
            split: v["split"].as_str().unwrap().into(),
            text: v["text"].as_str().unwrap().into(),
            call: v["call"].as_str().unwrap().into(),
            lang: v["lang"].as_str().unwrap().into(),
            voice: v["voice"].as_str().unwrap().into(),
            mel,
        });
    }
    out
}

fn config() -> ModelConfig {
    ModelConfig {
        vocab_size: VOCAB,
        n_embd: EMBD,
        n_head: 4,
        n_kv_head: 2,
        n_layer: 4,
        block_size: 384, // think traces push long clips past 256; RoPE table only, no params
        n_experts: 1,
        top_k: 0,
        inner_dim: compute_inner_dim(EMBD, 4.0),
        use_rmsnorm_gamma: true,
        use_qk_norm: true,
        tie_weights: true,
        router_grad: false,
        aux_loss_weight: 0.0,
        z_loss_weight: 0.0,
        eps_norm: 1e-5,
        mlp_act: "swiglu".into(),
        moe_aux_free: false,
        logit_cap: 0.0,
        canon_k: 0,
        attn_gate: 0,
        use_embed_norm: true,
        mtp_weight: 0.0,
        rope_scale: 1.0,
        rope_interp: false,
    }
}

pub(crate) struct Proj {
    pub(crate) w: Vec<f32>, // [MEL_BINS * EMBD]
    pub(crate) b: Vec<f32>,
    mw: Vec<f32>,
    vw: Vec<f32>,
    mb: Vec<f32>,
    vb: Vec<f32>,
    t: usize,
}
impl Proj {
    pub(crate) fn new(rng: &mut StdRng) -> Self {
        let scale = (2.0 / (MEL_BINS + EMBD) as f32).sqrt();
        Self {
            w: (0..MEL_BINS * EMBD).map(|_| rng.gen_range(-scale..scale)).collect(),
            b: vec![0.0; EMBD],
            mw: vec![0.0; MEL_BINS * EMBD],
            vw: vec![0.0; MEL_BINS * EMBD],
            mb: vec![0.0; EMBD],
            vb: vec![0.0; EMBD],
            t: 0,
        }
    }
    pub(crate) fn apply(&self, mel_frame: &[f32], out: &mut [f32]) {
        out.copy_from_slice(&self.b);
        for i in 0..MEL_BINS {
            let x = mel_frame[i];
            if x != 0.0 {
                for j in 0..EMBD {
                    out[j] += x * self.w[i * EMBD + j];
                }
            }
        }
    }
    pub(crate) fn adam_step(&mut self, gw: &[f32], gb: &[f32], lr: f32) {
        self.t += 1;
        let (b1, b2) = (0.9f32, 0.999f32);
        let bc1 = 1.0 - b1.powi(self.t as i32);
        let bc2 = 1.0 - b2.powi(self.t as i32);
        for i in 0..self.w.len() {
            self.mw[i] = b1 * self.mw[i] + (1.0 - b1) * gw[i];
            self.vw[i] = b2 * self.vw[i] + (1.0 - b2) * gw[i] * gw[i];
            self.w[i] -= lr * (self.mw[i] / bc1) / ((self.vw[i] / bc2).sqrt() + 1e-8);
        }
        for i in 0..EMBD {
            self.mb[i] = b1 * self.mb[i] + (1.0 - b1) * gb[i];
            self.vb[i] = b2 * self.vb[i] + (1.0 - b2) * gb[i] * gb[i];
            self.b[i] -= lr * (self.mb[i] / bc1) / ((self.vb[i] / bc2).sqrt() + 1e-8);
        }
    }
    pub(crate) fn save(&self, path: &str) {
        let mut buf = Vec::new();
        for v in self.w.iter().chain(self.b.iter()) {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(path, buf).unwrap();
    }
    pub(crate) fn load(path: &str) -> Self {
        let bytes = fs::read(path).expect("proj file");
        let vals: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals.len(), MEL_BINS * EMBD + EMBD);
        let mut rng = StdRng::seed_from_u64(0);
        let mut p = Proj::new(&mut rng);
        p.w.copy_from_slice(&vals[..MEL_BINS * EMBD]);
        p.b.copy_from_slice(&vals[MEL_BINS * EMBD..]);
        p
    }
}

/// Build one packed batch. Returns (inputs, targets, offsets).
/// Fills model.prefix_emb/mask/loss_mask and returns mel frames used
/// (for proj gradient: [(batch_pos, mel_frame)]).
fn build_batch(
    model: &mut GPT,
    proj: &Proj,
    batch: &[&Example],
    rng: &mut StdRng,
    augment: bool,
    think: bool,
) -> (Vec<usize>, Vec<usize>, Vec<usize>, Vec<(usize, Vec<f32>)>) {
    let mut inputs = Vec::new();
    let mut targets = Vec::new();
    let mut offsets = vec![0usize];
    model.prefix_emb.clear();
    model.prefix_mask.clear();
    model.loss_mask.clear();
    let mut frames_used = Vec::new();
    for ex in batch {
        let n_frames = ex.mel.len() / MEL_BINS;
        let mut seq: Vec<usize> = vec![AUDIO_START];
        let mut mask: Vec<bool> = vec![false];
        // SpecAugment params
        let (f0, fw) = if augment && rng.gen_bool(0.5) {
            (rng.gen_range(0..MEL_BINS - 8), rng.gen_range(2..10))
        } else {
            (0, 0)
        };
        let (t0, tw) = if augment && rng.gen_bool(0.5) && n_frames > 12 {
            (rng.gen_range(0..n_frames - 6), rng.gen_range(2..8))
        } else {
            (0, 0)
        };
        let gain = if augment { rng.gen_range(0.85..1.15) } else { 1.0 };
        // time warp (resample frame index) + freq shift (roll bins) augmentation
        let warp = if augment { rng.gen_range(0.88..1.14) } else { 1.0 };
        let fshift: i32 = if augment { rng.gen_range(-2..=2) } else { 0 };
        let warped_frames = ((n_frames as f32) / warp) as usize;
        for wf in 0..warped_frames {
            let f = ((wf as f32 * warp) as usize).min(n_frames - 1);
            let mut frame = vec![0f32; MEL_BINS];
            for m in 0..MEL_BINS {
                let src = m as i32 - fshift;
                if src >= 0 && (src as usize) < MEL_BINS {
                    frame[m] = ex.mel[f * MEL_BINS + src as usize] * gain;
                }
            }
            if fw > 0 {
                for m in f0..(f0 + fw).min(MEL_BINS) {
                    frame[m] = 0.0;
                }
            }
            if tw > 0 && f >= t0 && f < t0 + tw {
                frame.iter_mut().for_each(|v| *v = 0.0);
            }
            let pos = inputs.len() + seq.len();
            let mut emb = vec![0f32; EMBD];
            proj.apply(&frame, &mut emb);
            // placeholder slots in prefix arrays for non-audio positions
            while model.prefix_emb.len() < pos * EMBD {
                model.prefix_emb.extend_from_slice(&[0.0; EMBD]);
                model.prefix_mask.push(false);
            }
            model.prefix_emb.extend_from_slice(&emb);
            model.prefix_mask.push(true);
            frames_used.push((pos, frame));
            seq.push(PLACEHOLDER);
            mask.push(false);
        }
        seq.push(AUDIO_END);
        mask.push(false);
        for &byte in completion(ex, think).as_bytes() {
            seq.push(byte as usize);
            mask.push(false);
        }
        seq.push(EOS);
        mask.push(false);
        // loss on positions predicting CALL..EOS (i.e. from AUDIO_END pos;
        // warped_frames, not n_frames — sequence length follows the warp)
        let audio_end_pos = 1 + warped_frames;
        for i in 0..seq.len() {
            model.loss_mask.push(i >= audio_end_pos && i + 1 < seq.len());
        }
        for i in 0..seq.len() {
            inputs.push(seq[i]);
            targets.push(if i + 1 < seq.len() { seq[i + 1] } else { EOS });
            if model.prefix_mask.len() < inputs.len() {
                model.prefix_emb.extend_from_slice(&[0.0; EMBD]);
                model.prefix_mask.push(false);
            }
        }
        offsets.push(inputs.len());
    }
    (inputs, targets, offsets, frames_used)
}

fn greedy(model: &GPT, proj: &Proj, mel: &[f32]) -> String {
    let mut ws = Workspace::new(&model.cfg);
    let mut kv = KvCache::new(&model.cfg);
    let n_frames = mel.len() / MEL_BINS;
    let mut pos = 0usize;
    let _ = model.decode_step(AUDIO_START, pos, &mut kv, &mut ws);
    pos += 1;
    let mut emb = vec![0f32; EMBD];
    for f in 0..n_frames {
        proj.apply(&mel[f * MEL_BINS..(f + 1) * MEL_BINS], &mut emb);
        let _ = model.decode_step_embedding(&emb, pos, &mut kv, &mut ws);
        pos += 1;
    }
    let mut logits = model.decode_step(AUDIO_END, pos, &mut kv, &mut ws).to_vec();
    pos += 1;
    let mut out: Vec<u8> = Vec::new();
    for _ in 0..160 {
        let tok = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        if tok == EOS || pos >= model.cfg.block_size {
            break;
        }
        if tok < 256 {
            out.push(tok as u8);
        }
        logits = model.decode_step(tok, pos, &mut kv, &mut ws).to_vec();
        pos += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}

fn tool_of(call: &str) -> &str {
    call.trim_start_matches("CALL ")
        .split('(')
        .next()
        .unwrap_or("")
}

fn think_text(call: &str) -> String {
    // Short inner-dialogue trace derived from gold call (training target only;
    // at inference model must generate it from audio). States intent, slots,
    // and the nearest confusable alternative before choosing the tool.
    let inner = call.trim_start_matches("CALL ");
    let tool = tool_of(call);
    let args = inner.split('(').nth(1).unwrap_or("").trim_end_matches(')');
    let slot = |k: &str| args.split(',').find_map(|a| a.strip_prefix(&format!("{k}="))).unwrap_or("-");
    let body = match tool {
        "get_sleep" => format!("sleep question; period {}; not hrv; choose get_sleep", slot("period")),
        "get_hrv" => format!("hrv question; period {}; not sleep; choose get_hrv", slot("period")),
        "get_activities" => format!("activity list; type {} limit {}; choose get_activities", slot("type"), slot("limit")),
        "get_recovery" => "recovery status; no period needed; choose get_recovery".into(),
        "get_safe_to_spend" => "spending allowance; not past spending; choose get_safe_to_spend".into(),
        "ask_spending" => format!("past spending; target {} period {}; not allowance; choose ask_spending", slot("target"), slot("period")),
        "get_subscriptions" => "subscriptions list; no args; choose get_subscriptions".into(),
        "set_limit" => format!("set spending cap; category {} amount {}; not a query; choose set_limit", slot("category"), slot("amount")),
        _ => format!("choose {tool}; args {args}"),
    };
    format!("<think>{body}</think>")
}
fn completion(ex: &Example, think: bool) -> String {
    if think { format!("{}{}", think_text(&ex.call), ex.call) } else { ex.call.clone() }
}
fn extract_call(pred: &str) -> &str {
    match pred.find("CALL ") { Some(i) => pred[i..].trim(), None => pred.trim() }
}
fn evaluate(model: &GPT, proj: &Proj, data: &[Example], label: &str, show: usize) -> (f32, f32) {
    let (mut exact, mut tool_ok, mut think_ok) = (0usize, 0usize, 0usize);
    let mut by_lang: HashMap<&str, (usize, usize)> = HashMap::new();
    for (i, ex) in data.iter().enumerate() {
        let pred = greedy(model, proj, &ex.mel);
        let call_pred = extract_call(&pred);
        let ok = call_pred == ex.call;
        let tok = tool_of(call_pred) == tool_of(&ex.call);
        think_ok += (pred.trim_start().starts_with("<think>") && pred.contains("</think>CALL ")) as usize;
        exact += ok as usize;
        tool_ok += tok as usize;
        let e = by_lang.entry(ex.lang.as_str()).or_insert((0, 0));
        e.0 += ok as usize;
        e.1 += 1;
        if i < show || (!ok && i < show + 5) {
            println!(
                "  [{}/{}] {:?} -> pred {:?} gold {:?} {}",
                ex.lang,
                ex.voice,
                ex.text,
                pred.trim(),
                ex.call,
                if ok { "OK" } else { "X" }
            );
        }
    }
    let n = data.len() as f32;
    println!(
        "{label}: n={} exact={:.1}% tool={:.1}% think_fmt={:.1}% by_lang={:?}",
        data.len(),
        100.0 * exact as f32 / n,
        100.0 * tool_ok as f32 / n,
        100.0 * think_ok as f32 / n,
        by_lang
            .iter()
            .map(|(k, (a, b))| format!("{k}:{a}/{b}"))
            .collect::<Vec<_>>()
    );
    (exact as f32 / n, tool_ok as f32 / n)
}

fn arg(args: &[String], key: &str, default: &str) -> String {
    args.iter()
        .find_map(|a| a.strip_prefix(&format!("--{key}=")).map(|s| s.to_string()))
        .unwrap_or_else(|| default.into())
}

pub fn run(args: &[String]) {
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("");
    match cmd {
        "audio-train" => train(args),
        "audio-grpo" => grpo(args),
        "audio-eval" => {
            let (model, _, _) = GPT::load_checkpoint_file(&arg(args, "ckpt", "audio_model.bin"), false);
            let proj = Proj::load(&arg(args, "proj", "audio_proj.bin"));
            let data = load_manifest(&arg(args, "manifest", "data/manifest.jsonl"));
            for split in ["val", "heldout"] {
                let subset: Vec<Example> = data.iter().filter(|e| e.split == split).cloned().collect();
                evaluate(&model, &proj, &subset, split, 8);
            }
        }
        "audio-infer" => {
            let (model, _, _) = GPT::load_checkpoint_file(&arg(args, "ckpt", "audio_model.bin"), false);
            let proj = Proj::load(&arg(args, "proj", "audio_proj.bin"));
            let wav_path = arg(args, "wav", "");
            let bytes = fs::read(&wav_path).expect("wav file");
            let mel = wav_to_mel(&bytes).unwrap();
            println!("{}", greedy(&model, &proj, &mel).trim());
        }
        _ => eprintln!("audio commands: audio-train | audio-eval | audio-infer --wav=file.wav | audio-grpo"),
    }
}

fn train(args: &[String]) {
    let steps: usize = arg(args, "steps", "3000").parse().unwrap();
    let batch_size: usize = arg(args, "batch", "16").parse().unwrap();
    let lr_max: f32 = arg(args, "lr", "0.003").parse().unwrap();
    let manifest = arg(args, "manifest", "data/manifest.jsonl");
    let think = arg(args, "think", "false") == "true";
    let seed: u64 = arg(args, "seed", "42").parse().unwrap();
    println!("audio-train think={think} seed={seed} steps={steps} batch={batch_size} lr={lr_max}");
    let t0 = Instant::now();
    let data = load_manifest(&manifest);
    let train_data: Vec<Example> = data.iter().filter(|e| e.split == "train").cloned().collect();
    let val_data: Vec<Example> = data.iter().filter(|e| e.split == "val").cloned().collect();
    let avg_frames = train_data.iter().map(|e| e.mel.len() / MEL_BINS).sum::<usize>() as f32
        / train_data.len() as f32;
    println!(
        "train={} val={} avg_mel_frames={:.1} mel_load={:.1}s",
        train_data.len(),
        val_data.len(),
        avg_frames,
        t0.elapsed().as_secs_f32()
    );
    let mut rng = StdRng::seed_from_u64(seed);
    let cfg = config();
    let mut model = GPT::new(cfg, true, &mut rng);
    println!("params={}", model.total_params() + MEL_BINS * EMBD + EMBD);
    let mut proj = Proj::new(&mut rng);
    let mut opt = AdamW::new(model.layout.total, lr_max, 0.9, 0.95, 0.0);
    let mut ws = Workspace::new(&model.cfg);
    let mut order: Vec<usize> = (0..train_data.len()).collect();
    let mut cursor = order.len();
    for step in 0..steps {
        if cursor + batch_size > order.len() {
            use rand::seq::SliceRandom;
            order.shuffle(&mut rng);
            cursor = 0;
        }
        let batch: Vec<&Example> = order[cursor..cursor + batch_size]
            .iter()
            .map(|&i| &train_data[i])
            .collect();
        cursor += batch_size;
        let (inputs, targets, offsets, frames_used) =
            build_batch(&mut model, &proj, &batch, &mut rng, true, think);
        model.zero_grad();
        let loss = model.forward_backward(&inputs, &targets, &offsets, &mut ws, 1.0);
        // proj gradients from d_prefix at audio positions
        let mut gw = vec![0f32; MEL_BINS * EMBD];
        let mut gb = vec![0f32; EMBD];
        for (pos, frame) in &frames_used {
            let d = &model.d_prefix[pos * EMBD..(pos + 1) * EMBD];
            for j in 0..EMBD {
                gb[j] += d[j];
            }
            for i in 0..MEL_BINS {
                if frame[i] != 0.0 {
                    for j in 0..EMBD {
                        gw[i * EMBD + j] += frame[i] * d[j];
                    }
                }
            }
        }
        let warmup = 100.0;
        let lr = if (step as f32) < warmup {
            lr_max * (step as f32 + 1.0) / warmup
        } else {
            let p = (step as f32 - warmup) / (steps as f32 - warmup).max(1.0);
            lr_max * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
        };
        model.clip_grad(1.0);
        opt.step(&mut model, Some(lr));
        proj.adam_step(&gw, &gb, lr);
        if step % 100 == 0 || step + 1 == steps {
            println!(
                "step {}/{} loss={:.4} lr={:.5} elapsed={:.0}s",
                step + 1,
                steps,
                loss.ce_loss,
                lr,
                t0.elapsed().as_secs_f32()
            );
        }
        if (step + 1) % 1000 == 0 && step + 1 < steps {
            evaluate(&model, &proj, &val_data[..100.min(val_data.len())], "val100", 0);
        }
    }
    model.prefix_mask.clear();
    model.loss_mask.clear();
    model.save_checkpoint(
        &arg(args, "ckpt", "audio_model.bin"),
        serde_json::json!({"audio_prefix": true, "mel_bins": MEL_BINS, "vocab": VOCAB, "think": think}),
        steps,
        &opt,
    );
    proj.save(&arg(args, "proj", "audio_proj.bin"));
    evaluate(&model, &proj, &val_data, "val", 5);
    println!("train done in {:.0}s", t0.elapsed().as_secs_f32());
}

// ---------- GRPO on audio tool-calling ----------
// Same GRPO-lite as rl.rs (group sampling, advantage = r - group mean,
// PPO-clipped surrogate via forward_backward_pg, KL-to-reference surrogate),
// adapted to mel-prefix prompts: each group member gets its own augmented
// mel (SpecAugment/gain/time-warp/freq-shift, as in SFT), sampled at temp,
// scored with reward_tool (0.45 tool + 0.45 arg F1 + 0.10 exact), then packed
// as <audio> [prefix frames] </audio> <sampled CALL..EOS> with PG weights
// only on sampled tokens. Proj trains from d_prefix like SFT.

fn augment_mel(ex: &Example, rng: &mut StdRng) -> Vec<f32> {
    let n_frames = ex.mel.len() / MEL_BINS;
    let (f0, fw) = if rng.gen_bool(0.5) {
        (rng.gen_range(0..MEL_BINS - 8), rng.gen_range(2..10))
    } else { (0, 0) };
    let (t0, tw) = if rng.gen_bool(0.5) && n_frames > 12 {
        (rng.gen_range(0..n_frames - 6), rng.gen_range(2..8))
    } else { (0, 0) };
    let gain = rng.gen_range(0.85..1.15);
    let warp = rng.gen_range(0.88..1.14);
    let fshift: i32 = rng.gen_range(-2..=2);
    let warped = ((n_frames as f32) / warp) as usize;
    let mut out = Vec::with_capacity(warped * MEL_BINS);
    for wf in 0..warped {
        let f = ((wf as f32 * warp) as usize).min(n_frames - 1);
        let mut frame = vec![0f32; MEL_BINS];
        for m in 0..MEL_BINS {
            let src = m as i32 - fshift;
            if src >= 0 && (src as usize) < MEL_BINS {
                frame[m] = ex.mel[f * MEL_BINS + src as usize] * gain;
            }
        }
        if fw > 0 {
            for m in f0..(f0 + fw).min(MEL_BINS) { frame[m] = 0.0; }
        }
        if tw > 0 && f >= t0 && f < t0 + tw {
            frame.iter_mut().for_each(|v| *v = 0.0);
        }
        out.extend_from_slice(&frame);
    }
    out
}

fn sample_completion(
    model: &GPT, proj: &Proj, mel: &[f32], temp: f32, rng: &mut StdRng,
) -> (Vec<usize>, Vec<f32>, String) {
    let mut ws = Workspace::new(&model.cfg);
    let mut kv = KvCache::new(&model.cfg);
    let n_frames = mel.len() / MEL_BINS;
    let mut pos = 0usize;
    let _ = model.decode_step(AUDIO_START, pos, &mut kv, &mut ws);
    pos += 1;
    let mut emb = vec![0f32; EMBD];
    for f in 0..n_frames {
        proj.apply(&mel[f * MEL_BINS..(f + 1) * MEL_BINS], &mut emb);
        let _ = model.decode_step_embedding(&emb, pos, &mut kv, &mut ws);
        pos += 1;
    }
    let mut logits = model.decode_step(AUDIO_END, pos, &mut kv, &mut ws).to_vec();
    pos += 1;
    let (mut toks, mut logps, mut out) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..160 {
        // logp under raw policy (temp=1 sampling => behaviour == policy)
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = logits.iter().map(|&l| fast_exp_scalar(l - mx)).sum();
        let lse = mx + sum.ln();
        let tok = if temp <= 1e-6 {
            logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i).unwrap()
        } else {
            let inv_t = 1.0 / temp;
            let mx_t = mx * inv_t;
            let mut probs: Vec<f32> =
                logits.iter().map(|&l| fast_exp_scalar(l * inv_t - mx_t)).collect();
            let psum: f32 = probs.iter().sum();
            let mut rv = rng.gen::<f32>() * psum;
            let mut pick = probs.len() - 1;
            for (i, p) in probs.iter_mut().enumerate() {
                rv -= *p;
                if rv <= 0.0 { pick = i; break; }
            }
            pick
        };
        logps.push(logits[tok] - lse);
        toks.push(tok);
        if tok == EOS || pos >= model.cfg.block_size { break; }
        if tok < 256 { out.push(tok as u8); }
        logits = model.decode_step(tok, pos, &mut kv, &mut ws).to_vec();
        pos += 1;
    }
    (toks, logps, String::from_utf8_lossy(&out).to_string())
}

struct GrpoComp {
    mel: Vec<f32>,
    gen: Vec<usize>,
    logps: Vec<f32>,
    reward: f32,
    exact: bool,
}

/// Pack completions for PG; sets prefix_emb/mask on `model` using `proj`.
/// Returns (inputs, targets, offsets, weights, old_logp, frames_used).
fn pack_grpo(
    model: &mut GPT, proj: &Proj, comps: &[GrpoComp], advs: &[f32], norm: f32,
) -> (Vec<usize>, Vec<usize>, Vec<usize>, Vec<f32>, Vec<f32>, Vec<(usize, Vec<f32>)>) {
    let (mut inputs, mut targets, mut weights, mut old_logp) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut offsets = vec![0usize];
    let mut frames_used = Vec::new();
    model.prefix_emb.clear();
    model.prefix_mask.clear();
    model.loss_mask.clear();
    for (ci, c) in comps.iter().enumerate() {
        let n_frames = c.mel.len() / MEL_BINS;
        let mut seq: Vec<usize> = vec![AUDIO_START];
        seq.extend(std::iter::repeat(PLACEHOLDER).take(n_frames));
        seq.push(AUDIO_END);
        let prompt_len = seq.len();
        seq.extend_from_slice(&c.gen);
        // prefix embeddings at placeholder positions
        let base = inputs.len();
        for t in 0..seq.len() - 1 {
            let pos = base + t;
            while model.prefix_mask.len() < pos {
                model.prefix_emb.extend_from_slice(&[0.0; EMBD]);
                model.prefix_mask.push(false);
            }
            if t >= 1 && t <= n_frames {
                let frame = c.mel[(t - 1) * MEL_BINS..t * MEL_BINS].to_vec();
                let mut emb = vec![0f32; EMBD];
                proj.apply(&frame, &mut emb);
                model.prefix_emb.extend_from_slice(&emb);
                model.prefix_mask.push(true);
                frames_used.push((pos, frame));
            } else {
                model.prefix_emb.extend_from_slice(&[0.0; EMBD]);
                model.prefix_mask.push(false);
            }
            inputs.push(seq[t]);
            targets.push(seq[t + 1]);
            if t + 1 >= prompt_len {
                weights.push(advs[ci] * norm / c.gen.len().max(1) as f32);
                old_logp.push(c.logps[t + 1 - prompt_len]);
            } else {
                weights.push(0.0);
                old_logp.push(0.0);
            }
        }
        offsets.push(inputs.len());
    }
    (inputs, targets, offsets, weights, old_logp, frames_used)
}

fn grpo(args: &[String]) {
    let steps: usize = arg(args, "steps", "300").parse().unwrap();
    let prompts_per_step: usize = arg(args, "prompts", "8").parse().unwrap();
    let group: usize = arg(args, "group", "8").parse().unwrap();
    let epochs: usize = arg(args, "epochs", "2").parse().unwrap();
    let lr: f32 = arg(args, "lr", "0.0001").parse().unwrap();
    let temp: f32 = arg(args, "temp", "1.0").parse().unwrap();
    let kl_beta: f32 = arg(args, "kl", "0.01").parse().unwrap();
    let clip_eps: f32 = arg(args, "clip", "0.2").parse().unwrap();
    let seed: u64 = arg(args, "seed", "42").parse().unwrap();
    let ckpt_in = arg(args, "ckpt", "audio_model_sft.bin");
    let proj_in = arg(args, "proj", "audio_proj_sft.bin");
    let ckpt_out = arg(args, "out", "audio_model_grpo.bin");
    let proj_out = arg(args, "proj-out", "audio_proj_grpo.bin");
    let t0 = Instant::now();
    let data = load_manifest(&arg(args, "manifest", "data/manifest.jsonl"));
    let train_data: Vec<Example> =
        data.iter().filter(|e| e.split == "train").cloned().collect();
    let val_data: Vec<Example> =
        data.iter().filter(|e| e.split == "val").cloned().collect();
    let held_data: Vec<Example> =
        data.iter().filter(|e| e.split == "heldout").cloned().collect();
    println!("grpo train={} val={} heldout={} mel_load={:.1}s",
        train_data.len(), val_data.len(), held_data.len(), t0.elapsed().as_secs_f32());
    let (mut model, _, _) = GPT::load_checkpoint_file(&ckpt_in, false);
    let (mut reference, _, _) = GPT::load_checkpoint_file(&ckpt_in, false);
    let mut proj = Proj::load(&proj_in);
    let ref_proj = Proj::load(&proj_in);
    println!("GRPO audio: steps={steps} prompts/step={prompts_per_step} group={group} \
        epochs={epochs} lr={lr} temp={temp} kl={kl_beta} clip={clip_eps} seed={seed} \
        adv=r-mean reward=tool(0.45/0.45/0.10)");
    let skip_eval = arg(args, "skip-eval", "false") == "true";
    if !skip_eval {
        evaluate(&model, &proj, &val_data, "val before", 0);
        evaluate(&model, &proj, &held_data, "heldout before", 0);
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let mut opt = AdamW::new(model.layout.total, lr, 0.9, 0.95, 0.0);
    let mut ws = Workspace::new(&model.cfg);
    let norm = 1.0 / (prompts_per_step * group) as f32;
    for step in 0..steps {
        let mut comps: Vec<GrpoComp> = Vec::new();
        let mut advs: Vec<f32> = Vec::new();
        let mut active = 0usize;
        for _ in 0..prompts_per_step {
            let ex = &train_data[rng.gen_range(0..train_data.len())];
            let start = comps.len();
            for _ in 0..group {
                let mel = augment_mel(ex, &mut rng);
                let (gen, logps, text) = sample_completion(&model, &proj, &mel, temp, &mut rng);
                let reward = reward_tool(extract_call(&text), &ex.call);
                let exact = extract_call(&text) == ex.call;
                comps.push(GrpoComp { mel, gen, logps, reward, exact });
            }
            let g = &comps[start..];
            let mean = g.iter().map(|c| c.reward).sum::<f32>() / g.len() as f32;
            let var = g.iter().map(|c| (c.reward - mean).powi(2)).sum::<f32>() / g.len() as f32;
            if var.sqrt() > 1e-3 { active += 1; }
            for c in g { advs.push(c.reward - mean); }
        }
        let mean_reward = comps.iter().map(|c| c.reward).sum::<f32>() / comps.len() as f32;
        let exact_rate =
            comps.iter().filter(|c| c.exact).count() as f32 / comps.len() as f32;
        // reference probs (SFT policy, ref proj embeddings)
        let ref_probs: Option<Vec<f32>> = if kl_beta > 0.0 {
            let (inputs, targets, offsets, _, _, _) =
                pack_grpo(&mut reference, &ref_proj, &comps, &advs, norm);
            reference.eval_loss_batch(&inputs, &targets, &offsets, &mut ws);
            let vocab = VOCAB;
            let logits = ws.inf_logits[..inputs.len() * vocab].to_vec();
            let mut probs = vec![0.0f32; logits.len()];
            for t in 0..inputs.len() {
                let row = &logits[t * vocab..(t + 1) * vocab];
                let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for j in 0..vocab {
                    let e = fast_exp_scalar(row[j] - mx);
                    probs[t * vocab + j] = e;
                    sum += e;
                }
                for j in 0..vocab { probs[t * vocab + j] /= sum; }
            }
            Some(probs)
        } else { None };
        let mut last_loss = 0.0f32;
        for _epoch in 0..epochs {
            let (inputs, targets, offsets, weights, old_logp, frames_used) =
                pack_grpo(&mut model, &proj, &comps, &advs, norm);
            model.zero_grad();
            let pg = PgLoss {
                weights: &weights,
                old_logp: &old_logp,
                clip_eps,
                kl_beta: kl_beta * norm,
                ref_probs: ref_probs.as_deref(),
            };
            let sl = model.forward_backward_pg(&inputs, &targets, &offsets, &mut ws, 1.0, Some(&pg));
            last_loss = sl.total_loss;
            // proj gradients from d_prefix at audio positions
            let mut gw = vec![0f32; MEL_BINS * EMBD];
            let mut gb = vec![0f32; EMBD];
            for (pos, frame) in &frames_used {
                let d = &model.d_prefix[pos * EMBD..(pos + 1) * EMBD];
                for j in 0..EMBD { gb[j] += d[j]; }
                for i in 0..MEL_BINS {
                    if frame[i] != 0.0 {
                        for j in 0..EMBD { gw[i * EMBD + j] += frame[i] * d[j]; }
                    }
                }
            }
            model.clip_grad(1.0);
            opt.step(&mut model, Some(lr));
            proj.adam_step(&gw, &gb, lr);
        }
        if (step + 1) % 10 == 0 || step == 0 {
            println!("grpo step {:4}/{} | reward {:.4} | exact {:.3} | active {}/{} | pg_loss {:.4} | {:.0}s",
                step + 1, steps, mean_reward, exact_rate, active, prompts_per_step,
                last_loss, t0.elapsed().as_secs_f32());
        }
        if (step + 1) % 100 == 0 && step + 1 < steps {
            evaluate(&model, &proj, &val_data[..100], "val100", 0);
            model.prefix_mask.clear();
            model.loss_mask.clear();
            model.save_checkpoint(&format!("{}_s{}.bin", ckpt_out.trim_end_matches(".bin"), step + 1),
                serde_json::json!({"audio_prefix": true, "grpo_step": step + 1}), step + 1, &opt);
            proj.save(&format!("{}_s{}.bin", proj_out.trim_end_matches(".bin"), step + 1));
        }
    }
    model.prefix_mask.clear();
    model.loss_mask.clear();
    model.save_checkpoint(&ckpt_out,
        serde_json::json!({"audio_prefix": true, "mel_bins": MEL_BINS, "vocab": VOCAB, "grpo": true}),
        steps, &opt);
    proj.save(&proj_out);
    if !skip_eval {
        evaluate(&model, &proj, &val_data, "val after", 5);
        evaluate(&model, &proj, &held_data, "heldout after", 5);
    }
    println!("grpo done in {:.0}s -> {ckpt_out} {proj_out}", t0.elapsed().as_secs_f32());
}
