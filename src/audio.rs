// Voice -> tool call: mel prefix embeddings into the gpt-rust decoder.
// Sequence: <audio> [mel frame embeddings] </audio> CALL tool(args) <EOS>
// Loss only on CALL tokens. Char/byte vocab: 0..255 bytes, 256=<audio>,
// 257=</audio>, 258=<EOS>, 259=<pad/placeholder for audio frames>.
use crate::mel::{wav_to_mel, MEL_BINS};
use crate::model::{compute_inner_dim, AdamW, KvCache, ModelConfig, Workspace, GPT};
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
const EMBD: usize = 128;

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
        block_size: 256,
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

struct Proj {
    w: Vec<f32>, // [MEL_BINS * EMBD]
    b: Vec<f32>,
    mw: Vec<f32>,
    vw: Vec<f32>,
    mb: Vec<f32>,
    vb: Vec<f32>,
    t: usize,
}
impl Proj {
    fn new(rng: &mut StdRng) -> Self {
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
    fn apply(&self, mel_frame: &[f32], out: &mut [f32]) {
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
    fn adam_step(&mut self, gw: &[f32], gb: &[f32], lr: f32) {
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
    fn save(&self, path: &str) {
        let mut buf = Vec::new();
        for v in self.w.iter().chain(self.b.iter()) {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(path, buf).unwrap();
    }
    fn load(path: &str) -> Self {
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
        for &byte in ex.call.as_bytes() {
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
    for _ in 0..48 {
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

fn evaluate(model: &GPT, proj: &Proj, data: &[Example], label: &str, show: usize) -> (f32, f32) {
    let (mut exact, mut tool_ok) = (0usize, 0usize);
    let mut by_lang: HashMap<&str, (usize, usize)> = HashMap::new();
    for (i, ex) in data.iter().enumerate() {
        let pred = greedy(model, proj, &ex.mel);
        let ok = pred.trim() == ex.call;
        let tok = tool_of(pred.trim()) == tool_of(&ex.call);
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
        "{label}: n={} exact={:.1}% tool={:.1}% by_lang={:?}",
        data.len(),
        100.0 * exact as f32 / n,
        100.0 * tool_ok as f32 / n,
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
        _ => eprintln!("audio commands: audio-train | audio-eval | audio-infer --wav=file.wav"),
    }
}

fn train(args: &[String]) {
    let steps: usize = arg(args, "steps", "3000").parse().unwrap();
    let batch_size: usize = arg(args, "batch", "16").parse().unwrap();
    let lr_max: f32 = arg(args, "lr", "0.003").parse().unwrap();
    let manifest = arg(args, "manifest", "data/manifest.jsonl");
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
    let mut rng = StdRng::seed_from_u64(42);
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
            build_batch(&mut model, &proj, &batch, &mut rng, true);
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
        serde_json::json!({"audio_prefix": true, "mel_bins": MEL_BINS, "vocab": VOCAB}),
        steps,
        &opt,
    );
    proj.save(&arg(args, "proj", "audio_proj.bin"));
    evaluate(&model, &proj, &val_data, "val", 5);
    println!("train done in {:.0}s", t0.elapsed().as_secs_f32());
}
