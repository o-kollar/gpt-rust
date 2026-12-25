// Qπ multi-turn audio: spoken turns (mel prefixes) interleaved with text
// tool results, direct CALL/ASK/ANSWER per turn, NO think trace (audio
// think ablation: -10.5 val). Sequence per dialogue:
//   <audio>[mel]</audio> ACTION <eos> <tool>result
//   <audio>[mel]</audio> ACTION <eos> ...
// Loss only on action tokens + eos. Vocab 261: 256=<audio> 257=</audio>
// 258=<eos> 259=<placeholder> 260=<tool>.
use crate::audio::{Proj, EMBD};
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
const TOOL: usize = 260;
const VOCAB: usize = 261;

#[derive(Clone)]
struct Turn {
    text: String,
    kind: String,
    action: String,
    result: String,
    mel: Vec<f32>,
}
#[derive(Clone)]
struct Dialogue {
    split: String,
    lang: String,
    turns: Vec<Turn>,
}

fn load_manifest(path: &str) -> Vec<Dialogue> {
    let raw = fs::read_to_string(path).expect("manifest");
    let mut mel_cache: HashMap<String, Vec<f32>> = HashMap::new();
    let mut out = Vec::new();
    for line in raw.lines() {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        let mut turns = Vec::new();
        for t in v["turns"].as_array().unwrap() {
            let wav = t["wav"].as_str().unwrap().to_string();
            let mel = mel_cache
                .entry(wav.clone())
                .or_insert_with(|| {
                    // initial-turn wavs live in examples/audio_tools/data;
                    // follow-up wavs in data_mt/
                    let bytes = fs::read(&wav)
                        .or_else(|_| fs::read(format!("examples/audio_tools/{wav}")))
                        .unwrap_or_else(|e| panic!("{wav}: {e}"));
                    wav_to_mel(&bytes).unwrap()
                })
                .clone();
            turns.push(Turn {
                text: t["text"].as_str().unwrap().into(),
                kind: t["kind"].as_str().unwrap().into(),
                action: t["action"].as_str().unwrap().into(),
                result: t["result"].as_str().unwrap_or("").into(),
                mel,
            });
        }
        out.push(Dialogue {
            split: v["split"].as_str().unwrap().into(),
            lang: v["lang"].as_str().unwrap().into(),
            turns,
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
        block_size: 768,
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

fn augment_mel(mel: &[f32], rng: &mut StdRng) -> Vec<f32> {
    let n_frames = mel.len() / MEL_BINS;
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
                frame[m] = mel[f * MEL_BINS + src as usize] * gain;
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

/// One sequence element: token id, optional mel frame (prefix embedding),
/// loss flag for the position predicting the NEXT token.
struct Elem {
    tok: usize,
    frame: Option<Vec<f32>>,
    loss: bool,
}

fn dialogue_elems(d: &Dialogue, rng: &mut StdRng, augment: bool) -> Vec<Elem> {
    let mut elems = Vec::new();
    for (i, turn) in d.turns.iter().enumerate() {
        elems.push(Elem { tok: AUDIO_START, frame: None, loss: false });
        let mel = if augment { augment_mel(&turn.mel, rng) } else { turn.mel.clone() };
        for f in 0..mel.len() / MEL_BINS {
            elems.push(Elem {
                tok: PLACEHOLDER,
                frame: Some(mel[f * MEL_BINS..(f + 1) * MEL_BINS].to_vec()),
                loss: false,
            });
        }
        // AUDIO_END position predicts first action byte -> loss from here
        elems.push(Elem { tok: AUDIO_END, frame: None, loss: true });
        for &b in turn.action.as_bytes() {
            elems.push(Elem { tok: b as usize, frame: None, loss: true });
        }
        // last action byte predicts EOS (loss true above); EOS predicts next
        elems.push(Elem { tok: EOS, frame: None, loss: false });
        if !turn.result.is_empty() && i + 1 < d.turns.len() {
            elems.push(Elem { tok: TOOL, frame: None, loss: false });
            for &b in turn.result.as_bytes() {
                elems.push(Elem { tok: b as usize, frame: None, loss: false });
            }
        }
    }
    elems
}

fn build_batch(
    model: &mut GPT,
    proj: &Proj,
    batch: &[&Dialogue],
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
    for d in batch {
        let elems = dialogue_elems(d, rng, augment);
        for (i, e) in elems.iter().enumerate() {
            let pos = inputs.len();
            if let Some(frame) = &e.frame {
                let mut emb = vec![0f32; EMBD];
                proj.apply(frame, &mut emb);
                model.prefix_emb.extend_from_slice(&emb);
                model.prefix_mask.push(true);
                frames_used.push((pos, frame.clone()));
            } else {
                model.prefix_emb.extend_from_slice(&[0.0; EMBD]);
                model.prefix_mask.push(false);
            }
            model.loss_mask.push(e.loss && i + 1 < elems.len());
            inputs.push(e.tok);
            targets.push(if i + 1 < elems.len() { elems[i + 1].tok } else { EOS });
        }
        offsets.push(inputs.len());
    }
    (inputs, targets, offsets, frames_used)
}

/// Greedy-generate the action for turn `upto` given gold history before it.
#[allow(unused_assignments)] // prefill logits overwritten until generation turn
fn greedy_turn(model: &GPT, proj: &Proj, d: &Dialogue, upto: usize) -> String {
    let mut ws = Workspace::new(&model.cfg);
    let mut kv = KvCache::new(&model.cfg);
    let mut pos = 0usize;
    let mut emb = vec![0f32; EMBD];
    let mut logits: Vec<f32> = Vec::new();
    for (i, turn) in d.turns.iter().enumerate().take(upto + 1) {
        logits = model.decode_step(AUDIO_START, pos, &mut kv, &mut ws).to_vec();
        pos += 1;
        for f in 0..turn.mel.len() / MEL_BINS {
            proj.apply(&turn.mel[f * MEL_BINS..(f + 1) * MEL_BINS], &mut emb);
            logits = model.decode_step_embedding(&emb, pos, &mut kv, &mut ws).to_vec();
            pos += 1;
        }
        logits = model.decode_step(AUDIO_END, pos, &mut kv, &mut ws).to_vec();
        pos += 1;
        if i == upto {
            break;
        }
        // gold action + eos + tool result
        for &b in turn.action.as_bytes() {
            logits = model.decode_step(b as usize, pos, &mut kv, &mut ws).to_vec();
            pos += 1;
        }
        logits = model.decode_step(EOS, pos, &mut kv, &mut ws).to_vec();
        pos += 1;
        if !turn.result.is_empty() {
            logits = model.decode_step(TOOL, pos, &mut kv, &mut ws).to_vec();
            pos += 1;
            for &b in turn.result.as_bytes() {
                logits = model.decode_step(b as usize, pos, &mut kv, &mut ws).to_vec();
                pos += 1;
            }
        }
    }
    let mut out: Vec<u8> = Vec::new();
    for _ in 0..80 {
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
    String::from_utf8_lossy(&out).trim().to_string()
}

fn tool_of(action: &str) -> &str {
    action
        .trim_start_matches("CALL ")
        .split('(')
        .next()
        .unwrap_or("")
}

fn evaluate(model: &GPT, proj: &Proj, data: &[Dialogue], label: &str, show: usize) {
    let (mut exact, mut tool_ok, mut turns, mut dlg_ok) = (0usize, 0usize, 0usize, 0usize);
    let mut by_kind: HashMap<&str, (usize, usize)> = HashMap::new();
    let mut by_lang: HashMap<&str, (usize, usize)> = HashMap::new();
    let mut shown = 0;
    for d in data {
        let mut all = true;
        for (i, turn) in d.turns.iter().enumerate() {
            let pred = greedy_turn(model, proj, d, i);
            let ok = pred == turn.action;
            exact += ok as usize;
            tool_ok += (tool_of(&pred) == tool_of(&turn.action)) as usize;
            turns += 1;
            all &= ok;
            let e = by_kind.entry(turn.kind.as_str()).or_insert((0, 0));
            e.0 += ok as usize;
            e.1 += 1;
            let e = by_lang.entry(d.lang.as_str()).or_insert((0, 0));
            e.0 += ok as usize;
            e.1 += 1;
            if shown < show && i > 0 {
                println!("  [{}/{}] {:?} -> {:?} gold {:?} {}", d.lang, turn.kind, turn.text, pred, turn.action, if ok { "OK" } else { "X" });
                shown += 1;
            }
        }
        dlg_ok += all as usize;
    }
    let mut kinds: Vec<String> = by_kind.iter().map(|(k, (a, b))| format!("{k}:{a}/{b}")).collect();
    kinds.sort();
    println!(
        "{label}: dialogues={} turns={} turn_exact={:.1}% tool={:.1}% dialogue_success={:.1}% by_lang={:?} {}",
        data.len(), turns,
        100.0 * exact as f32 / turns as f32,
        100.0 * tool_ok as f32 / turns as f32,
        100.0 * dlg_ok as f32 / data.len() as f32,
        by_lang.iter().map(|(k, (a, b))| format!("{k}:{a}/{b}")).collect::<Vec<_>>(),
        kinds.join(" ")
    );
}

fn arg(args: &[String], key: &str, default: &str) -> String {
    args.iter()
        .find_map(|a| a.strip_prefix(&format!("--{key}=")).map(|s| s.to_string()))
        .unwrap_or_else(|| default.into())
}

pub fn run(args: &[String]) {
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("");
    match cmd {
        "amt-train" => train(args),
        "amt-eval" => {
            let (model, _, _) = GPT::load_checkpoint_file(&arg(args, "ckpt", "amt_model.bin"), false);
            let proj = Proj::load(&arg(args, "proj", "amt_proj.bin"));
            let data = load_manifest(&arg(args, "manifest", "data_mt/manifest.jsonl"));
            for split in ["val", "heldout"] {
                let subset: Vec<Dialogue> = data.iter().filter(|d| d.split == split).cloned().collect();
                evaluate(&model, &proj, &subset, split, 6);
            }
        }
        "amt-infer" => {
            // --wavs=a.wav,b.wav --results="result1|result2" (gold actions unknown:
            // feeds back its own predictions)
            let (model, _, _) = GPT::load_checkpoint_file(&arg(args, "ckpt", "amt_model.bin"), false);
            let proj = Proj::load(&arg(args, "proj", "amt_proj.bin"));
            let wavs: Vec<String> = arg(args, "wavs", "").split(',').map(|s| s.to_string()).collect();
            let results: Vec<String> = arg(args, "results", "").split('|').map(|s| s.to_string()).collect();
            let mut turns: Vec<Turn> = Vec::new();
            for (i, w) in wavs.iter().enumerate() {
                let mel = wav_to_mel(&fs::read(w).expect("wav")).unwrap();
                turns.push(Turn {
                    text: String::new(), kind: "infer".into(), action: String::new(),
                    result: results.get(i).cloned().unwrap_or_default(), mel,
                });
                let d = Dialogue { split: "infer".into(), lang: "?".into(), turns: turns.clone() };
                let pred = greedy_turn(&model, &proj, &d, i);
                println!("turn{}: {}", i + 1, pred);
                turns[i].action = pred;
            }
        }
        _ => eprintln!("amt commands: amt-train | amt-eval | amt-infer --wavs=a.wav,b.wav"),
    }
}

fn train(args: &[String]) {
    let steps: usize = arg(args, "steps", "3000").parse().unwrap();
    let batch_size: usize = arg(args, "batch", "8").parse().unwrap();
    let lr_max: f32 = arg(args, "lr", "0.003").parse().unwrap();
    let seed: u64 = arg(args, "seed", "42").parse().unwrap();
    let manifest = arg(args, "manifest", "data_mt/manifest.jsonl");
    println!("amt-train seed={seed} steps={steps} batch={batch_size} lr={lr_max}");
    let t0 = Instant::now();
    let data = load_manifest(&manifest);
    let train_data: Vec<Dialogue> = data.iter().filter(|d| d.split == "train").cloned().collect();
    let val_data: Vec<Dialogue> = data.iter().filter(|d| d.split == "val").cloned().collect();
    println!("train={} val={} load={:.1}s", train_data.len(), val_data.len(), t0.elapsed().as_secs_f32());
    let mut rng = StdRng::seed_from_u64(seed);
    let mut model = GPT::new(config(), true, &mut rng);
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
        let batch: Vec<&Dialogue> = order[cursor..cursor + batch_size]
            .iter()
            .map(|&i| &train_data[i])
            .collect();
        cursor += batch_size;
        let (inputs, targets, offsets, frames_used) =
            build_batch(&mut model, &proj, &batch, &mut rng, true);
        model.zero_grad();
        let loss = model.forward_backward(&inputs, &targets, &offsets, &mut ws, 1.0);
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
            println!("step {}/{} loss={:.4} lr={:.5} elapsed={:.0}s",
                     step + 1, steps, loss.ce_loss, lr, t0.elapsed().as_secs_f32());
        }
        if (step + 1) % 1000 == 0 && step + 1 < steps {
            evaluate(&model, &proj, &val_data[..60.min(val_data.len())], "val60", 0);
        }
    }
    model.prefix_mask.clear();
    model.loss_mask.clear();
    model.save_checkpoint(
        &arg(args, "ckpt", "amt_model.bin"),
        serde_json::json!({"audio_multiturn": true, "mel_bins": MEL_BINS, "vocab": VOCAB}),
        steps,
        &opt,
    );
    proj.save(&arg(args, "proj", "amt_proj.bin"));
    evaluate(&model, &proj, &val_data, "val", 6);
    println!("train done in {:.0}s", t0.elapsed().as_secs_f32());
}
