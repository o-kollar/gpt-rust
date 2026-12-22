// GRPO-lite RL fine-tuning.
//
// Algorithm (explicit): for each prompt, sample a group of G completions from
// the current policy, score with a pluggable reward, advantage = (r-mean)/std
// within the group, then PPO-clipped surrogate updates for a few inner epochs
// with a KL-to-reference surrogate gradient (beta*(p-p_ref)). No value network
// (that is the GRPO point). Limits: on-policy group sampling each step, small
// batches, reward must be computable from text; behaviour logp recorded at
// sampling temperature, ratio uses raw-policy logp (exact when temp=1).
use crate::kernels::fast_exp_scalar;
use crate::model::{AdamW, KvCache, PgLoss, Workspace, GPT};
use crate::tokenizer::BpeTokenizer;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::time::Instant;

pub struct RlConfig {
    pub steps: usize,
    pub prompts_per_step: usize,
    pub group: usize,
    pub epochs: usize,
    pub clip_eps: f32,
    pub kl_beta: f32,
    pub temperature: f32,
    pub max_len: usize,
    pub lr: f32,
    pub reward: String,
    pub seed: u64,
    pub log_every: usize,
    pub eval_prompts: usize,
    pub adv_std: bool, // false = Dr.GRPO-style advantage (r-mean), no std blow-up of shaping noise
}

// ---------- reward functions (pluggable by name) ----------
fn field<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let start = text.find(key)? + key.len();
    let rest = &text[start..];
    let end = rest.find(|c: char| c == ' ' || c == '\n').unwrap_or(rest.len());
    Some(rest[..end].trim_matches(','))
}
/// Structured-output reward for `SHOW x CHAPTERS y KEEP z SAY ...` completions.
pub fn reward_format(generated: &str, reference: &str) -> f32 {
    let g = generated.trim();
    let mut r = 0.0f32;
    if g.starts_with("SHOW ") { r += 0.2; }
    if g.contains(" CHAPTERS ") { r += 0.1; }
    if g.contains(" KEEP ") { r += 0.1; }
    if g.contains(" SAY ") { r += 0.1; }
    if field(g, "SHOW ") == field(reference, "SHOW ") && field(reference, "SHOW ").is_some() { r += 0.4; }
    if field(g, "CHAPTERS ") == field(reference, "CHAPTERS ") && field(reference, "CHAPTERS ").is_some() { r += 0.2; }
    if field(g, "KEEP ") == field(reference, "KEEP ") && field(reference, "KEEP ").is_some() { r += 0.2; }
    // SAY sentence exact (rest of string)
    fn say(t: &str) -> Option<&str> { t.split("SAY ").nth(1).map(|s| s.trim()) }
    if say(g).is_some() && say(g) == say(reference) { r += 0.2; }
    r - 0.002 * (g.chars().count() as f32).min(200.0) / 10.0
}
/// Number after a keyword token, e.g. `LEFT 88` in `STEP 123 LEFT 88`.
/// Strict on purpose: a stray number elsewhere does not count (anti-hacking).
pub fn number_after(text: &str, keys: &[&str]) -> Option<i64> {
    let toks: Vec<&str> = text.split_whitespace().collect();
    for w in toks.windows(2) {
        if keys.contains(&w[0]) {
            return w[1].trim_matches(',').parse::<i64>().ok();
        }
    }
    None
}
pub fn final_number(text: &str) -> Option<i64> { number_after(text, &["LEFT", "ANS"]) }
pub fn step_number(text: &str) -> Option<i64> { number_after(text, &["STEP", "MUL"]) }
/// Exact `STEP <int> LEFT <int>` shape (also accepts MUL/ANS keywords).
pub fn numeric_format_ok(text: &str) -> bool {
    let t: Vec<&str> = text.trim().split_whitespace().collect();
    t.len() == 4
        && (t[0] == "STEP" || t[0] == "MUL") && t[1].parse::<i64>().is_ok()
        && (t[2] == "LEFT" || t[2] == "ANS") && t[3].parse::<i64>().is_ok()
}
/// Correctness-dominated reward for computed-answer tasks, e.g.
/// prompt `PAY 240 BILLS 96 SAVE 57 =>`, reference `STEP 144 LEFT 87`.
/// Exact final answer = 1.0, exact intermediate = 0.1, format = 0.05,
/// tiny length penalty. Format-only gaming caps at ~0.04 vs ~1.14 correct,
/// so reward cannot be earned without actually computing the answer.
pub fn reward_numeric(generated: &str, reference: &str) -> f32 {
    let (gf, rf) = (final_number(generated), final_number(reference));
    if rf.is_none() { return reward_exact(generated, reference); }
    let mut r = 0.0f32;
    if gf.is_some() && gf == rf { r += 1.0; }
    let (gs, rs) = (step_number(generated), step_number(reference));
    if gs.is_some() && gs == rs { r += 0.1; }
    if numeric_format_ok(generated) { r += 0.05; }
    r - 0.0005 * (generated.trim().chars().count() as f32).min(80.0)
}
pub fn reward_exact(generated: &str, reference: &str) -> f32 {
    if generated.trim() == reference.trim() { 1.0 } else { 0.0 }
}
pub fn reward_contains(generated: &str, reference: &str) -> f32 {
    let words: Vec<&str> = reference.split_whitespace().collect();
    if words.is_empty() { return 0.0; }
    let hit = words.iter().filter(|w| generated.contains(**w)).count();
    hit as f32 / words.len() as f32
}
/// Tool-calling reward: 0.45 correct tool + 0.45 arg-pair F1 + 0.10 exact call.
/// Parses `CALL name(k=v,...)` or `<tool_call>name(k=v,...)</tool_call>`;
/// format alone earns at most the arg/tool parts it gets right.
pub fn reward_tool(generated: &str, reference: &str) -> f32 {
    fn parse(s: &str) -> Option<(String, Vec<String>)> {
        let s = s.trim().lines().next().unwrap_or("").trim();
        let rest = s
            .strip_prefix("CALL ")
            .or_else(|| s.strip_prefix("<tool_call>").map(|r| r.strip_suffix("</tool_call>").unwrap_or(r)))?;
        let open = rest.find('(')?;
        let close = rest.rfind(')')?;
        if close < open { return None; }
        let name = rest[..open].trim().to_string();
        let inner = &rest[open + 1..close];
        let args: Vec<String> = if inner.trim().is_empty() { Vec::new() }
            else { inner.split(',').map(|a| a.trim().to_string()).collect() };
        Some((name, args))
    }
    let (g, r) = match (parse(generated), parse(reference)) {
        (Some(g), Some(r)) => (g, r),
        _ => return 0.0,
    };
    let tool = if g.0 == r.0 { 0.45 } else { 0.0 };
    let arg_f1 = if g.1.is_empty() && r.1.is_empty() { 1.0 } else {
        let hit = g.1.iter().filter(|a| r.1.contains(a)).count() as f32;
        let prec = if g.1.is_empty() { 0.0 } else { hit / g.1.len() as f32 };
        let rec = if r.1.is_empty() { 0.0 } else { hit / r.1.len() as f32 };
        if prec + rec == 0.0 { 0.0 } else { 2.0 * prec * rec / (prec + rec) }
    };
    tool + 0.45 * arg_f1 + if generated.trim().lines().next().unwrap_or("").trim() == reference.trim() { 0.10 } else { 0.0 }
}
pub fn reward_fn(name: &str) -> fn(&str, &str) -> f32 {
    match name {
        "exact" => reward_exact,
        "contains" => reward_contains,
        "numeric" => reward_numeric,
        "tool" => reward_tool,
        _ => reward_format,
    }
}

struct Completion {
    seq: Vec<usize>,          // prompt + completion tokens (incl EOS if emitted)
    prompt_len: usize,
    old_logp: Vec<f32>,       // per generated token
    text: String,
    reward: f32,
    exact: bool, // final numeric answer matches reference (numeric tasks)
}

fn log_softmax_at(logits: &[f32], tok: usize) -> f32 {
    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = logits.iter().map(|&l| fast_exp_scalar(l - mx)).sum();
    logits[tok] - mx - sum.ln()
}

fn sample_one(
    model: &GPT, tok: &BpeTokenizer, prompt_tokens: &[usize],
    cfg: &RlConfig, ws: &mut Workspace, rng: &mut StdRng, greedy: bool,
) -> (Vec<usize>, Vec<f32>) {
    let mut kv = KvCache::new(&model.cfg);
    let mut seq = prompt_tokens.to_vec();
    let mut logps = Vec::new();
    let bs = model.cfg.block_size;
    let mut logits: Vec<f32> = Vec::new();
    for (p, &t) in prompt_tokens.iter().enumerate() {
        logits = model.decode_step(t, p, &mut kv, ws).to_vec();
    }
    for _ in 0..cfg.max_len {
        if seq.len() >= bs { break; }
        let next = if greedy || cfg.temperature <= 1e-6 {
            logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i).unwrap_or(0)
        } else {
            let inv_t = 1.0 / cfg.temperature;
            let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) * inv_t;
            let mut probs: Vec<f32> = logits.iter().map(|&l| fast_exp_scalar(l * inv_t - mx)).collect();
            let sum: f32 = probs.iter().sum();
            let mut rv: f32 = rng.gen::<f32>() * sum;
            let mut pick = probs.len() - 1;
            for (i, p) in probs.iter_mut().enumerate() { rv -= *p; if rv <= 0.0 { pick = i; break; } }
            pick
        };
        logps.push(log_softmax_at(&logits, next));
        seq.push(next);
        if next == tok.eos_id || next == tok.bos_id { break; }
        let pos = seq.len() - 1;
        logits = model.decode_step(next, pos, &mut kv, ws).to_vec();
    }
    (seq, logps)
}

pub struct EvalStats {
    pub reward: f32,
    pub len: f32,
    pub exact_acc: f32,   // final numeric answer exact (0 if task has none)
    pub format_rate: f32, // numeric_format_ok rate
    pub examples: Vec<String>,
}

fn eval_greedy(
    model: &GPT, tok: &BpeTokenizer, prompts: &[(String, String)],
    cfg: &RlConfig, ws: &mut Workspace, rng: &mut StdRng,
) -> EvalStats {
    let rf = reward_fn(&cfg.reward);
    let (mut tot_r, mut tot_len, mut n_exact, mut n_fmt) = (0.0f32, 0.0f32, 0usize, 0usize);
    let mut examples = Vec::new();
    for (prompt, reference) in prompts {
        let mut pt = vec![tok.bos_id];
        pt.extend(tok.encode_with_special_tokens(prompt));
        let (seq, _) = sample_one(model, tok, &pt, cfg, ws, rng, true);
        let text = tok.decode(&seq[pt.len()..]);
        tot_r += rf(&text, reference);
        tot_len += (seq.len() - pt.len()) as f32;
        if final_number(&text).is_some() && final_number(&text) == final_number(reference) { n_exact += 1; }
        if numeric_format_ok(&text) { n_fmt += 1; }
        if examples.len() < 5 {
            examples.push(format!("{} | ref:{} | gen:{}", prompt.trim(), reference, text.trim()));
        }
    }
    let n = prompts.len().max(1) as f32;
    EvalStats { reward: tot_r / n, len: tot_len / n, exact_acc: n_exact as f32 / n,
        format_rate: n_fmt as f32 / n, examples }
}

/// Sampled held-out eval (first 64 prompts x 4 samples, own RNG seeded from
/// cfg.seed so before/after are paired and training RNG is untouched).
fn eval_sampled(
    model: &GPT, tok: &BpeTokenizer, prompts: &[(String, String)],
    cfg: &RlConfig, ws: &mut Workspace,
) -> EvalStats {
    let rf = reward_fn(&cfg.reward);
    let mut rng = StdRng::seed_from_u64(cfg.seed ^ 0xE7A1_5EED);
    let (mut tot_r, mut tot_len, mut n_exact, mut n_fmt, mut n) = (0.0f32, 0.0f32, 0usize, 0usize, 0usize);
    for (prompt, reference) in prompts.iter().take(64) {
        let mut pt = vec![tok.bos_id];
        pt.extend(tok.encode_with_special_tokens(prompt));
        for _ in 0..4 {
            let (seq, _) = sample_one(model, tok, &pt, cfg, ws, &mut rng, false);
            let text = tok.decode(&seq[pt.len()..]);
            tot_r += rf(&text, reference);
            tot_len += (seq.len() - pt.len()) as f32;
            if final_number(&text).is_some() && final_number(&text) == final_number(reference) { n_exact += 1; }
            if numeric_format_ok(&text) { n_fmt += 1; }
            n += 1;
        }
    }
    let nf = n.max(1) as f32;
    EvalStats { reward: tot_r / nf, len: tot_len / nf, exact_acc: n_exact as f32 / nf,
        format_rate: n_fmt as f32 / nf, examples: Vec::new() }
}

fn print_eval(tag: &str, s: &EvalStats, sampled: &EvalStats, n_prompts: usize) {
    println!("RL eval {}: greedy_reward={:.4} exact_acc={:.4} format_rate={:.4} len={:.1} ({} held-out prompts)",
        tag, s.reward, s.exact_acc, s.format_rate, s.len, n_prompts);
    println!("RL eval {} sampled: reward={:.4} exact_acc={:.4} format_rate={:.4} len={:.1} (64 prompts x4)",
        tag, sampled.reward, sampled.exact_acc, sampled.format_rate, sampled.len);
    for e in &s.examples { println!("  ex[{}] {}", tag, e); }
}

fn parse_pairs(lines: &[String]) -> Vec<(String, String)> {
    // Split prompt/completion on " => "; generic fallback: first half prompt.
    // WARNING: if BPE merges across the "=>" boundary (e.g. token " => STEP"),
    // encode(prompt) at RL time differs from SFT tokenization and the policy
    // starts off-distribution (observed: format_rate 0). Keep vocab small
    // enough / separator merge-free so the boundary tokenizes identically.
    let mut pairs: Vec<(String, String)> = Vec::new();
    // Two-line records: `USER ...` line followed by `CALL ...` line.
    // Prompt keeps the trailing newline so RL encoding matches SFT exactly
    // (tokenizer trains per-line, so no BPE merge can cross the boundary).
    let mut i = 0;
    while i + 1 < lines.len() {
        if lines[i].starts_with("USER ") && lines[i + 1].starts_with("CALL ") {
            pairs.push((format!("{}\n", lines[i]), lines[i + 1].clone()));
            i += 2;
        } else { break; }
    }
    if !pairs.is_empty() { return pairs; }
    for line in lines {
        if let Some(idx) = line.find("=>") {
            pairs.push((line[..idx + 2].to_string(), line[idx + 2..].trim().to_string()));
        } else if line.len() > 8 {
            let mid = line.len() / 2;
            pairs.push((line[..mid].to_string(), line[mid..].trim().to_string()));
        }
    }
    pairs
}

/// `eval_lines`: separate held-out set (never sampled for training). If empty,
/// falls back to holding out the last `cfg.eval_prompts` lines of `lines`.
pub fn run_rl(
    model: &mut GPT, reference: &GPT, opt: &mut AdamW, tok: &BpeTokenizer,
    lines: &[String], eval_lines: &[String], cfg: &RlConfig,
) {
    let pairs = parse_pairs(lines);
    assert!(!pairs.is_empty(), "rl: no prompt/completion pairs in training file");
    let (train_pairs, eval_pairs): (&[(String, String)], Vec<(String, String)>) =
        if eval_lines.is_empty() {
            let n_eval = cfg.eval_prompts.min(pairs.len() / 4).max(1);
            let (tr, ev) = pairs.split_at(pairs.len() - n_eval);
            (tr, ev.to_vec())
        } else {
            (&pairs[..], parse_pairs(eval_lines))
        };
    assert!(!eval_pairs.is_empty(), "rl: no held-out eval pairs");
    let rf = reward_fn(&cfg.reward);
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let mut ws = Workspace::new(&model.cfg);
    let vocab = model.cfg.vocab_size;

    println!("RL GRPO-lite: steps={} prompts/step={} group={} epochs={} clip={} kl_beta={} temp={} reward={} lr={} seed={}",
        cfg.steps, cfg.prompts_per_step, cfg.group, cfg.epochs, cfg.clip_eps, cfg.kl_beta, cfg.temperature, cfg.reward, cfg.lr, cfg.seed);
    println!("RL adv_std={} (false = r-mean advantage)", cfg.adv_std);
    let before = eval_greedy(model, tok, &eval_pairs, cfg, &mut ws, &mut rng);
    let before_s = eval_sampled(model, tok, &eval_pairs, cfg, &mut ws);
    print_eval("before", &before, &before_s, eval_pairs.len());

    let t0 = Instant::now();
    for step in 0..cfg.steps {
        // --- sample groups ---
        let mut comps: Vec<Completion> = Vec::new();
        let mut advantages: Vec<f32> = Vec::new();
        let mut active_groups = 0usize; // groups with reward variance (nonzero advantage)
        for _ in 0..cfg.prompts_per_step {
            let (prompt, reference) = &train_pairs[rng.gen_range(0..train_pairs.len())];
            let mut pt = vec![tok.bos_id];
            pt.extend(tok.encode_with_special_tokens(prompt));
            let start = comps.len();
            for _ in 0..cfg.group {
                let (seq, logps) = sample_one(model, tok, &pt, cfg, &mut ws, &mut rng, false);
                let text = tok.decode(&seq[pt.len()..]);
                let reward = rf(&text, reference);
                let exact = final_number(&text).is_some()
                    && final_number(&text) == final_number(reference);
                comps.push(Completion { seq, prompt_len: pt.len(), old_logp: logps, text, reward, exact });
            }
            let group = &comps[start..];
            let mean = group.iter().map(|c| c.reward).sum::<f32>() / group.len() as f32;
            let var = group.iter().map(|c| (c.reward - mean).powi(2)).sum::<f32>() / group.len() as f32;
            if var.sqrt() > 1e-3 { active_groups += 1; }
            // Std-normalizing makes groups with no exact answer (variance only
            // from 0.1 STEP shaping / length) count as much as exact-answer
            // groups. adv_std=false keeps reward scale: exact >> shaping.
            let std = if cfg.adv_std { var.sqrt().max(1e-4) } else { 1.0 };
            for c in group { advantages.push((c.reward - mean) / std); }
        }
        let mean_reward = comps.iter().map(|c| c.reward).sum::<f32>() / comps.len() as f32;
        let mean_len = comps.iter().map(|c| c.old_logp.len()).sum::<usize>() as f32 / comps.len() as f32;
        let exact_rate = comps.iter().filter(|c| c.exact).count() as f32 / comps.len() as f32;

        // --- pack sequences ---
        let mut inputs: Vec<usize> = Vec::new();
        let mut targets: Vec<usize> = Vec::new();
        let mut offsets: Vec<usize> = vec![0];
        let mut weights: Vec<f32> = Vec::new();
        let mut old_logp: Vec<f32> = Vec::new();
        let norm = 1.0 / (cfg.prompts_per_step * cfg.group) as f32;
        for (ci, c) in comps.iter().enumerate() {
            let adv = advantages[ci];
            let gen_len = c.old_logp.len().max(1) as f32;
            for t in 0..c.seq.len() - 1 {
                inputs.push(c.seq[t]);
                targets.push(c.seq[t + 1]);
                if t + 1 >= c.prompt_len {
                    weights.push(adv * norm / gen_len);
                    old_logp.push(c.old_logp[t + 1 - c.prompt_len]);
                } else {
                    weights.push(0.0);
                    old_logp.push(0.0);
                }
            }
            offsets.push(inputs.len());
        }
        // --- reference probs + KL estimate ---
        let ref_probs: Option<Vec<f32>> = if cfg.kl_beta > 0.0 {
            reference.eval_loss_batch(&inputs, &targets, &offsets, &mut ws);
            let logits = ws.inf_logits[..inputs.len() * vocab].to_vec();
            let mut probs = vec![0.0f32; logits.len()];
            for t in 0..inputs.len() {
                let row = &logits[t * vocab..(t + 1) * vocab];
                let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for j in 0..vocab { let e = fast_exp_scalar(row[j] - mx); probs[t * vocab + j] = e; sum += e; }
                for j in 0..vocab { probs[t * vocab + j] /= sum; }
            }
            Some(probs)
        } else { None };
        // KL estimate (k1: logp_ref - logp_policy on sampled tokens, mean)
        let mut kl_est = 0.0f32; let mut kl_n = 0usize;
        if let Some(rp) = &ref_probs {
            for t in 0..inputs.len() {
                if weights[t] != 0.0 {
                    kl_est += rp[t * vocab + targets[t]].max(1e-12).ln() - old_logp[t];
                    kl_n += 1;
                }
            }
            if kl_n > 0 { kl_est /= kl_n as f32; }
        }
        let kl_coeff = cfg.kl_beta * norm; // per-token, averaged like weights (approx: /gen_len omitted, documented)
        let mut last_loss = 0.0f32;
        for _epoch in 0..cfg.epochs {
            model.zero_grad();
            let pg = PgLoss { weights: &weights, old_logp: &old_logp, clip_eps: cfg.clip_eps, kl_beta: kl_coeff, ref_probs: ref_probs.as_deref() };
            let sl = model.forward_backward_pg(&inputs, &targets, &offsets, &mut ws, 1.0, Some(&pg));
            last_loss = sl.total_loss;
            model.clip_grad(1.0);
            opt.step(model, Some(cfg.lr));
        }
        if (step + 1) % cfg.log_every == 0 || step == 0 {
            println!("rl step {:4}/{} | reward {:.4} | exact {:.3} | active {}/{} | len {:.1} | kl_est {:.4} | pg_loss {:.4} | {:.1}s",
                step + 1, cfg.steps, mean_reward, exact_rate, active_groups, cfg.prompts_per_step,
                mean_len, -kl_est, last_loss, t0.elapsed().as_secs_f64());
        }
        let _ = &comps[0].text;
    }
    let after = eval_greedy(model, tok, &eval_pairs, cfg, &mut ws, &mut rng);
    let after_s = eval_sampled(model, tok, &eval_pairs, cfg, &mut ws);
    print_eval("after", &after, &after_s, eval_pairs.len());
    println!("RL delta: greedy_reward {:+.4} ({:.4} -> {:.4}) | exact_acc {:+.4} ({:.4} -> {:.4}) | sampled_reward {:+.4} | len {:.1} -> {:.1}",
        after.reward - before.reward, before.reward, after.reward,
        after.exact_acc - before.exact_acc, before.exact_acc, after.exact_acc,
        after_s.reward - before_s.reward, before.len, after.len);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reward_orders_correct_above_wrong() {
        let reference = "SHOW now,upcoming CHAPTERS watch,keep KEEP coffee-eased SAY All good.";
        let good = reward_format(reference, reference);
        let bad = reward_format("SHOW pace-driver CHAPTERS spot KEEP x SAY Nope.", reference);
        let junk = reward_format("hello world", reference);
        assert!(good > bad && bad > junk, "{good} {bad} {junk}");
        assert_eq!(reward_exact(reference, reference), 1.0);
    }
    #[test]
    fn numeric_reward_requires_correct_answer() {
        let reference = "STEP 144 LEFT 87";
        let correct = reward_numeric(" STEP 144 LEFT 87", reference);
        let fmt_only = reward_numeric("STEP 100 LEFT 50", reference); // perfect format, wrong math
        let step_only = reward_numeric("STEP 144 LEFT 50", reference);
        let junk = reward_numeric("LEFT 87 LEFT 87 LEFT 87", reference);
        assert!(correct > 1.1, "{correct}");
        assert!(fmt_only < 0.05, "format-only must not pay: {fmt_only}");
        assert!(correct > step_only && step_only > fmt_only, "{correct} {step_only} {fmt_only}");
        assert!(junk < correct, "{junk} {correct}");
        assert_eq!(final_number("STEP 1 LEFT 42"), Some(42));
        assert_eq!(final_number("42"), None); // stray number does not count
    }
}
