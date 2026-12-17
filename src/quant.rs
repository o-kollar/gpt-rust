// ============================================================================
// ON-DEVICE QUANTIZED INFERENCE ENGINE (Q8_R AVX-512 VNNI vpdpbusd & Q4_0)
//
// Deployment-only standalone checkpoints (zero optimizer state!):
//   • "3.0-gpt-q8": per-row symmetric INT8 (i8 + f32 scale + precomputed i32 sum)
//     -> ~3.9x smaller than FP32 weights (~11.7x smaller than FP32 training ckpt!)
//     -> Uses AVX-512 VNNI vpdpbusd (64 INT8xINT8->INT32 MACs/cycle, 4 rows parallel)
//   • "3.0-gpt-q4": block-32 symmetric packed 4-bit (nibbles + f32 scale)
//     -> ~6.4x smaller than FP32 weights (~19x smaller than FP32 training ckpt!)
//
// Supports ALL v1.0 / v2.0 / v3.0 architectures:
//   GQA, RoPE, RMSNorm gamma, QK-Norm, tied weights, SwiGLU, ReLU²,
//   DeepSeek-V3 aux-free sigmoid MoE, logit soft-cap,
//   and pure dense (n_experts = 1).
// ============================================================================

use crate::kernels::*;
use crate::model::{build_rope_tables, fused_attn_enabled, fused_decode_attn_f32, legacy_decode_attn_f32, GPT, ModelConfig};
use serde::{Deserialize, Serialize};
use std::fs;

#[derive(Serialize, Deserialize, Clone)]
pub enum QMat {
    /// Row-major [rows, cols] symmetric INT8 for AVX-512 VNNI vpdpbusd
    Q8 {
        rows: usize,
        cols: usize,
        data: Vec<i8>,
        row_scales: Vec<f32>,
        row_sums: Vec<i32>,
    },
    /// Row-major [rows, cols] block-32 packed symmetric 4-bit (-8..7 stored as 0..15)
    Q4 {
        rows: usize,
        cols: usize,
        packed: Vec<u8>,
        scales: Vec<f32>,
    },
}

impl QMat {
    /// Quantize an FP32 matrix stored as [in_dim, out_dim] into [out_dim, in_dim]
    /// transposed layout so every output neuron is a contiguous SIMD dot product!
    pub fn from_fp32_colwise(w: &[f32], in_dim: usize, out_dim: usize, bits: u8) -> Self {
        let mut wt = vec![0.0f32; out_dim * in_dim];
        for i in 0..in_dim {
            for j in 0..out_dim {
                wt[j * in_dim + i] = w[i * out_dim + j];
            }
        }
        Self::from_fp32_rowwise(&wt, out_dim, in_dim, bits)
    }

    /// Quantize an FP32 matrix already stored as [rows, cols] row-major.
    pub fn from_fp32_rowwise(w: &[f32], rows: usize, cols: usize, bits: u8) -> Self {
        if bits == 4 {
            let n_blocks = (cols + 31) / 32;
            let row_bytes = (cols + 1) / 2;
            let mut packed = vec![0u8; rows * row_bytes];
            let mut scales = vec![0.0f32; rows * n_blocks];
            for r in 0..rows {
                let wr = &w[r * cols..(r + 1) * cols];
                let rp = &mut packed[r * row_bytes..(r + 1) * row_bytes];
                let rs = &mut scales[r * n_blocks..(r + 1) * n_blocks];
                for b in 0..n_blocks {
                    let j0 = b * 32;
                    let j1 = (j0 + 32).min(cols);
                    let mut amax = 0.0f32;
                    for j in j0..j1 {
                        let a = wr[j].abs();
                        if a > amax { amax = a; }
                    }
                    let sc = if amax < 1e-12 { 1.0 } else { amax / 7.0 };
                    let inv = if amax < 1e-12 { 0.0 } else { 7.0 / amax };
                    rs[b] = sc;
                    let mut j = j0;
                    while j + 1 < j1 {
                        let q0 = ((wr[j] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                        let q1 = ((wr[j + 1] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                        rp[j / 2] = (q0 & 0x0F) | (q1 << 4);
                        j += 2;
                    }
                    if j < j1 {
                        let q0 = ((wr[j] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                        rp[j / 2] = q0 & 0x0F;
                    }
                }
            }
            QMat::Q4 { rows, cols, packed, scales }
        } else {
            let mut data = vec![0i8; rows * cols];
            let mut row_scales = vec![0.0f32; rows];
            let mut row_sums = vec![0i32; rows];
            for r in 0..rows {
                let wr = &w[r * cols..(r + 1) * cols];
                let dr = &mut data[r * cols..(r + 1) * cols];
                let mut amax = 0.0f32;
                for &v in wr {
                    let a = v.abs();
                    if a > amax { amax = a; }
                }
                let sc = if amax < 1e-12 { 1.0 } else { amax / 127.0 };
                let inv = if amax < 1e-12 { 0.0 } else { 127.0 / amax };
                row_scales[r] = sc;
                let mut sum = 0i32;
                for j in 0..cols {
                    let q = (wr[j] * inv).round().clamp(-127.0, 127.0) as i8;
                    dr[j] = q;
                    sum += q as i32;
                }
                row_sums[r] = sum;
            }
            QMat::Q8 { rows, cols, data, row_scales, row_sums }
        }
    }

    #[inline]
    pub fn gemv(&self, x_f32: &[f32], x_u8: &[u8], x_scale: f32, out: &mut [f32], accumulate: bool, weight: f32) {
        match self {
            QMat::Q8 { rows, cols, data, row_scales, row_sums } => {
                gemv_q8(x_u8, x_scale, data, row_scales, row_sums, out, *rows, *cols, accumulate, weight);
            }
            QMat::Q4 { rows, cols, packed, scales } => {
                gemv_q4(x_f32, packed, scales, out, *rows, *cols, accumulate, weight);
            }
        }
    }
}

#[derive(Serialize, Deserialize, Clone)]
pub struct QLayer {
    pub ln1_gamma: Option<Vec<f32>>,
    pub wq: QMat,
    pub wk: QMat,
    pub wv: QMat,
    pub wo: QMat,
    pub q_norm_gamma: Option<Vec<f32>>,
    pub k_norm_gamma: Option<Vec<f32>>,
    pub ln2_gamma: Option<Vec<f32>>,
    pub canon1_w: Option<Vec<f32>>,
    pub canon2_w: Option<Vec<f32>>,
    pub attn_gate_w: Option<QMat>,
    pub attn_gate_b: Option<Vec<f32>>,
    pub moe_router: Option<QMat>,
    pub router_bias: Vec<f32>,
    pub fc1: Vec<QMat>,
    pub gate: Vec<QMat>,
    pub fc2: Vec<QMat>,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct QuantizedModel {
    pub version: String,
    pub bits: u8,
    pub cfg: ModelConfig,
    pub wte: QMat, // [vocab_size, d] row-major (also used directly for tied lm_head!)
    pub embed_norm_gamma: Option<Vec<f32>>,
    pub ln_f_gamma: Option<Vec<f32>>,
    pub lm_head: Option<QMat>,
    pub layers: Vec<QLayer>,
    #[serde(skip)]
    pub rope_cos: Vec<f32>,
    #[serde(skip)]
    pub rope_sin: Vec<f32>,
}

pub struct QWorkspace {
    x: Vec<f32>,
    canon_tmp: Vec<f32>,
    ln: Vec<f32>,
    xu8: Vec<u8>,
    rstd: [f32; 1],
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    q_rstd: Vec<f32>,
    k_rstd: Vec<f32>,
    attn: Vec<f32>,
    attn_raw: Vec<f32>,
    gate_log: Vec<f32>,
    gate_p: Vec<f32>,
    scores: Vec<f32>,
    exps: Vec<f32>,
    h1: Vec<f32>,
    gate: Vec<f32>,
    act: Vec<f32>,
    act_u8: Vec<u8>,
    rlog: Vec<f32>,
    rprob: Vec<f32>,
    logits: Vec<f32>,
}

impl QWorkspace {
    pub fn new(c: &ModelConfig) -> Self {
        let d = c.n_embd;
        let kv = c.kv_dim();
        let inner = c.inner_dim;
        let ns = c.n_sparse().max(1);
        let qk_max = d.max(kv).max(inner);
        Self {
            x: vec![0.0; d],
            canon_tmp: vec![0.0; d],
            ln: vec![0.0; d],
            xu8: vec![0u8; qk_max],
            rstd: [0.0; 1],
            q: vec![0.0; d],
            k: vec![0.0; kv],
            v: vec![0.0; kv],
            q_norm: vec![0.0; d],
            k_norm: vec![0.0; kv],
            q_rstd: vec![0.0; c.n_head],
            k_rstd: vec![0.0; c.n_kv_head],
            attn: vec![0.0; d],
            attn_raw: vec![0.0; d],
            gate_log: vec![0.0; d],
            gate_p: vec![0.0; d],
            scores: vec![0.0; c.block_size + 1],
            exps: vec![0.0; c.block_size + 1],
            h1: vec![0.0; inner],
            gate: vec![0.0; inner],
            act: vec![0.0; inner],
            act_u8: vec![0u8; inner],
            rlog: vec![0.0; ns],
            rprob: vec![0.0; ns],
            logits: vec![0.0; c.vocab_size],
        }
    }
}

pub struct QKvCache {
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub canon1_hist: Vec<Vec<f32>>,
    pub canon2_hist: Vec<Vec<f32>>,
    pub len: usize,
}

impl QKvCache {
    pub fn new(c: &ModelConfig) -> Self {
        let kv = c.kv_dim();
        let ck_sz = c.canon_k * c.n_embd;
        Self {
            k: (0..c.n_layer).map(|_| vec![0.0f32; c.block_size * kv]).collect(),
            v: (0..c.n_layer).map(|_| vec![0.0f32; c.block_size * kv]).collect(),
            canon1_hist: (0..c.n_layer).map(|_| vec![0.0f32; ck_sz]).collect(),
            canon2_hist: (0..c.n_layer).map(|_| vec![0.0f32; ck_sz]).collect(),
            len: 0,
        }
    }
    pub fn reset(&mut self) {
        self.len = 0;
        for h in &mut self.canon1_hist { h.fill(0.0); }
        for h in &mut self.canon2_hist { h.fill(0.0); }
    }
}

impl QuantizedModel {
    pub fn from_gpt(m: &GPT, bits: u8) -> Self {
        assert!(bits == 8 || bits == 4, "bits must be 8 or 4");
        let c = &m.cfg;
        let d = c.n_embd;
        let kv = c.kv_dim();
        let inner = c.inner_dim;
        let ns = c.n_sparse();
        let use_relu2 = c.is_relu2();

        let wte = QMat::from_fp32_rowwise(m.layout.wte.slice(&m.params), c.vocab_size, d, bits);
        let embed_norm_gamma = m.layout.embed_norm_gamma.map(|s| s.slice(&m.params).to_vec());
        let ln_f_gamma = m.layout.ln_f_gamma.map(|s| s.slice(&m.params).to_vec());
        let lm_head = m.layout.lm_head.map(|s| QMat::from_fp32_colwise(s.slice(&m.params), d, c.vocab_size, bits));

        let mut layers = Vec::with_capacity(c.n_layer);
        for (li, ll) in m.layout.layers.iter().enumerate() {
            let mut fc1 = Vec::with_capacity(c.n_experts);
            let mut gate = Vec::with_capacity(if use_relu2 { 0 } else { c.n_experts });
            let mut fc2 = Vec::with_capacity(c.n_experts);
            for e in 0..c.n_experts {
                fc1.push(QMat::from_fp32_colwise(ll.fc1[e].slice(&m.params), d, inner, bits));
                if !use_relu2 {
                    gate.push(QMat::from_fp32_colwise(ll.gate[e].slice(&m.params), d, inner, bits));
                }
                fc2.push(QMat::from_fp32_colwise(ll.fc2[e].slice(&m.params), inner, d, bits));
            }
            let gdim = if c.attn_gate == 1 { c.n_head } else { d };
            layers.push(QLayer {
                ln1_gamma: ll.ln1_gamma.map(|s| s.slice(&m.params).to_vec()),
                wq: QMat::from_fp32_colwise(ll.wq.slice(&m.params), d, d, bits),
                wk: QMat::from_fp32_colwise(ll.wk.slice(&m.params), d, kv, bits),
                wv: QMat::from_fp32_colwise(ll.wv.slice(&m.params), d, kv, bits),
                wo: QMat::from_fp32_colwise(ll.wo.slice(&m.params), d, d, bits),
                q_norm_gamma: ll.q_norm_gamma.map(|s| s.slice(&m.params).to_vec()),
                k_norm_gamma: ll.k_norm_gamma.map(|s| s.slice(&m.params).to_vec()),
                ln2_gamma: ll.ln2_gamma.map(|s| s.slice(&m.params).to_vec()),
                canon1_w: ll.canon1_w.map(|s| s.slice(&m.params).to_vec()),
                canon2_w: ll.canon2_w.map(|s| s.slice(&m.params).to_vec()),
                attn_gate_w: ll.attn_gate_w.map(|s| QMat::from_fp32_colwise(s.slice(&m.params), d, gdim, bits)),
                attn_gate_b: ll.attn_gate_b.map(|s| s.slice(&m.params).to_vec()),
                moe_router: ll.moe_router.map(|s| QMat::from_fp32_colwise(s.slice(&m.params), d, ns, bits)),
                router_bias: m.router_bias[li].clone(),
                fc1,
                gate,
                fc2,
            });
        }

        let mut qm = Self {
            version: match (bits == 4, c.rope_is_default()) {
                (true, true) => "4.1-gpt-q4".to_string(),
                (false, true) => "4.1-gpt-q8".to_string(),
                (true, false) => "4.2-gpt-q4".to_string(),
                (false, false) => "4.2-gpt-q8".to_string(),
            },
            bits,
            cfg: c.clone(),
            wte,
            embed_norm_gamma,
            ln_f_gamma,
            lm_head,
            layers,
            rope_cos: Vec::new(),
            rope_sin: Vec::new(),
        };
        qm.build_rope();
        qm
    }

    fn build_rope(&mut self) {
        let (cos, sin) = build_rope_tables(&self.cfg);
        self.rope_cos = cos;
        self.rope_sin = sin;
    }

    /// Override context length / RoPE scaling after load (see GPT::set_context).
    pub fn set_context(&mut self, block_size: usize, rope_scale: Option<f32>, rope_interp: Option<bool>) {
        if block_size > 0 { self.cfg.block_size = block_size; }
        if let Some(v) = rope_scale { self.cfg.rope_scale = v; }
        if let Some(v) = rope_interp { self.cfg.rope_interp = v; }
        self.cfg.validate();
        self.build_rope();
    }

    pub fn save(&self, fp: &str) {
        // Default RoPE: write exact 4.1 wire format (cfg without rope fields)
        // so older builds can read it; non-default RoPE writes 4.2.
        #[derive(Serialize)]
        struct LegacyCfgV41 {
            vocab_size: usize, n_embd: usize, n_head: usize, n_kv_head: usize, n_layer: usize,
            block_size: usize, n_experts: usize, top_k: usize, inner_dim: usize,
            use_rmsnorm_gamma: bool, use_qk_norm: bool, tie_weights: bool, router_grad: bool,
            aux_loss_weight: f32, z_loss_weight: f32, eps_norm: f32, mlp_act: String,
            moe_aux_free: bool, logit_cap: f32, canon_k: usize, attn_gate: u8,
            use_embed_norm: bool, mtp_weight: f32,
        }
        #[derive(Serialize)]
        struct LegacyQuantV41<'a> {
            version: &'a str, bits: u8, cfg: LegacyCfgV41, wte: &'a QMat,
            embed_norm_gamma: &'a Option<Vec<f32>>, ln_f_gamma: &'a Option<Vec<f32>>,
            lm_head: &'a Option<QMat>, layers: &'a Vec<QLayer>,
        }
        let bytes = if self.cfg.rope_is_default() {
            let c = &self.cfg;
            let lq = LegacyQuantV41 {
                version: &self.version, bits: self.bits,
                cfg: LegacyCfgV41 {
                    vocab_size: c.vocab_size, n_embd: c.n_embd, n_head: c.n_head, n_kv_head: c.n_kv_head,
                    n_layer: c.n_layer, block_size: c.block_size, n_experts: c.n_experts, top_k: c.top_k,
                    inner_dim: c.inner_dim, use_rmsnorm_gamma: c.use_rmsnorm_gamma, use_qk_norm: c.use_qk_norm,
                    tie_weights: c.tie_weights, router_grad: c.router_grad, aux_loss_weight: c.aux_loss_weight,
                    z_loss_weight: c.z_loss_weight, eps_norm: c.eps_norm, mlp_act: c.mlp_act.clone(),
                    moe_aux_free: c.moe_aux_free, logit_cap: c.logit_cap, canon_k: c.canon_k,
                    attn_gate: c.attn_gate, use_embed_norm: c.use_embed_norm, mtp_weight: c.mtp_weight,
                },
                wte: &self.wte, embed_norm_gamma: &self.embed_norm_gamma,
                ln_f_gamma: &self.ln_f_gamma, lm_head: &self.lm_head, layers: &self.layers,
            };
            bincode::serialize(&lq).unwrap()
        } else {
            bincode::serialize(self).unwrap()
        };
        fs::write(fp, &bytes).unwrap();
        println!(
            "Saved quantized model to {} ({}, {:.2} KB = {:.3} MB)",
            fp, self.version,
            bytes.len() as f64 / 1024.0,
            bytes.len() as f64 / 1_048_576.0
        );
    }

    pub fn try_load(fp: &str) -> Option<Self> {
        let bytes = fs::read(fp).ok()?;
        if let Ok(mut qm) = bincode::deserialize::<QuantizedModel>(&bytes) {
            if qm.version == "4.2-gpt-q8" || qm.version == "4.2-gpt-q4" {
                qm.build_rope();
                println!(
                    "Loaded quantized model {} ({}, {:.2} KB = {:.3} MB)",
                    fp, qm.version,
                    bytes.len() as f64 / 1024.0,
                    bytes.len() as f64 / 1_048_576.0
                );
                return Some(qm);
            }
        }

        // Legacy 4.1-gpt-q8/q4 (cfg before rope_scale/rope_interp): migrate.
        #[derive(Deserialize)]
        struct LegacyCfgV41 {
            vocab_size: usize, n_embd: usize, n_head: usize, n_kv_head: usize, n_layer: usize,
            block_size: usize, n_experts: usize, top_k: usize, inner_dim: usize,
            use_rmsnorm_gamma: bool, use_qk_norm: bool, tie_weights: bool, router_grad: bool,
            aux_loss_weight: f32, z_loss_weight: f32, eps_norm: f32, mlp_act: String,
            moe_aux_free: bool, logit_cap: f32, canon_k: usize, attn_gate: u8,
            use_embed_norm: bool, mtp_weight: f32,
        }
        #[derive(Deserialize)]
        struct LegacyQuantV41 {
            version: String, bits: u8, cfg: LegacyCfgV41, wte: QMat,
            embed_norm_gamma: Option<Vec<f32>>, ln_f_gamma: Option<Vec<f32>>,
            lm_head: Option<QMat>, layers: Vec<QLayer>,
        }
        if let Ok(lq) = bincode::deserialize::<LegacyQuantV41>(&bytes) {
            if lq.version == "4.1-gpt-q8" || lq.version == "4.1-gpt-q4" {
                let c = &lq.cfg;
                let cfg = ModelConfig {
                    vocab_size: c.vocab_size, n_embd: c.n_embd, n_head: c.n_head, n_kv_head: c.n_kv_head,
                    n_layer: c.n_layer, block_size: c.block_size, n_experts: c.n_experts, top_k: c.top_k,
                    inner_dim: c.inner_dim, use_rmsnorm_gamma: c.use_rmsnorm_gamma, use_qk_norm: c.use_qk_norm,
                    tie_weights: c.tie_weights, router_grad: c.router_grad, aux_loss_weight: c.aux_loss_weight,
                    z_loss_weight: c.z_loss_weight, eps_norm: c.eps_norm, mlp_act: c.mlp_act.clone(),
                    moe_aux_free: c.moe_aux_free, logit_cap: c.logit_cap, canon_k: c.canon_k,
                    attn_gate: c.attn_gate, use_embed_norm: c.use_embed_norm, mtp_weight: c.mtp_weight,
                    rope_scale: 1.0, rope_interp: false,
                };
                let mut qm = QuantizedModel {
                    version: lq.version, bits: lq.bits, cfg, wte: lq.wte,
                    embed_norm_gamma: lq.embed_norm_gamma, ln_f_gamma: lq.ln_f_gamma,
                    lm_head: lq.lm_head, layers: lq.layers, rope_cos: Vec::new(), rope_sin: Vec::new(),
                };
                qm.build_rope();
                println!("Loaded quantized model {} ({}, migrated, {:.2} KB = {:.3} MB)",
                    fp, qm.version, bytes.len() as f64 / 1024.0, bytes.len() as f64 / 1_048_576.0);
                return Some(qm);
            }
        }
        // Legacy 4.0-gpt-q8/q4 (pre-removal wire format): migrate if U-Net
        // skip / value+x0 residuals / sliding-window were off, else reject.
        #[derive(Deserialize)]
        #[allow(dead_code)] // legacy wire format
        struct LegacyCfgV4 {
            vocab_size: usize, n_embd: usize, n_head: usize, n_kv_head: usize, n_layer: usize,
            block_size: usize, n_experts: usize, top_k: usize, inner_dim: usize,
            use_rmsnorm_gamma: bool, use_qk_norm: bool, tie_weights: bool, router_grad: bool,
            aux_loss_weight: f32, z_loss_weight: f32, eps_norm: f32, mlp_act: String,
            use_value_residual: bool, use_x0_residual: bool, moe_aux_free: bool, logit_cap: f32,
            canon_k: usize, attn_gate: u8, use_unet_skip: bool, use_embed_norm: bool,
            attn_window: usize, global_every: usize, mtp_weight: f32,
        }
        #[derive(Deserialize)]
        #[allow(dead_code)] // legacy wire format
        struct LegacyQLayerV4 {
            ln1_gamma: Option<Vec<f32>>, wq: QMat, wk: QMat, wv: QMat, wo: QMat,
            q_norm_gamma: Option<Vec<f32>>, k_norm_gamma: Option<Vec<f32>>, ln2_gamma: Option<Vec<f32>>,
            v_res_logit: Option<f32>, x0_alpha: Option<f32>, unet_beta: Option<f32>,
            canon1_w: Option<Vec<f32>>, canon2_w: Option<Vec<f32>>,
            attn_gate_w: Option<QMat>, attn_gate_b: Option<Vec<f32>>,
            moe_router: Option<QMat>, router_bias: Vec<f32>,
            fc1: Vec<QMat>, gate: Vec<QMat>, fc2: Vec<QMat>,
        }
        #[derive(Deserialize)]
        #[allow(dead_code)] // legacy wire format
        struct LegacyQuantV4 {
            version: String, bits: u8, cfg: LegacyCfgV4, wte: QMat,
            embed_norm_gamma: Option<Vec<f32>>, ln_f_gamma: Option<Vec<f32>>,
            lm_head: Option<QMat>, layers: Vec<LegacyQLayerV4>,
        }
        if let Ok(lq) = bincode::deserialize::<LegacyQuantV4>(&bytes) {
            if lq.version == "4.0-gpt-q8" || lq.version == "4.0-gpt-q4" {
                let c = &lq.cfg;
                let mut on = Vec::new();
                if c.use_value_residual { on.push("valueResidual"); }
                if c.use_x0_residual { on.push("x0Residual"); }
                if c.use_unet_skip { on.push("unetSkip"); }
                if c.attn_window > 0 { on.push("attnWindow"); }
                if !on.is_empty() {
                    panic!(
                        "Quantized checkpoint {} uses removed feature(s) {} (U-Net skip, value/x0 residuals and sliding-window attention were removed). Re-quantize from a retrained model, or use an older gpt-rust build.",
                        fp, on.join(", ")
                    );
                }
                let cfg = ModelConfig {
                    vocab_size: c.vocab_size, n_embd: c.n_embd, n_head: c.n_head, n_kv_head: c.n_kv_head,
                    n_layer: c.n_layer, block_size: c.block_size, n_experts: c.n_experts, top_k: c.top_k,
                    inner_dim: c.inner_dim, use_rmsnorm_gamma: c.use_rmsnorm_gamma, use_qk_norm: c.use_qk_norm,
                    tie_weights: c.tie_weights, router_grad: c.router_grad, aux_loss_weight: c.aux_loss_weight,
                    z_loss_weight: c.z_loss_weight, eps_norm: c.eps_norm, mlp_act: c.mlp_act.clone(),
                    moe_aux_free: c.moe_aux_free, logit_cap: c.logit_cap,
                    canon_k: c.canon_k, attn_gate: c.attn_gate, use_embed_norm: c.use_embed_norm,
                    mtp_weight: c.mtp_weight, rope_scale: 1.0, rope_interp: false,
                };
                let layers = lq.layers.into_iter().map(|l| QLayer {
                    ln1_gamma: l.ln1_gamma, wq: l.wq, wk: l.wk, wv: l.wv, wo: l.wo,
                    q_norm_gamma: l.q_norm_gamma, k_norm_gamma: l.k_norm_gamma, ln2_gamma: l.ln2_gamma,
                    canon1_w: l.canon1_w, canon2_w: l.canon2_w,
                    attn_gate_w: l.attn_gate_w, attn_gate_b: l.attn_gate_b,
                    moe_router: l.moe_router, router_bias: l.router_bias,
                    fc1: l.fc1, gate: l.gate, fc2: l.fc2,
                }).collect();
                let mut qm = QuantizedModel {
                    version: lq.version, bits: lq.bits, cfg, wte: lq.wte,
                    embed_norm_gamma: lq.embed_norm_gamma, ln_f_gamma: lq.ln_f_gamma,
                    lm_head: lq.lm_head, layers, rope_cos: Vec::new(), rope_sin: Vec::new(),
                };
                qm.build_rope();
                println!(
                    "Loaded quantized model {} ({}, migrated, {:.2} KB = {:.3} MB)",
                    fp, qm.version, bytes.len() as f64 / 1024.0, bytes.len() as f64 / 1_048_576.0
                );
                return Some(qm);
            }
        }
        // Fallback: legacy 3.0-gpt-q8 / 3.0-gpt-q4 wire format
        #[derive(Deserialize)]
        #[allow(dead_code)] // legacy wire format
        struct LegacyCfgV3 {
            vocab_size: usize, n_embd: usize, n_head: usize, n_kv_head: usize, n_layer: usize,
            block_size: usize, n_experts: usize, top_k: usize, inner_dim: usize,
            use_rmsnorm_gamma: bool, use_qk_norm: bool, tie_weights: bool, router_grad: bool,
            aux_loss_weight: f32, z_loss_weight: f32, eps_norm: f32, mlp_act: String,
            use_value_residual: bool, use_x0_residual: bool, moe_aux_free: bool, logit_cap: f32,
        }
        #[derive(Deserialize)]
        #[allow(dead_code)] // legacy wire format
        struct LegacyQLayerV3 {
            ln1_gamma: Option<Vec<f32>>, wq: QMat, wk: QMat, wv: QMat, wo: QMat,
            q_norm_gamma: Option<Vec<f32>>, k_norm_gamma: Option<Vec<f32>>, ln2_gamma: Option<Vec<f32>>,
            v_res_logit: Option<f32>, x0_alpha: Option<f32>, moe_router: Option<QMat>,
            router_bias: Vec<f32>, fc1: Vec<QMat>, gate: Vec<QMat>, fc2: Vec<QMat>,
        }
        #[derive(Deserialize)]
        #[allow(dead_code)] // legacy wire format
        struct LegacyQuantV3 {
            version: String, bits: u8, cfg: LegacyCfgV3, wte: QMat,
            ln_f_gamma: Option<Vec<f32>>, lm_head: Option<QMat>, layers: Vec<LegacyQLayerV3>,
        }
        let lq: LegacyQuantV3 = bincode::deserialize(&bytes).ok()?;
        if lq.version != "3.0-gpt-q8" && lq.version != "3.0-gpt-q4" { return None; }
        if lq.cfg.use_value_residual || lq.cfg.use_x0_residual {
            panic!(
                "Quantized checkpoint {} uses removed feature(s) valueResidual/x0Residual. Re-quantize from a retrained model, or use an older gpt-rust build.",
                fp
            );
        }
        let c = lq.cfg;
        let cfg = ModelConfig {
            vocab_size: c.vocab_size, n_embd: c.n_embd, n_head: c.n_head, n_kv_head: c.n_kv_head,
            n_layer: c.n_layer, block_size: c.block_size, n_experts: c.n_experts, top_k: c.top_k,
            inner_dim: c.inner_dim, use_rmsnorm_gamma: c.use_rmsnorm_gamma, use_qk_norm: c.use_qk_norm,
            tie_weights: c.tie_weights, router_grad: c.router_grad, aux_loss_weight: c.aux_loss_weight,
            z_loss_weight: c.z_loss_weight, eps_norm: c.eps_norm, mlp_act: c.mlp_act,
            moe_aux_free: c.moe_aux_free, logit_cap: c.logit_cap,
            canon_k: 0, attn_gate: 0, use_embed_norm: false, mtp_weight: 0.0, rope_scale: 1.0, rope_interp: false,
        };
        let layers = lq.layers.into_iter().map(|l| QLayer {
            ln1_gamma: l.ln1_gamma, wq: l.wq, wk: l.wk, wv: l.wv, wo: l.wo,
            q_norm_gamma: l.q_norm_gamma, k_norm_gamma: l.k_norm_gamma, ln2_gamma: l.ln2_gamma,
            canon1_w: None, canon2_w: None, attn_gate_w: None, attn_gate_b: None,
            moe_router: l.moe_router, router_bias: l.router_bias, fc1: l.fc1, gate: l.gate, fc2: l.fc2,
        }).collect();
        let mut qm = QuantizedModel {
            version: lq.version, bits: lq.bits, cfg, wte: lq.wte, embed_norm_gamma: None,
            ln_f_gamma: lq.ln_f_gamma, lm_head: lq.lm_head, layers,
            rope_cos: Vec::new(), rope_sin: Vec::new(),
        };
        qm.build_rope();
        println!(
            "Loaded quantized model {} ({}, {:.2} KB = {:.3} MB)",
            fp, qm.version, bytes.len() as f64 / 1024.0, bytes.len() as f64 / 1_048_576.0
        );
        Some(qm)
    }

    #[inline]
    fn embed_row(&self, tok: usize, dst: &mut [f32]) {
        let d = dst.len();
        match &self.wte {
            QMat::Q8 { data, row_scales, .. } => {
                let sc = row_scales[tok];
                let row = &data[tok * d..(tok + 1) * d];
                for j in 0..d { dst[j] = row[j] as f32 * sc; }
            }
            QMat::Q4 { cols, packed, scales, .. } => {
                let n_blocks = (*cols + 31) / 32;
                let row_bytes = (*cols + 1) / 2;
                let rp = &packed[tok * row_bytes..(tok + 1) * row_bytes];
                let rs = &scales[tok * n_blocks..(tok + 1) * n_blocks];
                for j in 0..d {
                    let byte = rp[j / 2];
                    let q = if j & 1 == 0 { (byte & 0x0F) as i32 - 8 } else { (byte >> 4) as i32 - 8 };
                    dst[j] = q as f32 * rs[j / 32];
                }
            }
        }
    }

    pub fn decode_step<'a>(&self, tok: usize, pos: usize, kv_cache: &mut QKvCache, ws: &'a mut QWorkspace) -> &'a [f32] {
        let c = &self.cfg;
        let d = c.n_embd;
        let kv = c.kv_dim();
        let nh = c.n_head;
        let nkvh = c.n_kv_head;
        let hd = c.head_dim();
        let inner = c.inner_dim;
        let ns = c.n_sparse();
        let top_k = c.top_k;
        let v_size = c.vocab_size;
        let attn_scale = 1.0 / (hd as f32).sqrt();
        let use_relu2 = c.is_relu2();
        let canon_k = c.canon_k;
        let attn_gate_mode = c.attn_gate;
        let is_q8 = self.bits == 8;

        self.embed_row(tok, &mut ws.x[..d]);
        if c.use_embed_norm {
            rmsnorm_fwd(&ws.x[..d], self.embed_norm_gamma.as_deref(), &mut ws.ln[..d], &mut ws.rstd, 1, d, c.eps_norm);
            ws.x[..d].copy_from_slice(&ws.ln[..d]);
        }

        let half = hd / 2;
        let cos_t = &self.rope_cos[pos * half..(pos + 1) * half];
        let sin_t = &self.rope_sin[pos * half..(pos + 1) * half];
        let seq_len_now = pos + 1;

        for li in 0..c.n_layer {
            let l = &self.layers[li];
            rmsnorm_fwd(&ws.x[..d], l.ln1_gamma.as_deref(), &mut ws.ln[..d], &mut ws.rstd, 1, d, c.eps_norm);
            if let Some(cw1) = &l.canon1_w {
                canon_conv_step(&ws.ln[..d], cw1, &mut kv_cache.canon1_hist[li], &mut ws.canon_tmp[..d], d, canon_k);
                ws.ln[..d].copy_from_slice(&ws.canon_tmp[..d]);
            }
            let xs = if is_q8 { q8_quantize_vec(&ws.ln[..d], &mut ws.xu8[..d]) } else { 0.0 };
            l.wq.gemv(&ws.ln[..d], &ws.xu8[..d], xs, &mut ws.q[..d], false, 1.0);
            l.wk.gemv(&ws.ln[..d], &ws.xu8[..d], xs, &mut ws.k[..kv], false, 1.0);
            l.wv.gemv(&ws.ln[..d], &ws.xu8[..d], xs, &mut ws.v[..kv], false, 1.0);

            if c.use_qk_norm {
                rmsnorm_fwd(&ws.q[..d], l.q_norm_gamma.as_deref(), &mut ws.q_norm[..d], &mut ws.q_rstd, nh, hd, c.eps_norm);
                rmsnorm_fwd(&ws.k[..kv], l.k_norm_gamma.as_deref(), &mut ws.k_norm[..kv], &mut ws.k_rstd, nkvh, hd, c.eps_norm);
                ws.q[..d].copy_from_slice(&ws.q_norm[..d]);
                ws.k[..kv].copy_from_slice(&ws.k_norm[..kv]);
            }
            rope_single_vec_inplace(&mut ws.q[..d], nh, hd, cos_t, sin_t);
            rope_single_vec_inplace(&mut ws.k[..kv], nkvh, hd, cos_t, sin_t);

            kv_cache.k[li][pos * kv..(pos + 1) * kv].copy_from_slice(&ws.k[..kv]);
            kv_cache.v[li][pos * kv..(pos + 1) * kv].copy_from_slice(&ws.v[..kv]);

            let num_k = seq_len_now;
            if fused_attn_enabled() && c.group_size() <= 64 {
                fused_decode_attn_f32(&ws.q[..d], &kv_cache.k[li], &kv_cache.v[li], kv,
                                      nh, nkvh, hd, num_k, attn_scale, &mut ws.attn[..d]);
            } else {
                legacy_decode_attn_f32(&ws.q[..d], &kv_cache.k[li], &kv_cache.v[li], kv,
                                       nh, nkvh, hd, num_k, attn_scale,
                                       &mut ws.scores, &mut ws.exps, &mut ws.attn[..d]);
            }
            if let (Some(gw), Some(gb)) = (&l.attn_gate_w, &l.attn_gate_b) {
                let gdim = if attn_gate_mode == 1 { nh } else { d };
                gw.gemv(&ws.ln[..d], &ws.xu8[..d], xs, &mut ws.gate_log[..gdim], false, 1.0);
                ws.attn_raw[..d].copy_from_slice(&ws.attn[..d]);
                attn_gate_fwd(
                    &ws.attn_raw[..d], &ws.gate_log[..gdim], gb,
                    &mut ws.gate_p[..gdim], &mut ws.attn[..d],
                    1, d, nh, attn_gate_mode,
                );
            }
            let as_ = if is_q8 { q8_quantize_vec(&ws.attn[..d], &mut ws.xu8[..d]) } else { 0.0 };
            l.wo.gemv(&ws.attn[..d], &ws.xu8[..d], as_, &mut ws.x[..d], true, 1.0);

            // MLP / MoE
            rmsnorm_fwd(&ws.x[..d], l.ln2_gamma.as_deref(), &mut ws.ln[..d], &mut ws.rstd, 1, d, c.eps_norm);
            if let Some(cw2) = &l.canon2_w {
                canon_conv_step(&ws.ln[..d], cw2, &mut kv_cache.canon2_hist[li], &mut ws.canon_tmp[..d], d, canon_k);
                ws.ln[..d].copy_from_slice(&ws.canon_tmp[..d]);
            }
            let xs2 = if is_q8 { q8_quantize_vec(&ws.ln[..d], &mut ws.xu8[..d]) } else { 0.0 };
            l.fc1[0].gemv(&ws.ln[..d], &ws.xu8[..d], xs2, &mut ws.h1[..inner], false, 1.0);
            if use_relu2 {
                relu2_fwd(&ws.h1[..inner], &mut ws.act[..inner]);
            } else {
                l.gate[0].gemv(&ws.ln[..d], &ws.xu8[..d], xs2, &mut ws.gate[..inner], false, 1.0);
                swiglu_fwd(&ws.h1[..inner], &ws.gate[..inner], &mut ws.act[..inner]);
            }
            let acts = if is_q8 { q8_quantize_vec(&ws.act[..inner], &mut ws.act_u8[..inner]) } else { 0.0 };
            l.fc2[0].gemv(&ws.act[..inner], &ws.act_u8[..inner], acts, &mut ws.x[..d], true, 1.0);

            if top_k > 0 {
                if let Some(mr) = &l.moe_router {
                    mr.gemv(&ws.ln[..d], &ws.xu8[..d], xs2, &mut ws.rlog[..ns], false, 1.0);
                    if c.moe_aux_free {
                        for e in 0..ns { ws.rprob[e] = sigmoid_scalar(ws.rlog[e]); }
                    } else {
                        let mx = vec_max(&ws.rlog[..ns]);
                        let mut se = 0.0f32;
                        for e in 0..ns {
                            let ev = fast_exp_scalar(ws.rlog[e] - mx);
                            ws.rprob[e] = ev;
                            se += ev;
                        }
                        let inv_s = 1.0 / se;
                        for e in 0..ns { ws.rprob[e] *= inv_s; }
                    }
                    let mut sel_e = [0usize; 64];
                    let mut sel_w = [0.0f32; 64];
                    let mut s_sum = 0.0f32;
                    for a in 0..top_k {
                        let mut be = 0;
                        let mut bp = f32::NEG_INFINITY;
                        for e in 0..ns {
                            let sc = if c.moe_aux_free { ws.rprob[e] + l.router_bias[e] } else { ws.rprob[e] };
                            if !(0..a).any(|p| sel_e[p] == e) && sc > bp {
                                bp = sc;
                                be = e;
                            }
                        }
                        sel_e[a] = be;
                        sel_w[a] = ws.rprob[be];
                        s_sum += ws.rprob[be];
                    }
                    let inv_sel = 1.0 / (s_sum + 1e-8);
                    for a in 0..top_k {
                        let ei = sel_e[a] + 1;
                        let w = sel_w[a] * inv_sel;
                        l.fc1[ei].gemv(&ws.ln[..d], &ws.xu8[..d], xs2, &mut ws.h1[..inner], false, 1.0);
                        if use_relu2 {
                            relu2_fwd(&ws.h1[..inner], &mut ws.act[..inner]);
                        } else {
                            l.gate[ei].gemv(&ws.ln[..d], &ws.xu8[..d], xs2, &mut ws.gate[..inner], false, 1.0);
                            swiglu_fwd(&ws.h1[..inner], &ws.gate[..inner], &mut ws.act[..inner]);
                        }
                        let ae_s = if is_q8 { q8_quantize_vec(&ws.act[..inner], &mut ws.act_u8[..inner]) } else { 0.0 };
                        l.fc2[ei].gemv(&ws.act[..inner], &ws.act_u8[..inner], ae_s, &mut ws.x[..d], true, w);
                    }
                }
            }
        }
        kv_cache.len = seq_len_now;

        rmsnorm_fwd(&ws.x[..d], self.ln_f_gamma.as_deref(), &mut ws.ln[..d], &mut ws.rstd, 1, d, c.eps_norm);
        let fs = if is_q8 { q8_quantize_vec(&ws.ln[..d], &mut ws.xu8[..d]) } else { 0.0 };
        if let Some(lm) = &self.lm_head {
            lm.gemv(&ws.ln[..d], &ws.xu8[..d], fs, &mut ws.logits[..v_size], false, 1.0);
        } else {
            self.wte.gemv(&ws.ln[..d], &ws.xu8[..d], fs, &mut ws.logits[..v_size], false, 1.0);
        }
        if c.logit_cap > 0.0 {
            let cap = c.logit_cap;
            let inv_cap = 1.0 / cap;
            for v in &mut ws.logits[..v_size] { *v = cap * (*v * inv_cap).tanh(); }
        }
        &ws.logits[..v_size]
    }

    pub fn eval_loss_seq(&self, tokens: &[usize], targets: &[usize], kv_cache: &mut QKvCache, ws: &mut QWorkspace) -> f32 {
        kv_cache.reset();
        let mut loss = 0.0f32;
        for (pos, (&tok, &tgt)) in tokens.iter().zip(targets.iter()).enumerate() {
            let logits = self.decode_step(tok, pos, kv_cache, ws);
            let mx = vec_max(logits);
            let mut sum_e = 0.0f32;
            for &l in logits {
                sum_e += fast_exp_scalar(l - mx);
            }
            loss += (sum_e.ln() + mx) - logits[tgt];
        }
        loss
    }
}
