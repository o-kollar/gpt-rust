// ============================================================================
// ULTRA-OPTIMIZED DIRECT FUSED GPT + GQA + MoE + RoPE ENGINE
//
// Zero per-step heap allocations (reusable 64B-aligned Workspace)
// Contiguous 64B-aligned ParamStore (data, grad, m, v)
// Ragged packed-batch training (ZERO wasted padding FLOPs!)
// Exact analytic backward for every op INCLUDING MoE router + aux loss
// Forward-only KV-cache inference (O(T) instead of O(T^2))
// Architectural upgrades (each configurable & ablated):
//   • Exact MoE router gradients (softmax-renorm over top-k selected experts)
//   • Switch/DeepSeek load-balancing auxiliary loss + optional z-loss
//   • Learnable RMSNorm gamma (pre-attn, pre-moe, final)
//   • Optional QK-Norm (RMSNorm on Q & K heads before RoPE)
//   • Optional weight tying (lm_head = wte^T)
//   • Configurable SwiGLU hidden multiplier (4.0 vs 2.67, rounded to 16)
//   • Proper scaled initialization + GPT-2 residual scaling (1/sqrt(2*n_layer))
//   • Legacy v1.0-gpt checkpoint loader + v2.0-gpt checkpoint save/load
// ============================================================================

use crate::kernels::*;
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::fs;

// ============================================================================
// MODEL CONFIG & CHECKPOINT FORMAT
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub n_layer: usize,
    pub block_size: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub inner_dim: usize,
    pub use_rmsnorm_gamma: bool,
    pub use_qk_norm: bool,
    pub tie_weights: bool,
    pub router_grad: bool,
    pub aux_loss_weight: f32,
    pub z_loss_weight: f32,
    pub eps_norm: f32,
    #[serde(default = "default_mlp_act")]
    pub mlp_act: String,
    #[serde(default)]
    pub moe_aux_free: bool,
    #[serde(default)]
    pub logit_cap: f32,
    #[serde(default)]
    pub canon_k: usize,
    #[serde(default)]
    pub attn_gate: u8, // 0=none, 1=per-head, 2=full elementwise
    #[serde(default)]
    pub use_embed_norm: bool,
    #[serde(default)]
    pub mtp_weight: f32, // >0 enables 1-step training-only Multi-Token Prediction head
    /// RoPE context-extension factor s (1.0 = off). NTK-aware: theta base
    /// 10000 -> 10000 * s^(hd/(hd-2)); with rope_interp, positions are
    /// divided by s instead (position interpolation). Use one, not both.
    #[serde(default = "default_rope_scale")]
    pub rope_scale: f32,
    #[serde(default)]
    pub rope_interp: bool,
}

fn default_rope_scale() -> f32 { 1.0 }

fn default_mlp_act() -> String {
    "swiglu".to_string()
}

impl ModelConfig {
    pub fn head_dim(&self) -> usize {
        self.n_embd / self.n_head
    }
    pub fn kv_dim(&self) -> usize {
        self.n_kv_head * self.head_dim()
    }
    pub fn group_size(&self) -> usize {
        self.n_head / self.n_kv_head
    }
    pub fn is_dense(&self) -> bool {
        self.n_experts == 1 && self.top_k == 0
    }
    pub fn n_sparse(&self) -> usize {
        self.n_experts.saturating_sub(1)
    }
    pub fn is_relu2(&self) -> bool {
        self.mlp_act == "relu2"
    }
    #[inline]
    pub fn is_v4(&self) -> bool {
        self.canon_k > 0
            || self.attn_gate > 0
            || self.use_embed_norm
            || self.mtp_weight > 0.0
    }
    pub fn rope_is_default(&self) -> bool {
        self.rope_scale == 1.0 && !self.rope_interp
    }
    /// Effective RoPE theta base under NTK-aware scaling.
    pub fn rope_theta(&self) -> f32 {
        let hd = self.head_dim() as f32;
        if self.rope_scale == 1.0 || self.rope_interp || hd <= 2.0 {
            10000.0
        } else {
            10000.0 * self.rope_scale.powf(hd / (hd - 2.0))
        }
    }
    pub fn validate(&self) {
        assert!(self.rope_scale > 0.0, "rope_scale must be > 0");
        assert!(self.n_head > 0 && self.n_kv_head > 0);
        assert_eq!(
            self.n_embd % self.n_head,
            0,
            "n_embd ({}) must be divisible by n_head ({})",
            self.n_embd,
            self.n_head
        );
        assert_eq!(
            self.n_head % self.n_kv_head,
            0,
            "n_head ({}) must be divisible by n_kv_head ({})",
            self.n_head,
            self.n_kv_head
        );
        assert_eq!(
            self.head_dim() % 2,
            0,
            "head_dim ({}) must be even for RoPE",
            self.head_dim()
        );
        assert!(
            self.n_experts >= 1,
            "n_experts ({}) must be >= 1 (1 shared/dense + >=0 sparse)",
            self.n_experts
        );
        assert!(
            self.top_k <= self.n_sparse(),
            "top_k ({}) must be <= n_experts-1 ({})",
            self.top_k,
            self.n_sparse()
        );
    }
}

pub fn compute_inner_dim(n_embd: usize, mlp_mult: f32) -> usize {
    let raw = (n_embd as f32 * mlp_mult).round() as usize;
    // Round up to multiple of 16 for clean AVX-512 width when raw >= 16, else multiple of 8
    let align = if raw >= 16 { 16 } else { 8 };
    ((raw + align - 1) / align) * align
}

/// RoPE cos/sin tables [block_size][hd/2] honouring rope_scale/rope_interp.
pub fn build_rope_tables(c: &ModelConfig) -> (Vec<f32>, Vec<f32>) {
    let hd = c.head_dim();
    let half = hd / 2;
    let theta_base = c.rope_theta();
    let mut cos = vec![0.0f32; c.block_size * half];
    let mut sin = vec![0.0f32; c.block_size * half];
    for pos in 0..c.block_size {
        let eff_pos = if c.rope_interp { pos as f32 / c.rope_scale } else { pos as f32 };
        let off = pos * half;
        for i in 0..half {
            let theta = eff_pos / theta_base.powf(2.0 * i as f32 / hd as f32);
            cos[off + i] = theta.cos();
            sin[off + i] = theta.sin();
        }
    }
    (cos, sin)
}

#[derive(Serialize, Deserialize, Clone)]
pub struct CheckpointV4 {
    pub version: String,
    pub metadata: Option<String>,
    pub optimizer_step: usize,
    pub config: ModelConfig,
    pub param_data: Vec<f32>,
    pub param_m: Vec<f32>,
    pub param_v: Vec<f32>,
    pub router_bias: Vec<Vec<f32>>,
}


// Exact legacy v4.1-gpt wire format (ModelConfig before rope_scale/rope_interp).
// New saves with default RoPE stay 4.1; non-default RoPE saves as 4.2-gpt.
#[derive(Serialize, Deserialize, Clone)]
struct LegacyModelConfigV41 {
    vocab_size: usize, n_embd: usize, n_head: usize, n_kv_head: usize, n_layer: usize,
    block_size: usize, n_experts: usize, top_k: usize, inner_dim: usize,
    use_rmsnorm_gamma: bool, use_qk_norm: bool, tie_weights: bool, router_grad: bool,
    aux_loss_weight: f32, z_loss_weight: f32, eps_norm: f32, mlp_act: String,
    moe_aux_free: bool, logit_cap: f32, canon_k: usize, attn_gate: u8,
    use_embed_norm: bool, mtp_weight: f32,
}
impl From<&ModelConfig> for LegacyModelConfigV41 {
    fn from(c: &ModelConfig) -> Self {
        Self { vocab_size: c.vocab_size, n_embd: c.n_embd, n_head: c.n_head, n_kv_head: c.n_kv_head,
            n_layer: c.n_layer, block_size: c.block_size, n_experts: c.n_experts, top_k: c.top_k,
            inner_dim: c.inner_dim, use_rmsnorm_gamma: c.use_rmsnorm_gamma, use_qk_norm: c.use_qk_norm,
            tie_weights: c.tie_weights, router_grad: c.router_grad, aux_loss_weight: c.aux_loss_weight,
            z_loss_weight: c.z_loss_weight, eps_norm: c.eps_norm, mlp_act: c.mlp_act.clone(),
            moe_aux_free: c.moe_aux_free, logit_cap: c.logit_cap, canon_k: c.canon_k,
            attn_gate: c.attn_gate, use_embed_norm: c.use_embed_norm, mtp_weight: c.mtp_weight }
    }
}
impl From<&LegacyModelConfigV41> for ModelConfig {
    fn from(c: &LegacyModelConfigV41) -> Self {
        Self { vocab_size: c.vocab_size, n_embd: c.n_embd, n_head: c.n_head, n_kv_head: c.n_kv_head,
            n_layer: c.n_layer, block_size: c.block_size, n_experts: c.n_experts, top_k: c.top_k,
            inner_dim: c.inner_dim, use_rmsnorm_gamma: c.use_rmsnorm_gamma, use_qk_norm: c.use_qk_norm,
            tie_weights: c.tie_weights, router_grad: c.router_grad, aux_loss_weight: c.aux_loss_weight,
            z_loss_weight: c.z_loss_weight, eps_norm: c.eps_norm, mlp_act: c.mlp_act.clone(),
            moe_aux_free: c.moe_aux_free, logit_cap: c.logit_cap, canon_k: c.canon_k,
            attn_gate: c.attn_gate, use_embed_norm: c.use_embed_norm, mtp_weight: c.mtp_weight, rope_scale: 1.0, rope_interp: false }
    }
}
#[derive(Serialize, Deserialize, Clone)]
struct LegacyCheckpointV41 {
    version: String, metadata: Option<String>, optimizer_step: usize,
    config: LegacyModelConfigV41, param_data: Vec<f32>, param_m: Vec<f32>,
    param_v: Vec<f32>, router_bias: Vec<Vec<f32>>,
}

// Exact legacy v4.0-gpt wire format (bincode is positional!). Kept only so
// checkpoints saved before U-Net skip / value+x0 residuals / sliding-window
// attention were removed can be migrated (features off) or rejected clearly
// (features on). New checkpoints are written as 4.1-gpt.
#[derive(Serialize, Deserialize, Clone)]
#[allow(dead_code)] // legacy wire format: fields parsed for compat/rejection only
struct LegacyModelConfigV4 {
    vocab_size: usize,
    n_embd: usize,
    n_head: usize,
    n_kv_head: usize,
    n_layer: usize,
    block_size: usize,
    n_experts: usize,
    top_k: usize,
    inner_dim: usize,
    use_rmsnorm_gamma: bool,
    use_qk_norm: bool,
    tie_weights: bool,
    router_grad: bool,
    aux_loss_weight: f32,
    z_loss_weight: f32,
    eps_norm: f32,
    mlp_act: String,
    use_value_residual: bool,
    use_x0_residual: bool,
    moe_aux_free: bool,
    logit_cap: f32,
    canon_k: usize,
    attn_gate: u8,
    use_unet_skip: bool,
    use_embed_norm: bool,
    attn_window: usize,
    global_every: usize,
    mtp_weight: f32,
}

#[derive(Serialize, Deserialize, Clone)]
#[allow(dead_code)] // legacy wire format: fields parsed for compat/rejection only
struct LegacyCheckpointV4 {
    version: String,
    metadata: Option<String>,
    optimizer_step: usize,
    config: LegacyModelConfigV4,
    param_data: Vec<f32>,
    param_m: Vec<f32>,
    param_v: Vec<f32>,
    router_bias: Vec<Vec<f32>>,
}

fn reject_removed_features(fp: &str, value_residual: bool, x0_residual: bool, unet_skip: bool, attn_window: usize) {
    let mut on = Vec::new();
    if value_residual { on.push("valueResidual"); }
    if x0_residual { on.push("x0Residual"); }
    if unet_skip { on.push("unetSkip"); }
    if attn_window > 0 { on.push("attnWindow"); }
    if !on.is_empty() {
        panic!(
            "Checkpoint {} uses removed feature(s) {} (U-Net skip, value/x0 residuals and sliding-window attention were removed after ablation showed no benefit). Retrain, or load it with an older gpt-rust build.",
            fp,
            on.join(", ")
        );
    }
}

// Exact legacy v3.0-gpt wire format (bincode is positional!)
#[derive(Serialize, Deserialize, Clone)]
#[allow(dead_code)] // legacy wire format: fields parsed for compat/rejection only
struct LegacyModelConfigV3 {
    vocab_size: usize,
    n_embd: usize,
    n_head: usize,
    n_kv_head: usize,
    n_layer: usize,
    block_size: usize,
    n_experts: usize,
    top_k: usize,
    inner_dim: usize,
    use_rmsnorm_gamma: bool,
    use_qk_norm: bool,
    tie_weights: bool,
    router_grad: bool,
    aux_loss_weight: f32,
    z_loss_weight: f32,
    eps_norm: f32,
    mlp_act: String,
    use_value_residual: bool,
    use_x0_residual: bool,
    moe_aux_free: bool,
    logit_cap: f32,
}

#[derive(Serialize, Deserialize, Clone)]
#[allow(dead_code)] // legacy wire format: fields parsed for compat/rejection only
struct LegacyCheckpointV3 {
    version: String,
    metadata: Option<String>,
    optimizer_step: usize,
    config: LegacyModelConfigV3,
    param_data: Vec<f32>,
    param_m: Vec<f32>,
    param_v: Vec<f32>,
    router_bias: Vec<Vec<f32>>,
}

// Exact legacy v2.0-gpt wire format (bincode is positional!)
#[derive(Serialize, Deserialize, Clone)]
#[allow(dead_code)] // legacy wire format: fields parsed for compat/rejection only
struct LegacyModelConfigV2 {
    vocab_size: usize,
    n_embd: usize,
    n_head: usize,
    n_kv_head: usize,
    n_layer: usize,
    block_size: usize,
    n_experts: usize,
    top_k: usize,
    inner_dim: usize,
    use_rmsnorm_gamma: bool,
    use_qk_norm: bool,
    tie_weights: bool,
    router_grad: bool,
    aux_loss_weight: f32,
    z_loss_weight: f32,
    eps_norm: f32,
}

#[derive(Serialize, Deserialize, Clone)]
#[allow(dead_code)] // legacy wire format: fields parsed for compat/rejection only
struct LegacyCheckpointV2 {
    version: String,
    metadata: Option<String>,
    optimizer_step: usize,
    config: LegacyModelConfigV2,
    param_data: Vec<f32>,
    param_m: Vec<f32>,
    param_v: Vec<f32>,
}

// Legacy v1.0-gpt checkpoint format for backward compatibility
#[derive(Serialize, Deserialize, Clone)]
#[allow(dead_code)] // legacy wire format: fields parsed for compat/rejection only
struct LegacyCheckpointV1 {
    version: String,
    metadata: Option<String>,
    optimizer_step: usize,
    config: LegacyCheckpointConfigV1,
    param_data: Vec<f32>,
    param_m: Vec<f32>,
    param_v: Vec<f32>,
}

#[derive(Serialize, Deserialize, Clone)]
#[allow(dead_code)] // legacy wire format: fields parsed for compat/rejection only
struct LegacyCheckpointConfigV1 {
    vocab_size: usize,
    n_embd: usize,
    n_head: usize,
    n_kv_head: usize,
    n_layer: usize,
    block_size: usize,
    n_experts: usize,
    top_k: usize,
}

// ============================================================================
// CONTIGUOUS PARAMETER LAYOUT
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct Span {
    pub off: usize,
    pub len: usize,
}

impl Span {
    #[inline]
    pub fn slice<'a>(&self, buf: &'a [f32]) -> &'a [f32] {
        &buf[self.off..self.off + self.len]
    }
    #[inline]
    pub fn slice_mut<'a>(&self, buf: &'a mut [f32]) -> &'a mut [f32] {
        &mut buf[self.off..self.off + self.len]
    }
}

#[derive(Clone)]
pub struct LayerLayout {
    pub ln1_gamma: Option<Span>,
    pub wq: Span,
    pub wk: Span,
    pub wv: Span,
    pub wo: Span,
    pub q_norm_gamma: Option<Span>,
    pub k_norm_gamma: Option<Span>,
    pub ln2_gamma: Option<Span>,
    pub canon1_w: Option<Span>,
    pub canon2_w: Option<Span>,
    pub attn_gate_w: Option<Span>,
    pub attn_gate_b: Option<Span>,
    pub moe_router: Option<Span>,
    pub fc1: Vec<Span>,  // [n_experts]
    pub gate: Vec<Span>, // [n_experts] (empty if relu2)
    pub fc2: Vec<Span>,  // [n_experts]
}

#[derive(Clone)]
pub struct ParamLayout {
    pub wte: Span,
    pub embed_norm_gamma: Option<Span>,
    pub layers: Vec<LayerLayout>,
    pub ln_f_gamma: Option<Span>,
    pub lm_head: Option<Span>,
    pub mtp_proj: Option<Span>,
    pub total: usize,
    pub wd_spans: Vec<(usize, usize, bool)>,
    pub muon_mats: Vec<(usize, usize, usize)>,
}

impl ParamLayout {
    pub fn build(c: &ModelConfig) -> Self {
        let mut off = 0usize;
        let mut wd_spans = Vec::new();
        let mut muon_mats = Vec::new();
        let mut alloc = |len: usize, decay: bool| -> Span {
            // Pad to 16-float (64B) boundary for aligned AVX-512 loads on every matrix
            let aligned_off = (off + 15) & !15;
            if aligned_off > off {
                off = aligned_off;
            }
            let s = Span { off, len };
            wd_spans.push((off, len, decay));
            off += len;
            s
        };

        let d = c.n_embd;
        let kv = c.kv_dim();
        let hd = c.head_dim();
        let inner = c.inner_dim;
        let ns = c.n_sparse();

        let wte = alloc(c.vocab_size * d, false);
        let embed_norm_gamma = if c.use_embed_norm && c.use_rmsnorm_gamma { Some(alloc(d, false)) } else { None };
        let use_relu2 = c.is_relu2();
        let mut layers = Vec::with_capacity(c.n_layer);
        for _li in 0..c.n_layer {
            let ln1_gamma = if c.use_rmsnorm_gamma { Some(alloc(d, false)) } else { None };
            let wq = alloc(d * d, true); muon_mats.push((wq.off, d, d));
            let wk = alloc(d * kv, true); muon_mats.push((wk.off, d, kv));
            let wv = alloc(d * kv, true); muon_mats.push((wv.off, d, kv));
            let wo = alloc(d * d, true); muon_mats.push((wo.off, d, d));
            let q_norm_gamma = if c.use_qk_norm { Some(alloc(hd, false)) } else { None };
            let k_norm_gamma = if c.use_qk_norm { Some(alloc(hd, false)) } else { None };
            let ln2_gamma = if c.use_rmsnorm_gamma { Some(alloc(d, false)) } else { None };
            let canon1_w = if c.canon_k > 0 { Some(alloc(c.canon_k * d, false)) } else { None };
            let canon2_w = if c.canon_k > 0 { Some(alloc(c.canon_k * d, false)) } else { None };
            let (attn_gate_w, attn_gate_b) = match c.attn_gate {
                1 => {
                    let gw = alloc(d * c.n_head, true);
                    let gb = alloc(c.n_head, false);
                    (Some(gw), Some(gb))
                }
                2 => {
                    let gw = alloc(d * d, true); muon_mats.push((gw.off, d, d));
                    let gb = alloc(d, false);
                    (Some(gw), Some(gb))
                }
                _ => (None, None),
            };
            let moe_router = if ns > 0 { Some(alloc(d * ns, true)) } else { None };
            let mut fc1 = Vec::with_capacity(c.n_experts);
            let mut gate = Vec::with_capacity(if use_relu2 { 0 } else { c.n_experts });
            let mut fc2 = Vec::with_capacity(c.n_experts);
            for _ in 0..c.n_experts {
                let f1 = alloc(d * inner, true); muon_mats.push((f1.off, d, inner));
                fc1.push(f1);
                if !use_relu2 {
                    let g = alloc(d * inner, true); muon_mats.push((g.off, d, inner));
                    gate.push(g);
                }
                let f2 = alloc(inner * d, true); muon_mats.push((f2.off, inner, d));
                fc2.push(f2);
            }
            layers.push(LayerLayout {
                ln1_gamma, wq, wk, wv, wo, q_norm_gamma, k_norm_gamma, ln2_gamma,
                canon1_w, canon2_w, attn_gate_w, attn_gate_b,
                moe_router, fc1, gate, fc2,
            });
        }
        let ln_f_gamma = if c.use_rmsnorm_gamma { Some(alloc(d, false)) } else { None };
        let lm_head = if c.tie_weights { None } else { Some(alloc(d * c.vocab_size, true)) };
        let mtp_proj = if c.mtp_weight > 0.0 {
            let s = alloc(d * d, true);
            muon_mats.push((s.off, d, d));
            Some(s)
        } else { None };
        let total = (off + 15) & !15;
        ParamLayout {
            wte, embed_norm_gamma, layers, ln_f_gamma, lm_head, mtp_proj, total, wd_spans, muon_mats,
        }
    }

    pub fn active_param_count(&self) -> usize {
        self.wd_spans.iter().map(|s| s.1).sum()
    }
}

// ============================================================================
// PER-LAYER SAVED ACTIVATIONS (reused across every training step, zero alloc!)
// ============================================================================

struct LayerActs {
    x_in: AlignedBuf,         // [T, d]
    ln1_norm: AlignedBuf,     // [T, d] (only when canon_k > 0)
    ln1_out: AlignedBuf,      // [T, d]
    ln1_rstd: AlignedBuf,     // [T]
    q_raw: AlignedBuf,        // [T, d] (pre q_norm & pre rope)
    k_raw: AlignedBuf,        // [T, kv]
    q_normed: AlignedBuf,     // [T, d] (only used if use_qk_norm)
    k_normed: AlignedBuf,     // [T, kv]
    q_rstd: AlignedBuf,       // [T * n_head]
    k_rstd: AlignedBuf,       // [T * n_kv_head]
    q_rope: AlignedBuf,       // [T, d]
    k_rope: AlignedBuf,       // [T, kv]
    v: AlignedBuf,            // [T, kv]
    attn_probs: AlignedBuf,   // [n_head * sum_tri]
    attn_out_raw: AlignedBuf, // [T, d] (only when attn_gate > 0)
    attn_gate_log: AlignedBuf,// [T, nh or d]
    attn_gate_p: AlignedBuf,  // [T, nh or d]
    attn_out: AlignedBuf,     // [T, d]
    x_mid: AlignedBuf,        // [T, d] (after attn residual)
    ln2_norm: AlignedBuf,     // [T, d] (only when canon_k > 0)
    ln2_out: AlignedBuf,      // [T, d]
    ln2_rstd: AlignedBuf,     // [T]
    sh_h1: AlignedBuf,        // [T, inner]
    sh_gate: AlignedBuf,      // [T, inner]
    sh_act: AlignedBuf,       // [T, inner]
    // Router & Sparse MoE
    router_logits: AlignedBuf, // [T, n_sparse]
    router_probs: AlignedBuf,  // [T, n_sparse]
    expert_counts: Vec<usize>, // [n_sparse]
    expert_offsets: Vec<usize>,// [n_sparse + 1]
    // Packed by expert slot (length = T * top_k)
    slot_tok: Vec<usize>,
    slot_weight: AlignedBuf,
    slot_exp_idx: Vec<usize>,  // sparse expert index 0..n_sparse
    slot_pos_in_tok: Vec<usize>, // 0..top_k
    tok_sel_exp: Vec<usize>,   // [T * top_k]
    tok_sel_w: AlignedBuf,     // [T * top_k]
    tok_sel_slot: Vec<usize>,  // [T * top_k] maps (t, a) -> expert-grouped row index
    moe_x_gath: AlignedBuf,    // [slots, d]
    moe_h1: AlignedBuf,        // [slots, inner]
    moe_gate: AlignedBuf,      // [slots, inner]
    moe_act: AlignedBuf,       // [slots, inner]
    moe_y: AlignedBuf,         // [slots, d] (unweighted expert outputs for router grad)
}

impl LayerActs {
    fn new(n_sparse: usize) -> Self {
        Self {
            x_in: AlignedBuf::new(),
            ln1_norm: AlignedBuf::new(),
            ln1_out: AlignedBuf::new(),
            ln1_rstd: AlignedBuf::new(),
            q_raw: AlignedBuf::new(),
            k_raw: AlignedBuf::new(),
            q_normed: AlignedBuf::new(),
            k_normed: AlignedBuf::new(),
            q_rstd: AlignedBuf::new(),
            k_rstd: AlignedBuf::new(),
            q_rope: AlignedBuf::new(),
            k_rope: AlignedBuf::new(),
            v: AlignedBuf::new(),
            attn_probs: AlignedBuf::new(),
            attn_out_raw: AlignedBuf::new(),
            attn_gate_log: AlignedBuf::new(),
            attn_gate_p: AlignedBuf::new(),
            attn_out: AlignedBuf::new(),
            x_mid: AlignedBuf::new(),
            ln2_norm: AlignedBuf::new(),
            ln2_out: AlignedBuf::new(),
            ln2_rstd: AlignedBuf::new(),
            sh_h1: AlignedBuf::new(),
            sh_gate: AlignedBuf::new(),
            sh_act: AlignedBuf::new(),
            router_logits: AlignedBuf::new(),
            router_probs: AlignedBuf::new(),
            expert_counts: vec![0; n_sparse],
            expert_offsets: vec![0; n_sparse + 1],
            slot_tok: Vec::new(),
            slot_weight: AlignedBuf::new(),
            slot_exp_idx: Vec::new(),
            slot_pos_in_tok: Vec::new(),
            tok_sel_exp: Vec::new(),
            tok_sel_w: AlignedBuf::new(),
            tok_sel_slot: Vec::new(),
            moe_x_gath: AlignedBuf::new(),
            moe_h1: AlignedBuf::new(),
            moe_gate: AlignedBuf::new(),
            moe_act: AlignedBuf::new(),
            moe_y: AlignedBuf::new(),
        }
    }
}

pub struct Workspace {
    layers: Vec<LayerActs>,
    x_final: AlignedBuf,
    ln_f_out: AlignedBuf,
    ln_f_rstd: AlignedBuf,
    logits: AlignedBuf,
    // Backward scratch (reused across all layers!)
    d_x: AlignedBuf,
    d_res: AlignedBuf,
    d_ln: AlignedBuf,
    d_attn_out: AlignedBuf,
    d_q: AlignedBuf,
    d_k: AlignedBuf,
    d_v: AlignedBuf,
    emb_raw: AlignedBuf,
    emb_rstd: AlignedBuf,
    d_gate_logits: AlignedBuf,
    logit_cap_deriv: AlignedBuf,
    mtp_u: AlignedBuf,
    mtp_z: AlignedBuf,
    mtp_logits: AlignedBuf,
    mtp_cap_deriv: AlignedBuf,
    mtp_dz: AlignedBuf,
    mtp_du: AlignedBuf,
    mtp_src_idx: Vec<usize>,
    mtp_next_tok: Vec<usize>,
    mtp_tgt_tok: Vec<usize>,
    inf_canon_tmp: AlignedBuf,
    inf_gate_log: AlignedBuf,
    inf_gate_p: AlignedBuf,
    d_sh_act: AlignedBuf,
    d_sh_h1: AlignedBuf,
    d_sh_gate: AlignedBuf,
    d_moe_dout: AlignedBuf,
    d_moe_act: AlignedBuf,
    d_moe_h1: AlignedBuf,
    d_moe_gate: AlignedBuf,
    d_moe_xg: AlignedBuf,
    d_router_logits: AlignedBuf,
    d_weight: AlignedBuf,
    d_scores: Vec<f32>,
    d_weights_tmp: Vec<f32>,
    pos_ids: Vec<usize>,
    seg_tri_off: Vec<usize>,
    // Expert load-balance tracking stats
    pub expert_load_accum: Vec<Vec<usize>>, // [n_layer][n_sparse]
    pub expert_load_tokens: usize,
    // Forward-only eval/decode scratch
    inf_x: AlignedBuf,
    inf_ln: AlignedBuf,
    inf_rstd: AlignedBuf,
    inf_q: AlignedBuf,
    inf_k: AlignedBuf,
    inf_v: AlignedBuf,
    inf_attn: AlignedBuf,
    inf_proj: AlignedBuf,
    inf_h1: AlignedBuf,
    inf_gate: AlignedBuf,
    inf_act: AlignedBuf,
    inf_rlog: AlignedBuf,
    inf_rprob: AlignedBuf,
    pub inf_logits: AlignedBuf,
    inf_scores: Vec<f32>,
    inf_exps: Vec<f32>,
    inf_eout: AlignedBuf,
}

impl Workspace {
    pub fn new(c: &ModelConfig) -> Self {
        let ns = c.n_sparse();
        Self {
            layers: (0..c.n_layer).map(|_| LayerActs::new(ns)).collect(),
            x_final: AlignedBuf::new(),
            ln_f_out: AlignedBuf::new(),
            ln_f_rstd: AlignedBuf::new(),
            logits: AlignedBuf::new(),
            d_x: AlignedBuf::new(),
            d_res: AlignedBuf::new(),
            d_ln: AlignedBuf::new(),
            d_attn_out: AlignedBuf::new(),
            d_q: AlignedBuf::new(),
            d_k: AlignedBuf::new(),
            d_v: AlignedBuf::new(),
            emb_raw: AlignedBuf::new(),
            emb_rstd: AlignedBuf::new(),
            d_gate_logits: AlignedBuf::new(),
            logit_cap_deriv: AlignedBuf::new(),
            mtp_u: AlignedBuf::new(),
            mtp_z: AlignedBuf::new(),
            mtp_logits: AlignedBuf::new(),
            mtp_cap_deriv: AlignedBuf::new(),
            mtp_dz: AlignedBuf::new(),
            mtp_du: AlignedBuf::new(),
            mtp_src_idx: Vec::new(),
            mtp_next_tok: Vec::new(),
            mtp_tgt_tok: Vec::new(),
            inf_canon_tmp: AlignedBuf::new(),
            inf_gate_log: AlignedBuf::new(),
            inf_gate_p: AlignedBuf::new(),
            d_sh_act: AlignedBuf::new(),
            d_sh_h1: AlignedBuf::new(),
            d_sh_gate: AlignedBuf::new(),
            d_moe_dout: AlignedBuf::new(),
            d_moe_act: AlignedBuf::new(),
            d_moe_h1: AlignedBuf::new(),
            d_moe_gate: AlignedBuf::new(),
            d_moe_xg: AlignedBuf::new(),
            d_router_logits: AlignedBuf::new(),
            d_weight: AlignedBuf::new(),
            d_scores: Vec::new(),
            d_weights_tmp: Vec::new(),
            pos_ids: Vec::new(),
            seg_tri_off: Vec::new(),
            expert_load_accum: vec![vec![0; ns]; c.n_layer],
            expert_load_tokens: 0,
            inf_x: AlignedBuf::new(),
            inf_ln: AlignedBuf::new(),
            inf_rstd: AlignedBuf::new(),
            inf_q: AlignedBuf::new(),
            inf_k: AlignedBuf::new(),
            inf_v: AlignedBuf::new(),
            inf_attn: AlignedBuf::new(),
            inf_proj: AlignedBuf::new(),
            inf_h1: AlignedBuf::new(),
            inf_gate: AlignedBuf::new(),
            inf_act: AlignedBuf::new(),
            inf_rlog: AlignedBuf::new(),
            inf_rprob: AlignedBuf::new(),
            inf_logits: AlignedBuf::new(),
            inf_scores: Vec::new(),
            inf_exps: Vec::new(),
            inf_eout: AlignedBuf::new(),
        }
    }

    pub fn reset_expert_stats(&mut self) {
        for layer in &mut self.expert_load_accum {
            layer.fill(0);
        }
        self.expert_load_tokens = 0;
    }

    /// Returns min/max/cv of expert load distribution across sparse experts.
    pub fn expert_balance_cv(&self) -> f32 {
        if self.expert_load_tokens == 0 {
            return 0.0;
        }
        let mut cvs = Vec::with_capacity(self.expert_load_accum.len());
        for layer in &self.expert_load_accum {
            let sum: f32 = layer.iter().map(|&c| c as f32).sum();
            if sum == 0.0 {
                continue;
            }
            let mean = sum / layer.len() as f32;
            let var: f32 = layer.iter().map(|&c| {
                let d = c as f32 - mean;
                d * d
            }).sum::<f32>() / layer.len() as f32;
            cvs.push(var.sqrt() / mean.max(1e-8));
        }
        if cvs.is_empty() {
            0.0
        } else {
            cvs.iter().sum::<f32>() / cvs.len() as f32
        }
    }
}

// ============================================================================
// KV CACHE FOR O(T) AUTOREGRESSIVE INFERENCE
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvCacheKind { F32, Q8 }
impl KvCacheKind {
    pub fn parse(v: &str) -> Self {
        match v.to_lowercase().as_str() { "q8" | "int8" | "i8" => KvCacheKind::Q8, _ => KvCacheKind::F32 }
    }
    pub fn name(&self) -> &'static str { match self { KvCacheKind::F32 => "f32", KvCacheKind::Q8 => "q8" } }
}

/// Exact KV-cache bytes: f32 = 2(K,V)*L*block*kv_dim*4;
/// q8 = 2*L*block*kv_dim (i8) + 2*L*block*n_kv_head*4 (per-token/head scales).
pub fn kv_cache_bytes(c: &ModelConfig, kind: KvCacheKind) -> usize {
    match kind {
        KvCacheKind::F32 => 2 * c.n_layer * c.block_size * c.kv_dim() * 4,
        KvCacheKind::Q8 => 2 * c.n_layer * c.block_size * c.kv_dim()
            + 2 * c.n_layer * c.block_size * c.n_kv_head * 4,
    }
}

/// GQA-fused decode attention on/off: env GPT_FUSED_ATTN=0|false|off disables
/// (legacy per-Q-head loop, kept for A/B). Default on.
pub fn fused_attn_enabled() -> bool {
    match std::env::var("GPT_FUSED_ATTN") {
        Ok(v) => !matches!(v.to_lowercase().as_str(), "0" | "false" | "off" | "no"),
        Err(_) => true,
    }
}

pub struct KvCache {
    pub kind: KvCacheKind,
    // f32 storage [n_layer][block_size][kv_dim] (empty in q8 mode)
    pub k: AlignedBuf,
    pub v: AlignedBuf,
    // q8 storage [n_layer][block_size][kv_dim] i8 + scales [n_layer][block_size][n_kv_head]
    pub kq: Vec<i8>,
    pub vq: Vec<i8>,
    pub k_scale: Vec<f32>,
    pub v_scale: Vec<f32>,
    pub canon1_hist: Vec<Vec<f32>>,
    pub canon2_hist: Vec<Vec<f32>>,
    pub len: usize,
    pub block_size: usize,
    pub kv_dim: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    /// GQA-fused online-softmax decode attention (default on; see env/flag).
    pub fused: bool,
    /// Chunked-prefill chunk size in tokens (<=1 = decode-step prefill).
    pub prefill_chunk: usize,
}

impl KvCache {
    pub fn new(c: &ModelConfig) -> Self { Self::new_with(c, KvCacheKind::F32) }
    pub fn new_with(c: &ModelConfig, kind: KvCacheKind) -> Self {
        let sz = c.n_layer * c.block_size * c.kv_dim();
        let sc_sz = c.n_layer * c.block_size * c.n_kv_head;
        let ck_sz = c.canon_k * c.n_embd;
        Self {
            kind,
            k: if kind == KvCacheKind::F32 { AlignedBuf::zeros(sz) } else { AlignedBuf::new() },
            v: if kind == KvCacheKind::F32 { AlignedBuf::zeros(sz) } else { AlignedBuf::new() },
            kq: if kind == KvCacheKind::Q8 { vec![0i8; sz] } else { Vec::new() },
            vq: if kind == KvCacheKind::Q8 { vec![0i8; sz] } else { Vec::new() },
            k_scale: if kind == KvCacheKind::Q8 { vec![0.0f32; sc_sz] } else { Vec::new() },
            v_scale: if kind == KvCacheKind::Q8 { vec![0.0f32; sc_sz] } else { Vec::new() },
            canon1_hist: (0..c.n_layer).map(|_| vec![0.0f32; ck_sz]).collect(),
            canon2_hist: (0..c.n_layer).map(|_| vec![0.0f32; ck_sz]).collect(),
            len: 0,
            block_size: c.block_size,
            kv_dim: c.kv_dim(),
            n_kv_head: c.n_kv_head,
            head_dim: c.head_dim(),
            fused: fused_attn_enabled(),
            prefill_chunk: 256,
        }
    }
    /// Actual allocated KV bytes (excl. canon history, which is O(canon_k*d)).
    pub fn memory_bytes(&self) -> usize {
        (self.k.len() + self.v.len()) * 4 + self.kq.len() + self.vq.len()
            + (self.k_scale.len() + self.v_scale.len()) * 4
    }
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
        for h in &mut self.canon1_hist { h.fill(0.0); }
        for h in &mut self.canon2_hist { h.fill(0.0); }
    }
    /// Store one token's K/V (post-RoPE) for layer `li` at `pos`.
    pub fn write_token(&mut self, li: usize, pos: usize, k: &[f32], v: &[f32]) {
        let kv = self.kv_dim;
        match self.kind {
            KvCacheKind::F32 => {
                let off = (li * self.block_size + pos) * kv;
                self.k[off..off + kv].copy_from_slice(k);
                self.v[off..off + kv].copy_from_slice(v);
            }
            KvCacheKind::Q8 => {
                let hd = self.head_dim;
                let off = (li * self.block_size + pos) * kv;
                let soff = (li * self.block_size + pos) * self.n_kv_head;
                for h in 0..self.n_kv_head {
                    for (src, dst, sc) in [
                        (k, &mut self.kq, &mut self.k_scale),
                        (v, &mut self.vq, &mut self.v_scale),
                    ] {
                        let s = &src[h * hd..(h + 1) * hd];
                        let amax = s.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
                        let scale = if amax < 1e-12 { 1.0 } else { amax / 127.0 };
                        sc[soff + h] = scale;
                        let inv = 1.0 / scale;
                        let d = &mut dst[off + h * hd..off + (h + 1) * hd];
                        for j in 0..hd { d[j] = (s[j] * inv).round().clamp(-127.0, 127.0) as i8; }
                    }
                }
            }
        }
    }
    #[inline]
    fn layer_f32(&self, li: usize) -> (&[f32], &[f32]) {
        let stride = self.block_size * self.kv_dim;
        let off = li * stride;
        (&self.k[off..off + stride], &self.v[off..off + stride])
    }
    #[inline]
    fn layer_q8(&self, li: usize) -> (&[i8], &[i8], &[f32], &[f32]) {
        let stride = self.block_size * self.kv_dim;
        let off = li * stride;
        let sstride = self.block_size * self.n_kv_head;
        let soff = li * sstride;
        (&self.kq[off..off + stride], &self.vq[off..off + stride],
         &self.k_scale[soff..soff + sstride], &self.v_scale[soff..soff + sstride])
    }
}

// ============================================================================
// DECODE ATTENTION: GQA-fused online softmax vs legacy per-Q-head loop
//   Fused: per KV head, K/V rows are read once for the whole Q-head group;
//   context is tiled (64 tokens) with online softmax (running max/sum and
//   rescaled accumulators) — no scores/exps arrays sized by context.
//   Legacy: original loop (scores+exps arrays, shared KV re-read per Q head),
//   kept bit-identical for A/B via GPT_FUSED_ATTN=0 / --fusedAttn=false.
// ============================================================================

const ATTN_TILE: usize = 64;

#[allow(clippy::too_many_arguments)]
pub fn fused_decode_attn_f32(
    q: &[f32], kc: &[f32], vc: &[f32], kv_dim: usize,
    n_head: usize, n_kv_head: usize, hd: usize, num_k: usize,
    attn_scale: f32, out: &mut [f32],
) {
    let grp = n_head / n_kv_head;
    out[..n_head * hd].fill(0.0);
    let mut m = [f32::NEG_INFINITY; 64];
    let mut l = [0.0f32; 64];
    debug_assert!(grp <= 64);
    for kv_h in 0..n_kv_head {
        for g in 0..grp { m[g] = f32::NEG_INFINITY; l[g] = 0.0; }
        let kvh = kv_h * hd;
        let mut tile = 0;
        while tile < num_k {
            let tile_end = (tile + ATTN_TILE).min(num_k);
            for tk in tile..tile_end {
                let kt = &kc[tk * kv_dim + kvh..tk * kv_dim + kvh + hd];
                let vt = &vc[tk * kv_dim + kvh..tk * kv_dim + kvh + hd];
                for g in 0..grp {
                    let h = kv_h * grp + g;
                    let sc = vec_dot_hd(&q[h * hd..(h + 1) * hd], kt) * attn_scale;
                    if sc > m[g] {
                        let alpha = fast_exp_scalar(m[g] - sc);
                        vec_scale_hd(&mut out[h * hd..(h + 1) * hd], alpha);
                        l[g] *= alpha;
                        m[g] = sc;
                    }
                    let w = fast_exp_scalar(sc - m[g]);
                    l[g] += w;
                    vec_axpy_hd(&mut out[h * hd..(h + 1) * hd], w, vt);
                }
            }
            tile = tile_end;
        }
        for g in 0..grp {
            let h = kv_h * grp + g;
            vec_scale_hd(&mut out[h * hd..(h + 1) * hd], 1.0 / l[g]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn legacy_decode_attn_f32(
    q: &[f32], kc: &[f32], vc: &[f32], kv_dim: usize,
    n_head: usize, n_kv_head: usize, hd: usize, num_k: usize,
    attn_scale: f32, scores: &mut [f32], exps: &mut [f32], out: &mut [f32],
) {
    let grp = n_head / n_kv_head;
    out[..n_head * hd].fill(0.0);
    for h in 0..n_head {
        let kvh = (h / grp) * hd;
        let qt = &q[h * hd..(h + 1) * hd];
        let mut mx = f32::NEG_INFINITY;
        for tk in 0..num_k {
            let sc = vec_dot(qt, &kc[tk * kv_dim + kvh..tk * kv_dim + kvh + hd]) * attn_scale;
            scores[tk] = sc;
            if sc > mx { mx = sc; }
        }
        let mut sum_e = 0.0f32;
        for tk in 0..num_k {
            let e = fast_exp_scalar(scores[tk] - mx);
            exps[tk] = e;
            sum_e += e;
        }
        let inv_s = 1.0 / sum_e;
        let ao = &mut out[h * hd..(h + 1) * hd];
        for tk in 0..num_k {
            vec_axpy(ao, exps[tk] * inv_s, &vc[tk * kv_dim + kvh..tk * kv_dim + kvh + hd]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fused_decode_attn_q8(
    q: &[f32], kq: &[i8], vq: &[i8], k_scale: &[f32], v_scale: &[f32],
    kv_dim: usize, n_head: usize, n_kv_head: usize, hd: usize, num_k: usize,
    attn_scale: f32, out: &mut [f32],
) {
    let grp = n_head / n_kv_head;
    out[..n_head * hd].fill(0.0);
    let mut m = [f32::NEG_INFINITY; 64];
    let mut l = [0.0f32; 64];
    debug_assert!(grp <= 64);
    for kv_h in 0..n_kv_head {
        for g in 0..grp { m[g] = f32::NEG_INFINITY; l[g] = 0.0; }
        let kvh = kv_h * hd;
        let mut tile = 0;
        while tile < num_k {
            let tile_end = (tile + ATTN_TILE).min(num_k);
            for tk in tile..tile_end {
                let kt = &kq[tk * kv_dim + kvh..tk * kv_dim + kvh + hd];
                let vt = &vq[tk * kv_dim + kvh..tk * kv_dim + kvh + hd];
                let ks = k_scale[tk * n_kv_head + kv_h] * attn_scale;
                let vs = v_scale[tk * n_kv_head + kv_h];
                for g in 0..grp {
                    let h = kv_h * grp + g;
                    let sc = vec_dot_q8(&q[h * hd..(h + 1) * hd], kt) * ks;
                    if sc > m[g] {
                        let alpha = fast_exp_scalar(m[g] - sc);
                        vec_scale_hd(&mut out[h * hd..(h + 1) * hd], alpha);
                        l[g] *= alpha;
                        m[g] = sc;
                    }
                    let w = fast_exp_scalar(sc - m[g]);
                    l[g] += w;
                    vec_axpy_q8(&mut out[h * hd..(h + 1) * hd], w * vs, vt);
                }
            }
            tile = tile_end;
        }
        for g in 0..grp {
            let h = kv_h * grp + g;
            vec_scale_hd(&mut out[h * hd..(h + 1) * hd], 1.0 / l[g]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn legacy_decode_attn_q8(
    q: &[f32], kq: &[i8], vq: &[i8], k_scale: &[f32], v_scale: &[f32],
    kv_dim: usize, n_head: usize, n_kv_head: usize, hd: usize, num_k: usize,
    attn_scale: f32, scores: &mut [f32], exps: &mut [f32], out: &mut [f32],
) {
    let grp = n_head / n_kv_head;
    out[..n_head * hd].fill(0.0);
    for h in 0..n_head {
        let kv_h = h / grp;
        let kvh = kv_h * hd;
        let qt = &q[h * hd..(h + 1) * hd];
        let mut mx = f32::NEG_INFINITY;
        for tk in 0..num_k {
            let sc = vec_dot_q8(qt, &kq[tk * kv_dim + kvh..tk * kv_dim + kvh + hd])
                * k_scale[tk * n_kv_head + kv_h] * attn_scale;
            scores[tk] = sc;
            if sc > mx { mx = sc; }
        }
        let mut sum_e = 0.0f32;
        for tk in 0..num_k {
            let e = fast_exp_scalar(scores[tk] - mx);
            exps[tk] = e;
            sum_e += e;
        }
        let inv_s = 1.0 / sum_e;
        let ao = &mut out[h * hd..(h + 1) * hd];
        for tk in 0..num_k {
            vec_axpy_q8(ao, exps[tk] * inv_s * v_scale[tk * n_kv_head + kv_h],
                        &vq[tk * kv_dim + kvh..tk * kv_dim + kvh + hd]);
        }
    }
}

// ============================================================================
// STEP OUTPUT
// ============================================================================

#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
/// Policy-gradient (GRPO/PPO) loss spec for forward_backward_pg.
/// weights[t] = advantage coefficient for target token t, already normalised
/// by caller (e.g. advantage / completion_tokens). Tokens with weight 0 and
/// no KL contribute nothing (prompt masking).
pub struct PgLoss<'a> {
    pub weights: &'a [f32],
    pub old_logp: &'a [f32],       // behaviour-policy logp of target, per token
    pub clip_eps: f32,             // PPO clip, e.g. 0.2; <=0 disables clipping
    pub kl_beta: f32,              // KL coefficient, already normalised by caller
    pub ref_probs: Option<&'a [f32]>, // [t_tot, vocab] reference distribution
}
pub struct StepLoss {
    pub ce_loss: f32,
    pub aux_loss: f32,
    pub z_loss: f32,
    pub total_loss: f32,
}

// ============================================================================
// GPT MODEL
// ============================================================================

pub struct GPT {
    pub cfg: ModelConfig,
    pub layout: ParamLayout,
    pub params: AlignedBuf,
    pub grads: AlignedBuf,
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
    pub router_bias: Vec<Vec<f32>>,
}

impl GPT {
    pub fn new(cfg: ModelConfig, smart_init: bool, rng: &mut impl Rng) -> Self {
        cfg.validate();
        let layout = ParamLayout::build(&cfg);
        let mut params = AlignedBuf::zeros(layout.total);
        let grads = AlignedBuf::zeros(layout.total);

        let d = cfg.n_embd;
        let (rope_cos, rope_sin) = build_rope_tables(&cfg);

        // Initialization
        let (emb_std, proj_std, res_scale, router_std, lm_std) = if smart_init {
            // GPT-2 / Llama scaled initialization with depth-scaled residual projections
            let base = (1.0 / (d as f32).sqrt()).min(0.08);
            let res = 1.0 / (2.0 * cfg.n_layer as f32).sqrt();
            (0.02f32.max(base * 0.5).min(0.08), base, base * res, base * 0.5, 0.02f32.max(base * 0.5).min(0.08))
        } else {
            // Original hardcoded init
            (0.08, 0.08, 0.08, 0.04, 0.08)
        };

        fill_normal(layout.wte.slice_mut(&mut params), emb_std, rng);
        for l in &layout.layers {
            if let Some(s) = l.ln1_gamma {
                s.slice_mut(&mut params).fill(1.0);
            }
            fill_normal(l.wq.slice_mut(&mut params), proj_std, rng);
            fill_normal(l.wk.slice_mut(&mut params), proj_std, rng);
            fill_normal(l.wv.slice_mut(&mut params), proj_std, rng);
            fill_normal(l.wo.slice_mut(&mut params), res_scale, rng);
            if let Some(s) = l.q_norm_gamma {
                s.slice_mut(&mut params).fill(1.0);
            }
            if let Some(s) = l.k_norm_gamma {
                s.slice_mut(&mut params).fill(1.0);
            }
            if let Some(s) = l.ln2_gamma {
                s.slice_mut(&mut params).fill(1.0);
            }
            if let Some(s) = l.canon1_w {
                s.slice_mut(&mut params).fill(0.0);
            }
            if let Some(s) = l.canon2_w {
                s.slice_mut(&mut params).fill(0.0);
            }
            if let Some(s) = l.attn_gate_w {
                fill_normal(s.slice_mut(&mut params), proj_std, rng);
            }
            if let Some(s) = l.attn_gate_b {
                s.slice_mut(&mut params).fill(1.0); // sigmoid(1.0)=0.73 -> starts open
            }
            if let Some(mr) = l.moe_router {
                fill_normal(mr.slice_mut(&mut params), router_std, rng);
            }
            for e in 0..cfg.n_experts {
                fill_normal(l.fc1[e].slice_mut(&mut params), proj_std, rng);
                if !cfg.is_relu2() {
                    fill_normal(l.gate[e].slice_mut(&mut params), proj_std, rng);
                }
                let fc2_std = if smart_init {
                    (1.0 / (cfg.inner_dim as f32).sqrt()).min(0.08) / (2.0 * cfg.n_layer as f32).sqrt()
                } else {
                    0.08
                };
                fill_normal(l.fc2[e].slice_mut(&mut params), fc2_std, rng);
            }
        }
        if let Some(s) = layout.ln_f_gamma {
            s.slice_mut(&mut params).fill(1.0);
        }
        if let Some(s) = layout.embed_norm_gamma {
            s.slice_mut(&mut params).fill(1.0);
        }
        if let Some(s) = layout.lm_head {
            fill_normal(s.slice_mut(&mut params), lm_std, rng);
        }
        if let Some(s) = layout.mtp_proj {
            fill_normal(s.slice_mut(&mut params), proj_std, rng);
        }

        let ns = cfg.n_sparse();
        let router_bias = (0..cfg.n_layer).map(|_| vec![0.0f32; ns]).collect();
        Self {
            cfg, layout, params, grads, rope_cos, rope_sin, router_bias,
        }
    }

    pub fn total_params(&self) -> usize {
        self.layout.active_param_count()
    }

    /// Override context length and/or RoPE scaling after load (context
    /// extension of a short-context checkpoint). Rebuilds RoPE tables sized
    /// to the new block_size; KV caches must be created after this call.
    pub fn set_context(&mut self, block_size: usize, rope_scale: Option<f32>, rope_interp: Option<bool>) {
        if block_size > 0 { self.cfg.block_size = block_size; }
        if let Some(v) = rope_scale { self.cfg.rope_scale = v; }
        if let Some(v) = rope_interp { self.cfg.rope_interp = v; }
        self.cfg.validate();
        let (cos, sin) = build_rope_tables(&self.cfg);
        self.rope_cos = cos;
        self.rope_sin = sin;
    }

    #[inline]
    pub fn zero_grad(&mut self) {
        self.grads.zero_all();
    }

    pub fn clip_grad(&mut self, max_norm: f32) -> f32 {
        let mut sq = 0.0f32;
        for &(off, len, _) in &self.layout.wd_spans {
            sq += vec_sum_sq(&self.grads[off..off + len]);
        }
        let norm = sq.sqrt();
        if max_norm > 0.0 && norm > max_norm {
            let s = max_norm / norm;
            for &(off, len, _) in &self.layout.wd_spans {
                vec_scale_inplace(&mut self.grads[off..off + len], s);
            }
        }
        norm
    }

    // ------------------------------------------------------------------
    // RAGGED PACKED-BATCH FORWARD + BACKWARD (ZERO ALLOC, ZERO PADDING!)
    //   input_tokens: [total_tokens] concatenated doc inputs
    //   targets:      [total_tokens] concatenated doc targets
    //   seq_offsets:  [n_seqs + 1], seq_offsets[0] = 0, last = total_tokens
    // ------------------------------------------------------------------
    pub fn forward_backward(
        &mut self,
        input_tokens: &[usize],
        targets: &[usize],
        seq_offsets: &[usize],
        ws: &mut Workspace,
        grad_scale: f32,
    ) -> StepLoss {
        self.forward_backward_pg(input_tokens, targets, seq_offsets, ws, grad_scale, None)
    }
    pub fn forward_backward_pg(
        &mut self,
        input_tokens: &[usize],
        targets: &[usize],
        seq_offsets: &[usize],
        ws: &mut Workspace,
        grad_scale: f32,
        pg: Option<&PgLoss>,
    ) -> StepLoss {
        let t_tot = input_tokens.len();
        debug_assert_eq!(t_tot, targets.len());
        let n_seqs = seq_offsets.len() - 1;
        debug_assert_eq!(seq_offsets[n_seqs], t_tot);
        if t_tot == 0 {
            return StepLoss { ce_loss: 0.0, aux_loss: 0.0, z_loss: 0.0, total_loss: 0.0 };
        }

        let c = &self.cfg;
        let d = c.n_embd;
        let nh = c.n_head;
        let nkvh = c.n_kv_head;
        let hd = c.head_dim();
        let kv = c.kv_dim();
        let grp = c.group_size();
        let inner = c.inner_dim;
        let ns = c.n_sparse();
        let top_k = c.top_k;
        let slots = t_tot * top_k;
        let v_size = c.vocab_size;
        let attn_scale = 1.0 / (hd as f32).sqrt();

        // Prepare per-token local position ids + triangular attention offsets
        ws.pos_ids.resize(t_tot, 0);
        ws.seg_tri_off.resize(n_seqs + 1, 0);
        let mut max_seq_len = 0usize;
        let mut tri_sum = 0usize;
        for b in 0..n_seqs {
            let s0 = seq_offsets[b];
            let s1 = seq_offsets[b + 1];
            let slen = s1 - s0;
            debug_assert!(slen <= c.block_size);
            if slen > max_seq_len {
                max_seq_len = slen;
            }
            for p in 0..slen {
                ws.pos_ids[s0 + p] = p;
            }
            ws.seg_tri_off[b] = tri_sum;
            tri_sum += slen * (slen + 1) / 2;
        }
        ws.seg_tri_off[n_seqs] = tri_sum;
        let probs_total = nh * tri_sum;

        // Ensure scratch buffers
        ws.x_final.ensure_len(t_tot * d);
        ws.ln_f_out.ensure_len(t_tot * d);
        ws.ln_f_rstd.ensure_len(t_tot);
        ws.logits.ensure_len(t_tot * v_size);

        let wte = self.layout.wte.slice(&self.params);
        let mut aux_loss_sum = 0.0f32;
        let mut z_loss_sum = 0.0f32;

        // 1. Embedding lookup (+ optional Embed RMSNorm) into layers[0].x_in
        if c.use_embed_norm {
            ws.emb_raw.ensure_len(t_tot * d);
            ws.emb_rstd.ensure_len(t_tot);
        }
        if c.n_layer > 0 {
            ws.layers[0].x_in.ensure_len(t_tot * d);
            if c.use_embed_norm {
                for t in 0..t_tot {
                    let tok = input_tokens[t];
                    ws.emb_raw[t * d..(t + 1) * d].copy_from_slice(&wte[tok * d..(tok + 1) * d]);
                }
                let eg = self.layout.embed_norm_gamma.map(|s| s.slice(&self.params));
                rmsnorm_fwd(&ws.emb_raw[..t_tot * d], eg, &mut ws.layers[0].x_in[..t_tot * d], &mut ws.emb_rstd[..t_tot], t_tot, d, c.eps_norm);
            } else {
                for t in 0..t_tot {
                    let tok = input_tokens[t];
                    let src = &wte[tok * d..(tok + 1) * d];
                    ws.layers[0].x_in[t * d..(t + 1) * d].copy_from_slice(src);
                }
            }
        } else {
            for t in 0..t_tot {
                let tok = input_tokens[t];
                ws.x_final[t * d..(t + 1) * d].copy_from_slice(&wte[tok * d..(tok + 1) * d]);
            }
        }
        let use_relu2 = c.is_relu2();
        let canon_k = c.canon_k;
        let attn_gate_mode = c.attn_gate;

        // 2. Transformer layers forward
        for li in 0..c.n_layer {
            let ll = &self.layout.layers[li];
            let (la, next_x_slice) = if li + 1 < c.n_layer {
                let (left, right) = ws.layers.split_at_mut(li + 1);
                right[0].x_in.ensure_len(t_tot * d);
                (&mut left[li], &mut right[0].x_in[..t_tot * d])
            } else {
                (&mut ws.layers[li], &mut ws.x_final[..t_tot * d])
            };

            la.ln1_out.ensure_len(t_tot * d);
            la.ln1_rstd.ensure_len(t_tot);
            la.q_raw.ensure_len(t_tot * d);
            la.k_raw.ensure_len(t_tot * kv);
            la.q_rope.ensure_len(t_tot * d);
            la.k_rope.ensure_len(t_tot * kv);
            la.v.ensure_len(t_tot * kv);
            la.attn_probs.ensure_len(probs_total);
            la.attn_out.resize_zero(t_tot * d);
            la.x_mid.ensure_len(t_tot * d);
            la.ln2_out.ensure_len(t_tot * d);
            la.ln2_rstd.ensure_len(t_tot);
            la.sh_h1.ensure_len(t_tot * inner);
            la.sh_gate.ensure_len(t_tot * inner);
            la.sh_act.ensure_len(t_tot * inner);
            la.router_logits.ensure_len(t_tot * ns);
            la.router_probs.ensure_len(t_tot * ns);

            // --- Pre-Attn RMSNorm (+ optional Canon-A causal depthwise conv1d) ---
            let ln1_g = ll.ln1_gamma.map(|s| s.slice(&self.params));
            if let Some(cw1) = ll.canon1_w {
                la.ln1_norm.ensure_len(t_tot * d);
                rmsnorm_fwd(&la.x_in[..t_tot * d], ln1_g, &mut la.ln1_norm[..t_tot * d], &mut la.ln1_rstd[..t_tot], t_tot, d, c.eps_norm);
                canon_conv_fwd(&la.ln1_norm[..t_tot * d], cw1.slice(&self.params), &mut la.ln1_out[..t_tot * d], seq_offsets, d, canon_k);
            } else {
                rmsnorm_fwd(&la.x_in[..t_tot * d], ln1_g, &mut la.ln1_out[..t_tot * d], &mut la.ln1_rstd[..t_tot], t_tot, d, c.eps_norm);
            }

            // --- Q, K, V projections ---
            let ln1_o = &la.ln1_out[..t_tot * d];
            sgemm_nn(t_tot, d, d, 1.0, ln1_o, d, ll.wq.slice(&self.params), d, 0.0, &mut la.q_raw[..t_tot * d], d);
            sgemm_nn(t_tot, d, kv, 1.0, ln1_o, d, ll.wk.slice(&self.params), kv, 0.0, &mut la.k_raw[..t_tot * kv], kv);
            sgemm_nn(t_tot, d, kv, 1.0, ln1_o, d, ll.wv.slice(&self.params), kv, 0.0, &mut la.v[..t_tot * kv], kv);

            // --- Optional QK-Norm ---
            if c.use_qk_norm {
                la.q_normed.ensure_len(t_tot * d);
                la.k_normed.ensure_len(t_tot * kv);
                la.q_rstd.ensure_len(t_tot * nh);
                la.k_rstd.ensure_len(t_tot * nkvh);
                let qg = ll.q_norm_gamma.map(|s| s.slice(&self.params));
                let kg = ll.k_norm_gamma.map(|s| s.slice(&self.params));
                rmsnorm_fwd(&la.q_raw[..t_tot * d], qg, &mut la.q_normed[..t_tot * d], &mut la.q_rstd[..t_tot * nh], t_tot * nh, hd, c.eps_norm);
                rmsnorm_fwd(&la.k_raw[..t_tot * kv], kg, &mut la.k_normed[..t_tot * kv], &mut la.k_rstd[..t_tot * nkvh], t_tot * nkvh, hd, c.eps_norm);
                la.q_rope[..t_tot * d].copy_from_slice(&la.q_normed[..t_tot * d]);
                la.k_rope[..t_tot * kv].copy_from_slice(&la.k_normed[..t_tot * kv]);
            } else {
                la.q_rope[..t_tot * d].copy_from_slice(&la.q_raw[..t_tot * d]);
                la.k_rope[..t_tot * kv].copy_from_slice(&la.k_raw[..t_tot * kv]);
            }

            // --- In-place RoPE on Q and K ---
            rope_inplace_fwd(&mut la.q_rope[..t_tot * d], t_tot, nh, hd, &ws.pos_ids, &self.rope_cos, &self.rope_sin);
            rope_inplace_fwd(&mut la.k_rope[..t_tot * kv], t_tot, nkvh, hd, &ws.pos_ids, &self.rope_cos, &self.rope_sin);

            // --- Fused GQA Causal Self-Attention (per segment, zero alloc) ---
            let q_r = &la.q_rope[..t_tot * d];
            let k_r = &la.k_rope[..t_tot * kv];
            let v_r = &la.v[..t_tot * kv];
            let probs = &mut la.attn_probs[..probs_total];
            let ao = &mut la.attn_out[..t_tot * d];
            if ws.d_scores.len() < 2 * max_seq_len {
                ws.d_scores.resize(2 * max_seq_len, 0.0);
            }
            let scores = &mut ws.d_scores[..2 * max_seq_len];

            for b in 0..n_seqs {
                let s0 = seq_offsets[b];
                let slen = seq_offsets[b + 1] - s0;
                let tri_base = ws.seg_tri_off[b];
                let mut h = 0;
                while h < nh {
                    let kv_h = h / grp;
                    // GQA group-2 fused path (hd=16 AVX-512); falls back per-head
                    if grp == 2 && hd == 16 && h + 1 < nh
                        && attn_gqa2_fwd(q_r, k_r, v_r, probs, ao, scores,
                            s0, slen, d, kv, h * hd, kv_h * hd,
                            h * tri_sum + tri_base, (h + 1) * tri_sum + tri_base, attn_scale)
                    {
                        h += 2;
                        continue;
                    }
                    attn_seq_head_fwd(
                        q_r, k_r, v_r, probs, ao, scores,
                        s0, slen, d, kv, h * hd, kv_h * hd, hd,
                        h * tri_sum + tri_base, attn_scale,
                    );
                    h += 1;
                }
            }

            // --- Optional SDPA Gated Attention (NeurIPS 2025 / Qwen3.5) ---
            if let (Some(gw), Some(gb)) = (ll.attn_gate_w, ll.attn_gate_b) {
                let gdim = if attn_gate_mode == 1 { nh } else { d };
                la.attn_out_raw.ensure_len(t_tot * d);
                la.attn_out_raw[..t_tot * d].copy_from_slice(&la.attn_out[..t_tot * d]);
                la.attn_gate_log.ensure_len(t_tot * gdim);
                la.attn_gate_p.ensure_len(t_tot * gdim);
                sgemm_nn(t_tot, d, gdim, 1.0, &la.ln1_out[..t_tot * d], d, gw.slice(&self.params), gdim, 0.0, &mut la.attn_gate_log[..t_tot * gdim], gdim);
                attn_gate_fwd(
                    &la.attn_out_raw[..t_tot * d],
                    &la.attn_gate_log[..t_tot * gdim],
                    gb.slice(&self.params),
                    &mut la.attn_gate_p[..t_tot * gdim],
                    &mut la.attn_out[..t_tot * d],
                    t_tot, d, nh, attn_gate_mode,
                );
            }

            // --- Output projection + residual: x_mid = x_in + attn_out @ Wo ---
            la.x_mid[..t_tot * d].copy_from_slice(&la.x_in[..t_tot * d]);
            sgemm_nn(t_tot, d, d, 1.0, &la.attn_out[..t_tot * d], d, ll.wo.slice(&self.params), d, 1.0, &mut la.x_mid[..t_tot * d], d);

            // --- Pre-MoE RMSNorm (+ optional Canon-C causal depthwise conv1d) ---
            let ln2_g = ll.ln2_gamma.map(|s| s.slice(&self.params));
            if let Some(cw2) = ll.canon2_w {
                la.ln2_norm.ensure_len(t_tot * d);
                rmsnorm_fwd(&la.x_mid[..t_tot * d], ln2_g, &mut la.ln2_norm[..t_tot * d], &mut la.ln2_rstd[..t_tot], t_tot, d, c.eps_norm);
                canon_conv_fwd(&la.ln2_norm[..t_tot * d], cw2.slice(&self.params), &mut la.ln2_out[..t_tot * d], seq_offsets, d, canon_k);
            } else {
                rmsnorm_fwd(&la.x_mid[..t_tot * d], ln2_g, &mut la.ln2_out[..t_tot * d], &mut la.ln2_rstd[..t_tot], t_tot, d, c.eps_norm);
            }
            let ln2_o = &la.ln2_out[..t_tot * d];

            // --- Shared/Dense Expert 0 (ReLU² or SwiGLU, full batch) ---
            sgemm_nn(t_tot, d, inner, 1.0, ln2_o, d, ll.fc1[0].slice(&self.params), inner, 0.0, &mut la.sh_h1[..t_tot * inner], inner);
            if use_relu2 {
                relu2_fwd(&la.sh_h1[..t_tot * inner], &mut la.sh_act[..t_tot * inner]);
            } else {
                sgemm_nn(t_tot, d, inner, 1.0, ln2_o, d, ll.gate[0].slice(&self.params), inner, 0.0, &mut la.sh_gate[..t_tot * inner], inner);
                swiglu_fwd(&la.sh_h1[..t_tot * inner], &la.sh_gate[..t_tot * inner], &mut la.sh_act[..t_tot * inner]);
            }
            next_x_slice.copy_from_slice(&la.x_mid[..t_tot * d]);
            sgemm_nn(t_tot, inner, d, 1.0, &la.sh_act[..t_tot * inner], inner, ll.fc2[0].slice(&self.params), d, 1.0, next_x_slice, d);

            // --- Sparse MoE Router + Batched Expert Execution ---
            if top_k > 0 {
                let mr = ll.moe_router.expect("moe_router missing");
                sgemm_nn(t_tot, d, ns, 1.0, ln2_o, d, mr.slice(&self.params), ns, 0.0, &mut la.router_logits[..t_tot * ns], ns);

                la.expert_counts.fill(0);
                la.tok_sel_exp.resize(slots, 0);
                la.tok_sel_w.ensure_len(slots);
                la.tok_sel_slot.resize(slots, 0);

                let rbias = &self.router_bias[li];
                for t in 0..t_tot {
                    let loff = t * ns;
                    let rl = &la.router_logits[loff..loff + ns];
                    let rp = &mut la.router_probs[loff..loff + ns];
                    if c.moe_aux_free {
                        for e in 0..ns { rp[e] = sigmoid_scalar(rl[e]); }
                        if c.z_loss_weight > 0.0 {
                            let max_l = vec_max(rl);
                            let mut se = 0.0f32;
                            for e in 0..ns { se += fast_exp_scalar(rl[e] - max_l); }
                            let lse = se.ln() + max_l;
                            z_loss_sum += lse * lse;
                        }
                    } else {
                        let max_l = vec_max(rl);
                        let mut sum_e = 0.0f32;
                        for e in 0..ns {
                            let ev = fast_exp_scalar(rl[e] - max_l);
                            rp[e] = ev;
                            sum_e += ev;
                        }
                        let inv_s = 1.0 / sum_e;
                        for e in 0..ns { rp[e] *= inv_s; }
                        if c.z_loss_weight > 0.0 {
                            let lse = sum_e.ln() + max_l;
                            z_loss_sum += lse * lse;
                        }
                    }

                    let mut sel_sum = 0.0f32;
                    for a in 0..top_k {
                        let mut best_e = 0usize;
                        let mut best_sc = f32::NEG_INFINITY;
                        for e in 0..ns {
                            let mut used = false;
                            for prev in 0..a {
                                if la.tok_sel_exp[t * top_k + prev] == e {
                                    used = true;
                                    break;
                                }
                            }
                            let sc = if c.moe_aux_free { rp[e] + rbias[e] } else { rp[e] };
                            if !used && sc > best_sc {
                                best_sc = sc;
                                best_e = e;
                            }
                        }
                        la.tok_sel_exp[t * top_k + a] = best_e;
                        la.tok_sel_w[t * top_k + a] = rp[best_e];
                        la.expert_counts[best_e] += 1;
                        ws.expert_load_accum[li][best_e] += 1;
                        sel_sum += rp[best_e];
                    }
                    let inv_sel = 1.0 / (sel_sum + 1e-8);
                    for a in 0..top_k { la.tok_sel_w[t * top_k + a] *= inv_sel; }
                }

                if c.aux_loss_weight > 0.0 && !c.moe_aux_free {
                    let inv_t = 1.0 / t_tot as f32;
                    let inv_slots = 1.0 / slots as f32;
                    let mut lb = 0.0f32;
                    for e in 0..ns {
                        let f_e = la.expert_counts[e] as f32 * inv_slots;
                        let mut p_sum = 0.0f32;
                        for t in 0..t_tot {
                            p_sum += la.router_probs[t * ns + e];
                        }
                        let p_e = p_sum * inv_t;
                        lb += f_e * p_e;
                    }
                    aux_loss_sum += lb * ns as f32;
                }

                // Build CSR offsets and pack tokens by expert
                let mut run = 0usize;
                for e in 0..ns {
                    la.expert_offsets[e] = run;
                    run += la.expert_counts[e];
                }
                la.expert_offsets[ns] = run;

                la.slot_tok.resize(slots, 0);
                la.slot_weight.ensure_len(slots);
                la.slot_exp_idx.resize(slots, 0);
                la.slot_pos_in_tok.resize(slots, 0);
                la.moe_x_gath.ensure_len(slots * d);
                la.moe_h1.ensure_len(slots * inner);
                la.moe_gate.ensure_len(slots * inner);
                la.moe_act.ensure_len(slots * inner);
                la.moe_y.ensure_len(slots * d);

                // Use expert_counts temporarily as write cursors
                let mut cursors = [0usize; 128];
                debug_assert!(ns <= 128);
                let curs_slice = if ns <= 128 { &mut cursors[..ns] } else { unreachable!("n_sparse > 128") };
                for e in 0..ns {
                    curs_slice[e] = la.expert_offsets[e];
                }
                for t in 0..t_tot {
                    for a in 0..top_k {
                        let e = la.tok_sel_exp[t * top_k + a];
                        let w = la.tok_sel_w[t * top_k + a];
                        let dst = curs_slice[e];
                        curs_slice[e] += 1;
                        la.slot_tok[dst] = t;
                        la.slot_weight[dst] = w;
                        la.slot_exp_idx[dst] = e;
                        la.slot_pos_in_tok[dst] = a;
                        la.tok_sel_slot[t * top_k + a] = dst;
                        la.moe_x_gath[dst * d..(dst + 1) * d].copy_from_slice(&ln2_o[t * d..(t + 1) * d]);
                    }
                }

                // Batched GEMM per ACTIVE expert only!
                for e in 0..ns {
                    let s0 = la.expert_offsets[e];
                    let s1 = la.expert_offsets[e + 1];
                    let m_e = s1 - s0;
                    if m_e == 0 {
                        continue;
                    }
                    let exp_i = e + 1; // offset past shared expert 0
                    let x_e = &la.moe_x_gath[s0 * d..s1 * d];
                    let h1_e = &mut la.moe_h1[s0 * inner..s1 * inner];
                    let g_e = &mut la.moe_gate[s0 * inner..s1 * inner];
                    let a_e = &mut la.moe_act[s0 * inner..s1 * inner];
                    let y_e = &mut la.moe_y[s0 * d..s1 * d];

                    sgemm_nn(m_e, d, inner, 1.0, x_e, d, ll.fc1[exp_i].slice(&self.params), inner, 0.0, h1_e, inner);
                    if use_relu2 {
                        relu2_fwd(h1_e, a_e);
                    } else {
                        sgemm_nn(m_e, d, inner, 1.0, x_e, d, ll.gate[exp_i].slice(&self.params), inner, 0.0, g_e, inner);
                        swiglu_fwd(h1_e, g_e, a_e);
                    }
                    sgemm_nn(m_e, inner, d, 1.0, a_e, inner, ll.fc2[exp_i].slice(&self.params), d, 0.0, y_e, d);

                    // Weighted scatter-add into residual stream
                    for r in 0..m_e {
                        let t = la.slot_tok[s0 + r];
                        let w = la.slot_weight[s0 + r];
                        vec_axpy(&mut next_x_slice[t * d..(t + 1) * d], w, &y_e[r * d..(r + 1) * d]);
                    }
                }
            }
        }
        ws.expert_load_tokens += t_tot;

        // 3. Final RMSNorm
        let ln_f_g = self.layout.ln_f_gamma.map(|s| s.slice(&self.params));
        rmsnorm_fwd(
            &ws.x_final[..t_tot * d],
            ln_f_g,
            &mut ws.ln_f_out[..t_tot * d],
            &mut ws.ln_f_rstd[..t_tot],
            t_tot,
            d,
            c.eps_norm,
        );

        // 4. LM Head (supports tied weights wte^T via sgemm_nt!)
        if let Some(lm_span) = self.layout.lm_head {
            sgemm_nn(t_tot, d, v_size, 1.0, &ws.ln_f_out[..t_tot * d], d, lm_span.slice(&self.params), v_size, 0.0, &mut ws.logits[..t_tot * v_size], v_size);
        } else {
            sgemm_nt(t_tot, d, v_size, 1.0, &ws.ln_f_out[..t_tot * d], d, wte, d, 0.0, &mut ws.logits[..t_tot * v_size], v_size);
        }

        if c.logit_cap > 0.0 {
            let cap = c.logit_cap;
            let inv_cap = 1.0 / cap;
            ws.logit_cap_deriv.ensure_len(t_tot * v_size);
            let lg = &mut ws.logits[..t_tot * v_size];
            let ld = &mut ws.logit_cap_deriv[..t_tot * v_size];
            for i in 0..t_tot * v_size {
                let th = (lg[i] * inv_cap).tanh();
                lg[i] = cap * th;
                ld[i] = 1.0 - th * th;
            }
        }

        // 5. Fused in-place Softmax + Cross-Entropy (zero alloc, overwrites ws.logits with dlogits!)
        let inv_t_scale = grad_scale / t_tot as f32;
        let ce_loss = if let Some(pg) = pg {
            // GRPO/PPO clipped surrogate + KL-to-reference surrogate gradient.
            // loss_t = -min(r_t*A_t, clip(r_t)*A_t), r_t = exp(logp-old_logp)
            // dlogits = coeff*(p-onehot) + kl_beta*(p-p_ref), coeff=0 when clipped.
            let mut pg_loss = 0.0f32;
            for t in 0..t_tot {
                let row = &mut ws.logits[t*v_size..(t+1)*v_size];
                let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for v in row.iter_mut() { *v = (*v-mx).exp(); sum += *v; }
                let inv = 1.0/sum;
                let tgt = targets[t];
                let p_tgt = row[tgt]*inv;
                let logp = p_tgt.max(1e-12).ln();
                let adv = pg.weights[t];
                let ratio = (logp - pg.old_logp[t]).exp();
                let clipped = pg.clip_eps > 0.0 && ((adv > 0.0 && ratio > 1.0+pg.clip_eps) || (adv < 0.0 && ratio < 1.0-pg.clip_eps));
                let r_clipped = if pg.clip_eps > 0.0 { ratio.clamp(1.0-pg.clip_eps, 1.0+pg.clip_eps) } else { ratio };
                pg_loss += -adv * r_clipped.min(ratio) * 0.0 - adv * if clipped { r_clipped } else { ratio };
                let coeff = if clipped { 0.0 } else { adv * ratio };
                for j in 0..v_size {
                    let p = row[j]*inv;
                    let mut g = -coeff * ((if j==tgt {1.0} else {0.0}) - p);
                    if let Some(rp) = pg.ref_probs { g += pg.kl_beta * (p - rp[t*v_size+j]); }
                    row[j] = grad_scale * g;
                }
            }
            pg_loss
        } else {
            softmax_ce_fwd_bwd_inplace(&mut ws.logits[..t_tot * v_size], targets, t_tot, v_size, inv_t_scale) / grad_scale
        };
        if c.logit_cap > 0.0 {
            let lg = &mut ws.logits[..t_tot * v_size];
            let ld = &ws.logit_cap_deriv[..t_tot * v_size];
            for i in 0..t_tot * v_size { lg[i] *= ld[i]; }
        }

        let aux_loss = if c.aux_loss_weight > 0.0 && !c.moe_aux_free && c.n_layer > 0 && top_k > 0 {
            aux_loss_sum / c.n_layer as f32
        } else {
            0.0
        };
        let z_loss = if c.z_loss_weight > 0.0 && c.n_layer > 0 && top_k > 0 {
            z_loss_sum / (t_tot * c.n_layer) as f32
        } else {
            0.0
        };
        // 5b. Optional 1-step training-only Multi-Token Prediction (MTP, DeepSeek-V3 style)
        let mut mtp_loss = 0.0f32;
        if let Some(mtp_w_span) = self.layout.mtp_proj {
            ws.mtp_src_idx.clear();
            ws.mtp_next_tok.clear();
            ws.mtp_tgt_tok.clear();
            for b in 0..n_seqs {
                let s0 = seq_offsets[b];
                let s1 = seq_offsets[b + 1];
                if s1 - s0 >= 2 {
                    for t in s0..(s1 - 1) {
                        ws.mtp_src_idx.push(t);
                        ws.mtp_next_tok.push(input_tokens[t + 1]);
                        ws.mtp_tgt_tok.push(targets[t + 1]);
                    }
                }
            }
            let m_mtp = ws.mtp_src_idx.len();
            if m_mtp > 0 {
                ws.mtp_u.ensure_len(m_mtp * d);
                ws.mtp_z.ensure_len(m_mtp * d);
                ws.mtp_logits.ensure_len(m_mtp * v_size);
                for pi in 0..m_mtp {
                    let t = ws.mtp_src_idx[pi];
                    let nt = ws.mtp_next_tok[pi];
                    let dst = &mut ws.mtp_u[pi * d..(pi + 1) * d];
                    let lf = &ws.ln_f_out[t * d..(t + 1) * d];
                    let em = &wte[nt * d..(nt + 1) * d];
                    for j in 0..d { dst[j] = lf[j] + em[j]; }
                }
                sgemm_nn(m_mtp, d, d, 1.0, &ws.mtp_u[..m_mtp * d], d, mtp_w_span.slice(&self.params), d, 0.0, &mut ws.mtp_z[..m_mtp * d], d);
                if let Some(lm_span) = self.layout.lm_head {
                    sgemm_nn(m_mtp, d, v_size, 1.0, &ws.mtp_z[..m_mtp * d], d, lm_span.slice(&self.params), v_size, 0.0, &mut ws.mtp_logits[..m_mtp * v_size], v_size);
                } else {
                    sgemm_nt(m_mtp, d, v_size, 1.0, &ws.mtp_z[..m_mtp * d], d, wte, d, 0.0, &mut ws.mtp_logits[..m_mtp * v_size], v_size);
                }
                if c.logit_cap > 0.0 {
                    let cap = c.logit_cap;
                    let inv_cap = 1.0 / cap;
                    ws.mtp_cap_deriv.ensure_len(m_mtp * v_size);
                    let lg = &mut ws.mtp_logits[..m_mtp * v_size];
                    let ld = &mut ws.mtp_cap_deriv[..m_mtp * v_size];
                    for i in 0..m_mtp * v_size {
                        let th = (lg[i] * inv_cap).tanh();
                        lg[i] = cap * th;
                        ld[i] = 1.0 - th * th;
                    }
                }
                let inv_m = (grad_scale * c.mtp_weight) / m_mtp as f32;
                mtp_loss = softmax_ce_fwd_bwd_inplace(&mut ws.mtp_logits[..m_mtp * v_size], &ws.mtp_tgt_tok, m_mtp, v_size, inv_m) / (grad_scale * c.mtp_weight);
                if c.logit_cap > 0.0 {
                    let lg = &mut ws.mtp_logits[..m_mtp * v_size];
                    let ld = &ws.mtp_cap_deriv[..m_mtp * v_size];
                    for i in 0..m_mtp * v_size { lg[i] *= ld[i]; }
                }
            }
        }

        let total_loss = ce_loss
            + c.mtp_weight * mtp_loss
            + (if c.moe_aux_free { 0.0 } else { c.aux_loss_weight * aux_loss })
            + c.z_loss_weight * z_loss;

        // ==================================================================
        // BACKWARD PASS (zero allocations, direct gradient accumulation!)
        // ==================================================================
        ws.d_x.ensure_len(t_tot * d);
        ws.d_res.ensure_len(t_tot * d);
        ws.d_ln.ensure_len(t_tot * d);
        ws.d_attn_out.ensure_len(t_tot * d);
        ws.d_q.ensure_len(t_tot * d);
        ws.d_k.ensure_len(t_tot * kv);
        ws.d_v.ensure_len(t_tot * kv);
        ws.d_sh_act.ensure_len(t_tot * inner);
        ws.d_sh_h1.ensure_len(t_tot * inner);
        ws.d_sh_gate.ensure_len(t_tot * inner);
        ws.d_moe_dout.ensure_len(slots * d);
        ws.d_moe_act.ensure_len(slots * inner);
        ws.d_moe_h1.ensure_len(slots * inner);
        ws.d_moe_gate.ensure_len(slots * inner);
        ws.d_moe_xg.ensure_len(slots * d);
        ws.d_router_logits.ensure_len(t_tot * ns);
        ws.d_weight.ensure_len(slots);
        if ws.d_weights_tmp.len() < max_seq_len {
            ws.d_weights_tmp.resize(max_seq_len, 0.0);
        }

        // Backprop LM Head
        let dlogits = &ws.logits[..t_tot * v_size];
        if let Some(lm_span) = self.layout.lm_head {
            sgemm_nt(t_tot, v_size, d, 1.0, dlogits, v_size, lm_span.slice(&self.params), v_size, 0.0, &mut ws.d_ln[..t_tot * d], d);
            sgemm_tn(d, t_tot, v_size, 1.0, &ws.ln_f_out[..t_tot * d], d, dlogits, v_size, 1.0, lm_span.slice_mut(&mut self.grads), v_size);
        } else {
            // Tied weights: logits = ln_f_out @ wte^T
            // d_ln_f_out = dlogits @ wte
            // d_wte += dlogits^T @ ln_f_out
            sgemm_nn(t_tot, v_size, d, 1.0, dlogits, v_size, self.layout.wte.slice(&self.params), d, 0.0, &mut ws.d_ln[..t_tot * d], d);
            sgemm_tn(v_size, t_tot, d, 1.0, dlogits, v_size, &ws.ln_f_out[..t_tot * d], d, 1.0, self.layout.wte.slice_mut(&mut self.grads), d);
        }

        // Backprop optional MTP head into ws.d_ln (for ln_f_out) and dwte (for next-tok embed)
        if let Some(mtp_w_span) = self.layout.mtp_proj {
            let m_mtp = ws.mtp_src_idx.len();
            if m_mtp > 0 {
                ws.mtp_dz.ensure_len(m_mtp * d);
                ws.mtp_du.ensure_len(m_mtp * d);
                let mdlogits = &ws.mtp_logits[..m_mtp * v_size];
                if let Some(lm_span) = self.layout.lm_head {
                    sgemm_nt(m_mtp, v_size, d, 1.0, mdlogits, v_size, lm_span.slice(&self.params), v_size, 0.0, &mut ws.mtp_dz[..m_mtp * d], d);
                    sgemm_tn(d, m_mtp, v_size, 1.0, &ws.mtp_z[..m_mtp * d], d, mdlogits, v_size, 1.0, lm_span.slice_mut(&mut self.grads), v_size);
                } else {
                    sgemm_nn(m_mtp, v_size, d, 1.0, mdlogits, v_size, self.layout.wte.slice(&self.params), d, 0.0, &mut ws.mtp_dz[..m_mtp * d], d);
                    sgemm_tn(v_size, m_mtp, d, 1.0, mdlogits, v_size, &ws.mtp_z[..m_mtp * d], d, 1.0, self.layout.wte.slice_mut(&mut self.grads), d);
                }
                sgemm_nt(m_mtp, d, d, 1.0, &ws.mtp_dz[..m_mtp * d], d, mtp_w_span.slice(&self.params), d, 0.0, &mut ws.mtp_du[..m_mtp * d], d);
                sgemm_tn(d, m_mtp, d, 1.0, &ws.mtp_u[..m_mtp * d], d, &ws.mtp_dz[..m_mtp * d], d, 1.0, mtp_w_span.slice_mut(&mut self.grads), d);
                let dwte = self.layout.wte.slice_mut(&mut self.grads);
                for pi in 0..m_mtp {
                    let t = ws.mtp_src_idx[pi];
                    let nt = ws.mtp_next_tok[pi];
                    let du = &ws.mtp_du[pi * d..(pi + 1) * d];
                    vec_add_inplace(&mut ws.d_ln[t * d..(t + 1) * d], du);
                    vec_add_inplace(&mut dwte[nt * d..(nt + 1) * d], du);
                }
            }
        }

        // Backprop Final RMSNorm
        ws.d_x[..t_tot * d].fill(0.0);
        let ln_f_g = self.layout.ln_f_gamma.map(|s| s.slice(&self.params));
        let ln_f_dg = self.layout.ln_f_gamma.map(|s| s.slice_mut(&mut self.grads));
        rmsnorm_bwd(&ws.x_final[..t_tot * d], ln_f_g, &ws.ln_f_rstd[..t_tot], &ws.d_ln[..t_tot * d], &mut ws.d_x[..t_tot * d], ln_f_dg, t_tot, d);


        // Reverse Transformer layers
        let aux_scale_per_layer = if c.n_layer > 0 && !c.moe_aux_free {
            grad_scale * c.aux_loss_weight / c.n_layer as f32
        } else {
            0.0
        };
        let z_scale_per_layer = if c.n_layer > 0 {
            grad_scale * c.z_loss_weight / (t_tot * c.n_layer) as f32
        } else {
            0.0
        };

        for li in (0..c.n_layer).rev() {
            let ll = &self.layout.layers[li];
            let la = &ws.layers[li];
            ws.d_sh_h1.ensure_len(t_tot * inner);
            ws.d_sh_gate.ensure_len(t_tot * inner);
            ws.d_sh_act.ensure_len(t_tot * inner);

            // d_x holds gradient w.r.t. layer output (= x_mid + shared_out + sparse_out)
            ws.d_res[..t_tot * d].copy_from_slice(&ws.d_x[..t_tot * d]);
            ws.d_ln[..t_tot * d].fill(0.0);

            // --- Shared/Dense expert 0 backward ---
            sgemm_nt(t_tot, d, inner, 1.0, &ws.d_x[..t_tot * d], d, ll.fc2[0].slice(&self.params), d, 0.0, &mut ws.d_sh_act[..t_tot * inner], inner);
            sgemm_tn(inner, t_tot, d, 1.0, &la.sh_act[..t_tot * inner], inner, &ws.d_x[..t_tot * d], d, 1.0, ll.fc2[0].slice_mut(&mut self.grads), d);
            if use_relu2 {
                relu2_bwd(&la.sh_h1[..t_tot * inner], &ws.d_sh_act[..t_tot * inner], &mut ws.d_sh_h1[..t_tot * inner]);
                sgemm_nt(t_tot, inner, d, 1.0, &ws.d_sh_h1[..t_tot * inner], inner, ll.fc1[0].slice(&self.params), inner, 1.0, &mut ws.d_ln[..t_tot * d], d);
                sgemm_tn(d, t_tot, inner, 1.0, &la.ln2_out[..t_tot * d], d, &ws.d_sh_h1[..t_tot * inner], inner, 1.0, ll.fc1[0].slice_mut(&mut self.grads), inner);
            } else {
                swiglu_bwd(&la.sh_h1[..t_tot * inner], &la.sh_gate[..t_tot * inner], &ws.d_sh_act[..t_tot * inner], &mut ws.d_sh_h1[..t_tot * inner], &mut ws.d_sh_gate[..t_tot * inner]);
                sgemm_nt(t_tot, inner, d, 1.0, &ws.d_sh_h1[..t_tot * inner], inner, ll.fc1[0].slice(&self.params), inner, 1.0, &mut ws.d_ln[..t_tot * d], d);
                sgemm_tn(d, t_tot, inner, 1.0, &la.ln2_out[..t_tot * d], d, &ws.d_sh_h1[..t_tot * inner], inner, 1.0, ll.fc1[0].slice_mut(&mut self.grads), inner);
                sgemm_nt(t_tot, inner, d, 1.0, &ws.d_sh_gate[..t_tot * inner], inner, ll.gate[0].slice(&self.params), inner, 1.0, &mut ws.d_ln[..t_tot * d], d);
                sgemm_tn(d, t_tot, inner, 1.0, &la.ln2_out[..t_tot * d], d, &ws.d_sh_gate[..t_tot * inner], inner, 1.0, ll.gate[0].slice_mut(&mut self.grads), inner);
            }

            // --- Sparse MoE experts + EXACT ROUTER GRADIENT backward ---
            if top_k > 0 {
                ws.d_router_logits[..t_tot * ns].fill(0.0);

                for e in 0..ns {
                    let s0 = la.expert_offsets[e];
                    let s1 = la.expert_offsets[e + 1];
                    let m_e = s1 - s0;
                    if m_e == 0 {
                        continue;
                    }
                    let exp_i = e + 1;

                    // Gather d_x for tokens in this expert; compute d_weight before scaling!
                    for r in 0..m_e {
                        let slot_idx = s0 + r;
                        let t = la.slot_tok[slot_idx];
                        let w = la.slot_weight[slot_idx];
                        let dx_t = &ws.d_x[t * d..(t + 1) * d];
                        if c.router_grad {
                            ws.d_weight[slot_idx] = vec_dot(dx_t, &la.moe_y[slot_idx * d..(slot_idx + 1) * d]);
                        }
                        let dst = &mut ws.d_moe_dout[(s0 + r) * d..(s0 + r + 1) * d];
                        for j in 0..d {
                            dst[j] = w * dx_t[j];
                        }
                    }

                    let dout_e = &ws.d_moe_dout[s0 * d..s1 * d];
                    let x_e = &la.moe_x_gath[s0 * d..s1 * d];
                    let h1_e = &la.moe_h1[s0 * inner..s1 * inner];
                    let g_e = &la.moe_gate[s0 * inner..s1 * inner];
                    let a_e = &la.moe_act[s0 * inner..s1 * inner];
                    let da_e = &mut ws.d_moe_act[s0 * inner..s1 * inner];
                    let dh1_e = &mut ws.d_moe_h1[s0 * inner..s1 * inner];
                    let dg_e = &mut ws.d_moe_gate[s0 * inner..s1 * inner];
                    let dxg_e = &mut ws.d_moe_xg[s0 * d..s1 * d];

                    sgemm_nt(m_e, d, inner, 1.0, dout_e, d, ll.fc2[exp_i].slice(&self.params), d, 0.0, da_e, inner);
                    sgemm_tn(inner, m_e, d, 1.0, a_e, inner, dout_e, d, 1.0, ll.fc2[exp_i].slice_mut(&mut self.grads), d);
                    if use_relu2 {
                        relu2_bwd(h1_e, da_e, dh1_e);
                        sgemm_nt(m_e, inner, d, 1.0, dh1_e, inner, ll.fc1[exp_i].slice(&self.params), inner, 0.0, dxg_e, d);
                        sgemm_tn(d, m_e, inner, 1.0, x_e, d, dh1_e, inner, 1.0, ll.fc1[exp_i].slice_mut(&mut self.grads), inner);
                    } else {
                        swiglu_bwd(h1_e, g_e, da_e, dh1_e, dg_e);
                        sgemm_nt(m_e, inner, d, 1.0, dh1_e, inner, ll.fc1[exp_i].slice(&self.params), inner, 0.0, dxg_e, d);
                        sgemm_tn(d, m_e, inner, 1.0, x_e, d, dh1_e, inner, 1.0, ll.fc1[exp_i].slice_mut(&mut self.grads), inner);
                        sgemm_nt(m_e, inner, d, 1.0, dg_e, inner, ll.gate[exp_i].slice(&self.params), inner, 1.0, dxg_e, d);
                        sgemm_tn(d, m_e, inner, 1.0, x_e, d, dg_e, inner, 1.0, ll.gate[exp_i].slice_mut(&mut self.grads), inner);
                    }

                    for r in 0..m_e {
                        let t = la.slot_tok[s0 + r];
                        vec_add_inplace(&mut ws.d_ln[t * d..(t + 1) * d], &dxg_e[r * d..(r + 1) * d]);
                    }
                }

                // Backprop routing weights + aux load-balance loss + z-loss into router_logits
                if c.router_grad {
                    let inv_t = 1.0 / t_tot as f32;
                    let inv_slots = 1.0 / slots as f32;
                    for t in 0..t_tot {
                        let loff = t * ns;
                        let drl = &mut ws.d_router_logits[loff..loff + ns];

                        // 1) Exact routing-weight Jacobian over top-k selected experts
                        let mut dot_wg = 0.0f32;
                        for a in 0..top_k {
                            let w = la.tok_sel_w[t * top_k + a];
                            let slot_idx = la.tok_sel_slot[t * top_k + a];
                            dot_wg += w * ws.d_weight[slot_idx];
                        }
                        if c.moe_aux_free {
                            let rp = &la.router_probs[loff..loff + ns];
                            let mut s_sel = 0.0f32;
                            for a in 0..top_k { s_sel += rp[la.tok_sel_exp[t * top_k + a]]; }
                            let inv_s = 1.0 / (s_sel + 1e-8);
                            for a in 0..top_k {
                                let e = la.tok_sel_exp[t * top_k + a];
                                let p = rp[e];
                                let slot_idx = la.tok_sel_slot[t * top_k + a];
                                let dp = (ws.d_weight[slot_idx] - dot_wg) * inv_s;
                                drl[e] += dp * p * (1.0 - p);
                            }
                        } else {
                            for a in 0..top_k {
                                let e = la.tok_sel_exp[t * top_k + a];
                                let w = la.tok_sel_w[t * top_k + a];
                                let slot_idx = la.tok_sel_slot[t * top_k + a];
                                drl[e] += w * (ws.d_weight[slot_idx] - dot_wg);
                            }
                        }

                        // 2) Auxiliary load-balancing loss gradient
                        if c.aux_loss_weight > 0.0 && !c.moe_aux_free {
                            let rp = &la.router_probs[loff..loff + ns];
                            let aux_c = aux_scale_per_layer * ns as f32 * inv_t;
                            let mut dot_fp = 0.0f32;
                            for e in 0..ns {
                                let f_e = la.expert_counts[e] as f32 * inv_slots;
                                dot_fp += rp[e] * aux_c * f_e;
                            }
                            for e in 0..ns {
                                let f_e = la.expert_counts[e] as f32 * inv_slots;
                                drl[e] += rp[e] * (aux_c * f_e - dot_fp);
                            }
                        }

                        // 3) Router z-loss gradient
                        if c.z_loss_weight > 0.0 {
                            let rl = &la.router_logits[loff..loff + ns];
                            let max_l = vec_max(rl);
                            let mut sum_e = 0.0f32;
                            for e in 0..ns { sum_e += fast_exp_scalar(rl[e] - max_l); }
                            let lse = sum_e.ln() + max_l;
                            let zc = 2.0 * z_scale_per_layer * lse;
                            if c.moe_aux_free {
                                let inv_s = 1.0 / sum_e;
                                for e in 0..ns { drl[e] += zc * fast_exp_scalar(rl[e] - max_l) * inv_s; }
                            } else {
                                let rp = &la.router_probs[loff..loff + ns];
                                for e in 0..ns { drl[e] += zc * rp[e]; }
                            }
                        }
                    }

                    let mr = ll.moe_router.expect("moe_router missing");
                    sgemm_nt(t_tot, ns, d, 1.0, &ws.d_router_logits[..t_tot * ns], ns, mr.slice(&self.params), ns, 1.0, &mut ws.d_ln[..t_tot * d], d);
                    sgemm_tn(d, t_tot, ns, 1.0, &la.ln2_out[..t_tot * d], d, &ws.d_router_logits[..t_tot * ns], ns, 1.0, mr.slice_mut(&mut self.grads), ns);
                }
            }

            // --- Pre-MoE Canon-C & RMSNorm backward -> accumulates into ws.d_res (= d_x_mid) ---
            let ln2_g = ll.ln2_gamma.map(|s| s.slice(&self.params));
            if let Some(cw2) = ll.canon2_w {
                ws.d_sh_h1.ensure_len(t_tot * d.max(inner));
                let d_ln2_n = &mut ws.d_sh_h1[..t_tot * d];
                d_ln2_n.fill(0.0);
                canon_conv_bwd(
                    &la.ln2_norm[..t_tot * d], cw2.slice(&self.params), &ws.d_ln[..t_tot * d],
                    d_ln2_n, cw2.slice_mut(&mut self.grads), seq_offsets, d, canon_k,
                );
                let ln2_dg = ll.ln2_gamma.map(|s| s.slice_mut(&mut self.grads));
                rmsnorm_bwd(&la.x_mid[..t_tot * d], ln2_g, &la.ln2_rstd[..t_tot], d_ln2_n, &mut ws.d_res[..t_tot * d], ln2_dg, t_tot, d);
            } else {
                let ln2_dg = ll.ln2_gamma.map(|s| s.slice_mut(&mut self.grads));
                rmsnorm_bwd(&la.x_mid[..t_tot * d], ln2_g, &la.ln2_rstd[..t_tot], &ws.d_ln[..t_tot * d], &mut ws.d_res[..t_tot * d], ln2_dg, t_tot, d);
            }

            // --- Attention Output projection backward ---
            sgemm_nt(t_tot, d, d, 1.0, &ws.d_res[..t_tot * d], d, ll.wo.slice(&self.params), d, 0.0, &mut ws.d_attn_out[..t_tot * d], d);
            sgemm_tn(d, t_tot, d, 1.0, &la.attn_out[..t_tot * d], d, &ws.d_res[..t_tot * d], d, 1.0, ll.wo.slice_mut(&mut self.grads), d);

            // --- Optional SDPA Gated Attention backward ---
            let mut d_ln1_from_gate = false;
            if let (Some(gw), Some(gb)) = (ll.attn_gate_w, ll.attn_gate_b) {
                let gdim = if attn_gate_mode == 1 { nh } else { d };
                ws.d_gate_logits.ensure_len(t_tot * gdim);
                ws.d_ln[..t_tot * d].copy_from_slice(&ws.d_attn_out[..t_tot * d]); // reuse d_ln as d_ao_gated
                attn_gate_bwd(
                    &la.attn_out_raw[..t_tot * d],
                    &la.attn_gate_p[..t_tot * gdim],
                    &ws.d_ln[..t_tot * d],
                    &mut ws.d_attn_out[..t_tot * d],
                    &mut ws.d_gate_logits[..t_tot * gdim],
                    gb.slice_mut(&mut self.grads),
                    t_tot, d, nh, attn_gate_mode,
                );
                ws.d_sh_h1.ensure_len(t_tot * d.max(inner));
                sgemm_nt(t_tot, gdim, d, 1.0, &ws.d_gate_logits[..t_tot * gdim], gdim, gw.slice(&self.params), gdim, 0.0, &mut ws.d_sh_h1[..t_tot * d], d);
                sgemm_tn(d, t_tot, gdim, 1.0, &la.ln1_out[..t_tot * d], d, &ws.d_gate_logits[..t_tot * gdim], gdim, 1.0, gw.slice_mut(&mut self.grads), gdim);
                d_ln1_from_gate = true;
            }

            // --- GQA Causal Self-Attention backward ---
            ws.d_q[..t_tot * d].fill(0.0);
            ws.d_k[..t_tot * kv].fill(0.0);
            ws.d_v[..t_tot * kv].fill(0.0);
            let q_r = &la.q_rope[..t_tot * d];
            let k_r = &la.k_rope[..t_tot * kv];
            let v_r = &la.v[..t_tot * kv];
            let probs = &la.attn_probs[..probs_total];
            let dao = &ws.d_attn_out[..t_tot * d];

            for b in 0..n_seqs {
                let s0 = seq_offsets[b];
                let slen = seq_offsets[b + 1] - s0;
                let tri_base = ws.seg_tri_off[b];
                if ws.d_weights_tmp.len() < 2 * max_seq_len {
                    ws.d_weights_tmp.resize(2 * max_seq_len, 0.0);
                }
                let mut h = 0;
                while h < nh {
                    let kv_h = h / grp;
                    if grp == 2 && hd == 16 && h + 1 < nh
                        && attn_gqa2_bwd(q_r, k_r, v_r, probs, dao,
                            &mut ws.d_q[..t_tot * d],
                            &mut ws.d_k[..t_tot * kv],
                            &mut ws.d_v[..t_tot * kv],
                            &mut ws.d_weights_tmp,
                            s0, slen, d, kv, h * hd, kv_h * hd,
                            h * tri_sum + tri_base, (h + 1) * tri_sum + tri_base, attn_scale)
                    {
                        h += 2;
                        continue;
                    }
                    attn_seq_head_bwd(
                        q_r, k_r, v_r, probs, dao,
                        &mut ws.d_q[..t_tot * d],
                        &mut ws.d_k[..t_tot * kv],
                        &mut ws.d_v[..t_tot * kv],
                        &mut ws.d_weights_tmp,
                        &mut ws.d_scores,
                        s0, slen, d, kv, h * hd, kv_h * hd, hd,
                        h * tri_sum + tri_base, attn_scale,
                    );
                    h += 1;
                }
            }

            // --- RoPE backward in-place ---
            rope_inplace_bwd(&mut ws.d_q[..t_tot * d], t_tot, nh, hd, &ws.pos_ids, &self.rope_cos, &self.rope_sin);
            rope_inplace_bwd(&mut ws.d_k[..t_tot * kv], t_tot, nkvh, hd, &ws.pos_ids, &self.rope_cos, &self.rope_sin);

            // --- Optional QK-Norm backward ---
            let (dq_proj, dk_proj) = if c.use_qk_norm {
                ws.d_ln[..t_tot * d].fill(0.0); // reuse as d_q_raw
                let qg = ll.q_norm_gamma.map(|s| s.slice(&self.params));
                let qdg = ll.q_norm_gamma.map(|s| s.slice_mut(&mut self.grads));
                rmsnorm_bwd(&la.q_raw[..t_tot * d], qg, &la.q_rstd[..t_tot * nh], &ws.d_q[..t_tot * d], &mut ws.d_ln[..t_tot * d], qdg, t_tot * nh, hd);

                // Reuse d_attn_out[..t_tot * kv] as d_k_raw
                ws.d_attn_out[..t_tot * kv].fill(0.0);
                let kg = ll.k_norm_gamma.map(|s| s.slice(&self.params));
                let kdg = ll.k_norm_gamma.map(|s| s.slice_mut(&mut self.grads));
                rmsnorm_bwd(&la.k_raw[..t_tot * kv], kg, &la.k_rstd[..t_tot * nkvh], &ws.d_k[..t_tot * kv], &mut ws.d_attn_out[..t_tot * kv], kdg, t_tot * nkvh, hd);
                (&ws.d_ln[..t_tot * d], &ws.d_attn_out[..t_tot * kv])
            } else {
                (&ws.d_q[..t_tot * d], &ws.d_k[..t_tot * kv])
            };

            // --- Q, K, V projections backward ---
            // Need a clean buffer for d_ln1_out -> reuse ws.d_sh_h1[..t_tot * d]
            ws.d_sh_h1.ensure_len(t_tot * d.max(inner));
            let d_ln1 = &mut ws.d_sh_h1[..t_tot * d];
            sgemm_nt(t_tot, d, d, 1.0, dq_proj, d, ll.wq.slice(&self.params), d, if d_ln1_from_gate { 1.0 } else { 0.0 }, d_ln1, d);
            sgemm_tn(d, t_tot, d, 1.0, &la.ln1_out[..t_tot * d], d, dq_proj, d, 1.0, ll.wq.slice_mut(&mut self.grads), d);

            sgemm_nt(t_tot, kv, d, 1.0, dk_proj, kv, ll.wk.slice(&self.params), kv, 1.0, d_ln1, d);
            sgemm_tn(d, t_tot, kv, 1.0, &la.ln1_out[..t_tot * d], d, dk_proj, kv, 1.0, ll.wk.slice_mut(&mut self.grads), kv);

            sgemm_nt(t_tot, kv, d, 1.0, &ws.d_v[..t_tot * kv], kv, ll.wv.slice(&self.params), kv, 1.0, d_ln1, d);
            sgemm_tn(d, t_tot, kv, 1.0, &la.ln1_out[..t_tot * d], d, &ws.d_v[..t_tot * kv], kv, 1.0, ll.wv.slice_mut(&mut self.grads), kv);

            // --- Pre-Attn Canon-A & RMSNorm backward -> accumulate into d_x (= d_res + d_x_in) ---
            ws.d_x[..t_tot * d].copy_from_slice(&ws.d_res[..t_tot * d]);
            let ln1_g = ll.ln1_gamma.map(|s| s.slice(&self.params));
            if let Some(cw1) = ll.canon1_w {
                ws.d_ln[..t_tot * d].fill(0.0);
                canon_conv_bwd(
                    &la.ln1_norm[..t_tot * d], cw1.slice(&self.params), d_ln1,
                    &mut ws.d_ln[..t_tot * d], cw1.slice_mut(&mut self.grads), seq_offsets, d, canon_k,
                );
                let ln1_dg = ll.ln1_gamma.map(|s| s.slice_mut(&mut self.grads));
                rmsnorm_bwd(&la.x_in[..t_tot * d], ln1_g, &la.ln1_rstd[..t_tot], &ws.d_ln[..t_tot * d], &mut ws.d_x[..t_tot * d], ln1_dg, t_tot, d);
            } else {
                let ln1_dg = ll.ln1_gamma.map(|s| s.slice_mut(&mut self.grads));
                rmsnorm_bwd(&la.x_in[..t_tot * d], ln1_g, &la.ln1_rstd[..t_tot], d_ln1, &mut ws.d_x[..t_tot * d], ln1_dg, t_tot, d);
            }

        }

        // Backprop optional Embed RMSNorm & Embedding lookup
        let d_emb_slice = if c.use_embed_norm && c.n_layer > 0 {
            ws.d_ln[..t_tot * d].fill(0.0);
            let eg = self.layout.embed_norm_gamma.map(|s| s.slice(&self.params));
            let edg = self.layout.embed_norm_gamma.map(|s| s.slice_mut(&mut self.grads));
            rmsnorm_bwd(&ws.emb_raw[..t_tot * d], eg, &ws.emb_rstd[..t_tot], &ws.d_x[..t_tot * d], &mut ws.d_ln[..t_tot * d], edg, t_tot, d);
            &ws.d_ln[..t_tot * d]
        } else {
            &ws.d_x[..t_tot * d]
        };
        let dwte = self.layout.wte.slice_mut(&mut self.grads);
        for t in 0..t_tot {
            let tok = input_tokens[t];
            vec_add_inplace(&mut dwte[tok * d..(tok + 1) * d], &d_emb_slice[t * d..(t + 1) * d]);
        }

        StepLoss {
            ce_loss,
            aux_loss,
            z_loss,
            total_loss,
        }
    }

    // ------------------------------------------------------------------
    // FORWARD-ONLY LOSS EVALUATION (no backward, zero alloc, fast!)
    // ------------------------------------------------------------------
    pub fn eval_loss_batch(
        &self,
        input_tokens: &[usize],
        targets: &[usize],
        seq_offsets: &[usize],
        ws: &mut Workspace,
    ) -> f32 {
        let t_tot = input_tokens.len();
        if t_tot == 0 {
            return 0.0;
        }
        let n_seqs = seq_offsets.len() - 1;
        let c = &self.cfg;
        let d = c.n_embd;
        let nh = c.n_head;
        let nkvh = c.n_kv_head;
        let hd = c.head_dim();
        let kv = c.kv_dim();
        let grp = c.group_size();
        let inner = c.inner_dim;
        let ns = c.n_sparse();
        let top_k = c.top_k;
        let v_size = c.vocab_size;
        let attn_scale = 1.0 / (hd as f32).sqrt();

        ws.pos_ids.resize(t_tot, 0);
        let mut max_seq = 0usize;
        for b in 0..n_seqs {
            let s0 = seq_offsets[b];
            let slen = seq_offsets[b + 1] - s0;
            if slen > max_seq {
                max_seq = slen;
            }
            for p in 0..slen {
                ws.pos_ids[s0 + p] = p;
            }
        }

        ws.inf_x.ensure_len(t_tot * d);
        ws.inf_ln.ensure_len(t_tot * d);
        ws.inf_rstd.ensure_len(t_tot * nh);
        ws.inf_q.ensure_len(t_tot * d);
        ws.inf_k.ensure_len(t_tot * kv);
        ws.inf_v.ensure_len(t_tot * kv);
        ws.inf_attn.ensure_len(t_tot * d);
        ws.inf_proj.ensure_len(t_tot * d);
        ws.inf_h1.ensure_len(t_tot * inner);
        ws.inf_gate.ensure_len(t_tot * inner);
        ws.inf_act.ensure_len(t_tot * inner);
        ws.inf_rlog.ensure_len(t_tot * ns);
        ws.inf_rprob.ensure_len(ns);
        ws.inf_logits.ensure_len(t_tot * v_size);
        ws.inf_eout.ensure_len(d);
        if ws.inf_scores.len() < max_seq {
            ws.inf_scores.resize(max_seq, 0.0);
        }
        if ws.inf_exps.len() < max_seq {
            ws.inf_exps.resize(max_seq, 0.0);
        }

        let wte = self.layout.wte.slice(&self.params);
        let use_relu2 = c.is_relu2();
        let canon_k = c.canon_k;
        let attn_gate_mode = c.attn_gate;
        for t in 0..t_tot {
            let tok = input_tokens[t];
            ws.inf_x[t * d..(t + 1) * d].copy_from_slice(&wte[tok * d..(tok + 1) * d]);
        }
        if c.use_embed_norm {
            ws.inf_proj.ensure_len(t_tot * d);
            rmsnorm_fwd(&ws.inf_x[..t_tot * d], self.layout.embed_norm_gamma.map(|s| s.slice(&self.params)), &mut ws.inf_proj[..t_tot * d], &mut ws.inf_rstd[..t_tot], t_tot, d, c.eps_norm);
            ws.inf_x[..t_tot * d].copy_from_slice(&ws.inf_proj[..t_tot * d]);
        }

        for li in 0..c.n_layer {
            let ll = &self.layout.layers[li];
            rmsnorm_fwd(&ws.inf_x[..t_tot * d], ll.ln1_gamma.map(|s| s.slice(&self.params)), &mut ws.inf_ln[..t_tot * d], &mut ws.inf_rstd[..t_tot], t_tot, d, c.eps_norm);
            if let Some(cw1) = ll.canon1_w {
                ws.inf_canon_tmp.ensure_len(t_tot * d);
                canon_conv_fwd(&ws.inf_ln[..t_tot * d], cw1.slice(&self.params), &mut ws.inf_canon_tmp[..t_tot * d], seq_offsets, d, canon_k);
                ws.inf_ln[..t_tot * d].copy_from_slice(&ws.inf_canon_tmp[..t_tot * d]);
            }
            sgemm_nn(t_tot, d, d, 1.0, &ws.inf_ln[..t_tot * d], d, ll.wq.slice(&self.params), d, 0.0, &mut ws.inf_q[..t_tot * d], d);
            sgemm_nn(t_tot, d, kv, 1.0, &ws.inf_ln[..t_tot * d], d, ll.wk.slice(&self.params), kv, 0.0, &mut ws.inf_k[..t_tot * kv], kv);
            sgemm_nn(t_tot, d, kv, 1.0, &ws.inf_ln[..t_tot * d], d, ll.wv.slice(&self.params), kv, 0.0, &mut ws.inf_v[..t_tot * kv], kv);

            if c.use_qk_norm {
                ws.inf_proj.ensure_len(t_tot * d);
                rmsnorm_fwd(&ws.inf_q[..t_tot * d], ll.q_norm_gamma.map(|s| s.slice(&self.params)), &mut ws.inf_proj[..t_tot * d], &mut ws.inf_rstd[..t_tot * nh], t_tot * nh, hd, c.eps_norm);
                ws.inf_q[..t_tot * d].copy_from_slice(&ws.inf_proj[..t_tot * d]);
                rmsnorm_fwd(&ws.inf_k[..t_tot * kv], ll.k_norm_gamma.map(|s| s.slice(&self.params)), &mut ws.inf_proj[..t_tot * kv], &mut ws.inf_rstd[..t_tot * nkvh], t_tot * nkvh, hd, c.eps_norm);
                ws.inf_k[..t_tot * kv].copy_from_slice(&ws.inf_proj[..t_tot * kv]);
            }

            rope_inplace_fwd(&mut ws.inf_q[..t_tot * d], t_tot, nh, hd, &ws.pos_ids, &self.rope_cos, &self.rope_sin);
            rope_inplace_fwd(&mut ws.inf_k[..t_tot * kv], t_tot, nkvh, hd, &ws.pos_ids, &self.rope_cos, &self.rope_sin);

            ws.inf_attn[..t_tot * d].fill(0.0);
            for b in 0..n_seqs {
                let s0 = seq_offsets[b];
                let slen = seq_offsets[b + 1] - s0;
                for h in 0..nh {
                    let kv_h = h / grp;
                    let qh = h * hd;
                    let kvh = kv_h * hd;
                            for tq in 0..slen {
                        let qt = &ws.inf_q[(s0 + tq) * d + qh..(s0 + tq) * d + qh + hd];
                        let tk_start = 0;
                        let num_k = tq + 1;
                        let mut mx = f32::NEG_INFINITY;
                        for tk in 0..num_k {
                            let kpos = s0 + tk_start + tk;
                            let kt = &ws.inf_k[kpos * kv + kvh..kpos * kv + kvh + hd];
                            let sc = vec_dot(qt, kt) * attn_scale;
                            ws.inf_scores[tk] = sc;
                            if sc > mx { mx = sc; }
                        }
                        let mut sum_e = 0.0f32;
                        for tk in 0..num_k {
                            let e = fast_exp_scalar(ws.inf_scores[tk] - mx);
                            ws.inf_exps[tk] = e;
                            sum_e += e;
                        }
                        let inv_s = 1.0 / sum_e;
                        let ao = &mut ws.inf_attn[(s0 + tq) * d + qh..(s0 + tq) * d + qh + hd];
                        for tk in 0..num_k {
                            let w = ws.inf_exps[tk] * inv_s;
                            let kpos = s0 + tk_start + tk;
                            let vt = &ws.inf_v[kpos * kv + kvh..kpos * kv + kvh + hd];
                            vec_axpy(ao, w, vt);
                        }
                    }
                }
            }

            if let (Some(gw), Some(gb)) = (ll.attn_gate_w, ll.attn_gate_b) {
                let gdim = if attn_gate_mode == 1 { nh } else { d };
                ws.inf_gate_log.ensure_len(t_tot * gdim);
                ws.inf_gate_p.ensure_len(t_tot * gdim);
                ws.inf_proj.ensure_len(t_tot * d);
                sgemm_nn(t_tot, d, gdim, 1.0, &ws.inf_ln[..t_tot * d], d, gw.slice(&self.params), gdim, 0.0, &mut ws.inf_gate_log[..t_tot * gdim], gdim);
                ws.inf_proj[..t_tot * d].copy_from_slice(&ws.inf_attn[..t_tot * d]);
                attn_gate_fwd(
                    &ws.inf_proj[..t_tot * d], &ws.inf_gate_log[..t_tot * gdim], gb.slice(&self.params),
                    &mut ws.inf_gate_p[..t_tot * gdim], &mut ws.inf_attn[..t_tot * d],
                    t_tot, d, nh, attn_gate_mode,
                );
            }

            sgemm_nn(t_tot, d, d, 1.0, &ws.inf_attn[..t_tot * d], d, ll.wo.slice(&self.params), d, 1.0, &mut ws.inf_x[..t_tot * d], d);

            rmsnorm_fwd(&ws.inf_x[..t_tot * d], ll.ln2_gamma.map(|s| s.slice(&self.params)), &mut ws.inf_ln[..t_tot * d], &mut ws.inf_rstd[..t_tot], t_tot, d, c.eps_norm);
            if let Some(cw2) = ll.canon2_w {
                ws.inf_canon_tmp.ensure_len(t_tot * d);
                canon_conv_fwd(&ws.inf_ln[..t_tot * d], cw2.slice(&self.params), &mut ws.inf_canon_tmp[..t_tot * d], seq_offsets, d, canon_k);
                ws.inf_ln[..t_tot * d].copy_from_slice(&ws.inf_canon_tmp[..t_tot * d]);
            }
            sgemm_nn(t_tot, d, inner, 1.0, &ws.inf_ln[..t_tot * d], d, ll.fc1[0].slice(&self.params), inner, 0.0, &mut ws.inf_h1[..t_tot * inner], inner);
            if use_relu2 {
                relu2_fwd(&ws.inf_h1[..t_tot * inner], &mut ws.inf_act[..t_tot * inner]);
            } else {
                sgemm_nn(t_tot, d, inner, 1.0, &ws.inf_ln[..t_tot * d], d, ll.gate[0].slice(&self.params), inner, 0.0, &mut ws.inf_gate[..t_tot * inner], inner);
                swiglu_fwd(&ws.inf_h1[..t_tot * inner], &ws.inf_gate[..t_tot * inner], &mut ws.inf_act[..t_tot * inner]);
            }
            sgemm_nn(t_tot, inner, d, 1.0, &ws.inf_act[..t_tot * inner], inner, ll.fc2[0].slice(&self.params), d, 1.0, &mut ws.inf_x[..t_tot * d], d);

            if top_k > 0 {
                let mr = ll.moe_router.expect("moe_router missing");
                sgemm_nn(t_tot, d, ns, 1.0, &ws.inf_ln[..t_tot * d], d, mr.slice(&self.params), ns, 0.0, &mut ws.inf_rlog[..t_tot * ns], ns);
                let rbias = &self.router_bias[li];
                let mut sel_e = [0usize; 64];
                let mut sel_w = [0.0f32; 64];
                for t in 0..t_tot {
                    let rl = &ws.inf_rlog[t * ns..(t + 1) * ns];
                    if c.moe_aux_free {
                        for e in 0..ns { ws.inf_rprob[e] = sigmoid_scalar(rl[e]); }
                    } else {
                        let mx = vec_max(rl);
                        let mut sum_e = 0.0f32;
                        for e in 0..ns {
                            let ev = fast_exp_scalar(rl[e] - mx);
                            ws.inf_rprob[e] = ev;
                            sum_e += ev;
                        }
                        let inv_s = 1.0 / sum_e;
                        for e in 0..ns { ws.inf_rprob[e] *= inv_s; }
                    }
                    let mut s_sum = 0.0f32;
                    for a in 0..top_k {
                        let mut be = 0;
                        let mut bp = f32::NEG_INFINITY;
                        for e in 0..ns {
                            let sc = if c.moe_aux_free { ws.inf_rprob[e] + rbias[e] } else { ws.inf_rprob[e] };
                            if !(0..a).any(|p| sel_e[p] == e) && sc > bp {
                                bp = sc;
                                be = e;
                            }
                        }
                        sel_e[a] = be;
                        sel_w[a] = ws.inf_rprob[be];
                        s_sum += ws.inf_rprob[be];
                    }
                    let inv_sel = 1.0 / (s_sum + 1e-8);
                    let xt = &ws.inf_ln[t * d..(t + 1) * d];
                    for a in 0..top_k {
                        let exp_i = sel_e[a] + 1;
                        let w = sel_w[a] * inv_sel;
                        sgemm_nn(1, d, inner, 1.0, xt, d, ll.fc1[exp_i].slice(&self.params), inner, 0.0, &mut ws.inf_h1[..inner], inner);
                        if use_relu2 {
                            relu2_fwd(&ws.inf_h1[..inner], &mut ws.inf_act[..inner]);
                        } else {
                            sgemm_nn(1, d, inner, 1.0, xt, d, ll.gate[exp_i].slice(&self.params), inner, 0.0, &mut ws.inf_gate[..inner], inner);
                            swiglu_fwd(&ws.inf_h1[..inner], &ws.inf_gate[..inner], &mut ws.inf_act[..inner]);
                        }
                        sgemm_nn(1, inner, d, w, &ws.inf_act[..inner], inner, ll.fc2[exp_i].slice(&self.params), d, 1.0, &mut ws.inf_x[t * d..(t + 1) * d], d);
                    }
                }
            }
        }

        rmsnorm_fwd(&ws.inf_x[..t_tot * d], self.layout.ln_f_gamma.map(|s| s.slice(&self.params)), &mut ws.inf_ln[..t_tot * d], &mut ws.inf_rstd[..t_tot], t_tot, d, c.eps_norm);
        if let Some(lm) = self.layout.lm_head {
            sgemm_nn(t_tot, d, v_size, 1.0, &ws.inf_ln[..t_tot * d], d, lm.slice(&self.params), v_size, 0.0, &mut ws.inf_logits[..t_tot * v_size], v_size);
        } else {
            sgemm_nt(t_tot, d, v_size, 1.0, &ws.inf_ln[..t_tot * d], d, wte, d, 0.0, &mut ws.inf_logits[..t_tot * v_size], v_size);
        }
        if c.logit_cap > 0.0 {
            let cap = c.logit_cap;
            let inv_cap = 1.0 / cap;
            for v in &mut ws.inf_logits[..t_tot * v_size] { *v = cap * (*v * inv_cap).tanh(); }
        }
        softmax_ce_fwd_only(&ws.inf_logits[..t_tot * v_size], targets, t_tot, v_size)
    }

    // ------------------------------------------------------------------
    // O(1)-PER-TOKEN KV-CACHE DECODE STEP (blazing fast CPU inference!)
    //   Returns logits slice [&[f32]] of length vocab_size inside ws.inf_logits
    // ------------------------------------------------------------------
    pub fn decode_step<'a>(
        &self,
        token: usize,
        pos: usize,
        kv_cache: &mut KvCache,
        ws: &'a mut Workspace,
    ) -> &'a [f32] {
        let c = &self.cfg;
        debug_assert!(pos < c.block_size);
        let d = c.n_embd;
        let nh = c.n_head;
        let nkvh = c.n_kv_head;
        let hd = c.head_dim();
        let half = hd / 2;
        let kv = c.kv_dim();
        let grp = c.group_size();
        let inner = c.inner_dim;
        let ns = c.n_sparse();
        let top_k = c.top_k;
        let v_size = c.vocab_size;
        let attn_scale = 1.0 / (hd as f32).sqrt();

        ws.inf_x.ensure_len(d);
        ws.inf_ln.ensure_len(d);
        ws.inf_rstd.ensure_len(nh);
        ws.inf_q.ensure_len(d);
        ws.inf_k.ensure_len(kv);
        ws.inf_v.ensure_len(kv);
        ws.inf_attn.ensure_len(d);
        ws.inf_proj.ensure_len(d);
        ws.inf_h1.ensure_len(inner);
        ws.inf_gate.ensure_len(inner);
        ws.inf_act.ensure_len(inner);
        ws.inf_rlog.ensure_len(ns);
        ws.inf_rprob.ensure_len(ns);
        ws.inf_logits.ensure_len(v_size);
        if !kv_cache.fused || grp > 64 {
            if ws.inf_scores.len() < c.block_size {
                ws.inf_scores.resize(c.block_size, 0.0);
            }
            if ws.inf_exps.len() < c.block_size {
                ws.inf_exps.resize(c.block_size, 0.0);
            }
        }

        let use_relu2 = c.is_relu2();
        let canon_k = c.canon_k;
        let attn_gate_mode = c.attn_gate;
        let wte = self.layout.wte.slice(&self.params);
        ws.inf_x[..d].copy_from_slice(&wte[token * d..(token + 1) * d]);
        if c.use_embed_norm {
            rmsnorm_fwd(&ws.inf_x[..d], self.layout.embed_norm_gamma.map(|s| s.slice(&self.params)), &mut ws.inf_proj[..d], &mut ws.inf_rstd[..1], 1, d, c.eps_norm);
            ws.inf_x[..d].copy_from_slice(&ws.inf_proj[..d]);
        }
        let cos_t = &self.rope_cos[pos * half..(pos + 1) * half];
        let sin_t = &self.rope_sin[pos * half..(pos + 1) * half];
        let seq_len_now = pos + 1;

        for li in 0..c.n_layer {
            let ll = &self.layout.layers[li];
            rmsnorm_fwd(&ws.inf_x[..d], ll.ln1_gamma.map(|s| s.slice(&self.params)), &mut ws.inf_ln[..d], &mut ws.inf_rstd[..1], 1, d, c.eps_norm);
            if let Some(cw1) = ll.canon1_w {
                ws.inf_canon_tmp.ensure_len(d);
                canon_conv_step(&ws.inf_ln[..d], cw1.slice(&self.params), &mut kv_cache.canon1_hist[li], &mut ws.inf_canon_tmp[..d], d, canon_k);
                ws.inf_ln[..d].copy_from_slice(&ws.inf_canon_tmp[..d]);
            }
            sgemm_nn(1, d, d, 1.0, &ws.inf_ln[..d], d, ll.wq.slice(&self.params), d, 0.0, &mut ws.inf_q[..d], d);
            sgemm_nn(1, d, kv, 1.0, &ws.inf_ln[..d], d, ll.wk.slice(&self.params), kv, 0.0, &mut ws.inf_k[..kv], kv);
            sgemm_nn(1, d, kv, 1.0, &ws.inf_ln[..d], d, ll.wv.slice(&self.params), kv, 0.0, &mut ws.inf_v[..kv], kv);

            if c.use_qk_norm {
                rmsnorm_fwd(&ws.inf_q[..d], ll.q_norm_gamma.map(|s| s.slice(&self.params)), &mut ws.inf_proj[..d], &mut ws.inf_rstd[..nh], nh, hd, c.eps_norm);
                ws.inf_q[..d].copy_from_slice(&ws.inf_proj[..d]);
                rmsnorm_fwd(&ws.inf_k[..kv], ll.k_norm_gamma.map(|s| s.slice(&self.params)), &mut ws.inf_proj[..kv], &mut ws.inf_rstd[..nkvh], nkvh, hd, c.eps_norm);
                ws.inf_k[..kv].copy_from_slice(&ws.inf_proj[..kv]);
            }

            rope_single_vec_inplace(&mut ws.inf_q[..d], nh, hd, cos_t, sin_t);
            rope_single_vec_inplace(&mut ws.inf_k[..kv], nkvh, hd, cos_t, sin_t);

            kv_cache.write_token(li, pos, &ws.inf_k[..kv], &ws.inf_v[..kv]);
            let num_k = seq_len_now;
            match (kv_cache.kind, kv_cache.fused && grp <= 64) {
                (KvCacheKind::F32, true) => {
                    let (kc, vc) = kv_cache.layer_f32(li);
                    fused_decode_attn_f32(&ws.inf_q[..d], kc, vc, kv, nh, nkvh, hd, num_k,
                                          attn_scale, &mut ws.inf_attn[..d]);
                }
                (KvCacheKind::F32, false) => {
                    let (kc, vc) = kv_cache.layer_f32(li);
                    legacy_decode_attn_f32(&ws.inf_q[..d], kc, vc, kv, nh, nkvh, hd, num_k,
                                           attn_scale, &mut ws.inf_scores, &mut ws.inf_exps,
                                           &mut ws.inf_attn[..d]);
                }
                (KvCacheKind::Q8, true) => {
                    let (kq, vq, ks, vs) = kv_cache.layer_q8(li);
                    fused_decode_attn_q8(&ws.inf_q[..d], kq, vq, ks, vs, kv, nh, nkvh, hd,
                                         num_k, attn_scale, &mut ws.inf_attn[..d]);
                }
                (KvCacheKind::Q8, false) => {
                    let (kq, vq, ks, vs) = kv_cache.layer_q8(li);
                    legacy_decode_attn_q8(&ws.inf_q[..d], kq, vq, ks, vs, kv, nh, nkvh, hd,
                                          num_k, attn_scale, &mut ws.inf_scores,
                                          &mut ws.inf_exps, &mut ws.inf_attn[..d]);
                }
            }

            if let (Some(gw), Some(gb)) = (ll.attn_gate_w, ll.attn_gate_b) {
                let gdim = if attn_gate_mode == 1 { nh } else { d };
                ws.inf_gate_log.ensure_len(gdim);
                ws.inf_gate_p.ensure_len(gdim);
                sgemm_nn(1, d, gdim, 1.0, &ws.inf_ln[..d], d, gw.slice(&self.params), gdim, 0.0, &mut ws.inf_gate_log[..gdim], gdim);
                ws.inf_proj[..d].copy_from_slice(&ws.inf_attn[..d]);
                attn_gate_fwd(
                    &ws.inf_proj[..d], &ws.inf_gate_log[..gdim], gb.slice(&self.params),
                    &mut ws.inf_gate_p[..gdim], &mut ws.inf_attn[..d],
                    1, d, nh, attn_gate_mode,
                );
            }

            sgemm_nn(1, d, d, 1.0, &ws.inf_attn[..d], d, ll.wo.slice(&self.params), d, 1.0, &mut ws.inf_x[..d], d);

            rmsnorm_fwd(&ws.inf_x[..d], ll.ln2_gamma.map(|s| s.slice(&self.params)), &mut ws.inf_ln[..d], &mut ws.inf_rstd[..1], 1, d, c.eps_norm);
            if let Some(cw2) = ll.canon2_w {
                ws.inf_canon_tmp.ensure_len(d);
                canon_conv_step(&ws.inf_ln[..d], cw2.slice(&self.params), &mut kv_cache.canon2_hist[li], &mut ws.inf_canon_tmp[..d], d, canon_k);
                ws.inf_ln[..d].copy_from_slice(&ws.inf_canon_tmp[..d]);
            }
            sgemm_nn(1, d, inner, 1.0, &ws.inf_ln[..d], d, ll.fc1[0].slice(&self.params), inner, 0.0, &mut ws.inf_h1[..inner], inner);
            if use_relu2 {
                relu2_fwd(&ws.inf_h1[..inner], &mut ws.inf_act[..inner]);
            } else {
                sgemm_nn(1, d, inner, 1.0, &ws.inf_ln[..d], d, ll.gate[0].slice(&self.params), inner, 0.0, &mut ws.inf_gate[..inner], inner);
                swiglu_fwd(&ws.inf_h1[..inner], &ws.inf_gate[..inner], &mut ws.inf_act[..inner]);
            }
            sgemm_nn(1, inner, d, 1.0, &ws.inf_act[..inner], inner, ll.fc2[0].slice(&self.params), d, 1.0, &mut ws.inf_x[..d], d);

            if top_k > 0 {
                let mr = ll.moe_router.expect("moe_router missing");
                sgemm_nn(1, d, ns, 1.0, &ws.inf_ln[..d], d, mr.slice(&self.params), ns, 0.0, &mut ws.inf_rlog[..ns], ns);
                let rbias = &self.router_bias[li];
                if c.moe_aux_free {
                    for e in 0..ns { ws.inf_rprob[e] = sigmoid_scalar(ws.inf_rlog[e]); }
                } else {
                    let mx = vec_max(&ws.inf_rlog[..ns]);
                    let mut sum_e = 0.0f32;
                    for e in 0..ns {
                        let ev = fast_exp_scalar(ws.inf_rlog[e] - mx);
                        ws.inf_rprob[e] = ev;
                        sum_e += ev;
                    }
                    let inv_s = 1.0 / sum_e;
                    for e in 0..ns { ws.inf_rprob[e] *= inv_s; }
                }
                let mut sel_e = [0usize; 64];
                let mut sel_w = [0.0f32; 64];
                let mut s_sum = 0.0f32;
                for a in 0..top_k {
                    let mut be = 0;
                    let mut bp = f32::NEG_INFINITY;
                    for e in 0..ns {
                        let sc = if c.moe_aux_free { ws.inf_rprob[e] + rbias[e] } else { ws.inf_rprob[e] };
                        if !(0..a).any(|p| sel_e[p] == e) && sc > bp {
                            bp = sc;
                            be = e;
                        }
                    }
                    sel_e[a] = be;
                    sel_w[a] = ws.inf_rprob[be];
                    s_sum += ws.inf_rprob[be];
                }
                let inv_sel = 1.0 / (s_sum + 1e-8);
                for a in 0..top_k {
                    let exp_i = sel_e[a] + 1;
                    let w = sel_w[a] * inv_sel;
                    sgemm_nn(1, d, inner, 1.0, &ws.inf_ln[..d], d, ll.fc1[exp_i].slice(&self.params), inner, 0.0, &mut ws.inf_h1[..inner], inner);
                    if use_relu2 {
                        relu2_fwd(&ws.inf_h1[..inner], &mut ws.inf_act[..inner]);
                    } else {
                        sgemm_nn(1, d, inner, 1.0, &ws.inf_ln[..d], d, ll.gate[exp_i].slice(&self.params), inner, 0.0, &mut ws.inf_gate[..inner], inner);
                        swiglu_fwd(&ws.inf_h1[..inner], &ws.inf_gate[..inner], &mut ws.inf_act[..inner]);
                    }
                    sgemm_nn(1, inner, d, w, &ws.inf_act[..inner], inner, ll.fc2[exp_i].slice(&self.params), d, 1.0, &mut ws.inf_x[..d], d);
                }
            }
        }
        kv_cache.len = seq_len_now;

        rmsnorm_fwd(&ws.inf_x[..d], self.layout.ln_f_gamma.map(|s| s.slice(&self.params)), &mut ws.inf_ln[..d], &mut ws.inf_rstd[..1], 1, d, c.eps_norm);
        if let Some(lm) = self.layout.lm_head {
            sgemm_nn(1, d, v_size, 1.0, &ws.inf_ln[..d], d, lm.slice(&self.params), v_size, 0.0, &mut ws.inf_logits[..v_size], v_size);
        } else {
            sgemm_nt(1, d, v_size, 1.0, &ws.inf_ln[..d], d, wte, d, 0.0, &mut ws.inf_logits[..v_size], v_size);
        }
        if c.logit_cap > 0.0 {
            let cap = c.logit_cap;
            let inv_cap = 1.0 / cap;
            for v in &mut ws.inf_logits[..v_size] { *v = cap * (*v * inv_cap).tanh(); }
        }
        &ws.inf_logits[..v_size]
    }

    // ------------------------------------------------------------------
    // CHUNKED PREFILL: batched forward over prompt chunks, writing K/V into
    // the cache. Weights are read once per chunk (not per token) and only
    // the last position's logits are computed. Falls back to decode_step
    // when canon conv is on (its ring-buffer state is per-token) or when
    // kv_cache.prefill_chunk <= 1 (A/B decode-only prefill).
    // Returns logits for the position after the last prefilled token.
    // ------------------------------------------------------------------
    pub fn prefill<'a>(
        &self,
        tokens: &[usize],
        start_pos: usize,
        kv_cache: &mut KvCache,
        ws: &'a mut Workspace,
    ) -> &'a [f32] {
        assert!(!tokens.is_empty(), "prefill: empty tokens");
        assert!(start_pos + tokens.len() <= self.cfg.block_size, "prefill exceeds block_size");
        if self.cfg.canon_k > 0 || kv_cache.prefill_chunk <= 1 {
            let mut last = start_pos;
            for (i, &tok) in tokens.iter().enumerate() {
                last = start_pos + i;
                let _ = self.decode_step(tok, last, kv_cache, ws);
            }
            let _ = last;
            return &ws.inf_logits[..self.cfg.vocab_size];
        }
        let chunk = kv_cache.prefill_chunk;
        let mut done = 0usize;
        while done < tokens.len() {
            let n = chunk.min(tokens.len() - done);
            let is_last = done + n == tokens.len();
            self.prefill_chunk_fwd(&tokens[done..done + n], start_pos + done, kv_cache, ws, is_last);
            done += n;
        }
        kv_cache.len = start_pos + tokens.len();
        &ws.inf_logits[..self.cfg.vocab_size]
    }

    fn prefill_chunk_fwd(
        &self,
        tokens: &[usize],
        start_pos: usize,
        kv_cache: &mut KvCache,
        ws: &mut Workspace,
        want_logits: bool,
    ) {
        let c = &self.cfg;
        let t_tot = tokens.len();
        let d = c.n_embd;
        let nh = c.n_head;
        let nkvh = c.n_kv_head;
        let hd = c.head_dim();
        let kv = c.kv_dim();
        let inner = c.inner_dim;
        let ns = c.n_sparse();
        let top_k = c.top_k;
        let v_size = c.vocab_size;
        let attn_scale = 1.0 / (hd as f32).sqrt();
        let use_relu2 = c.is_relu2();
        let attn_gate_mode = c.attn_gate;

        ws.pos_ids.resize(t_tot, 0);
        for i in 0..t_tot { ws.pos_ids[i] = start_pos + i; }
        ws.inf_x.ensure_len(t_tot * d);
        ws.inf_ln.ensure_len(t_tot * d);
        ws.inf_rstd.ensure_len(t_tot * nh);
        ws.inf_q.ensure_len(t_tot * d);
        ws.inf_k.ensure_len(t_tot * kv);
        ws.inf_v.ensure_len(t_tot * kv);
        ws.inf_attn.ensure_len(t_tot * d);
        ws.inf_proj.ensure_len(t_tot * d);
        ws.inf_h1.ensure_len(t_tot * inner);
        ws.inf_gate.ensure_len(t_tot * inner);
        ws.inf_act.ensure_len(t_tot * inner);
        ws.inf_rlog.ensure_len(t_tot * ns);
        ws.inf_rprob.ensure_len(ns);
        ws.inf_logits.ensure_len(v_size);
        ws.inf_eout.ensure_len(d);

        let wte = self.layout.wte.slice(&self.params);
        for (t, &tok) in tokens.iter().enumerate() {
            ws.inf_x[t * d..(t + 1) * d].copy_from_slice(&wte[tok * d..(tok + 1) * d]);
        }
        if c.use_embed_norm {
            rmsnorm_fwd(&ws.inf_x[..t_tot * d], self.layout.embed_norm_gamma.map(|s| s.slice(&self.params)), &mut ws.inf_proj[..t_tot * d], &mut ws.inf_rstd[..t_tot], t_tot, d, c.eps_norm);
            ws.inf_x[..t_tot * d].copy_from_slice(&ws.inf_proj[..t_tot * d]);
        }

        for li in 0..c.n_layer {
            let ll = &self.layout.layers[li];
            rmsnorm_fwd(&ws.inf_x[..t_tot * d], ll.ln1_gamma.map(|s| s.slice(&self.params)), &mut ws.inf_ln[..t_tot * d], &mut ws.inf_rstd[..t_tot], t_tot, d, c.eps_norm);
            sgemm_nn(t_tot, d, d, 1.0, &ws.inf_ln[..t_tot * d], d, ll.wq.slice(&self.params), d, 0.0, &mut ws.inf_q[..t_tot * d], d);
            sgemm_nn(t_tot, d, kv, 1.0, &ws.inf_ln[..t_tot * d], d, ll.wk.slice(&self.params), kv, 0.0, &mut ws.inf_k[..t_tot * kv], kv);
            sgemm_nn(t_tot, d, kv, 1.0, &ws.inf_ln[..t_tot * d], d, ll.wv.slice(&self.params), kv, 0.0, &mut ws.inf_v[..t_tot * kv], kv);
            if c.use_qk_norm {
                rmsnorm_fwd(&ws.inf_q[..t_tot * d], ll.q_norm_gamma.map(|s| s.slice(&self.params)), &mut ws.inf_proj[..t_tot * d], &mut ws.inf_rstd[..t_tot * nh], t_tot * nh, hd, c.eps_norm);
                ws.inf_q[..t_tot * d].copy_from_slice(&ws.inf_proj[..t_tot * d]);
                rmsnorm_fwd(&ws.inf_k[..t_tot * kv], ll.k_norm_gamma.map(|s| s.slice(&self.params)), &mut ws.inf_proj[..t_tot * kv], &mut ws.inf_rstd[..t_tot * nkvh], t_tot * nkvh, hd, c.eps_norm);
                ws.inf_k[..t_tot * kv].copy_from_slice(&ws.inf_proj[..t_tot * kv]);
            }
            rope_inplace_fwd(&mut ws.inf_q[..t_tot * d], t_tot, nh, hd, &ws.pos_ids, &self.rope_cos, &self.rope_sin);
            rope_inplace_fwd(&mut ws.inf_k[..t_tot * kv], t_tot, nkvh, hd, &ws.pos_ids, &self.rope_cos, &self.rope_sin);

            // Write chunk K/V into cache, then attend from cache (past + chunk).
            for t in 0..t_tot {
                kv_cache.write_token(li, start_pos + t,
                                     &ws.inf_k[t * kv..(t + 1) * kv],
                                     &ws.inf_v[t * kv..(t + 1) * kv]);
            }
            // f32 + sizeable chunk: GEMM-form attention (scores = Q K^T,
            // out = P V per head; causal mask in softmax). Else per-query
            // fused online softmax (also the q8-cache path).
            let gemm_attn = kv_cache.kind == KvCacheKind::F32 && t_tot >= 32
                && std::env::var("GPT_PREFILL_GEMM").map(|v| v != "0").unwrap_or(true);
            if gemm_attn {
                let num_k_max = start_pos + t_tot;
                if ws.inf_scores.len() < t_tot * num_k_max {
                    ws.inf_scores.resize(t_tot * num_k_max, 0.0);
                }
                let grp = nh / nkvh;
                for h in 0..nh {
                    let kvh = (h / grp) * hd;
                    {
                        let (kc, _) = kv_cache.layer_f32(li);
                        sgemm_nt(t_tot, hd, num_k_max, attn_scale,
                                 &ws.inf_q[h * hd..], d, &kc[kvh..], kv,
                                 0.0, &mut ws.inf_scores[..t_tot * num_k_max], num_k_max);
                    }
                    for t in 0..t_tot {
                        let valid = start_pos + t + 1;
                        let row = &mut ws.inf_scores[t * num_k_max..(t + 1) * num_k_max];
                        let mx = row[..valid].iter().fold(f32::NEG_INFINITY, |a, &x| a.max(x));
                        let mut sum_e = 0.0f32;
                        for j in 0..valid {
                            let e = fast_exp_scalar(row[j] - mx);
                            row[j] = e;
                            sum_e += e;
                        }
                        let inv = 1.0 / sum_e;
                        for j in 0..valid { row[j] *= inv; }
                        for j in valid..num_k_max { row[j] = 0.0; }
                    }
                    let (_, vc) = kv_cache.layer_f32(li);
                    sgemm_nn(t_tot, num_k_max, hd, 1.0,
                             &ws.inf_scores[..t_tot * num_k_max], num_k_max, &vc[kvh..], kv,
                             0.0, &mut ws.inf_attn[h * hd..], d);
                }
            } else {
                for t in 0..t_tot {
                    let num_k = start_pos + t + 1;
                    let (q_part, attn_part) = (&ws.inf_q[t * d..(t + 1) * d], &mut ws.inf_attn[t * d..(t + 1) * d]);
                    match kv_cache.kind {
                        KvCacheKind::F32 => {
                            let (kc, vc) = kv_cache.layer_f32(li);
                            fused_decode_attn_f32(q_part, kc, vc, kv, nh, nkvh, hd, num_k, attn_scale, attn_part);
                        }
                        KvCacheKind::Q8 => {
                            let (kq, vq, ks, vs) = kv_cache.layer_q8(li);
                            fused_decode_attn_q8(q_part, kq, vq, ks, vs, kv, nh, nkvh, hd, num_k, attn_scale, attn_part);
                        }
                    }
                }
            }

            if let (Some(gw), Some(gb)) = (ll.attn_gate_w, ll.attn_gate_b) {
                let gdim = if attn_gate_mode == 1 { nh } else { d };
                ws.inf_gate_log.ensure_len(t_tot * gdim);
                ws.inf_gate_p.ensure_len(t_tot * gdim);
                sgemm_nn(t_tot, d, gdim, 1.0, &ws.inf_ln[..t_tot * d], d, gw.slice(&self.params), gdim, 0.0, &mut ws.inf_gate_log[..t_tot * gdim], gdim);
                ws.inf_proj[..t_tot * d].copy_from_slice(&ws.inf_attn[..t_tot * d]);
                attn_gate_fwd(&ws.inf_proj[..t_tot * d], &ws.inf_gate_log[..t_tot * gdim], gb.slice(&self.params),
                              &mut ws.inf_gate_p[..t_tot * gdim], &mut ws.inf_attn[..t_tot * d],
                              t_tot, d, nh, attn_gate_mode);
            }
            sgemm_nn(t_tot, d, d, 1.0, &ws.inf_attn[..t_tot * d], d, ll.wo.slice(&self.params), d, 1.0, &mut ws.inf_x[..t_tot * d], d);

            rmsnorm_fwd(&ws.inf_x[..t_tot * d], ll.ln2_gamma.map(|s| s.slice(&self.params)), &mut ws.inf_ln[..t_tot * d], &mut ws.inf_rstd[..t_tot], t_tot, d, c.eps_norm);
            sgemm_nn(t_tot, d, inner, 1.0, &ws.inf_ln[..t_tot * d], d, ll.fc1[0].slice(&self.params), inner, 0.0, &mut ws.inf_h1[..t_tot * inner], inner);
            if use_relu2 {
                relu2_fwd(&ws.inf_h1[..t_tot * inner], &mut ws.inf_act[..t_tot * inner]);
            } else {
                sgemm_nn(t_tot, d, inner, 1.0, &ws.inf_ln[..t_tot * d], d, ll.gate[0].slice(&self.params), inner, 0.0, &mut ws.inf_gate[..t_tot * inner], inner);
                swiglu_fwd(&ws.inf_h1[..t_tot * inner], &ws.inf_gate[..t_tot * inner], &mut ws.inf_act[..t_tot * inner]);
            }
            sgemm_nn(t_tot, inner, d, 1.0, &ws.inf_act[..t_tot * inner], inner, ll.fc2[0].slice(&self.params), d, 1.0, &mut ws.inf_x[..t_tot * d], d);

            if top_k > 0 {
                let mr = ll.moe_router.expect("moe_router missing");
                sgemm_nn(t_tot, d, ns, 1.0, &ws.inf_ln[..t_tot * d], d, mr.slice(&self.params), ns, 0.0, &mut ws.inf_rlog[..t_tot * ns], ns);
                let rbias = &self.router_bias[li];
                let mut sel_e = [0usize; 64];
                let mut sel_w = [0.0f32; 64];
                for t in 0..t_tot {
                    let rl = &ws.inf_rlog[t * ns..(t + 1) * ns];
                    if c.moe_aux_free {
                        for e in 0..ns { ws.inf_rprob[e] = sigmoid_scalar(rl[e]); }
                    } else {
                        let mx = vec_max(rl);
                        let mut sum_e = 0.0f32;
                        for e in 0..ns {
                            let ev = fast_exp_scalar(rl[e] - mx);
                            ws.inf_rprob[e] = ev;
                            sum_e += ev;
                        }
                        let inv_s = 1.0 / sum_e;
                        for e in 0..ns { ws.inf_rprob[e] *= inv_s; }
                    }
                    let mut s_sum = 0.0f32;
                    for a in 0..top_k {
                        let mut be = 0;
                        let mut bp = f32::NEG_INFINITY;
                        for e in 0..ns {
                            let sc = if c.moe_aux_free { ws.inf_rprob[e] + rbias[e] } else { ws.inf_rprob[e] };
                            if !(0..a).any(|p| sel_e[p] == e) && sc > bp { bp = sc; be = e; }
                        }
                        sel_e[a] = be;
                        sel_w[a] = ws.inf_rprob[be];
                        s_sum += ws.inf_rprob[be];
                    }
                    let inv_sel = 1.0 / (s_sum + 1e-8);
                    let xt = &ws.inf_ln[t * d..(t + 1) * d];
                    for a in 0..top_k {
                        let exp_i = sel_e[a] + 1;
                        let w = sel_w[a] * inv_sel;
                        sgemm_nn(1, d, inner, 1.0, xt, d, ll.fc1[exp_i].slice(&self.params), inner, 0.0, &mut ws.inf_h1[..inner], inner);
                        if use_relu2 {
                            relu2_fwd(&ws.inf_h1[..inner], &mut ws.inf_act[..inner]);
                        } else {
                            sgemm_nn(1, d, inner, 1.0, xt, d, ll.gate[exp_i].slice(&self.params), inner, 0.0, &mut ws.inf_gate[..inner], inner);
                            swiglu_fwd(&ws.inf_h1[..inner], &ws.inf_gate[..inner], &mut ws.inf_act[..inner]);
                        }
                        sgemm_nn(1, inner, d, w, &ws.inf_act[..inner], inner, ll.fc2[exp_i].slice(&self.params), d, 1.0, &mut ws.inf_x[t * d..(t + 1) * d], d);
                    }
                }
            }
        }

        if want_logits {
            let last = t_tot - 1;
            rmsnorm_fwd(&ws.inf_x[last * d..(last + 1) * d], self.layout.ln_f_gamma.map(|s| s.slice(&self.params)), &mut ws.inf_ln[..d], &mut ws.inf_rstd[..1], 1, d, c.eps_norm);
            if let Some(lm) = self.layout.lm_head {
                sgemm_nn(1, d, v_size, 1.0, &ws.inf_ln[..d], d, lm.slice(&self.params), v_size, 0.0, &mut ws.inf_logits[..v_size], v_size);
            } else {
                sgemm_nt(1, d, v_size, 1.0, &ws.inf_ln[..d], d, wte, d, 0.0, &mut ws.inf_logits[..v_size], v_size);
            }
            if c.logit_cap > 0.0 {
                let cap = c.logit_cap;
                let inv_cap = 1.0 / cap;
                for v in &mut ws.inf_logits[..v_size] { *v = cap * (*v * inv_cap).tanh(); }
            }
        }
    }

    // ------------------------------------------------------------------
    // CHECKPOINT SAVE / LOAD (v2.0 + legacy v1.0-gpt reader!)
    // ------------------------------------------------------------------

    pub fn save_checkpoint(&self, fp: &str, meta: serde_json::Value, step: usize, opt: &AdamW) {
        let total = self.total_params();
        let mut param_data = Vec::with_capacity(total);
        let mut param_m = Vec::with_capacity(total);
        let mut param_v = Vec::with_capacity(total);
        for &(off, len, _) in &self.layout.wd_spans {
            param_data.extend_from_slice(&self.params[off..off + len]);
            param_m.extend_from_slice(&opt.m[off..off + len]);
            param_v.extend_from_slice(&opt.v[off..off + len]);
        }
        let is_v4 = self.cfg.is_v4() || !self.cfg.rope_is_default();
        let is_v3 = self.cfg.is_relu2() || self.cfg.moe_aux_free || self.cfg.logit_cap > 0.0 || self.cfg.n_experts == 1;
        let bytes = if is_v4 && !self.cfg.rope_is_default() {
            let cp = CheckpointV4 {
                version: "4.2-gpt".to_string(),
                metadata: Some(serde_json::to_string(&meta).unwrap_or_default()),
                optimizer_step: step,
                config: self.cfg.clone(),
                param_data,
                param_m,
                param_v,
                router_bias: self.router_bias.clone(),
            };
            bincode::serialize(&cp).unwrap()
        } else if is_v4 {
            // Default RoPE: keep exact 4.1 wire format for older builds.
            let cp = LegacyCheckpointV41 {
                version: "4.1-gpt".to_string(),
                metadata: Some(serde_json::to_string(&meta).unwrap_or_default()),
                optimizer_step: step,
                config: LegacyModelConfigV41::from(&self.cfg),
                param_data,
                param_m,
                param_v,
                router_bias: self.router_bias.clone(),
            };
            bincode::serialize(&cp).unwrap()
        } else if is_v3 {
            let c = &self.cfg;
            let cp = LegacyCheckpointV3 {
                version: "3.0-gpt".to_string(),
                metadata: Some(serde_json::to_string(&meta).unwrap_or_default()),
                optimizer_step: step,
                config: LegacyModelConfigV3 {
                    vocab_size: c.vocab_size, n_embd: c.n_embd, n_head: c.n_head, n_kv_head: c.n_kv_head,
                    n_layer: c.n_layer, block_size: c.block_size, n_experts: c.n_experts, top_k: c.top_k,
                    inner_dim: c.inner_dim, use_rmsnorm_gamma: c.use_rmsnorm_gamma, use_qk_norm: c.use_qk_norm,
                    tie_weights: c.tie_weights, router_grad: c.router_grad, aux_loss_weight: c.aux_loss_weight,
                    z_loss_weight: c.z_loss_weight, eps_norm: c.eps_norm, mlp_act: c.mlp_act.clone(),
                    use_value_residual: false, use_x0_residual: false,
                    moe_aux_free: c.moe_aux_free, logit_cap: c.logit_cap,
                },
                param_data,
                param_m,
                param_v,
                router_bias: self.router_bias.clone(),
            };
            bincode::serialize(&cp).unwrap()
        } else {
            let c = &self.cfg;
            let cp = LegacyCheckpointV2 {
                version: "2.0-gpt".to_string(),
                metadata: Some(serde_json::to_string(&meta).unwrap_or_default()),
                optimizer_step: step,
                config: LegacyModelConfigV2 {
                    vocab_size: c.vocab_size,
                    n_embd: c.n_embd,
                    n_head: c.n_head,
                    n_kv_head: c.n_kv_head,
                    n_layer: c.n_layer,
                    block_size: c.block_size,
                    n_experts: c.n_experts,
                    top_k: c.top_k,
                    inner_dim: c.inner_dim,
                    use_rmsnorm_gamma: c.use_rmsnorm_gamma,
                    use_qk_norm: c.use_qk_norm,
                    tie_weights: c.tie_weights,
                    router_grad: c.router_grad,
                    aux_loss_weight: c.aux_loss_weight,
                    z_loss_weight: c.z_loss_weight,
                    eps_norm: c.eps_norm,
                },
                param_data,
                param_m,
                param_v,
            };
            bincode::serialize(&cp).unwrap()
        };
        let ver = if is_v4 && !self.cfg.rope_is_default() { "4.2-gpt" } else if is_v4 { "4.1-gpt" } else if is_v3 { "3.0-gpt" } else { "2.0-gpt" };
        fs::write(fp, &bytes).unwrap();
        println!("Saved checkpoint to {} ({}, {:.2} MB)", fp, ver, bytes.len() as f64 / 1_048_576.0);
    }

    pub fn load_checkpoint_file(fp: &str, smart_init_unused: bool) -> (Self, AdamW, usize) {
        let bytes = fs::read(fp).unwrap_or_else(|e| panic!("Cannot read checkpoint {}: {}", fp, e));
        // Try current v4.2 first (config carries rope_scale/rope_interp)
        if let Ok(cp) = bincode::deserialize::<CheckpointV4>(&bytes) {
            if cp.version == "4.2-gpt" {
                let mut dummy_rng = rand::thread_rng();
                let mut model = GPT::new(cp.config.clone(), smart_init_unused, &mut dummy_rng);
                let mut opt = AdamW::new(model.layout.total, 0.001, 0.9, 0.95, 0.0);
                let mut src_off = 0usize;
                for &(off, len, _) in &model.layout.wd_spans {
                    model.params[off..off + len].copy_from_slice(&cp.param_data[src_off..src_off + len]);
                    opt.m[off..off + len].copy_from_slice(&cp.param_m[src_off..src_off + len]);
                    opt.v[off..off + len].copy_from_slice(&cp.param_v[src_off..src_off + len]);
                    src_off += len;
                }
                if cp.router_bias.len() == model.router_bias.len() {
                    for (dst, src) in model.router_bias.iter_mut().zip(cp.router_bias.iter()) {
                        if dst.len() == src.len() { dst.copy_from_slice(src); }
                    }
                }
                opt.t = cp.optimizer_step;
                println!(
                    "Loaded checkpoint {} (v4.2-gpt, {} params, step {}, {:.2} MB)",
                    fp, src_off, cp.optimizer_step, bytes.len() as f64 / 1_048_576.0
                );
                return (model, opt, cp.optimizer_step);
            }
        }
        // Legacy v4.1-gpt (pre-RoPE-scaling config): migrate with rope defaults.
        if let Ok(cp) = bincode::deserialize::<LegacyCheckpointV41>(&bytes) {
            if cp.version == "4.1-gpt" {
                let cfg = ModelConfig::from(&cp.config);
                let mut dummy_rng = rand::thread_rng();
                let mut model = GPT::new(cfg, smart_init_unused, &mut dummy_rng);
                let mut opt = AdamW::new(model.layout.total, 0.001, 0.9, 0.95, 0.0);
                let mut src_off = 0usize;
                for &(off, len, _) in &model.layout.wd_spans {
                    model.params[off..off + len].copy_from_slice(&cp.param_data[src_off..src_off + len]);
                    opt.m[off..off + len].copy_from_slice(&cp.param_m[src_off..src_off + len]);
                    opt.v[off..off + len].copy_from_slice(&cp.param_v[src_off..src_off + len]);
                    src_off += len;
                }
                if cp.router_bias.len() == model.router_bias.len() {
                    for (dst, src) in model.router_bias.iter_mut().zip(cp.router_bias.iter()) {
                        if dst.len() == src.len() { dst.copy_from_slice(src); }
                    }
                }
                opt.t = cp.optimizer_step;
                println!(
                    "Loaded checkpoint {} (v4.1-gpt migrated, {} params, step {}, {:.2} MB)",
                    fp, src_off, cp.optimizer_step, bytes.len() as f64 / 1_048_576.0
                );
                return (model, opt, cp.optimizer_step);
            }
        }

        // Legacy v4.0-gpt (pre-removal wire format): migrate if the removed
        // features were off, reject clearly if they were on.
        if let Ok(cp) = bincode::deserialize::<LegacyCheckpointV4>(&bytes) {
            if cp.version == "4.0-gpt" {
                let c = &cp.config;
                reject_removed_features(fp, c.use_value_residual, c.use_x0_residual, c.use_unet_skip, c.attn_window);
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
                let mut dummy_rng = rand::thread_rng();
                let mut model = GPT::new(cfg, smart_init_unused, &mut dummy_rng);
                let mut opt = AdamW::new(model.layout.total, 0.001, 0.9, 0.95, 0.0);
                let mut src_off = 0usize;
                for &(off, len, _) in &model.layout.wd_spans {
                    model.params[off..off + len].copy_from_slice(&cp.param_data[src_off..src_off + len]);
                    opt.m[off..off + len].copy_from_slice(&cp.param_m[src_off..src_off + len]);
                    opt.v[off..off + len].copy_from_slice(&cp.param_v[src_off..src_off + len]);
                    src_off += len;
                }
                if cp.router_bias.len() == model.router_bias.len() {
                    for (dst, src) in model.router_bias.iter_mut().zip(cp.router_bias.iter()) {
                        if dst.len() == src.len() { dst.copy_from_slice(src); }
                    }
                }
                opt.t = cp.optimizer_step;
                println!(
                    "Loaded checkpoint {} (v4.0-gpt migrated, {} params, step {}, {:.2} MB)",
                    fp, src_off, cp.optimizer_step, bytes.len() as f64 / 1_048_576.0
                );
                return (model, opt, cp.optimizer_step);
            }
        }
        // Try legacy v3.0-gpt
        if let Ok(cp) = bincode::deserialize::<LegacyCheckpointV3>(&bytes) {
            if cp.version == "3.0-gpt" {
                let c = &cp.config;
                reject_removed_features(fp, c.use_value_residual, c.use_x0_residual, false, 0);
                let cfg = ModelConfig {
                    vocab_size: c.vocab_size, n_embd: c.n_embd, n_head: c.n_head, n_kv_head: c.n_kv_head,
                    n_layer: c.n_layer, block_size: c.block_size, n_experts: c.n_experts, top_k: c.top_k,
                    inner_dim: c.inner_dim, use_rmsnorm_gamma: c.use_rmsnorm_gamma, use_qk_norm: c.use_qk_norm,
                    tie_weights: c.tie_weights, router_grad: c.router_grad, aux_loss_weight: c.aux_loss_weight,
                    z_loss_weight: c.z_loss_weight, eps_norm: c.eps_norm, mlp_act: c.mlp_act.clone(),
                    moe_aux_free: c.moe_aux_free, logit_cap: c.logit_cap,
                    canon_k: 0, attn_gate: 0, use_embed_norm: false, mtp_weight: 0.0, rope_scale: 1.0, rope_interp: false,
                };
                let mut dummy_rng = rand::thread_rng();
                let mut model = GPT::new(cfg, smart_init_unused, &mut dummy_rng);
                let mut opt = AdamW::new(model.layout.total, 0.001, 0.9, 0.95, 0.0);
                let mut src_off = 0usize;
                for &(off, len, _) in &model.layout.wd_spans {
                    model.params[off..off + len].copy_from_slice(&cp.param_data[src_off..src_off + len]);
                    opt.m[off..off + len].copy_from_slice(&cp.param_m[src_off..src_off + len]);
                    opt.v[off..off + len].copy_from_slice(&cp.param_v[src_off..src_off + len]);
                    src_off += len;
                }
                if cp.router_bias.len() == model.router_bias.len() {
                    for (dst, src) in model.router_bias.iter_mut().zip(cp.router_bias.iter()) {
                        if dst.len() == src.len() { dst.copy_from_slice(src); }
                    }
                }
                opt.t = cp.optimizer_step;
                println!(
                    "Loaded checkpoint {} (v3.0-gpt, {} params, step {}, {:.2} MB)",
                    fp, src_off, cp.optimizer_step, bytes.len() as f64 / 1_048_576.0
                );
                return (model, opt, cp.optimizer_step);
            }
        }
        // Try legacy v2.0-gpt (positional wire format without v3 fields)
        if let Ok(cp) = bincode::deserialize::<LegacyCheckpointV2>(&bytes) {
            if cp.version == "2.0-gpt" {
                let c = &cp.config;
                let cfg = ModelConfig {
                    vocab_size: c.vocab_size,
                    n_embd: c.n_embd,
                    n_head: c.n_head,
                    n_kv_head: c.n_kv_head,
                    n_layer: c.n_layer,
                    block_size: c.block_size,
                    n_experts: c.n_experts,
                    top_k: c.top_k,
                    inner_dim: c.inner_dim,
                    use_rmsnorm_gamma: c.use_rmsnorm_gamma,
                    use_qk_norm: c.use_qk_norm,
                    tie_weights: c.tie_weights,
                    router_grad: c.router_grad,
                    aux_loss_weight: c.aux_loss_weight,
                    z_loss_weight: c.z_loss_weight,
                    eps_norm: c.eps_norm,
                    mlp_act: "swiglu".to_string(),
                    moe_aux_free: false,
                    logit_cap: 0.0,
                    canon_k: 0,
                    attn_gate: 0,
                    use_embed_norm: false,
                    mtp_weight: 0.0, rope_scale: 1.0, rope_interp: false,
                };
                let mut dummy_rng = rand::thread_rng();
                let mut model = GPT::new(cfg, smart_init_unused, &mut dummy_rng);
                let mut opt = AdamW::new(model.layout.total, 0.001, 0.9, 0.95, 0.0);
                let mut src_off = 0usize;
                for &(off, len, _) in &model.layout.wd_spans {
                    model.params[off..off + len].copy_from_slice(&cp.param_data[src_off..src_off + len]);
                    opt.m[off..off + len].copy_from_slice(&cp.param_m[src_off..src_off + len]);
                    opt.v[off..off + len].copy_from_slice(&cp.param_v[src_off..src_off + len]);
                    src_off += len;
                }
                opt.t = cp.optimizer_step;
                println!(
                    "Loaded checkpoint {} (v2.0-gpt, {} params, step {}, {:.2} MB)",
                    fp, src_off, cp.optimizer_step, bytes.len() as f64 / 1_048_576.0
                );
                return (model, opt, cp.optimizer_step);
            }
        }
        // Fallback: legacy v1.0-gpt checkpoint!
        let cp: LegacyCheckpointV1 = bincode::deserialize(&bytes)
            .unwrap_or_else(|e| panic!("Unsupported checkpoint format in {}: {}", fp, e));
        let c = &cp.config;
        let cfg = ModelConfig {
            vocab_size: c.vocab_size,
            n_embd: c.n_embd,
            n_head: c.n_head,
            n_kv_head: c.n_kv_head,
            n_layer: c.n_layer,
            block_size: c.block_size,
            n_experts: c.n_experts,
            top_k: c.top_k,
            inner_dim: 4 * c.n_embd,
            use_rmsnorm_gamma: false,
            use_qk_norm: false,
            tie_weights: false,
            router_grad: true,
            aux_loss_weight: 0.01,
            z_loss_weight: 0.0,
            eps_norm: 1e-5,
            mlp_act: "swiglu".to_string(),
            moe_aux_free: false,
            logit_cap: 0.0,
            canon_k: 0,
            attn_gate: 0,
            use_embed_norm: false,
            mtp_weight: 0.0, rope_scale: 1.0, rope_interp: false,
        };
        let mut dummy_rng = rand::thread_rng();
        let mut model = GPT::new(cfg, false, &mut dummy_rng);
        let mut opt = AdamW::new(model.layout.total, 0.001, 0.85, 0.99, 0.0);
        let mut src_off = 0usize;
        for &(off, len, _) in &model.layout.wd_spans {
            model.params[off..off + len].copy_from_slice(&cp.param_data[src_off..src_off + len]);
            opt.m[off..off + len].copy_from_slice(&cp.param_m[src_off..src_off + len]);
            opt.v[off..off + len].copy_from_slice(&cp.param_v[src_off..src_off + len]);
            src_off += len;
        }
        opt.t = cp.optimizer_step;
        println!(
            "Loaded legacy checkpoint {} (v1.0-gpt, {} params, step {}, {:.2} MB)",
            fp, src_off, cp.optimizer_step, bytes.len() as f64 / 1_048_576.0
        );
        (model, opt, cp.optimizer_step)
    }
}

// ============================================================================
// VECTORIZED FUSED ADAMW OPTIMIZER
// ============================================================================

pub struct AdamW {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub t: usize,
    pub m: AlignedBuf,
    pub v: AlignedBuf,
}

impl AdamW {
    pub fn new(total_aligned_len: usize, lr: f32, beta1: f32, beta2: f32, wd: f32) -> Self {
        Self {
            lr,
            beta1,
            beta2,
            eps: 1e-8,
            weight_decay: wd,
            t: 0,
            m: AlignedBuf::zeros(total_aligned_len),
            v: AlignedBuf::zeros(total_aligned_len),
        }
    }

    pub fn update_router_biases(model: &mut GPT, layer_counts: &[Vec<usize>], gamma: f32) {
        if !model.cfg.moe_aux_free || model.cfg.top_k == 0 { return; }
        let ns = model.cfg.n_sparse();
        for li in 0..model.cfg.n_layer {
            let total: usize = layer_counts[li].iter().sum();
            if total == 0 { continue; }
            let target = total as f32 / ns as f32;
            let bias = &mut model.router_bias[li];
            for e in 0..ns {
                let err = target - layer_counts[li][e] as f32;
                if err > 0.0 { bias[e] += gamma; }
                else if err < 0.0 { bias[e] -= gamma; }
                bias[e] = bias[e].clamp(-2.0, 2.0);
            }
        }
    }

    pub fn step(&mut self, model: &mut GPT, lr_override: Option<f32>) {
        self.t += 1;
        let lr = lr_override.unwrap_or(self.lr);
        let t = self.t as f32;
        let bc1 = 1.0 - self.beta1.powf(t);
        let bc2 = 1.0 - self.beta2.powf(t);
        let sqrt_bc2 = bc2.sqrt();
        let step_size = lr * sqrt_bc2 / bc1;
        let eps_scaled = self.eps * sqrt_bc2;
        let wd_decay = 1.0 - lr * self.weight_decay;

        for &(off, len, apply_wd) in &model.layout.wd_spans {
            let wf = if apply_wd && self.weight_decay > 0.0 { wd_decay } else { 1.0 };
            adamw_update(
                &mut model.params[off..off + len],
                &model.grads[off..off + len],
                &mut self.m[off..off + len],
                &mut self.v[off..off + len],
                self.beta1,
                self.beta2,
                step_size,
                eps_scaled,
                wf,
            );
        }
    }

    pub fn step_muon(
        &mut self,
        model: &mut GPT,
        lr_adam: f32,
        lr_muon: f32,
        muon_beta: f32,
        ws_x: &mut Vec<f32>,
        ws_a: &mut Vec<f32>,
        ws_b: &mut Vec<f32>,
        ws_aa: &mut Vec<f32>,
        ws_nx: &mut Vec<f32>,
    ) {
        self.t += 1;
        let t = self.t as f32;
        let bc1 = 1.0 - self.beta1.powf(t);
        let bc2 = 1.0 - self.beta2.powf(t);
        let sqrt_bc2 = bc2.sqrt();
        let step_size = lr_adam * sqrt_bc2 / bc1;
        let eps_scaled = self.eps * sqrt_bc2;
        let wd_adam = 1.0 - lr_adam * self.weight_decay;
        let wd_muon = 1.0 - lr_muon * self.weight_decay;
        let weight_decay = self.weight_decay;

        // AdamW for non-Muon spans; collect Muon matrices (independent => parallelizable)
        let muon_mats = &model.layout.muon_mats;
        let mut mats: Vec<(usize, usize, usize, bool)> = Vec::with_capacity(muon_mats.len());
        let mut mi = 0usize;
        for &(off, len, apply_wd) in &model.layout.wd_spans {
            if mi < muon_mats.len() && muon_mats[mi].0 == off {
                let (_, rows, cols) = muon_mats[mi];
                mi += 1;
                mats.push((off, rows, cols, apply_wd));
            } else {
                let wf = if apply_wd && weight_decay > 0.0 { wd_adam } else { 1.0 };
                adamw_update(
                    &mut model.params[off..off + len],
                    &model.grads[off..off + len],
                    &mut self.m[off..off + len],
                    &mut self.v[off..off + len],
                    self.beta1, self.beta2, step_size, eps_scaled, wf,
                );
            }
        }

        // One Muon matrix update. Disjoint param/grad/momentum slices per matrix.
        #[allow(clippy::too_many_arguments)]
        fn muon_one(
            params: *mut f32, grads: *const f32, mom: *mut f32,
            off: usize, rows: usize, cols: usize, apply_wd: bool,
            lr_muon: f32, muon_beta: f32, wd_muon: f32, weight_decay: f32,
            ws: &mut (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>),
        ) {
            let len = rows * cols;
            let g = unsafe { std::slice::from_raw_parts(grads.add(off), len) };
            let mb = unsafe { std::slice::from_raw_parts_mut(mom.add(off), len) };
            if vec_sum_sq(g) == 0.0 && vec_sum_sq(mb) == 0.0 { return; }
            let transposed = rows > cols;
            let (r, c) = if transposed { (cols, rows) } else { (rows, cols) };
            let (ws_x, ws_a, ws_b, ws_aa, ws_nx) = ws;
            ws_x.resize(r * c, 0.0); ws_nx.resize(r * c, 0.0);
            ws_a.resize(r * r, 0.0); ws_aa.resize(r * r, 0.0); ws_b.resize(r * r, 0.0);
            if !transposed {
                for i in 0..len {
                    let m_new = muon_beta * mb[i] + g[i];
                    mb[i] = m_new;
                    ws_x[i] = g[i] + muon_beta * m_new;
                }
            } else {
                for i in 0..rows {
                    for j in 0..cols {
                        let idx = i * cols + j;
                        let m_new = muon_beta * mb[idx] + g[idx];
                        mb[idx] = m_new;
                        ws_x[j * rows + i] = g[idx] + muon_beta * m_new;
                    }
                }
            }
            let norm = vec_sum_sq(ws_x).sqrt();
            if norm < 1e-12 { return; }
            vec_scale_inplace(ws_x, 1.0 / (norm + 1e-7));
            // GPT_MUON_FUSED=1: fused symmetric NS kernel (measured slower than
            // register-blocked GEMMs at these sizes; kept for experimentation).
            static MUON_FUSED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *MUON_FUSED.get_or_init(|| std::env::var("GPT_MUON_FUSED").map(|v| v == "1").unwrap_or(false)) {
                muon_ns5(ws_x, ws_nx, ws_a, ws_aa, ws_b, r, c);
            } else {
                const A: f32 = 3.4445; const B: f32 = -4.7750; const C: f32 = 2.0315;
                for _ in 0..5 {
                    sgemm_nt(r, c, r, 1.0, ws_x, c, ws_x, c, 0.0, ws_a, r);
                    sgemm_nn(r, r, r, 1.0, ws_a, r, ws_a, r, 0.0, ws_aa, r);
                    for i in 0..r * r { ws_b[i] = B * ws_a[i] + C * ws_aa[i]; }
                    ws_nx.copy_from_slice(ws_x);
                    sgemm_nn(r, r, c, 1.0, ws_b, r, ws_x, c, A, ws_nx, c);
                    std::mem::swap(ws_x, ws_nx);
                }
            }
            let rms_scale = lr_muon * 0.2 * (rows.max(cols) as f32).sqrt();
            let wf = if apply_wd && weight_decay > 0.0 { wd_muon } else { 1.0 };
            let w = unsafe { std::slice::from_raw_parts_mut(params.add(off), len) };
            if !transposed {
                for i in 0..len { w[i] = wf * w[i] - rms_scale * ws_x[i]; }
            } else {
                for i in 0..rows {
                    for j in 0..cols {
                        w[i * cols + j] = wf * w[i * cols + j] - rms_scale * ws_x[j * rows + i];
                    }
                }
            }
        }

        static MUON_PAR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let par = *MUON_PAR.get_or_init(|| std::env::var("GPT_MUON_PAR").map(|v| v != "0").unwrap_or(true));
        if par && mats.len() > 8 {
            // Parallel across matrices (coarse tasks; per-matrix math unchanged).
            #[derive(Clone, Copy)]
            struct Ptrs(*mut f32, *const f32, *mut f32);
            unsafe impl Send for Ptrs {}
            unsafe impl Sync for Ptrs {}
            let ptrs = Ptrs(model.params.as_mut_ptr(), model.grads.as_ptr(), self.m.as_mut_ptr());
            use rayon::prelude::*;
            mats.par_iter().for_each(move |&(off, rows, cols, apply_wd)| {
                thread_local! {
                    static WS: std::cell::RefCell<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> =
                        const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())) };
                }
                let p = ptrs;
                WS.with(|ws| {
                    muon_one(p.0, p.1, p.2, off, rows, cols, apply_wd,
                             lr_muon, muon_beta, wd_muon, weight_decay, &mut ws.borrow_mut());
                });
            });
        } else {
            let mut ws = (std::mem::take(ws_x), std::mem::take(ws_a), std::mem::take(ws_b),
                          std::mem::take(ws_aa), std::mem::take(ws_nx));
            for &(off, rows, cols, apply_wd) in &mats {
                muon_one(model.params.as_mut_ptr(), model.grads.as_ptr(), self.m.as_mut_ptr(),
                         off, rows, cols, apply_wd, lr_muon, muon_beta, wd_muon, weight_decay, &mut ws);
            }
            *ws_x = ws.0; *ws_a = ws.1; *ws_b = ws.2; *ws_aa = ws.3; *ws_nx = ws.4;
        }
    }
}

fn fill_normal(dst: &mut [f32], scale: f32, rng: &mut impl Rng) {
    let mut i = 0;
    while i < dst.len() {
        let u1: f32 = rng.gen::<f32>().max(1e-10);
        let u2: f32 = rng.gen();
        let r = (-2.0 * u1.ln()).sqrt() * scale;
        let theta = 2.0 * std::f32::consts::PI * u2;
        dst[i] = r * theta.cos();
        if i + 1 < dst.len() {
            dst[i + 1] = r * theta.sin();
        }
        i += 2;
    }
}

// ============================================================================
// FINITE-DIFFERENCE GRADIENT CHECK + KV-CACHE EQUIVALENCE TESTS
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn test_grad_check_all_params_and_router() {
        let mut rng = StdRng::seed_from_u64(42);
        let cfg = ModelConfig {
            vocab_size: 17,
            n_embd: 8,
            n_head: 2,
            n_kv_head: 1,
            n_layer: 2,
            block_size: 8,
            n_experts: 4,
            top_k: 2,
            inner_dim: 16,
            use_rmsnorm_gamma: true,
            use_qk_norm: true,
            tie_weights: false,
            router_grad: true,
            aux_loss_weight: 0.05,
            z_loss_weight: 0.01,
            eps_norm: 1e-5,
            mlp_act: "swiglu".to_string(),
            moe_aux_free: false,
            logit_cap: 0.0,
            canon_k: 0,
            attn_gate: 0,
            use_embed_norm: false,
            mtp_weight: 0.0, rope_scale: 1.0, rope_interp: false,
        };
        let mut model = GPT::new(cfg.clone(), true, &mut rng);
        // Slightly larger weights so gradients aren't tiny
        for x in model.params.iter_mut() {
            *x *= 2.0;
        }
        let mut ws = Workspace::new(&cfg);
        let inputs = vec![1, 5, 3, 2, 9, 4, 7];
        let targets = vec![5, 3, 2, 8, 4, 7, 1];
        let offsets = vec![0, 4, 7]; // 2 ragged packed docs!

        // Analytic backward
        model.zero_grad();
        let _loss = model.forward_backward(&inputs, &targets, &offsets, &mut ws, 1.0);

        // Compute exact loss including aux + z using forward_backward in scratch clone
        let eval_total = |m: &mut GPT| -> f32 {
            let mut w2 = Workspace::new(&cfg);
            m.zero_grad();
            m.forward_backward(&inputs, &targets, &offsets, &mut w2, 1.0).total_loss
        };

        let eps = 1e-3f32;
        let mut checked = 0usize;
        let mut max_rel = 0.0f32;
        let mut worst = String::new();

        // Check sample of parameters across EVERY span (including gammas, qk-norm, router, experts, wte, lm_head)
        for (si, &(off, len, _)) in model.layout.wd_spans.iter().enumerate() {
            let stride = (len / 4).max(1);
            let mut j = 0;
            while j < len {
                let idx = off + j;
                let analytic = model.grads[idx];
                let orig = model.params[idx];

                let mut m_copy = GPT {
                    cfg: model.cfg.clone(),
                    layout: model.layout.clone(),
                    params: model.params.clone(),
                    grads: AlignedBuf::zeros(model.layout.total),
                    rope_cos: model.rope_cos.clone(),
                    rope_sin: model.rope_sin.clone(),
                    router_bias: model.router_bias.clone(),
                };
                m_copy.params[idx] = orig + eps;
                let lp = eval_total(&mut m_copy);
                m_copy.params[idx] = orig - eps;
                let lm = eval_total(&mut m_copy);
                let num = (lp - lm) / (2.0 * eps);

                let denom = analytic.abs().max(num.abs()).max(1e-3);
                let rel = (analytic - num).abs() / denom;
                // Finite diff across top-k routing boundary can jump if perturbation flips top-k
                if rel > max_rel && (analytic - num).abs() > 5e-4 {
                    max_rel = rel;
                    worst = format!("span={} j={} analytic={} num={} rel={}", si, j, analytic, num, rel);
                }
                checked += 1;
                j += stride;
            }
        }
        assert!(
            max_rel < 0.05,
            "Grad check failed ({} checked)! Worst: {}",
            checked,
            worst
        );
    }

    #[test]
    fn test_grad_check_v3_relu2_auxfree_cap() {
        let mut rng = StdRng::seed_from_u64(1337);
        let cfg = ModelConfig {
            vocab_size: 13,
            n_embd: 8,
            n_head: 2,
            n_kv_head: 1,
            n_layer: 2,
            block_size: 6,
            n_experts: 4,
            top_k: 2,
            inner_dim: 16,
            use_rmsnorm_gamma: true,
            use_qk_norm: true,
            tie_weights: true,
            router_grad: true,
            aux_loss_weight: 0.0,
            z_loss_weight: 0.01,
            eps_norm: 1e-5,
            mlp_act: "relu2".to_string(),
            moe_aux_free: true,
            logit_cap: 10.0,
            canon_k: 0,
            attn_gate: 0,
            use_embed_norm: false,
            mtp_weight: 0.0, rope_scale: 1.0, rope_interp: false,
        };
        let mut model = GPT::new(cfg.clone(), true, &mut rng);
        for x in model.params.iter_mut() {
            if *x != 0.0 && *x != 1.0 && *x != -2.0 { *x *= 2.0; }
        }
        let mut ws = Workspace::new(&cfg);
        let inputs = vec![1, 4, 2, 7, 3, 5];
        let targets = vec![4, 2, 7, 3, 5, 8];
        let offsets = vec![0, 6];
        model.zero_grad();
        let _ = model.forward_backward(&inputs, &targets, &offsets, &mut ws, 1.0);
        let eval_total = |m: &mut GPT| -> f32 {
            let mut w2 = Workspace::new(&cfg);
            m.zero_grad();
            m.forward_backward(&inputs, &targets, &offsets, &mut w2, 1.0).total_loss
        };
        let eps = 1e-3f32;
        let mut max_rel = 0.0f32;
        let mut worst = String::new();
        for (si, &(off, len, _)) in model.layout.wd_spans.iter().enumerate() {
            let stride = (len / 4).max(1);
            let mut j = 0;
            while j < len {
                let idx = off + j;
                let analytic = model.grads[idx];
                let mut m_copy = GPT {
                    cfg: model.cfg.clone(),
                    layout: model.layout.clone(),
                    params: model.params.clone(),
                    grads: AlignedBuf::zeros(model.layout.total),
                    rope_cos: model.rope_cos.clone(),
                    rope_sin: model.rope_sin.clone(),
                    router_bias: model.router_bias.clone(),
                };
                m_copy.params[idx] += eps;
                let lp = eval_total(&mut m_copy);
                m_copy.params[idx] -= 2.0 * eps;
                let lm = eval_total(&mut m_copy);
                let num = (lp - lm) / (2.0 * eps);
                let denom = analytic.abs().max(num.abs()).max(1e-3);
                let rel = (analytic - num).abs() / denom;
                if rel > max_rel && (analytic - num).abs() > 5e-4 {
                    max_rel = rel;
                    worst = format!("v3 span={} j={} analytic={} num={} rel={}", si, j, analytic, num, rel);
                }
                j += stride;
            }
        }
        assert!(max_rel < 0.05, "v3 grad check failed! {}", worst);
    }

    #[test]
    fn test_grad_check_tied_weights() {
        let mut rng = StdRng::seed_from_u64(7);
        let cfg = ModelConfig {
            vocab_size: 13,
            n_embd: 8,
            n_head: 2,
            n_kv_head: 2,
            n_layer: 1,
            block_size: 6,
            n_experts: 3,
            top_k: 1,
            inner_dim: 16,
            use_rmsnorm_gamma: true,
            use_qk_norm: false,
            tie_weights: true,
            router_grad: true,
            aux_loss_weight: 0.0,
            z_loss_weight: 0.0,
            eps_norm: 1e-5,
            mlp_act: "swiglu".to_string(),
            moe_aux_free: false,
            logit_cap: 0.0,
            canon_k: 0,
            attn_gate: 0,
            use_embed_norm: false,
            mtp_weight: 0.0, rope_scale: 1.0, rope_interp: false,
        };
        let mut model = GPT::new(cfg.clone(), true, &mut rng);
        for x in model.params.iter_mut() { *x *= 2.0; }
        let mut ws = Workspace::new(&cfg);
        let inputs = vec![0, 3, 2, 11];
        let targets = vec![3, 2, 11, 5];
        let offsets = vec![0, 4];

        model.zero_grad();
        let _ = model.forward_backward(&inputs, &targets, &offsets, &mut ws, 1.0);
        let eps = 1e-3f32;
        // Specifically verify wte (tied with lm_head!)
        for j in (0..cfg.vocab_size * cfg.n_embd).step_by(7) {
            let idx = model.layout.wte.off + j;
            let analytic = model.grads[idx];
            let orig = model.params[idx];
            let mut m2 = GPT {
                cfg: model.cfg.clone(),
                layout: model.layout.clone(),
                params: model.params.clone(),
                grads: AlignedBuf::zeros(model.layout.total),
                rope_cos: model.rope_cos.clone(),
                rope_sin: model.rope_sin.clone(),
                router_bias: model.router_bias.clone(),
            };
            let mut w2 = Workspace::new(&cfg);
            m2.params[idx] = orig + eps;
            let lp = m2.eval_loss_batch(&inputs, &targets, &offsets, &mut w2) / inputs.len() as f32;
            m2.params[idx] = orig - eps;
            let lm = m2.eval_loss_batch(&inputs, &targets, &offsets, &mut w2) / inputs.len() as f32;
            let num = (lp - lm) / (2.0 * eps);
            let rel = (analytic - num).abs() / analytic.abs().max(num.abs()).max(1e-3);
            assert!(rel < 0.03, "tied wte j={}: analytic={} num={} rel={}", j, analytic, num, rel);
        }
    }

    #[test]
    fn test_kv_cache_matches_full_eval() {
        let mut rng = StdRng::seed_from_u64(99);
        let cfg = ModelConfig {
            vocab_size: 20,
            n_embd: 16,
            n_head: 4,
            n_kv_head: 2,
            n_layer: 2,
            block_size: 16,
            n_experts: 4,
            top_k: 2,
            inner_dim: 32,
            use_rmsnorm_gamma: true,
            use_qk_norm: true,
            tie_weights: true,
            router_grad: true,
            aux_loss_weight: 0.01,
            z_loss_weight: 0.0,
            eps_norm: 1e-5,
            mlp_act: "swiglu".to_string(),
            moe_aux_free: false,
            logit_cap: 0.0,
            canon_k: 0,
            attn_gate: 0,
            use_embed_norm: false,
            mtp_weight: 0.0, rope_scale: 1.0, rope_interp: false,
        };
        let model = GPT::new(cfg.clone(), true, &mut rng);
        let mut ws = Workspace::new(&cfg);
        let mut kv = KvCache::new(&cfg);

        let seq = vec![0, 5, 12, 3, 9, 17, 2];
        let tgt = vec![5, 12, 3, 9, 17, 2, 1];
        let eval_sum = model.eval_loss_batch(&seq, &tgt, &[0, seq.len()], &mut ws);

        // Compute exact same CE loss step-by-step via KV-cache decode_step!
        kv.clear();
        let mut kv_sum = 0.0f32;
        for (pos, (&tok, &target)) in seq.iter().zip(tgt.iter()).enumerate() {
            let logits = model.decode_step(tok, pos, &mut kv, &mut ws);
            let mx = vec_max(logits);
            let sum_e: f32 = logits.iter().map(|&l| (l - mx).exp()).sum();
            kv_sum += sum_e.ln() + mx - logits[target];
        }
        assert!(
            (eval_sum - kv_sum).abs() < 1e-4,
            "KV cache mismatch: eval={} kv={}",
            eval_sum,
            kv_sum
        );
    }

    #[test]
    fn test_grad_check_v4_all_features() {
        for &gate_mode in &[1u8, 2u8] {
            let mut rng = StdRng::seed_from_u64(2026 + gate_mode as u64);
            let cfg = ModelConfig {
                vocab_size: 13,
                n_embd: 8,
                n_head: 2,
                n_kv_head: 1,
                n_layer: 4,
                block_size: 6,
                n_experts: 1,
                top_k: 0,
                inner_dim: 16,
                use_rmsnorm_gamma: true,
                use_qk_norm: true,
                tie_weights: true,
                router_grad: true,
                aux_loss_weight: 0.0,
                z_loss_weight: 0.0,
                eps_norm: 1e-5,
                mlp_act: "relu2".to_string(),
                moe_aux_free: false,
                logit_cap: 15.0,
                canon_k: 3,
                attn_gate: gate_mode,
                    use_embed_norm: true,
                mtp_weight: 0.3, rope_scale: 1.0, rope_interp: false,
            };
            let mut model = GPT::new(cfg.clone(), true, &mut rng);
            // Perturb zero-init params so all paths receive non-zero grads
            for l in &model.layout.layers {
                if let Some(s) = l.canon1_w { for v in s.slice_mut(&mut model.params) { *v = rng.gen_range(-0.15..0.15); } }
                if let Some(s) = l.canon2_w { for v in s.slice_mut(&mut model.params) { *v = rng.gen_range(-0.15..0.15); } }
            }
            let mut ws = Workspace::new(&cfg);
            let inputs = vec![1, 4, 2, 7, 3, 5, 9, 2, 6];
            let targets = vec![4, 2, 7, 3, 5, 8, 2, 6, 1];
            let offsets = vec![0, 5, 9];
            model.zero_grad();
            let _ = model.forward_backward(&inputs, &targets, &offsets, &mut ws, 1.0);
            let eval_total = |m: &mut GPT| -> f32 {
                let mut w2 = Workspace::new(&cfg);
                m.zero_grad();
                m.forward_backward(&inputs, &targets, &offsets, &mut w2, 1.0).total_loss
            };
            let eps = 1e-3f32;
            let mut max_rel = 0.0f32;
            let mut worst = String::new();
            for (si, &(off, len, _)) in model.layout.wd_spans.iter().enumerate() {
                let stride = (len / 3).max(1);
                let mut j = 0;
                while j < len {
                    let idx = off + j;
                    let analytic = model.grads[idx];
                    let mut m_copy = GPT {
                        cfg: model.cfg.clone(),
                        layout: model.layout.clone(),
                        params: model.params.clone(),
                        grads: AlignedBuf::zeros(model.layout.total),
                        rope_cos: model.rope_cos.clone(),
                        rope_sin: model.rope_sin.clone(),
                        router_bias: model.router_bias.clone(),
                    };
                    m_copy.params[idx] += eps;
                    let lp = eval_total(&mut m_copy);
                    m_copy.params[idx] -= 2.0 * eps;
                    let lm = eval_total(&mut m_copy);
                    let num = (lp - lm) / (2.0 * eps);
                    let denom = analytic.abs().max(num.abs()).max(1e-3);
                    let rel = (analytic - num).abs() / denom;
                    if rel > max_rel && (analytic - num).abs() > 5e-4 {
                        max_rel = rel;
                        worst = format!("v4 gate={gate_mode} span={si} j={j} analytic={analytic} num={num} rel={rel}");
                    }
                    j += stride;
                }
            }
            assert!(max_rel < 0.05, "v4 grad check failed! {}", worst);

            // Also verify KV-cache decode_step matches eval_loss_batch exactly for v4!
            let mut kv = KvCache::new(&cfg);
            let mut w_ev = Workspace::new(&cfg);
            let mut w_dec = Workspace::new(&cfg);
            let full_loss = model.eval_loss_batch(&inputs[..5], &targets[..5], &[0, 5], &mut w_ev);
            kv.clear();
            let mut dec_loss = 0.0f32;
            for p in 0..5 {
                let logits = model.decode_step(inputs[p], p, &mut kv, &mut w_dec);
                let mx = vec_max(logits);
                let se: f32 = logits.iter().map(|&l| fast_exp_scalar(l - mx)).sum();
                dec_loss += (se.ln() + mx) - logits[targets[p]];
            }
            assert!(
                (full_loss - dec_loss).abs() < 1e-3,
                "v4 gate={gate_mode} KV-cache mismatch: full={full_loss} dec={dec_loss}"
            );
        }
    }

    fn ctx_test_cfg() -> ModelConfig {
        ModelConfig {
            vocab_size: 32, n_embd: 96, n_head: 4, n_kv_head: 2, n_layer: 2,
            block_size: 64, n_experts: 1, top_k: 0, inner_dim: 768,
            use_rmsnorm_gamma: true, use_qk_norm: true, tie_weights: true,
            router_grad: true, aux_loss_weight: 0.0, z_loss_weight: 0.0,
            eps_norm: 1e-5, mlp_act: "swiglu".to_string(), moe_aux_free: false,
            logit_cap: 0.0, canon_k: 0, attn_gate: 0, use_embed_norm: true,
            mtp_weight: 0.0, rope_scale: 1.0, rope_interp: false,
        }
    }

    #[test]
    fn test_fused_vs_legacy_and_q8_kv_decode() {
        use rand::SeedableRng;
        let cfg = ctx_test_cfg();
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let model = GPT::new(cfg.clone(), true, &mut rng);
        let toks: Vec<usize> = (0..40).map(|i| (i * 7 + 3) % 32).collect();
        let run = |kind: KvCacheKind, fused: bool| -> Vec<f32> {
            let mut kv = KvCache::new_with(&cfg, kind);
            kv.fused = fused;
            let mut ws = Workspace::new(&cfg);
            let mut last = Vec::new();
            for (pos, &t) in toks.iter().enumerate() {
                last = model.decode_step(t, pos, &mut kv, &mut ws).to_vec();
            }
            assert_eq!(kv.memory_bytes(), kv_cache_bytes(&cfg, kind));
            last
        };
        let legacy = run(KvCacheKind::F32, false);
        let fused = run(KvCacheKind::F32, true);
        let max_d = legacy.iter().zip(&fused).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_d < 1e-4, "fused vs legacy logit drift {max_d}");
        let q8 = run(KvCacheKind::Q8, true);
        let q8_legacy = run(KvCacheKind::Q8, false);
        let max_d8 = q8.iter().zip(&q8_legacy).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_d8 < 1e-4, "q8 fused vs legacy drift {max_d8}");
        let drift = legacy.iter().zip(&q8).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(drift < 0.05, "q8 KV logit drift too large {drift}");
        assert!(kv_cache_bytes(&cfg, KvCacheKind::Q8) < kv_cache_bytes(&cfg, KvCacheKind::F32) / 3);
    }

    #[test]
    fn test_prefill_matches_decode() {
        use rand::SeedableRng;
        let cfg = ctx_test_cfg();
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        let model = GPT::new(cfg.clone(), true, &mut rng);
        let toks: Vec<usize> = (0..37).map(|i| (i * 5 + 1) % 32).collect();
        for kind in [KvCacheKind::F32, KvCacheKind::Q8] {
            let mut kv1 = KvCache::new_with(&cfg, kind);
            let mut ws1 = Workspace::new(&cfg);
            let mut last = Vec::new();
            for (pos, &t) in toks.iter().enumerate() {
                last = model.decode_step(t, pos, &mut kv1, &mut ws1).to_vec();
            }
            let mut kv2 = KvCache::new_with(&cfg, kind);
            kv2.prefill_chunk = 64; // >=32: exercises GEMM-form prefill attention (f32)
            let mut ws2 = Workspace::new(&cfg);
            let pre = model.prefill(&toks, 0, &mut kv2, &mut ws2).to_vec();
            let max_d = last.iter().zip(&pre).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_d < 1e-3, "prefill vs decode ({kind:?}) drift {max_d}");
            assert_eq!(kv2.len, toks.len());
            // Continue decoding after prefill: must match decode-only continuation.
            let a = model.decode_step(9, toks.len(), &mut kv1, &mut ws1).to_vec();
            let b = model.decode_step(9, toks.len(), &mut kv2, &mut ws2).to_vec();
            let max_d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            assert!(max_d < 1e-3, "post-prefill decode ({kind:?}) drift {max_d}");
        }
    }

    #[test]
    fn test_rope_scaling_tables() {
        let mut cfg = ctx_test_cfg();
        cfg.block_size = 4096;
        let (cos1, _) = build_rope_tables(&cfg);
        assert_eq!(cos1.len(), 4096 * 12);
        // NTK-aware: theta grows with scale; tables differ at large positions.
        cfg.rope_scale = 8.0;
        assert!(cfg.rope_theta() > 10000.0);
        let (cos_ntk, _) = build_rope_tables(&cfg);
        assert!((cos1[4000 * 12 + 11] - cos_ntk[4000 * 12 + 11]).abs() > 1e-3);
        // Position interpolation: pos 4096/scale=512 table row equals unscaled 512.
        cfg.rope_interp = true;
        let (cos_pi, sin_pi) = build_rope_tables(&cfg);
        let (_, sin1) = build_rope_tables(&ModelConfig { rope_scale: 1.0, rope_interp: false, ..cfg.clone() });
        for i in 0..12 {
            assert!((cos_pi[4088 * 12 + i] - cos1[511 * 12 + i]).abs() < 1e-6);
            let _ = sin_pi[i] + sin1[i];
        }
    }
}
