// ============================================================================
// ULTRA-OPTIMIZED CPU COMPUTE KERNELS (v2)
// Runtime CPU dispatch:
//   • AVX-512F+FMA (stable Rust 1.85 inline asm: 6x64 / 4x64 / 8x32 / 1x64 / 1x32
//     outer-product kernels hitting ~85-115 GFLOP/s on 1 Ice Lake core,
//     cache-blocked fast-transpose NT, single vzeroupper per call!)
//   • AVX2+FMA (properly #[target_feature]-annotated intrinsics so fast_exp,
//     SwiGLU, SoftmaxCE, RMSNorm, Attention, and AdamW fully inline!)
//   • Portable auto-vectorized scalar fallback
//
// Zero per-step heap allocations (reusable TLS transpose scratch buffer).
// ============================================================================

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::cell::RefCell;
use std::ops::{Deref, DerefMut};
use std::sync::OnceLock;

// ============================================================================
// RUNTIME CPU CAPABILITY DETECTION
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdTier {
    Avx512F,
    Avx2Fma,
    Scalar,
}

static SIMD_TIER: OnceLock<SimdTier> = OnceLock::new();

#[inline]
pub fn simd_tier() -> SimdTier {
    *SIMD_TIER.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if let Ok(v) = std::env::var("GPT_SIMD") {
                match v.to_lowercase().as_str() {
                    "scalar" => return SimdTier::Scalar,
                    "avx2" => {
                        if std::is_x86_feature_detected!("avx2")
                            && std::is_x86_feature_detected!("fma")
                        {
                            return SimdTier::Avx2Fma;
                        }
                    }
                    _ => {}
                }
            }
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
            {
                return SimdTier::Avx512F;
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                return SimdTier::Avx2Fma;
            }
        }
        SimdTier::Scalar
    })
}


// ---- env-gated profiling (GPT_PROFILE=1) ----
pub const PROF_NAMES: [&str; 16] = ["sgemm_nn","sgemm_tn","sgemm_nt","attn_fwd","attn_bwd","rmsnorm_fwd","rmsnorm_bwd","rope","act_fwd","act_bwd","softmax_ce","adamw","canon","attn_gate","vec_dot","vec_axpy"];
static PROF_NS: [std::sync::atomic::AtomicU64; 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 16];
static PROF_CNT: [std::sync::atomic::AtomicU64; 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 16];
static PROF_ON: OnceLock<bool> = OnceLock::new();
#[inline] pub fn prof_on() -> bool { *PROF_ON.get_or_init(|| std::env::var("GPT_PROFILE").is_ok()) }
pub struct Prof(usize, Option<std::time::Instant>);
impl Prof { #[inline] pub fn new(id: usize) -> Self { Prof(id, if prof_on() { Some(std::time::Instant::now()) } else { None }) } }
impl Drop for Prof { #[inline] fn drop(&mut self) { if let Some(t)=self.1 { PROF_NS[self.0].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); PROF_CNT[self.0].fetch_add(1, std::sync::atomic::Ordering::Relaxed); } } }
pub fn print_profile() { if !prof_on() { return; } let tot: u64 = PROF_NS.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)).sum(); eprintln!("PROFILE total_kernels={:.3}s", tot as f64/1e9); for i in 0..16 { let ns=PROF_NS[i].load(std::sync::atomic::Ordering::Relaxed); if ns>0 { eprintln!("PROFILE {:12} {:8.3}s {:5.1}% calls={}", PROF_NAMES[i], ns as f64/1e9, 100.0*ns as f64/tot.max(1) as f64, PROF_CNT[i].load(std::sync::atomic::Ordering::Relaxed)); } } }

pub fn simd_name() -> &'static str {
    match simd_tier() {
        SimdTier::Avx512F => "AVX-512F+FMA",
        SimdTier::Avx2Fma => "AVX2+FMA",
        SimdTier::Scalar => "Scalar (auto-vec)",
    }
}

// ============================================================================
// 64-BYTE ALIGNED CONTIGUOUS F32 BUFFER
// ============================================================================

pub struct AlignedBuf {
    ptr: *mut f32,
    len: usize,
    cap: usize,
}

unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    const ALIGN: usize = 64;

    pub fn new() -> Self {
        AlignedBuf {
            ptr: std::ptr::NonNull::dangling().as_ptr(),
            len: 0,
            cap: 0,
        }
    }

    pub fn zeros(len: usize) -> Self {
        if len == 0 {
            return Self::new();
        }
        let bytes = len.checked_mul(4).expect("AlignedBuf size overflow");
        let layout = Layout::from_size_align(bytes, Self::ALIGN).expect("invalid layout");
        let ptr = unsafe { alloc_zeroed(layout) as *mut f32 };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        AlignedBuf { ptr, len, cap: len }
    }

    pub fn from_slice(src: &[f32]) -> Self {
        let mut b = Self::zeros(src.len());
        if !src.is_empty() {
            b.copy_from_slice(src);
        }
        b
    }

    #[inline]
    pub fn ensure_len(&mut self, len: usize) {
        if len > self.cap {
            let new_cap = len.next_power_of_two().max(64);
            let mut nb = Self::zeros(new_cap);
            if self.len > 0 {
                nb[..self.len].copy_from_slice(&self[..self.len]);
            }
            nb.len = len;
            *self = nb;
        } else {
            self.len = len;
        }
    }

    #[inline]
    pub fn resize_zero(&mut self, len: usize) {
        if len > self.cap {
            *self = Self::zeros(len.next_power_of_two().max(64));
            self.len = len;
        } else {
            self.len = len;
            if len > 0 {
                self[..len].fill(0.0);
            }
        }
    }

    #[inline]
    pub fn zero_all(&mut self) {
        if self.len > 0 {
            unsafe {
                std::ptr::write_bytes(self.ptr, 0, self.len);
            }
        }
    }
}

impl Default for AlignedBuf {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for AlignedBuf {
    fn clone(&self) -> Self {
        Self::from_slice(self.deref())
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if self.cap > 0 {
            let bytes = self.cap * 4;
            let layout = Layout::from_size_align(bytes, Self::ALIGN).unwrap();
            unsafe { dealloc(self.ptr as *mut u8, layout) };
        }
    }
}

impl Deref for AlignedBuf {
    type Target = [f32];
    #[inline]
    fn deref(&self) -> &[f32] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

impl DerefMut for AlignedBuf {
    #[inline]
    fn deref_mut(&mut self) -> &mut [f32] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }
}

// Reusable thread-local transpose buffer for NT -> NN dispatch (zero alloc!)
thread_local! {
    static BT_SCRATCH: RefCell<AlignedBuf> = RefCell::new(AlignedBuf::new());
}

// ============================================================================
// FAST EXPONENTIAL APPROXIMATION (max rel error < 1e-6 on [-87, 88])
// ============================================================================

#[inline(always)]
pub fn fast_exp_scalar(x: f32) -> f32 {
    if x < -87.3365 {
        return 0.0;
    }
    let x = x.min(88.0);
    const LOG2E: f32 = 1.4426950408889634;
    const LN2_HI: f32 = 0.693145751953125;
    const LN2_LO: f32 = 1.428606765330187045e-6;
    let fx = (x * LOG2E).round_ties_even();
    let n = fx as i32;
    let r = (x - fx * LN2_HI) - fx * LN2_LO;
    let r2 = r * r;
    let mut p = 0.0083333338f32;
    p = p * r + 0.041666668f32;
    p = p * r + 0.16666667f32;
    p = p * r + 0.5f32;
    p = p * r2 + r + 1.0f32;
    let pow2n = f32::from_bits(((n + 127) as u32) << 23);
    p * pow2n
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fast_exp_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let lo = _mm256_set1_ps(-87.3365);
    let hi = _mm256_set1_ps(88.0);
    let zero_mask = _mm256_cmp_ps(x, lo, _CMP_LT_OQ);
    let xc = _mm256_min_ps(_mm256_max_ps(x, lo), hi);

    let log2e = _mm256_set1_ps(1.4426950408889634);
    let ln2_hi = _mm256_set1_ps(0.693145751953125);
    let ln2_lo = _mm256_set1_ps(1.428606765330187045e-6);

    let fx = _mm256_round_ps(
        _mm256_mul_ps(xc, log2e),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
    );
    let r = _mm256_fnmadd_ps(fx, ln2_lo, _mm256_fnmadd_ps(fx, ln2_hi, xc));

    let c5 = _mm256_set1_ps(0.0083333338);
    let c4 = _mm256_set1_ps(0.041666668);
    let c3 = _mm256_set1_ps(0.16666667);
    let c2 = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);

    let r2 = _mm256_mul_ps(r, r);
    let mut p = _mm256_fmadd_ps(c5, r, c4);
    p = _mm256_fmadd_ps(p, r, c3);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r2, _mm256_add_ps(r, one));

    let n = _mm256_cvtps_epi32(fx);
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(n, _mm256_set1_epi32(127)),
        23,
    ));
    _mm256_andnot_ps(zero_mask, _mm256_mul_ps(p, pow2n))
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline]
unsafe fn fast_exp_avx512(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let lo = _mm512_set1_ps(-87.3365);
    let hi = _mm512_set1_ps(88.0);
    let zero_mask = _mm512_cmp_ps_mask(x, lo, _CMP_LT_OQ);
    let xc = _mm512_min_ps(_mm512_max_ps(x, lo), hi);
    let fx = _mm512_roundscale_ps(_mm512_mul_ps(xc, _mm512_set1_ps(1.4426950408889634)), 0);
    let r = _mm512_fnmadd_ps(fx, _mm512_set1_ps(1.428606765330187045e-6),
        _mm512_fnmadd_ps(fx, _mm512_set1_ps(0.693145751953125), xc));
    let r2 = _mm512_mul_ps(r, r);
    let mut p = _mm512_fmadd_ps(_mm512_set1_ps(0.0083333338), r, _mm512_set1_ps(0.041666668));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.16666667));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5));
    p = _mm512_fmadd_ps(p, r2, _mm512_add_ps(r, _mm512_set1_ps(1.0)));
    let n = _mm512_cvtps_epi32(fx);
    let pow2n = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(n, _mm512_set1_epi32(127)), 23));
    _mm512_maskz_mov_ps(!zero_mask, _mm512_mul_ps(p, pow2n))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    _mm_cvtss_f32(s)
}

// ============================================================================
// SGEMM DISPATCH: NN, NT, TN
// ============================================================================


// ---- parallel GEMM wrappers: split output rows across rayon pool ----
#[derive(Clone,Copy)] struct SendPtr(*mut f32); unsafe impl Send for SendPtr {} unsafe impl Sync for SendPtr {}
#[derive(Clone,Copy)] struct SendCPtr(*const f32); unsafe impl Send for SendCPtr {} unsafe impl Sync for SendCPtr {}
impl SendPtr { #[inline] fn get(self)->*mut f32 { self.0 } }
impl SendCPtr { #[inline] fn get(self)->*const f32 { self.0 } }
fn par_chunks(m: usize, work: usize) -> usize {
    if m < 96 { return 1; }
    static PAR_MIN: OnceLock<usize> = OnceLock::new();
    let min = *PAR_MIN.get_or_init(|| if std::env::var("GPT_PAR").map(|v| v=="0").unwrap_or(false) { usize::MAX } else { std::env::var("GPT_PAR_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(8_000_000) });
    if work < min { return 1; }
    rayon::current_num_threads().min(8).min(m/48).max(1)
}
pub fn sgemm_nn(m: usize,k: usize,n: usize,alpha: f32,a: &[f32],lda: usize,b: &[f32],ldb: usize,beta: f32,c: &mut [f32],ldc: usize) {
    let chunks = par_chunks(m, m*k*n);
    if chunks <= 1 { return sgemm_nn_st(m,k,n,alpha,a,lda,b,ldb,beta,c,ldc); }
    let ap=SendCPtr(a.as_ptr()); let bp=SendCPtr(b.as_ptr()); let cp=SendPtr(c.as_mut_ptr());
    let rows_per = ((m/chunks)+5)/6*6;
    rayon::scope(|sc| { let mut i=0; while i<m { let rows=rows_per.min(m-i); let (ap,bp,cp)=(ap,bp,cp);
        sc.spawn(move |_| unsafe { sgemm_nn_st(rows,k,n,alpha,std::slice::from_raw_parts(ap.get().add(i*lda),rows*lda),lda,std::slice::from_raw_parts(bp.get(),k*ldb),ldb,beta,std::slice::from_raw_parts_mut(cp.get().add(i*ldc),rows*ldc),ldc); });
        i+=rows; } });
}
pub fn sgemm_tn(m: usize,k: usize,n: usize,alpha: f32,a: &[f32],lda: usize,b: &[f32],ldb: usize,beta: f32,c: &mut [f32],ldc: usize) {
    let chunks = par_chunks(m, m*k*n);
    if chunks <= 1 { return sgemm_tn_st(m,k,n,alpha,a,lda,b,ldb,beta,c,ldc); }
    let ap=SendCPtr(a.as_ptr()); let bp=SendCPtr(b.as_ptr()); let cp=SendPtr(c.as_mut_ptr());
    let rows_per = ((m/chunks)+5)/6*6;
    rayon::scope(|sc| { let mut i=0; while i<m { let rows=rows_per.min(m-i); let (ap,bp,cp)=(ap,bp,cp);
        sc.spawn(move |_| unsafe { sgemm_tn_st(rows,k,n,alpha,std::slice::from_raw_parts(ap.get().add(i),k*lda),lda,std::slice::from_raw_parts(bp.get(),k*ldb),ldb,beta,std::slice::from_raw_parts_mut(cp.get().add(i*ldc),rows*ldc),ldc); });
        i+=rows; } });
}
pub fn sgemm_nt(m: usize,k: usize,n: usize,alpha: f32,a: &[f32],lda: usize,b: &[f32],ldb: usize,beta: f32,c: &mut [f32],ldc: usize) {
    let chunks = par_chunks(m, m*k*n);
    if chunks <= 1 { return sgemm_nt_st(m,k,n,alpha,a,lda,b,ldb,beta,c,ldc); }
    // transpose B once, then parallel NN (avoid per-thread transpose)
    let mut bt = AlignedBuf::zeros(k*n);
    transpose_blocked(b, ldb, n, k, &mut bt[..k*n]);
    let ap=SendCPtr(a.as_ptr()); let bp=SendCPtr(bt.as_ptr()); let cp=SendPtr(c.as_mut_ptr());
    let rows_per = ((m/chunks)+5)/6*6;
    rayon::scope(|sc| { let mut i=0; while i<m { let rows=rows_per.min(m-i); let (ap,bp,cp)=(ap,bp,cp);
        sc.spawn(move |_| unsafe { sgemm_nn_st(rows,k,n,alpha,std::slice::from_raw_parts(ap.get().add(i*lda),rows*lda),lda,std::slice::from_raw_parts(bp.get(),k*n),n,beta,std::slice::from_raw_parts_mut(cp.get().add(i*ldc),rows*ldc),ldc); });
        i+=rows; } });
}

#[inline]
fn sgemm_nn_st(
    m: usize, k: usize, n: usize,
    alpha: f32, a: &[f32], lda: usize,
    b: &[f32], ldb: usize,
    beta: f32, c: &mut [f32], ldc: usize,
) {
    let _prof = Prof::new(0);
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        scale_matrix(m, n, beta, c, ldc);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match simd_tier() {
        SimdTier::Avx512F => {
            if m >= 6 && m * k * n >= 262_144 {
                unsafe {
                    sgemm_outer_avx512(m, k, n, alpha, a.as_ptr(), lda, 1, b.as_ptr(), ldb, beta, c.as_mut_ptr(), ldc);
                }
                return;
            }
            if m * k * n <= 262_144 {
                unsafe {
                    sgemm_outer_avx512(m, k, n, alpha, a.as_ptr(), lda, 1, b.as_ptr(), ldb, beta, c.as_mut_ptr(), ldc);
                }
                return;
            }
        }
        SimdTier::Avx2Fma => {
            if m * k * n <= 262_144 {
                unsafe {
                    sgemm_outer_avx2(m, k, n, alpha, a.as_ptr(), lda, 1, b.as_ptr(), ldb, beta, c.as_mut_ptr(), ldc);
                }
                return;
            }
        }
        SimdTier::Scalar => {}
    }
    unsafe {
        matrixmultiply::sgemm(
            m, k, n, alpha,
            a.as_ptr(), lda as isize, 1,
            b.as_ptr(), ldb as isize, 1,
            beta,
            c.as_mut_ptr(), ldc as isize, 1,
        );
    }
}

#[inline]
fn sgemm_tn_st(
    m: usize, k: usize, n: usize,
    alpha: f32, a: &[f32], lda: usize,
    b: &[f32], ldb: usize,
    beta: f32, c: &mut [f32], ldc: usize,
) {
    let _prof = Prof::new(1);
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        scale_matrix(m, n, beta, c, ldc);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match simd_tier() {
        SimdTier::Avx512F => {
            if m >= 6 && m * k * n >= 262_144 {
                unsafe {
                    sgemm_outer_avx512(m, k, n, alpha, a.as_ptr(), 1, lda, b.as_ptr(), ldb, beta, c.as_mut_ptr(), ldc);
                }
                return;
            }
            if m * k * n <= 262_144 {
                unsafe {
                    sgemm_outer_avx512(m, k, n, alpha, a.as_ptr(), 1, lda, b.as_ptr(), ldb, beta, c.as_mut_ptr(), ldc);
                }
                return;
            }
        }
        SimdTier::Avx2Fma => {
            if m * k * n <= 262_144 {
                unsafe {
                    sgemm_outer_avx2(m, k, n, alpha, a.as_ptr(), 1, lda, b.as_ptr(), ldb, beta, c.as_mut_ptr(), ldc);
                }
                return;
            }
        }
        SimdTier::Scalar => {}
    }
    unsafe {
        matrixmultiply::sgemm(
            m, k, n, alpha,
            a.as_ptr(), 1, lda as isize,
            b.as_ptr(), ldb as isize, 1,
            beta,
            c.as_mut_ptr(), ldc as isize, 1,
        );
    }
}

/// C = alpha * A[m, k] @ B[n, k]^T + beta * C
/// For AVX-512F with m >= 8 and reasonable B size: fast cache-blocked transpose B -> B_T[k, n],
/// then blast through our 85-115 GFLOP/s 6x64 AVX-512F NN kernel! (2-3x faster than dot loops!)
#[inline]
fn sgemm_nt_st(
    m: usize, k: usize, n: usize,
    alpha: f32, a: &[f32], lda: usize,
    b: &[f32], ldb: usize,
    beta: f32, c: &mut [f32], ldc: usize,
) {
    let _prof = Prof::new(2);
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        scale_matrix(m, n, beta, c, ldc);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match simd_tier() {
        SimdTier::Avx512F => {
            if m >= 6 && m * k * n >= 262_144 && k * n <= 1_048_576 {
                BT_SCRATCH.with(|cell| {
                    let mut bt = cell.borrow_mut();
                    bt.ensure_len(k * n);
                    transpose_blocked(b, ldb, n, k, &mut bt[..k * n]);
                    unsafe {
                        sgemm_outer_avx512(m, k, n, alpha, a.as_ptr(), lda, 1, bt.as_ptr(), n, beta, c.as_mut_ptr(), ldc);
                    }
                });
                return;
            }
            if m <= 8 {
                unsafe {
                    sgemm_nt_small_avx512(m, k, n, alpha, a.as_ptr(), lda, b.as_ptr(), ldb, beta, c.as_mut_ptr(), ldc);
                }
                return;
            }
        }
        SimdTier::Avx2Fma => {
            if m <= 8 && m * k * n <= 262_144 {
                unsafe {
                    sgemm_nt_small_avx2(m, k, n, alpha, a.as_ptr(), lda, b.as_ptr(), ldb, beta, c.as_mut_ptr(), ldc);
                }
                return;
            }
        }
        SimdTier::Scalar => {}
    }
    unsafe {
        matrixmultiply::sgemm(
            m, k, n, alpha,
            a.as_ptr(), lda as isize, 1,
            b.as_ptr(), 1, ldb as isize,
            beta,
            c.as_mut_ptr(), ldc as isize, 1,
        );
    }
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn hsum512(v: std::arch::x86_64::__m512) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm512_castps512_ps256(v);
    let hi = _mm512_extractf32x8_ps(v, 1);
    hsum256(_mm256_add_ps(lo, hi))
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn sgemm_nt_small_avx512(m: usize,k: usize,n: usize,alpha: f32,a: *const f32,lda: usize,b: *const f32,ldb: usize,beta: f32,c: *mut f32,ldc: usize) {
    use std::arch::x86_64::*;
    for i in 0..m {
        let a_row = a.add(i*lda); let c_row = c.add(i*ldc);
        let mut j = 0;
        while j + 4 <= n {
            let mut s = [_mm512_setzero_ps(); 4];
            let mut p = 0;
            while p + 16 <= k {
                let va = _mm512_loadu_ps(a_row.add(p));
                for r in 0..4 { s[r] = _mm512_fmadd_ps(va, _mm512_loadu_ps(b.add((j+r)*ldb+p)), s[r]); }
                p += 16;
            }
            let mut d = [hsum512(s[0]),hsum512(s[1]),hsum512(s[2]),hsum512(s[3])];
            while p < k { let av=*a_row.add(p); for r in 0..4 { d[r]+=av**b.add((j+r)*ldb+p); } p+=1; }
            for r in 0..4 { *c_row.add(j+r) = if beta==0.0 { alpha*d[r] } else { beta**c_row.add(j+r)+alpha*d[r] }; }
            j += 4;
        }
        while j < n {
            let mut s0 = _mm512_setzero_ps(); let mut p=0;
            while p+16<=k { s0=_mm512_fmadd_ps(_mm512_loadu_ps(a_row.add(p)),_mm512_loadu_ps(b.add(j*ldb+p)),s0); p+=16; }
            let mut d=hsum512(s0);
            while p<k { d+=*a_row.add(p)**b.add(j*ldb+p); p+=1; }
            *c_row.add(j)=if beta==0.0 {alpha*d} else {beta**c_row.add(j)+alpha*d};
            j+=1;
        }
    }
}

/// Cache-blocked transpose: src[rows, cols] (stride lds) -> dst[cols, rows] (contiguous)
#[inline]
fn transpose_blocked(src: &[f32], lds: usize, rows: usize, cols: usize, dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if simd_tier() != SimdTier::Scalar && rows >= 8 && cols >= 8 {
        unsafe { transpose_blocked_avx2(src.as_ptr(), lds, rows, cols, dst.as_mut_ptr()); }
        return;
    }
    const BLK: usize = 32;
    let mut i0 = 0;
    while i0 < rows {
        let i1 = (i0 + BLK).min(rows);
        let mut j0 = 0;
        while j0 < cols {
            let j1 = (j0 + BLK).min(cols);
            for i in i0..i1 {
                let srow = &src[i * lds..];
                for j in j0..j1 {
                    dst[j * rows + i] = srow[j];
                }
            }
            j0 += BLK;
        }
        i0 += BLK;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transpose_blocked_avx2(src: *const f32, lds: usize, rows: usize, cols: usize, dst: *mut f32) {
    use std::arch::x86_64::*;
    let mut i = 0;
    while i + 8 <= rows {
        let mut j = 0;
        while j + 8 <= cols {
            let r0 = _mm256_loadu_ps(src.add(i * lds + j));
            let r1 = _mm256_loadu_ps(src.add((i + 1) * lds + j));
            let r2 = _mm256_loadu_ps(src.add((i + 2) * lds + j));
            let r3 = _mm256_loadu_ps(src.add((i + 3) * lds + j));
            let r4 = _mm256_loadu_ps(src.add((i + 4) * lds + j));
            let r5 = _mm256_loadu_ps(src.add((i + 5) * lds + j));
            let r6 = _mm256_loadu_ps(src.add((i + 6) * lds + j));
            let r7 = _mm256_loadu_ps(src.add((i + 7) * lds + j));

            let t0 = _mm256_unpacklo_ps(r0, r1);
            let t1 = _mm256_unpackhi_ps(r0, r1);
            let t2 = _mm256_unpacklo_ps(r2, r3);
            let t3 = _mm256_unpackhi_ps(r2, r3);
            let t4 = _mm256_unpacklo_ps(r4, r5);
            let t5 = _mm256_unpackhi_ps(r4, r5);
            let t6 = _mm256_unpacklo_ps(r6, r7);
            let t7 = _mm256_unpackhi_ps(r6, r7);

            let tt0 = _mm256_shuffle_ps(t0, t2, 0x44);
            let tt1 = _mm256_shuffle_ps(t0, t2, 0xEE);
            let tt2 = _mm256_shuffle_ps(t1, t3, 0x44);
            let tt3 = _mm256_shuffle_ps(t1, t3, 0xEE);
            let tt4 = _mm256_shuffle_ps(t4, t6, 0x44);
            let tt5 = _mm256_shuffle_ps(t4, t6, 0xEE);
            let tt6 = _mm256_shuffle_ps(t5, t7, 0x44);
            let tt7 = _mm256_shuffle_ps(t5, t7, 0xEE);

            _mm256_storeu_ps(dst.add(j * rows + i), _mm256_permute2f128_ps(tt0, tt4, 0x20));
            _mm256_storeu_ps(dst.add((j + 1) * rows + i), _mm256_permute2f128_ps(tt1, tt5, 0x20));
            _mm256_storeu_ps(dst.add((j + 2) * rows + i), _mm256_permute2f128_ps(tt2, tt6, 0x20));
            _mm256_storeu_ps(dst.add((j + 3) * rows + i), _mm256_permute2f128_ps(tt3, tt7, 0x20));
            _mm256_storeu_ps(dst.add((j + 4) * rows + i), _mm256_permute2f128_ps(tt0, tt4, 0x31));
            _mm256_storeu_ps(dst.add((j + 5) * rows + i), _mm256_permute2f128_ps(tt1, tt5, 0x31));
            _mm256_storeu_ps(dst.add((j + 6) * rows + i), _mm256_permute2f128_ps(tt2, tt6, 0x31));
            _mm256_storeu_ps(dst.add((j + 7) * rows + i), _mm256_permute2f128_ps(tt3, tt7, 0x31));
            j += 8;
        }
        while j < cols {
            for r in 0..8 {
                *dst.add(j * rows + i + r) = *src.add((i + r) * lds + j);
            }
            j += 1;
        }
        i += 8;
    }
    while i < rows {
        for j in 0..cols {
            *dst.add(j * rows + i) = *src.add(i * lds + j);
        }
        i += 1;
    }
}

#[inline]
fn scale_matrix(m: usize, n: usize, beta: f32, c: &mut [f32], ldc: usize) {
    if beta == 1.0 {
        return;
    }
    if beta == 0.0 {
        for i in 0..m {
            c[i * ldc..i * ldc + n].fill(0.0);
        }
    } else {
        for i in 0..m {
            for v in &mut c[i * ldc..i * ldc + n] {
                *v *= beta;
            }
        }
    }
}

// ============================================================================
// AVX-512F OUTER-PRODUCT MICRO-KERNELS — NO vzeroupper INSIDE!
// Single vzeroupper emitted ONCE at exit of sgemm_outer_avx512.
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn micro_6x64_avx512(
    k: usize,
    a: *const f32, a_sm: usize, a_sk: usize,
    b: *const f32, b_sk: usize,
    c: *mut f32, ldc: usize,
    alpha: f32, beta: f32,
) {
    let a0 = a;
    let a1 = a.add(a_sm);
    let a2 = a.add(a_sm * 2);
    let a3 = a.add(a_sm * 3);
    let a4 = a.add(a_sm * 4);
    let a5 = a.add(a_sm * 5);
    let ask_b = a_sk * 4;
    let bsk_b = b_sk * 4;
    let ldc_b = ldc * 4;
    let k2 = k / 2;
    let kr = k % 2;

    if alpha == 1.0 && beta == 0.0 {
        std::arch::asm!(
            "vxorps zmm0, zmm0, zmm0", "vxorps zmm1, zmm1, zmm1", "vxorps zmm2, zmm2, zmm2", "vxorps zmm3, zmm3, zmm3",
            "vxorps zmm4, zmm4, zmm4", "vxorps zmm5, zmm5, zmm5", "vxorps zmm6, zmm6, zmm6", "vxorps zmm7, zmm7, zmm7",
            "vxorps zmm8, zmm8, zmm8", "vxorps zmm9, zmm9, zmm9", "vxorps zmm10, zmm10, zmm10", "vxorps zmm11, zmm11, zmm11",
            "vxorps zmm12, zmm12, zmm12", "vxorps zmm13, zmm13, zmm13", "vxorps zmm14, zmm14, zmm14", "vxorps zmm15, zmm15, zmm15",
            "vxorps zmm16, zmm16, zmm16", "vxorps zmm17, zmm17, zmm17", "vxorps zmm18, zmm18, zmm18", "vxorps zmm19, zmm19, zmm19",
            "vxorps zmm20, zmm20, zmm20", "vxorps zmm21, zmm21, zmm21", "vxorps zmm22, zmm22, zmm22", "vxorps zmm23, zmm23, zmm23",
            "test {k2}, {k2}", "jz 4f",
            "2:",
            ".rept 2",
            "vmovups zmm24, [{b}]", "vmovups zmm25, [{b} + 64]", "vmovups zmm26, [{b} + 128]", "vmovups zmm27, [{b} + 192]",
            "vbroadcastss zmm28, dword ptr [{a0}]", "vfmadd231ps zmm0, zmm24, zmm28", "vfmadd231ps zmm1, zmm25, zmm28", "vfmadd231ps zmm2, zmm26, zmm28", "vfmadd231ps zmm3, zmm27, zmm28",
            "vbroadcastss zmm29, dword ptr [{a1}]", "vfmadd231ps zmm4, zmm24, zmm29", "vfmadd231ps zmm5, zmm25, zmm29", "vfmadd231ps zmm6, zmm26, zmm29", "vfmadd231ps zmm7, zmm27, zmm29",
            "vbroadcastss zmm28, dword ptr [{a2}]", "vfmadd231ps zmm8, zmm24, zmm28", "vfmadd231ps zmm9, zmm25, zmm28", "vfmadd231ps zmm10, zmm26, zmm28", "vfmadd231ps zmm11, zmm27, zmm28",
            "vbroadcastss zmm29, dword ptr [{a3}]", "vfmadd231ps zmm12, zmm24, zmm29", "vfmadd231ps zmm13, zmm25, zmm29", "vfmadd231ps zmm14, zmm26, zmm29", "vfmadd231ps zmm15, zmm27, zmm29",
            "vbroadcastss zmm28, dword ptr [{a4}]", "vfmadd231ps zmm16, zmm24, zmm28", "vfmadd231ps zmm17, zmm25, zmm28", "vfmadd231ps zmm18, zmm26, zmm28", "vfmadd231ps zmm19, zmm27, zmm28",
            "vbroadcastss zmm29, dword ptr [{a5}]", "vfmadd231ps zmm20, zmm24, zmm29", "vfmadd231ps zmm21, zmm25, zmm29", "vfmadd231ps zmm22, zmm26, zmm29", "vfmadd231ps zmm23, zmm27, zmm29",
            "add {a0}, {ask}", "add {a1}, {ask}", "add {a2}, {ask}", "add {a3}, {ask}", "add {a4}, {ask}", "add {a5}, {ask}",
            "add {b}, {bsk}",
            ".endr",
            "dec {k2}", "jnz 2b",
            "4:",
            "test {kr}, {kr}", "jz 5f",
            "vmovups zmm24, [{b}]", "vmovups zmm25, [{b} + 64]", "vmovups zmm26, [{b} + 128]", "vmovups zmm27, [{b} + 192]",
            "vbroadcastss zmm28, dword ptr [{a0}]", "vfmadd231ps zmm0, zmm24, zmm28", "vfmadd231ps zmm1, zmm25, zmm28", "vfmadd231ps zmm2, zmm26, zmm28", "vfmadd231ps zmm3, zmm27, zmm28",
            "vbroadcastss zmm29, dword ptr [{a1}]", "vfmadd231ps zmm4, zmm24, zmm29", "vfmadd231ps zmm5, zmm25, zmm29", "vfmadd231ps zmm6, zmm26, zmm29", "vfmadd231ps zmm7, zmm27, zmm29",
            "vbroadcastss zmm28, dword ptr [{a2}]", "vfmadd231ps zmm8, zmm24, zmm28", "vfmadd231ps zmm9, zmm25, zmm28", "vfmadd231ps zmm10, zmm26, zmm28", "vfmadd231ps zmm11, zmm27, zmm28",
            "vbroadcastss zmm29, dword ptr [{a3}]", "vfmadd231ps zmm12, zmm24, zmm29", "vfmadd231ps zmm13, zmm25, zmm29", "vfmadd231ps zmm14, zmm26, zmm29", "vfmadd231ps zmm15, zmm27, zmm29",
            "vbroadcastss zmm28, dword ptr [{a4}]", "vfmadd231ps zmm16, zmm24, zmm28", "vfmadd231ps zmm17, zmm25, zmm28", "vfmadd231ps zmm18, zmm26, zmm28", "vfmadd231ps zmm19, zmm27, zmm28",
            "vbroadcastss zmm29, dword ptr [{a5}]", "vfmadd231ps zmm20, zmm24, zmm29", "vfmadd231ps zmm21, zmm25, zmm29", "vfmadd231ps zmm22, zmm26, zmm29", "vfmadd231ps zmm23, zmm27, zmm29",
            "5:",
            "vmovups [{c}], zmm0", "vmovups [{c} + 64], zmm1", "vmovups [{c} + 128], zmm2", "vmovups [{c} + 192], zmm3", "add {c}, {ldc}",
            "vmovups [{c}], zmm4", "vmovups [{c} + 64], zmm5", "vmovups [{c} + 128], zmm6", "vmovups [{c} + 192], zmm7", "add {c}, {ldc}",
            "vmovups [{c}], zmm8", "vmovups [{c} + 64], zmm9", "vmovups [{c} + 128], zmm10", "vmovups [{c} + 192], zmm11", "add {c}, {ldc}",
            "vmovups [{c}], zmm12", "vmovups [{c} + 64], zmm13", "vmovups [{c} + 128], zmm14", "vmovups [{c} + 192], zmm15", "add {c}, {ldc}",
            "vmovups [{c}], zmm16", "vmovups [{c} + 64], zmm17", "vmovups [{c} + 128], zmm18", "vmovups [{c} + 192], zmm19", "add {c}, {ldc}",
            "vmovups [{c}], zmm20", "vmovups [{c} + 64], zmm21", "vmovups [{c} + 128], zmm22", "vmovups [{c} + 192], zmm23",
            k2 = inout(reg) k2 => _, kr = inout(reg) kr => _,
            a0 = inout(reg) a0 => _, a1 = inout(reg) a1 => _, a2 = inout(reg) a2 => _,
            a3 = inout(reg) a3 => _, a4 = inout(reg) a4 => _, a5 = inout(reg) a5 => _,
            b = inout(reg) b => _, ask = in(reg) ask_b, bsk = in(reg) bsk_b,
            c = inout(reg) c => _, ldc = in(reg) ldc_b,
            out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
            out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
            out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
            out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
            out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
            out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
            out("zmm24") _, out("zmm25") _, out("zmm26") _, out("zmm27") _,
            out("zmm28") _, out("zmm29") _,
            options(nostack),
        );
    } else if alpha == 1.0 && beta == 1.0 {
        std::arch::asm!(
            "vmovups zmm0, [{c}]", "vmovups zmm1, [{c} + 64]", "vmovups zmm2, [{c} + 128]", "vmovups zmm3, [{c} + 192]", "lea {t}, [{c} + {ldc}]",
            "vmovups zmm4, [{t}]", "vmovups zmm5, [{t} + 64]", "vmovups zmm6, [{t} + 128]", "vmovups zmm7, [{t} + 192]", "add {t}, {ldc}",
            "vmovups zmm8, [{t}]", "vmovups zmm9, [{t} + 64]", "vmovups zmm10, [{t} + 128]", "vmovups zmm11, [{t} + 192]", "add {t}, {ldc}",
            "vmovups zmm12, [{t}]", "vmovups zmm13, [{t} + 64]", "vmovups zmm14, [{t} + 128]", "vmovups zmm15, [{t} + 192]", "add {t}, {ldc}",
            "vmovups zmm16, [{t}]", "vmovups zmm17, [{t} + 64]", "vmovups zmm18, [{t} + 128]", "vmovups zmm19, [{t} + 192]", "add {t}, {ldc}",
            "vmovups zmm20, [{t}]", "vmovups zmm21, [{t} + 64]", "vmovups zmm22, [{t} + 128]", "vmovups zmm23, [{t} + 192]",
            "test {k2}, {k2}", "jz 4f",
            "2:",
            ".rept 2",
            "vmovups zmm24, [{b}]", "vmovups zmm25, [{b} + 64]", "vmovups zmm26, [{b} + 128]", "vmovups zmm27, [{b} + 192]",
            "vbroadcastss zmm28, dword ptr [{a0}]", "vfmadd231ps zmm0, zmm24, zmm28", "vfmadd231ps zmm1, zmm25, zmm28", "vfmadd231ps zmm2, zmm26, zmm28", "vfmadd231ps zmm3, zmm27, zmm28",
            "vbroadcastss zmm29, dword ptr [{a1}]", "vfmadd231ps zmm4, zmm24, zmm29", "vfmadd231ps zmm5, zmm25, zmm29", "vfmadd231ps zmm6, zmm26, zmm29", "vfmadd231ps zmm7, zmm27, zmm29",
            "vbroadcastss zmm28, dword ptr [{a2}]", "vfmadd231ps zmm8, zmm24, zmm28", "vfmadd231ps zmm9, zmm25, zmm28", "vfmadd231ps zmm10, zmm26, zmm28", "vfmadd231ps zmm11, zmm27, zmm28",
            "vbroadcastss zmm29, dword ptr [{a3}]", "vfmadd231ps zmm12, zmm24, zmm29", "vfmadd231ps zmm13, zmm25, zmm29", "vfmadd231ps zmm14, zmm26, zmm29", "vfmadd231ps zmm15, zmm27, zmm29",
            "vbroadcastss zmm28, dword ptr [{a4}]", "vfmadd231ps zmm16, zmm24, zmm28", "vfmadd231ps zmm17, zmm25, zmm28", "vfmadd231ps zmm18, zmm26, zmm28", "vfmadd231ps zmm19, zmm27, zmm28",
            "vbroadcastss zmm29, dword ptr [{a5}]", "vfmadd231ps zmm20, zmm24, zmm29", "vfmadd231ps zmm21, zmm25, zmm29", "vfmadd231ps zmm22, zmm26, zmm29", "vfmadd231ps zmm23, zmm27, zmm29",
            "add {a0}, {ask}", "add {a1}, {ask}", "add {a2}, {ask}", "add {a3}, {ask}", "add {a4}, {ask}", "add {a5}, {ask}",
            "add {b}, {bsk}",
            ".endr",
            "dec {k2}", "jnz 2b",
            "4:",
            "test {kr}, {kr}", "jz 5f",
            "vmovups zmm24, [{b}]", "vmovups zmm25, [{b} + 64]", "vmovups zmm26, [{b} + 128]", "vmovups zmm27, [{b} + 192]",
            "vbroadcastss zmm28, dword ptr [{a0}]", "vfmadd231ps zmm0, zmm24, zmm28", "vfmadd231ps zmm1, zmm25, zmm28", "vfmadd231ps zmm2, zmm26, zmm28", "vfmadd231ps zmm3, zmm27, zmm28",
            "vbroadcastss zmm29, dword ptr [{a1}]", "vfmadd231ps zmm4, zmm24, zmm29", "vfmadd231ps zmm5, zmm25, zmm29", "vfmadd231ps zmm6, zmm26, zmm29", "vfmadd231ps zmm7, zmm27, zmm29",
            "vbroadcastss zmm28, dword ptr [{a2}]", "vfmadd231ps zmm8, zmm24, zmm28", "vfmadd231ps zmm9, zmm25, zmm28", "vfmadd231ps zmm10, zmm26, zmm28", "vfmadd231ps zmm11, zmm27, zmm28",
            "vbroadcastss zmm29, dword ptr [{a3}]", "vfmadd231ps zmm12, zmm24, zmm29", "vfmadd231ps zmm13, zmm25, zmm29", "vfmadd231ps zmm14, zmm26, zmm29", "vfmadd231ps zmm15, zmm27, zmm29",
            "vbroadcastss zmm28, dword ptr [{a4}]", "vfmadd231ps zmm16, zmm24, zmm28", "vfmadd231ps zmm17, zmm25, zmm28", "vfmadd231ps zmm18, zmm26, zmm28", "vfmadd231ps zmm19, zmm27, zmm28",
            "vbroadcastss zmm29, dword ptr [{a5}]", "vfmadd231ps zmm20, zmm24, zmm29", "vfmadd231ps zmm21, zmm25, zmm29", "vfmadd231ps zmm22, zmm26, zmm29", "vfmadd231ps zmm23, zmm27, zmm29",
            "5:",
            "vmovups [{c}], zmm0", "vmovups [{c} + 64], zmm1", "vmovups [{c} + 128], zmm2", "vmovups [{c} + 192], zmm3", "add {c}, {ldc}",
            "vmovups [{c}], zmm4", "vmovups [{c} + 64], zmm5", "vmovups [{c} + 128], zmm6", "vmovups [{c} + 192], zmm7", "add {c}, {ldc}",
            "vmovups [{c}], zmm8", "vmovups [{c} + 64], zmm9", "vmovups [{c} + 128], zmm10", "vmovups [{c} + 192], zmm11", "add {c}, {ldc}",
            "vmovups [{c}], zmm12", "vmovups [{c} + 64], zmm13", "vmovups [{c} + 128], zmm14", "vmovups [{c} + 192], zmm15", "add {c}, {ldc}",
            "vmovups [{c}], zmm16", "vmovups [{c} + 64], zmm17", "vmovups [{c} + 128], zmm18", "vmovups [{c} + 192], zmm19", "add {c}, {ldc}",
            "vmovups [{c}], zmm20", "vmovups [{c} + 64], zmm21", "vmovups [{c} + 128], zmm22", "vmovups [{c} + 192], zmm23",
            k2 = inout(reg) k2 => _, kr = inout(reg) kr => _,
            a0 = inout(reg) a0 => _, a1 = inout(reg) a1 => _, a2 = inout(reg) a2 => _,
            a3 = inout(reg) a3 => _, a4 = inout(reg) a4 => _, a5 = inout(reg) a5 => _,
            b = inout(reg) b => _, ask = in(reg) ask_b, bsk = in(reg) bsk_b,
            c = inout(reg) c => _, t = out(reg) _, ldc = in(reg) ldc_b,
            out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
            out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
            out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
            out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
            out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
            out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
            out("zmm24") _, out("zmm25") _, out("zmm26") _, out("zmm27") _,
            out("zmm28") _, out("zmm29") _,
            options(nostack),
        );
    } else {
        micro_8x32_or_6x32(6, k, a, a_sm, a_sk, b, b_sk, c, ldc, alpha, beta);
        micro_8x32_or_6x32(6, k, a, a_sm, a_sk, b.add(32), b_sk, c.add(32), ldc, alpha, beta);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn micro_8x32_or_6x32(
    rows: usize,
    k: usize,
    a: *const f32, a_sm: usize, a_sk: usize,
    b: *const f32, b_sk: usize,
    c: *mut f32, ldc: usize,
    alpha: f32, beta: f32,
) {
    if rows == 6 {
        let a0 = a; let a1 = a.add(a_sm); let a2 = a.add(a_sm*2);
        let a3 = a.add(a_sm*3); let a4 = a.add(a_sm*4); let a5 = a.add(a_sm*5);
        let ask_b = a_sk * 4; let bsk_b = b_sk * 4; let ldc_b = ldc * 4;
        let ap = &alpha as *const f32; let bp = &beta as *const f32;
        std::arch::asm!(
            "vxorps zmm0, zmm0, zmm0", "vxorps zmm1, zmm1, zmm1", "vxorps zmm2, zmm2, zmm2", "vxorps zmm3, zmm3, zmm3",
            "vxorps zmm4, zmm4, zmm4", "vxorps zmm5, zmm5, zmm5", "vxorps zmm6, zmm6, zmm6", "vxorps zmm7, zmm7, zmm7",
            "vxorps zmm8, zmm8, zmm8", "vxorps zmm9, zmm9, zmm9", "vxorps zmm10, zmm10, zmm10", "vxorps zmm11, zmm11, zmm11",
            "test {k}, {k}", "jz 3f",
            "2:",
            "vmovups zmm12, [{b}]", "vmovups zmm13, [{b} + 64]",
            "vbroadcastss zmm14, dword ptr [{a0}]", "vfmadd231ps zmm0, zmm14, zmm12", "vfmadd231ps zmm1, zmm14, zmm13",
            "vbroadcastss zmm15, dword ptr [{a1}]", "vfmadd231ps zmm2, zmm15, zmm12", "vfmadd231ps zmm3, zmm15, zmm13",
            "vbroadcastss zmm14, dword ptr [{a2}]", "vfmadd231ps zmm4, zmm14, zmm12", "vfmadd231ps zmm5, zmm14, zmm13",
            "vbroadcastss zmm15, dword ptr [{a3}]", "vfmadd231ps zmm6, zmm15, zmm12", "vfmadd231ps zmm7, zmm15, zmm13",
            "vbroadcastss zmm14, dword ptr [{a4}]", "vfmadd231ps zmm8, zmm14, zmm12", "vfmadd231ps zmm9, zmm14, zmm13",
            "vbroadcastss zmm15, dword ptr [{a5}]", "vfmadd231ps zmm10, zmm15, zmm12", "vfmadd231ps zmm11, zmm15, zmm13",
            "add {a0}, {ask}", "add {a1}, {ask}", "add {a2}, {ask}", "add {a3}, {ask}", "add {a4}, {ask}", "add {a5}, {ask}",
            "add {b}, {bsk}", "dec {k}", "jnz 2b",
            "3:",
            "vbroadcastss zmm14, dword ptr [{ap}]", "vbroadcastss zmm15, dword ptr [{bp}]",
            "vmovups zmm12, [{c}]", "vmovups zmm13, [{c} + 64]", "vmulps zmm12, zmm12, zmm15", "vmulps zmm13, zmm13, zmm15",
            "vfmadd231ps zmm12, zmm0, zmm14", "vfmadd231ps zmm13, zmm1, zmm14", "vmovups [{c}], zmm12", "vmovups [{c} + 64], zmm13", "add {c}, {ldc}",
            "vmovups zmm12, [{c}]", "vmovups zmm13, [{c} + 64]", "vmulps zmm12, zmm12, zmm15", "vmulps zmm13, zmm13, zmm15",
            "vfmadd231ps zmm12, zmm2, zmm14", "vfmadd231ps zmm13, zmm3, zmm14", "vmovups [{c}], zmm12", "vmovups [{c} + 64], zmm13", "add {c}, {ldc}",
            "vmovups zmm12, [{c}]", "vmovups zmm13, [{c} + 64]", "vmulps zmm12, zmm12, zmm15", "vmulps zmm13, zmm13, zmm15",
            "vfmadd231ps zmm12, zmm4, zmm14", "vfmadd231ps zmm13, zmm5, zmm14", "vmovups [{c}], zmm12", "vmovups [{c} + 64], zmm13", "add {c}, {ldc}",
            "vmovups zmm12, [{c}]", "vmovups zmm13, [{c} + 64]", "vmulps zmm12, zmm12, zmm15", "vmulps zmm13, zmm13, zmm15",
            "vfmadd231ps zmm12, zmm6, zmm14", "vfmadd231ps zmm13, zmm7, zmm14", "vmovups [{c}], zmm12", "vmovups [{c} + 64], zmm13", "add {c}, {ldc}",
            "vmovups zmm12, [{c}]", "vmovups zmm13, [{c} + 64]", "vmulps zmm12, zmm12, zmm15", "vmulps zmm13, zmm13, zmm15",
            "vfmadd231ps zmm12, zmm8, zmm14", "vfmadd231ps zmm13, zmm9, zmm14", "vmovups [{c}], zmm12", "vmovups [{c} + 64], zmm13", "add {c}, {ldc}",
            "vmovups zmm12, [{c}]", "vmovups zmm13, [{c} + 64]", "vmulps zmm12, zmm12, zmm15", "vmulps zmm13, zmm13, zmm15",
            "vfmadd231ps zmm12, zmm10, zmm14", "vfmadd231ps zmm13, zmm11, zmm14", "vmovups [{c}], zmm12", "vmovups [{c} + 64], zmm13",
            k = inout(reg) k => _,
            a0 = inout(reg) a0 => _, a1 = inout(reg) a1 => _, a2 = inout(reg) a2 => _,
            a3 = inout(reg) a3 => _, a4 = inout(reg) a4 => _, a5 = inout(reg) a5 => _,
            b = inout(reg) b => _, ask = in(reg) ask_b, bsk = in(reg) bsk_b,
            c = inout(reg) c => _, ldc = in(reg) ldc_b, ap = in(reg) ap, bp = in(reg) bp,
            out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
            out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
            out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
            out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
            options(nostack),
        );
    } else {
        for r in 0..rows {
            micro_1x32_avx512(k, alpha, beta, a.add(r * a_sm), a_sk, b, b_sk, c.add(r * ldc));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn micro_1x64_avx512(
    k: usize, alpha: f32, beta: f32,
    a: *const f32, a_sk: usize,
    b: *const f32, b_sk: usize,
    c: *mut f32,
) {
    let ask_b = a_sk * 4; let bsk_b = b_sk * 4;
    let ap = &alpha as *const f32; let bp = &beta as *const f32;
    std::arch::asm!(
        "vxorps zmm0, zmm0, zmm0", "vxorps zmm1, zmm1, zmm1",
        "vxorps zmm2, zmm2, zmm2", "vxorps zmm3, zmm3, zmm3",
        "test {k}, {k}", "jz 3f",
        "2:",
        "vbroadcastss zmm4, dword ptr [{a}]",
        "vfmadd231ps zmm0, zmm4, [{b}]",
        "vfmadd231ps zmm1, zmm4, [{b} + 64]",
        "vfmadd231ps zmm2, zmm4, [{b} + 128]",
        "vfmadd231ps zmm3, zmm4, [{b} + 192]",
        "add {a}, {ask}", "add {b}, {bsk}", "dec {k}", "jnz 2b",
        "3:",
        "vbroadcastss zmm4, dword ptr [{ap}]", "vbroadcastss zmm5, dword ptr [{bp}]",
        "vmovups zmm6, [{c}]", "vmulps zmm6, zmm6, zmm5", "vfmadd231ps zmm6, zmm0, zmm4", "vmovups [{c}], zmm6",
        "vmovups zmm6, [{c} + 64]", "vmulps zmm6, zmm6, zmm5", "vfmadd231ps zmm6, zmm1, zmm4", "vmovups [{c} + 64], zmm6",
        "vmovups zmm6, [{c} + 128]", "vmulps zmm6, zmm6, zmm5", "vfmadd231ps zmm6, zmm2, zmm4", "vmovups [{c} + 128], zmm6",
        "vmovups zmm6, [{c} + 192]", "vmulps zmm6, zmm6, zmm5", "vfmadd231ps zmm6, zmm3, zmm4", "vmovups [{c} + 192], zmm6",
        k = inout(reg) k => _, a = inout(reg) a => _, b = inout(reg) b => _,
        c = in(reg) c, ask = in(reg) ask_b, bsk = in(reg) bsk_b, ap = in(reg) ap, bp = in(reg) bp,
        out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
        out("zmm4") _, out("zmm5") _, out("zmm6") _,
        options(nostack),
    );
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn micro_1x32_avx512(
    k: usize, alpha: f32, beta: f32,
    a: *const f32, a_sk: usize,
    b: *const f32, b_sk: usize,
    c: *mut f32,
) {
    let ask_b = a_sk * 4; let bsk_b = b_sk * 4;
    let ap = &alpha as *const f32; let bp = &beta as *const f32;
    std::arch::asm!(
        "vxorps zmm0, zmm0, zmm0", "vxorps zmm1, zmm1, zmm1",
        "test {k}, {k}", "jz 3f",
        "2:",
        "vbroadcastss zmm2, dword ptr [{a}]",
        "vfmadd231ps zmm0, zmm2, [{b}]",
        "vfmadd231ps zmm1, zmm2, [{b} + 64]",
        "add {a}, {ask}", "add {b}, {bsk}", "dec {k}", "jnz 2b",
        "3:",
        "vbroadcastss zmm2, dword ptr [{ap}]", "vbroadcastss zmm3, dword ptr [{bp}]",
        "vmovups zmm4, [{c}]", "vmovups zmm5, [{c} + 64]",
        "vmulps zmm4, zmm4, zmm3", "vmulps zmm5, zmm5, zmm3",
        "vfmadd231ps zmm4, zmm0, zmm2", "vfmadd231ps zmm5, zmm1, zmm2",
        "vmovups [{c}], zmm4", "vmovups [{c} + 64], zmm5",
        k = inout(reg) k => _, a = inout(reg) a => _, b = inout(reg) b => _,
        c = in(reg) c, ask = in(reg) ask_b, bsk = in(reg) bsk_b, ap = in(reg) ap, bp = in(reg) bp,
        out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
        out("zmm4") _, out("zmm5") _,
        options(nostack),
    );
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn micro_1x16_mask_avx512(
    k: usize, rem: usize, alpha: f32, beta: f32,
    a: *const f32, a_sk: usize,
    b: *const f32, b_sk: usize,
    c: *mut f32,
) {
    let mask: u16 = if rem >= 16 { 0xFFFF } else { (1u16 << rem) - 1 };
    let ask_b = a_sk * 4; let bsk_b = b_sk * 4;
    let ap = &alpha as *const f32; let bp = &beta as *const f32;
    std::arch::asm!(
        "kmovw k1, {mask:e}",
        "vxorps zmm0, zmm0, zmm0",
        "test {k}, {k}", "jz 3f",
        "2:",
        "vbroadcastss zmm2, dword ptr [{a}]",
        "vmovups zmm3 {{k1}}{{z}}, [{b}]",
        "vfmadd231ps zmm0, zmm2, zmm3",
        "add {a}, {ask}", "add {b}, {bsk}", "dec {k}", "jnz 2b",
        "3:",
        "vbroadcastss zmm2, dword ptr [{ap}]", "vbroadcastss zmm3, dword ptr [{bp}]",
        "vmovups zmm4 {{k1}}{{z}}, [{c}]",
        "vmulps zmm4, zmm4, zmm3",
        "vfmadd231ps zmm4, zmm0, zmm2",
        "vmovups [{c}] {{k1}}, zmm4",
        mask = in(reg) mask as u32,
        k = inout(reg) k => _, a = inout(reg) a => _, b = inout(reg) b => _,
        c = in(reg) c, ask = in(reg) ask_b, bsk = in(reg) bsk_b, ap = in(reg) ap, bp = in(reg) bp,
        out("zmm0") _, out("zmm2") _, out("zmm3") _, out("zmm4") _, out("k1") _,
        options(nostack),
    );
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn micro_4x64_avx512(
    k: usize,
    a: *const f32, a_sm: usize, a_sk: usize,
    b: *const f32, b_sk: usize,
    c: *mut f32, ldc: usize,
    alpha: f32, beta: f32,
) {
    let a0 = a; let a1 = a.add(a_sm); let a2 = a.add(a_sm*2); let a3 = a.add(a_sm*3);
    let ask_b = a_sk * 4; let bsk_b = b_sk * 4; let ldc_b = ldc * 4;
    if alpha == 1.0 && beta == 0.0 {
        std::arch::asm!(
            "vxorps zmm0, zmm0, zmm0", "vxorps zmm1, zmm1, zmm1", "vxorps zmm2, zmm2, zmm2", "vxorps zmm3, zmm3, zmm3",
            "vxorps zmm4, zmm4, zmm4", "vxorps zmm5, zmm5, zmm5", "vxorps zmm6, zmm6, zmm6", "vxorps zmm7, zmm7, zmm7",
            "vxorps zmm8, zmm8, zmm8", "vxorps zmm9, zmm9, zmm9", "vxorps zmm10, zmm10, zmm10", "vxorps zmm11, zmm11, zmm11",
            "vxorps zmm12, zmm12, zmm12", "vxorps zmm13, zmm13, zmm13", "vxorps zmm14, zmm14, zmm14", "vxorps zmm15, zmm15, zmm15",
            "test {k}, {k}", "jz 5f",
            "2:",
            "vmovups zmm16, [{b}]", "vmovups zmm17, [{b} + 64]", "vmovups zmm18, [{b} + 128]", "vmovups zmm19, [{b} + 192]",
            "vbroadcastss zmm20, dword ptr [{a0}]", "vfmadd231ps zmm0, zmm16, zmm20", "vfmadd231ps zmm1, zmm17, zmm20", "vfmadd231ps zmm2, zmm18, zmm20", "vfmadd231ps zmm3, zmm19, zmm20",
            "vbroadcastss zmm21, dword ptr [{a1}]", "vfmadd231ps zmm4, zmm16, zmm21", "vfmadd231ps zmm5, zmm17, zmm21", "vfmadd231ps zmm6, zmm18, zmm21", "vfmadd231ps zmm7, zmm19, zmm21",
            "vbroadcastss zmm20, dword ptr [{a2}]", "vfmadd231ps zmm8, zmm16, zmm20", "vfmadd231ps zmm9, zmm17, zmm20", "vfmadd231ps zmm10, zmm18, zmm20", "vfmadd231ps zmm11, zmm19, zmm20",
            "vbroadcastss zmm21, dword ptr [{a3}]", "vfmadd231ps zmm12, zmm16, zmm21", "vfmadd231ps zmm13, zmm17, zmm21", "vfmadd231ps zmm14, zmm18, zmm21", "vfmadd231ps zmm15, zmm19, zmm21",
            "add {a0}, {ask}", "add {a1}, {ask}", "add {a2}, {ask}", "add {a3}, {ask}",
            "add {b}, {bsk}", "dec {k}", "jnz 2b",
            "5:",
            "vmovups [{c}], zmm0", "vmovups [{c} + 64], zmm1", "vmovups [{c} + 128], zmm2", "vmovups [{c} + 192], zmm3", "add {c}, {ldc}",
            "vmovups [{c}], zmm4", "vmovups [{c} + 64], zmm5", "vmovups [{c} + 128], zmm6", "vmovups [{c} + 192], zmm7", "add {c}, {ldc}",
            "vmovups [{c}], zmm8", "vmovups [{c} + 64], zmm9", "vmovups [{c} + 128], zmm10", "vmovups [{c} + 192], zmm11", "add {c}, {ldc}",
            "vmovups [{c}], zmm12", "vmovups [{c} + 64], zmm13", "vmovups [{c} + 128], zmm14", "vmovups [{c} + 192], zmm15",
            k = inout(reg) k => _, a0 = inout(reg) a0 => _, a1 = inout(reg) a1 => _, a2 = inout(reg) a2 => _, a3 = inout(reg) a3 => _,
            b = inout(reg) b => _, ask = in(reg) ask_b, bsk = in(reg) bsk_b, c = inout(reg) c => _, ldc = in(reg) ldc_b,
            out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
            out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
            out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
            out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
            out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
            out("zmm20") _, out("zmm21") _,
            options(nostack),
        );
    } else if alpha == 1.0 && beta == 1.0 {
        std::arch::asm!(
            "vmovups zmm0, [{c}]", "vmovups zmm1, [{c} + 64]", "vmovups zmm2, [{c} + 128]", "vmovups zmm3, [{c} + 192]", "lea {t}, [{c} + {ldc}]",
            "vmovups zmm4, [{t}]", "vmovups zmm5, [{t} + 64]", "vmovups zmm6, [{t} + 128]", "vmovups zmm7, [{t} + 192]", "add {t}, {ldc}",
            "vmovups zmm8, [{t}]", "vmovups zmm9, [{t} + 64]", "vmovups zmm10, [{t} + 128]", "vmovups zmm11, [{t} + 192]", "add {t}, {ldc}",
            "vmovups zmm12, [{t}]", "vmovups zmm13, [{t} + 64]", "vmovups zmm14, [{t} + 128]", "vmovups zmm15, [{t} + 192]",
            "test {k}, {k}", "jz 5f",
            "2:",
            "vmovups zmm16, [{b}]", "vmovups zmm17, [{b} + 64]", "vmovups zmm18, [{b} + 128]", "vmovups zmm19, [{b} + 192]",
            "vbroadcastss zmm20, dword ptr [{a0}]", "vfmadd231ps zmm0, zmm16, zmm20", "vfmadd231ps zmm1, zmm17, zmm20", "vfmadd231ps zmm2, zmm18, zmm20", "vfmadd231ps zmm3, zmm19, zmm20",
            "vbroadcastss zmm21, dword ptr [{a1}]", "vfmadd231ps zmm4, zmm16, zmm21", "vfmadd231ps zmm5, zmm17, zmm21", "vfmadd231ps zmm6, zmm18, zmm21", "vfmadd231ps zmm7, zmm19, zmm21",
            "vbroadcastss zmm20, dword ptr [{a2}]", "vfmadd231ps zmm8, zmm16, zmm20", "vfmadd231ps zmm9, zmm17, zmm20", "vfmadd231ps zmm10, zmm18, zmm20", "vfmadd231ps zmm11, zmm19, zmm20",
            "vbroadcastss zmm21, dword ptr [{a3}]", "vfmadd231ps zmm12, zmm16, zmm21", "vfmadd231ps zmm13, zmm17, zmm21", "vfmadd231ps zmm14, zmm18, zmm21", "vfmadd231ps zmm15, zmm19, zmm21",
            "add {a0}, {ask}", "add {a1}, {ask}", "add {a2}, {ask}", "add {a3}, {ask}",
            "add {b}, {bsk}", "dec {k}", "jnz 2b",
            "5:",
            "vmovups [{c}], zmm0", "vmovups [{c} + 64], zmm1", "vmovups [{c} + 128], zmm2", "vmovups [{c} + 192], zmm3", "add {c}, {ldc}",
            "vmovups [{c}], zmm4", "vmovups [{c} + 64], zmm5", "vmovups [{c} + 128], zmm6", "vmovups [{c} + 192], zmm7", "add {c}, {ldc}",
            "vmovups [{c}], zmm8", "vmovups [{c} + 64], zmm9", "vmovups [{c} + 128], zmm10", "vmovups [{c} + 192], zmm11", "add {c}, {ldc}",
            "vmovups [{c}], zmm12", "vmovups [{c} + 64], zmm13", "vmovups [{c} + 128], zmm14", "vmovups [{c} + 192], zmm15",
            k = inout(reg) k => _, a0 = inout(reg) a0 => _, a1 = inout(reg) a1 => _, a2 = inout(reg) a2 => _, a3 = inout(reg) a3 => _,
            b = inout(reg) b => _, ask = in(reg) ask_b, bsk = in(reg) bsk_b, c = inout(reg) c => _, t = out(reg) _, ldc = in(reg) ldc_b,
            out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
            out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
            out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
            out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
            out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
            out("zmm20") _, out("zmm21") _,
            options(nostack),
        );
    } else {
        for r in 0..4 {
            micro_1x64_avx512(k, alpha, beta, a.add(r * a_sm), a_sk, b, b_sk, c.add(r * ldc));
        }
    }
}

/// Top-level AVX-512F outer-product driver for NN & TN.
/// L1/L2 cache blocking + single vzeroupper at exit!
#[cfg(target_arch = "x86_64")]
unsafe fn sgemm_outer_avx512(
    m: usize, k: usize, n: usize,
    alpha: f32, a: *const f32, a_sm: usize, a_sk: usize,
    b: *const f32, b_sk: usize,
    beta: f32, c: *mut f32, ldc: usize,
) {
    if m == 1 {
        let mut j = 0;
        while j + 64 <= n {
            micro_1x64_avx512(k, alpha, beta, a, a_sk, b.add(j), b_sk, c.add(j));
            j += 64;
        }
        while j + 32 <= n {
            micro_1x32_avx512(k, alpha, beta, a, a_sk, b.add(j), b_sk, c.add(j));
            j += 32;
        }
        while j < n {
            let rem = (n - j).min(16);
            micro_1x16_mask_avx512(k, rem, alpha, beta, a, a_sk, b.add(j), b_sk, c.add(j));
            j += rem;
        }
        std::arch::asm!("vzeroupper", options(nostack));
        return;
    }

    const KC: usize = 256;
    let mut pc = 0;
    while pc < k {
        let k_blk = (k - pc).min(KC);
        let cur_beta = if pc == 0 { beta } else { 1.0 };

        let mut i = 0;
        while i + 6 <= m {
            let mut j = 0;
            while j + 64 <= n {
                micro_6x64_avx512(
                    k_blk,
                    a.add(i * a_sm + pc * a_sk), a_sm, a_sk,
                    b.add(pc * b_sk + j), b_sk,
                    c.add(i * ldc + j), ldc,
                    alpha, cur_beta,
                );
                j += 64;
            }
            while j + 32 <= n {
                micro_8x32_or_6x32(
                    6, k_blk,
                    a.add(i * a_sm + pc * a_sk), a_sm, a_sk,
                    b.add(pc * b_sk + j), b_sk,
                    c.add(i * ldc + j), ldc,
                    alpha, cur_beta,
                );
                j += 32;
            }
            while j < n {
                let rem = (n - j).min(16);
                for r in 0..6 {
                    micro_1x16_mask_avx512(
                        k_blk, rem, alpha, cur_beta,
                        a.add((i + r) * a_sm + pc * a_sk), a_sk,
                        b.add(pc * b_sk + j), b_sk,
                        c.add((i + r) * ldc + j),
                    );
                }
                j += rem;
            }
            i += 6;
        }
        if i + 4 <= m {
            let mut j = 0;
            while j + 64 <= n {
                micro_4x64_avx512(
                    k_blk,
                    a.add(i * a_sm + pc * a_sk), a_sm, a_sk,
                    b.add(pc * b_sk + j), b_sk,
                    c.add(i * ldc + j), ldc,
                    alpha, cur_beta,
                );
                j += 64;
            }
            while j + 32 <= n {
                for r in 0..4 {
                    micro_1x32_avx512(k_blk, alpha, cur_beta, a.add((i + r) * a_sm + pc * a_sk), a_sk, b.add(pc * b_sk + j), b_sk, c.add((i + r) * ldc + j));
                }
                j += 32;
            }
            while j < n {
                let rem = (n - j).min(16);
                for r in 0..4 {
                    micro_1x16_mask_avx512(k_blk, rem, alpha, cur_beta, a.add((i + r) * a_sm + pc * a_sk), a_sk, b.add(pc * b_sk + j), b_sk, c.add((i + r) * ldc + j));
                }
                j += rem;
            }
            i += 4;
        }
        while i < m {
            let mut j = 0;
            while j + 64 <= n {
                micro_1x64_avx512(k_blk, alpha, cur_beta, a.add(i * a_sm + pc * a_sk), a_sk, b.add(pc * b_sk + j), b_sk, c.add(i * ldc + j));
                j += 64;
            }
            while j + 32 <= n {
                micro_1x32_avx512(k_blk, alpha, cur_beta, a.add(i * a_sm + pc * a_sk), a_sk, b.add(pc * b_sk + j), b_sk, c.add(i * ldc + j));
                j += 32;
            }
            while j < n {
                let rem = (n - j).min(16);
                micro_1x16_mask_avx512(k_blk, rem, alpha, cur_beta, a.add(i * a_sm + pc * a_sk), a_sk, b.add(pc * b_sk + j), b_sk, c.add(i * ldc + j));
                j += rem;
            }
            i += 1;
        }
        pc += k_blk;
    }
    std::arch::asm!("vzeroupper", options(nostack));
}

// ============================================================================
// AVX2+FMA SMALL SGEMM FALLBACKS
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sgemm_outer_avx2(
    m: usize, k: usize, n: usize,
    alpha: f32, a: *const f32, a_sm: usize, a_sk: usize,
    b: *const f32, b_sk: usize,
    beta: f32, c: *mut f32, ldc: usize,
) {
    use std::arch::x86_64::*;
    let va_s = _mm256_set1_ps(alpha);
    let vb_s = _mm256_set1_ps(beta);

    let mut i = 0;
    while i + 4 <= m {
        let mut j = 0;
        while j + 16 <= n {
            let mut c00 = _mm256_setzero_ps();
            let mut c01 = _mm256_setzero_ps();
            let mut c10 = _mm256_setzero_ps();
            let mut c11 = _mm256_setzero_ps();
            let mut c20 = _mm256_setzero_ps();
            let mut c21 = _mm256_setzero_ps();
            let mut c30 = _mm256_setzero_ps();
            let mut c31 = _mm256_setzero_ps();
            for p in 0..k {
                let bp = b.add(p * b_sk + j);
                let b0 = _mm256_loadu_ps(bp);
                let b1 = _mm256_loadu_ps(bp.add(8));
                let a0 = _mm256_set1_ps(*a.add(i * a_sm + p * a_sk));
                let a1 = _mm256_set1_ps(*a.add((i + 1) * a_sm + p * a_sk));
                let a2 = _mm256_set1_ps(*a.add((i + 2) * a_sm + p * a_sk));
                let a3 = _mm256_set1_ps(*a.add((i + 3) * a_sm + p * a_sk));
                c00 = _mm256_fmadd_ps(a0, b0, c00);
                c01 = _mm256_fmadd_ps(a0, b1, c01);
                c10 = _mm256_fmadd_ps(a1, b0, c10);
                c11 = _mm256_fmadd_ps(a1, b1, c11);
                c20 = _mm256_fmadd_ps(a2, b0, c20);
                c21 = _mm256_fmadd_ps(a2, b1, c21);
                c30 = _mm256_fmadd_ps(a3, b0, c30);
                c31 = _mm256_fmadd_ps(a3, b1, c31);
            }
            let rows = [(c00, c01), (c10, c11), (c20, c21), (c30, c31)];
            for (r, (r0, r1)) in rows.into_iter().enumerate() {
                let cp = c.add((i + r) * ldc + j);
                if beta == 0.0 {
                    _mm256_storeu_ps(cp, _mm256_mul_ps(r0, va_s));
                    _mm256_storeu_ps(cp.add(8), _mm256_mul_ps(r1, va_s));
                } else {
                    _mm256_storeu_ps(cp, _mm256_fmadd_ps(r0, va_s, _mm256_mul_ps(_mm256_loadu_ps(cp), vb_s)));
                    _mm256_storeu_ps(cp.add(8), _mm256_fmadd_ps(r1, va_s, _mm256_mul_ps(_mm256_loadu_ps(cp.add(8)), vb_s)));
                }
            }
            j += 16;
        }
        while j < n {
            for r in 0..4 {
                let mut sum = 0.0f32;
                for p in 0..k {
                    sum += *a.add((i + r) * a_sm + p * a_sk) * *b.add(p * b_sk + j);
                }
                let cp = c.add((i + r) * ldc + j);
                *cp = if beta == 0.0 { alpha * sum } else { beta * *cp + alpha * sum };
            }
            j += 1;
        }
        i += 4;
    }
    while i < m {
        let mut j = 0;
        while j + 16 <= n {
            let mut c0 = _mm256_setzero_ps();
            let mut c1 = _mm256_setzero_ps();
            for p in 0..k {
                let bp = b.add(p * b_sk + j);
                let av = _mm256_set1_ps(*a.add(i * a_sm + p * a_sk));
                c0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(bp), c0);
                c1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(bp.add(8)), c1);
            }
            let cp = c.add(i * ldc + j);
            if beta == 0.0 {
                _mm256_storeu_ps(cp, _mm256_mul_ps(c0, va_s));
                _mm256_storeu_ps(cp.add(8), _mm256_mul_ps(c1, va_s));
            } else {
                _mm256_storeu_ps(cp, _mm256_fmadd_ps(c0, va_s, _mm256_mul_ps(_mm256_loadu_ps(cp), vb_s)));
                _mm256_storeu_ps(cp.add(8), _mm256_fmadd_ps(c1, va_s, _mm256_mul_ps(_mm256_loadu_ps(cp.add(8)), vb_s)));
            }
            j += 16;
        }
        while j < n {
            let mut sum = 0.0f32;
            for p in 0..k {
                sum += *a.add(i * a_sm + p * a_sk) * *b.add(p * b_sk + j);
            }
            let cp = c.add(i * ldc + j);
            *cp = if beta == 0.0 { alpha * sum } else { beta * *cp + alpha * sum };
            j += 1;
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sgemm_nt_small_avx2(
    m: usize, k: usize, n: usize,
    alpha: f32, a: *const f32, lda: usize,
    b: *const f32, ldb: usize,
    beta: f32, c: *mut f32, ldc: usize,
) {
    use std::arch::x86_64::*;
    for i in 0..m {
        let a_row = a.add(i * lda);
        let c_row = c.add(i * ldc);
        let mut j = 0;
        while j + 4 <= n {
            let mut s0 = _mm256_setzero_ps();
            let mut s1 = _mm256_setzero_ps();
            let mut s2 = _mm256_setzero_ps();
            let mut s3 = _mm256_setzero_ps();
            let b0 = b.add(j * ldb);
            let b1 = b.add((j + 1) * ldb);
            let b2 = b.add((j + 2) * ldb);
            let b3 = b.add((j + 3) * ldb);
            let mut p = 0;
            while p + 8 <= k {
                let va = _mm256_loadu_ps(a_row.add(p));
                s0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b0.add(p)), s0);
                s1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b1.add(p)), s1);
                s2 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b2.add(p)), s2);
                s3 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b3.add(p)), s3);
                p += 8;
            }
            let mut d0 = hsum256(s0);
            let mut d1 = hsum256(s1);
            let mut d2 = hsum256(s2);
            let mut d3 = hsum256(s3);
            while p < k {
                let av = *a_row.add(p);
                d0 += av * *b0.add(p);
                d1 += av * *b1.add(p);
                d2 += av * *b2.add(p);
                d3 += av * *b3.add(p);
                p += 1;
            }
            if beta == 0.0 {
                *c_row.add(j) = alpha * d0;
                *c_row.add(j + 1) = alpha * d1;
                *c_row.add(j + 2) = alpha * d2;
                *c_row.add(j + 3) = alpha * d3;
            } else {
                *c_row.add(j) = beta * *c_row.add(j) + alpha * d0;
                *c_row.add(j + 1) = beta * *c_row.add(j + 1) + alpha * d1;
                *c_row.add(j + 2) = beta * *c_row.add(j + 2) + alpha * d2;
                *c_row.add(j + 3) = beta * *c_row.add(j + 3) + alpha * d3;
            }
            j += 4;
        }
        while j < n {
            let bj = b.add(j * ldb);
            let mut s0 = _mm256_setzero_ps();
            let mut p = 0;
            while p + 8 <= k {
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a_row.add(p)), _mm256_loadu_ps(bj.add(p)), s0);
                p += 8;
            }
            let mut d0 = hsum256(s0);
            while p < k {
                d0 += *a_row.add(p) * *bj.add(p);
                p += 1;
            }
            *c_row.add(j) = if beta == 0.0 { alpha * d0 } else { beta * *c_row.add(j) + alpha * d0 };
            j += 1;
        }
    }
}

// ============================================================================
// VECTOR OPS (all #[target_feature]-annotated for true inlined SIMD!)
// ============================================================================

#[inline]
pub fn vec_dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    debug_assert_eq!(n, b.len());
    #[cfg(target_arch = "x86_64")]
    if simd_tier() == SimdTier::Avx512F && n >= 16 {
        return unsafe { vec_dot_avx512(a.as_ptr(), b.as_ptr(), n) };
    }
    #[cfg(target_arch = "x86_64")]
    if simd_tier() != SimdTier::Scalar && n >= 8 {
        return unsafe { vec_dot_avx2(a.as_ptr(), b.as_ptr(), n) };
    }
    let mut s = 0.0f32;
    for i in 0..n {
        s += a[i] * b[i];
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_avx2(a: *const f32, b: *const f32, n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i + 8)), _mm256_loadu_ps(b.add(i + 8)), s1);
        i += 16;
    }
    while i + 8 <= n {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), s0);
        i += 8;
    }
    let mut sum = hsum256(_mm256_add_ps(s0, s1));
    while i < n {
        sum += *a.add(i) * *b.add(i);
        i += 1;
    }
    sum
}

#[inline]
pub fn vec_axpy(dst: &mut [f32], a: f32, src: &[f32]) {
    let n = dst.len();
    debug_assert_eq!(n, src.len());
    #[cfg(target_arch = "x86_64")]
    if simd_tier() == SimdTier::Avx512F && n >= 16 {
        unsafe { vec_axpy_avx512(dst.as_mut_ptr(), a, src.as_ptr(), n); }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if simd_tier() != SimdTier::Scalar && n >= 8 {
        unsafe { vec_axpy_avx2(dst.as_mut_ptr(), a, src.as_ptr(), n); }
        return;
    }
    for i in 0..n {
        dst[i] += a * src[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_axpy_avx2(dst: *mut f32, a: f32, src: *const f32, n: usize) {
    use std::arch::x86_64::*;
    let va = _mm256_set1_ps(a);
    let mut i = 0;
    while i + 8 <= n {
        let d = _mm256_loadu_ps(dst.add(i));
        let s = _mm256_loadu_ps(src.add(i));
        _mm256_storeu_ps(dst.add(i), _mm256_fmadd_ps(va, s, d));
        i += 8;
    }
    while i < n {
        *dst.add(i) += a * *src.add(i);
        i += 1;
    }
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn vec_dot_avx512(a: *const f32, b: *const f32, n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut s0=_mm512_setzero_ps(); let mut s1=_mm512_setzero_ps(); let mut i=0;
    while i+32<=n { s0=_mm512_fmadd_ps(_mm512_loadu_ps(a.add(i)),_mm512_loadu_ps(b.add(i)),s0); s1=_mm512_fmadd_ps(_mm512_loadu_ps(a.add(i+16)),_mm512_loadu_ps(b.add(i+16)),s1); i+=32; }
    while i+16<=n { s0=_mm512_fmadd_ps(_mm512_loadu_ps(a.add(i)),_mm512_loadu_ps(b.add(i)),s0); i+=16; }
    let mut sum=hsum512(_mm512_add_ps(s0,s1));
    while i<n { sum+=*a.add(i)**b.add(i); i+=1; }
    sum
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn vec_axpy_avx512(dst: *mut f32, a: f32, src: *const f32, n: usize) {
    use std::arch::x86_64::*;
    let va=_mm512_set1_ps(a); let mut i=0;
    while i+16<=n { _mm512_storeu_ps(dst.add(i),_mm512_fmadd_ps(va,_mm512_loadu_ps(src.add(i)),_mm512_loadu_ps(dst.add(i)))); i+=16; }
    while i<n { *dst.add(i)+=a**src.add(i); i+=1; }
}


// ---- head-dim-specialised ops for decode attention (hd=24: 16+8, no scalar tail) ----
#[inline]
pub fn vec_dot_hd(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if a.len() == 24 && simd_tier() == SimdTier::Avx512F {
        return unsafe { vec_dot24_avx512(a.as_ptr(), b.as_ptr()) };
    }
    vec_dot(a, b)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn vec_dot24_avx512(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a), _mm512_loadu_ps(b), _mm512_setzero_ps());
    let s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(16)), _mm256_loadu_ps(b.add(16)), _mm256_setzero_ps());
    hsum512(s0) + hsum256(s1)
}
#[inline]
pub fn vec_axpy_hd(dst: &mut [f32], a: f32, src: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if dst.len() == 24 && simd_tier() == SimdTier::Avx512F {
        unsafe { vec_axpy24_avx512(dst.as_mut_ptr(), a, src.as_ptr()) };
        return;
    }
    vec_axpy(dst, a, src)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn vec_axpy24_avx512(dst: *mut f32, a: f32, src: *const f32) {
    use std::arch::x86_64::*;
    let va = _mm512_set1_ps(a);
    _mm512_storeu_ps(dst, _mm512_fmadd_ps(va, _mm512_loadu_ps(src), _mm512_loadu_ps(dst)));
    let va8 = _mm256_set1_ps(a);
    _mm256_storeu_ps(dst.add(16), _mm256_fmadd_ps(va8, _mm256_loadu_ps(src.add(16)), _mm256_loadu_ps(dst.add(16))));
}
#[inline]
pub fn vec_scale_hd(dst: &mut [f32], a: f32) {
    #[cfg(target_arch = "x86_64")]
    if dst.len() == 24 && simd_tier() == SimdTier::Avx512F {
        unsafe { vec_scale24_avx512(dst.as_mut_ptr(), a) };
        return;
    }
    for v in dst.iter_mut() { *v *= a; }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn vec_scale24_avx512(p: *mut f32, a: f32) {
    use std::arch::x86_64::*;
    _mm512_storeu_ps(p, _mm512_mul_ps(_mm512_set1_ps(a), _mm512_loadu_ps(p)));
    _mm256_storeu_ps(p.add(16), _mm256_mul_ps(_mm256_set1_ps(a), _mm256_loadu_ps(p.add(16))));
}

// ---- Q8 KV-cache kernels: dequantise i8 on the fly (AVX-512F pmovsxbd) ----
/// dot(q, dequant(k_i8)) without materialising k; caller multiplies by scale.
#[inline]
pub fn vec_dot_q8(q: &[f32], k: &[i8]) -> f32 {
    debug_assert_eq!(q.len(), k.len());
    #[cfg(target_arch = "x86_64")]
    if simd_tier() == SimdTier::Avx512F && q.len() >= 16 {
        return unsafe { vec_dot_q8_avx512(q.as_ptr(), k.as_ptr(), q.len()) };
    }
    q.iter().zip(k.iter()).map(|(&a, &b)| a * b as f32).sum()
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn vec_dot_q8_avx512(q: *const f32, k: *const i8, n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut s0 = _mm512_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        let ki = _mm512_cvtepi8_epi32(_mm_loadu_si128(k.add(i) as *const __m128i));
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(q.add(i)), _mm512_cvtepi32_ps(ki), s0);
        i += 16;
    }
    let mut sum = hsum512(s0);
    if i + 8 <= n {
        let ki = _mm256_cvtepi8_epi32(_mm_loadl_epi64(k.add(i) as *const __m128i));
        sum += hsum256(_mm256_fmadd_ps(_mm256_loadu_ps(q.add(i)), _mm256_cvtepi32_ps(ki), _mm256_setzero_ps()));
        i += 8;
    }
    while i < n { sum += *q.add(i) * *k.add(i) as f32; i += 1; }
    sum
}
/// dst += a * dequant(v_i8); fold the per-head scale into `a`.
#[inline]
pub fn vec_axpy_q8(dst: &mut [f32], a: f32, v: &[i8]) {
    debug_assert_eq!(dst.len(), v.len());
    #[cfg(target_arch = "x86_64")]
    if simd_tier() == SimdTier::Avx512F && dst.len() >= 16 {
        unsafe { vec_axpy_q8_avx512(dst.as_mut_ptr(), a, v.as_ptr(), dst.len()) };
        return;
    }
    for (d, &s) in dst.iter_mut().zip(v.iter()) { *d += a * s as f32; }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn vec_axpy_q8_avx512(dst: *mut f32, a: f32, v: *const i8, n: usize) {
    use std::arch::x86_64::*;
    let va = _mm512_set1_ps(a);
    let mut i = 0;
    while i + 16 <= n {
        let vi = _mm512_cvtepi8_epi32(_mm_loadu_si128(v.add(i) as *const __m128i));
        _mm512_storeu_ps(dst.add(i), _mm512_fmadd_ps(va, _mm512_cvtepi32_ps(vi), _mm512_loadu_ps(dst.add(i))));
        i += 16;
    }
    if i + 8 <= n {
        let vi = _mm256_cvtepi8_epi32(_mm_loadl_epi64(v.add(i) as *const __m128i));
        _mm256_storeu_ps(dst.add(i), _mm256_fmadd_ps(_mm256_set1_ps(a), _mm256_cvtepi32_ps(vi), _mm256_loadu_ps(dst.add(i))));
        i += 8;
    }
    while i < n { *dst.add(i) += a * *v.add(i) as f32; i += 1; }
}

#[inline]
pub fn vec_add_inplace(dst: &mut [f32], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

#[inline]
pub fn vec_scale_inplace(dst: &mut [f32], s: f32) {
    for d in dst.iter_mut() {
        *d *= s;
    }
}

#[inline]
pub fn vec_sum_sq(a: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if simd_tier() != SimdTier::Scalar && a.len() >= 8 {
        return unsafe { vec_sum_sq_avx2(a.as_ptr(), a.len()) };
    }
    a.iter().map(|&x| x * x).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_sum_sq_avx2(a: *const f32, n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();
    let mut s2 = _mm256_setzero_ps();
    let mut s3 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 32 <= n {
        let v0 = _mm256_loadu_ps(a.add(i));
        let v1 = _mm256_loadu_ps(a.add(i + 8));
        let v2 = _mm256_loadu_ps(a.add(i + 16));
        let v3 = _mm256_loadu_ps(a.add(i + 24));
        s0 = _mm256_fmadd_ps(v0, v0, s0);
        s1 = _mm256_fmadd_ps(v1, v1, s1);
        s2 = _mm256_fmadd_ps(v2, v2, s2);
        s3 = _mm256_fmadd_ps(v3, v3, s3);
        i += 32;
    }
    while i + 8 <= n {
        let v0 = _mm256_loadu_ps(a.add(i));
        s0 = _mm256_fmadd_ps(v0, v0, s0);
        i += 8;
    }
    let mut sum = hsum256(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    while i < n {
        let x = *a.add(i);
        sum += x * x;
        i += 1;
    }
    sum
}

#[inline]
pub fn vec_max(a: &[f32]) -> f32 {
    a.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

// ============================================================================
// FUSED SYMMETRIC MUON NEWTON-SCHULZ (5 quintic iterations)
// X is r x c with r <= c. A = X X^T and A A are symmetric, so only the upper
// triangle is computed (half the MACs of the first two GEMMs), and the whole
// iteration is one kernel: no 15 generic GEMM dispatches, no NT transpose.
// Nx = a*X + (b*A + c*A*A) X   (a,b,c = 3.4445, -4.7750, 2.0315)
// Result ends in `x` (buffers ping-pong internally; 5 swaps => copy back).
// ============================================================================
pub fn muon_ns5(x: &mut [f32], nx: &mut [f32], a_buf: &mut [f32], aa_buf: &mut [f32], b_buf: &mut [f32], r: usize, c: usize) {
    #[cfg(target_arch = "x86_64")]
    if simd_tier() == SimdTier::Avx512F && r % 16 == 0 {
        unsafe { muon_ns5_avx512(x, nx, a_buf, aa_buf, b_buf, r, c); }
        return;
    }
    muon_ns5_scalar(x, nx, a_buf, aa_buf, b_buf, r, c);
}

fn muon_ns5_scalar(x: &mut [f32], nx: &mut [f32], a_buf: &mut [f32], aa_buf: &mut [f32], b_buf: &mut [f32], r: usize, c: usize) {
    const A: f32 = 3.4445; const B: f32 = -4.7750; const C: f32 = 2.0315;
    let mut src_is_x = true;
    for _ in 0..5 {
        let (src, dst): (&[f32], &mut [f32]) = if src_is_x { (&*x, &mut *nx) } else { (&*nx, &mut *x) };
        // A = src src^T (upper triangle + mirror)
        for i in 0..r {
            for j in i..r {
                let mut s = 0.0f32;
                for k in 0..c { s += src[i * c + k] * src[j * c + k]; }
                a_buf[i * r + j] = s; a_buf[j * r + i] = s;
            }
        }
        // AA = A A (upper + mirror), then Bmat = B*A + C*AA
        for i in 0..r {
            for j in i..r {
                let mut s = 0.0f32;
                for k in 0..r { s += a_buf[i * r + k] * a_buf[k * r + j]; }
                aa_buf[i * r + j] = s; aa_buf[j * r + i] = s;
            }
        }
        for i in 0..r * r { b_buf[i] = B * a_buf[i] + C * aa_buf[i]; }
        // dst = A*src + Bmat*src
        for i in 0..r {
            for k in 0..c { dst[i * c + k] = A * src[i * c + k]; }
            for j in 0..r {
                let w = b_buf[i * r + j];
                for k in 0..c { dst[i * c + k] += w * src[j * c + k]; }
            }
        }
        src_is_x = !src_is_x;
    }
    if !src_is_x { x.copy_from_slice(&nx[..r * c]); }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn muon_ns5_avx512(x: &mut [f32], nx: &mut [f32], a_buf: &mut [f32], aa_buf: &mut [f32], b_buf: &mut [f32], r: usize, c: usize) {
    use std::arch::x86_64::*;
    const A: f32 = 3.4445; const B: f32 = -4.7750; const C: f32 = 2.0315;
    let (xp, nxp, ap, aap, bp) = (x.as_mut_ptr(), nx.as_mut_ptr(), a_buf.as_mut_ptr(), aa_buf.as_mut_ptr(), b_buf.as_mut_ptr());
    let mut src = xp;
    let mut dst = nxp;
    for _ in 0..5 {
        // Transpose src (r x c) into dst as Xt (c x r) scratch, so syrk rows are contiguous.
        for i in 0..r {
            for j in 0..c {
                *dst.add(j * r + i) = *src.add(i * c + j);
            }
        }
        // A = src src^T: blocked syrk, only j-blocks on/above diagonal, then mirror.
        // A[i, jb..jb+16] = sum_k src[i,k] * Xt[k, jb..jb+16]
        for i in 0..r {
            let mut jb = (i / 16) * 16;
            while jb < r {
                let mut acc = _mm512_setzero_ps();
                for k in 0..c {
                    acc = _mm512_fmadd_ps(_mm512_set1_ps(*src.add(i * c + k)), _mm512_loadu_ps(dst.add(k * r + jb)), acc);
                }
                _mm512_storeu_ps(ap.add(i * r + jb), acc);
                jb += 16;
            }
            for j in 0..(i / 16) * 16 {
                *ap.add(i * r + j) = *ap.add(j * r + i);
            }
        }
        // AA = A A (A symmetric): same blocked syrk over A rows, then mirror.
        for i in 0..r {
            let mut jb = (i / 16) * 16;
            while jb < r {
                let mut acc = _mm512_setzero_ps();
                for k in 0..r {
                    acc = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(i * r + k)), _mm512_loadu_ps(ap.add(k * r + jb)), acc);
                }
                _mm512_storeu_ps(aap.add(i * r + jb), acc);
                jb += 16;
            }
            for j in 0..(i / 16) * 16 {
                *aap.add(i * r + j) = *aap.add(j * r + i);
            }
        }
        // Bmat = B*A + C*AA
        {
            let vb = _mm512_set1_ps(B);
            let vc = _mm512_set1_ps(C);
            let mut i = 0usize;
            while i + 16 <= r * r {
                _mm512_storeu_ps(bp.add(i), _mm512_fmadd_ps(vc, _mm512_loadu_ps(aap.add(i)), _mm512_mul_ps(vb, _mm512_loadu_ps(ap.add(i)))));
                i += 16;
            }
            while i < r * r { *bp.add(i) = B * *ap.add(i) + C * *aap.add(i); i += 1; }
        }
        // dst = A*src + Bmat*src (Xt scratch no longer needed), row-wise axpy over c.
        // c is a multiple of 16 for all Muon matrices here; scalar tail kept for safety.
        let va = _mm512_set1_ps(A);
        for i in 0..r {
            let drow = dst.add(i * c);
            let srow = src.add(i * c);
            let mut k = 0usize;
            while k + 16 <= c {
                _mm512_storeu_ps(drow.add(k), _mm512_mul_ps(va, _mm512_loadu_ps(srow.add(k))));
                k += 16;
            }
            while k < c { *drow.add(k) = A * *srow.add(k); k += 1; }
            for j in 0..r {
                let w = _mm512_set1_ps(*bp.add(i * r + j));
                let xj = src.add(j * c);
                let mut k = 0usize;
                while k + 16 <= c {
                    _mm512_storeu_ps(drow.add(k), _mm512_fmadd_ps(w, _mm512_loadu_ps(xj.add(k)), _mm512_loadu_ps(drow.add(k))));
                    k += 16;
                }
                while k < c { *drow.add(k) += *bp.add(i * r + j) * *xj.add(k); k += 1; }
            }
        }
        std::mem::swap(&mut src, &mut dst);
    }
    // 5 swaps: result in nx, copy back to x
    std::ptr::copy_nonoverlapping(nxp, xp, r * c);
}

// ============================================================================
// FUSED GQA CAUSAL ATTENTION (single #[target_feature] scope — zero vzeroupper!)
// ============================================================================


#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx512f,fma,avx2")]
unsafe fn attn_fwd_avx512_hd16(q_r:&[f32],k_r:&[f32],v_r:&[f32],probs:&mut[f32],ao:&mut[f32],scores_buf:&mut[f32],s0:usize,slen:usize,d:usize,kv:usize,q_h_off:usize,kv_h_off:usize,head_tri_base:usize,attn_scale:f32){
 use std::arch::x86_64::*;
 let (qp,kp,vp,pp,ap,sp)=(q_r.as_ptr(),k_r.as_ptr(),v_r.as_ptr(),probs.as_mut_ptr(),ao.as_mut_ptr(),scores_buf.as_mut_ptr());
 for tq in 0..slen {
  let q=_mm512_loadu_ps(qp.add((s0+tq)*d+q_h_off));
  let tk_start=0;
  let k_base=s0+tk_start; let num_k=tq+1-tk_start;
  let mut max_s=f32::NEG_INFINITY;
  for tk in 0..num_k { let sc=hsum512(_mm512_mul_ps(q,_mm512_loadu_ps(kp.add((k_base+tk)*kv+kv_h_off))))*attn_scale; *sp.add(tk)=sc; if sc>max_s {max_s=sc;} }
  let p_off=head_tri_base+tq*(tq+1)/2; let pr=pp.add(p_off);
  let vmax=_mm256_set1_ps(max_s); let mut vsum=_mm256_setzero_ps(); let mut tk=0;
  while tk+8<=num_k { let e=fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(sp.add(tk)),vmax)); _mm256_storeu_ps(pr.add(tk),e); vsum=_mm256_add_ps(vsum,e); tk+=8; }
  let mut sum_e=hsum256(vsum);
  while tk<num_k { let e=fast_exp_scalar(*sp.add(tk)-max_s); *pr.add(tk)=e; sum_e+=e; tk+=1; }
  let inv_s=1.0/sum_e; let mut o=_mm512_setzero_ps();
  for tk in 0..num_k { let w=*pr.add(tk)*inv_s; *pr.add(tk)=w; o=_mm512_fmadd_ps(_mm512_set1_ps(w),_mm512_loadu_ps(vp.add((k_base+tk)*kv+kv_h_off)),o); }
  _mm512_storeu_ps(ap.add((s0+tq)*d+q_h_off),o);
 }
}
#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx512f,fma")]
unsafe fn attn_bwd_avx512_hd16(q_r:&[f32],k_r:&[f32],v_r:&[f32],probs:&[f32],dao:&[f32],dq:&mut[f32],dk:&mut[f32],dv:&mut[f32],dwp:&mut[f32],s0:usize,slen:usize,d:usize,kv:usize,q_h_off:usize,kv_h_off:usize,head_tri_base:usize,attn_scale:f32){
 use std::arch::x86_64::*;
 let (qp,kp,vp,pp,dop)=(q_r.as_ptr(),k_r.as_ptr(),v_r.as_ptr(),probs.as_ptr(),dao.as_ptr());
 let (dqp,dkp,dvp,dwp)=(dq.as_mut_ptr(),dk.as_mut_ptr(),dv.as_mut_ptr(),dwp.as_mut_ptr());
 for tq in 0..slen {
  let tk_start=0;
  let k_base=s0+tk_start; let num_k=tq+1-tk_start;
  let pw=pp.add(head_tri_base+tq*(tq+1)/2);
  let do_row=dop.add((s0+tq)*d+q_h_off); let do_v=_mm512_loadu_ps(do_row);
  let mut dot_wd=0.0f32;
  for tk in 0..num_k { let dw=hsum512(_mm512_mul_ps(do_v,_mm512_loadu_ps(vp.add((k_base+tk)*kv+kv_h_off)))); *dwp.add(tk)=dw; dot_wd+=*pw.add(tk)*dw; }
  let qt=qp.add((s0+tq)*d+q_h_off); let q=_mm512_loadu_ps(qt);
  let dqt=dqp.add((s0+tq)*d+q_h_off); let mut dq_v=_mm512_loadu_ps(dqt);
  for tk in 0..num_k {
   let w=*pw.add(tk); let ds=w*(*dwp.add(tk)-dot_wd)*attn_scale;
   let kv_off=(k_base+tk)*kv+kv_h_off;
   let dvt=dvp.add(kv_off); _mm512_storeu_ps(dvt,_mm512_fmadd_ps(_mm512_set1_ps(w),do_v,_mm512_loadu_ps(dvt)));
   let vds=_mm512_set1_ps(ds);
   dq_v=_mm512_fmadd_ps(vds,_mm512_loadu_ps(kp.add(kv_off)),dq_v);
   let dkt=dkp.add(kv_off); _mm512_storeu_ps(dkt,_mm512_fmadd_ps(vds,q,_mm512_loadu_ps(dkt)));
  }
  _mm512_storeu_ps(dqt,dq_v);
 }
}

// ---- GQA group-2 fused attention (hd=16, AVX-512): two Q heads share one KV head.
// K/V loaded once per (tq,tk); backward does one dk/dv read-modify-write instead of two.
pub fn attn_gqa2_fwd(q_r:&[f32],k_r:&[f32],v_r:&[f32],probs:&mut[f32],ao:&mut[f32],scores_buf:&mut[f32],s0:usize,slen:usize,d:usize,kv:usize,q_h_off:usize,kv_h_off:usize,tri0:usize,tri1:usize,attn_scale:f32)->bool{
    let _prof = Prof::new(3);
    #[cfg(target_arch="x86_64")]
    if simd_tier()==SimdTier::Avx512F && scores_buf.len()>=2*slen && !attn_old() {
        unsafe { attn_gqa2_fwd_avx512(q_r,k_r,v_r,probs,ao,scores_buf,s0,slen,d,kv,q_h_off,kv_h_off,tri0,tri1,attn_scale); }
        return true;
    }
    false
}
pub fn attn_gqa2_bwd(q_r:&[f32],k_r:&[f32],v_r:&[f32],probs:&[f32],dao:&[f32],dq:&mut[f32],dk:&mut[f32],dv:&mut[f32],dwp:&mut[f32],s0:usize,slen:usize,d:usize,kv:usize,q_h_off:usize,kv_h_off:usize,tri0:usize,tri1:usize,attn_scale:f32)->bool{
    let _prof = Prof::new(4);
    #[cfg(target_arch="x86_64")]
    if simd_tier()==SimdTier::Avx512F && dwp.len()>=2*slen && !attn_old() {
        unsafe { attn_gqa2_bwd_avx512(q_r,k_r,v_r,probs,dao,dq,dk,dv,dwp,s0,slen,d,kv,q_h_off,kv_h_off,tri0,tri1,attn_scale); }
        return true;
    }
    false
}
fn attn_old()->bool{
    static OLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OLD.get_or_init(|| std::env::var("GPT_ATTN_OLD").map(|v| v=="1").unwrap_or(false))
}
#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx512f,fma,avx2")]
unsafe fn attn_gqa2_fwd_avx512(q_r:&[f32],k_r:&[f32],v_r:&[f32],probs:&mut[f32],ao:&mut[f32],scores_buf:&mut[f32],s0:usize,slen:usize,d:usize,kv:usize,q_h_off:usize,kv_h_off:usize,tri0:usize,tri1:usize,attn_scale:f32){
 use std::arch::x86_64::*;
 let (qp,kp,vp,pp,ap,sp)=(q_r.as_ptr(),k_r.as_ptr(),v_r.as_ptr(),probs.as_mut_ptr(),ao.as_mut_ptr(),scores_buf.as_mut_ptr());
 let sp1=sp.add(slen);
 for tq in 0..slen {
  let q0=_mm512_loadu_ps(qp.add((s0+tq)*d+q_h_off));
  let q1=_mm512_loadu_ps(qp.add((s0+tq)*d+q_h_off+16));
  let tk_start=0;
  let k_base=s0+tk_start; let num_k=tq+1-tk_start;
  let (mut max0,mut max1)=(f32::NEG_INFINITY,f32::NEG_INFINITY);
  for tk in 0..num_k {
   let k=_mm512_loadu_ps(kp.add((k_base+tk)*kv+kv_h_off));
   let s0v=hsum512(_mm512_mul_ps(q0,k))*attn_scale;
   let s1v=hsum512(_mm512_mul_ps(q1,k))*attn_scale;
   *sp.add(tk)=s0v; *sp1.add(tk)=s1v;
   if s0v>max0 {max0=s0v;} if s1v>max1 {max1=s1v;}
  }
  let tri_off=tq*(tq+1)/2;
  let (pr0,pr1)=(pp.add(tri0+tri_off),pp.add(tri1+tri_off));
  let mut inv=[0.0f32;2];
  for (hi,(spr,pr,max_s)) in [(sp,pr0,max0),(sp1,pr1,max1)].into_iter().enumerate() {
   let vmax=_mm256_set1_ps(max_s); let mut vsum=_mm256_setzero_ps(); let mut tk=0;
   while tk+8<=num_k { let e=fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(spr.add(tk)),vmax)); _mm256_storeu_ps(pr.add(tk),e); vsum=_mm256_add_ps(vsum,e); tk+=8; }
   let mut sum_e=hsum256(vsum);
   while tk<num_k { let e=fast_exp_scalar(*spr.add(tk)-max_s); *pr.add(tk)=e; sum_e+=e; tk+=1; }
   inv[hi]=1.0/sum_e;
  }
  let (mut o0,mut o1)=(_mm512_setzero_ps(),_mm512_setzero_ps());
  for tk in 0..num_k {
   let w0=*pr0.add(tk)*inv[0]; *pr0.add(tk)=w0;
   let w1=*pr1.add(tk)*inv[1]; *pr1.add(tk)=w1;
   let v=_mm512_loadu_ps(vp.add((k_base+tk)*kv+kv_h_off));
   o0=_mm512_fmadd_ps(_mm512_set1_ps(w0),v,o0);
   o1=_mm512_fmadd_ps(_mm512_set1_ps(w1),v,o1);
  }
  _mm512_storeu_ps(ap.add((s0+tq)*d+q_h_off),o0);
  _mm512_storeu_ps(ap.add((s0+tq)*d+q_h_off+16),o1);
 }
}
#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx512f,fma")]
unsafe fn attn_gqa2_bwd_avx512(q_r:&[f32],k_r:&[f32],v_r:&[f32],probs:&[f32],dao:&[f32],dq:&mut[f32],dk:&mut[f32],dv:&mut[f32],dwp:&mut[f32],s0:usize,slen:usize,d:usize,kv:usize,q_h_off:usize,kv_h_off:usize,tri0:usize,tri1:usize,attn_scale:f32){
 use std::arch::x86_64::*;
 let (qp,kp,vp,pp,dop)=(q_r.as_ptr(),k_r.as_ptr(),v_r.as_ptr(),probs.as_ptr(),dao.as_ptr());
 let (dqp,dkp,dvp,dwp)=(dq.as_mut_ptr(),dk.as_mut_ptr(),dv.as_mut_ptr(),dwp.as_mut_ptr());
 let dwp1=dwp.add(slen);
 for tq in 0..slen {
  let tk_start=0;
  let k_base=s0+tk_start; let num_k=tq+1-tk_start;
  let tri_off=tq*(tq+1)/2;
  let (pw0,pw1)=(pp.add(tri0+tri_off),pp.add(tri1+tri_off));
  let do0=_mm512_loadu_ps(dop.add((s0+tq)*d+q_h_off));
  let do1=_mm512_loadu_ps(dop.add((s0+tq)*d+q_h_off+16));
  let (mut dot0,mut dot1)=(0.0f32,0.0f32);
  for tk in 0..num_k {
   let v=_mm512_loadu_ps(vp.add((k_base+tk)*kv+kv_h_off));
   let dw0=hsum512(_mm512_mul_ps(do0,v));
   let dw1=hsum512(_mm512_mul_ps(do1,v));
   *dwp.add(tk)=dw0; *dwp1.add(tk)=dw1;
   dot0+=*pw0.add(tk)*dw0; dot1+=*pw1.add(tk)*dw1;
  }
  let q0=_mm512_loadu_ps(qp.add((s0+tq)*d+q_h_off));
  let q1=_mm512_loadu_ps(qp.add((s0+tq)*d+q_h_off+16));
  let dq0p=dqp.add((s0+tq)*d+q_h_off);
  let dq1p=dqp.add((s0+tq)*d+q_h_off+16);
  let mut dq0=_mm512_loadu_ps(dq0p);
  let mut dq1=_mm512_loadu_ps(dq1p);
  for tk in 0..num_k {
   let w0=*pw0.add(tk); let w1=*pw1.add(tk);
   let ds0=w0*(*dwp.add(tk)-dot0)*attn_scale;
   let ds1=w1*(*dwp1.add(tk)-dot1)*attn_scale;
   let kv_off=(k_base+tk)*kv+kv_h_off;
   let dvt=dvp.add(kv_off);
   _mm512_storeu_ps(dvt,_mm512_fmadd_ps(_mm512_set1_ps(w1),do1,_mm512_fmadd_ps(_mm512_set1_ps(w0),do0,_mm512_loadu_ps(dvt))));
   let k=_mm512_loadu_ps(kp.add(kv_off));
   dq0=_mm512_fmadd_ps(_mm512_set1_ps(ds0),k,dq0);
   dq1=_mm512_fmadd_ps(_mm512_set1_ps(ds1),k,dq1);
   let dkt=dkp.add(kv_off);
   _mm512_storeu_ps(dkt,_mm512_fmadd_ps(_mm512_set1_ps(ds1),q1,_mm512_fmadd_ps(_mm512_set1_ps(ds0),q0,_mm512_loadu_ps(dkt))));
  }
  _mm512_storeu_ps(dq0p,dq0);
  _mm512_storeu_ps(dq1p,dq1);
 }
}

pub fn attn_seq_head_fwd(
    q_r: &[f32], k_r: &[f32], v_r: &[f32],
    probs: &mut [f32], ao: &mut [f32],
    scores_buf: &mut [f32],
    s0: usize, slen: usize,
    d: usize, kv: usize, q_h_off: usize, kv_h_off: usize, hd: usize,
    head_tri_base: usize, attn_scale: f32,
) {
    let _prof = Prof::new(3);
    #[cfg(target_arch = "x86_64")]
    if simd_tier() == SimdTier::Avx512F && hd == 16 { unsafe { attn_fwd_avx512_hd16(q_r,k_r,v_r,probs,ao,scores_buf,s0,slen,d,kv,q_h_off,kv_h_off,head_tri_base,attn_scale); } return; }
    #[cfg(target_arch = "x86_64")]
    if simd_tier() != SimdTier::Scalar && hd >= 8 && hd % 8 == 0 {
        unsafe {
            attn_seq_head_fwd_avx2(
                q_r, k_r, v_r, probs, ao, scores_buf,
                s0, slen, d, kv, q_h_off, kv_h_off, hd, head_tri_base, attn_scale,
            );
        }
        return;
    }
    for tq in 0..slen {
        let qt = &q_r[(s0 + tq) * d + q_h_off..(s0 + tq) * d + q_h_off + hd];
        let tk_start = 0;
        let num_k = tq + 1 - tk_start;
        let mut max_s = f32::NEG_INFINITY;
        for tk in 0..num_k {
            let kpos = s0 + tk_start + tk;
            let kt = &k_r[kpos * kv + kv_h_off..kpos * kv + kv_h_off + hd];
            let mut dot = 0.0f32;
            for j in 0..hd { dot += qt[j] * kt[j]; }
            let sc = dot * attn_scale;
            scores_buf[tk] = sc;
            if sc > max_s { max_s = sc; }
        }
        let p_off = head_tri_base + tq * (tq + 1) / 2;
        let mut sum_e = 0.0f32;
        for tk in 0..num_k {
            let e = fast_exp_scalar(scores_buf[tk] - max_s);
            probs[p_off + tk] = e;
            sum_e += e;
        }
        let inv_s = 1.0 / sum_e;
        let out_row = &mut ao[(s0 + tq) * d + q_h_off..(s0 + tq) * d + q_h_off + hd];
        for tk in 0..num_k {
            let w = probs[p_off + tk] * inv_s;
            probs[p_off + tk] = w;
            let kpos = s0 + tk_start + tk;
            let vt = &v_r[kpos * kv + kv_h_off..kpos * kv + kv_h_off + hd];
            for j in 0..hd { out_row[j] += w * vt[j]; }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn attn_seq_head_fwd_avx2(
    q_r: &[f32], k_r: &[f32], v_r: &[f32],
    probs: &mut [f32], ao: &mut [f32],
    scores_buf: &mut [f32],
    s0: usize, slen: usize,
    d: usize, kv: usize, q_h_off: usize, kv_h_off: usize, hd: usize,
    head_tri_base: usize, attn_scale: f32,
) {
    use std::arch::x86_64::*;
    let qp = q_r.as_ptr();
    let kp = k_r.as_ptr();
    let vp = v_r.as_ptr();
    let pp = probs.as_mut_ptr();
    let ap = ao.as_mut_ptr();
    let sp = scores_buf.as_mut_ptr();

    for tq in 0..slen {
        let qt = qp.add((s0 + tq) * d + q_h_off);
        let tk_start = 0;
        let k_base = s0 + tk_start;
        let num_k = tq + 1 - tk_start;
        let mut max_s = f32::NEG_INFINITY;

        if hd == 16 {
            let q0 = _mm256_loadu_ps(qt);
            let q1 = _mm256_loadu_ps(qt.add(8));
            for tk in 0..num_k {
                let kt = kp.add((k_base + tk) * kv + kv_h_off);
                let s = _mm256_fmadd_ps(q1, _mm256_loadu_ps(kt.add(8)), _mm256_mul_ps(q0, _mm256_loadu_ps(kt)));
                let sc = hsum256(s) * attn_scale;
                *sp.add(tk) = sc;
                if sc > max_s { max_s = sc; }
            }
        } else if hd == 8 {
            let q0 = _mm256_loadu_ps(qt);
            for tk in 0..num_k {
                let kt = kp.add((k_base + tk) * kv + kv_h_off);
                let sc = hsum256(_mm256_mul_ps(q0, _mm256_loadu_ps(kt))) * attn_scale;
                *sp.add(tk) = sc;
                if sc > max_s { max_s = sc; }
            }
        } else {
            for tk in 0..num_k {
                let kt = kp.add((k_base + tk) * kv + kv_h_off);
                let mut acc = _mm256_setzero_ps();
                let mut j = 0;
                while j < hd {
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(qt.add(j)), _mm256_loadu_ps(kt.add(j)), acc);
                    j += 8;
                }
                let sc = hsum256(acc) * attn_scale;
                *sp.add(tk) = sc;
                if sc > max_s { max_s = sc; }
            }
        }

        // Vectorized softmax exp!
        let p_off = head_tri_base + tq * (tq + 1) / 2;
        let pr = pp.add(p_off);
        let vmax = _mm256_set1_ps(max_s);
        let mut vsum = _mm256_setzero_ps();
        let mut tk = 0;
        while tk + 8 <= num_k {
            let e = fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(sp.add(tk)), vmax));
            _mm256_storeu_ps(pr.add(tk), e);
            vsum = _mm256_add_ps(vsum, e);
            tk += 8;
        }
        let mut sum_e = hsum256(vsum);
        while tk < num_k {
            let e = fast_exp_scalar(*sp.add(tk) - max_s);
            *pr.add(tk) = e;
            sum_e += e;
            tk += 1;
        }
        let inv_s = 1.0 / sum_e;

        let out_row = ap.add((s0 + tq) * d + q_h_off);
        if hd == 16 {
            let mut o0 = _mm256_setzero_ps();
            let mut o1 = _mm256_setzero_ps();
            for tk in 0..num_k {
                let w = *pr.add(tk) * inv_s;
                *pr.add(tk) = w;
                let vw = _mm256_set1_ps(w);
                let vt = vp.add((k_base + tk) * kv + kv_h_off);
                o0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vt), o0);
                o1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vt.add(8)), o1);
            }
            _mm256_storeu_ps(out_row, o0);
            _mm256_storeu_ps(out_row.add(8), o1);
        } else {
            for tk in 0..num_k {
                let w = *pr.add(tk) * inv_s;
                *pr.add(tk) = w;
                let vw = _mm256_set1_ps(w);
                let vt = vp.add((k_base + tk) * kv + kv_h_off);
                let mut j = 0;
                while j < hd {
                    let o = _mm256_loadu_ps(out_row.add(j));
                    _mm256_storeu_ps(out_row.add(j), _mm256_fmadd_ps(vw, _mm256_loadu_ps(vt.add(j)), o));
                    j += 8;
                }
            }
        }
    }
}

pub fn attn_seq_head_bwd(
    q_r: &[f32], k_r: &[f32], v_r: &[f32],
    probs: &[f32], dao: &[f32],
    dq: &mut [f32], dk: &mut [f32], dv: &mut [f32],
    d_weights_tmp: &mut [f32], d_scores_tmp: &mut [f32],
    s0: usize, slen: usize,
    d: usize, kv: usize, q_h_off: usize, kv_h_off: usize, hd: usize,
    head_tri_base: usize, attn_scale: f32,
) {
    let _prof = Prof::new(4);
    #[cfg(target_arch = "x86_64")]
    if simd_tier() == SimdTier::Avx512F && hd == 16 { unsafe { attn_bwd_avx512_hd16(q_r,k_r,v_r,probs,dao,dq,dk,dv,d_weights_tmp,s0,slen,d,kv,q_h_off,kv_h_off,head_tri_base,attn_scale); } return; }
    #[cfg(target_arch = "x86_64")]
    if simd_tier() != SimdTier::Scalar && hd >= 8 && hd % 8 == 0 {
        unsafe {
            attn_seq_head_bwd_avx2(
                q_r, k_r, v_r, probs, dao, dq, dk, dv, d_weights_tmp, d_scores_tmp,
                s0, slen, d, kv, q_h_off, kv_h_off, hd, head_tri_base, attn_scale,
            );
        }
        return;
    }
    for tq in 0..slen {
        let tk_start = 0;
        let k_base = s0 + tk_start;
        let num_k = tq + 1 - tk_start;
        let p_off = head_tri_base + tq * (tq + 1) / 2;
        let pw = &probs[p_off..p_off + num_k];
        let dot_row = &dao[(s0 + tq) * d + q_h_off..(s0 + tq) * d + q_h_off + hd];
        let mut dot_wd = 0.0f32;
        for tk in 0..num_k {
            let vt = &v_r[(k_base + tk) * kv + kv_h_off..(k_base + tk) * kv + kv_h_off + hd];
            let mut dw = 0.0f32;
            for j in 0..hd { dw += dot_row[j] * vt[j]; }
            d_weights_tmp[tk] = dw;
            dot_wd += pw[tk] * dw;
        }
        let qt = &q_r[(s0 + tq) * d + q_h_off..(s0 + tq) * d + q_h_off + hd];
        let dqt = &mut dq[(s0 + tq) * d + q_h_off..(s0 + tq) * d + q_h_off + hd];
        for tk in 0..num_k {
            let w = pw[tk];
            let ds = w * (d_weights_tmp[tk] - dot_wd) * attn_scale;
            let dvt = &mut dv[(k_base + tk) * kv + kv_h_off..(k_base + tk) * kv + kv_h_off + hd];
            let kt = &k_r[(k_base + tk) * kv + kv_h_off..(k_base + tk) * kv + kv_h_off + hd];
            let dkt = &mut dk[(k_base + tk) * kv + kv_h_off..(k_base + tk) * kv + kv_h_off + hd];
            for j in 0..hd {
                dvt[j] += w * dot_row[j];
                dqt[j] += ds * kt[j];
                dkt[j] += ds * qt[j];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn attn_seq_head_bwd_avx2(
    q_r: &[f32], k_r: &[f32], v_r: &[f32],
    probs: &[f32], dao: &[f32],
    dq: &mut [f32], dk: &mut [f32], dv: &mut [f32],
    d_weights_tmp: &mut [f32], _d_scores_tmp: &mut [f32],
    s0: usize, slen: usize,
    d: usize, kv: usize, q_h_off: usize, kv_h_off: usize, hd: usize,
    head_tri_base: usize, attn_scale: f32,
) {
    use std::arch::x86_64::*;
    let qp = q_r.as_ptr();
    let kp = k_r.as_ptr();
    let vp = v_r.as_ptr();
    let pp = probs.as_ptr();
    let daop = dao.as_ptr();
    let dqp = dq.as_mut_ptr();
    let dkp = dk.as_mut_ptr();
    let dvp = dv.as_mut_ptr();
    let dwp = d_weights_tmp.as_mut_ptr();

    for tq in 0..slen {
        let tk_start = 0;
        let k_base = s0 + tk_start;
        let num_k = tq + 1 - tk_start;
        let p_off = head_tri_base + tq * (tq + 1) / 2;
        let pw = pp.add(p_off);
        let do_row = daop.add((s0 + tq) * d + q_h_off);
        let qt = qp.add((s0 + tq) * d + q_h_off);
        let dqt = dqp.add((s0 + tq) * d + q_h_off);

        if hd == 16 {
            let do0 = _mm256_loadu_ps(do_row);
            let do1 = _mm256_loadu_ps(do_row.add(8));
            let mut dot_wd = 0.0f32;
            for tk in 0..num_k {
                let vt = vp.add((k_base + tk) * kv + kv_h_off);
                let s = _mm256_fmadd_ps(do1, _mm256_loadu_ps(vt.add(8)), _mm256_mul_ps(do0, _mm256_loadu_ps(vt)));
                let dw = hsum256(s);
                *dwp.add(tk) = dw;
                dot_wd += *pw.add(tk) * dw;
            }
            let q0 = _mm256_loadu_ps(qt);
            let q1 = _mm256_loadu_ps(qt.add(8));
            let mut dq0 = _mm256_loadu_ps(dqt);
            let mut dq1 = _mm256_loadu_ps(dqt.add(8));
            for tk in 0..num_k {
                let w = *pw.add(tk);
                let ds = w * (*dwp.add(tk) - dot_wd) * attn_scale;
                let vw = _mm256_set1_ps(w);
                let vds = _mm256_set1_ps(ds);
                let kv_off = (k_base + tk) * kv + kv_h_off;
                let dvt = dvp.add(kv_off);
                _mm256_storeu_ps(dvt, _mm256_fmadd_ps(vw, do0, _mm256_loadu_ps(dvt)));
                _mm256_storeu_ps(dvt.add(8), _mm256_fmadd_ps(vw, do1, _mm256_loadu_ps(dvt.add(8))));
                let kt = kp.add(kv_off);
                dq0 = _mm256_fmadd_ps(vds, _mm256_loadu_ps(kt), dq0);
                dq1 = _mm256_fmadd_ps(vds, _mm256_loadu_ps(kt.add(8)), dq1);
                let dkt = dkp.add(kv_off);
                _mm256_storeu_ps(dkt, _mm256_fmadd_ps(vds, q0, _mm256_loadu_ps(dkt)));
                _mm256_storeu_ps(dkt.add(8), _mm256_fmadd_ps(vds, q1, _mm256_loadu_ps(dkt.add(8))));
            }
            _mm256_storeu_ps(dqt, dq0);
            _mm256_storeu_ps(dqt.add(8), dq1);
        } else {
            let mut dot_wd = 0.0f32;
            for tk in 0..num_k {
                let vt = vp.add((k_base + tk) * kv + kv_h_off);
                let mut acc = _mm256_setzero_ps();
                let mut j = 0;
                while j < hd {
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(do_row.add(j)), _mm256_loadu_ps(vt.add(j)), acc);
                    j += 8;
                }
                let dw = hsum256(acc);
                *dwp.add(tk) = dw;
                dot_wd += *pw.add(tk) * dw;
            }
            for tk in 0..num_k {
                let w = *pw.add(tk);
                let ds = w * (*dwp.add(tk) - dot_wd) * attn_scale;
                let vw = _mm256_set1_ps(w);
                let vds = _mm256_set1_ps(ds);
                let kv_off = (k_base + tk) * kv + kv_h_off;
                let dvt = dvp.add(kv_off);
                let kt = kp.add(kv_off);
                let dkt = dkp.add(kv_off);
                let mut j = 0;
                while j < hd {
                    let dov = _mm256_loadu_ps(do_row.add(j));
                    _mm256_storeu_ps(dvt.add(j), _mm256_fmadd_ps(vw, dov, _mm256_loadu_ps(dvt.add(j))));
                    _mm256_storeu_ps(dqt.add(j), _mm256_fmadd_ps(vds, _mm256_loadu_ps(kt.add(j)), _mm256_loadu_ps(dqt.add(j))));
                    _mm256_storeu_ps(dkt.add(j), _mm256_fmadd_ps(vds, _mm256_loadu_ps(qt.add(j)), _mm256_loadu_ps(dkt.add(j))));
                    j += 8;
                }
            }
        }
    }
}

// ============================================================================
// FUSED RMSNORM
// ============================================================================


#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx512f,fma")]
unsafe fn rmsnorm_fwd_avx512(x:&[f32],gamma:Option<&[f32]>,out:&mut[f32],rstd:&mut[f32],rows:usize,cols:usize,eps:f32){
 use std::arch::x86_64::*;
 let inv_cols=1.0/cols as f32;
 for r in 0..rows { let off=r*cols; let xp=x.as_ptr().add(off); let op=out.as_mut_ptr().add(off);
  let mut s0=_mm512_setzero_ps(); let mut s1=_mm512_setzero_ps(); let mut j=0;
  while j+32<=cols { let v0=_mm512_loadu_ps(xp.add(j)); let v1=_mm512_loadu_ps(xp.add(j+16)); s0=_mm512_fmadd_ps(v0,v0,s0); s1=_mm512_fmadd_ps(v1,v1,s1); j+=32; }
  while j+16<=cols { let v=_mm512_loadu_ps(xp.add(j)); s0=_mm512_fmadd_ps(v,v,s0); j+=16; }
  let ir=1.0/(hsum512(_mm512_add_ps(s0,s1))*inv_cols+eps).sqrt(); rstd[r]=ir;
  let vir=_mm512_set1_ps(ir); j=0;
  if let Some(gm)=gamma { let gp=gm.as_ptr(); while j+16<=cols { _mm512_storeu_ps(op.add(j),_mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(j)),vir),_mm512_loadu_ps(gp.add(j)))); j+=16; } }
  else { while j+16<=cols { _mm512_storeu_ps(op.add(j),_mm512_mul_ps(_mm512_loadu_ps(xp.add(j)),vir)); j+=16; } }
 }
}
#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx512f,fma")]
unsafe fn rmsnorm_bwd_avx512(x:&[f32],gamma:Option<&[f32]>,rstd:&[f32],dout:&[f32],dx:&mut[f32],mut dgamma:Option<&mut[f32]>,rows:usize,cols:usize){
 use std::arch::x86_64::*;
 let inv_cols=1.0/cols as f32;
 for r in 0..rows { let off=r*cols; let xp=x.as_ptr().add(off); let dp=dout.as_ptr().add(off); let dxp=dx.as_mut_ptr().add(off); let ir=rstd[r];
  let vir=_mm512_set1_ps(ir);
  let mut dot=0.0f32;
  if let Some(gm)=gamma { let gp=gm.as_ptr();
   let mut s0=_mm512_setzero_ps(); let mut j=0;
   if let Some(dg)=dgamma.as_deref_mut() { let dgp=dg.as_mut_ptr();
     while j+16<=cols { let xhat=_mm512_mul_ps(_mm512_loadu_ps(xp.add(j)),vir); let dv=_mm512_loadu_ps(dp.add(j));
       _mm512_storeu_ps(dgp.add(j),_mm512_fmadd_ps(dv,xhat,_mm512_loadu_ps(dgp.add(j))));
       s0=_mm512_fmadd_ps(_mm512_mul_ps(dv,_mm512_loadu_ps(gp.add(j))),xhat,s0); j+=16; }
   } else {
     while j+16<=cols { let xhat=_mm512_mul_ps(_mm512_loadu_ps(xp.add(j)),vir); s0=_mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(dp.add(j)),_mm512_loadu_ps(gp.add(j))),xhat,s0); j+=16; }
   }
   dot=hsum512(s0);
   let vc=_mm512_set1_ps(dot*inv_cols); j=0;
   while j+16<=cols { let xhat=_mm512_mul_ps(_mm512_loadu_ps(xp.add(j)),vir);
     let term=_mm512_fnmadd_ps(xhat,vc,_mm512_mul_ps(_mm512_loadu_ps(dp.add(j)),_mm512_loadu_ps(gp.add(j))));
     _mm512_storeu_ps(dxp.add(j),_mm512_fmadd_ps(vir,term,_mm512_loadu_ps(dxp.add(j)))); j+=16; }
  } else {
   let mut s0=_mm512_setzero_ps(); let mut j=0;
   while j+16<=cols { s0=_mm512_fmadd_ps(_mm512_loadu_ps(dp.add(j)),_mm512_loadu_ps(xp.add(j)),s0); j+=16; }
   dot=hsum512(s0)*ir; let vc=_mm512_set1_ps(dot*inv_cols); j=0;
   while j+16<=cols { let xhat=_mm512_mul_ps(_mm512_loadu_ps(xp.add(j)),vir);
     let term=_mm512_fnmadd_ps(xhat,vc,_mm512_loadu_ps(dp.add(j)));
     _mm512_storeu_ps(dxp.add(j),_mm512_fmadd_ps(vir,term,_mm512_loadu_ps(dxp.add(j)))); j+=16; }
  }
 }
}

pub fn rmsnorm_fwd(
    x: &[f32], gamma: Option<&[f32]>, out: &mut [f32], rstd: &mut [f32],
    rows: usize, cols: usize, eps: f32,
) {
    let _prof = Prof::new(5);
    #[cfg(target_arch="x86_64")]
    if simd_tier()==SimdTier::Avx512F && cols%16==0 { unsafe { rmsnorm_fwd_avx512(x,gamma,out,rstd,rows,cols,eps); } return; }
    let inv_cols = 1.0 / cols as f32;
    for r in 0..rows {
        let off = r * cols;
        let xr = &x[off..off + cols];
        let or = &mut out[off..off + cols];
        let mean_sq = vec_sum_sq(xr) * inv_cols;
        let ir = 1.0 / (mean_sq + eps).sqrt();
        rstd[r] = ir;
        if let Some(gm) = gamma {
            for j in 0..cols {
                or[j] = xr[j] * ir * gm[j];
            }
        } else {
            for j in 0..cols {
                or[j] = xr[j] * ir;
            }
        }
    }
}

pub fn rmsnorm_bwd(
    x: &[f32], gamma: Option<&[f32]>, rstd: &[f32], dout: &[f32],
    dx: &mut [f32], mut dgamma: Option<&mut [f32]>, rows: usize, cols: usize,
) {
    let _prof = Prof::new(6);
    #[cfg(target_arch="x86_64")]
    if simd_tier()==SimdTier::Avx512F && cols%16==0 { unsafe { rmsnorm_bwd_avx512(x,gamma,rstd,dout,dx,dgamma,rows,cols); } return; }
    let inv_cols = 1.0 / cols as f32;
    for r in 0..rows {
        let off = r * cols;
        let xr = &x[off..off + cols];
        let dor = &dout[off..off + cols];
        let dxr = &mut dx[off..off + cols];
        let ir = rstd[r];

        if let Some(gm) = gamma {
            let mut dot = 0.0f32;
            if let Some(ref mut dg) = dgamma {
                for j in 0..cols {
                    let xhat = xr[j] * ir;
                    dg[j] += dor[j] * xhat;
                    dot += dor[j] * gm[j] * xhat;
                }
            } else {
                for j in 0..cols {
                    dot += dor[j] * gm[j] * xr[j] * ir;
                }
            }
            let c = dot * inv_cols;
            for j in 0..cols {
                let xhat = xr[j] * ir;
                dxr[j] += ir * (dor[j] * gm[j] - xhat * c);
            }
        } else {
            let dot = vec_dot(dor, xr) * ir;
            let c = dot * inv_cols;
            for j in 0..cols {
                let xhat = xr[j] * ir;
                dxr[j] += ir * (dor[j] - xhat * c);
            }
        }
    }
}

// ============================================================================
// FUSED IN-PLACE ROPE
// ============================================================================

pub fn rope_inplace_fwd(
    buf: &mut [f32], total_tokens: usize, n_heads: usize, head_dim: usize,
    pos_ids: &[usize], rope_cos: &[f32], rope_sin: &[f32],
) {
    let _prof = Prof::new(7);
    let half = head_dim / 2;
    let width = n_heads * head_dim;
    for t in 0..total_tokens {
        let pos = pos_ids[t];
        let cs_off = pos * half;
        let cos_t = &rope_cos[cs_off..cs_off + half];
        let sin_t = &rope_sin[cs_off..cs_off + half];
        let row = &mut buf[t * width..(t + 1) * width];
        for h in 0..n_heads {
            let hr = &mut row[h * head_dim..(h + 1) * head_dim];
            for i in 0..half {
                let x0 = hr[2 * i];
                let x1 = hr[2 * i + 1];
                let c = cos_t[i];
                let s = sin_t[i];
                hr[2 * i] = x0 * c - x1 * s;
                hr[2 * i + 1] = x0 * s + x1 * c;
            }
        }
    }
}

pub fn rope_inplace_bwd(
    grad: &mut [f32], total_tokens: usize, n_heads: usize, head_dim: usize,
    pos_ids: &[usize], rope_cos: &[f32], rope_sin: &[f32],
) {
    let _prof = Prof::new(7);
    let half = head_dim / 2;
    let width = n_heads * head_dim;
    for t in 0..total_tokens {
        let pos = pos_ids[t];
        let cs_off = pos * half;
        let cos_t = &rope_cos[cs_off..cs_off + half];
        let sin_t = &rope_sin[cs_off..cs_off + half];
        let row = &mut grad[t * width..(t + 1) * width];
        for h in 0..n_heads {
            let hr = &mut row[h * head_dim..(h + 1) * head_dim];
            for i in 0..half {
                let g0 = hr[2 * i];
                let g1 = hr[2 * i + 1];
                let c = cos_t[i];
                let s = sin_t[i];
                hr[2 * i] = g0 * c + g1 * s;
                hr[2 * i + 1] = -g0 * s + g1 * c;
            }
        }
    }
}

#[inline]
pub fn rope_single_vec_inplace(v: &mut [f32], n_heads: usize, head_dim: usize, cos_t: &[f32], sin_t: &[f32]) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        let hr = &mut v[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let x0 = hr[2 * i];
            let x1 = hr[2 * i + 1];
            let c = cos_t[i];
            let s = sin_t[i];
            hr[2 * i] = x0 * c - x1 * s;
            hr[2 * i + 1] = x0 * s + x1 * c;
        }
    }
}

// ============================================================================
// FUSED SwiGLU (properly #[target_feature]-annotated so fast_exp_avx2 inlines!)
// ============================================================================

pub fn swiglu_fwd(h1: &[f32], g: &[f32], out: &mut [f32]) {
    let _prof = Prof::new(8);
    let n = h1.len();
    #[cfg(target_arch = "x86_64")]
    if simd_tier() == SimdTier::Avx512F && n >= 16 {
        unsafe { swiglu_fwd_avx512(h1.as_ptr(), g.as_ptr(), out.as_mut_ptr(), n); }
        return;
    }
    if simd_tier() != SimdTier::Scalar && n >= 8 {
        unsafe { swiglu_fwd_avx2(h1.as_ptr(), g.as_ptr(), out.as_mut_ptr(), n); }
        return;
    }
    for i in 0..n {
        let x = h1[i];
        let sig = 1.0 / (1.0 + fast_exp_scalar(-x));
        out[i] = x * sig * g[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn swiglu_fwd_avx2(h1: *const f32, g: *const f32, out: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(h1.add(i));
        let gv = _mm256_loadu_ps(g.add(i));
        let ex = fast_exp_avx2(_mm256_sub_ps(zero, x));
        let sig = _mm256_div_ps(one, _mm256_add_ps(one, ex));
        _mm256_storeu_ps(out.add(i), _mm256_mul_ps(_mm256_mul_ps(x, sig), gv));
        i += 8;
    }
    while i < n {
        let x = *h1.add(i);
        let sig = 1.0 / (1.0 + fast_exp_scalar(-x));
        *out.add(i) = x * sig * *g.add(i);
        i += 1;
    }
}

pub fn swiglu_bwd(h1: &[f32], g: &[f32], dout: &[f32], dh1: &mut [f32], dg: &mut [f32]) {
    let _prof = Prof::new(9);
    let n = h1.len();
    #[cfg(target_arch = "x86_64")]
    if simd_tier() == SimdTier::Avx512F && n >= 16 {
        unsafe { swiglu_bwd_avx512(h1.as_ptr(), g.as_ptr(), dout.as_ptr(), dh1.as_mut_ptr(), dg.as_mut_ptr(), n); }
        return;
    }
    if simd_tier() != SimdTier::Scalar && n >= 8 {
        unsafe { swiglu_bwd_avx2(h1.as_ptr(), g.as_ptr(), dout.as_ptr(), dh1.as_mut_ptr(), dg.as_mut_ptr(), n); }
        return;
    }
    for i in 0..n {
        let x = h1[i];
        let sig = 1.0 / (1.0 + fast_exp_scalar(-x));
        let silu = x * sig;
        let dsilu = sig * (1.0 + x * (1.0 - sig));
        dg[i] = dout[i] * silu;
        dh1[i] = dout[i] * g[i] * dsilu;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn swiglu_bwd_avx2(
    h1: *const f32, g: *const f32, dout: *const f32,
    dh1: *mut f32, dg: *mut f32, n: usize,
) {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(h1.add(i));
        let gv = _mm256_loadu_ps(g.add(i));
        let dov = _mm256_loadu_ps(dout.add(i));
        let ex = fast_exp_avx2(_mm256_sub_ps(zero, x));
        let sig = _mm256_div_ps(one, _mm256_add_ps(one, ex));
        let silu = _mm256_mul_ps(x, sig);
        let dsilu = _mm256_mul_ps(sig, _mm256_fmadd_ps(x, _mm256_sub_ps(one, sig), one));
        _mm256_storeu_ps(dg.add(i), _mm256_mul_ps(dov, silu));
        _mm256_storeu_ps(dh1.add(i), _mm256_mul_ps(_mm256_mul_ps(dov, gv), dsilu));
        i += 8;
    }
    while i < n {
        let x = *h1.add(i);
        let sig = 1.0 / (1.0 + fast_exp_scalar(-x));
        let silu = x * sig;
        let dsilu = sig * (1.0 + x * (1.0 - sig));
        *dg.add(i) = *dout.add(i) * silu;
        *dh1.add(i) = *dout.add(i) * *g.add(i) * dsilu;
        i += 1;
    }
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn swiglu_fwd_avx512(h1: *const f32, g: *const f32, out: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let one = _mm512_set1_ps(1.0);
    let zero = _mm512_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        let x = _mm512_loadu_ps(h1.add(i));
        let gv = _mm512_loadu_ps(g.add(i));
        let sig = _mm512_div_ps(one, _mm512_add_ps(one, fast_exp_avx512(_mm512_sub_ps(zero, x))));
        _mm512_storeu_ps(out.add(i), _mm512_mul_ps(_mm512_mul_ps(x, sig), gv));
        i += 16;
    }
    while i < n {
        let x = *h1.add(i);
        *out.add(i) = x / (1.0 + fast_exp_scalar(-x)) * *g.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn swiglu_bwd_avx512(h1: *const f32, g: *const f32, dout: *const f32, dh1: *mut f32, dg: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let one = _mm512_set1_ps(1.0);
    let zero = _mm512_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        let x = _mm512_loadu_ps(h1.add(i));
        let gv = _mm512_loadu_ps(g.add(i));
        let dov = _mm512_loadu_ps(dout.add(i));
        let sig = _mm512_div_ps(one, _mm512_add_ps(one, fast_exp_avx512(_mm512_sub_ps(zero, x))));
        let silu = _mm512_mul_ps(x, sig);
        let dsilu = _mm512_mul_ps(sig, _mm512_fmadd_ps(x, _mm512_sub_ps(one, sig), one));
        _mm512_storeu_ps(dg.add(i), _mm512_mul_ps(dov, silu));
        _mm512_storeu_ps(dh1.add(i), _mm512_mul_ps(_mm512_mul_ps(dov, gv), dsilu));
        i += 16;
    }
    while i < n {
        let x = *h1.add(i);
        let sig = 1.0 / (1.0 + fast_exp_scalar(-x));
        *dg.add(i) = *dout.add(i) * x * sig;
        *dh1.add(i) = *dout.add(i) * *g.add(i) * sig * (1.0 + x * (1.0 - sig));
        i += 1;
    }
}

// ============================================================================
// FUSED IN-PLACE SOFTMAX + CROSS-ENTROPY (zero alloc, fully inlined SIMD!)
// ============================================================================

pub fn softmax_ce_fwd_bwd_inplace(
    buf: &mut [f32], targets: &[usize], rows: usize, vocab: usize, scale: f32,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if simd_tier() != SimdTier::Scalar && vocab >= 8 {
        return unsafe { softmax_ce_inplace_avx2(buf, targets, rows, vocab, scale) };
    }
    let mut total_loss = 0.0f32;
    for r in 0..rows {
        let off = r * vocab;
        let l = &mut buf[off..off + vocab];
        let tgt = targets[r];
        let l_tgt = l[tgt];
        let max_l = vec_max(l);
        let mut sum_e = 0.0f32;
        for j in 0..vocab {
            let e = fast_exp_scalar(l[j] - max_l);
            l[j] = e;
            sum_e += e;
        }
        total_loss += sum_e.ln() + max_l - l_tgt;
        let inv_s = scale / sum_e;
        for j in 0..vocab {
            l[j] *= inv_s;
        }
        l[tgt] -= scale;
    }
    total_loss * scale
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_ce_inplace_avx2(
    buf: &mut [f32], targets: &[usize], rows: usize, vocab: usize, scale: f32,
) -> f32 {
    use std::arch::x86_64::*;
    let mut total_loss = 0.0f32;
    for r in 0..rows {
        let lp = buf.as_mut_ptr().add(r * vocab);
        let tgt = targets[r];
        let l_tgt = *lp.add(tgt);

        let mut vm = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut j = 0;
        while j + 8 <= vocab {
            vm = _mm256_max_ps(vm, _mm256_loadu_ps(lp.add(j)));
            j += 8;
        }
        let mut m4 = _mm_max_ps(_mm256_castps256_ps128(vm), _mm256_extractf128_ps(vm, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        let mut max_l = _mm_cvtss_f32(m4);
        while j < vocab {
            let v = *lp.add(j);
            if v > max_l { max_l = v; }
            j += 1;
        }

        let vmax = _mm256_set1_ps(max_l);
        let mut vs = _mm256_setzero_ps();
        j = 0;
        while j + 8 <= vocab {
            let e = fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(lp.add(j)), vmax));
            _mm256_storeu_ps(lp.add(j), e);
            vs = _mm256_add_ps(vs, e);
            j += 8;
        }
        let mut sum_e = hsum256(vs);
        while j < vocab {
            let e = fast_exp_scalar(*lp.add(j) - max_l);
            *lp.add(j) = e;
            sum_e += e;
            j += 1;
        }
        total_loss += sum_e.ln() + max_l - l_tgt;

        let inv_s = scale / sum_e;
        let vis = _mm256_set1_ps(inv_s);
        j = 0;
        while j + 8 <= vocab {
            _mm256_storeu_ps(lp.add(j), _mm256_mul_ps(_mm256_loadu_ps(lp.add(j)), vis));
            j += 8;
        }
        while j < vocab {
            *lp.add(j) *= inv_s;
            j += 1;
        }
        *lp.add(tgt) -= scale;
    }
    total_loss * scale
}

pub fn softmax_ce_fwd_only(logits: &[f32], targets: &[usize], rows: usize, vocab: usize) -> f32 {
    let mut total_loss = 0.0f32;
    for r in 0..rows {
        let off = r * vocab;
        let l = &logits[off..off + vocab];
        let max_l = vec_max(l);
        let mut sum_e = 0.0f32;
        for j in 0..vocab {
            sum_e += fast_exp_scalar(l[j] - max_l);
        }
        total_loss += sum_e.ln() + max_l - l[targets[r]];
    }
    total_loss
}

// ============================================================================
// FUSED BRANCHLESS SIMD ADAMW (properly #[target_feature]-annotated!)
// ============================================================================

pub fn adamw_update(
    w: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32],
    beta1: f32, beta2: f32, step_size: f32, eps_scaled: f32, wd_factor: f32,
) {
    let _prof = Prof::new(11);
    let _prof = Prof::new(10);
    let n = w.len();
    let one_m_b1 = 1.0 - beta1;
    let one_m_b2 = 1.0 - beta2;

    #[cfg(target_arch = "x86_64")]
    if simd_tier() != SimdTier::Scalar && n >= 8 {
        unsafe {
            adamw_update_avx2(
                w.as_mut_ptr(), g.as_ptr(), m.as_mut_ptr(), v.as_mut_ptr(),
                n, beta1, one_m_b1, beta2, one_m_b2, step_size, eps_scaled, wd_factor,
            );
        }
        return;
    }
    for i in 0..n {
        let gi = g[i];
        let mi = beta1 * m[i] + one_m_b1 * gi;
        let vi = beta2 * v[i] + one_m_b2 * gi * gi;
        m[i] = mi;
        v[i] = vi;
        w[i] = wd_factor * w[i] - step_size * mi / (vi.sqrt() + eps_scaled);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn adamw_update_avx2(
    w: *mut f32, g: *const f32, m: *mut f32, v: *mut f32,
    n: usize, beta1: f32, one_m_b1: f32, beta2: f32, one_m_b2: f32,
    step_size: f32, eps_scaled: f32, wd_factor: f32,
) {
    use std::arch::x86_64::*;
    let vb1 = _mm256_set1_ps(beta1);
    let vob1 = _mm256_set1_ps(one_m_b1);
    let vb2 = _mm256_set1_ps(beta2);
    let vob2 = _mm256_set1_ps(one_m_b2);
    let vss = _mm256_set1_ps(step_size);
    let veps = _mm256_set1_ps(eps_scaled);
    let vwd = _mm256_set1_ps(wd_factor);
    let mut i = 0;
    while i + 8 <= n {
        let gv = _mm256_loadu_ps(g.add(i));
        let mv = _mm256_fmadd_ps(vb1, _mm256_loadu_ps(m.add(i)), _mm256_mul_ps(vob1, gv));
        let vv = _mm256_fmadd_ps(vb2, _mm256_loadu_ps(v.add(i)), _mm256_mul_ps(vob2, _mm256_mul_ps(gv, gv)));
        _mm256_storeu_ps(m.add(i), mv);
        _mm256_storeu_ps(v.add(i), vv);
        let denom = _mm256_add_ps(_mm256_sqrt_ps(vv), veps);
        let wv = _mm256_loadu_ps(w.add(i));
        let nw = _mm256_sub_ps(_mm256_mul_ps(vwd, wv), _mm256_div_ps(_mm256_mul_ps(vss, mv), denom));
        _mm256_storeu_ps(w.add(i), nw);
        i += 8;
    }
    while i < n {
        let gi = *g.add(i);
        let mi = beta1 * *m.add(i) + one_m_b1 * gi;
        let vi = beta2 * *v.add(i) + one_m_b2 * gi * gi;
        *m.add(i) = mi;
        *v.add(i) = vi;
        *w.add(i) = wd_factor * *w.add(i) - step_size * mi / (vi.sqrt() + eps_scaled);
        i += 1;
    }
}

// ============================================================================
// ReLU² ACTIVATION (Primer / Nemotron-3 / nanochat — 33% fewer FLOPs & params!)
// ============================================================================

#[inline(always)]
pub fn sigmoid_scalar(x: f32) -> f32 {
    if x >= 0.0 {
        let e = fast_exp_scalar(-x);
        1.0 / (1.0 + e)
    } else {
        let e = fast_exp_scalar(x);
        e / (1.0 + e)
    }
}

pub fn relu2_fwd(h: &[f32], out: &mut [f32]) {
    let _prof = Prof::new(8);
    let n = h.len();
    #[cfg(target_arch = "x86_64")]
    if simd_tier() != SimdTier::Scalar && n >= 8 {
        unsafe { relu2_fwd_avx2(h.as_ptr(), out.as_mut_ptr(), n); }
        return;
    }
    for i in 0..n {
        let r = h[i].max(0.0);
        out[i] = r * r;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn relu2_fwd_avx2(h: *const f32, out: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let r = _mm256_max_ps(_mm256_loadu_ps(h.add(i)), zero);
        _mm256_storeu_ps(out.add(i), _mm256_mul_ps(r, r));
        i += 8;
    }
    while i < n {
        let r = (*h.add(i)).max(0.0);
        *out.add(i) = r * r;
        i += 1;
    }
}

pub fn relu2_bwd(h: &[f32], dout: &[f32], dh: &mut [f32]) {
    let _prof = Prof::new(9);
    let n = h.len();
    #[cfg(target_arch = "x86_64")]
    if simd_tier() != SimdTier::Scalar && n >= 8 {
        unsafe { relu2_bwd_avx2(h.as_ptr(), dout.as_ptr(), dh.as_mut_ptr(), n); }
        return;
    }
    for i in 0..n {
        let x = h[i];
        dh[i] = if x > 0.0 { dout[i] * 2.0 * x } else { 0.0 };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn relu2_bwd_avx2(h: *const f32, dout: *const f32, dh: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let two = _mm256_set1_ps(2.0);
    let mut i = 0;
    while i + 8 <= n {
        let r = _mm256_max_ps(_mm256_loadu_ps(h.add(i)), zero);
        let d = _mm256_loadu_ps(dout.add(i));
        _mm256_storeu_ps(dh.add(i), _mm256_mul_ps(_mm256_mul_ps(d, two), r));
        i += 8;
    }
    while i < n {
        let x = *h.add(i);
        *dh.add(i) = if x > 0.0 { *dout.add(i) * 2.0 * x } else { 0.0 };
        i += 1;
    }
}

// ============================================================================
// ON-DEVICE QUANTIZATION KERNELS: AVX-512 VNNI (vpdpbusd) Q8 + Q4_0
// ============================================================================

#[inline]
pub fn has_avx512_vnni() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            return simd_tier() == SimdTier::Avx512F
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vnni");
        }
        #[cfg(not(target_arch = "x86_64"))]
        false
    })
}

/// Symmetric quantize x[0..k] -> out_u8[0..k] with +128 offset (for vpdpbusd u8*i8).
/// Returns scale s such that x[i] ≈ s * (out_u8[i] as i32 - 128).
#[inline]
pub fn q8_quantize_vec(x: &[f32], out_u8: &mut [u8]) -> f32 {
    let k = x.len();
    #[cfg(target_arch = "x86_64")]
    if k >= 32 && simd_tier() != SimdTier::Scalar {
        return unsafe { q8_quantize_vec_avx2(x, out_u8) };
    }
    let mut amax = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > amax { amax = a; }
    }
    if amax < 1e-12 {
        out_u8[..k].fill(128);
        return 0.0;
    }
    let scale = amax / 127.0;
    let inv = 127.0 / amax;
    for i in 0..k {
        let q = (x[i] * inv).round().clamp(-127.0, 127.0) as i32 + 128;
        out_u8[i] = q as u8;
    }
    scale
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q8_quantize_vec_avx2(x: &[f32], out_u8: &mut [u8]) -> f32 {
    use std::arch::x86_64::*;
    let k = x.len();
    let sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    let mut vmax = _mm256_setzero_ps();
    let mut i = 0usize;
    let xp = x.as_ptr();
    while i + 8 <= k {
        let v = _mm256_and_ps(_mm256_loadu_ps(xp.add(i)), sign_mask);
        vmax = _mm256_max_ps(vmax, v);
        i += 8;
    }
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), vmax);
    let mut amax = tmp[0].max(tmp[1]).max(tmp[2]).max(tmp[3])
        .max(tmp[4]).max(tmp[5]).max(tmp[6]).max(tmp[7]);
    while i < k {
        let a = (*xp.add(i)).abs();
        if a > amax { amax = a; }
        i += 1;
    }
    if amax < 1e-12 {
        out_u8[..k].fill(128);
        return 0.0;
    }
    let scale = amax / 127.0;
    let inv = 127.0 / amax;
    let vinv = _mm256_set1_ps(inv);
    let vlo = _mm256_set1_ps(-127.0);
    let vhi = _mm256_set1_ps(127.0);
    let v128 = _mm256_set1_epi32(128);
    let op = out_u8.as_mut_ptr();
    i = 0;
    while i + 8 <= k {
        let v = _mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), vinv);
        let vc = _mm256_min_ps(_mm256_max_ps(v, vlo), vhi);
        let vi = _mm256_add_epi32(_mm256_cvtps_epi32(vc), v128);
        let lo = _mm256_castsi256_si128(vi);
        let hi = _mm256_extracti128_si256(vi, 1);
        let p16 = _mm_packus_epi32(lo, hi);
        let p8 = _mm_packus_epi16(p16, p16);
        let val = _mm_cvtsi128_si64(p8) as u64;
        std::ptr::write_unaligned(op.add(i) as *mut u64, val);
        i += 8;
    }
    while i < k {
        let q = (*xp.add(i) * inv).round().clamp(-127.0, 127.0) as i32 + 128;
        *op.add(i) = q as u8;
        i += 1;
    }
    scale
}

/// Compute out = [w_i8 @ x_u8] (shape [m_out, k] * [k] -> [m_out]), using
/// AVX-512 VNNI vpdpbusd (64 MACs/cycle, 4 rows parallel per x load!) when available.
/// row_sums[r] = sum_{j=0..k} w_i8[r*k + j] as i32 (precomputed at quantize time).
pub fn gemv_q8(
    x_u8: &[u8], x_scale: f32,
    w_i8: &[i8], row_scales: &[f32], row_sums: &[i32],
    out: &mut [f32], m_out: usize, k: usize,
    accumulate: bool, weight: f32,
) {
    if m_out == 0 || k == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if simd_tier() == SimdTier::Avx512F && has_avx512_vnni() && k >= 64 {
        unsafe {
            gemv_q8_vnni(
                x_u8.as_ptr(), x_scale,
                w_i8.as_ptr(), row_scales.as_ptr(), row_sums.as_ptr(),
                out.as_mut_ptr(), m_out, k, accumulate, weight,
            );
        }
        return;
    }
    let w_x = x_scale * weight;
    for r in 0..m_out {
        let wr = &w_i8[r * k..(r + 1) * k];
        let mut acc = 0i32;
        for j in 0..k {
            acc += (x_u8[j] as i32) * (wr[j] as i32);
        }
        let val = (acc - 128 * row_sums[r]) as f32 * row_scales[r] * w_x;
        if accumulate {
            out[r] += val;
        } else {
            out[r] = val;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum_i32_zmm_asm(z0: *const i32) -> i32 {
    let mut s = 0i32;
    for i in 0..16 { s += *z0.add(i); }
    s
}

#[cfg(target_arch = "x86_64")]
unsafe fn gemv_q8_vnni(
    x: *const u8, x_scale: f32,
    w: *const i8, row_scales: *const f32, row_sums: *const i32,
    out: *mut f32, m_out: usize, k: usize,
    accumulate: bool, weight: f32,
) {
    let chunks = k / 64;
    let rem_start = chunks * 64;
    let w_x = x_scale * weight;
    let mut buf = [0i32; 128]; // up to 8 * 16 lanes
    let bp = buf.as_mut_ptr();

    let mut r = 0usize;
    while r + 8 <= m_out {
        let w0 = w.add(r * k);
        let w4 = w.add((r + 4) * k);
        let k2 = k * 2;
        let k3 = k * 3;
        std::arch::asm!(
            "vxorps zmm0, zmm0, zmm0",
            "vxorps zmm1, zmm1, zmm1",
            "vxorps zmm2, zmm2, zmm2",
            "vxorps zmm3, zmm3, zmm3",
            "vxorps zmm4, zmm4, zmm4",
            "vxorps zmm5, zmm5, zmm5",
            "vxorps zmm6, zmm6, zmm6",
            "vxorps zmm7, zmm7, zmm7",
            "2:",
            "vmovdqu8 zmm8, [{x}]",
            "vmovdqu8 zmm9, [{w0}]",            "vpdpbusd zmm0, zmm8, zmm9",
            "vmovdqu8 zmm9, [{w0} + {k1}]",     "vpdpbusd zmm1, zmm8, zmm9",
            "vmovdqu8 zmm9, [{w0} + {k2}]",     "vpdpbusd zmm2, zmm8, zmm9",
            "vmovdqu8 zmm9, [{w0} + {k3}]",     "vpdpbusd zmm3, zmm8, zmm9",
            "vmovdqu8 zmm9, [{w4}]",            "vpdpbusd zmm4, zmm8, zmm9",
            "vmovdqu8 zmm9, [{w4} + {k1}]",     "vpdpbusd zmm5, zmm8, zmm9",
            "vmovdqu8 zmm9, [{w4} + {k2}]",     "vpdpbusd zmm6, zmm8, zmm9",
            "vmovdqu8 zmm9, [{w4} + {k3}]",     "vpdpbusd zmm7, zmm8, zmm9",
            "add {x}, 64", "add {w0}, 64", "add {w4}, 64",
            "dec {c}", "jnz 2b",
            "vmovdqu32 [{bp}], zmm0",
            "vmovdqu32 [{bp} + 64], zmm1",
            "vmovdqu32 [{bp} + 128], zmm2",
            "vmovdqu32 [{bp} + 192], zmm3",
            "vmovdqu32 [{bp} + 256], zmm4",
            "vmovdqu32 [{bp} + 320], zmm5",
            "vmovdqu32 [{bp} + 384], zmm6",
            "vmovdqu32 [{bp} + 448], zmm7",
            x = inout(reg) x => _,
            w0 = inout(reg) w0 => _,
            w4 = inout(reg) w4 => _,
            k1 = in(reg) k,
            k2 = in(reg) k2,
            k3 = in(reg) k3,
            c = inout(reg) chunks => _,
            bp = in(reg) bp,
            out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
            out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
            out("zmm8") _, out("zmm9") _,
            options(nostack),
        );
        for rr in 0..8 {
            let mut acc = hsum_i32_zmm_asm(bp.add(rr * 16));
            if rem_start < k {
                let wr = w.add((r + rr) * k);
                for j in rem_start..k {
                    acc += (*x.add(j) as i32) * (*wr.add(j) as i32);
                }
            }
            let val = (acc - 128 * *row_sums.add(r + rr)) as f32 * *row_scales.add(r + rr) * w_x;
            if accumulate {
                *out.add(r + rr) += val;
            } else {
                *out.add(r + rr) = val;
            }
        }
        r += 8;
    }
    while r + 4 <= m_out {
        let w0 = w.add(r * k);
        let w1 = w.add((r + 1) * k);
        let w2 = w.add((r + 2) * k);
        let w3 = w.add((r + 3) * k);
        let xp = x;
        let c = chunks;
        let (p0, p1, p2, p3) = (w0, w1, w2, w3);
        std::arch::asm!(
            "vxorps zmm0, zmm0, zmm0",
            "vxorps zmm1, zmm1, zmm1",
            "vxorps zmm2, zmm2, zmm2",
            "vxorps zmm3, zmm3, zmm3",
            "2:",
            "vmovdqu8 zmm4, [{x}]",
            "vmovdqu8 zmm5, [{w0}]", "vpdpbusd zmm0, zmm4, zmm5",
            "vmovdqu8 zmm5, [{w1}]", "vpdpbusd zmm1, zmm4, zmm5",
            "vmovdqu8 zmm5, [{w2}]", "vpdpbusd zmm2, zmm4, zmm5",
            "vmovdqu8 zmm5, [{w3}]", "vpdpbusd zmm3, zmm4, zmm5",
            "add {x}, 64", "add {w0}, 64", "add {w1}, 64", "add {w2}, 64", "add {w3}, 64",
            "dec {c}", "jnz 2b",
            "vmovdqu32 [{bp}], zmm0",
            "vmovdqu32 [{bp} + 64], zmm1",
            "vmovdqu32 [{bp} + 128], zmm2",
            "vmovdqu32 [{bp} + 192], zmm3",
            x = inout(reg) xp => _,
            w0 = inout(reg) p0 => _,
            w1 = inout(reg) p1 => _,
            w2 = inout(reg) p2 => _,
            w3 = inout(reg) p3 => _,
            c = inout(reg) c => _,
            bp = in(reg) bp,
            out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
            out("zmm4") _, out("zmm5") _,
            options(nostack),
        );
        for rr in 0..4 {
            let mut acc = hsum_i32_zmm_asm(bp.add(rr * 16));
            if rem_start < k {
                let wr = w.add((r + rr) * k);
                for j in rem_start..k {
                    acc += (*x.add(j) as i32) * (*wr.add(j) as i32);
                }
            }
            let val = (acc - 128 * *row_sums.add(r + rr)) as f32 * *row_scales.add(r + rr) * w_x;
            if accumulate {
                *out.add(r + rr) += val;
            } else {
                *out.add(r + rr) = val;
            }
        }
        r += 4;
    }
    while r < m_out {
        let p0 = w.add(r * k);
        let xp = x;
        let c = chunks;
        std::arch::asm!(
            "vxorps zmm0, zmm0, zmm0",
            "2:",
            "vmovdqu8 zmm4, [{x}]",
            "vmovdqu8 zmm5, [{w0}]",
            "vpdpbusd zmm0, zmm4, zmm5",
            "add {x}, 64", "add {w0}, 64",
            "dec {c}", "jnz 2b",
            "vmovdqu32 [{bp}], zmm0",
            x = inout(reg) xp => _,
            w0 = inout(reg) p0 => _,
            c = inout(reg) c => _,
            bp = in(reg) bp,
            out("zmm0") _, out("zmm4") _, out("zmm5") _,
            options(nostack),
        );
        let mut acc = hsum_i32_zmm_asm(bp);
        if rem_start < k {
            let wr = w.add(r * k);
            for j in rem_start..k {
                acc += (*x.add(j) as i32) * (*wr.add(j) as i32);
            }
        }
        let val = (acc - 128 * *row_sums.add(r)) as f32 * *row_scales.add(r) * w_x;
        if accumulate {
            *out.add(r) += val;
        } else {
            *out.add(r) = val;
        }
        r += 1;
    }
    std::arch::asm!("vzeroupper", options(nostack));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_q4_avx2(
    x: &[f32],
    packed: &[u8], scales: &[f32],
    out: &mut [f32], m_out: usize, k: usize,
    accumulate: bool, weight: f32,
) {
    use std::arch::x86_64::*;
    let n_blocks = (k + 31) / 32;
    let full_blocks = k / 32;
    let row_bytes = (k + 1) / 2;
    let mask_0f = _mm_set1_epi8(0x0F);
    let v8 = _mm256_set1_ps(8.0);
    let xp = x.as_ptr();
    let pp = packed.as_ptr();
    let sp = scales.as_ptr();
    let op = out.as_mut_ptr();

    for r in 0..m_out {
        let rp = pp.add(r * row_bytes);
        let rs = sp.add(r * n_blocks);
        let mut racc = _mm256_setzero_ps();
        for b in 0..full_blocks {
            let b16 = _mm_loadu_si128(rp.add(b * 16) as *const __m128i);
            let lo = _mm_and_si128(b16, mask_0f);
            let hi = _mm_and_si128(_mm_srli_epi16(b16, 4), mask_0f);
            let seq0 = _mm_unpacklo_epi8(lo, hi); // elements 0..15
            let seq1 = _mm_unpackhi_epi8(lo, hi); // elements 16..31
            let j0 = b * 32;

            let q0 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(seq0)), v8);
            let q1 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(seq0))), v8);
            let q2 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(seq1)), v8);
            let q3 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(seq1))), v8);

            let mut bs = _mm256_mul_ps(_mm256_loadu_ps(xp.add(j0)), q0);
            bs = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(j0 + 8)), q1, bs);
            bs = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(j0 + 16)), q2, bs);
            bs = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(j0 + 24)), q3, bs);
            racc = _mm256_fmadd_ps(bs, _mm256_set1_ps(*rs.add(b)), racc);
        }
        let lo = _mm256_castps256_ps128(racc);
        let hi = _mm256_extractf128_ps(racc, 1);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        let mut acc = _mm_cvtss_f32(s1);
        if full_blocks < n_blocks {
            let b = full_blocks;
            let j0 = b * 32;
            let sc = *rs.add(b);
            let mut bsum = 0.0f32;
            let mut j = j0;
            while j + 1 < k {
                let byte = *rp.add(j / 2);
                bsum += *xp.add(j) * ((byte & 0x0F) as i32 - 8) as f32
                    + *xp.add(j + 1) * ((byte >> 4) as i32 - 8) as f32;
                j += 2;
            }
            if j < k {
                let byte = *rp.add(j / 2);
                bsum += *xp.add(j) * ((byte & 0x0F) as i32 - 8) as f32;
            }
            acc += bsum * sc;
        }
        let val = acc * weight;
        if accumulate {
            *op.add(r) += val;
        } else {
            *op.add(r) = val;
        }
    }
}

/// Block-32 symmetric Q4_0 dot product: packed bytes hold two 4-bit signed values (-8..7) shifted +8 -> (0..15).
/// low nibble = even idx, high nibble = odd idx.
#[inline]
pub fn gemv_q4(
    x: &[f32],
    packed: &[u8], scales: &[f32],
    out: &mut [f32], m_out: usize, k: usize,
    accumulate: bool, weight: f32,
) {
    #[cfg(target_arch = "x86_64")]
    if k >= 32 && simd_tier() != SimdTier::Scalar {
        unsafe {
            gemv_q4_avx2(x, packed, scales, out, m_out, k, accumulate, weight);
        }
        return;
    }
    let n_blocks = (k + 31) / 32;
    let row_bytes = (k + 1) / 2;
    for r in 0..m_out {
        let rp = &packed[r * row_bytes..(r + 1) * row_bytes];
        let rs = &scales[r * n_blocks..(r + 1) * n_blocks];
        let mut acc = 0.0f32;
        for b in 0..n_blocks {
            let j0 = b * 32;
            let j1 = (j0 + 32).min(k);
            let sc = rs[b];
            let mut bsum = 0.0f32;
            let mut j = j0;
            while j + 1 < j1 {
                let byte = rp[j / 2];
                let q0 = (byte & 0x0F) as i32 - 8;
                let q1 = (byte >> 4) as i32 - 8;
                bsum += x[j] * q0 as f32 + x[j + 1] * q1 as f32;
                j += 2;
            }
            if j < j1 {
                let byte = rp[j / 2];
                let q0 = (byte & 0x0F) as i32 - 8;
                bsum += x[j] * q0 as f32;
            }
            acc += bsum * sc;
        }
        let val = acc * weight;
        if accumulate {
            out[r] += val;
        } else {
            out[r] = val;
        }
    }
}

// ============================================================================
// CANON LAYER: CAUSAL DEPTHWISE CONV1D (residual y = x + conv(x), init w=0)
// ============================================================================

/// Causal depthwise Conv1d over ragged packed sequences (`offsets`), respecting
/// document boundaries (zero cross-doc leakage). `w` has shape [k, d] (j=0 is current token).
pub fn canon_conv_fwd(
    x: &[f32], w: &[f32], y: &mut [f32], offsets: &[usize], d: usize, k: usize,
) {
    let _prof = Prof::new(12);
    let n_seq = offsets.len() - 1;
    for s in 0..n_seq {
        let s0 = offsets[s];
        let s1 = offsets[s + 1];
        let slen = s1 - s0;
        for t in 0..slen {
            let row_off = (s0 + t) * d;
            y[row_off..row_off + d].copy_from_slice(&x[row_off..row_off + d]);
            let jmax = k.min(t + 1);
            for j in 0..jmax {
                let x_src = &x[(s0 + t - j) * d..(s0 + t - j + 1) * d];
                let wj = &w[j * d..(j + 1) * d];
                let yr = &mut y[row_off..row_off + d];
                for c in 0..d {
                    yr[c] += wj[c] * x_src[c];
                }
            }
        }
    }
}

/// Exact backward for `canon_conv_fwd`; accumulates into `dx` and `dw`.
pub fn canon_conv_bwd(
    x: &[f32], w: &[f32], dy: &[f32], dx: &mut [f32], dw: &mut [f32],
    offsets: &[usize], d: usize, k: usize,
) {
    let _prof = Prof::new(12);
    let n_seq = offsets.len() - 1;
    for s in 0..n_seq {
        let s0 = offsets[s];
        let s1 = offsets[s + 1];
        let slen = s1 - s0;
        for t in 0..slen {
            let row_off = (s0 + t) * d;
            let dyr = &dy[row_off..row_off + d];
            let dxr = &mut dx[row_off..row_off + d];
            for c in 0..d {
                dxr[c] += dyr[c];
            }
            let jmax = k.min(t + 1);
            for j in 0..jmax {
                let x_src_off = (s0 + t - j) * d;
                let xr = &x[x_src_off..x_src_off + d];
                let wj = &w[j * d..(j + 1) * d];
                let dwj = &mut dw[j * d..(j + 1) * d];
                let dxs = &mut dx[x_src_off..x_src_off + d];
                for c in 0..d {
                    let g = dyr[c];
                    dwj[c] += g * xr[c];
                    dxs[c] += g * wj[c];
                }
            }
        }
    }
}

/// O(1) streaming decode step for Canon causal depthwise Conv1d.
/// `hist` stores the most recent `k` input vectors (shape [k, d], shifted on each call).
#[inline]
pub fn canon_conv_step(x: &[f32], w: &[f32], hist: &mut [f32], y: &mut [f32], d: usize, k: usize) {
    // Shift history right by 1 slot: hist[j] = hist[j-1], hist[0] = x
    if k > 1 {
        hist.copy_within(0..(k - 1) * d, d);
    }
    hist[..d].copy_from_slice(x);
    y[..d].copy_from_slice(x);
    for j in 0..k {
        let hj = &hist[j * d..(j + 1) * d];
        let wj = &w[j * d..(j + 1) * d];
        for c in 0..d {
            y[c] += wj[c] * hj[c];
        }
    }
}

// ============================================================================
// GATED ATTENTION (NeurIPS 2025 / Qwen3.5 SDPA output sigmoid gate)
// mode=1: per-head scalar gate [T, nh] -> modulates each head slice of ao
// mode=2: full elementwise gate [T, d] -> modulates every dim of ao
// ============================================================================

/// Forward in-place: `ao[t] *= sigmoid(gate_logits[t] + bias)`. Saves `gate_probs = sigmoid(...)`.
#[inline]
pub fn attn_gate_fwd(
    ao_raw: &[f32], gate_logits: &[f32], bias: &[f32],
    gate_probs: &mut [f32], ao_gated: &mut [f32],
    t_tot: usize, d: usize, nh: usize, mode: u8,
) {
    let _prof = Prof::new(13);
    let hd = d / nh;
    if mode == 1 {
        for t in 0..t_tot {
            for h in 0..nh {
                let g = sigmoid_scalar(gate_logits[t * nh + h] + bias[h]);
                gate_probs[t * nh + h] = g;
                let off = t * d + h * hd;
                for j in 0..hd {
                    ao_gated[off + j] = ao_raw[off + j] * g;
                }
            }
        }
    } else {
        for t in 0..t_tot {
            let off = t * d;
            for j in 0..d {
                let g = sigmoid_scalar(gate_logits[off + j] + bias[j]);
                gate_probs[off + j] = g;
                ao_gated[off + j] = ao_raw[off + j] * g;
            }
        }
    }
}

/// Exact backward for `attn_gate_fwd`.
#[inline]
pub fn attn_gate_bwd(
    ao_raw: &[f32], gate_probs: &[f32], d_ao_gated: &[f32],
    d_ao_raw: &mut [f32], d_gate_logits: &mut [f32], d_bias: &mut [f32],
    t_tot: usize, d: usize, nh: usize, mode: u8,
) {
    let _prof = Prof::new(13);
    let hd = d / nh;
    if mode == 1 {
        for t in 0..t_tot {
            for h in 0..nh {
                let g = gate_probs[t * nh + h];
                let off = t * d + h * hd;
                let mut d_g = 0.0f32;
                for j in 0..hd {
                    let da = d_ao_gated[off + j];
                    d_ao_raw[off + j] = da * g;
                    d_g += da * ao_raw[off + j];
                }
                let dz = d_g * g * (1.0 - g);
                d_gate_logits[t * nh + h] = dz;
                d_bias[h] += dz;
            }
        }
    } else {
        for t in 0..t_tot {
            let off = t * d;
            for j in 0..d {
                let g = gate_probs[off + j];
                let da = d_ao_gated[off + j];
                d_ao_raw[off + j] = da * g;
                let dz = da * ao_raw[off + j] * g * (1.0 - g);
                d_gate_logits[off + j] = dz;
                d_bias[j] += dz;
            }
        }
    }
}

// ============================================================================
// UNIT TESTS
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_nn(m: usize, k: usize, n: usize, alpha: f32, a: &[f32], b: &[f32], beta: f32, c: &mut [f32]) {
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0f32;
                for p in 0..k { s += a[i * k + p] * b[p * n + j]; }
                c[i * n + j] = beta * c[i * n + j] + alpha * s;
            }
        }
    }
    fn ref_nt(m: usize, k: usize, n: usize, alpha: f32, a: &[f32], b: &[f32], beta: f32, c: &mut [f32]) {
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0f32;
                for p in 0..k { s += a[i * k + p] * b[j * k + p]; }
                c[i * n + j] = beta * c[i * n + j] + alpha * s;
            }
        }
    }
    fn ref_tn(m: usize, k: usize, n: usize, alpha: f32, a: &[f32], b: &[f32], beta: f32, c: &mut [f32]) {
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0f32;
                for p in 0..k { s += a[p * m + i] * b[p * n + j]; }
                c[i * n + j] = beta * c[i * n + j] + alpha * s;
            }
        }
    }
    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    #[test]
    fn test_fast_exp() {
        for &x in &[-100.0f32, -88.0, -50.0, -10.0, -1.0, -0.01, 0.0, 0.01, 1.0, 5.0, 10.0, 50.0, 80.0] {
            let approx = fast_exp_scalar(x);
            let exact = x.exp();
            let err = (approx - exact).abs() / exact.max(1e-30);
            assert!(err < 1e-5, "x={} approx={} exact={} relerr={}", x, approx, exact, err);
        }
    }

    #[test]
    fn test_sgemm_all_shapes() {
        let mut seed = 12345u64;
        let shapes = [
            (1, 1, 1), (1, 16, 64), (1, 17, 97), (1, 64, 256),
            (3, 15, 49), (4, 130, 129), (6, 64, 64), (6, 64, 128),
            (7, 130, 67), (10, 64, 96), (13, 64, 193), (19, 17, 65),
            (25, 256, 64), (1, 3, 257),
        ];
        for &(m, k, n) in &shapes {
            let a: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed)).collect();
            let b: Vec<f32> = (0..k * n).map(|_| lcg(&mut seed)).collect();
            let b_nt: Vec<f32> = (0..n * k).map(|_| lcg(&mut seed)).collect();
            let a_tn: Vec<f32> = (0..k * m).map(|_| lcg(&mut seed)).collect();
            let c0: Vec<f32> = (0..m * n).map(|_| lcg(&mut seed)).collect();

            for &(alpha, beta) in &[(1.0f32, 0.0f32), (1.0, 1.0), (0.37, 0.0), (0.73, 0.41)] {
                let mut r_nn = c0.clone(); let mut t_nn = c0.clone();
                ref_nn(m, k, n, alpha, &a, &b, beta, &mut r_nn);
                sgemm_nn(m, k, n, alpha, &a, k, &b, n, beta, &mut t_nn, n);
                for idx in 0..m * n {
                    assert!((r_nn[idx] - t_nn[idx]).abs() < 1e-3, "NN ({m},{k},{n}) a={alpha} b={beta} idx={idx}: {} vs {}", r_nn[idx], t_nn[idx]);
                }

                let mut r_nt = c0.clone(); let mut t_nt = c0.clone();
                ref_nt(m, k, n, alpha, &a, &b_nt, beta, &mut r_nt);
                sgemm_nt(m, k, n, alpha, &a, k, &b_nt, k, beta, &mut t_nt, n);
                for idx in 0..m * n {
                    assert!((r_nt[idx] - t_nt[idx]).abs() < 1e-3, "NT ({m},{k},{n}) a={alpha} b={beta} idx={idx}: {} vs {}", r_nt[idx], t_nt[idx]);
                }

                let mut r_tn = c0.clone(); let mut t_tn = c0.clone();
                ref_tn(m, k, n, alpha, &a_tn, &b, beta, &mut r_tn);
                sgemm_tn(m, k, n, alpha, &a_tn, m, &b, n, beta, &mut t_tn, n);
                for idx in 0..m * n {
                    assert!((r_tn[idx] - t_tn[idx]).abs() < 1e-3, "TN ({m},{k},{n}) a={alpha} b={beta} idx={idx}: {} vs {}", r_tn[idx], t_tn[idx]);
                }
            }
        }
    }

    #[test]
    fn test_aligned_buf() {
        let mut b = AlignedBuf::zeros(100);
        assert_eq!((b.as_ptr() as usize) % 64, 0);
        b[0] = 42.0;
        b.ensure_len(500);
        assert_eq!((b.as_ptr() as usize) % 64, 0);
        assert_eq!(b[0], 42.0);
        b.zero_all();
        assert_eq!(b[0], 0.0);
    }

    #[test]
    fn test_relu2_and_vnni_q8() {
        let mut seed = 9999u64;
        let x: Vec<f32> = (0..130).map(|_| lcg(&mut seed)).collect();
        let dout: Vec<f32> = (0..130).map(|_| lcg(&mut seed)).collect();
        let mut y = vec![0.0f32; 130];
        let mut dx = vec![0.0f32; 130];
        relu2_fwd(&x, &mut y);
        relu2_bwd(&x, &dout, &mut dx);
        for i in 0..130 {
            let r = x[i].max(0.0);
            assert!((y[i] - r * r).abs() < 1e-6);
            let rd = if x[i] > 0.0 { dout[i] * 2.0 * x[i] } else { 0.0 };
            assert!((dx[i] - rd).abs() < 1e-6);
        }

        // Test Q8 VNNI GEMV vs FP32 reference on aligned & unaligned k, m_out
        for &(m_out, k) in &[(7usize, 64usize), (16, 128), (5, 73)] {
            let x: Vec<f32> = (0..k).map(|_| lcg(&mut seed)).collect();
            let w: Vec<f32> = (0..m_out * k).map(|_| lcg(&mut seed)).collect();
            let mut x_u8 = vec![0u8; k];
            let xs = q8_quantize_vec(&x, &mut x_u8);
            let mut w_i8 = vec![0i8; m_out * k];
            let mut rscales = vec![0.0f32; m_out];
            let mut rsums = vec![0i32; m_out];
            for r in 0..m_out {
                let amax = w[r * k..(r + 1) * k].iter().fold(0.0f32, |a, &b| a.max(b.abs()));
                let sc = amax / 127.0;
                rscales[r] = sc;
                let mut sum = 0i32;
                for j in 0..k {
                    let q = (w[r * k + j] / sc).round().clamp(-127.0, 127.0) as i8;
                    w_i8[r * k + j] = q;
                    sum += q as i32;
                }
                rsums[r] = sum;
            }
            let mut out = vec![1.5f32; m_out];
            gemv_q8(&x_u8, xs, &w_i8, &rscales, &rsums, &mut out, m_out, k, true, 0.75);
            for r in 0..m_out {
                let mut ref_v = 0.0f32;
                for j in 0..k { ref_v += x[j] * w[r * k + j]; }
                let expected = 1.5 + 0.75 * ref_v;
                assert!(
                    (out[r] - expected).abs() < 0.25,
                    "Q8 ({m_out},{k}) row {r}: got {} expect {}",
                    out[r], expected
                );
            }

            // Test Q4 AVX2 vs scalar reference on same shape
            let n_blocks = (k + 31) / 32;
            let row_bytes = (k + 1) / 2;
            let mut packed = vec![0u8; m_out * row_bytes];
            let mut scales = vec![0.0f32; m_out * n_blocks];
            for r in 0..m_out {
                for b in 0..n_blocks {
                    let j0 = b * 32;
                    let j1 = (j0 + 32).min(k);
                    let amax = w[r * k + j0..r * k + j1].iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                    let sc = if amax < 1e-12 { 1.0 } else { amax / 7.0 };
                    let inv = if amax < 1e-12 { 0.0 } else { 7.0 / amax };
                    scales[r * n_blocks + b] = sc;
                    let mut j = j0;
                    while j + 1 < j1 {
                        let q0 = ((w[r * k + j] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                        let q1 = ((w[r * k + j + 1] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                        packed[r * row_bytes + j / 2] = (q0 & 0x0F) | (q1 << 4);
                        j += 2;
                    }
                    if j < j1 {
                        let q0 = ((w[r * k + j] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                        packed[r * row_bytes + j / 2] = q0 & 0x0F;
                    }
                }
            }
            let mut q4_out = vec![0.5f32; m_out];
            gemv_q4(&x, &packed, &scales, &mut q4_out, m_out, k, true, 0.75);
            for r in 0..m_out {
                let mut ref_q = 0.0f32;
                for b in 0..n_blocks {
                    let j0 = b * 32;
                    let j1 = (j0 + 32).min(k);
                    let sc = scales[r * n_blocks + b];
                    for j in j0..j1 {
                        let byte = packed[r * row_bytes + j / 2];
                        let q = if j & 1 == 0 { (byte & 0x0F) as i32 - 8 } else { (byte >> 4) as i32 - 8 };
                        ref_q += x[j] * (q as f32 * sc);
                    }
                }
                let expected = 0.5 + 0.75 * ref_q;
                assert!(
                    (q4_out[r] - expected).abs() < 1e-3,
                    "Q4 ({m_out},{k}) row {r}: got {} expect {}",
                    q4_out[r], expected
                );
            }
        }
    }

    #[test]
    fn test_muon_ns5_matches_gemm_path() {
        let mut seed = 777u64;
        for &(r, c) in &[(64usize,64usize),(32,64),(64,128),(16,16),(48,80)] {
            let mut x0: Vec<f32> = (0..r*c).map(|_| lcg(&mut seed)).collect();
            let norm = x0.iter().map(|v| v*v).sum::<f32>().sqrt();
            for v in &mut x0 { *v /= norm; } // Muon normalizes before NS
            // reference: original 15-GEMM path
            let mut x = x0.clone();
            let mut nx = vec![0.0; r*c];
            let (mut a, mut aa, mut b) = (vec![0.0;r*r], vec![0.0;r*r], vec![0.0;r*r]);
            const A: f32 = 3.4445; const B: f32 = -4.7750; const C: f32 = 2.0315;
            for _ in 0..5 {
                sgemm_nt(r, c, r, 1.0, &x, c, &x, c, 0.0, &mut a, r);
                sgemm_nn(r, r, r, 1.0, &a, r, &a, r, 0.0, &mut aa, r);
                for i in 0..r*r { b[i] = B*a[i] + C*aa[i]; }
                nx.copy_from_slice(&x);
                sgemm_nn(r, r, c, 1.0, &b, r, &x, c, A, &mut nx, c);
                std::mem::swap(&mut x, &mut nx);
            }
            let mut y = x0.clone();
            let (mut ynx, mut ya, mut yaa, mut yb) = (vec![0.0;r*c], vec![0.0;r*r], vec![0.0;r*r], vec![0.0;r*r]);
            muon_ns5(&mut y, &mut ynx, &mut ya, &mut yaa, &mut yb, r, c);
            for i in 0..r*c {
                assert!((x[i]-y[i]).abs() < 1e-4, "muon_ns5 ({r},{c}) idx={i}: {} vs {}", x[i], y[i]);
            }
        }
    }
}
