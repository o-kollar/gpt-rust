// ============================================================================
// FAST BPE TOKENIZER (v3 — full byte fallback + explicit special tokens)
// Format v2 JSON:
//   { format_version: 2, merges: [(a, b, new_id)], vocab: [[u8]],
//     bos_id, eos_id, special_tokens: [(name, id)] }
// IDs 0..=255 are the raw bytes, 256 is <BOS>, 257 is <EOS>, custom specials
// follow, then learned merges. New tokenizers default to boundary-aware
// pre-tokenization (`pre_tokenizer: "syntax"`): merges never cross word /
// identifier, digit-run (max 3), whitespace, punctuation, or special-token
// boundaries. `"none"` keeps whole-segment BPE for A/B comparisons.
// Format-v1 files still load, but encoding a byte that
// was absent from their training corpus now fails loudly instead of silently
// dropping it; retrain to get the lossless byte fallback.
// ============================================================================

use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::hash::{BuildHasherDefault, Hasher};
use std::time::Instant;

/// Tiny zero-dependency FxHasher (~5x faster than SipHash for integer/pair keys)
#[derive(Default)]
struct FxHasher {
    hash: u64,
}

impl FxHasher {
    const K: u64 = 0x517cc1b727220a95;
    #[inline]
    fn add_to_hash(&mut self, i: u64) {
        self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.hash;
        for chunk in bytes.chunks_exact(8) {
            let v = u64::from_ne_bytes(chunk.try_into().unwrap());
            h = (h.rotate_left(5) ^ v).wrapping_mul(Self::K);
        }
        let rem = bytes.chunks_exact(8).remainder();
        for &b in rem {
            h = (h.rotate_left(5) ^ b as u64).wrapping_mul(Self::K);
        }
        self.hash = h;
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_to_hash(i as u64);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_to_hash(i);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add_to_hash(i as u64);
    }
}

type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

pub const TOKENIZER_FORMAT_VERSION: usize = 2;
pub const BYTE_VOCAB_SIZE: usize = 256;
pub const BOS_TOKEN: &str = "<BOS>";
pub const EOS_TOKEN: &str = "<EOS>";
/// 256 byte tokens + <BOS> + <EOS>. A smaller target cannot be lossless.
pub const MIN_VOCAB_SIZE: usize = BYTE_VOCAB_SIZE + 2;

fn default_format_version() -> usize { 1 }
fn default_pre_tokenizer() -> String { "none".to_string() }

/// How ordinary text is chunked before BPE merges are learned/applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreTokenizer {
    /// Whole ordinary segment is one BPE sequence (legacy behaviour).
    None,
    /// Merges stay inside word/identifier, digit, whitespace and
    /// punctuation chunks. A single leading space may join the following
    /// word or number, GPT-style.
    Boundary,
    /// Boundary plus syntax-aware chunks: symbol runs (`=>`, `()`), decimal /
    /// date-like numbers, and identifier/value chunks that keep their
    /// trailing `(`, `=`, `,` or `)`. Recovers compression inside structured
    /// text without gluing words to each other.
    Syntax,
}

impl PreTokenizer {
    pub fn as_str(self) -> &'static str {
        match self {
            PreTokenizer::None => "none",
            PreTokenizer::Boundary => "boundary",
            PreTokenizer::Syntax => "syntax",
        }
    }

    pub fn parse(value: &str) -> Self {
        match value.to_ascii_lowercase().as_str() {
            "none" | "off" | "legacy" => PreTokenizer::None,
            "boundary" | "boundaries" => PreTokenizer::Boundary,
            "syntax" => PreTokenizer::Syntax,
            other => panic!("unknown pre-tokenizer {:?}: expected boundary, syntax or none", other),
        }
    }
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_' || b >= 0x80
}

fn is_word_continue_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80
}

/// Split bytes into boundary-aware pre-tokens. Lossless: concatenating the
/// chunks reproduces the input exactly, including invalid UTF-8.
pub fn split_pre_tokens_with(bytes: &[u8], kind: PreTokenizer) -> Vec<&[u8]> {
    let syntax = kind == PreTokenizer::Syntax;
    let mut chunks = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let start = i;
        let b = bytes[i];
        if b == b' ' && i + 1 < bytes.len() && (is_word_byte(bytes[i + 1]) || bytes[i + 1].is_ascii_digit()) {
            // GPT-style: one leading space joins the following word/number.
            i += 1;
            if bytes[i].is_ascii_digit() {
                let mut digits = 0;
                while i < bytes.len() && bytes[i].is_ascii_digit() && (syntax || digits < 3) {
                    i += 1;
                    digits += 1;
                }
            } else {
                while i < bytes.len() && is_word_continue_byte(bytes[i]) {
                    i += 1;
                }
            }
        } else if is_word_byte(b) {
            while i < bytes.len() && is_word_continue_byte(bytes[i]) {
                i += 1;
            }
        } else if b.is_ascii_digit() {
            let mut digits = 0;
            while i < bytes.len() && bytes[i].is_ascii_digit() && (syntax || digits < 3) {
                i += 1;
                digits += 1;
            }
        } else if b.is_ascii_whitespace() {
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
        } else {
            // One punctuation/symbol character. For valid UTF-8 this keeps a
            // multi-byte symbol together; invalid bytes stay single.
            let width = if b < 0x80 {
                1
            } else if b >= 0xF0 {
                4
            } else if b >= 0xE0 {
                3
            } else if b >= 0xC0 {
                2
            } else {
                1
            };
            i = (i + width).min(bytes.len());
            if syntax && b.is_ascii_punctuation() {
                // Symbol runs: `=>`, `==`, `->`, `()`, `...` (max 3).
                while i < bytes.len()
                    && bytes[i].is_ascii_punctuation()
                    && i - start < 3
                {
                    i += 1;
                }
            }
        }
        if syntax {
            // Decimal/date-like numbers stay one chunk: `12,50`, `2026-12-22`.
            loop {
                let chunk = &bytes[start..i];
                if chunk.iter().any(|b| b.is_ascii_digit())
                    && i + 1 < bytes.len()
                    && matches!(bytes[i], b'.' | b',' | b'-' | b'/')
                    && bytes[i + 1].is_ascii_digit()
                    && chunk[chunk.len() - 1].is_ascii_digit()
                {
                    i += 1;
                    let mut digits = 0;
                    while i < bytes.len() && bytes[i].is_ascii_digit() && (syntax || digits < 3) {
                        i += 1;
                        digits += 1;
                    }
                } else {
                    break;
                }
            }
        }
        if syntax && i < bytes.len() {
            // Keep structured punctuation with the chunk it belongs to:
            // `tool(`, `arg=`, `value,`, `value)`, `500)`.
            let chunk = &bytes[start..i];
            let last = chunk[chunk.len() - 1];
            let next = bytes[i];
            if (is_word_continue_byte(last) || last.is_ascii_digit())
                && matches!(next, b'(' | b'=' | b',' | b')')
            {
                i += 1;
            }
        }
        chunks.push(&bytes[start..i]);
    }
    chunks
}

#[derive(Serialize, Deserialize, Clone)]
pub struct BpeTokenizer {
    #[serde(default = "default_format_version")]
    pub format_version: usize,
    pub merges: Vec<(usize, usize, usize)>,
    pub vocab: Vec<Vec<u8>>,
    pub bos_id: usize,
    pub eos_id: usize,
    #[serde(default)]
    pub special_tokens: Vec<(String, usize)>,
    #[serde(default = "default_pre_tokenizer")]
    pub pre_tokenizer: String,
    #[serde(skip, default = "default_byte_to_id")]
    byte_to_id: [usize; 256],
    #[serde(skip, default = "default_byte_present")]
    byte_present: [bool; 256],
    #[serde(skip)]
    merge_rank: FxMap<u64, (usize, usize)>, // pack_pair(a,b) -> (rank, new_id)
}

#[inline(always)]
fn pack_pair(a: usize, b: usize) -> u64 {
    ((a as u64) << 32) | (b as u64)
}

#[inline(always)]
fn unpack_pair(p: u64) -> (usize, usize) {
    ((p >> 32) as usize, (p & 0xFFFF_FFFF) as usize)
}

fn default_byte_to_id() -> [usize; 256] {
    [0; 256]
}

fn default_byte_present() -> [bool; 256] {
    [false; 256]
}

fn validate_special_token_name(name: &str) {
    assert!(!name.is_empty(), "special token name must not be empty");
    assert_eq!(name.trim(), name, "special token name {:?} must not have surrounding whitespace", name);
    assert!(
        !name.chars().any(|c| c.is_control()),
        "special token name {:?} must not contain control characters",
        name
    );
}

/// Split out exact special-token literals, returning only ordinary segments.
/// Used during BPE training so merges are never learned across a special.
fn ordinary_segments<'a>(text: &'a str, special_names: &[&str]) -> Vec<&'a str> {
    let mut segments = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let mut earliest: Option<(usize, &str)> = None;
        for &name in special_names {
            if let Some(pos) = rest.find(name) {
                let replace = match earliest {
                    None => true,
                    Some((best_pos, best_name)) => {
                        pos < best_pos || (pos == best_pos && name.len() > best_name.len())
                    }
                };
                if replace {
                    earliest = Some((pos, name));
                }
            }
        }
        match earliest {
            Some((pos, name)) => {
                if pos > 0 {
                    segments.push(&rest[..pos]);
                }
                rest = &rest[pos + name.len()..];
            }
            None => {
                segments.push(rest);
                break;
            }
        }
    }
    segments
}

impl BpeTokenizer {
    #[allow(dead_code)]
    pub fn train(text: &str, target_vocab: usize) -> Self {
        Self::train_with_special_tokens(text, target_vocab, &[])
    }

    /// Train BPE while reserving IDs for caller-registered special tokens,
    /// e.g. `<think>`, `</think>`, `<tool_call>`, `</tool_call>`.
    /// `<BOS>` and `<EOS>` are always registered first (256 and 257); custom
    /// specials follow in the order given, then learned merges. Duplicate
    /// names are ignored. Special literals in `text` act as boundaries during
    /// BPE training and are encoded as their single special ID by
    /// `encode_with_special_tokens`.
    pub fn train_with_special_tokens(
        text: &str,
        target_vocab: usize,
        custom_special_tokens: &[&str],
    ) -> Self {
        Self::train_with_options(text, target_vocab, custom_special_tokens, PreTokenizer::Syntax)
    }

    pub fn train_with_options(
        text: &str,
        target_vocab: usize,
        custom_special_tokens: &[&str],
        pre_tokenizer: PreTokenizer,
    ) -> Self {
        println!("Training BPE tokenizer (target vocab = {})...", target_vocab);
        let t0 = Instant::now();

        let mut custom_specials: Vec<&str> = Vec::new();
        for &name in custom_special_tokens {
            validate_special_token_name(name);
            if name != BOS_TOKEN && name != EOS_TOKEN && !custom_specials.contains(&name) {
                custom_specials.push(name);
            }
        }
        let min_vocab = MIN_VOCAB_SIZE + custom_specials.len();
        assert!(
            target_vocab >= min_vocab,
            "target vocab {} is too small for lossless byte fallback plus {} custom special token(s): need at least {} (256 bytes + <BOS> + <EOS> + custom specials)",
            target_vocab,
            custom_specials.len(),
            min_vocab
        );

        // Every byte gets a token, whether or not it occurred in training.
        // This makes encode/decode lossless for arbitrary bytes and UTF-8.
        let mut vocab: Vec<Vec<u8>> = Vec::with_capacity(target_vocab);
        let mut byte_to_id = [0usize; 256];
        for b in 0..256usize {
            byte_to_id[b] = b;
            vocab.push(vec![b as u8]);
        }
        let bos_id = vocab.len();
        vocab.push(BOS_TOKEN.as_bytes().to_vec());
        let eos_id = vocab.len();
        vocab.push(EOS_TOKEN.as_bytes().to_vec());
        let mut special_tokens = vec![
            (BOS_TOKEN.to_string(), bos_id),
            (EOS_TOKEN.to_string(), eos_id),
        ];
        for &name in &custom_specials {
            let id = vocab.len();
            vocab.push(name.as_bytes().to_vec());
            special_tokens.push((name.to_string(), id));
        }

        println!(
            "  base vocab (all bytes): {} + {} special = {}",
            BYTE_VOCAB_SIZE,
            special_tokens.len(),
            vocab.len()
        );
        if !custom_specials.is_empty() {
            println!("  custom special tokens: {:?}", custom_specials);
        }

        // Deduplicate ordinary segments with FxMap. Registered special
        // literals are boundaries, never BPE training material.
        let special_names: Vec<&str> = special_tokens.iter().map(|(name, _)| name.as_str()).collect();
        let mut line_counts: FxMap<&[u8], usize> = FxMap::default();
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            for segment in ordinary_segments(trimmed, &special_names) {
                if segment.is_empty() {
                    continue;
                }
                match pre_tokenizer {
                    PreTokenizer::None => {
                        *line_counts.entry(segment.as_bytes()).or_insert(0) += 1;
                    }
                    PreTokenizer::Boundary | PreTokenizer::Syntax => {
                        for chunk in split_pre_tokens_with(segment.as_bytes(), pre_tokenizer) {
                            *line_counts.entry(chunk).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
        let mut sorted_lines: Vec<(&[u8], usize)> = line_counts.into_iter().collect();
        sorted_lines.sort_unstable_by(|a, b| a.0.cmp(b.0));

        let mut words: Vec<Vec<u32>> = Vec::with_capacity(sorted_lines.len());
        let mut freqs: Vec<i32> = Vec::with_capacity(sorted_lines.len());
        for (chunk, freq) in sorted_lines {
            words.push(chunk.iter().map(|&b| byte_to_id[b as usize] as u32).collect());
            freqs.push(freq as i32);
        }

        // Initial pair counts + compact Vec inverted index (no HashSet overhead!)
        let mut pair_counts: FxMap<u64, i32> = FxMap::default();
        let mut pair_words: FxMap<u64, Vec<u32>> = FxMap::default();
        pair_counts.reserve(16384);
        pair_words.reserve(16384);

        for (wi, w) in words.iter().enumerate() {
            let f = freqs[wi];
            let w_idx = wi as u32;
            for p in w.windows(2) {
                let key = ((p[0] as u64) << 32) | (p[1] as u64);
                *pair_counts.entry(key).or_insert(0) += f;
                let lst = pair_words.entry(key).or_default();
                if lst.last().copied() != Some(w_idx) {
                    lst.push(w_idx);
                }
            }
        }

        let mut heap: BinaryHeap<(i32, Reverse<u64>)> = BinaryHeap::with_capacity(pair_counts.len());
        for (&key, &cnt) in &pair_counts {
            if cnt >= 2 {
                heap.push((cnt, Reverse(key)));
            }
        }

        let mut merges: Vec<(usize, usize, usize)> = Vec::new();
        let n_merges = target_vocab.saturating_sub(vocab.len());
        println!("  planning {} merges ({} unique ordinary chunks)...", n_merges, words.len());

        let mut new_word: Vec<u32> = Vec::with_capacity(256);
        let mut dirty: Vec<u64> = Vec::with_capacity(1024);

        for mi in 0..n_merges {
            let (best_key, count) = loop {
                match heap.pop() {
                    Some((cnt, Reverse(key))) => {
                        let cur = pair_counts.get(&key).copied().unwrap_or(0);
                        if cur == cnt && cur >= 2 {
                            break (key, cur);
                        }
                    }
                    None => {
                        println!("  stopped early at merge {} (no pair with count >= 2)", mi);
                        let elapsed = t0.elapsed().as_secs_f64();
                        println!("BPE training done in {:.3}s — final vocab size: {}", elapsed, vocab.len());
                        let mut tok = BpeTokenizer {
                            format_version: TOKENIZER_FORMAT_VERSION,
                            merges, vocab, bos_id, eos_id,
                            special_tokens,
                            pre_tokenizer: pre_tokenizer.as_str().to_string(),
                            byte_to_id: [0; 256], byte_present: [false; 256],
                            merge_rank: FxMap::default(),
                        };
                        tok.rebuild_indexes();
                        return tok;
                    }
                }
            };

            let (a, b) = unpack_pair(best_key);
            let a32 = a as u32;
            let b32 = b as u32;
            let new_id = vocab.len();
            let new_id32 = new_id as u32;
            let mut merged_bytes = vocab[a].clone();
            merged_bytes.extend_from_slice(&vocab[b]);
            vocab.push(merged_bytes);
            merges.push((a, b, new_id));

            let touched = match pair_words.remove(&best_key) {
                Some(v) => v,
                None => continue,
            };
            pair_counts.remove(&best_key);
            dirty.clear();

            for wi_u32 in touched {
                let wi = wi_u32 as usize;
                let w = &mut words[wi];
                let wlen = w.len();
                if wlen < 2 {
                    continue;
                }
                let f = freqs[wi];

                // Fast scan: check if (a, b) exists
                let mut first = usize::MAX;
                for i in 0..wlen - 1 {
                    if w[i] == a32 && w[i + 1] == b32 {
                        first = i;
                        break;
                    }
                }
                if first == usize::MAX {
                    continue;
                }

                // Rewrite word & emit only local pair count deltas!
                new_word.clear();
                new_word.extend_from_slice(&w[..first]);

                let mut i = first;
                let mut prev_was_merge = false;
                while i < wlen {
                    if i + 1 < wlen && w[i] == a32 && w[i + 1] == b32 {
                        // Left neighbor changed: prev -> a removed (unless prev is a freshly created new_id), prev -> new_id added
                        if let Some(&prev) = new_word.last() {
                            if !prev_was_merge {
                                let old_l = ((prev as u64) << 32) | (a32 as u64);
                                if old_l != best_key {
                                    if let Some(c) = pair_counts.get_mut(&old_l) { *c -= f; }
                                    dirty.push(old_l);
                                }
                            }
                            let new_l = ((prev as u64) << 32) | (new_id32 as u64);
                            *pair_counts.entry(new_l).or_insert(0) += f;
                            let lst = pair_words.entry(new_l).or_default();
                            if lst.last().copied() != Some(wi_u32) { lst.push(wi_u32); }
                            dirty.push(new_l);
                        }
                        // Right neighbor changed: b -> next removed
                        if i + 2 < wlen {
                            let next = w[i + 2];
                            let old_r = ((b32 as u64) << 32) | (next as u64);
                            if old_r != best_key {
                                if let Some(c) = pair_counts.get_mut(&old_r) { *c -= f; }
                                dirty.push(old_r);
                            }
                            // Only add new_id -> next if next isn't itself start of another (a, b)
                            if !(i + 3 < wlen && next == a32 && w[i + 3] == b32) {
                                let new_r = ((new_id32 as u64) << 32) | (next as u64);
                                *pair_counts.entry(new_r).or_insert(0) += f;
                                let lst = pair_words.entry(new_r).or_default();
                                if lst.last().copied() != Some(wi_u32) { lst.push(wi_u32); }
                                dirty.push(new_r);
                            }
                        }
                        new_word.push(new_id32);
                        prev_was_merge = true;
                        i += 2;
                    } else {
                        new_word.push(w[i]);
                        prev_was_merge = false;
                        i += 1;
                    }
                }
                std::mem::swap(w, &mut new_word);
            }

            // Dedup & push updated counts to lazy heap
            dirty.sort_unstable();
            dirty.dedup();
            for key in dirty.iter().copied() {
                let cnt = pair_counts.get(&key).copied().unwrap_or(0);
                if cnt >= 2 {
                    heap.push((cnt, Reverse(key)));
                }
            }

            if (mi + 1) % 50 == 0 || mi == 0 {
                println!(
                    "  merge {:4}/{}: ({:3},{:3}) -> {:3}  count={:6}  vocab={}",
                    mi + 1, n_merges, a, b, new_id, count, vocab.len()
                );
            }
        }

        let elapsed = t0.elapsed().as_secs_f64();
        println!("BPE training done in {:.3}s — final vocab size: {}", elapsed, vocab.len());

        let mut tok = BpeTokenizer {
            format_version: TOKENIZER_FORMAT_VERSION,
            merges, vocab, bos_id, eos_id,
            special_tokens,
            pre_tokenizer: pre_tokenizer.as_str().to_string(),
            byte_to_id: [0; 256], byte_present: [false; 256],
            merge_rank: FxMap::default(),
        };
        tok.rebuild_indexes();
        tok
    }

    pub fn rebuild_indexes(&mut self) {
        assert!(
            self.format_version == 1 || self.format_version == TOKENIZER_FORMAT_VERSION,
            "unsupported tokenizer format_version {} (this build supports 1 and {})",
            self.format_version,
            TOKENIZER_FORMAT_VERSION
        );
        // Normalize/validate; legacy files default to "none".
        self.pre_tokenizer = PreTokenizer::parse(&self.pre_tokenizer).as_str().to_string();
        assert!(!self.vocab.is_empty(), "tokenizer vocab is empty");
        assert!(self.bos_id < self.vocab.len(), "tokenizer bos_id {} is outside vocab", self.bos_id);
        assert!(self.eos_id < self.vocab.len(), "tokenizer eos_id {} is outside vocab", self.eos_id);
        assert_ne!(self.bos_id, self.eos_id, "tokenizer bos_id and eos_id must differ");

        if self.special_tokens.is_empty() {
            // Format-v1 files had implicit BOS/EOS specials.
            self.special_tokens = vec![
                (BOS_TOKEN.to_string(), self.bos_id),
                (EOS_TOKEN.to_string(), self.eos_id),
            ];
        }
        let mut special_ids = std::collections::HashSet::new();
        let mut special_names = std::collections::HashSet::new();
        for (name, id) in &self.special_tokens {
            assert!(!name.is_empty(), "special token name must not be empty");
            assert!(*id < self.vocab.len(), "special token {} id {} is outside vocab", name, id);
            assert!(special_names.insert(name.clone()), "duplicate special token name {}", name);
            assert!(special_ids.insert(*id), "duplicate special token id {}", id);
            assert_eq!(
                self.vocab[*id], name.as_bytes(),
                "special token {} does not match vocab piece at id {}",
                name, id
            );
        }
        assert_eq!(self.special_token_id(BOS_TOKEN), Some(self.bos_id), "tokenizer <BOS> special token is missing or inconsistent");
        assert_eq!(self.special_token_id(EOS_TOKEN), Some(self.eos_id), "tokenizer <EOS> special token is missing or inconsistent");

        self.byte_to_id = [0; 256];
        self.byte_present = [false; 256];
        for (id, piece) in self.vocab.iter().enumerate() {
            assert!(!piece.is_empty(), "tokenizer vocab piece {} is empty", id);
            if piece.len() == 1 && !special_ids.contains(&id) {
                let b = piece[0] as usize;
                assert!(!self.byte_present[b], "duplicate tokenizer byte token for byte {}", b);
                self.byte_to_id[b] = id;
                self.byte_present[b] = true;
            }
        }
        if self.format_version >= TOKENIZER_FORMAT_VERSION {
            assert!(
                self.byte_present.iter().all(|&present| present),
                "format-v{} tokenizer is missing byte fallback tokens",
                TOKENIZER_FORMAT_VERSION
            );
        }

        self.merge_rank.clear();
        self.merge_rank.reserve(self.merges.len());
        for (rank, &(a, b, new_id)) in self.merges.iter().enumerate() {
            assert!(a < self.vocab.len() && b < self.vocab.len(), "merge {} references a token outside vocab", rank);
            assert!(new_id < self.vocab.len(), "merge {} creates a token outside vocab", rank);
            assert!(!special_ids.contains(&a) && !special_ids.contains(&b), "merge {} must not merge special tokens", rank);
            assert!(!special_ids.contains(&new_id), "merge {} must not create a special token", rank);
            let mut expected = self.vocab[a].clone();
            expected.extend_from_slice(&self.vocab[b]);
            assert_eq!(self.vocab[new_id], expected, "merge {} vocab piece does not equal its inputs", rank);
            assert!(
                self.merge_rank.insert(pack_pair(a, b), (rank, new_id)).is_none(),
                "duplicate BPE merge for pair ({}, {})",
                a, b
            );
        }
    }

    #[allow(dead_code)]
    pub fn is_special_token(&self, id: usize) -> bool {
        self.special_tokens.iter().any(|&(_, special_id)| special_id == id)
    }

    pub fn special_token_id(&self, name: &str) -> Option<usize> {
        self.special_tokens
            .iter()
            .find(|(special_name, _)| special_name == name)
            .map(|&(_, id)| id)
    }

    /// Register a special token on an existing tokenizer and return its ID.
    /// Registering the same name again is idempotent. A new token is appended
    /// to the vocab, so do this before training a model with the tokenizer —
    /// an existing checkpoint will not have an embedding row for the new ID.
    /// Prefer `train_with_special_tokens` when training from scratch, which
    /// reserves custom specials before learned merges.
    #[allow(dead_code)]
    pub fn register_special_token(&mut self, name: &str) -> usize {
        validate_special_token_name(name);
        if let Some(id) = self.special_token_id(name) {
            return id;
        }
        let id = self.vocab.len();
        self.vocab.push(name.as_bytes().to_vec());
        self.special_tokens.push((name.to_string(), id));
        self.rebuild_indexes();
        id
    }

    /// Register several special tokens, returning their IDs in input order.
    #[allow(dead_code)]
    #[allow(dead_code)]
    pub fn register_special_tokens(&mut self, names: &[&str]) -> Vec<usize> {
        names.iter().map(|&name| self.register_special_token(name)).collect()
    }

    /// Encode ordinary text. Literal `<BOS>` / `<EOS>` in the input are just
    /// bytes here; use `encode_with_special_tokens` to parse them as specials.
    pub fn encode(&self, text: &str) -> Vec<usize> {
        self.encode_bytes(text.as_bytes())
    }

    pub fn pre_tokenizer_kind(&self) -> PreTokenizer {
        PreTokenizer::parse(&self.pre_tokenizer)
    }

    /// Encode arbitrary bytes losslessly (format-v2 tokenizers).
    pub fn encode_bytes(&self, bytes: &[u8]) -> Vec<usize> {
        match self.pre_tokenizer_kind() {
            PreTokenizer::None => self.encode_chunk(bytes),
            PreTokenizer::Boundary | PreTokenizer::Syntax => {
                let kind = self.pre_tokenizer_kind();
                let mut ids = Vec::with_capacity(bytes.len());
                for chunk in split_pre_tokens_with(bytes, kind) {
                    ids.extend(self.encode_chunk(chunk));
                }
                ids
            }
        }
    }

    fn encode_chunk(&self, bytes: &[u8]) -> Vec<usize> {
        if bytes.is_empty() {
            return Vec::new();
        }
        let mut ids: Vec<usize> = Vec::with_capacity(bytes.len());
        for &b in bytes {
            assert!(
                self.byte_present[b as usize],
                "tokenizer has no token for byte 0x{:02X}; this is a format-v1 tokenizer trained without that byte — retrain it for lossless byte fallback",
                b
            );
            ids.push(self.byte_to_id[b as usize]);
        }
        if ids.len() < 2 || self.merge_rank.is_empty() {
            return ids;
        }

        loop {
            let mut best_rank = usize::MAX;
            let mut best_pair = (0usize, 0usize);
            let mut best_new = 0usize;
            for i in 0..ids.len() - 1 {
                let key = pack_pair(ids[i], ids[i + 1]);
                if let Some(&(rank, new_id)) = self.merge_rank.get(&key) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = (ids[i], ids[i + 1]);
                        best_new = new_id;
                    }
                }
            }
            if best_rank == usize::MAX {
                break;
            }
            let (a, b) = best_pair;
            let mut write = 0;
            let mut read = 0;
            let len = ids.len();
            while read < len {
                if read + 1 < len && ids[read] == a && ids[read + 1] == b {
                    ids[write] = best_new;
                    read += 2;
                } else {
                    ids[write] = ids[read];
                    read += 1;
                }
                write += 1;
            }
            ids.truncate(write);
            if ids.len() < 2 {
                break;
            }
        }
        ids
    }

    /// Encode text, parsing exact special-token literals such as `<BOS>` and
    /// `<EOS>`. Ordinary segments are encoded separately, so BPE merges never
    /// cross a special-token boundary.
    #[allow(dead_code)]
    pub fn encode_with_special_tokens(&self, text: &str) -> Vec<usize> {
        let mut ids = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, &str, usize)> = None;
            for (name, id) in &self.special_tokens {
                if let Some(pos) = rest.find(name.as_str()) {
                    let replace = match earliest {
                        None => true,
                        Some((best_pos, best_name, _)) => {
                            pos < best_pos || (pos == best_pos && name.len() > best_name.len())
                        }
                    };
                    if replace {
                        earliest = Some((pos, name.as_str(), *id));
                    }
                }
            }
            match earliest {
                Some((pos, name, id)) => {
                    ids.extend(self.encode(&rest[..pos]));
                    ids.push(id);
                    rest = &rest[pos + name.len()..];
                }
                None => {
                    ids.extend(self.encode(rest));
                    break;
                }
            }
        }
        ids
    }

    /// Decode token bytes, skipping only BOS/EOS. Custom special tokens such
    /// as `<tool_call>` are rendered, because generated tool/reasoning markup
    /// is part of the output the caller needs to see.
    pub fn decode_bytes(&self, ids: &[usize]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(ids.len() * 3);
        for &id in ids {
            if id == self.bos_id || id == self.eos_id {
                continue;
            }
            let piece = self.vocab.get(id).unwrap_or_else(|| {
                panic!("cannot decode token id {}: outside vocab size {}", id, self.vocab.len())
            });
            bytes.extend_from_slice(piece);
        }
        bytes
    }

    /// Decode including special-token literals such as `<BOS>` and `<EOS>`.
    #[allow(dead_code)]
    pub fn decode_bytes_with_special_tokens(&self, ids: &[usize]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(ids.len() * 3);
        for &id in ids {
            let piece = self.vocab.get(id).unwrap_or_else(|| {
                panic!("cannot decode token id {}: outside vocab size {}", id, self.vocab.len())
            });
            bytes.extend_from_slice(piece);
        }
        bytes
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    #[allow(dead_code)]
    pub fn decode_with_special_tokens(&self, ids: &[usize]) -> String {
        String::from_utf8_lossy(&self.decode_bytes_with_special_tokens(ids)).into_owned()
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn save(&self, path: &str) {
        let json = serde_json::to_string_pretty(self).unwrap();
        fs::write(path, &json).unwrap();
        println!(
            "Tokenizer saved to {} ({} tokens, {:.1} KB)",
            path,
            self.vocab.len(),
            json.len() as f64 / 1024.0
        );
    }

    pub fn load(path: &str) -> Self {
        let json = fs::read_to_string(path)
            .unwrap_or_else(|_| panic!("Cannot read tokenizer file: {}", path));
        let mut tok: BpeTokenizer = serde_json::from_str(&json)
            .unwrap_or_else(|e| panic!("Invalid tokenizer JSON ({}): {}", path, e));
        tok.rebuild_indexes();
        println!(
            "Loaded tokenizer from {} — vocab size: {}",
            path,
            tok.vocab.len()
        );
        tok
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_encode(tok: &BpeTokenizer, text: &str) -> Vec<usize> {
        let mut ids: Vec<usize> = text.bytes().map(|b| tok.byte_to_id[b as usize]).collect();
        for &(a, b, new_id) in &tok.merges {
            let mut i = 0;
            while i + 1 < ids.len() {
                if ids[i] == a && ids[i + 1] == b {
                    ids[i] = new_id;
                    ids.remove(i + 1);
                } else {
                    i += 1;
                }
            }
        }
        ids
    }

    #[test]
    fn test_bpe_exact_roundtrip_and_encode_match() {
        let text = "emma\nolivia\nava\nisabella\nsophia\nemily\nellie\nemma\nolivia\ncharlotte\naaaaabbbbbababab\nbbbbbbbbbb";
        let tok = BpeTokenizer::train(text, 320);
        for line in text.lines() {
            let fast = tok.encode(line);
            let slow = naive_encode(&tok, line);
            assert_eq!(fast, slow, "mismatch on {}", line);
            assert_eq!(tok.decode(&fast), line);
        }
    }

    #[test]
    fn test_bpe_pair_count_matches_naive() {
        let text = "aaaa\naabaa\nababab\nxababy\nhello world\nhello world\nworld hello\nfoobar foo bar\n";
        let tok = BpeTokenizer::train_with_options(text, 300, &[], PreTokenizer::None);
        // Naive full recount reference, with the same full byte fallback.
        let mut b2i = [0usize; 256];
        let mut nv: Vec<Vec<u8>> = Vec::new();
        for b in 0..256 { b2i[b] = b; nv.push(vec![b as u8]); }
        nv.push(b"<BOS>".to_vec()); nv.push(b"<EOS>".to_vec());
        let mut words: Vec<Vec<usize>> = text.lines().filter(|l| !l.trim().is_empty())
            .map(|l| l.trim().bytes().map(|b| b2i[b as usize]).collect()).collect();
        let mut ref_merges = Vec::new();
        while nv.len() < 300 {
            let mut counts: HashMap<(usize, usize), usize> = HashMap::new();
            for w in &words {
                for p in w.windows(2) { *counts.entry((p[0], p[1])).or_insert(0) += 1; }
            }
            let best = counts.into_iter().filter(|&(_, c)| c >= 2).max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
            let Some(((a, b), _)) = best else { break; };
            let nid = nv.len();
            let mut mb = nv[a].clone(); mb.extend_from_slice(&nv[b]); nv.push(mb);
            ref_merges.push((a, b, nid));
            for w in &mut words {
                let mut nw = Vec::with_capacity(w.len()); let mut i = 0;
                while i < w.len() {
                    if i + 1 < w.len() && w[i] == a && w[i + 1] == b { nw.push(nid); i += 2; }
                    else { nw.push(w[i]); i += 1; }
                }
                *w = nw;
            }
        }
        assert_eq!(tok.merges, ref_merges, "incremental BPE merges must match naive BPE exactly");
        for line in text.lines().filter(|l| !l.is_empty()) {
            assert_eq!(tok.decode(&tok.encode(line)), line);
        }
    }

    #[test]
    fn test_byte_fallback_is_lossless_for_unseen_text_and_bytes() {
        // Train only on plain ASCII; Slovak diacritics and emoji are unseen.
        let tok = BpeTokenizer::train("hello world\nhello there\n", MIN_VOCAB_SIZE + 16);
        assert_eq!(tok.format_version, TOKENIZER_FORMAT_VERSION);
        assert_eq!(tok.bos_id, 256);
        assert_eq!(tok.eos_id, 257);
        for text in ["Žluťoučký kôň", "Bratislava 🚲 €", "a\0b\tc", "<BOS> literal <EOS>"] {
            assert_eq!(tok.decode(&tok.encode(text)), text);
        }
        let all_bytes: Vec<u8> = (0..=255u8).collect();
        assert_eq!(tok.decode_bytes(&tok.encode_bytes(&all_bytes)), all_bytes);
    }

    #[test]
    fn test_special_tokens_are_explicit_and_boundaries_are_respected() {
        let tok = BpeTokenizer::train("hello world\nhello world\n", MIN_VOCAB_SIZE + 16);

        // Ordinary encode treats the literals as text, never as control IDs.
        let literal = tok.encode("<BOS>hello<EOS>");
        assert!(!literal.contains(&tok.bos_id));
        assert!(!literal.contains(&tok.eos_id));
        assert_eq!(tok.decode(&literal), "<BOS>hello<EOS>");

        // Opt-in parsing produces the special IDs and renders them back only
        // through the explicit decode variant.
        let parsed = tok.encode_with_special_tokens("<BOS>hello<EOS>");
        assert_eq!(parsed.first(), Some(&tok.bos_id));
        assert_eq!(parsed.last(), Some(&tok.eos_id));
        assert_eq!(tok.decode(&parsed), "hello");
        assert_eq!(tok.decode_with_special_tokens(&parsed), "<BOS>hello<EOS>");
        assert!(tok.is_special_token(tok.bos_id));
        assert_eq!(tok.special_token_id(EOS_TOKEN), Some(tok.eos_id));
    }

    #[test]
    #[should_panic(expected = "too small for lossless byte fallback")]
    fn test_target_vocab_below_byte_fallback_is_rejected() {
        let _ = BpeTokenizer::train("hello", MIN_VOCAB_SIZE - 1);
    }

    #[test]
    #[should_panic(expected = "retrain it for lossless byte fallback")]
    fn test_legacy_tokenizer_fails_loudly_on_unseen_byte() {
        // Minimal format-v1 JSON: only byte 'a' plus implicit BOS/EOS.
        let json = r#"{
            "merges": [],
            "vocab": [[97], [60,66,79,83,62], [60,69,79,83,62]],
            "bos_id": 1,
            "eos_id": 2
        }"#;
        let mut tok: BpeTokenizer = serde_json::from_str(json).unwrap();
        tok.rebuild_indexes();
        assert_eq!(tok.format_version, 1);
        assert_eq!(tok.decode(&tok.encode("a")), "a");
        let _ = tok.encode("á");
    }

    #[test]
    fn test_custom_special_tokens_for_tool_calls_and_reasoning() {
        let text = "<think>check weather</think><tool_call>weather(city=BA)</tool_call>\n<think>check time</think><tool_call>time()</tool_call>\n";
        let tok = BpeTokenizer::train_with_special_tokens(
            text,
            MIN_VOCAB_SIZE + 64,
            &["<think>", "</think>", "<tool_call>", "</tool_call>", "<think>"],
        );
        // BOS/EOS first, then customs in registration order; duplicates ignored.
        assert_eq!(tok.special_token_id("<think>"), Some(258));
        assert_eq!(tok.special_token_id("</think>"), Some(259));
        assert_eq!(tok.special_token_id("<tool_call>"), Some(260));
        assert_eq!(tok.special_token_id("</tool_call>"), Some(261));

        let line = text.lines().next().unwrap();
        let ids = tok.encode_with_special_tokens(line);
        assert_eq!(ids.iter().filter(|&&id| id == 258).count(), 1);
        assert_eq!(ids.iter().filter(|&&id| id == 260).count(), 1);
        // Custom specials render in normal decode; only BOS/EOS are skipped.
        assert_eq!(tok.decode(&ids), line);
        let wrapped = tok.encode_with_special_tokens(&format!("<BOS>{}<EOS>", line));
        assert_eq!(tok.decode(&wrapped), line);
        assert_eq!(tok.decode_with_special_tokens(&wrapped), format!("<BOS>{}<EOS>", line));

        // Ordinary encode still treats the markup as literal bytes.
        let literal = tok.encode(line);
        assert!(!literal.contains(&258));
        assert_eq!(tok.decode(&literal), line);

        // Registration survives a JSON round-trip.
        let json = serde_json::to_string(&tok).unwrap();
        let mut loaded: BpeTokenizer = serde_json::from_str(&json).unwrap();
        loaded.rebuild_indexes();
        assert_eq!(loaded.encode_with_special_tokens(line), ids);
    }

    #[test]
    fn test_register_special_token_on_existing_tokenizer_is_idempotent() {
        let mut tok = BpeTokenizer::train("hello world\nhello there\n", MIN_VOCAB_SIZE + 16);
        let before = tok.vocab_size();
        let tool = tok.register_special_token("<tool_call>");
        assert_eq!(tool, before);
        assert_eq!(tok.register_special_token("<tool_call>"), tool);
        assert_eq!(tok.vocab_size(), before + 1);
        let ids = tok.register_special_tokens(&["</tool_call>", "<tool_result>"]);
        assert_eq!(ids, vec![before + 1, before + 2]);
        let encoded = tok.encode_with_special_tokens("<tool_call>weather()</tool_call>");
        assert_eq!(encoded.first(), Some(&tool));
        assert_eq!(tok.decode(&encoded), "<tool_call>weather()</tool_call>");
    }

    #[test]
    fn test_boundary_pre_tokenization_chunks_and_never_crosses() {
        let chunks: Vec<&str> = split_pre_tokens_with("USER koľko => CALL get_spend(period=2026-12, amount=12345) €".as_bytes(), PreTokenizer::Boundary)
            .into_iter()
            .map(|chunk| std::str::from_utf8(chunk).unwrap())
            .collect();
        assert_eq!(
            chunks,
            vec!["USER", " koľko", " ", "=", ">", " CALL", " get_spend", "(", "period", "=", "202", "6", "-", "12", ",", " amount", "=", "123", "45", ")", " €"]
        );
        // Lossless on arbitrary bytes, including invalid UTF-8.
        let all_bytes: Vec<u8> = (0..=255u8).collect();
        assert_eq!(split_pre_tokens_with(&all_bytes, PreTokenizer::Boundary).concat(), all_bytes);

        let text = "hello world\nhello world\nhello there\nworld hello\n";
        let boundary = BpeTokenizer::train_with_options(text, MIN_VOCAB_SIZE + 64, &[], PreTokenizer::Boundary);
        let none = BpeTokenizer::train_with_options(text, MIN_VOCAB_SIZE + 64, &[], PreTokenizer::None);
        assert_eq!(boundary.pre_tokenizer_kind(), PreTokenizer::Boundary);
        assert_eq!(none.pre_tokenizer_kind(), PreTokenizer::None);
        // No learned boundary token may contain a space followed by more
        // than one word, or punctuation glued to a word.
        for piece in &boundary.vocab {
            let piece = String::from_utf8_lossy(piece);
            assert!(!piece.contains("hello world"), "boundary token crossed words: {:?}", piece);
            assert!(!piece.contains("o w"), "boundary token crossed words: {:?}", piece);
        }
        for line in text.lines() {
            assert_eq!(boundary.decode(&boundary.encode(line)), line);
            assert_eq!(none.decode(&none.encode(line)), line);
        }
        // Persisted choice survives JSON.
        let json = serde_json::to_string(&boundary).unwrap();
        let mut loaded: BpeTokenizer = serde_json::from_str(&json).unwrap();
        loaded.rebuild_indexes();
        assert_eq!(loaded.pre_tokenizer_kind(), PreTokenizer::Boundary);
        assert_eq!(loaded.encode("hello world"), boundary.encode("hello world"));
    }

    #[test]
    fn test_syntax_pre_tokenization_recovers_structured_chunks() {
        let chunks: Vec<&str> = split_pre_tokens_with(
            "USER koľko => get_spend(category=shopping,amount=12,50) 2026-12-22".as_bytes(),
            PreTokenizer::Syntax,
        )
        .into_iter()
        .map(|chunk| std::str::from_utf8(chunk).unwrap())
        .collect();
        assert_eq!(
            chunks,
            vec!["USER", " koľko", " ", "=>", " get_spend(", "category=", "shopping,", "amount=", "12,50)", " 2026-12-22"]
        );
        let all_bytes: Vec<u8> = (0..=255u8).collect();
        assert_eq!(split_pre_tokens_with(&all_bytes, PreTokenizer::Syntax).concat(), all_bytes);
    }
}
