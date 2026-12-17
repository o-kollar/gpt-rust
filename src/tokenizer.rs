// ============================================================================
// FAST BPE TOKENIZER (v2 — FxHasher + Vec inverted index)
// 100% JSON-compatible with original gpt-rust tokenizer format:
//   { merges: [(a, b, new_id)], vocab: [[u8]], bos_id, eos_id }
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

#[derive(Serialize, Deserialize, Clone)]
pub struct BpeTokenizer {
    pub merges: Vec<(usize, usize, usize)>,
    pub vocab: Vec<Vec<u8>>,
    pub bos_id: usize,
    pub eos_id: usize,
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

impl BpeTokenizer {
    pub fn train(text: &str, target_vocab: usize) -> Self {
        println!("Training BPE tokenizer (target vocab = {})...", target_vocab);
        let t0 = Instant::now();

        let mut byte_present = [false; 256];
        for &b in text.as_bytes() {
            byte_present[b as usize] = true;
        }
        let mut vocab: Vec<Vec<u8>> = Vec::with_capacity(target_vocab);
        let mut byte_to_id = [0usize; 256];
        for b in 0..256usize {
            if byte_present[b] {
                byte_to_id[b] = vocab.len();
                vocab.push(vec![b as u8]);
            }
        }
        let base_vocab_size = vocab.len();
        let bos_id = vocab.len();
        vocab.push(b"<BOS>".to_vec());
        let eos_id = vocab.len();
        vocab.push(b"<EOS>".to_vec());

        println!(
            "  base vocab (unique bytes): {} + 2 special = {}",
            base_vocab_size,
            vocab.len()
        );

        // Deduplicate lines with FxMap
        let mut line_counts: FxMap<&str, usize> = FxMap::default();
        for line in text.lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                *line_counts.entry(trimmed).or_insert(0) += 1;
            }
        }
        let mut sorted_lines: Vec<(&str, usize)> = line_counts.into_iter().collect();
        sorted_lines.sort_unstable_by(|a, b| a.0.cmp(b.0));

        let mut words: Vec<Vec<u32>> = Vec::with_capacity(sorted_lines.len());
        let mut freqs: Vec<i32> = Vec::with_capacity(sorted_lines.len());
        for (line, freq) in sorted_lines {
            words.push(line.bytes().map(|b| byte_to_id[b as usize] as u32).collect());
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
        println!("  planning {} merges ({} unique lines)...", n_merges, words.len());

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
                            merges, vocab, bos_id, eos_id,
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
            merges, vocab, bos_id, eos_id,
            byte_to_id: [0; 256], byte_present: [false; 256],
            merge_rank: FxMap::default(),
        };
        tok.rebuild_indexes();
        tok
    }

    pub fn rebuild_indexes(&mut self) {
        self.byte_to_id = [0; 256];
        self.byte_present = [false; 256];
        for (id, piece) in self.vocab.iter().enumerate() {
            if piece.len() == 1 {
                let b = piece[0] as usize;
                self.byte_to_id[b] = id;
                self.byte_present[b] = true;
            }
        }
        self.merge_rank.clear();
        self.merge_rank.reserve(self.merges.len());
        for (rank, &(a, b, new_id)) in self.merges.iter().enumerate() {
            self.merge_rank.insert(pack_pair(a, b), (rank, new_id));
        }
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut ids: Vec<usize> = Vec::with_capacity(text.len());
        for &b in text.as_bytes() {
            if self.byte_present[b as usize] {
                ids.push(self.byte_to_id[b as usize]);
            }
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

    pub fn decode(&self, ids: &[usize]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 3);
        for &id in ids {
            if id == self.bos_id || id == self.eos_id {
                continue;
            }
            if let Some(piece) = self.vocab.get(id) {
                bytes.extend_from_slice(piece);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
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

    #[allow(dead_code)]
    pub fn encode_corpus(&self, text: &str) -> Vec<Vec<usize>> {
        text.lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty())
            .map(|line| {
                let mut toks = Vec::with_capacity(line.len() + 2);
                toks.push(self.bos_id);
                toks.extend(self.encode(line));
                toks.push(self.eos_id);
                toks
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_encode(tok: &BpeTokenizer, text: &str) -> Vec<usize> {
        let mut ids: Vec<usize> = text
            .bytes()
            .filter(|&b| tok.byte_present[b as usize])
            .map(|b| tok.byte_to_id[b as usize])
            .collect();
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
        let tok = BpeTokenizer::train(text, 64);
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
        let tok = BpeTokenizer::train(text, 50);
        // Naive full recount reference
        let mut bp = [false; 256];
        for &b in text.as_bytes() { bp[b as usize] = true; }
        let mut b2i = [0usize; 256];
        let mut nv: Vec<Vec<u8>> = Vec::new();
        for b in 0..256 { if bp[b] { b2i[b] = nv.len(); nv.push(vec![b as u8]); } }
        nv.push(b"<BOS>".to_vec()); nv.push(b"<EOS>".to_vec());
        let mut words: Vec<Vec<usize>> = text.lines().filter(|l| !l.trim().is_empty())
            .map(|l| l.trim().bytes().map(|b| b2i[b as usize]).collect()).collect();
        let mut ref_merges = Vec::new();
        while nv.len() < 50 {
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
}
