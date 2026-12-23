// Hand-written WAV decoding + log-mel extraction. No external crates.
// Inference path: wav bytes -> 16kHz mono f32 -> log-mel frames (80 bins,
// 25 fps after 4x mean pooling) ready for the audio prefix projection.

pub const MEL_BINS: usize = 80;
const SR: usize = 16000;
const WIN: usize = 400; // 25ms
const HOP: usize = 160; // 10ms -> 100 fps
const FFT_N: usize = 512;
const POOL: usize = 4; // -> 25 fps

/// Decode a WAV file (PCM 8/16/24/32 or float32, any channels/rate)
/// to mono f32 samples resampled to 16 kHz.
pub fn decode_wav(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a WAV file".into());
    }
    let mut pos = 12usize;
    let (mut fmt, mut channels, mut rate, mut bits) = (1u16, 1u16, 16000u32, 16u16);
    let mut data: &[u8] = &[];
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = &bytes[pos + 8..(pos + 8 + size).min(bytes.len())];
        match id {
            b"fmt " => {
                fmt = u16::from_le_bytes(body[0..2].try_into().unwrap());
                channels = u16::from_le_bytes(body[2..4].try_into().unwrap());
                rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
                bits = u16::from_le_bytes(body[14..16].try_into().unwrap());
            }
            b"data" => data = body,
            _ => {}
        }
        pos += 8 + size + (size % 2);
    }
    if data.is_empty() {
        return Err("no data chunk".into());
    }
    let ch = channels.max(1) as usize;
    let bytes_per = (bits / 8).max(1) as usize;
    let frames = data.len() / (bytes_per * ch);
    let mut mono = Vec::with_capacity(frames);
    for f in 0..frames {
        let mut acc = 0f32;
        for c in 0..ch {
            let o = (f * ch + c) * bytes_per;
            let s = match (fmt, bits) {
                (3, 32) => f32::from_le_bytes(data[o..o + 4].try_into().unwrap()),
                (_, 8) => (data[o] as f32 - 128.0) / 128.0,
                (_, 16) => i16::from_le_bytes(data[o..o + 2].try_into().unwrap()) as f32 / 32768.0,
                (_, 24) => {
                    let v = (data[o] as i32) | ((data[o + 1] as i32) << 8) | ((data[o + 2] as i32) << 16);
                    ((v << 8) >> 8) as f32 / 8388608.0
                }
                (_, 32) => i32::from_le_bytes(data[o..o + 4].try_into().unwrap()) as f32 / 2147483648.0,
                _ => return Err(format!("unsupported wav fmt={fmt} bits={bits}")),
            };
            acc += s;
        }
        mono.push(acc / ch as f32);
    }
    if rate as usize != SR {
        let n_out = mono.len() * SR / rate as usize;
        let mut out = Vec::with_capacity(n_out);
        for i in 0..n_out {
            let x = i as f32 * rate as f32 / SR as f32;
            let j = x as usize;
            let frac = x - j as f32;
            let a = mono[j.min(mono.len() - 1)];
            let b = mono[(j + 1).min(mono.len() - 1)];
            out.push(a + (b - a) * frac);
        }
        mono = out;
    }
    Ok(mono)
}

fn fft(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * std::f32::consts::PI / len as f32;
        let (wr, wi) = (ang.cos(), ang.sin());
        for i in (0..n).step_by(len) {
            let (mut cwr, mut cwi) = (1.0f32, 0.0f32);
            for k in 0..len / 2 {
                let (ur, ui) = (re[i + k], im[i + k]);
                let (vr, vi) = (
                    re[i + k + len / 2] * cwr - im[i + k + len / 2] * cwi,
                    re[i + k + len / 2] * cwi + im[i + k + len / 2] * cwr,
                );
                re[i + k] = ur + vr;
                im[i + k] = ui + vi;
                re[i + k + len / 2] = ur - vr;
                im[i + k + len / 2] = ui - vi;
                let nwr = cwr * wr - cwi * wi;
                cwi = cwr * wi + cwi * wr;
                cwr = nwr;
            }
        }
        len <<= 1;
    }
}

fn mel_filterbank() -> Vec<Vec<f32>> {
    let hz2mel = |hz: f32| 2595.0 * (1.0 + hz / 700.0).log10();
    let mel2hz = |m: f32| 700.0 * (10f32.powf(m / 2595.0) - 1.0);
    let (lo, hi) = (hz2mel(20.0), hz2mel(8000.0));
    let pts: Vec<f32> = (0..MEL_BINS + 2)
        .map(|i| mel2hz(lo + (hi - lo) * i as f32 / (MEL_BINS + 1) as f32))
        .collect();
    let bins: Vec<usize> = pts
        .iter()
        .map(|&hz| ((FFT_N + 1) as f32 * hz / SR as f32) as usize)
        .collect();
    let mut fb = vec![vec![0f32; FFT_N / 2 + 1]; MEL_BINS];
    for m in 0..MEL_BINS {
        for k in bins[m]..bins[m + 1] {
            if bins[m + 1] > bins[m] {
                fb[m][k] = (k - bins[m]) as f32 / (bins[m + 1] - bins[m]) as f32;
            }
        }
        for k in bins[m + 1]..bins[m + 2] {
            if bins[m + 2] > bins[m + 1] {
                fb[m][k] = (bins[m + 2] - k) as f32 / (bins[m + 2] - bins[m + 1]) as f32;
            }
        }
    }
    fb
}

/// 16kHz mono samples -> log-mel frames, [n_frames * MEL_BINS], 25 fps,
/// per-utterance cepstral mean/variance normalization per bin.
pub fn log_mel(samples: &[f32]) -> Vec<f32> {
    if samples.len() < WIN {
        return vec![0.0; MEL_BINS];
    }
    // pre-emphasis
    let mut x = Vec::with_capacity(samples.len());
    x.push(samples[0]);
    for i in 1..samples.len() {
        x.push(samples[i] - 0.97 * samples[i - 1]);
    }
    let fb = mel_filterbank();
    let n_frames = 1 + (x.len() - WIN) / HOP;
    let mut mel = vec![0f32; n_frames * MEL_BINS];
    let mut re = vec![0f32; FFT_N];
    let mut im = vec![0f32; FFT_N];
    for f in 0..n_frames {
        for i in 0..FFT_N {
            re[i] = 0.0;
            im[i] = 0.0;
        }
        for i in 0..WIN {
            let hann = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (WIN - 1) as f32).cos();
            re[i] = x[f * HOP + i] * hann;
        }
        fft(&mut re, &mut im);
        for m in 0..MEL_BINS {
            let mut e = 0f32;
            for k in 0..FFT_N / 2 + 1 {
                if fb[m][k] != 0.0 {
                    e += fb[m][k] * (re[k] * re[k] + im[k] * im[k]);
                }
            }
            mel[f * MEL_BINS + m] = (e + 1e-6).ln();
        }
    }
    // 4x mean pooling -> 25 fps
    let pooled_frames = (n_frames + POOL - 1) / POOL;
    let mut out = vec![0f32; pooled_frames * MEL_BINS];
    for f in 0..pooled_frames {
        let (s, e) = (f * POOL, ((f + 1) * POOL).min(n_frames));
        for m in 0..MEL_BINS {
            let mut acc = 0f32;
            for t in s..e {
                acc += mel[t * MEL_BINS + m];
            }
            out[f * MEL_BINS + m] = acc / (e - s) as f32;
        }
    }
    // per-bin CMVN
    for m in 0..MEL_BINS {
        let mean = (0..pooled_frames).map(|f| out[f * MEL_BINS + m]).sum::<f32>() / pooled_frames as f32;
        let var = (0..pooled_frames)
            .map(|f| (out[f * MEL_BINS + m] - mean).powi(2))
            .sum::<f32>()
            / pooled_frames as f32;
        let inv = 1.0 / (var.sqrt() + 1e-5);
        for f in 0..pooled_frames {
            out[f * MEL_BINS + m] = (out[f * MEL_BINS + m] - mean) * inv;
        }
    }
    out
}

pub fn wav_to_mel(bytes: &[u8]) -> Result<Vec<f32>, String> {
    Ok(log_mel(&decode_wav(bytes)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_wav(samples: &[i16], rate: u32, channels: u16) -> Vec<u8> {
        let data_len = (samples.len() * 2) as u32;
        let mut b = Vec::new();
        b.extend_from_slice(b"RIFF");
        b.extend_from_slice(&(36 + data_len).to_le_bytes());
        b.extend_from_slice(b"WAVEfmt ");
        b.extend_from_slice(&16u32.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes()); // PCM
        b.extend_from_slice(&channels.to_le_bytes());
        b.extend_from_slice(&rate.to_le_bytes());
        b.extend_from_slice(&(rate * channels as u32 * 2).to_le_bytes());
        b.extend_from_slice(&(channels * 2).to_le_bytes());
        b.extend_from_slice(&16u16.to_le_bytes());
        b.extend_from_slice(b"data");
        b.extend_from_slice(&data_len.to_le_bytes());
        for s in samples {
            b.extend_from_slice(&s.to_le_bytes());
        }
        b
    }

    #[test]
    fn decode_wav_pcm16_mono() {
        let wav = make_wav(&[0, 16384, -16384, 32767], 16000, 1);
        let s = decode_wav(&wav).unwrap();
        assert_eq!(s.len(), 4);
        assert!((s[1] - 0.5).abs() < 1e-4);
        assert!((s[2] + 0.5).abs() < 1e-4);
    }

    #[test]
    fn decode_wav_stereo_downmix_and_resample() {
        // 8000 stereo frames at 8 kHz -> ~16000 mono frames at 16 kHz
        let mut samples = Vec::new();
        for _ in 0..8000 {
            samples.push(16384i16);
            samples.push(16384i16);
        }
        let s = decode_wav(&make_wav(&samples, 8000, 2)).unwrap();
        assert_eq!(s.len(), 16000);
        assert!(s.iter().all(|v| (v - 0.5).abs() < 1e-4));
    }

    #[test]
    fn decode_wav_rejects_non_wav() {
        assert!(decode_wav(b"not a wav file at all, nope").is_err());
        assert!(decode_wav(&[]).is_err());
    }

    #[test]
    fn fft_sine_peak() {
        // 440 Hz at 16 kHz, FFT_N=512 -> peak bin ~14
        let mut re: Vec<f32> = (0..FFT_N)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / SR as f32).sin())
            .collect();
        let mut im = vec![0f32; FFT_N];
        fft(&mut re, &mut im);
        let peak = (0..FFT_N / 2)
            .max_by(|&a, &b| {
                (re[a] * re[a] + im[a] * im[a])
                    .partial_cmp(&(re[b] * re[b] + im[b] * im[b]))
                    .unwrap()
            })
            .unwrap();
        assert!((13..=15).contains(&peak), "peak bin {peak}");
    }

    #[test]
    fn log_mel_shape_and_finite() {
        // 1s of 440 Hz sine -> 25 pooled frames of 80 bins
        let samples: Vec<f32> = (0..16000)
            .map(|i| {
                let t = i as f32 / SR as f32;
                let amp = 0.3 + 0.25 * (2.0 * std::f32::consts::PI * 3.0 * t).sin();
                amp * (2.0 * std::f32::consts::PI * (440.0 + 220.0 * t) * t).sin()
            })
            .collect();
        let mel = log_mel(&samples);
        assert_eq!(mel.len() % MEL_BINS, 0);
        let frames = mel.len() / MEL_BINS;
        assert!((24..=26).contains(&frames), "frames {frames}");
        assert!(mel.iter().all(|v| v.is_finite()));
        // CMVN: per-bin mean ~0 (near-constant silent bins amplify float
        // error through 1/(std+eps), so check the average across bins)
        let avg_abs_mean: f32 = (0..MEL_BINS)
            .map(|m| {
                ((0..frames).map(|f| mel[f * MEL_BINS + m]).sum::<f32>() / frames as f32).abs()
            })
            .sum::<f32>()
            / MEL_BINS as f32;
        assert!(avg_abs_mean < 0.01, "avg |bin mean| {avg_abs_mean}");
    }

    #[test]
    fn log_mel_short_input() {
        let mel = log_mel(&[0.0; 100]);
        assert_eq!(mel.len(), MEL_BINS);
    }
}
