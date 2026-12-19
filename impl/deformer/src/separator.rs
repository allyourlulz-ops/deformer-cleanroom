//! Separator layer (SPEC §1.3, §1.4): channel handling, resampling, chunking
//! with 50 % overlap periodic-Hann overlap-add.

use crate::config::{SAMPLE_RATE, STEMS};
use crate::model::DeFormer;
use crate::stft::hann_periodic;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SeparateError {
    UnsupportedChannelCount(usize),
    EmptyInput,
    Resample(String),
}

impl std::fmt::Display for SeparateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SeparateError::UnsupportedChannelCount(n) => write!(f, "unsupported channel count {n} (1 or 2 supported)"),
            SeparateError::EmptyInput => write!(f, "empty input"),
            SeparateError::Resample(e) => write!(f, "resampling failed: {e}"),
        }
    }
}
impl std::error::Error for SeparateError {}

/// Anything that maps one stereo chunk `[2][L]` to `K` stereo stems `[K][2][L]`.
pub trait ChunkModel: Sync {
    fn num_stems(&self) -> usize;
    fn window(&self) -> usize;
    fn process_chunk(&self, x: &[Vec<f32>]) -> Vec<Vec<Vec<f32>>>;
}

impl ChunkModel for DeFormer {
    fn num_stems(&self) -> usize {
        self.cfg.k
    }
    fn window(&self) -> usize {
        self.cfg.window
    }
    /// An all-zero chunk has std 0, so every stem is exactly 0 (SPEC §3);
    /// we return that directly without running the network.
    fn process_chunk(&self, x: &[Vec<f32>]) -> Vec<Vec<Vec<f32>>> {
        if x.iter().flatten().all(|&v| v == 0.0) {
            return vec![vec![vec![0.0; x[0].len()]; 2]; self.cfg.k];
        }
        self.forward_chunk(x)
    }
}

/// Chunk + overlap-add over a stereo signal at the model rate.
pub fn overlap_add(model: &dyn ChunkModel, x: &[Vec<f32>]) -> Vec<Vec<Vec<f32>>> {
    let n = x[0].len();
    let l = model.window();
    let h = l / 2;
    let k = model.num_stems();
    // padded length P >= N + 2H with (P - L) a multiple of H
    let min_p = (n + 2 * h).max(l);
    let p = l + (min_p - l).div_ceil(h) * h;
    let mut xp = vec![vec![0.0f32; p]; 2];
    for c in 0..2 {
        xp[c][h..h + n].copy_from_slice(&x[c]);
    }
    let w = hann_periodic(l);
    let mut acc = vec![vec![vec![0.0f32; p]; 2]; k];
    let mut wsum = vec![0.0f32; p];
    let n_chunks = (p - l) / h + 1;
    for j in 0..n_chunks {
        let s = j * h;
        let chunk: Vec<Vec<f32>> = (0..2).map(|c| xp[c][s..s + l].to_vec()).collect();
        let y = model.process_chunk(&chunk);
        for (kk, stem) in y.iter().enumerate() {
            for c in 0..2 {
                let a = &mut acc[kk][c][s..s + l];
                for i in 0..l {
                    a[i] += stem[c][i] * w[i];
                }
            }
        }
        for i in 0..l {
            wsum[s + i] += w[i];
        }
    }
    acc.into_iter()
        .map(|stem| {
            stem.into_iter()
                .map(|ch| (0..n).map(|i| ch[h + i] / wsum[h + i].max(1e-8)).collect())
                .collect()
        })
        .collect()
}

/// Band-limited resampling with rubato's synchronous FFT resampler
/// (`FftFixedIn`): a Blackman-Harris² windowed-sinc low-pass applied in the
/// frequency domain, exact for any rational ratio. The filter delay is removed
/// and the length fixed to round(N * to / from).
///
/// (rubato's time-domain `SincFixedIn` was tried first; its table
/// interpolation left a sub-sample phase error that capped the 48k round trip
/// at ~40–50 dB SNR on noise up to 18 kHz, below the 60 dB target of C8.)
pub fn resample(chans: &[Vec<f32>], from: u32, to: u32) -> Result<Vec<Vec<f32>>, SeparateError> {
    use rubato::{FftFixedIn, Resampler};
    if from == to {
        return Ok(chans.to_vec());
    }
    let nch = chans.len();
    let n = chans[0].len();
    let out_len = (n as f64 * to as f64 / from as f64).round() as usize;
    let err = |e: String| SeparateError::Resample(e);
    let chunk = 1024;
    let mut r = FftFixedIn::<f32>::new(from as usize, to as usize, chunk, 2, nch).map_err(|e| err(e.to_string()))?;
    let delay = r.output_delay();
    let mut out: Vec<Vec<f32>> = vec![Vec::with_capacity(out_len + delay + 4 * chunk); nch];
    let mut pos = 0;
    let push = |out: &mut Vec<Vec<f32>>, o: Vec<Vec<f32>>| {
        for (dst, src) in out.iter_mut().zip(o) {
            dst.extend_from_slice(&src);
        }
    };
    while pos + chunk <= n {
        let slice: Vec<&[f32]> = chans.iter().map(|c| &c[pos..pos + chunk]).collect();
        let o = r.process(&slice, None).map_err(|e| err(e.to_string()))?;
        push(&mut out, o);
        pos += chunk;
    }
    if pos < n {
        let slice: Vec<&[f32]> = chans.iter().map(|c| &c[pos..]).collect();
        let o = r.process_partial(Some(&slice), None).map_err(|e| err(e.to_string()))?;
        push(&mut out, o);
    }
    while out[0].len() < out_len + delay {
        let o = r.process_partial::<&[f32]>(None, None).map_err(|e| err(e.to_string()))?;
        push(&mut out, o);
    }
    Ok(out.into_iter().map(|c| c[delay..delay + out_len].to_vec()).collect())
}

/// Full separation of arbitrary audio `[channels][N]` at `sample_rate`.
/// Returns `[K][channels][N]` at the input rate.
pub fn separate(model: &dyn ChunkModel, audio: &[Vec<f32>], sample_rate: u32) -> Result<Vec<Vec<Vec<f32>>>, SeparateError> {
    let nch = audio.len();
    if nch == 0 || nch > 2 {
        return Err(SeparateError::UnsupportedChannelCount(nch));
    }
    let n = audio[0].len();
    if n == 0 {
        return Err(SeparateError::EmptyInput);
    }
    let stereo: Vec<Vec<f32>> = if nch == 1 { vec![audio[0].clone(), audio[0].clone()] } else { audio.to_vec() };
    let x = resample(&stereo, sample_rate, SAMPLE_RATE)?;
    let stems = overlap_add(model, &x);
    let mut out = Vec::with_capacity(stems.len());
    for stem in stems {
        let mut back = resample(&stem, SAMPLE_RATE, sample_rate)?;
        for c in back.iter_mut() {
            c.resize(n, 0.0);
        }
        if nch == 1 {
            out.push(vec![(0..n).map(|i| 0.5 * (back[0][i] + back[1][i])).collect()]);
        } else {
            out.push(back);
        }
    }
    Ok(out)
}

pub const FOLD4_NAMES: [&str; 4] = ["drums", "bass", "vocals", "other"];

/// Optional 4-stem fold (SPEC §1.2): drums, bass, vocals keep their slots;
/// `other` is the sum of the remaining nine slots.
pub fn fold4(stems: &[Vec<Vec<f32>>]) -> Vec<Vec<Vec<f32>>> {
    assert_eq!(stems.len(), STEMS.len());
    let mut other = stems[3].clone();
    for s in &stems[4..] {
        for (oc, sc) in other.iter_mut().zip(s) {
            for (o, v) in oc.iter_mut().zip(sc) {
                *o += v;
            }
        }
    }
    vec![stems[0].clone(), stems[1].clone(), stems[2].clone(), other]
}
