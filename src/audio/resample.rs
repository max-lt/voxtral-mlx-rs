// Adapted from voxtral-mini-realtime-rs (Apache-2.0): https://github.com/TrevorS/voxtral-mini-realtime-rs
//! Audio resampling utilities.
//!
//! Uses rubato for high-quality resampling to match Voxtral's expected 16kHz input.

use crate::audio::AudioBuffer;
use anyhow::{Context, Result};
use audioadapter_buffers::owned::InterleavedOwned;
use rubato::{Fft, FixedSync, Resampler};

/// Resample audio to 16kHz (Voxtral's expected sample rate).
pub fn resample_to_16k(audio: &AudioBuffer) -> Result<AudioBuffer> {
    resample(audio, 16000)
}

/// Resample audio to a target sample rate.
pub fn resample(audio: &AudioBuffer, target_rate: u32) -> Result<AudioBuffer> {
    if audio.sample_rate == target_rate {
        return Ok(audio.clone());
    }

    // Use FFT-based resampling for quality
    let mut resampler = Fft::<f32>::new(
        audio.sample_rate as usize,
        target_rate as usize,
        1024, // chunk size
        2,    // sub-chunks
        1,    // channels (mono)
        FixedSync::Input,
    )
    .context("Failed to create resampler")?;

    // Calculate required output buffer size
    let output_len = resampler.process_all_needed_output_len(audio.samples.len());

    // Create input buffer (interleaved format for 1 channel is just the samples)
    let input_buf = InterleavedOwned::new_from(audio.samples.clone(), 1, audio.samples.len())
        .context("Failed to create input buffer")?;

    // Create output buffer
    let mut output_buf = InterleavedOwned::new(0.0f32, 1, output_len);

    // Process all samples
    let (_, actual_output_len) = resampler
        .process_all_into_buffer(&input_buf, &mut output_buf, audio.samples.len(), None)
        .context("Failed to resample audio")?;

    // Extract the output samples
    let output = output_buf.take_data();
    let output = output[..actual_output_len].to_vec();

    Ok(AudioBuffer::new(output, target_rate))
}

/// Stateful resampler for real-time streaming input (e.g. live microphone
/// capture via `--live`), unlike `resample`/`resample_to_16k` above, which
/// require the complete, already-known-length buffer up front.
///
/// Feed arbitrarily-sized chunks as they arrive (e.g. from an audio
/// callback) via `process`; internally buffers input until enough has
/// accumulated for the underlying FFT resampler's fixed input chunk size,
/// draining as many full chunks as are available on each call. A tail of
/// fewer than one chunk's worth of samples is always left buffered for the
/// next call — there is no `flush`, since real-time capture has no natural
/// end until the caller stops feeding it (the sub-chunk tail is a few tens
/// of milliseconds, negligible for interactive use).
pub struct LiveResampler {
    // `None` when input/target rates already match — passthrough, no
    // resampler needed (and `Fft::new` with a 1:1 ratio is an unnecessary
    // degenerate case worth just avoiding entirely).
    resampler: Option<Fft<f32>>,
    input_buf: Vec<f32>,
}

impl LiveResampler {
    pub fn new(input_rate: u32, target_rate: u32) -> Result<Self> {
        if input_rate == target_rate {
            return Ok(Self {
                resampler: None,
                input_buf: Vec::new(),
            });
        }
        let resampler = Fft::<f32>::new(
            input_rate as usize,
            target_rate as usize,
            1024, // chunk size
            2,    // sub-chunks
            1,    // channels (mono)
            FixedSync::Input,
        )
        .context("failed to create streaming resampler")?;
        Ok(Self {
            resampler: Some(resampler),
            input_buf: Vec::new(),
        })
    }

    /// Feed a new chunk of input samples (mono, `input_rate` Hz from
    /// `new`). Returns whatever resampled output could be produced from
    /// the input accumulated so far — may be empty if not enough has
    /// accumulated yet for even one fixed-size resampler chunk.
    pub fn process(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        let Some(resampler) = &mut self.resampler else {
            return Ok(samples.to_vec());
        };

        self.input_buf.extend_from_slice(samples);

        let mut output = Vec::new();
        while self.input_buf.len() >= resampler.input_frames_next() {
            let next_needed = resampler.input_frames_next();
            let input_adapter =
                InterleavedOwned::new_from(self.input_buf[..next_needed].to_vec(), 1, next_needed)
                    .context("build streaming-resample input adapter")?;
            let mut output_adapter =
                InterleavedOwned::new(0.0f32, 1, resampler.output_frames_next());

            let (n_in, n_out) = resampler
                .process_into_buffer(&input_adapter, &mut output_adapter, None)
                .context("streaming resample")?;
            output.extend_from_slice(&output_adapter.take_data()[..n_out]);
            self.input_buf.drain(..n_in);
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resample_same_rate() {
        let audio = AudioBuffer::new(vec![0.5f32; 16000], 16000);
        let resampled = resample_to_16k(&audio).unwrap();
        assert_eq!(resampled.sample_rate, 16000);
        assert_eq!(resampled.len(), audio.len());
    }

    #[test]
    fn test_resample_downsample() {
        // 48kHz to 16kHz (3:1 ratio)
        let audio = AudioBuffer::new(vec![0.5f32; 48000], 48000);
        let resampled = resample_to_16k(&audio).unwrap();
        assert_eq!(resampled.sample_rate, 16000);
        // Should have approximately 1/3 the samples
        let expected_len = 16000;
        assert!(
            (resampled.len() as i64 - expected_len as i64).abs() < 100,
            "Expected ~{} samples, got {}",
            expected_len,
            resampled.len()
        );
    }

    #[test]
    fn test_resample_upsample() {
        // 8kHz to 16kHz (1:2 ratio)
        let audio = AudioBuffer::new(vec![0.5f32; 8000], 8000);
        let resampled = resample_to_16k(&audio).unwrap();
        assert_eq!(resampled.sample_rate, 16000);
        // Should have approximately 2x the samples
        let expected_len = 16000;
        assert!(
            (resampled.len() as i64 - expected_len as i64).abs() < 100,
            "Expected ~{} samples, got {}",
            expected_len,
            resampled.len()
        );
    }

    #[test]
    fn test_resample_preserves_duration() {
        let audio = AudioBuffer::new(vec![0.5f32; 24000], 24000); // 1 second
        let resampled = resample_to_16k(&audio).unwrap();
        // Duration should be approximately preserved
        assert!(
            (resampled.duration_secs() - 1.0).abs() < 0.02,
            "Duration changed significantly: {} -> {}",
            audio.duration_secs(),
            resampled.duration_secs()
        );
    }

    /// A live mic callback delivers small, arbitrarily-sized buffers, not
    /// one big known-length signal — verify `LiveResampler` fed in small
    /// chunks tracks the one-shot batch `resample_to_16k` on the same
    /// signal (a real sine wave, since silence can't catch a resampler
    /// that's merely time-shifted or has the wrong length but is
    /// numerically close on all-zero input).
    #[test]
    fn live_resampler_matches_batch_resample() {
        let sr = 48000;
        let freq = 440.0f32;
        let samples: Vec<f32> = (0..sr)
            .map(|i| (2.0 * std::f32::consts::PI * freq * i as f32 / sr as f32).sin())
            .collect();
        let audio = AudioBuffer::new(samples.clone(), sr);
        let batch = resample_to_16k(&audio).unwrap();

        let mut live = LiveResampler::new(sr, 16000).unwrap();
        let mut streamed = Vec::new();
        // Deliberately not a divisor of the resampler's 1024-frame chunk
        // size, to stress the internal buffering across calls.
        for chunk in samples.chunks(377) {
            streamed.extend(live.process(chunk).unwrap());
        }

        // Lengths should be close (streaming trails by up to ~1 chunk's
        // worth of buffered, not-yet-processed input, and both approaches
        // share the same resampler delay/edge effects).
        let len_diff = (batch.samples.len() as i64 - streamed.len() as i64).abs();
        assert!(
            len_diff < 1024,
            "streaming and batch resample lengths diverge too much: batch={} streamed={}",
            batch.samples.len(),
            streamed.len()
        );

        // Compare RMS energy over the steady-state middle section (not
        // pointwise): the chunked and one-shot paths use different internal
        // filter delays, so samples aren't aligned index-for-index, but a
        // correctly resampled 440Hz sine should have essentially the same
        // energy either way. A pointwise/misaligned comparison would flag a
        // pure phase shift as "wrong" even though the resampling itself is
        // correct.
        let rms = |xs: &[f32]| (xs.iter().map(|x| x * x).sum::<f32>() / xs.len() as f32).sqrt();
        let mid = |xs: &[f32]| {
            let start = xs.len() / 4;
            let end = xs.len() * 3 / 4;
            rms(&xs[start..end])
        };
        let batch_rms = mid(&batch.samples);
        let streamed_rms = mid(&streamed);
        assert!(
            (batch_rms - streamed_rms).abs() < 0.05,
            "streaming resample RMS diverges from batch reference: batch_rms={batch_rms} streamed_rms={streamed_rms}"
        );
    }
}
