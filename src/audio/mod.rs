// Adapted from voxtral-mini-realtime-rs (Apache-2.0): https://github.com/TrevorS/voxtral-mini-realtime-rs
//! Audio processing for Voxtral.
//!
//! Handles WAV I/O, resampling, mel spectrogram computation, and chunking.

pub mod chunk;
pub mod io;
pub mod mel;
pub mod pad;
pub mod resample;

pub use chunk::{chunk_audio, needs_chunking, AudioChunk, ChunkConfig, ChunkIterator};
pub use io::{load_wav, load_wav_bytes, save_wav, AudioBuffer};
pub use mel::{MelConfig, MelSpectrogram};
pub use pad::{num_audio_tokens, pad_audio, PadConfig};
pub use resample::{resample_to_16k, LiveResampler};

/// Batch front-end: WAV bytes → padded log-mel frames `[T][n_mels]`.
/// Pure CPU (no MLX) — safe to call off the model-owning thread.
pub fn log_mel_frames(bytes: &[u8]) -> anyhow::Result<Vec<Vec<f32>>> {
    let raw = load_wav_bytes(bytes)?;
    let resampled = resample_to_16k(&raw)?;
    let padded = pad_audio(&resampled, &PadConfig::voxtral());
    Ok(MelSpectrogram::voxtral().compute_log(&padded.samples))
}
