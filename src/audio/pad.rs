// Adapted from voxtral-mini-realtime-rs (Apache-2.0): https://github.com/TrevorS/voxtral-mini-realtime-rs
//! Audio padding for streaming inference.
//!
//! Voxtral streaming mode requires left-padding audio with silence to align
//! with the prefix tokens. This module implements the padding logic.
//!
//! ## Note on left-pad token count
//!
//! This crate targets the bf16/quantized-via-MLX reference implementation
//! (`voxmlx`), which uses the upstream `mistral-common` defaults: 32 left-pad
//! tokens (at 12.5 Hz) + 6 decoder delay tokens = 38-token streaming prefix,
//! with only the first 32 of those covered by audio-side silence padding.
//! This differs from the GGUF Q4_0 implementation in the sibling
//! `voxtral-mini-realtime-rs` project, which pads to 76 tokens as a
//! quantization-robustness workaround not needed here.

use super::AudioBuffer;

/// Padding configuration for Voxtral streaming.
#[derive(Debug, Clone)]
pub struct PadConfig {
    /// Sample rate (must be 16kHz for Voxtral).
    pub sample_rate: u32,
    /// Number of left padding tokens (default: 32, matching mistral-common / voxmlx).
    pub n_left_pad_tokens: usize,
    /// Frame rate in Hz (default: 12.5).
    pub frame_rate: f32,
    /// Extra right padding tokens for encoder alignment (default: 17).
    /// mistral-common adds 17 extra tokens to ensure proper conv/reshape alignment.
    pub extra_right_pad_tokens: usize,
}

impl Default for PadConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16000,
            // 32 tokens at 12.5 Hz, matching mistral-common / voxmlx's pad_audio
            // defaults (n_left_pad_tokens=32, n_right_pad_tokens=17).
            n_left_pad_tokens: 32,
            frame_rate: 12.5,
            extra_right_pad_tokens: 17,
        }
    }
}

impl PadConfig {
    /// Create a new padding configuration with Voxtral defaults.
    pub fn voxtral() -> Self {
        Self::default()
    }

    /// Samples per audio token.
    pub fn samples_per_token(&self) -> usize {
        (self.sample_rate as f32 / self.frame_rate) as usize
    }

    /// Number of samples to left-pad.
    pub fn left_pad_samples(&self) -> usize {
        self.n_left_pad_tokens * self.samples_per_token()
    }

    /// Calculate right padding needed to align to token boundary plus extra padding.
    ///
    /// mistral-common pads to token boundary + 17 extra tokens for proper
    /// convolution and reshape alignment in the encoder.
    pub fn right_pad_samples(&self, total_samples: usize) -> usize {
        let spt = self.samples_per_token();
        let remainder = total_samples % spt;
        let alignment_pad = if remainder == 0 { 0 } else { spt - remainder };
        let extra_pad = self.extra_right_pad_tokens * spt;
        alignment_pad + extra_pad
    }
}

/// Left-pad audio with silence for streaming inference.
///
/// This adds zeros at the beginning of the audio to align with the
/// `n_left_pad_tokens` prefix, and optionally right-pads to align
/// to a token boundary.
///
/// # Arguments
/// * `audio` - Input audio buffer (should be 16kHz)
/// * `config` - Padding configuration
///
/// # Returns
/// New audio buffer with padding applied
pub fn pad_audio(audio: &AudioBuffer, config: &PadConfig) -> AudioBuffer {
    let left_pad = config.left_pad_samples();
    let right_pad = config.right_pad_samples(audio.samples.len() + left_pad);

    let total_len = left_pad + audio.samples.len() + right_pad;
    let mut padded = vec![0.0f32; total_len];

    // Copy original audio after left padding
    padded[left_pad..left_pad + audio.samples.len()].copy_from_slice(&audio.samples);

    AudioBuffer {
        samples: padded,
        sample_rate: audio.sample_rate,
    }
}

/// Calculate the number of audio tokens for a given number of samples.
pub fn num_audio_tokens(samples: usize, config: &PadConfig) -> usize {
    samples / config.samples_per_token()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pad_config_defaults() {
        let config = PadConfig::voxtral();
        assert_eq!(config.sample_rate, 16000);
        assert_eq!(config.n_left_pad_tokens, 32);
        assert_eq!(config.frame_rate, 12.5);
        assert_eq!(config.samples_per_token(), 1280);
        assert_eq!(config.left_pad_samples(), 32 * 1280);
    }

    #[test]
    fn test_right_pad_alignment() {
        let config = PadConfig::voxtral();

        // Extra padding = 17 * 1280 = 21760 samples
        let extra = 17 * 1280;

        // Already aligned to token boundary - just add extra
        assert_eq!(config.right_pad_samples(1280 * 10), extra);

        // Needs alignment + extra
        assert_eq!(config.right_pad_samples(1280 * 10 + 100), 1180 + extra);
        assert_eq!(config.right_pad_samples(1280 * 10 + 1), 1279 + extra);
    }

    #[test]
    fn test_pad_audio() {
        let config = PadConfig::voxtral();

        // Create test audio (not aligned to token boundary)
        let audio = AudioBuffer {
            samples: vec![1.0; 255168], // Same as test_data/mary_had_lamb.wav
            sample_rate: 16000,
        };

        let padded = pad_audio(&audio, &config);
        let left_pad = config.left_pad_samples();

        // Check left padding (zeros)
        for &s in &padded.samples[..left_pad] {
            assert_eq!(s, 0.0, "Left padding should be zeros");
        }

        // Check original audio preserved
        for (i, &s) in audio.samples.iter().enumerate() {
            assert_eq!(
                padded.samples[left_pad + i],
                s,
                "Original audio should be preserved"
            );
        }

        // Check total is aligned
        assert_eq!(
            padded.samples.len() % config.samples_per_token(),
            0,
            "Total should be aligned to token boundary"
        );

        // With 32-token left pad: 32 * 1280 = 40960 samples
        // Original: 255168 samples
        // Total after left: 40960 + 255168 = 296128
        // 296128 % 1280 = 448, alignment pad = 1280 - 448 = 832
        // Extra pad: 17 * 1280 = 21760
        // Total: 296128 + 832 + 21760 = 318720 samples = 249 tokens
        let expected_total = 40960 + 255168 + 832 + 21760;
        assert_eq!(padded.samples.len(), expected_total);
        assert_eq!(padded.samples.len(), 318720);

        let num_tokens = num_audio_tokens(padded.samples.len(), &config);
        assert_eq!(num_tokens, 249);
    }

    #[test]
    fn test_pad_matches_expected() {
        // Verify padding with 32-token left pad (mistral-common / voxmlx default).
        // With original 255168-sample audio:
        // - Left pad: 40960 samples (32 tokens)
        // - Right pad: 22592 samples (alignment + 17 extra tokens)
        // - Total: 318720 samples (249 tokens)

        let config = PadConfig::voxtral();
        let audio = AudioBuffer {
            samples: vec![0.5; 255168],
            sample_rate: 16000,
        };

        let padded = pad_audio(&audio, &config);
        let left_pad = config.left_pad_samples();

        // Left padding: 32 tokens
        assert_eq!(left_pad, 40960);

        // Total: 249 tokens
        let tokens = num_audio_tokens(padded.samples.len(), &config);
        assert_eq!(tokens, 249);

        // Verify the audio starts at the right position
        assert_eq!(padded.samples[left_pad], 0.5);
        assert_eq!(padded.samples[left_pad - 1], 0.0);

        // Verify right padding is zeros
        let right_pad_start = left_pad + 255168;
        assert_eq!(padded.samples[right_pad_start], 0.0);
    }
}
