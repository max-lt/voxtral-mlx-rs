//! `config.json` schema for `mlx-community/Voxtral-Mini-4B-Realtime-6bit`.
//!
//! Field values as read directly from the downloaded checkpoint (see
//! `~/.cache/huggingface/hub/models--mlx-community--Voxtral-Mini-4B-Realtime-6bit`):
//! decoder dim=3072, n_layers=26, n_heads=32, n_kv_heads=8, head_dim=128,
//! hidden_dim=9216, quantization={group_size:64, bits:6}; encoder dim=1280,
//! n_layers=32, n_heads=32, n_kv_heads=32 (no GQA), head_dim=64, hidden_dim=5120.

use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct QuantizationConfig {
    pub group_size: i32,
    pub bits: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AudioEncodingArgs {
    pub sampling_rate: u32,
    pub frame_rate: f32,
    pub num_mel_bins: usize,
    pub hop_length: usize,
    pub window_size: usize,
    pub global_log_mel_max: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EncoderArgs {
    pub audio_encoding_args: AudioEncodingArgs,
    pub dim: i32,
    pub n_layers: usize,
    pub head_dim: i32,
    pub hidden_dim: i32,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub use_biases: bool,
    pub rope_theta: f32,
    pub norm_eps: f32,
    /// Declared in config but NOT enforced as an attention mask anywhere in
    /// the reference implementation (plain causal SDPA is used regardless) —
    /// do not implement windowing based on this value. See plan Risks.
    #[allow(dead_code)]
    pub sliding_window: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DownsampleArgs {
    pub downsample_factor: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WhisperModelArgs {
    pub encoder_args: EncoderArgs,
    pub downsample_args: DownsampleArgs,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MultimodalArgs {
    pub whisper_model_args: WhisperModelArgs,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VoxtralConfig {
    pub ada_rms_norm_t_cond_dim: i32,
    /// Decoder residual dim. Also the dimensionality of `t_cond`
    /// (`TimeEmbedding` is instantiated with `dim=config["dim"]`, NOT the
    /// TimeEmbedding class's own default of 32 — see model.py line 71).
    pub dim: i32,
    pub head_dim: i32,
    pub hidden_dim: i32,
    pub multimodal: MultimodalArgs,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub n_layers: usize,
    pub norm_eps: f32,
    pub quantization: Option<QuantizationConfig>,
    pub rope_theta: f32,
    pub tied_embeddings: bool,
    pub use_biases: bool,
    pub vocab_size: i32,
}

impl VoxtralConfig {
    pub fn from_file<P: AsRef<Path>>(path: P) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&text)?)
    }
}
