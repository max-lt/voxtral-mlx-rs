//! Weights resolution and model loading, shared by the CLI and library
//! consumers.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

use mlx_rs::Array;

use crate::model::config::VoxtralConfig;
use crate::model::generate::VoxtralRealtime;
use crate::model::weights::WeightMap;
use crate::tokenizer::VoxtralTokenizer;

/// `weights`: a local HF snapshot directory, or a HuggingFace repo id to
/// download (cached under ~/.cache/huggingface, shared with any local
/// Python voxmlx install).
pub fn resolve_weights_dir(weights: &str) -> Result<PathBuf> {
    let path = Path::new(weights);
    if path.is_dir() {
        return Ok(path.to_path_buf());
    }

    let api = hf_hub::api::sync::Api::new()?;
    let repo = api.model(weights.to_string());
    let config_path = repo.get("config.json").context("download config.json")?;
    repo.get("model.safetensors")
        .context("download model.safetensors")?;
    repo.get("tekken.json").context("download tekken.json")?;

    Ok(config_path
        .parent()
        .context("resolve snapshot directory")?
        .to_path_buf())
}

/// Loads the model + tokenizer once, for reuse across as many
/// transcriptions/sessions as the caller needs.
pub fn load_model(weights: &str) -> Result<(VoxtralRealtime, VoxtralTokenizer)> {
    let snapshot = resolve_weights_dir(weights)?;
    let config =
        VoxtralConfig::from_file(snapshot.join("config.json")).context("parse config.json")?;
    let quant = config
        .quantization
        .as_ref()
        .context("config.json missing quantization block")?;

    let mut weight_map = WeightMap::load(
        snapshot.join("model.safetensors"),
        quant.group_size,
        quant.bits,
    )
    .context("load model.safetensors")?;
    let model = VoxtralRealtime::load(&mut weight_map, &config).context("build model")?;

    let tokenizer =
        VoxtralTokenizer::from_file(snapshot.join("tekken.json")).context("load tekken.json")?;

    Ok((model, tokenizer))
}

/// `[T][n_mels]` log-mel frames → the `[n_mels, T]` input
/// [`VoxtralRealtime::transcribe_tokens`] expects. Split from
/// [`crate::audio::log_mel_frames`] so the Array can be built on the
/// model-owning thread while the frames are computed elsewhere.
pub fn mel_array(frames: Vec<Vec<f32>>) -> Result<Array> {
    let t = frames.len();
    let n_mels = frames.first().context("empty audio")?.len();
    let flat: Vec<f32> = frames.into_iter().flatten().collect();
    Ok(Array::from_slice(&flat, &[t as i32, n_mels as i32]).transpose()?)
}
