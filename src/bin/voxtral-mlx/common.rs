//! Shared model/tokenizer loading for all three CLI modes (`--file`,
//! `--live`, `--server`).

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

use voxtral_mlx::model::config::VoxtralConfig;
use voxtral_mlx::model::generate::VoxtralRealtime;
use voxtral_mlx::model::weights::WeightMap;
use voxtral_mlx::tokenizer::VoxtralTokenizer;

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
/// transcriptions/sessions as the caller needs — this is the whole point
/// of `--live`/`--server` over re-invoking `--file` per utterance.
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
