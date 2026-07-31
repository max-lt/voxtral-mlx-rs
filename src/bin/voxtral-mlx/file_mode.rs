//! `--file`: batch (non-streaming) transcription of one or more complete
//! audio files, then exit. The original (and still simplest) mode.

use anyhow::{Context, Result};
use mlx_rs::Array;

use voxtral_mlx::audio;
use voxtral_mlx::loader::{load_model, mel_array};

fn load_mel(path: &str) -> Result<Array> {
    let bytes = std::fs::read(path).with_context(|| format!("load {path}"))?;
    mel_array(audio::log_mel_frames(&bytes)?)
}

pub fn run(weights: &str, files: &[String], temp: f32) -> Result<()> {
    let (mut model, tokenizer) = load_model(weights)?;

    for audio_path in files {
        let mel = load_mel(audio_path)?;
        let tokens = model.transcribe_tokens(&mel, temp)?;
        let text = tokenizer.decode(&tokens)?;
        println!("{}", text.trim());
    }

    Ok(())
}
