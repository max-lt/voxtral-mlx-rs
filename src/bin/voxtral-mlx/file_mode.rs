//! `--file`: batch (non-streaming) transcription of one or more complete
//! audio files, then exit. The original (and still simplest) mode.

use anyhow::{Context, Result};
use mlx_rs::Array;

use voxtral_mlx::audio::{self, mel::MelSpectrogram, pad::PadConfig};

use crate::common::load_model;

fn load_mel(path: &str) -> Result<Array> {
    let raw = audio::load_wav(path).with_context(|| format!("load {path}"))?;
    let resampled = audio::resample_to_16k(&raw)?;
    let padded = audio::pad_audio(&resampled, &PadConfig::voxtral());

    let mel_extractor = MelSpectrogram::voxtral();
    let mel_frames = mel_extractor.compute_log(&padded.samples); // [T, n_mels]
    let t = mel_frames.len();
    let n_mels = mel_frames.first().context("empty audio")?.len();
    let flat: Vec<f32> = mel_frames.into_iter().flatten().collect();
    let mel = Array::from_slice(&flat, &[t as i32, n_mels as i32]).transpose()?; // [n_mels, T]
    Ok(mel)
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
