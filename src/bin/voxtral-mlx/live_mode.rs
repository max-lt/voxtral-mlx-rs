//! `--live`: local microphone capture, streamed through `StreamSession` and
//! printed as it's transcribed. Purely local — no network involved (that's
//! `--server`'s job); this mode exists so `--live` gets the same
//! load-model-once benefit as `--server` without needing a second process.

use std::io::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::SampleFormat;

use voxtral_mlx::audio::LiveResampler;
use voxtral_mlx::model::session::StreamSession;
use voxtral_mlx::tokenizer::VoxtralTokenizer;

use voxtral_mlx::loader::load_model;

fn print_tokens(tokenizer: &VoxtralTokenizer, tokens: &[u32]) {
    if tokens.is_empty() {
        return;
    }
    if let Ok(text) = tokenizer.decode(tokens) {
        print!("{text}");
        let _ = std::io::stdout().flush();
    }
}

fn downmix(data: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return data.to_vec();
    }
    data.chunks(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect()
}

pub fn run(weights: &str, temp: f32) -> Result<()> {
    let (mut model, tokenizer) = load_model(weights)?;
    let mut session = StreamSession::new(&mut model, temp)?;

    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .context("no default input device (microphone) found")?;
    let supported_config = device
        .default_input_config()
        .context("no default input config for microphone")?;
    let input_rate = supported_config.sample_rate();
    let channels = supported_config.channels() as usize;
    let sample_format = supported_config.sample_format();
    let stream_config: cpal::StreamConfig = supported_config.into();

    eprintln!("Listening on {device} ({input_rate} Hz, {channels} ch)... Ctrl+C to stop.");

    let (tx, rx) = mpsc::channel::<Vec<f32>>();
    let err_fn = |err| eprintln!("audio input stream error: {err}");

    let stream = match sample_format {
        SampleFormat::F32 => {
            let tx = tx.clone();
            device.build_input_stream(
                stream_config,
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    let _ = tx.send(downmix(data, channels));
                },
                err_fn,
                None,
            )
        }
        SampleFormat::I16 => {
            let tx = tx.clone();
            device.build_input_stream(
                stream_config,
                move |data: &[i16], _: &cpal::InputCallbackInfo| {
                    let f: Vec<f32> = data.iter().map(|&s| s as f32 / i16::MAX as f32).collect();
                    let _ = tx.send(downmix(&f, channels));
                },
                err_fn,
                None,
            )
        }
        SampleFormat::U16 => {
            let tx = tx.clone();
            device.build_input_stream(
                stream_config,
                move |data: &[u16], _: &cpal::InputCallbackInfo| {
                    let f: Vec<f32> = data
                        .iter()
                        .map(|&s| (s as f32 - 32768.0) / 32768.0)
                        .collect();
                    let _ = tx.send(downmix(&f, channels));
                },
                err_fn,
                None,
            )
        }
        other => anyhow::bail!("unsupported microphone sample format: {other:?}"),
    }
    .context("failed to build microphone input stream")?;
    stream.play().context("failed to start microphone stream")?;

    let running = Arc::new(AtomicBool::new(true));
    {
        let running = running.clone();
        ctrlc::set_handler(move || running.store(false, Ordering::SeqCst))
            .context("failed to install Ctrl+C handler")?;
    }

    let mut resampler = LiveResampler::new(input_rate, 16000)?;

    while running.load(Ordering::SeqCst) {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(chunk) => {
                let resampled = resampler.process(&chunk)?;
                if !resampled.is_empty() {
                    let tokens = session.feed(&mut model, &resampled)?;
                    print_tokens(&tokenizer, &tokens);
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }

    drop(stream);
    let tokens = session.flush(&mut model)?;
    print_tokens(&tokenizer, &tokens);
    println!();

    Ok(())
}
