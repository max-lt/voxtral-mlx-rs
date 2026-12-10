//! Encoder-only streaming: run the causal encoder while the audio arrives,
//! then decode once with [`VoxtralRealtime::transcribe_tokens_from_embeds`].
//! The encoder is causal, so the result does not depend on audio that comes
//! later, and the decoder keeps the text quality of `transcribe_tokens`.
//!
//! [`super::session::StreamSession`] decodes as it goes instead, which trades
//! text quality for latency.

use anyhow::Result;
use mlx_rs::ops::concatenate;
use mlx_rs::Array;

use crate::audio::MelSpectrogram;

use super::generate::{
    VoxtralRealtime, N_LEFT_PAD_TOKENS, N_RIGHT_PAD_TOKENS, SAMPLES_PER_TOKEN,
};
use super::rotating_cache::RotatingKvCache;

/// Audio tokens per encoder step. One step per token costs 16 times the
/// batch encoder, because each step launches kernels over tiny shapes.
const STEP_TOKENS: usize = 12;

pub struct StreamEncoder {
    mel: MelSpectrogram,
    audio_tail: Option<Vec<f32>>,
    conv1_tail: Option<Array>,
    conv2_tail: Option<Array>,
    encoder_cache: Vec<RotatingKvCache>,
    ds_buf: Option<Array>,
    audio_embeds: Option<Array>,
    pending: Vec<f32>,
    /// Real samples fed, without the padding. Sets the tail alignment.
    n_samples: usize,
    started: bool,
}

impl StreamEncoder {
    pub fn new(model: &mut VoxtralRealtime) -> Self {
        Self {
            mel: MelSpectrogram::voxtral(),
            audio_tail: None,
            conv1_tail: None,
            conv2_tail: None,
            encoder_cache: model.new_stream_encoder_caches(),
            ds_buf: None,
            audio_embeds: None,
            pending: Vec::new(),
            n_samples: 0,
            started: false,
        }
    }

    /// Feed newly captured samples: 16 kHz mono f32, any chunk size.
    pub fn feed(&mut self, model: &mut VoxtralRealtime, samples: &[f32]) -> Result<()> {
        if !self.started {
            // pad_audio left-pads the batch path by the same amount.
            self.pending.extend(std::iter::repeat_n(
                0.0f32,
                N_LEFT_PAD_TOKENS * SAMPLES_PER_TOKEN,
            ));
            self.started = true;
        }

        self.pending.extend_from_slice(samples);
        self.n_samples += samples.len();

        let step = STEP_TOKENS * SAMPLES_PER_TOKEN;
        while self.pending.len() >= step {
            let chunk: Vec<f32> = self.pending.drain(..step).collect();
            self.encode_step(model, &chunk)?;
        }
        Ok(())
    }

    /// End of capture: append the same right pad as the batch path, then
    /// return the audio embeddings not taken yet. None when nothing was fed.
    pub fn finish(mut self, model: &mut VoxtralRealtime) -> Result<Option<Array>> {
        if !self.started {
            return Ok(None);
        }

        let remainder = self.n_samples % SAMPLES_PER_TOKEN;
        let align = if remainder == 0 {
            0
        } else {
            SAMPLES_PER_TOKEN - remainder
        };
        let mut tail = std::mem::take(&mut self.pending);
        tail.extend(std::iter::repeat_n(
            0.0f32,
            align + N_RIGHT_PAD_TOKENS * SAMPLES_PER_TOKEN,
        ));
        self.encode_step(model, &tail)?;

        Ok(self.audio_embeds.take())
    }

    /// The audio embeddings produced since the last call.
    pub fn take_embeds(&mut self) -> Option<Array> {
        self.audio_embeds.take()
    }

    fn encode_step(&mut self, model: &mut VoxtralRealtime, chunk: &[f32]) -> Result<()> {
        let (mel_frames, new_tail) = self.mel.compute_log_step(chunk, self.audio_tail.as_deref());
        self.audio_tail = Some(new_tail);

        if mel_frames.is_empty() {
            return Ok(());
        }

        let t = mel_frames.len();
        let n_mels = mel_frames[0].len();
        let flat: Vec<f32> = mel_frames.into_iter().flatten().collect();
        let mel = Array::from_slice(&flat, &[t as i32, n_mels as i32]).transpose()?;

        let (new_embeds, conv1_tail, conv2_tail, ds_buf) = model.encode_step(
            &mel,
            self.conv1_tail.as_ref(),
            self.conv2_tail.as_ref(),
            &mut self.encoder_cache,
            self.ds_buf.take(),
        )?;
        self.conv1_tail = Some(conv1_tail);
        self.conv2_tail = Some(conv2_tail);
        self.ds_buf = ds_buf;

        if let Some(embeds) = new_embeds {
            // MLX is lazy. Without this the encoder work lands on the
            // decoder's first item() call, after the capture has ended.
            embeds.eval()?;
            self.audio_embeds = Some(match self.audio_embeds.take() {
                Some(existing) => concatenate(&[&existing, &embeds], 0)?,
                None => embeds,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio;
    use crate::model::config::VoxtralConfig;
    use crate::model::weights::WeightMap;
    use crate::tokenizer::VoxtralTokenizer;
    use std::time::Instant;

    fn find_snapshot() -> std::path::PathBuf {
        let home = std::env::var("HOME").unwrap();
        let dir = std::path::PathBuf::from(home).join(
            ".cache/huggingface/hub/models--mlx-community--Voxtral-Mini-4B-Realtime-6bit/snapshots",
        );
        std::fs::read_dir(&dir).unwrap().next().unwrap().unwrap().path()
    }

    const TEST_AUDIO: &str =
        "/Users/max/Documents/sandboxes/voxtral-cpp/debug/audio_20251218_103629_enhanced.wav";

    /// Feeding the encoder during the capture must cost about what the batch
    /// encoder costs, or the split burns more work than the latency it hides.
    /// The text is not asserted equal: the streaming encoder carries the 2%
    /// relative L2 noise measured by
    /// `encoder.rs::streaming_forward_step_matches_batch_forward`.
    #[test]
    fn streamed_encode_then_batch_decode() {
        let snapshot = find_snapshot();
        let config = VoxtralConfig::from_file(snapshot.join("config.json")).unwrap();
        let q = config.quantization.as_ref().unwrap();
        let tokenizer = VoxtralTokenizer::from_file(snapshot.join("tekken.json")).unwrap();
        let mut w =
            WeightMap::load(snapshot.join("model.safetensors"), q.group_size, q.bits).unwrap();
        let mut model = VoxtralRealtime::load(&mut w, &config).unwrap();

        let raw = audio::load_wav(TEST_AUDIO).unwrap();
        let resampled = audio::resample_to_16k(&raw).unwrap();
        let seconds = resampled.samples.len() as f32 / 16_000.0;

        for pass in 0..3 {
            let batch_start = Instant::now();
            let padded = audio::pad_audio(&resampled, &audio::PadConfig::voxtral());
            let mel = crate::loader::mel_array(MelSpectrogram::voxtral().compute_log(&padded.samples)).unwrap();
            let batch_tokens = model.transcribe_tokens(&mel, 0.0).unwrap();
            let batch_time = batch_start.elapsed();

            let mut encoder = StreamEncoder::new(&mut model);
            let encode_start = Instant::now();
            for chunk in resampled.samples.chunks(1600) {
                encoder.feed(&mut model, chunk).unwrap();
            }
            let embeds = encoder.finish(&mut model).unwrap().unwrap();
            embeds.eval().unwrap();
            let encode_time = encode_start.elapsed();

            let decode_start = Instant::now();
            let split_tokens = model
                .transcribe_tokens_from_embeds(&embeds, 0.0, &[])
                .unwrap();
            let decode_time = decode_start.elapsed();

            println!(
                "{seconds:.2} s audio, pass {pass}: batch {:.3} | streamed encode {:.3} | decode {:.3}",
                batch_time.as_secs_f32(),
                encode_time.as_secs_f32(),
                decode_time.as_secs_f32(),
            );

            if pass == 2 {
                println!("batch: {}", tokenizer.decode(&batch_tokens).unwrap().trim());
                println!("split: {}", tokenizer.decode(&split_tokens).unwrap().trim());
                assert!(!split_tokens.is_empty(), "empty transcription");
            }
        }
    }
}
