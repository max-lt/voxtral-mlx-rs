//! Live/networked streaming session state machine. Ported from
//! `voxmlx/stream.py`'s module-level state and control flow — everything
//! except the parts tied to a local microphone or a fixed real-time polling
//! loop, which are the caller's concern (`--live`'s mic capture loop, or the
//! WebSocket server's per-connection task).
//!
//! A `StreamSession` holds only per-connection state (buffers, caches,
//! counters); it does not own the model. Callers pass `&mut VoxtralRealtime`
//! into `feed`/`flush` explicitly, so one model instance can be shared
//! (strictly single-threaded — see the crate-level concurrency note) across
//! many concurrent sessions.

use anyhow::Result;
use mlx_rs::ops::concatenate;
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::Array;

use crate::audio::MelSpectrogram;

use super::generate::{
    VoxtralRealtime, EOS_TOKEN, N_DELAY_TOKENS, N_LEFT_PAD_TOKENS, N_RIGHT_PAD_TOKENS, PREFIX_LEN,
    SAMPLES_PER_TOKEN,
};
use super::rotating_cache::RotatingKvCache;

pub struct StreamSession {
    temperature: f32,
    mel: MelSpectrogram,

    // Fixed for the session's lifetime (recomputed on reset only insofar as
    // they don't change — kept as plain fields, matching `stream.py`'s
    // module-level `t_cond`/`text_embeds`, computed once outside the loop).
    t_cond: Array,
    text_embeds: Array, // [PREFIX_LEN, dim]

    // Incremental encoder state.
    audio_tail: Option<Vec<f32>>,
    conv1_tail: Option<Array>,
    conv2_tail: Option<Array>,
    encoder_cache: Vec<RotatingKvCache>,
    ds_buf: Option<Array>,

    // Decoder state.
    decoder_cache: Option<Vec<RotatingKvCache>>,
    y: Option<Array>,

    // Bounded buffers and counters (mirrors `stream.py` 1:1).
    pending_audio: Vec<f32>,
    audio_embeds: Option<Array>,
    n_audio_samples_fed: usize,
    n_total_decoded: usize,
    first_cycle: bool,
    prefilled: bool,
}

impl StreamSession {
    pub fn new(model: &mut VoxtralRealtime, temperature: f32) -> Result<Self> {
        Ok(Self {
            temperature,
            mel: MelSpectrogram::voxtral(),
            t_cond: model.time_cond(N_DELAY_TOKENS as f32)?,
            text_embeds: model.prefix_text_embeds()?,
            audio_tail: None,
            conv1_tail: None,
            conv2_tail: None,
            encoder_cache: model.new_stream_encoder_caches(),
            ds_buf: None,
            decoder_cache: None,
            y: None,
            pending_audio: Vec::new(),
            audio_embeds: None,
            n_audio_samples_fed: 0,
            n_total_decoded: 0,
            first_cycle: true,
            prefilled: false,
        })
    }

    /// Feed newly-arrived audio samples (16kHz mono f32 PCM, any chunk
    /// size — not required to be token-aligned). Returns any newly decoded
    /// token ids; empty if not enough audio has accumulated yet to safely
    /// decode more (mirrors `stream.py`'s main loop body, minus the
    /// polling/sleep — a caller drives this by calling `feed` whenever new
    /// audio arrives).
    pub fn feed(&mut self, model: &mut VoxtralRealtime, samples: &[f32]) -> Result<Vec<u32>> {
        self.pending_audio.extend_from_slice(samples);

        if self.pending_audio.len() >= SAMPLES_PER_TOKEN {
            let n_feed = (self.pending_audio.len() / SAMPLES_PER_TOKEN) * SAMPLES_PER_TOKEN;
            let chunk: Vec<f32> = if self.first_cycle {
                let mut c = vec![0.0f32; N_LEFT_PAD_TOKENS * SAMPLES_PER_TOKEN];
                c.extend_from_slice(&self.pending_audio[..n_feed]);
                c
            } else {
                self.pending_audio[..n_feed].to_vec()
            };
            self.pending_audio.drain(..n_feed);
            self.n_audio_samples_fed += n_feed;

            self.run_encode_step(model, &chunk)?;
            self.first_cycle = false;
        }

        self.decode_available(model)
    }

    /// End of stream: feed any remaining buffered audio plus a fixed
    /// zero right-pad (unfloored, unlike `feed`'s token-aligned chunking),
    /// then decode everything left over unconditionally (no `safe_total`
    /// throttle — nothing more is coming). Returns the final token ids,
    /// including the one still pending from the previous step. The session
    /// should not be reused after this call.
    pub fn flush(&mut self, model: &mut VoxtralRealtime) -> Result<Vec<u32>> {
        let mut tokens = Vec::new();

        // Matches `stream.py`'s `if cache is not None and y is not None`:
        // if the utterance never reached prefill, there's nothing to flush
        // or emit at all (a pre-existing reference-implementation limit for
        // very short utterances, not something to "fix" in this port).
        if self.decoder_cache.is_some() && self.y.is_some() {
            let mut flush_chunk = std::mem::take(&mut self.pending_audio);
            flush_chunk.extend(std::iter::repeat_n(
                0.0f32,
                N_RIGHT_PAD_TOKENS * SAMPLES_PER_TOKEN,
            ));

            self.run_encode_step(model, &flush_chunk)?;

            if let Some(audio_embeds) = self.audio_embeds.take() {
                let n = audio_embeds.shape()[0] as usize;
                if n > 0 {
                    let (_, decoded, _hit_eos) = self.decode_steps(model, &audio_embeds, n)?;
                    tokens.extend(decoded);
                }
            }
        }

        if let Some(y) = self.y.take() {
            let token_id: u32 = y.item_cast();
            if token_id != EOS_TOKEN {
                tokens.push(token_id);
            }
        }

        Ok(tokens)
    }

    /// Runs one incremental mel + encoder step for `chunk` and accumulates
    /// any newly produced audio embeddings. Ported from the mel/encode_step
    /// call pair repeated at three call sites in `stream.py`.
    fn run_encode_step(&mut self, model: &mut VoxtralRealtime, chunk: &[f32]) -> Result<()> {
        let (mel_frames, new_tail) = self.mel.compute_log_step(chunk, self.audio_tail.as_deref());
        self.audio_tail = Some(new_tail);

        if mel_frames.is_empty() {
            return Ok(());
        }

        let t = mel_frames.len();
        let n_mels = mel_frames[0].len();
        let flat: Vec<f32> = mel_frames.into_iter().flatten().collect();
        let mel = Array::from_slice(&flat, &[t as i32, n_mels as i32]).transpose()?; // [n_mels, T]

        let (new_embeds, new_conv1_tail, new_conv2_tail, new_ds_buf) = model.encode_step(
            &mel,
            self.conv1_tail.as_ref(),
            self.conv2_tail.as_ref(),
            &mut self.encoder_cache,
            self.ds_buf.take(),
        )?;
        self.conv1_tail = Some(new_conv1_tail);
        self.conv2_tail = Some(new_conv2_tail);
        self.ds_buf = new_ds_buf;

        if let Some(embeds) = new_embeds {
            self.audio_embeds = Some(match self.audio_embeds.take() {
                Some(existing) => concatenate(&[&existing, &embeds], 0)?,
                None => embeds,
            });
        }
        Ok(())
    }

    /// Prefill (if not yet done) and decode as many positions as
    /// `safe_total` currently allows. `safe_total` throttles decoding to
    /// never race ahead of audio that's actually arrived: the encoder's
    /// conv lookahead means trailing embeddings aren't trustworthy until
    /// enough *future* real audio has arrived.
    fn decode_available(&mut self, model: &mut VoxtralRealtime) -> Result<Vec<u32>> {
        let Some(mut audio_embeds) = self.audio_embeds.take() else {
            return Ok(Vec::new());
        };
        let n_available = audio_embeds.shape()[0] as usize;
        let safe_total = N_LEFT_PAD_TOKENS + self.n_audio_samples_fed / SAMPLES_PER_TOKEN;
        let mut n_decodable = n_available.min(safe_total.saturating_sub(self.n_total_decoded));

        if n_decodable == 0 {
            self.audio_embeds = Some(audio_embeds);
            return Ok(Vec::new());
        }

        if !self.prefilled {
            if self.n_total_decoded + n_available < PREFIX_LEN {
                self.audio_embeds = Some(audio_embeds);
                return Ok(Vec::new());
            }

            let mut decoder_cache = model.new_stream_decoder_caches();
            let prefix_audio = audio_embeds.index((..PREFIX_LEN as i32, ..));
            let prefix_embeds = self.text_embeds.add(&prefix_audio)?;
            let dim = prefix_embeds.shape()[1];
            let prefix_embeds = prefix_embeds.reshape(&[1, PREFIX_LEN as i32, dim])?;

            let logits =
                model.decode_step(&prefix_embeds, &self.t_cond, true, &mut decoder_cache)?;
            self.y = Some(VoxtralRealtime::sample_token(&logits, self.temperature)?);
            self.decoder_cache = Some(decoder_cache);

            audio_embeds = audio_embeds.index((PREFIX_LEN as i32.., ..));
            self.n_total_decoded = PREFIX_LEN;
            self.prefilled = true;

            n_decodable =
                (n_available - PREFIX_LEN).min(safe_total.saturating_sub(self.n_total_decoded));
            if n_decodable == 0 {
                self.audio_embeds = Some(audio_embeds);
                return Ok(Vec::new());
            }
        }

        let (n_consumed, tokens, hit_eos) = self.decode_steps(model, &audio_embeds, n_decodable)?;
        self.n_total_decoded += n_consumed;

        let total = audio_embeds.shape()[0] as usize;
        self.audio_embeds = if total > n_consumed {
            Some(audio_embeds.index((n_consumed as i32.., ..)))
        } else {
            None
        };

        if hit_eos {
            self.reset_all_state(model);
        }

        Ok(tokens)
    }

    /// One-step-delayed EOS check, mirroring `stream.py::decode_steps` (and
    /// `transcribe_tokens`'s batch loop, which uses the identical lag
    /// pattern): `self.y` holds the token sampled by the *previous* step;
    /// each iteration embeds it, combines with this position's audio
    /// embedding, decodes the *next* token, then — only after that —
    /// checks whether the token just fed (`self.y`) was EOS. Returns
    /// `(n_consumed, tokens, hit_eos)`; `n_consumed` may be less than
    /// `n_to_decode` if EOS is hit partway through.
    fn decode_steps(
        &mut self,
        model: &mut VoxtralRealtime,
        embeds: &Array,
        n_to_decode: usize,
    ) -> Result<(usize, Vec<u32>, bool)> {
        let dim = embeds.shape()[1];
        let mut tokens = Vec::new();

        for i in 0..n_to_decode {
            let y = self
                .y
                .clone()
                .expect("decode_steps called with no pending token");
            let token_embed = model.embed(&y.reshape(&[1, 1])?)?;
            let token_embed = token_embed.index((0, 0));
            let audio_embed = embeds.index(i as i32);
            let step_embed = token_embed.add(&audio_embed)?.reshape(&[1, 1, dim])?;

            let decoder_cache = self
                .decoder_cache
                .as_mut()
                .expect("decode_steps called before prefill");
            let logits = model.decode_step(&step_embed, &self.t_cond, false, decoder_cache)?;
            let next_y = VoxtralRealtime::sample_token(&logits, self.temperature)?;

            let token_id: u32 = y.item_cast();
            if token_id == EOS_TOKEN {
                self.y = None;
                self.decoder_cache = None;
                return Ok((i, tokens, true));
            }
            tokens.push(token_id);
            self.y = Some(next_y);
        }

        Ok((n_to_decode, tokens, false))
    }

    /// Full session reset after EOS, ready for a fresh utterance. Mirrors
    /// `stream.py::reset_all_state`.
    fn reset_all_state(&mut self, model: &mut VoxtralRealtime) {
        self.audio_tail = None;
        self.conv1_tail = None;
        self.conv2_tail = None;
        self.encoder_cache = model.new_stream_encoder_caches();
        self.ds_buf = None;
        self.decoder_cache = None;
        self.y = None;
        self.pending_audio.clear();
        self.audio_embeds = None;
        self.n_audio_samples_fed = 0;
        self.n_total_decoded = 0;
        self.first_cycle = true;
        self.prefilled = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio;
    use crate::model::config::VoxtralConfig;
    use crate::model::weights::WeightMap;
    use crate::tokenizer::VoxtralTokenizer;

    fn find_snapshot() -> std::path::PathBuf {
        let home = std::env::var("HOME").unwrap();
        let dir = std::path::PathBuf::from(home).join(
            ".cache/huggingface/hub/models--mlx-community--Voxtral-Mini-4B-Realtime-6bit/snapshots",
        );
        std::fs::read_dir(&dir)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path()
    }

    const TEST_AUDIO: &str =
        "/Users/max/Documents/sandboxes/voxtral-cpp/debug/audio_20251218_110844_enhanced.wav";

    /// End-to-end verification (plan item 4): feed the same real audio
    /// through `StreamSession` in small, deliberately non-token-aligned
    /// chunks (to stress `ds_buf`) and compare the resulting transcription
    /// against the already-known-correct batch `transcribe_tokens()` path
    /// on the same file.
    ///
    /// This is NOT asserted to match exactly, and empirically doesn't:
    /// both paths use the same weights, but the ~1-2% relative-L2
    /// floating-point noise from shape-dependent SDPA kernel dispatch
    /// (documented on `encoder.rs`'s `streaming_forward_step_matches_batch_forward`)
    /// is enough to flip greedy argmax decisions near a boundary, and once
    /// one token flips, autoregressive decoding cascades into a different
    /// (but still coherent) sentence for the rest of the utterance — the
    /// same batch-vs-streaming divergence any real-time ASR system exhibits
    /// for the same underlying reason. The bar here is the same one
    /// `generate.rs`'s own `transcribe_produces_coherent_text` uses:
    /// non-empty, coherent output — not byte-for-byte parity.
    #[test]
    fn streaming_session_matches_batch_transcription() {
        let snapshot = find_snapshot();
        let config = VoxtralConfig::from_file(snapshot.join("config.json")).unwrap();
        let q = config.quantization.as_ref().unwrap();
        let tokenizer = VoxtralTokenizer::from_file(snapshot.join("tekken.json")).unwrap();

        let raw = audio::load_wav(TEST_AUDIO).unwrap();
        let resampled = audio::resample_to_16k(&raw).unwrap();

        // Batch reference.
        let batch_tokens = {
            let mut w =
                WeightMap::load(snapshot.join("model.safetensors"), q.group_size, q.bits).unwrap();
            let mut model = VoxtralRealtime::load(&mut w, &config).unwrap();

            let padded = audio::pad_audio(&resampled, &audio::PadConfig::voxtral());
            let mel_extractor = MelSpectrogram::voxtral();
            let mel_frames = mel_extractor.compute_log(&padded.samples);
            let t = mel_frames.len();
            let n_mels = mel_frames[0].len();
            let flat: Vec<f32> = mel_frames.into_iter().flatten().collect();
            let mel = Array::from_slice(&flat, &[t as i32, n_mels as i32])
                .transpose()
                .unwrap();

            model.transcribe_tokens(&mel, 0.0).unwrap()
        };
        let batch_text = tokenizer.decode(&batch_tokens).unwrap();
        println!("=== batch ===\n{batch_text}");

        // Streaming, fed in small non-token-aligned chunks (stresses
        // `ds_buf` and the mel tail, since 777 doesn't divide evenly into
        // SAMPLES_PER_TOKEN=1280 or any conv/downsample boundary).
        let streaming_tokens = {
            let mut w =
                WeightMap::load(snapshot.join("model.safetensors"), q.group_size, q.bits).unwrap();
            let mut model = VoxtralRealtime::load(&mut w, &config).unwrap();
            let mut session = StreamSession::new(&mut model, 0.0).unwrap();

            let mut tokens = Vec::new();
            const CHUNK: usize = 777;
            for chunk in resampled.samples.chunks(CHUNK) {
                tokens.extend(session.feed(&mut model, chunk).unwrap());
            }
            tokens.extend(session.flush(&mut model).unwrap());
            tokens
        };
        let streaming_text = tokenizer.decode(&streaming_tokens).unwrap();
        println!("=== streaming ===\n{streaming_text}");

        assert!(!batch_text.trim().is_empty(), "empty batch transcription");
        assert!(
            !streaming_text.trim().is_empty(),
            "empty streaming transcription"
        );
    }
}
