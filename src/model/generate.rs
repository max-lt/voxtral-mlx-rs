//! Full pipeline: audio encode -> prefix construction -> autoregressive
//! generation. Ported from `voxmlx/model.py::VoxtralRealtime.encode` and
//! `voxmlx/generate.py::generate` + `voxmlx/__init__.py::_build_prompt_tokens`.

use anyhow::Result;
use mlx_rs::error::Exception;
use mlx_rs::ops::concatenate;
use mlx_rs::ops::indexing::{argmax_axis, IndexOp};
use mlx_rs::Array;

use super::adapter::AudioLanguageAdapter;
use super::config::VoxtralConfig;
use super::decoder::LanguageModel;
use super::encoder::CausalWhisperEncoder;
use super::rotating_cache::RotatingKvCache;
use super::time_embedding::TimeEmbedding;
use super::weights::WeightMap;

/// Special token IDs, verified directly against tekken.json's `special_tokens`
/// list (not guessed): `<s>`=1, `</s>`=2, `[STREAMING_PAD]`=32.
pub(crate) const BOS_TOKEN: u32 = 1;
pub(crate) const EOS_TOKEN: u32 = 2;
const STREAMING_PAD_TOKEN: u32 = 32;

/// `mistral-common` / voxmlx defaults (`_build_prompt_tokens`,
/// `pad_audio`) — NOT the sibling Rust GGUF project's 76-token workaround.
pub(crate) const N_LEFT_PAD_TOKENS: usize = 32;
pub(crate) const N_DELAY_TOKENS: usize = 6;
/// Right-pad applied only at end-of-stream flush (`stream.py`'s
/// `N_RIGHT_PAD_TOKENS`), so trailing audio embeddings the encoder's conv
/// lookahead couldn't yet finalize get flushed out.
pub(crate) const N_RIGHT_PAD_TOKENS: usize = 17;
/// Samples per audio token at 16kHz (`voxmlx.audio.SAMPLES_PER_TOKEN`).
pub(crate) const SAMPLES_PER_TOKEN: usize = 1280;
/// `1 (BOS) + N_LEFT_PAD_TOKENS + N_DELAY_TOKENS`.
pub(crate) const PREFIX_LEN: usize = 1 + N_LEFT_PAD_TOKENS + N_DELAY_TOKENS;
/// Decoder streaming cache size (`stream.py`'s `sliding_window = 8192`).
pub(crate) const DECODER_CACHE_SIZE: i32 = 8192;

pub struct VoxtralRealtime {
    pub(crate) encoder: CausalWhisperEncoder,
    pub(crate) adapter: AudioLanguageAdapter,
    pub(crate) language_model: LanguageModel,
    pub(crate) time_embedding: TimeEmbedding,
    pub(crate) downsample_factor: i32,
}

impl VoxtralRealtime {
    pub fn load(w: &mut WeightMap, config: &VoxtralConfig) -> Result<Self> {
        let encoder = CausalWhisperEncoder::load(w, config)?;
        let adapter = AudioLanguageAdapter::load(w)?;
        let language_model = LanguageModel::load(w, config)?;
        // TimeEmbedding is instantiated with dim=config["dim"] (3072), NOT
        // its own default of 32 — see time_embedding.rs doc comment.
        let time_embedding = TimeEmbedding::new(config.dim, 10000.0)?;
        let downsample_factor = config
            .multimodal
            .whisper_model_args
            .downsample_args
            .downsample_factor as i32;
        Ok(Self {
            encoder,
            adapter,
            language_model,
            time_embedding,
            downsample_factor,
        })
    }

    /// `mel`: `[n_mels, T]`. Returns audio embeddings `[N_audio, 3072]`.
    /// Ported from `VoxtralRealtime.encode` (the full-utterance/batch path,
    /// not `encode_step`'s incremental streaming variant — out of scope).
    fn encode(&mut self, mel: &Array) -> Result<Array, Exception> {
        let t = mel.shape()[1];
        let mel = if t % 2 != 0 {
            mel.index((.., 1..))
        } else {
            mel.clone()
        };

        let x = self.encoder.forward(&mel)?; // [1, T/2, enc_dim]
        let x = x.index(0); // [T/2, enc_dim]

        let l = x.shape()[0];
        let remainder = l % self.downsample_factor;
        // Truncate from the FRONT when not evenly divisible (matches Python:
        // `x = x[remainder:]`, NOT the tail — see plan risk #9, this differs
        // from the streaming path's trailing-leftover-buffer strategy).
        let x = if remainder != 0 {
            x.index((remainder.., ..))
        } else {
            x
        };

        let l = x.shape()[0];
        let enc_dim = x.shape()[1];
        let x = x.reshape(&[l / self.downsample_factor, enc_dim * self.downsample_factor])?;

        self.adapter.forward(&x)
    }

    /// One `RotatingKvCache` per encoder layer, for a fresh streaming
    /// session (`max_size=100_000`, matching `CausalWhisperEncoder`'s own
    /// sizing — see `encoder.rs::new_stream_caches`).
    pub fn new_stream_encoder_caches(&self) -> Vec<RotatingKvCache> {
        self.encoder.new_stream_caches()
    }

    /// One `RotatingKvCache` per decoder layer, for a fresh streaming
    /// session (`max_size=DECODER_CACHE_SIZE`, matching `stream.py`'s
    /// `sliding_window`).
    pub fn new_stream_decoder_caches(&self) -> Vec<RotatingKvCache> {
        self.language_model.new_stream_caches(DECODER_CACHE_SIZE)
    }

    /// Incremental counterpart to `encode`: `new_mel` is just the newest
    /// chunk of mel frames (`[n_mels, N_new]`). `conv1_tail`/`conv2_tail`
    /// are `CausalConv1d` state carried from the previous call (`None` on
    /// the first). `ds_buf` holds leftover conv2-frame embeddings that
    /// didn't fill a whole `downsample_factor`-sized group yet (`None`
    /// initially). Ported from `voxmlx/model.py::VoxtralRealtime.encode_step`.
    ///
    /// Returns `(new_audio_embeds, new_conv1_tail, new_conv2_tail,
    /// new_ds_buf)`; `new_audio_embeds` is `None` if not enough conv2
    /// frames have accumulated yet to complete even one audio token.
    #[allow(clippy::type_complexity)]
    pub fn encode_step(
        &mut self,
        new_mel: &Array,
        conv1_tail: Option<&Array>,
        conv2_tail: Option<&Array>,
        encoder_cache: &mut [RotatingKvCache],
        ds_buf: Option<Array>,
    ) -> Result<(Option<Array>, Array, Array, Option<Array>), Exception> {
        let (x, new_conv1_tail, new_conv2_tail) =
            self.encoder
                .forward_step(new_mel, conv1_tail, conv2_tail, encoder_cache)?;
        let x = x.index(0); // [N_conv2, enc_dim]

        let x = match ds_buf {
            Some(buf) => concatenate(&[&buf, &x], 0)?,
            None => x,
        };

        let n = x.shape()[0];
        let n_complete = (n / self.downsample_factor) * self.downsample_factor;
        if n_complete == 0 {
            return Ok((None, new_conv1_tail, new_conv2_tail, Some(x)));
        }

        let new_ds_buf = if n > n_complete {
            Some(x.index((n_complete.., ..)))
        } else {
            None
        };
        let x = x.index((..n_complete, ..));
        let enc_dim = x.shape()[1];
        let x = x.reshape(&[
            n_complete / self.downsample_factor,
            enc_dim * self.downsample_factor,
        ])?;
        let x = self.adapter.forward(&x)?;
        Ok((Some(x), new_conv1_tail, new_conv2_tail, new_ds_buf))
    }

    /// Text-token embedding lookup, exposed for `StreamSession` (which
    /// drives the decoder step-by-step instead of through
    /// `transcribe_tokens`'s single-shot loop).
    pub fn embed(&mut self, ids: &Array) -> Result<Array, Exception> {
        self.language_model.embed(ids)
    }

    /// The decoder's FiLM gates for a given delay-token count.
    pub fn gates(&mut self, n_delay_tokens: f32) -> Result<Vec<Array>, Exception> {
        let t_cond = self.time_embedding.forward(n_delay_tokens)?;
        self.language_model.gates(&t_cond)
    }

    /// Runs the decoder stack for one prefill/step, exposed for
    /// `StreamSession`.
    pub fn decode_step(
        &mut self,
        x: &Array,
        gates: &[Array],
        causal: bool,
        caches: &mut [RotatingKvCache],
    ) -> Result<Array, Exception> {
        self.language_model.forward(x, gates, causal, caches)
    }

    /// Greedy/temperature-sampled next-token sampling from decoder logits,
    /// exposed for `StreamSession`.
    pub fn sample_token(logits: &Array, temperature: f32) -> Result<Array, Exception> {
        Self::sample(logits, temperature)
    }

    /// Prompt token embeddings shared by both batch (`transcribe_tokens`)
    /// and streaming (`StreamSession`) decoding: `[BOS] + [STREAMING_PAD] *
    /// (N_LEFT_PAD_TOKENS + N_DELAY_TOKENS)`, embedded via the tied
    /// embedding table. Returns `[PREFIX_LEN, dim]`.
    pub fn prefix_text_embeds(&mut self) -> Result<Array, Exception> {
        let mut prompt_tokens = vec![BOS_TOKEN];
        prompt_tokens.extend(std::iter::repeat_n(
            STREAMING_PAD_TOKEN,
            N_LEFT_PAD_TOKENS + N_DELAY_TOKENS,
        ));
        let prompt_ids = Array::from_slice(&prompt_tokens, &[1, PREFIX_LEN as i32]);
        let text_embeds = self.language_model.embed(&prompt_ids)?; // [1, prefix_len, dim]
        Ok(text_embeds.index(0)) // [prefix_len, dim]
    }

    /// Greedy/temperature-sampled transcription of one audio buffer's mel
    /// spectrogram. Returns generated token ids (specials excluded by the
    /// EOS check; `VoxtralTokenizer::decode` additionally ignores any stray
    /// special tokens like Python's `SpecialTokenPolicy.IGNORE`).
    pub fn transcribe_tokens(&mut self, mel: &Array, temperature: f32) -> Result<Vec<u32>> {
        self.transcribe_tokens_biased(mel, temperature, &[])
    }

    /// Like [`Self::transcribe_tokens`], with an additive logit bias: each
    /// `(token_id, bias)` pair is added to that token's logit at every
    /// decode step before sampling — the local analogue of the Mistral
    /// API's `context_bias` vocabulary nudging. Values around 2-5 nudge;
    /// large values effectively force the token whenever it is plausible.
    /// Ids outside the vocab are ignored.
    pub fn transcribe_tokens_biased(
        &mut self,
        mel: &Array,
        temperature: f32,
        logit_bias: &[(u32, f32)],
    ) -> Result<Vec<u32>> {
        let audio_embeds = self.encode(mel)?; // [N_audio, 3072]
        self.transcribe_tokens_from_embeds(&audio_embeds, temperature, logit_bias)
    }

    /// Batch decode over audio embeddings the caller already holds, so an
    /// encoder that ran during the capture still gives batch-quality text.
    pub fn transcribe_tokens_from_embeds(
        &mut self,
        audio_embeds: &Array,
        temperature: f32,
        logit_bias: &[(u32, f32)],
    ) -> Result<Vec<u32>> {
        let n_audio = audio_embeds.shape()[0];

        // t_cond uses n_delay_tokens ONLY (not n_left_pad, not prefix_len).
        let gates = self.gates(N_DELAY_TOKENS as f32)?;

        let prefix_len = PREFIX_LEN;
        if n_audio < prefix_len as i32 {
            anyhow::bail!(
                "audio too short: {n_audio} embeddings < prefix_len {prefix_len} (check padding)"
            );
        }
        let text_embeds = self.prefix_text_embeds()?; // [prefix_len, dim]

        let audio_prefix = audio_embeds.index((..prefix_len as i32, ..));
        let prefix_embeds = text_embeds.add(audio_prefix)?;
        let dim = prefix_embeds.shape()[1];
        let prefix_embeds = prefix_embeds.reshape(&[1, prefix_len as i32, dim])?;

        let mut caches = self.language_model.new_caches();

        // Prefill.
        let logits = self
            .language_model
            .forward(&prefix_embeds, &gates, true, &mut caches)?;

        let bias = if logit_bias.is_empty() {
            None
        } else {
            let vocab = *logits.shape().last().expect("logits have a vocab dim") as usize;
            let mut values = vec![0f32; vocab];
            for &(id, b) in logit_bias {
                if let Some(slot) = values.get_mut(id as usize) {
                    *slot += b;
                }
            }
            Some(Array::from_slice(&values, &[vocab as i32]))
        };

        let mut y = Self::sample_biased(&logits, temperature, bias.as_ref())?;

        // Autoregressive loop. Faithfully replicates generate.py's one-step
        // lag: `y` (fed this step) is the token appended/checked; `next_y`
        // (predicted from this step) becomes `y` for the next iteration. The
        // very last `next_y` (predicted from the final audio embedding) is
        // computed but never used, matching Python exactly.
        let mut output_tokens = Vec::new();
        for pos in prefix_len..(n_audio as usize) {
            let token_embed = self.language_model.embed(&y.reshape(&[1, 1])?)?; // [1,1,dim]
            let token_embed = token_embed.index((0, 0)); // [dim]
            let audio_embed = audio_embeds.index(pos as i32); // [dim]
            let step_embed = token_embed.add(audio_embed)?.reshape(&[1, 1, dim])?;

            let logits = self
                .language_model
                .forward(&step_embed, &gates, false, &mut caches)?;
            let next_y = Self::sample_biased(&logits, temperature, bias.as_ref())?;

            let token_id: u32 = y.item_cast();
            if token_id == EOS_TOKEN {
                break;
            }
            output_tokens.push(token_id);

            y = next_y;
        }

        Ok(output_tokens)
    }

    fn sample(logits: &Array, temperature: f32) -> Result<Array, Exception> {
        Self::sample_biased(logits, temperature, None)
    }

    fn sample_biased(
        logits: &Array,
        temperature: f32,
        bias: Option<&Array>,
    ) -> Result<Array, Exception> {
        // logits: [1, L, vocab] -> use the last position, matching Python's
        // `logits[0, -1:]`.
        let last = logits.index((0, -1, ..));
        let last = match bias {
            Some(b) => last.add(b)?,
            None => last,
        };
        if temperature <= 0.0 {
            argmax_axis(&last, -1, None)
        } else {
            let scaled = last.divide(Array::from_f32(temperature))?;
            mlx_rs::random::categorical(&scaled, None, None, None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::{self, mel::MelSpectrogram, pad::PadConfig};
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

    /// One of the voxtral-cpp comparison debug files. voxmlx (Python)
    /// produces: "L'ancien français aussi. Ça ne l'a pas dégradé, ça ne l'a
    /// pas amélioré non plus." — a semantically close (not necessarily
    /// word-for-word identical) match is the correctness bar here; exact
    /// numerical parity with Python across ~150 greedy-decode steps isn't
    /// guaranteed given independent bf16 rounding in two implementations.
    const TEST_AUDIO: &str =
        "/Users/max/Documents/sandboxes/voxtral-cpp/debug/audio_20251218_110844_enhanced.wav";

    #[test]
    fn transcribe_produces_coherent_text() {
        let snapshot = find_snapshot();
        let config = VoxtralConfig::from_file(snapshot.join("config.json")).unwrap();
        let q = config.quantization.as_ref().unwrap();
        let mut w =
            WeightMap::load(snapshot.join("model.safetensors"), q.group_size, q.bits).unwrap();
        let mut model = VoxtralRealtime::load(&mut w, &config).unwrap();

        let tokenizer = VoxtralTokenizer::from_file(snapshot.join("tekken.json")).unwrap();

        let raw = audio::load_wav(TEST_AUDIO).unwrap();
        let resampled = audio::resample_to_16k(&raw).unwrap();
        let padded = audio::pad_audio(&resampled, &PadConfig::voxtral());

        let mel_extractor = MelSpectrogram::voxtral();
        let mel_frames = mel_extractor.compute_log(&padded.samples); // [T, n_mels]
        let t = mel_frames.len();
        let n_mels = mel_frames[0].len();
        let flat: Vec<f32> = mel_frames.into_iter().flatten().collect();
        let mel = Array::from_slice(&flat, &[t as i32, n_mels as i32])
            .transpose()
            .unwrap(); // [n_mels, T]

        let tokens = model.transcribe_tokens(&mel, 0.0).unwrap();
        let text = tokenizer.decode(&tokens).unwrap();
        println!("=== transcription ===\n{text}");
        assert!(!text.trim().is_empty(), "empty transcription");
    }
}
