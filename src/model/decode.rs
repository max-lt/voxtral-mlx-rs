//! The decoder as a stream: it takes audio embeddings as the encoder produces
//! them. A step reads only the embeddings up to its own position, so the
//! tokens do not depend on how the embeddings are split across calls.

use anyhow::Result;
use mlx_rs::ops::concatenate;
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::Array;

use super::generate::{VoxtralRealtime, EOS_TOKEN, N_DELAY_TOKENS, PREFIX_LEN};
use super::rotating_cache::RotatingKvCache;

pub struct StreamDecoder {
    temperature: f32,
    logit_bias: Vec<(u32, f32)>,
    bias: Option<Array>,
    gates: Vec<Array>,
    text_embeds: Array,
    caches: Vec<RotatingKvCache>,
    /// Embeddings held until the prefix is complete.
    pending: Option<Array>,
    /// Sampled by the last step, emitted by the next one.
    y: Option<Array>,
    done: bool,
}

impl StreamDecoder {
    /// `logit_bias`: see [`VoxtralRealtime::transcribe_tokens_biased`].
    pub fn new(
        model: &mut VoxtralRealtime,
        temperature: f32,
        logit_bias: &[(u32, f32)],
    ) -> Result<Self> {
        Ok(Self {
            temperature,
            logit_bias: logit_bias.to_vec(),
            bias: None,
            gates: model.gates(N_DELAY_TOKENS as f32)?,
            text_embeds: model.prefix_text_embeds()?,
            caches: model.new_stream_decoder_caches(),
            pending: None,
            y: None,
            done: false,
        })
    }

    /// Decodes every position of `embeds` (`[n, dim]`) and returns the new
    /// tokens. Returns nothing after the end-of-stream token.
    pub fn push(&mut self, model: &mut VoxtralRealtime, embeds: &Array) -> Result<Vec<u32>> {
        let mut tokens = Vec::new();
        if self.done {
            return Ok(tokens);
        }

        let embeds = match self.pending.take() {
            Some(pending) => concatenate(&[&pending, embeds], 0)?,
            None => embeds.clone(),
        };
        let n = embeds.shape()[0];
        let dim = embeds.shape()[1];
        let prefix_len = PREFIX_LEN as i32;

        let (mut y, first) = match self.y.take() {
            Some(y) => (y, 0),
            None if n < prefix_len => {
                self.pending = Some(embeds);
                return Ok(tokens);
            }
            None => {
                let prefix = self
                    .text_embeds
                    .add(embeds.index((..prefix_len, ..)))?
                    .reshape(&[1, prefix_len, dim])?;
                let logits =
                    model
                        .language_model
                        .forward(&prefix, &self.gates, true, &mut self.caches)?;
                (self.sample(&logits)?, prefix_len)
            }
        };

        // `y` goes out one step after it is sampled, like generate.py.
        for pos in first..n {
            let token_embed = model.language_model.embed(&y.reshape(&[1, 1])?)?;
            let step = token_embed
                .index((0, 0))
                .add(embeds.index(pos))?
                .reshape(&[1, 1, dim])?;
            let logits =
                model
                    .language_model
                    .forward(&step, &self.gates, false, &mut self.caches)?;
            let next_y = self.sample(&logits)?;

            let token: u32 = y.item_cast();
            if token == EOS_TOKEN {
                self.done = true;
                return Ok(tokens);
            }
            tokens.push(token);
            y = next_y;
        }

        self.y = Some(y);
        Ok(tokens)
    }

    fn sample(&mut self, logits: &Array) -> Result<Array> {
        if self.bias.is_none() && !self.logit_bias.is_empty() {
            let vocab = *logits.shape().last().expect("logits have a vocab dim") as usize;
            let mut values = vec![0f32; vocab];
            for &(id, bias) in &self.logit_bias {
                if let Some(slot) = values.get_mut(id as usize) {
                    *slot += bias;
                }
            }
            self.bias = Some(Array::from_slice(&values, &[vocab as i32]));
        }
        Ok(VoxtralRealtime::sample_biased(
            logits,
            self.temperature,
            self.bias.as_ref(),
        )?)
    }
}
