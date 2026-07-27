//! Decoder half of Voxtral Realtime: GQA transformer + AdaptiveNorm FiLM
//! gating + tied quantized LM head. Ported from `voxmlx/language_model.py`.
//!
//! All decoder projections are bias=False (config `use_biases: false`,
//! verified against the checkpoint: no decoder `.bias` key exists anywhere).

use anyhow::Result;
use mlx_rs::error::Exception;
use mlx_rs::fast::{scaled_dot_product_attention, ScaledDotProductAttentionMask};
use mlx_rs::module::Module;
use mlx_rs::nn::{self, QuantizedEmbedding, QuantizedLinear, RmsNorm};
use mlx_rs::Array;

use super::cache::KvCache;
use super::config::VoxtralConfig;
use super::rotating_cache::{Cache, RotatingKvCache};
use super::weights::WeightMap;

pub struct DecoderAttention {
    n_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    scale: f32,
    rope_theta: f32,
    q_proj: QuantizedLinear,
    k_proj: QuantizedLinear,
    v_proj: QuantizedLinear,
    o_proj: QuantizedLinear,
}

impl DecoderAttention {
    fn load(
        w: &mut WeightMap,
        prefix: &str,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        rope_theta: f32,
    ) -> Result<Self> {
        Ok(Self {
            n_heads,
            n_kv_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            rope_theta,
            q_proj: w.quantized_linear(&format!("{prefix}.q_proj"))?,
            k_proj: w.quantized_linear(&format!("{prefix}.k_proj"))?,
            v_proj: w.quantized_linear(&format!("{prefix}.v_proj"))?,
            o_proj: w.quantized_linear(&format!("{prefix}.o_proj"))?,
        })
    }

    /// `causal`: `true` for prefill (matches Python's `mask="causal"`),
    /// `false` for single-step decode (matches Python's `mask=None` exactly —
    /// NOT collapsed to causal, since MLX's causal SDPA mask semantics for
    /// `T_q=1, T_kv=offset+1` aren't verified to be offset-aware here; the
    /// Python reference relies on the cache holding only causally-valid prior
    /// keys and passes no mask at all for decode steps, so we do too).
    fn forward<C: Cache>(
        &mut self,
        x: &Array,
        causal: bool,
        cache: &mut C,
    ) -> Result<Array, Exception> {
        let shape = x.shape();
        let (b, l) = (shape[0], shape[1]);

        let q = self.q_proj.forward(x)?;
        let k = self.k_proj.forward(x)?;
        let v = self.v_proj.forward(x)?;

        let q = q
            .reshape(&[b, l, self.n_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let k = k
            .reshape(&[b, l, self.n_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v = v
            .reshape(&[b, l, self.n_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let offset = cache.offset();
        // Call the raw fast::rope op directly on the 4D [B,heads,L,head_dim]
        // array (matching Python's `mx.fast.rope(q, ...)` exactly) rather
        // than going through `nn::RotaryPositionalEncoding::forward`, which
        // internally reshapes to 3D (collapsing B/heads) before calling the
        // native op and reshapes back — that reshape, applied to the
        // non-contiguous array produced by `transpose_axes`, scrambles values
        // for L=1 non-zero-offset calls (i.e. every single-step decode call
        // after the first): isolated by comparing pre/post-rope stats against
        // the Python reference, which matched before rope and diverged hugely
        // after, pointing squarely at this wrapper's reshape.
        let q = mlx_rs::fast::rope(&q, self.head_dim, true, self.rope_theta, 1.0, offset, None)?;
        let k = mlx_rs::fast::rope(&k, self.head_dim, true, self.rope_theta, 1.0, offset, None)?;

        let (k, v) = cache.update_and_fetch(k, v)?;

        let mask = if causal {
            Some(ScaledDotProductAttentionMask::Causal)
        } else {
            None
        };
        let out = scaled_dot_product_attention(&q, &k, &v, self.scale, mask, None)?;
        let out = out.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, l, -1])?;
        self.o_proj.forward(&out)
    }
}

pub struct DecoderSwiGlu {
    gate_proj: QuantizedLinear,
    up_proj: QuantizedLinear,
    down_proj: QuantizedLinear,
}

impl DecoderSwiGlu {
    fn load(w: &mut WeightMap, prefix: &str) -> Result<Self> {
        Ok(Self {
            gate_proj: w.quantized_linear(&format!("{prefix}.gate_proj"))?,
            up_proj: w.quantized_linear(&format!("{prefix}.up_proj"))?,
            down_proj: w.quantized_linear(&format!("{prefix}.down_proj"))?,
        })
    }

    fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        let gate = nn::silu(self.gate_proj.forward(x)?)?;
        let up = self.up_proj.forward(x)?;
        self.down_proj.forward(&gate.multiply(up)?)
    }
}

/// FiLM-style time-conditioning gate: `linear_out(gelu(linear_in(t_cond)))`.
/// `linear_in` (3072->32) is quantized; `linear_out` (32->3072) is NOT — 32
/// doesn't satisfy the group_size=64 quantization predicate, verified against
/// the checkpoint (only `.weight` present for linear_out, no `.scales`).
pub struct AdaptiveNorm {
    linear_in: QuantizedLinear,
    linear_out: mlx_rs::nn::Linear,
}

impl AdaptiveNorm {
    fn load(w: &mut WeightMap, prefix: &str) -> Result<Self> {
        Ok(Self {
            linear_in: w.quantized_linear(&format!("{prefix}.linear_in"))?,
            linear_out: w.linear(&format!("{prefix}.linear_out"))?,
        })
    }

    fn forward(&mut self, t_cond: &Array) -> Result<Array, Exception> {
        let h = nn::gelu(self.linear_in.forward(t_cond)?)?;
        self.linear_out.forward(&h)
    }
}

pub struct DecoderLayer {
    attn_norm: RmsNorm,
    attention: DecoderAttention,
    ada_norm: AdaptiveNorm,
    ffn_norm: RmsNorm,
    mlp: DecoderSwiGlu,
}

impl DecoderLayer {
    fn load(
        w: &mut WeightMap,
        prefix: &str,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        rope_theta: f32,
        norm_eps: f32,
    ) -> Result<Self> {
        Ok(Self {
            attn_norm: w.rms_norm(&format!("{prefix}.attn_norm"), norm_eps)?,
            attention: DecoderAttention::load(
                w,
                &format!("{prefix}.attention"),
                n_heads,
                n_kv_heads,
                head_dim,
                rope_theta,
            )?,
            ada_norm: AdaptiveNorm::load(w, &format!("{prefix}.ada_norm"))?,
            ffn_norm: w.rms_norm(&format!("{prefix}.ffn_norm"), norm_eps)?,
            mlp: DecoderSwiGlu::load(w, &format!("{prefix}.mlp"))?,
        })
    }

    fn forward<C: Cache>(
        &mut self,
        x: &Array,
        t_cond: &Array,
        causal: bool,
        cache: &mut C,
    ) -> Result<Array, Exception> {
        let h = x.add(
            self.attention
                .forward(&self.attn_norm.forward(x)?, causal, cache)?,
        )?;
        let gate = self.ada_norm.forward(t_cond)?.add(Array::from_f32(1.0))?;
        let ffn_in = self.ffn_norm.forward(&h)?.multiply(gate)?;
        h.add(self.mlp.forward(&ffn_in)?)
    }
}

pub struct LanguageModel {
    layers: Vec<DecoderLayer>,
    norm: RmsNorm,
    embed_tokens: QuantizedEmbedding,
}

impl LanguageModel {
    pub fn load(w: &mut WeightMap, config: &VoxtralConfig) -> Result<Self> {
        let layers = (0..config.n_layers)
            .map(|i| {
                DecoderLayer::load(
                    w,
                    &format!("language_model.layers.{i}"),
                    config.n_heads,
                    config.n_kv_heads,
                    config.head_dim,
                    config.rope_theta,
                    config.norm_eps,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            layers,
            norm: w.rms_norm("language_model.norm", config.norm_eps)?,
            embed_tokens: w.quantized_embedding("language_model.embed_tokens")?,
        })
    }

    /// Text-token embedding lookup (dequantized), for building the prefix
    /// token embeddings that get elementwise-summed with audio embeddings.
    pub fn embed(&mut self, ids: &Array) -> Result<Array, Exception> {
        self.embed_tokens.forward(ids)
    }

    /// Runs the transformer stack + final norm + tied LM head, returning
    /// logits. `causal`: `true` for prefill (plain causal mask, matches
    /// Python's `mask="causal"`), `false` for single-step decode (no mask at
    /// all, matches Python's `mask=None` — the cache holds exactly the
    /// causally-valid prior context so none is needed).
    pub fn forward<C: Cache>(
        &mut self,
        x: &Array,
        t_cond: &Array,
        causal: bool,
        caches: &mut [C],
    ) -> Result<Array, Exception> {
        let t_cond = t_cond.as_dtype(x.dtype())?;
        let mut h = x.clone();
        for (layer, cache) in self.layers.iter_mut().zip(caches.iter_mut()) {
            h = layer.forward(&h, &t_cond, causal, cache)?;
        }
        let h = self.norm.forward(&h)?;
        self.embed_tokens.as_linear(&h)
    }

    pub fn new_caches(&self) -> Vec<KvCache> {
        (0..self.layers.len()).map(|_| KvCache::new()).collect()
    }

    /// One `RotatingKvCache` per layer, for streaming sessions — mirrors
    /// `stream.py`'s `cache = [RotatingKVCache(sliding_window) for _ in
    /// range(n_layers)]` (`sliding_window = 8192` there).
    pub fn new_stream_caches(&self, max_size: i32) -> Vec<RotatingKvCache> {
        (0..self.layers.len())
            .map(|_| RotatingKvCache::new(max_size))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::time_embedding::TimeEmbedding;
    use mlx_rs::random::normal;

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

    #[test]
    fn decoder_prefill_then_step_shapes() {
        let snapshot = find_snapshot();
        let config = VoxtralConfig::from_file(snapshot.join("config.json")).unwrap();
        let q = config.quantization.as_ref().unwrap();
        let mut w =
            WeightMap::load(snapshot.join("model.safetensors"), q.group_size, q.bits).unwrap();

        let mut lm = LanguageModel::load(&mut w, &config).unwrap();
        let mut caches = lm.new_caches();

        let time_embed = TimeEmbedding::new(config.dim, 10000.0).unwrap();
        let t_cond = time_embed.forward(6.0).unwrap();
        assert_eq!(t_cond.shape(), &[1, 3072]);

        // Prefill: fake 39-token prefix embeddings (BOS + 38 pad).
        let prefix_len = 39;
        let prefix_embeds = normal::<f32>(&[1, prefix_len, config.dim], None, None, None).unwrap();
        let logits = lm
            .forward(&prefix_embeds, &t_cond, true, &mut caches)
            .unwrap();
        assert_eq!(logits.shape(), &[1, prefix_len, config.vocab_size]);
        assert_eq!(caches[0].offset(), prefix_len);

        // Single-token decode step.
        let step_embed = normal::<f32>(&[1, 1, config.dim], None, None, None).unwrap();
        let logits2 = lm
            .forward(&step_embed, &t_cond, false, &mut caches)
            .unwrap();
        assert_eq!(logits2.shape(), &[1, 1, config.vocab_size]);
        assert_eq!(caches[0].offset(), prefix_len + 1);
    }
}
