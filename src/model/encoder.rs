//! Audio encoder half of Voxtral Realtime. Ported from `voxmlx/encoder.py`.
//! No mlx-rs example exists for this half (Conv1d causal front-end + plain
//! full-causal transformer) — written from scratch against the Python
//! reference and cross-checked against the checkpoint's tensor shapes.
//!
//! Batch-only: always uses `offset=0` / mask="causal" (matches
//! `CausalWhisperEncoder.__call__`, the non-streaming full-utterance path —
//! `forward_conv_step`/incremental state is streaming-only and out of scope,
//! see plan).
//!
//! Each position reads itself and the `sliding_window - 1` positions before
//! it (750 frames, 15 s), as Mistral's vLLM encoder does. `voxmlx` passes a
//! plain causal mask; with that, the text stops after about 23 s of audio.
//!
//! Per-projection bias pattern (verified against checkpoint, opposite of the
//! decoder's all-no-bias): attention q/v/o have a real bias, k does not;
//! MLP gate/up have no bias, down does.

use anyhow::Result;
use mlx_rs::error::Exception;
use mlx_rs::fast::{scaled_dot_product_attention, ScaledDotProductAttentionMask};
use mlx_rs::module::Module;
use mlx_rs::nn::{self, QuantizedLinear, RmsNorm};
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::ops::{concatenate, pad};
use mlx_rs::Array;

use super::activation::gelu;
use super::config::VoxtralConfig;
use super::rotating_cache::{Cache, RotatingKvCache};
use super::weights::WeightMap;

pub struct CausalConv1d {
    weight: Array,
    bias: Array,
    stride: i32,
    padding_total: i32,
}

impl CausalConv1d {
    fn load(w: &mut WeightMap, prefix: &str, kernel_size: i32, stride: i32) -> Result<Self> {
        Ok(Self {
            weight: w.array(&format!("{prefix}.weight"))?,
            bias: w.array(&format!("{prefix}.bias"))?,
            stride,
            padding_total: kernel_size - stride,
        })
    }

    /// `x`: `[batch, time, channels]` (NHC layout, matching MLX's conv1d).
    fn forward(&self, x: &Array) -> Result<Array, Exception> {
        let x = if self.padding_total > 0 {
            pad(x, &[(0, 0), (self.padding_total, 0), (0, 0)], None, None)?
        } else {
            x.clone()
        };
        let out = mlx_rs::ops::conv1d(&x, &self.weight, self.stride, 0, 1, 1)?;
        out.add(&self.bias)
    }

    /// Streaming/incremental counterpart to `forward`. Ported from
    /// `voxmlx/encoder.py::CausalWhisperEncoder.forward_conv_step`.
    ///
    /// `x`: the new chunk only (`[1, new_len, channels]`). `tail`: the last
    /// `padding_total` frames of *this layer's input* from the previous
    /// call, or `None` on the first call. Returns `(output, new_tail)`
    /// where `new_tail` is always the last `padding_total` frames of `x`
    /// (the input just fed to *this* call) — easy to mix up, since for
    /// conv2 that means "the last frame of conv1's freshly-computed output
    /// for this call", not anything carried over from before.
    fn forward_step(&self, x: &Array, tail: Option<&Array>) -> Result<(Array, Array), Exception> {
        let padded = match tail {
            Some(t) => concatenate(&[t, x], 1)?,
            None => pad(x, &[(0, 0), (self.padding_total, 0), (0, 0)], None, None)?,
        };

        let new_tail = if self.padding_total > 0 {
            let l = x.shape()[1];
            let start = (l - self.padding_total).max(0);
            x.index((.., start.., ..))
        } else {
            x.clone()
        };

        let out = mlx_rs::ops::conv1d(&padded, &self.weight, self.stride, 0, 1, 1)?;
        Ok((out.add(&self.bias)?, new_tail))
    }
}

struct EncoderAttention {
    n_heads: i32,
    head_dim: i32,
    scale: f32,
    rope: nn::Rope,
    q_proj: QuantizedLinear,
    k_proj: QuantizedLinear,
    v_proj: QuantizedLinear,
    o_proj: QuantizedLinear,
}

impl EncoderAttention {
    fn load(
        w: &mut WeightMap,
        prefix: &str,
        n_heads: i32,
        head_dim: i32,
        rope_theta: f32,
    ) -> Result<Self> {
        Ok(Self {
            n_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            rope: nn::Rope {
                dimensions: head_dim,
                traditional: true,
                base: rope_theta,
                scale: 1.0,
            },
            q_proj: w.quantized_linear(&format!("{prefix}.q_proj"))?,
            k_proj: w.quantized_linear(&format!("{prefix}.k_proj"))?,
            v_proj: w.quantized_linear(&format!("{prefix}.v_proj"))?,
            o_proj: w.quantized_linear(&format!("{prefix}.o_proj"))?,
        })
    }

    /// No cache, no GQA: offset is always 0, kv heads == q heads.
    fn forward(&mut self, x: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        let shape = x.shape();
        let (b, l) = (shape[0], shape[1]);

        let q = self
            .q_proj
            .forward(x)?
            .reshape(&[b, l, self.n_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape(&[b, l, self.n_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape(&[b, l, self.n_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let q = self.rope.forward(&q)?;
        let k = self.rope.forward(&k)?;

        let mask = mask.map_or(ScaledDotProductAttentionMask::Causal, Into::into);
        let out = scaled_dot_product_attention(&q, &k, &v, self.scale, mask, None)?;
        let out = out.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, l, -1])?;
        self.o_proj.forward(&out)
    }

    /// Streaming/incremental counterpart to `forward`: `x` is only the NEW
    /// chunk of positions (`L`), while `cache` may already hold prior
    /// context (`offset`), so keys/values after the update number
    /// `S = offset + L` — i.e. `L != S` in general, unlike every batch-mode
    /// call (`forward`, above), where `L == S` always since there's no
    /// cache. `mask="causal"` in this case must be interpreted as
    /// "causal-aligned-to-the-end": query `i` (0-indexed within this new
    /// chunk) may attend to key `j` iff `j <= offset + i`. This is verified
    /// (not assumed) against a single-shot batch call in
    /// `tests::streaming_attention_matches_batch_causal_mask`.
    fn forward_step<C: Cache>(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: &mut C,
    ) -> Result<Array, Exception> {
        let shape = x.shape();
        let (b, l) = (shape[0], shape[1]);

        let q = self
            .q_proj
            .forward(x)?
            .reshape(&[b, l, self.n_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape(&[b, l, self.n_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape(&[b, l, self.n_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let offset = cache.offset();
        let q = self.rope.forward((&q, offset))?;
        let k = self.rope.forward((&k, offset))?;

        let (k, v) = cache.update_and_fetch(k, v)?;

        let mask = mask.map_or(ScaledDotProductAttentionMask::Causal, Into::into);
        let out = scaled_dot_product_attention(&q, &k, &v, self.scale, mask, None)?;
        let out = out.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, l, -1])?;
        self.o_proj.forward(&out)
    }
}

struct EncoderSwiGlu {
    gate_proj: QuantizedLinear,
    up_proj: QuantizedLinear,
    down_proj: QuantizedLinear,
}

impl EncoderSwiGlu {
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

struct EncoderLayer {
    attn_norm: RmsNorm,
    attention: EncoderAttention,
    ffn_norm: RmsNorm,
    mlp: EncoderSwiGlu,
}

impl EncoderLayer {
    fn load(
        w: &mut WeightMap,
        prefix: &str,
        n_heads: i32,
        head_dim: i32,
        rope_theta: f32,
        norm_eps: f32,
    ) -> Result<Self> {
        Ok(Self {
            attn_norm: w.rms_norm(&format!("{prefix}.attn_norm"), norm_eps)?,
            attention: EncoderAttention::load(
                w,
                &format!("{prefix}.attention"),
                n_heads,
                head_dim,
                rope_theta,
            )?,
            ffn_norm: w.rms_norm(&format!("{prefix}.ffn_norm"), norm_eps)?,
            mlp: EncoderSwiGlu::load(w, &format!("{prefix}.mlp"))?,
        })
    }

    fn forward(&mut self, x: &Array, mask: Option<&Array>) -> Result<Array, Exception> {
        let x = x.add(self.attention.forward(&self.attn_norm.forward(x)?, mask)?)?;
        x.add(self.mlp.forward(&self.ffn_norm.forward(&x)?)?)
    }

    fn forward_step<C: Cache>(
        &mut self,
        x: &Array,
        mask: Option<&Array>,
        cache: &mut C,
    ) -> Result<Array, Exception> {
        let x = x.add(
            self.attention
                .forward_step(&self.attn_norm.forward(x)?, mask, cache)?,
        )?;
        x.add(self.mlp.forward(&self.ffn_norm.forward(&x)?)?)
    }
}

/// True where each of the last `l` of `s` positions may read a key: itself
/// and the `window - 1` keys before it.
fn window_mask(l: i32, s: i32, window: i32) -> Array {
    let mut allowed = Vec::with_capacity(l as usize * s as usize);
    for query in s - l..s {
        for key in 0..s {
            allowed.push(key <= query && key > query - window);
        }
    }
    Array::from_slice(&allowed, &[l, s])
}

pub struct CausalWhisperEncoder {
    conv1: CausalConv1d,
    conv2: CausalConv1d,
    layers: Vec<EncoderLayer>,
    norm: RmsNorm,
    window: i32,
}

impl CausalWhisperEncoder {
    pub fn load(w: &mut WeightMap, config: &VoxtralConfig) -> Result<Self> {
        let enc = &config.multimodal.whisper_model_args.encoder_args;
        let conv1 = CausalConv1d::load(w, "encoder.conv1", 3, 1)?;
        let conv2 = CausalConv1d::load(w, "encoder.conv2", 3, 2)?;
        let layers = (0..enc.n_layers)
            .map(|i| {
                EncoderLayer::load(
                    w,
                    &format!("encoder.layers.{i}"),
                    enc.n_heads,
                    enc.head_dim,
                    enc.rope_theta,
                    enc.norm_eps,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let norm = w.rms_norm("encoder.norm", enc.norm_eps)?;
        Ok(Self {
            conv1,
            conv2,
            layers,
            norm,
            window: enc.sliding_window,
        })
    }

    /// `mel`: `[n_mels, T]`. Returns `[1, T/2, dim]`.
    pub fn forward(&mut self, mel: &Array) -> Result<Array, Exception> {
        let dtype = self.conv1.weight.dtype();
        let mel_shape = mel.shape();
        let (n_mels, t) = (mel_shape[0], mel_shape[1]);
        let x = mel.transpose()?.reshape(&[1, t, n_mels])?.as_dtype(dtype)?;
        let x = gelu(&self.conv1.forward(&x)?)?;
        let mut x = gelu(&self.conv2.forward(&x)?)?;

        let l = x.shape()[1];
        let mask = (l > self.window).then(|| window_mask(l, l, self.window));
        for layer in &mut self.layers {
            x = layer.forward(&x, mask.as_ref())?;
        }
        self.norm.forward(&x)
    }

    /// One cache per layer, bounded to the attention window.
    pub fn new_stream_caches(&self) -> Vec<RotatingKvCache> {
        (0..self.layers.len())
            .map(|_| RotatingKvCache::new(self.window))
            .collect()
    }

    /// Incremental counterpart to `forward`: `mel_chunk` is `[n_mels, T]` for
    /// just the new chunk. `conv1_tail`/`conv2_tail` are each layer's saved
    /// trailing input frames from the previous call (`None` on the first
    /// call, matching `CausalConv1d::forward_step`'s zero-pad-on-`None`
    /// behavior). Returns `(transformer_output, new_conv1_tail,
    /// new_conv2_tail)`; `transformer_output` is `[1, T/2, dim]` for this
    /// chunk only (no history — that's carried by `cache`).
    pub fn forward_step(
        &mut self,
        mel_chunk: &Array,
        conv1_tail: Option<&Array>,
        conv2_tail: Option<&Array>,
        cache: &mut [RotatingKvCache],
    ) -> Result<(Array, Array, Array), Exception> {
        let dtype = self.conv1.weight.dtype();
        let mel_shape = mel_chunk.shape();
        let (n_mels, t) = (mel_shape[0], mel_shape[1]);
        let x = mel_chunk
            .transpose()?
            .reshape(&[1, t, n_mels])?
            .as_dtype(dtype)?;

        let (conv1_out, new_conv1_tail) = self.conv1.forward_step(&x, conv1_tail)?;
        let x = gelu(&conv1_out)?;
        let (conv2_out, new_conv2_tail) = self.conv2.forward_step(&x, conv2_tail)?;
        let mut x = gelu(&conv2_out)?;

        // The cache keeps `window - 1` old keys, so every new position after
        // the first reads too many of them without a mask.
        let l = x.shape()[1];
        let s = cache[0].offset().min(self.window - 1) + l;
        let mask = (s > self.window).then(|| window_mask(l, s, self.window));
        for (layer, layer_cache) in self.layers.iter_mut().zip(cache.iter_mut()) {
            x = layer.forward_step(&x, mask.as_ref(), layer_cache)?;
        }
        let x = self.norm.forward(&x)?;
        Ok((x, new_conv1_tail, new_conv2_tail))
    }
}

#[cfg(test)]
mod tests {
    use super::super::rotating_cache::RotatingKvCache;
    use super::*;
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
    fn encoder_forward_shape() {
        let snapshot = find_snapshot();
        let config = VoxtralConfig::from_file(snapshot.join("config.json")).unwrap();
        let q = config.quantization.as_ref().unwrap();
        let mut w =
            WeightMap::load(snapshot.join("model.safetensors"), q.group_size, q.bits).unwrap();

        let mut enc = CausalWhisperEncoder::load(&mut w, &config).unwrap();

        // 100 mel frames (even, matches conv2 stride=2 requirement), 128 mel bins.
        let n_mels = config
            .multimodal
            .whisper_model_args
            .encoder_args
            .audio_encoding_args
            .num_mel_bins as i32;
        let t = 100;
        let mel = normal::<f32>(&[n_mels, t], None, None, None).unwrap();

        let out = enc.forward(&mel).unwrap();
        // conv1: stride=1 -> T frames. conv2: stride=2 -> T/2 frames.
        assert_eq!(
            out.shape(),
            &[
                1,
                t / 2,
                config.multimodal.whisper_model_args.encoder_args.dim
            ]
        );
    }

    /// Highest-priority verification from the plan: incremental attention
    /// calls have `L` (new queries) `!= S` (`offset + L` total keys/values)
    /// — untested territory, since every batch-mode causal call up to now
    /// has `L == S`. Confirms `ScaledDotProductAttentionMask::Causal`
    /// aligns the causal diagonal to the *end* (query `i` may attend to key
    /// `j` iff `j <= offset + i`), matching Python's `mask="causal"`
    /// semantics, before building the rest of the streaming encoder on top
    /// of this assumption.
    #[test]
    fn streaming_attention_matches_batch_causal_mask() {
        let snapshot = find_snapshot();
        let config = VoxtralConfig::from_file(snapshot.join("config.json")).unwrap();
        let q = config.quantization.as_ref().unwrap();
        let mut w =
            WeightMap::load(snapshot.join("model.safetensors"), q.group_size, q.bits).unwrap();
        let mut enc = CausalWhisperEncoder::load(&mut w, &config).unwrap();

        let dim = config.multimodal.whisper_model_args.encoder_args.dim;
        let (l1, l2) = (5, 3);
        let x1 = normal::<f32>(&[1, l1, dim], None, None, None).unwrap();
        let x2 = normal::<f32>(&[1, l2, dim], None, None, None).unwrap();

        // Batch reference: single shot over the concatenation (L == S, the
        // already-validated path).
        let x_full = concatenate(&[&x1, &x2], 1).unwrap();
        let batch_out = enc.layers[0].attention.forward(&x_full, None).unwrap();
        let batch_tail = batch_out.index((.., l1.., ..));

        // Streaming: two incremental calls sharing one cache (L1 != S1,
        // then critically L2=3 != S2=8 on the second call).
        let mut cache = RotatingKvCache::new(100_000);
        let _ = enc.layers[0]
            .attention
            .forward_step(&x1, None, &mut cache)
            .unwrap();
        let step2_out = enc.layers[0]
            .attention
            .forward_step(&x2, None, &mut cache)
            .unwrap();

        let batch_flat = batch_tail.as_dtype(mlx_rs::Dtype::Float32).unwrap();
        let batch_data = batch_flat.as_slice::<f32>();
        let step_flat = step2_out.as_dtype(mlx_rs::Dtype::Float32).unwrap();
        let step_data = step_flat.as_slice::<f32>();

        assert_eq!(batch_data.len(), step_data.len());
        let max_diff = batch_data
            .iter()
            .zip(step_data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("max_diff between batch and streaming causal attention: {max_diff}");
        assert!(
            max_diff < 1e-3,
            "streaming causal mask diverges from batch reference: max_diff={max_diff}"
        );
    }

    /// End-to-end streaming vs batch for the full encoder (conv1+conv2+all
    /// transformer layers+final norm), not just isolated attention. Chunk
    /// sizes (24, 16) are both multiples of 8 (= SAMPLES_PER_TOKEN/hop_length,
    /// i.e. token-aligned) so conv2's stride-2 downsample divides evenly at
    /// the chunk boundary — arbitrary (non-token-aligned) splits legitimately
    /// produce a different frame count per call than a single-shot batch call
    /// would (frames get delayed to a later call, not lost), which is exactly
    /// what `ds_buf` at the `StreamSession` level exists to absorb; that's
    /// out of scope for this encoder-internal test.
    ///
    /// Compared by relative L2 error, not exact/absolute equality: isolated
    /// per-op checks (conv tail-carrying, single-layer attention on
    /// synthetic data) are bit-exact, but chaining 26 real quantized-weight
    /// layers on real conv-derived data measurably diverges (~0.3-1%) from
    /// scaled_dot_product_attention dispatching a different Metal kernel
    /// variant for the streaming shapes (L != S, varying per call) than for
    /// the batch shape (L == S) — confirmed by isolating the divergence to
    /// immediately after the first layer's attention call (not a gradual
    /// 26-layer accumulation), while repeating the *same* batch call twice
    /// is bit-deterministic. This is the same class of shape-dependent
    /// floating-point non-associativity as any GPU matmul/reduction. The real
    /// correctness gate is decoded-token equivalence end-to-end (see
    /// `session.rs` streaming vs batch test), which is robust to noise at
    /// this level.
    #[test]
    fn streaming_forward_step_matches_batch_forward() {
        let snapshot = find_snapshot();
        let config = VoxtralConfig::from_file(snapshot.join("config.json")).unwrap();
        let q = config.quantization.as_ref().unwrap();
        let mut w =
            WeightMap::load(snapshot.join("model.safetensors"), q.group_size, q.bits).unwrap();
        let mut enc = CausalWhisperEncoder::load(&mut w, &config).unwrap();

        let n_mels = config
            .multimodal
            .whisper_model_args
            .encoder_args
            .audio_encoding_args
            .num_mel_bins as i32;
        let (t1, t2) = (24, 16);
        let mel = normal::<f32>(&[n_mels, t1 + t2], None, None, None).unwrap();
        let mel1 = mel.index((.., ..t1));
        let mel2 = mel.index((.., t1..));

        let batch_out = enc.forward(&mel).unwrap();

        let mut cache = enc.new_stream_caches();
        let (step1_out, conv1_tail, conv2_tail) =
            enc.forward_step(&mel1, None, None, &mut cache).unwrap();
        let (step2_out, _, _) = enc
            .forward_step(&mel2, Some(&conv1_tail), Some(&conv2_tail), &mut cache)
            .unwrap();
        let streaming_out = concatenate(&[&step1_out, &step2_out], 1).unwrap();

        let rel_l2_error = relative_l2_error(&batch_out, &streaming_out);
        println!(
            "relative L2 error between batch and streaming full-encoder forward: {rel_l2_error}"
        );
        assert!(
            rel_l2_error < 0.02,
            "streaming encoder diverges from batch reference: relative_l2_error={rel_l2_error}"
        );
    }

    fn relative_l2_error(reference: &Array, other: &Array) -> f64 {
        assert_eq!(reference.shape(), other.shape());
        let a = reference.as_dtype(mlx_rs::Dtype::Float32).unwrap();
        let b = other.as_dtype(mlx_rs::Dtype::Float32).unwrap();

        let mut sq_err = 0.0f64;
        let mut sq_norm = 0.0f64;
        for (a, b) in a.as_slice::<f32>().iter().zip(b.as_slice::<f32>()) {
            sq_err += ((a - b) as f64).powi(2);
            sq_norm += (*a as f64).powi(2);
        }
        (sq_err / sq_norm).sqrt()
    }

    /// A window shorter than the input, so the batch mask and the trimmed
    /// streaming cache both apply. The second chunk is longer than the window.
    #[test]
    fn streaming_window_matches_batch_window() {
        let snapshot = find_snapshot();
        let config = VoxtralConfig::from_file(snapshot.join("config.json")).unwrap();
        let q = config.quantization.as_ref().unwrap();
        let mut w =
            WeightMap::load(snapshot.join("model.safetensors"), q.group_size, q.bits).unwrap();
        let mut enc = CausalWhisperEncoder::load(&mut w, &config).unwrap();
        enc.window = 8;

        let n_mels = config
            .multimodal
            .whisper_model_args
            .encoder_args
            .audio_encoding_args
            .num_mel_bins as i32;
        let chunks = [8, 24, 16, 8];
        let mel = normal::<f32>(&[n_mels, chunks.iter().sum()], None, None, None).unwrap();

        let batch_out = enc.forward(&mel).unwrap();

        let mut cache = enc.new_stream_caches();
        let mut tails: Option<(Array, Array)> = None;
        let mut outputs = Vec::new();
        let mut start = 0;
        for len in chunks {
            let chunk = mel.index((.., start..start + len));
            let (conv1_tail, conv2_tail) = tails.as_ref().map(|(a, b)| (a, b)).unzip();
            let (out, conv1_tail, conv2_tail) = enc
                .forward_step(&chunk, conv1_tail, conv2_tail, &mut cache)
                .unwrap();
            outputs.push(out);
            tails = Some((conv1_tail, conv2_tail));
            start += len;
        }
        let streaming_out = concatenate(&outputs.iter().collect::<Vec<_>>(), 1).unwrap();

        let rel_l2_error = relative_l2_error(&batch_out, &streaming_out);
        println!("relative L2 error between batch and streaming windowed encoder: {rel_l2_error}");
        assert!(
            rel_l2_error < 0.02,
            "windowed streaming encoder diverges from batch: relative_l2_error={rel_l2_error}"
        );
    }
}
