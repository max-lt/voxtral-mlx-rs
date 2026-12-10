//! Safetensors loading for the pre-converted `mlx-community/Voxtral-Mini-4B-Realtime-6bit`
//! checkpoint.
//!
//! `Array::load_safetensors` returns a flat `HashMap<String, Array>` keyed by
//! the exact tensor names stored in the file (no module-tree name matching),
//! so layers are assembled by hand from that map rather than via
//! `Module::load_safetensors` — this sidesteps a real naming mismatch: MLX's
//! Python `nn.QuantizedLinear` saves its packed weight under the flat key
//! `<prefix>.weight` (sibling to `.scales`/`.biases`), while mlx-rs's
//! `QuantizedLinear` struct wraps it in a nested `inner: Linear` field, which
//! the derive-based tree loader would look for at `<prefix>.inner.weight`.
//!
//! Naming convention observed in the checkpoint (verified against the actual
//! `model.safetensors` header, not just weights.py's description):
//! - Quantized layer: `<prefix>.weight` (U32, packed), `<prefix>.scales` (BF16),
//!   `<prefix>.biases` (BF16, per-group dequant biases).
//! - A layer's own affine bias (when present) is the separate key `<prefix>.bias`
//!   (singular) — e.g. present for encoder `q_proj`/`v_proj`/`o_proj`/`mlp.down_proj`,
//!   absent for encoder `k_proj`/`mlp.{gate,up}_proj` and for ALL decoder
//!   projections (decoder `use_biases: false`).
//! - Small layers not divisible by `group_size` (e.g. `ada_norm.linear_out`,
//!   in_features=32) are stored unquantized: just `<prefix>.weight` in BF16.

use anyhow::{bail, Context, Result};
use mlx_rs::module::Param;
use mlx_rs::nn::{Embedding, Linear, QuantizedEmbedding, QuantizedLinear, RmsNorm};
use mlx_rs::{Array, Dtype};
use std::collections::HashMap;
use std::path::Path;

pub struct WeightMap {
    tensors: HashMap<String, Array>,
    pub group_size: i32,
    pub bits: i32,
}

impl WeightMap {
    pub fn load<P: AsRef<Path>>(path: P, group_size: i32, bits: i32) -> Result<Self> {
        let mut tensors = Array::load_safetensors(path.as_ref())
            .with_context(|| format!("failed to load safetensors from {:?}", path.as_ref()))?;
        // Activations take the dtype of these tensors, and bf16 rounds them
        // to 8 significand bits.
        for tensor in tensors.values_mut() {
            if tensor.dtype() == Dtype::Bfloat16 {
                *tensor = tensor.as_dtype(Dtype::Float16)?;
            }
        }
        Ok(Self {
            tensors,
            group_size,
            bits,
        })
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    fn take(&mut self, key: &str) -> Result<Array> {
        self.tensors
            .remove(key)
            .with_context(|| format!("missing tensor: {key}"))
    }

    fn try_take(&mut self, key: &str) -> Option<Array> {
        self.tensors.remove(key)
    }

    pub fn has(&self, key: &str) -> bool {
        self.tensors.contains_key(key)
    }

    /// Load `<prefix>.{weight,scales,biases}` (+ optional `<prefix>.bias`) as a
    /// [`QuantizedLinear`].
    pub fn quantized_linear(&mut self, prefix: &str) -> Result<QuantizedLinear> {
        let weight = self.take(&format!("{prefix}.weight"))?;
        let scales = self.take(&format!("{prefix}.scales"))?;
        let biases = self.take(&format!("{prefix}.biases"))?;
        let bias = self.try_take(&format!("{prefix}.bias"));

        Ok(QuantizedLinear {
            group_size: self.group_size,
            bits: self.bits,
            scales: Param::new(scales),
            biases: Param::new(biases),
            inner: Linear {
                weight: Param::new(weight),
                bias: Param::new(bias),
            },
        })
    }

    /// Load a plain (unquantized) `<prefix>.weight` (+ optional `<prefix>.bias`)
    /// as a [`Linear`]. Used for layers too small to satisfy the quantization
    /// group-size predicate (e.g. `ada_norm.linear_out`, in_features=32).
    pub fn linear(&mut self, prefix: &str) -> Result<Linear> {
        let weight = self.take(&format!("{prefix}.weight"))?;
        let bias = self.try_take(&format!("{prefix}.bias"));
        Ok(Linear {
            weight: Param::new(weight),
            bias: Param::new(bias),
        })
    }

    /// Load either a quantized or plain linear depending on which keys are
    /// present, since some prefixes (e.g. `ada_norm.linear_in` vs
    /// `ada_norm.linear_out`) differ per-instance based on the quantization
    /// group-size predicate, not by a fixed architectural rule.
    pub fn linear_auto(&mut self, prefix: &str) -> Result<LinearLike> {
        if self.has(&format!("{prefix}.scales")) {
            Ok(LinearLike::Quantized(self.quantized_linear(prefix)?))
        } else {
            Ok(LinearLike::Plain(self.linear(prefix)?))
        }
    }

    pub fn rms_norm(&mut self, prefix: &str, eps: f32) -> Result<RmsNorm> {
        let weight = self.take(&format!("{prefix}.weight"))?;
        Ok(RmsNorm {
            weight: Param::new(weight),
            eps,
        })
    }

    pub fn quantized_embedding(&mut self, prefix: &str) -> Result<QuantizedEmbedding> {
        let weight = self.take(&format!("{prefix}.weight"))?;
        let scales = self.take(&format!("{prefix}.scales"))?;
        let biases = self.take(&format!("{prefix}.biases"))?;
        Ok(QuantizedEmbedding {
            group_size: self.group_size,
            bits: self.bits,
            scales: Param::new(scales),
            biases: Param::new(biases),
            inner: Embedding {
                weight: Param::new(weight),
            },
        })
    }

    pub fn array(&mut self, key: &str) -> Result<Array> {
        self.take(key)
    }

    /// Call once all expected tensors have been consumed via the accessors
    /// above; errors listing anything left over (a sign the port is missing
    /// a layer / has a naming mismatch with the checkpoint).
    pub fn expect_empty(&self) -> Result<()> {
        if !self.tensors.is_empty() {
            let mut leftover: Vec<&String> = self.tensors.keys().collect();
            leftover.sort();
            bail!(
                "{} unconsumed tensors after loading, e.g.: {:?}",
                leftover.len(),
                &leftover[..leftover.len().min(10)]
            );
        }
        Ok(())
    }
}

#[derive(Debug)]
pub enum LinearLike {
    Quantized(QuantizedLinear),
    Plain(Linear),
}

impl LinearLike {
    /// Not a `Module` trait impl (that would require `ModuleParameters`,
    /// which doesn't derive cleanly for a hand-rolled enum) — just a plain
    /// forward method, called directly wherever a "linear that may or may
    /// not be quantized" is needed (e.g. `AdaptiveNorm.linear_in`/`linear_out`).
    pub fn forward(&mut self, x: &Array) -> Result<Array, mlx_rs::error::Exception> {
        use mlx_rs::module::Module;
        match self {
            LinearLike::Quantized(l) => l.forward(x),
            LinearLike::Plain(l) => l.forward(x),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checkpoint_dir() -> std::path::PathBuf {
        let home = std::env::var("HOME").expect("HOME not set");
        std::path::PathBuf::from(home).join(
            ".cache/huggingface/hub/models--mlx-community--Voxtral-Mini-4B-Realtime-6bit/snapshots",
        )
    }

    fn find_snapshot() -> std::path::PathBuf {
        let dir = checkpoint_dir();
        let entry = std::fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("read_dir {:?}: {e}", dir))
            .next()
            .expect("no snapshot found")
            .unwrap();
        entry.path()
    }

    #[test]
    fn load_real_checkpoint_and_assemble_known_layers() {
        let snapshot = find_snapshot();
        let config_path = snapshot.join("config.json");
        let weights_path = snapshot.join("model.safetensors");

        let config = crate::model::config::VoxtralConfig::from_file(&config_path)
            .expect("parse config.json");
        let q = config.quantization.as_ref().expect("quantization config");
        assert_eq!(q.bits, 6);
        assert_eq!(q.group_size, 64);
        assert_eq!(config.dim, 3072);
        assert_eq!(config.n_layers, 26);

        let mut w = WeightMap::load(&weights_path, q.group_size, q.bits).expect("load safetensors");
        let total = w.len();
        println!("loaded {total} tensors");
        assert!(total > 1500, "expected ~1581 tensors, got {total}");

        // Decoder layer 0: all projections quantized, no real bias anywhere
        // (decoder use_biases=false).
        let _q_proj = w
            .quantized_linear("language_model.layers.0.attention.q_proj")
            .unwrap();
        let _k_proj = w
            .quantized_linear("language_model.layers.0.attention.k_proj")
            .unwrap();
        let _attn_norm = w
            .rms_norm("language_model.layers.0.attn_norm", 1e-5)
            .unwrap();

        // AdaptiveNorm: linear_in (3072->32) is quantized, linear_out (32->3072)
        // is NOT (32 % 64 != 0, fails the quantization group-size predicate).
        match w
            .linear_auto("language_model.layers.0.ada_norm.linear_in")
            .unwrap()
        {
            LinearLike::Quantized(_) => {}
            LinearLike::Plain(_) => panic!("expected ada_norm.linear_in to be quantized"),
        }
        match w
            .linear_auto("language_model.layers.0.ada_norm.linear_out")
            .unwrap()
        {
            LinearLike::Plain(_) => {}
            LinearLike::Quantized(_) => panic!("expected ada_norm.linear_out to be unquantized"),
        }

        // Tied, quantized embedding / LM head.
        let _embed = w
            .quantized_embedding("language_model.embed_tokens")
            .unwrap();

        // Encoder layer 0: q/v/o have a real bias, k does not (asymmetric
        // per-projection bias pattern — check presence BEFORE consuming).
        assert!(w.has("encoder.layers.0.attention.q_proj.bias"));
        assert!(w.has("encoder.layers.0.attention.v_proj.bias"));
        assert!(w.has("encoder.layers.0.attention.o_proj.bias"));
        assert!(!w.has("encoder.layers.0.attention.k_proj.bias"));
        let _eq = w
            .quantized_linear("encoder.layers.0.attention.q_proj")
            .unwrap();
        let _ek = w
            .quantized_linear("encoder.layers.0.attention.k_proj")
            .unwrap();
        assert!(_eq.inner.bias.value.is_some());
        assert!(_ek.inner.bias.value.is_none());
    }
}
