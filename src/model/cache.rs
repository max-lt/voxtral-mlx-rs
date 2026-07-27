//! Growing key/value cache for batch (non-streaming) autoregressive decoding.
//!
//! Unlike the Python reference's `RotatingKVCache` (a true ring buffer, see
//! `rotating_cache.rs`, used for streaming sessions), a single batch
//! transcription call never runs long enough to need wrapping or trimming,
//! so this simpler always-growing cache is used for `transcribe_tokens`/the
//! batch CLI. Both implement the `Cache` trait (`rotating_cache.rs`), so
//! `DecoderAttention`/`LanguageModel::forward` work with either.

use mlx_rs::error::Exception;
use mlx_rs::ops::concatenate_axis;
use mlx_rs::Array;

/// Sequence axis in the cached [B, n_kv_heads, seq_len, head_dim] layout.
const SEQ_AXIS: i32 = 2;

#[derive(Debug, Default)]
pub struct KvCache {
    keys: Option<Array>,
    values: Option<Array>,
}

impl KvCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Total tokens cached so far — used as the RoPE position offset for the
    /// next chunk appended.
    pub fn offset(&self) -> i32 {
        match &self.keys {
            Some(k) => k.shape()[SEQ_AXIS as usize],
            None => 0,
        }
    }

    /// Append `keys`/`values` (shape [B, n_kv_heads, new_len, head_dim]) and
    /// return the full accumulated keys/values (shape [.., offset+new_len, ..]).
    pub fn update_and_fetch(
        &mut self,
        keys: Array,
        values: Array,
    ) -> Result<(Array, Array), Exception> {
        let (all_keys, all_values) = match (&self.keys, &self.values) {
            (Some(k), Some(v)) => (
                concatenate_axis(&[k, &keys], SEQ_AXIS)?,
                concatenate_axis(&[v, &values], SEQ_AXIS)?,
            ),
            _ => (keys, values),
        };
        self.keys = Some(all_keys.clone());
        self.values = Some(all_values.clone());
        Ok((all_keys, all_values))
    }
}
