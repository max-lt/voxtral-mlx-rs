//! Cache abstraction shared between batch (`KvCache`) and streaming
//! (`RotatingKvCache`) decoding, plus the streaming ring-buffer cache itself.
//! Ported from `voxmlx/cache.py::RotatingKVCache`.

use mlx_rs::error::Exception;
use mlx_rs::ops::{concatenate_axis, indexing::IndexMutOp, indexing::IndexOp};
use mlx_rs::Array;

use super::cache::KvCache;

/// Sequence axis in the cached `[B, n_kv_heads, seq_len, head_dim]` layout.
const SEQ_AXIS: i32 = 2;

/// Common interface `DecoderAttention`/`EncoderAttention` need from a cache,
/// implemented by both the batch (`KvCache`, growing-concat, never wraps)
/// and streaming (`RotatingKvCache`, true ring buffer) variants — mirrors
/// Python's `DecoderAttention`/`EncoderAttention` being agnostic to which
/// cache shape (`RotatingKVCache` is used everywhere in the reference, even
/// for the "batch" path — this crate's `KvCache` is a deliberate
/// simplification since batch mode never needs to wrap or trim).
pub trait Cache {
    /// Total tokens cached so far — the RoPE position offset for the next
    /// chunk appended (read *before* `update_and_fetch`).
    fn offset(&self) -> i32;

    /// Append `keys`/`values` (`[B, n_kv_heads, new_len, head_dim]`) and
    /// return the keys/values to attend over for this call.
    fn update_and_fetch(&mut self, keys: Array, values: Array)
        -> Result<(Array, Array), Exception>;
}

impl Cache for KvCache {
    fn offset(&self) -> i32 {
        KvCache::offset(self)
    }

    fn update_and_fetch(
        &mut self,
        keys: Array,
        values: Array,
    ) -> Result<(Array, Array), Exception> {
        KvCache::update_and_fetch(self, keys, values)
    }
}

/// Drop the first `trim_size` entries along the sequence axis (clamped to
/// `0` — a negative/zero trim is a no-op, matching the reference's `_trim`
/// being called even when nothing actually needs trimming yet), optionally
/// appending `extra` afterwards.
fn trim(trim_size: i32, v: &Array, extra: Option<&Array>) -> Result<Array, Exception> {
    let trimmed = if trim_size > 0 {
        v.index((.., .., trim_size.., ..))
    } else {
        v.clone()
    };
    match extra {
        Some(e) => concatenate_axis(&[&trimmed, e], SEQ_AXIS),
        None => Ok(trimmed),
    }
}

/// True ring-buffer KV cache for streaming sessions. Ported from
/// `voxmlx/cache.py::RotatingKVCache`.
///
/// Two dispatch paths depending on new-token count (`update_and_fetch`
/// checks `keys.shape[2] == 1`):
/// - Multi-token (`_update_concat`-equivalent): bare init on the first call,
///   otherwise grow-then-trim. `trim_size = idx - max_size + 1` (note the
///   `+1` — a real quirk of the reference, not a bug to "fix").
/// - Single-token (`_update_in_place`-equivalent): grows the physical buffer
///   in `step`-sized chunks up to `max_size`, then wraps via modulo index
///   with **no data movement**. Once wrapped, callers get back the whole
///   physical buffer (not a logical/temporal-order slice) — this is safe
///   here because single-token decode always uses `mask=None`, which is
///   permutation-invariant over the K/V axis (RoPE already baked absolute
///   position into K at write time).
///
/// `_temporal_order` (un-rotating a wrapped buffer before a concat-append)
/// is intentionally NOT implemented: in this codebase's actual usage the
/// encoder cache (`max_size=100_000`) is only ever driven via the concat
/// path (chunks are always whole multiples of 4 conv2 frames) and never
/// wraps for any realistic session length, while the decoder cache
/// (`max_size=8192`) only concat-appends once (the initial prefill, on a
/// fresh cache) and is reset wholesale on EOS — so a multi-token append
/// never lands on an already-wrapped single-token cache. Preserve that
/// invariant if this cache is reused elsewhere.
#[derive(Debug)]
pub struct RotatingKvCache {
    max_size: i32,
    step: i32,
    keys: Option<Array>,
    values: Option<Array>,
    offset: i32,
    idx: i32,
}

impl RotatingKvCache {
    pub fn new(max_size: i32) -> Self {
        Self {
            max_size,
            step: 256,
            keys: None,
            values: None,
            offset: 0,
            idx: 0,
        }
    }

    fn update_concat(&mut self, keys: Array, values: Array) -> Result<(Array, Array), Exception> {
        let new_len = keys.shape()[SEQ_AXIS as usize];
        match (&self.keys, &self.values) {
            (Some(k), Some(v)) => {
                // No _temporal_order call: see struct docs — never reached
                // with a wrapped single-token buffer in this codebase.
                self.idx = k.shape()[SEQ_AXIS as usize];
                let trim_size = self.idx - self.max_size + 1;
                let all_k = trim(trim_size, k, Some(&keys))?;
                let all_v = trim(trim_size, v, Some(&values))?;
                self.idx = all_k.shape()[SEQ_AXIS as usize];
                self.keys = Some(all_k);
                self.values = Some(all_v);
            }
            _ => {
                self.idx = new_len;
                self.keys = Some(keys);
                self.values = Some(values);
            }
        }
        self.offset += new_len;
        Ok((self.keys.clone().unwrap(), self.values.clone().unwrap()))
    }

    fn update_in_place(&mut self, keys: Array, values: Array) -> Result<(Array, Array), Exception> {
        let shape = keys.shape();
        let (b, n_kv_heads, s, k_head_dim) = (shape[0], shape[1], shape[2], shape[3]);
        let v_head_dim = values.shape()[3];
        let prev = self.offset;

        let cur_len = self
            .keys
            .as_ref()
            .map(|k| k.shape()[SEQ_AXIS as usize])
            .unwrap_or(0);
        if self.keys.is_none() || (prev >= cur_len && cur_len < self.max_size) {
            let new_size = self.step.min(self.max_size - prev);
            let dtype = keys.dtype();
            let new_k = mlx_rs::ops::zeros::<f32>(&[b, n_kv_heads, new_size, k_head_dim])?
                .as_dtype(dtype)?;
            let new_v = mlx_rs::ops::zeros::<f32>(&[b, n_kv_heads, new_size, v_head_dim])?
                .as_dtype(dtype)?;
            match (&self.keys, &self.values) {
                (Some(k), Some(v)) => {
                    self.keys = Some(concatenate_axis(&[k, &new_k], SEQ_AXIS)?);
                    self.values = Some(concatenate_axis(&[v, &new_v], SEQ_AXIS)?);
                }
                _ => {
                    self.keys = Some(new_k);
                    self.values = Some(new_v);
                }
            }
            self.idx = prev;
        }

        let cur_len = self.keys.as_ref().unwrap().shape()[SEQ_AXIS as usize];
        let trim_size = cur_len - self.max_size;
        if trim_size > 0 {
            self.keys = Some(trim(trim_size, self.keys.as_ref().unwrap(), None)?);
            self.values = Some(trim(trim_size, self.values.as_ref().unwrap(), None)?);
            self.idx = self.max_size;
        }

        if self.idx == self.max_size {
            self.idx = 0;
        }

        // In-place slice assignment (`self.keys[..., idx:idx+S, :] = keys`
        // in Python) — mlx-rs's mutable indexing API.
        let k = self.keys.as_mut().unwrap();
        k.index_mut((.., .., self.idx..self.idx + s, ..), &keys);
        let v = self.values.as_mut().unwrap();
        v.index_mut((.., .., self.idx..self.idx + s, ..), &values);

        self.offset += s;
        self.idx += s;

        if self.offset < self.max_size {
            let k = self
                .keys
                .as_ref()
                .unwrap()
                .index((.., .., ..self.offset, ..));
            let v = self
                .values
                .as_ref()
                .unwrap()
                .index((.., .., ..self.offset, ..));
            Ok((k, v))
        } else {
            Ok((self.keys.clone().unwrap(), self.values.clone().unwrap()))
        }
    }
}

impl Cache for RotatingKvCache {
    fn offset(&self) -> i32 {
        self.offset
    }

    fn update_and_fetch(
        &mut self,
        keys: Array,
        values: Array,
    ) -> Result<(Array, Array), Exception> {
        if keys.shape()[SEQ_AXIS as usize] == 1 {
            self.update_in_place(keys, values)
        } else {
            self.update_concat(keys, values)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Drives the ring buffer past `max_size` with a tiny synthetic size —
    /// a real audio file won't be long enough to hit `max_size=8192`
    /// naturally, so this is the only way to exercise the actual wrap.
    #[test]
    fn wraps_without_growing_past_max_size() {
        let max_size = 8;
        let mut cache = RotatingKvCache::new(max_size);

        for step in 0..20 {
            let k = mlx_rs::ops::zeros::<f32>(&[1, 2, 1, 4])
                .unwrap()
                .add(Array::from_f32(step as f32))
                .unwrap();
            let v = k.clone();
            let (all_k, all_v) = cache.update_and_fetch(k, v).unwrap();
            let expected_len = (step + 1).min(max_size);
            assert_eq!(all_k.shape()[SEQ_AXIS as usize], expected_len);
            assert_eq!(all_v.shape()[SEQ_AXIS as usize], expected_len);
            assert_eq!(cache.offset(), step + 1);
            // Physical buffer never exceeds max_size even after many wraps.
            assert!(cache.keys.as_ref().unwrap().shape()[SEQ_AXIS as usize] <= max_size);
        }
    }

    #[test]
    fn concat_path_used_for_multi_token_prefill() {
        let mut cache = RotatingKvCache::new(8192);
        let k = mlx_rs::ops::zeros::<f32>(&[1, 8, 39, 128]).unwrap();
        let v = k.clone();
        let (all_k, _) = cache.update_and_fetch(k, v).unwrap();
        assert_eq!(all_k.shape()[SEQ_AXIS as usize], 39);
        assert_eq!(cache.offset(), 39);
    }
}
