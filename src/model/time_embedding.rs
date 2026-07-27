//! Sinusoidal time-conditioning embedding.
//!
//! Ported from `voxmlx/model.py::TimeEmbedding`. NOTE: despite the Python
//! class's own default constructor arg being `dim=32`, `VoxtralRealtime`
//! instantiates it with `dim=config["dim"]` (3072, the decoder residual
//! dim) — see `model.py` line 71: `self.time_embedding = TimeEmbedding(dim=config["dim"])`.
//! `t_cond` is therefore 3072-dimensional, not 32 (verified against the
//! checkpoint's `ada_norm.linear_in` weight shape, which requires a
//! 3072-dim input). The `cond_dim=32` used elsewhere is the unrelated
//! bottleneck width of `AdaptiveNorm`'s internal MLP.

use mlx_rs::error::Exception;
use mlx_rs::ops::{arange, concatenate_axis};
use mlx_rs::Array;

pub struct TimeEmbedding {
    inv_freq: Array,
}

impl TimeEmbedding {
    pub fn new(dim: i32, theta: f32) -> Result<Self, Exception> {
        let half = dim / 2;
        let idx = arange::<i32, f32>(0, half, 1)?;
        let exponent = idx.multiply(Array::from_f32(-theta.ln() / half as f32))?;
        let inv_freq = exponent.exp()?;
        Ok(Self { inv_freq })
    }

    /// `t`: scalar delay value (e.g. 6.0). Returns `[1, dim]`.
    pub fn forward(&self, t: f32) -> Result<Array, Exception> {
        let t_arr = Array::from_f32(t).reshape(&[1, 1])?;
        let emb = t_arr.multiply(&self.inv_freq)?; // [1, dim/2]
        concatenate_axis(&[&emb.cos()?, &emb.sin()?], -1)
    }
}
