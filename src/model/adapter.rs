//! Audio->language adapter. Ported from `voxmlx/model.py::AudioLanguageAdapter`.
//! Both `w_in`/`w_out` are quantized (verified: `.scales`/`.biases` present
//! for both in the checkpoint), no bias on either.

use anyhow::Result;
use mlx_rs::error::Exception;
use mlx_rs::module::Module;
use mlx_rs::nn::QuantizedLinear;
use mlx_rs::Array;

use super::activation::gelu;
use super::weights::WeightMap;

pub struct AudioLanguageAdapter {
    w_in: QuantizedLinear,
    w_out: QuantizedLinear,
}

impl AudioLanguageAdapter {
    pub fn load(w: &mut WeightMap) -> Result<Self> {
        Ok(Self {
            w_in: w.quantized_linear("adapter.w_in")?,
            w_out: w.quantized_linear("adapter.w_out")?,
        })
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array, Exception> {
        let h = gelu(&self.w_in.forward(x)?)?;
        self.w_out.forward(&h)
    }
}
