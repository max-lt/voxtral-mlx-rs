use mlx_rs::error::Exception;
use mlx_rs::ops::erf;
use mlx_rs::Array;

/// `nn::gelu` multiplies by f32 arrays, which promotes f16 to f32.
pub fn gelu(x: &Array) -> Result<Array, Exception> {
    let constant = |value: f32| Array::from_f32(value).as_dtype(x.dtype());
    let cdf = erf(x.multiply(constant(std::f32::consts::FRAC_1_SQRT_2)?)?)?.add(constant(1.0)?)?;
    x.multiply(cdf)?.multiply(constant(0.5)?)
}
