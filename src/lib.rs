pub mod audio;
pub mod loader;
pub mod model;
pub mod tokenizer;

// MLX allocates through Metal, and those bytes never appear in a process's
// resident set size. A long running caller needs these to guard itself.
pub use mlx_rs::memory;
