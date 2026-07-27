mod common;
mod file_mode;
mod live_mode;
#[cfg(feature = "server")]
mod server_mode;

use anyhow::Result;
use clap::Parser;

/// Voxtral Mini 4B Realtime speech-to-text, run natively via MLX (mlx-rs) —
/// no Python. Pick exactly one mode.
#[derive(Parser)]
struct Args {
    /// Batch-transcribe one or more audio files (WAV format) and exit.
    #[arg(long = "file", num_args = 1..)]
    file: Vec<String>,

    /// Live microphone streaming transcription, printed as it's produced
    /// (local only — no network; loads the model once for the session).
    #[arg(long)]
    live: bool,

    /// Run a WebSocket streaming-transcription server, mirroring Mistral's
    /// realtime API protocol (requires building with `--features server`).
    #[cfg(feature = "server")]
    #[arg(long)]
    server: bool,

    /// Port to listen on for `--server`.
    #[cfg(feature = "server")]
    #[arg(long, default_value_t = 8765)]
    port: u16,

    /// Local HF snapshot directory, or a HuggingFace repo id to download
    /// (cached under ~/.cache/huggingface, shared with any local Python
    /// voxmlx install).
    #[arg(
        short,
        long,
        default_value = "mlx-community/Voxtral-Mini-4B-Realtime-6bit"
    )]
    weights: String,

    /// Sampling temperature (0 = greedy).
    #[arg(long, default_value_t = 0.0)]
    temp: f32,
}

fn main() -> Result<()> {
    let args = Args::parse();

    #[cfg(feature = "server")]
    if args.server {
        return server_mode::run(&args.weights, args.port, args.temp);
    }

    if args.live {
        return live_mode::run(&args.weights, args.temp);
    }

    if !args.file.is_empty() {
        return file_mode::run(&args.weights, &args.file, args.temp);
    }

    let server_hint = if cfg!(feature = "server") {
        "--server"
    } else {
        "--server (rebuild with `--features server` to enable)"
    };
    anyhow::bail!("specify a mode: --file <path>...  |  --live  |  {server_hint}");
}
