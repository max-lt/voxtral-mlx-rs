# voxtral-mlx-rs

Native Rust port of [Mistral's Voxtral Mini 4B Realtime](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) speech-to-text model, running on Apple Silicon via [MLX](https://github.com/ml-explore/mlx) (through the [`mlx-rs`](https://github.com/oxideai/mlx-rs) bindings) — no Python dependency.

Ported from `voxmlx` (the Python/MLX reference implementation, installed via `pip install voxmlx`) against the pre-quantized checkpoint [`mlx-community/Voxtral-Mini-4B-Realtime-6bit`](https://huggingface.co/mlx-community/Voxtral-Mini-4B-Realtime-6bit).

## Scope

Three modes, one binary:

- **`--file`** — batch transcription of one or more complete audio files, one shot.
- **`--live`** — local microphone capture, streamed through the same incremental encoder/decoder pipeline as `--file` uses in batch, transcribed in real time and printed as it's produced. No network involved.
- **`--server`** — a WebSocket server that keeps the model loaded across many client sessions (avoids paying the ~1-2s model-load cost on every request), speaking the same realtime protocol as Mistral's hosted API (`input_audio.append`/`flush`/`end` in, `transcription.text.delta`/`done` out). Gated behind the `server` Cargo feature so the base build doesn't pull in an async runtime at all.

All three share the same `StreamSession` streaming state machine (`src/model/session.rs`), ported from `voxmlx/stream.py`'s incremental encoder state (`RotatingKVCache`, causal-conv tail carrying, `ds_buf` downsample buffering) and one-step-delayed EOS check.

## Performance

On an Apple M5 Max (128GB), warm disk cache, release build:

| Implementation | Time |
|---|---|
| **`voxtral-mlx-rs`** (this project) | **1.69s** |
| `voxmlx` (Python/MLX reference) | ~2.0s |
| [`voxtral-mini-realtime-rs`](https://github.com/TrevorS/voxtral-mini-realtime-rs) (Rust/Burn/wgpu) | ~4.7s |

Batch (`--file`) output matches the Python reference exactly (word-for-word, including its hallucinations) on every test file checked. See "Known issues" below for why streaming (`--live`/`--server`) isn't held to that same bit-exact bar.

## Build

Requires full Xcode (not just Command Line Tools) for the Metal shader compiler, plus the "Metal Toolchain" component on recent Xcode versions:

```bash
xcodebuild -downloadComponent MetalToolchain  # if not already installed
cargo build --release --bin voxtral-mlx
```

## Usage

```bash
# Batch: transcribe one or more files and exit.
./target/release/voxtral-mlx --file audio.wav
./target/release/voxtral-mlx --file a.wav b.wav --weights mlx-community/Voxtral-Mini-4B-Realtime-6bit --temp 0.0

# Live: transcribe your default microphone in real time (Ctrl+C to stop).
./target/release/voxtral-mlx --live

# Server: keep the model loaded, serve both streaming and batch requests (needs the `server` feature).
cargo build --release --bin voxtral-mlx --features server
./target/release/voxtral-mlx --server --port 8765
```

`--weights` accepts either a local HF snapshot directory or a HuggingFace repo id (downloaded and cached under `~/.cache/huggingface`, shared with any local Python `voxmlx` install).

### Server endpoints

One process, one loaded model, two endpoints — mirroring Mistral's hosted API shape so existing client code targeting it works with only the host/path changed:

- **`POST /v1/audio/transcriptions`** — batch transcription of one complete file, multipart form upload (field `file`, WAV). Returns `{"text": "..."}`. For a client that just wants "send a file, get text back" without speaking the streaming protocol:
  ```bash
  curl -X POST http://localhost:8765/v1/audio/transcriptions -F "file=@audio.wav"
  ```
- **`GET /v1/audio/transcriptions/realtime`** (WebSocket upgrade) — the same realtime protocol as Mistral's hosted API, so client code targeting `wss://api.mistral.ai/v1/audio/transcriptions/realtime` works unchanged against `ws://localhost:8765/v1/audio/transcriptions/realtime` (just drop the API key/model query param):
  - **Inbound:** `{"type": "input_audio.append", "audio": "<base64 PCM s16le mono 16kHz>"}`, `{"type": "input_audio.flush"}`, `{"type": "input_audio.end"}`.
  - **Outbound:** `{"type": "session.created", "session_id": ...}`, `{"type": "transcription.text.delta", "text": "..."}`, `{"type": "transcription.done", "text": "..."}`.

One dedicated OS thread owns the model plus all active streaming sessions for the process's whole lifetime; both endpoints are handled by concurrent `axum`/`tokio` tasks that hand any model-touching work to that thread over a bounded channel — see `src/bin/voxtral-mlx/server_mode.rs` for why (MLX/Metal calls must never happen concurrently from more than one thread). For the batch endpoint, only WAV decode/resample/mel (pure CPU, no MLX) runs on the HTTP task; the `Array` itself is only ever constructed on the worker thread.

## Known issues

### `cargo test` segfaults under parallel execution

Running the full test suite with default (parallel) test threads can segfault — this is a Metal concurrency race in the vendored MLX backend under concurrent dispatch, not a bug in this crate. Run serially instead:

```bash
cargo test --lib -- --test-threads=1
```

Not a concern for the CLI binary itself, which does single-threaded sequential inference.

### `mlx-rs`'s `RotaryPositionalEncoding::forward` corrupts values for length-1 sequences with a non-zero offset

This is the one real bug found while building this port, and it lives in `mlx-rs` itself (not fixed upstream as of this writing — see `src/model/decoder.rs`/`encoder.rs` for the workaround).

**Symptom:** the model got stuck predicting the `[STREAMING_PAD]` special token forever, on every audio file, regardless of content. Every intermediate tensor (mel, encoder output, audio embeddings, prefill logits) matched the Python reference almost exactly (bf16-level rounding only) — the bug only showed up starting at the *second* decode step (the first single-token incremental step after prefill), and every check based on tensor shape passed, since only the *values* were wrong, not the shapes.

**Root cause:** `RotaryPositionalEncoding::forward` internally does:

```rust
let x = x.reshape(&[-1, x.dim(-2), x.dim(-1)])?;  // collapse [B, heads, L, head_dim] -> 3D
let x = crate::fast::rope(x, ...)?;
x.reshape(shape)                                    // restore original shape
```

For a query/key tensor produced by `.reshape(...).transpose_axes(&[0, 2, 1, 3])` (i.e. non-contiguous in memory), this reshape-collapse-then-restore silently scrambles values — but only when `L == 1` and `offset != 0`, i.e. exactly the shape used on every incremental decode step after the first. Python's own `mx.fast.rope(q, ...)` is called directly on the 4D tensor with no such reshape, so it never hits this.

**Fix applied here:** call the raw op directly, bypassing the wrapper:

```rust
let q = mlx_rs::fast::rope(&q, head_dim, /* traditional */ true, rope_theta, /* scale */ 1.0, offset, None)?;
```

Isolated by dumping intermediate tensor stats (mean/min/max) from both the Rust port and an instrumented copy of the Python reference at every pipeline stage, on the same input, until the exact divergence point was found (pre-rope matched, post-rope didn't).

If you're using `mlx-rs` for any other incremental-decoding (growing KV cache) model, check whether you're affected — this isn't specific to Voxtral.

### Streaming and batch transcription can diverge on the same audio

Not a bug — feeding identical audio through `--file` (batch) versus `--live`/`--server` (streaming) can produce a slightly different transcription, because they aren't bit-identical computations even on the same weights.

**Root cause:** `mlx-rs`'s `scaled_dot_product_attention` dispatches a different Metal kernel variant depending on the query/key-value shapes involved. Batch attention always has `L == S` (every query position attends over the same-sized full context in one call); streaming attention has `L != S` in general (a chunk of new queries against a KV cache that already holds prior context). Both are mathematically equivalent under a causal mask, and every isolated per-op check here is bit-exact (conv tail-carrying, single-layer attention on synthetic data, `RotatingKvCache` wrap-around) — but chaining 26 real quantized-weight layers on real audio measurably diverges (~1-2% relative L2 error in the encoder output; see `src/model/encoder.rs`'s `streaming_forward_step_matches_batch_forward` test). Greedy decoding is sensitive enough to that noise to occasionally flip an argmax decision near a boundary, and once one token flips, autoregressive decoding cascades into a different (but still coherent) sentence for the rest of the utterance.

This is the same phenomenon any real-time ASR system exhibits between its streaming and batch/offline modes, for the same underlying reason — not something to "fix" by forcing identical kernel dispatch (which isn't exposed/controllable from `mlx-rs`). The correctness bar used throughout this project's streaming tests is therefore "coherent, plausible transcription," not "byte-identical to batch."

## Attribution

`src/tokenizer/` and `src/audio/` are adapted from [`voxtral-mini-realtime-rs`](https://github.com/TrevorS/voxtral-mini-realtime-rs) (Apache-2.0). See `NOTICE`.
