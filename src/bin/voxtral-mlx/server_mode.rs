//! `--server`: one HTTP/WebSocket server exposing both a streaming and a
//! batch transcription endpoint, mirroring Mistral's hosted API shape:
//! - `GET /v1/audio/transcriptions/realtime` (WebSocket upgrade) — the same
//!   realtime protocol as Mistral's hosted API (`input_audio.append`/
//!   `flush`/`end` inbound, `transcription.text.delta`/`done` outbound).
//! - `POST /v1/audio/transcriptions` (multipart, field `file`) — batch
//!   transcription of one complete uploaded WAV file, returns
//!   `{"text": "..."}`. Exists so a client that just wants "upload a file,
//!   get text back" doesn't need to speak the streaming protocol at all —
//!   it still benefits from the model being loaded once for the server's
//!   whole lifetime instead of once per `--file` invocation.
//!
//! Concurrency model: a single dedicated OS thread owns the `VoxtralRealtime`
//! model plus a `HashMap<SessionId, StreamSession>` for the process's whole
//! lifetime — MLX/Metal calls must never happen concurrently from more than
//! one thread (see `oxiglade/mlx-rs` issue #349, the same class of bug this
//! project already hit as a `cargo test` segfault). All HTTP/WebSocket
//! connection handling is normal concurrent `axum`/`tokio` tasks; every path
//! that needs the model (including the batch endpoint) hands work to that
//! thread over a bounded `mpsc` job queue with a `oneshot` reply per job —
//! no `Array` is ever created outside the worker thread.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::{Context, Result};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Multipart, State};
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine;
use mlx_rs::Array;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};

use voxtral_mlx::audio::{self, mel::MelSpectrogram};
use voxtral_mlx::model::generate::VoxtralRealtime;
use voxtral_mlx::model::session::StreamSession;
use voxtral_mlx::tokenizer::VoxtralTokenizer;

use crate::common::load_model;

type SessionId = u64;
type JobResult = Result<String, String>;

enum Job {
    NewSession {
        id: SessionId,
        respond: oneshot::Sender<Result<(), String>>,
    },
    Append {
        id: SessionId,
        pcm: Vec<f32>,
        respond: oneshot::Sender<JobResult>,
    },
    Flush {
        id: SessionId,
        respond: oneshot::Sender<JobResult>,
    },
    End {
        id: SessionId,
        respond: oneshot::Sender<JobResult>,
    },
    /// One-shot batch transcription (the `POST /v1/audio/transcriptions`
    /// endpoint). `mel_frames` is `[T][n_mels]` — pure CPU audio
    /// processing (decode/resample/pad/mel) happens on the HTTP handler's
    /// task; only the `Array` construction and model forward pass happen
    /// on the worker thread.
    Batch {
        mel_frames: Vec<Vec<f32>>,
        respond: oneshot::Sender<JobResult>,
    },
}

#[derive(Clone)]
struct AppState {
    jobs: mpsc::Sender<Job>,
    next_session_id: Arc<AtomicU64>,
}

fn decode(tokenizer: &VoxtralTokenizer, tokens: &[u32]) -> String {
    tokenizer.decode(tokens).unwrap_or_default()
}

/// Runs the model-owning worker thread. Blocks forever processing jobs
/// off `rx`; only ever touches the model/sessions from this one thread.
fn run_worker(
    mut model: VoxtralRealtime,
    tokenizer: VoxtralTokenizer,
    temperature: f32,
    mut rx: mpsc::Receiver<Job>,
) {
    let mut sessions: HashMap<SessionId, StreamSession> = HashMap::new();

    while let Some(job) = rx.blocking_recv() {
        match job {
            Job::NewSession { id, respond } => {
                let result = StreamSession::new(&mut model, temperature)
                    .map(|session| {
                        sessions.insert(id, session);
                    })
                    .map_err(|e| e.to_string());
                let _ = respond.send(result);
            }
            Job::Append { id, pcm, respond } => {
                let result = match sessions.get_mut(&id) {
                    Some(session) => session
                        .feed(&mut model, &pcm)
                        .map(|tokens| decode(&tokenizer, &tokens))
                        .map_err(|e| e.to_string()),
                    None => Err("unknown session".to_string()),
                };
                let _ = respond.send(result);
            }
            Job::Flush { id, respond } => {
                let result = match sessions.get_mut(&id) {
                    Some(session) => session
                        .flush(&mut model)
                        .map(|tokens| decode(&tokenizer, &tokens))
                        .map_err(|e| e.to_string()),
                    None => Err("unknown session".to_string()),
                };
                let _ = respond.send(result);
            }
            Job::End { id, respond } => {
                let result = match sessions.remove(&id) {
                    Some(mut session) => session
                        .flush(&mut model)
                        .map(|tokens| decode(&tokenizer, &tokens))
                        .map_err(|e| e.to_string()),
                    None => Err("unknown session".to_string()),
                };
                let _ = respond.send(result);
            }
            Job::Batch {
                mel_frames,
                respond,
            } => {
                let result = (|| -> anyhow::Result<String> {
                    let t = mel_frames.len();
                    let n_mels = mel_frames.first().context("empty audio")?.len();
                    let flat: Vec<f32> = mel_frames.into_iter().flatten().collect();
                    let mel = Array::from_slice(&flat, &[t as i32, n_mels as i32]).transpose()?;
                    let tokens = model.transcribe_tokens(&mel, temperature)?;
                    Ok(decode(&tokenizer, &tokens))
                })()
                .map_err(|e| e.to_string());
                let _ = respond.send(result);
            }
        }
    }
}

async fn ws_handler(ws: WebSocketUpgrade, State(state): State<AppState>) -> impl IntoResponse {
    let session_id = state.next_session_id.fetch_add(1, Ordering::Relaxed);
    let jobs = state.jobs;
    ws.on_upgrade(move |socket| async move {
        if let Err(e) = handle_socket(socket, jobs, session_id).await {
            eprintln!("connection {session_id} error: {e}");
        }
    })
}

async fn handle_socket(
    mut socket: WebSocket,
    jobs: mpsc::Sender<Job>,
    session_id: SessionId,
) -> Result<()> {
    let (respond, ack) = oneshot::channel();
    jobs.send(Job::NewSession {
        id: session_id,
        respond,
    })
    .await
    .context("worker thread gone")?;
    ack.await
        .context("worker thread gone")?
        .map_err(anyhow::Error::msg)?;

    socket
        .send(Message::Text(
            json!({"type": "session.created", "session_id": session_id})
                .to_string()
                .into(),
        ))
        .await?;

    while let Some(msg) = socket.recv().await {
        let msg = msg.context("websocket read error")?;
        let Message::Text(text) = msg else {
            continue;
        };
        let parsed: Value = match serde_json::from_str(&text) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let msg_type = parsed.get("type").and_then(Value::as_str).unwrap_or("");

        match msg_type {
            "input_audio.append" => {
                let Some(b64) = parsed.get("audio").and_then(Value::as_str) else {
                    continue;
                };
                let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(b64) else {
                    continue;
                };
                // PCM s16le -> f32 in [-1, 1].
                let pcm: Vec<f32> = bytes
                    .chunks_exact(2)
                    .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                    .collect();

                let (respond, reply) = oneshot::channel();
                jobs.send(Job::Append {
                    id: session_id,
                    pcm,
                    respond,
                })
                .await?;
                if let Ok(Ok(text)) = reply.await {
                    if !text.is_empty() {
                        socket
                            .send(Message::Text(
                                json!({"type": "transcription.text.delta", "text": text})
                                    .to_string()
                                    .into(),
                            ))
                            .await?;
                    }
                }
            }
            "input_audio.flush" => {
                let (respond, reply) = oneshot::channel();
                jobs.send(Job::Flush {
                    id: session_id,
                    respond,
                })
                .await?;
                if let Ok(Ok(text)) = reply.await {
                    if !text.is_empty() {
                        socket
                            .send(Message::Text(
                                json!({"type": "transcription.text.delta", "text": text})
                                    .to_string()
                                    .into(),
                            ))
                            .await?;
                    }
                }
            }
            "input_audio.end" => {
                let (respond, reply) = oneshot::channel();
                jobs.send(Job::End {
                    id: session_id,
                    respond,
                })
                .await?;
                let text = match reply.await {
                    Ok(Ok(text)) => text,
                    _ => String::new(),
                };
                socket
                    .send(Message::Text(
                        json!({"type": "transcription.done", "text": text})
                            .to_string()
                            .into(),
                    ))
                    .await?;
                break;
            }
            _ => {}
        }
    }

    Ok(())
}

async fn batch_handler(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> Result<Json<Value>, (StatusCode, String)> {
    let bad_request = |e: String| (StatusCode::BAD_REQUEST, e);
    let internal_error = |e: String| (StatusCode::INTERNAL_SERVER_ERROR, e);

    let mut file_bytes: Option<Vec<u8>> = None;
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| bad_request(e.to_string()))?
    {
        if field.name() == Some("file") {
            file_bytes = Some(
                field
                    .bytes()
                    .await
                    .map_err(|e| bad_request(e.to_string()))?
                    .to_vec(),
            );
        }
    }
    let bytes = file_bytes.ok_or_else(|| bad_request("missing 'file' field".to_string()))?;

    let mel_frames = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<Vec<f32>>> {
        let raw = audio::load_wav_bytes(&bytes)?;
        let resampled = audio::resample_to_16k(&raw)?;
        let padded = audio::pad_audio(&resampled, &audio::PadConfig::voxtral());
        Ok(MelSpectrogram::voxtral().compute_log(&padded.samples))
    })
    .await
    .map_err(|e| internal_error(e.to_string()))?
    .map_err(|e| bad_request(e.to_string()))?;

    let (respond, reply) = oneshot::channel();
    state
        .jobs
        .send(Job::Batch {
            mel_frames,
            respond,
        })
        .await
        .map_err(|_| internal_error("worker thread gone".to_string()))?;
    let text = reply
        .await
        .map_err(|_| internal_error("worker thread gone".to_string()))?
        .map_err(internal_error)?;

    Ok(Json(json!({"text": text})))
}

#[tokio::main(flavor = "multi_thread")]
async fn run_async(weights: String, port: u16, temp: f32) -> Result<()> {
    let (model, tokenizer) = tokio::task::spawn_blocking(move || load_model(&weights))
        .await
        .context("model-loading task panicked")??;

    // Bounded so a slow/misbehaving worker naturally backpressures senders,
    // rather than an unbounded queue growing without limit.
    let (jobs_tx, jobs_rx) = mpsc::channel::<Job>(32);
    std::thread::Builder::new()
        .name("voxtral-model-worker".into())
        .spawn(move || run_worker(model, tokenizer, temp, jobs_rx))
        .context("failed to spawn model worker thread")?;

    let state = AppState {
        jobs: jobs_tx,
        next_session_id: Arc::new(AtomicU64::new(1)),
    };
    let app = Router::new()
        .route("/v1/audio/transcriptions/realtime", get(ws_handler))
        .route("/v1/audio/transcriptions", post(batch_handler))
        .with_state(state);

    let listener = TcpListener::bind(("0.0.0.0", port))
        .await
        .with_context(|| format!("failed to bind 0.0.0.0:{port}"))?;
    eprintln!(
        "voxtral-mlx server listening on http://0.0.0.0:{port} \
         (WS: /v1/audio/transcriptions/realtime, batch: POST /v1/audio/transcriptions)"
    );

    axum::serve(listener, app).await?;
    Ok(())
}

pub fn run(weights: &str, port: u16, temp: f32) -> Result<()> {
    run_async(weights.to_string(), port, temp)
}
