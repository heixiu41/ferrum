//! OpenAI 兼容的 HTTP 服务(`ferrum serve`)。
//!
//! 只实现真正被客户端用到的两个端点:
//!
//! - `GET  /v1/models`            列出模型
//! - `POST /v1/chat/completions`  对话,支持 `stream: true` 的 SSE 流式
//!
//! ## 两个工程要点
//!
//! 1. **生成是阻塞的 CPU 活**,必须放进 `spawn_blocking`,否则 tokio 工作线程
//!    会被 40 ms 一个 token 的推理卡死,整个服务失去响应。
//! 2. **流式输出要处理半个汉字**:一个 token 的字节可能不是合法 UTF-8,
//!    必须先缓冲到能解出完整字符再发,见 [`Utf8Chunker`]。

use crate::backend::cpu::CpuBackend;
use crate::engine::{Engine, GenOptions};
use crate::sampler::SamplingParams;
use axum::{
    extract::State,
    response::{
        sse::{Event, Sse},
        IntoResponse,
    },
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tokio_stream::wrappers::ReceiverStream;

struct AppState {
    engine: Mutex<Engine>,
    model_id: String,
}

#[derive(Deserialize)]
struct ChatRequest {
    #[serde(default)]
    messages: Vec<Message>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    stream: Option<bool>,
}

#[derive(Deserialize)]
struct Message {
    role: String,
    content: String,
}

/// 把 OpenAI 的 messages 套进 Qwen3 的 chat template。
///
/// 末尾空 `<think></think>` 是显式关闭思维链 —— Qwen3 默认会先输出推理,
/// 对 0.6B 来说那基本是噪音。
fn build_prompt(messages: &[Message]) -> String {
    let mut s = String::new();
    for m in messages {
        s.push_str(&format!(
            "<|im_start|>{}\n{}<|im_end|>\n",
            m.role, m.content
        ));
    }
    s.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
    s
}

/// 缓冲区里可能有半个字符,只放行能完整解码的前缀。
struct Utf8Chunker {
    pending: Vec<u8>,
}

impl Utf8Chunker {
    fn new() -> Self {
        Self { pending: Vec::new() }
    }

    fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let out = s.to_string();
                self.pending.clear();
                out
            }
            Err(e) => {
                let n = e.valid_up_to();
                let out = unsafe { std::str::from_utf8_unchecked(&self.pending[..n]) }.to_string();
                self.pending.drain(..n);
                out
            }
        }
    }
}

pub async fn serve(
    model: PathBuf,
    ctx: usize,
    port: u16,
    kind: crate::backend::BackendKind,
) -> anyhow::Result<()> {
    println!("加载模型:{}", model.display());
    let backend = kind.create()?;
    println!("后端:{}", backend.name());
    let engine = Engine::load(&model, backend, ctx)?;
    let model_id = model
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "ferrum".into());

    let state = Arc::new(AppState {
        engine: Mutex::new(engine),
        model_id,
    });

    let app = Router::new()
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state);

    let addr = ("127.0.0.1", port);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    println!("监听 http://127.0.0.1:{port}");
    axum::serve(listener, app).await?;
    Ok(())
}

async fn list_models(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": st.model_id,
            "object": "model",
            "owned_by": "ferrum",
        }]
    }))
}

async fn chat_completions(
    State(st): State<Arc<AppState>>,
    Json(req): Json<ChatRequest>,
) -> axum::response::Response {
    let prompt = build_prompt(&req.messages);
    let mut opts = GenOptions {
        max_tokens: req.max_tokens.unwrap_or(256),
        ..Default::default()
    };
    if let Some(t) = req.temperature {
        opts.sampling = if t <= 0.0 {
            SamplingParams::greedy()
        } else {
            SamplingParams {
                temperature: t,
                ..Default::default()
            }
        };
    }

    let model_id = st.model_id.clone();

    if req.stream.unwrap_or(false) {
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);
        let st2 = st.clone();
        let mid = model_id.clone();

        tokio::task::spawn_blocking(move || {
            let mut eng = st2.engine.lock().expect("引擎锁中毒");
            let mut chunker = Utf8Chunker::new();
            let mut send = |text: String| {
                if text.is_empty() {
                    return;
                }
                let payload = json!({
                    "id": "chatcmpl-ferrum",
                    "object": "chat.completion.chunk",
                    "model": mid,
                    "choices": [{
                        "index": 0,
                        "delta": { "content": text },
                        "finish_reason": null
                    }]
                });
                let _ = tx.blocking_send(Ok(Event::default().data(payload.to_string())));
            };

            if let Err(e) = eng.generate(&prompt, &opts, &mut |piece| {
                let s = chunker.push(piece);
                send(s);
            }) {
                eprintln!("生成失败: {e:#}");
            }

            let tail = json!({
                "id": "chatcmpl-ferrum",
                "object": "chat.completion.chunk",
                "model": mid,
                "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }]
            });
            let _ = tx.blocking_send(Ok(Event::default().data(tail.to_string())));
            let _ = tx.blocking_send(Ok(Event::default().data("[DONE]")));
        });

        return Sse::new(ReceiverStream::new(rx)).into_response();
    }

    // 非流式:同样丢进阻塞线程池
    let st2 = st.clone();
    let result = tokio::task::spawn_blocking(move || -> anyhow::Result<String> {
        let mut eng = st2.engine.lock().expect("引擎锁中毒");
        let mut text = String::new();
        let mut chunker = Utf8Chunker::new();
        eng.generate(&prompt, &opts, &mut |piece| {
            text.push_str(&chunker.push(piece));
        })?;
        Ok(text)
    })
    .await;

    match result {
        Ok(Ok(text)) => Json(json!({
            "id": "chatcmpl-ferrum",
            "object": "chat.completion",
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": text },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0 }
        }))
        .into_response(),
        Ok(Err(e)) => (
            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": { "message": format!("{e:#}") } })),
        )
            .into_response(),
        Err(e) => (
            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": { "message": format!("任务失败: {e}") } })),
        )
            .into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_uses_chat_template() {
        let msgs = vec![Message {
            role: "user".into(),
            content: "你好".into(),
        }];
        let p = build_prompt(&msgs);
        assert!(p.starts_with("<|im_start|>user\n你好<|im_end|>\n"));
        assert!(p.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }

    #[test]
    fn utf8_chunker_holds_partial_chars() {
        let mut c = Utf8Chunker::new();
        // "你" 是 3 字节,分两次喂
        let bytes = "你".as_bytes();
        assert_eq!(c.push(&bytes[..1]), "");
        assert_eq!(c.push(&bytes[1..]), "你");
    }

    #[test]
    fn utf8_chunker_handles_ascii() {
        let mut c = Utf8Chunker::new();
        assert_eq!(c.push(b"hello"), "hello");
        assert_eq!(c.push("世界".as_bytes()), "世界");
    }
}
