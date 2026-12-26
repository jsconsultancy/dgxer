//! Two edges of a request, over the HTTP API with a scripted engine:
//! - The engine drops a request without a last event, as it does when its worker dies. The client must see an error, not
//!   a reply that looks complete.
//! - `top_p` outside 0 to 1 is refused, and 0 reaches the engine as a small value above 0.
//!
//! The tests need the checkpoint's tokenizer.json, chat_template.jinja and generation_config.json (found as
//! dgx_model::default_checkpoint_dir does); without them they return early with a note.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use dgx_server::engine::{Engine, EngineEvent, FinishReason, GenerateRequest, RequestHandle, RequestId};
use dgx_server::tokenizer::Tokenizer;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tower::ServiceExt;

/// Answers every request with one token. Then it sends the last event, or drops the request without one.
struct OneToken {
    token: u32,
    finishes: bool,
    top_p: Mutex<Vec<f32>>,
    next_id: AtomicU64,
}

impl Engine for OneToken {
    fn submit(self: Arc<Self>, req: GenerateRequest) -> anyhow::Result<RequestHandle> {
        self.top_p.lock().unwrap().push(req.params.top_p);
        let id: RequestId = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(EngineEvent::Token { id: self.token, logprobs: None }).unwrap();
        if self.finishes {
            tx.send(EngineEvent::Finished(FinishReason::Length)).unwrap();
        }
        Ok(RequestHandle::new(id, rx, self))
    }
    fn cancel(&self, _id: RequestId) {}
    fn running(&self) -> usize {
        0
    }
    fn describe(&self) -> String {
        "one-token-test".into()
    }
}

fn server(finishes: bool) -> Option<(axum::Router, Arc<OneToken>)> {
    let Some(d) = dgx_model::default_checkpoint_dir().filter(|d| d.join("tokenizer.json").exists()) else {
        eprintln!("no checkpoint; skipped");
        return None;
    };
    let token = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap().encode("Hello")[0];
    let engine = Arc::new(OneToken { token, finishes, top_p: Mutex::default(), next_id: AtomicU64::new(1) });
    let state = dgx_server::app_state(&d, engine.clone(), "test-model", 262_144).unwrap();
    Some((dgx_server::api::router(state), engine))
}

async fn post(app: &axum::Router, path: &str, body: Value) -> (StatusCode, String) {
    let req = Request::post(path).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&bytes).to_string())
}

#[tokio::test]
async fn a_request_that_the_engine_dropped_ends_with_an_error() {
    let Some((app, _)) = server(false) else { return };
    let msgs = json!([{"role": "user", "content": "hi"}]);
    for (path, body) in [
        ("/v1/chat/completions", json!({"messages": msgs, "max_tokens": 16})),
        ("/v1/completions", json!({"prompt": "hi", "max_tokens": 16})),
        ("/v1/messages", json!({"model": "test-model", "messages": msgs, "max_tokens": 16})),
        ("/v1/responses", json!({"input": "hi", "max_output_tokens": 16})),
    ] {
        let (s, text) = post(&app, path, body.clone()).await;
        assert_eq!(s, StatusCode::INTERNAL_SERVER_ERROR, "{path}: {text}");
        assert!(text.contains("the engine stopped before the request was complete"), "{path}: {text}");
        let mut body = body;
        body["stream"] = json!(true);
        let (s, text) = post(&app, path, body).await;
        assert_eq!(s, StatusCode::OK, "{path}, streamed: {text}");
        assert!(text.contains("the engine stopped before the request was complete"), "{path}, streamed: {text}");
        for complete in ["\"finish_reason\":\"length\"", "\"message_stop\"", "\"response.completed\"", "\"response.incomplete\""] {
            assert!(!text.contains(complete), "{path}, streamed: {complete} in {text}");
        }
    }
}

#[tokio::test]
async fn top_p_is_checked_and_zero_keeps_the_best_token() {
    let Some((app, engine)) = server(true) else { return };
    let ask = |p: Value| json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1, "top_p": p});
    for (given, least, most) in [(json!(0), 1e-7, 1e-5), (json!(1e-9), 1e-7, 1e-5), (json!(0.5), 0.5, 0.5), (json!(1), 1.0, 1.0)] {
        let (s, text) = post(&app, "/v1/chat/completions", ask(given.clone())).await;
        assert_eq!(s, StatusCode::OK, "top_p {given}: {text}");
        let got = *engine.top_p.lock().unwrap().last().unwrap();
        assert!((least..=most).contains(&got), "top_p {given} reached the engine as {got}");
    }
    let before = engine.top_p.lock().unwrap().len();
    for bad in [json!(-0.1), json!(1.5)] {
        let (s, text) = post(&app, "/v1/chat/completions", ask(bad.clone())).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "top_p {bad}: {text}");
        assert!(text.contains("top_p must be a number from 0 to 1"), "{text}");
    }
    assert_eq!(engine.top_p.lock().unwrap().len(), before, "a refused request reached the engine");
}
