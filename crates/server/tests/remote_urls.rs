//! Remote picture URLs are off: with image input on, an `http(s)` URL is a 400 that says to send
//! the picture as a `data:` URI, and the server opens no connection to it. One test for each route.
//!
//! Each URL points at a listener of the test, which must have no connection waiting at the end.
//! The server also links no HTTP client. Like tests/vision.rs these need the checkpoint's
//! tokenizer and chat template; without them each test returns early.

use std::io::ErrorKind;
use std::net::{TcpListener, TcpStream};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use dgx_server::mock::MockMode;
use dgx_server::tokenizer::Tokenizer;
use dgx_server::vision::{REMOTE_DISABLED, VisionConfig};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

/// What every refusal must tell the client to send instead.
const ADVICE: &str = "data:image/<type>;base64,<data>";

/// A server with image input on, or `None` without the checkpoint's files.
fn server() -> Option<axum::Router> {
    let Some(d) = dgx_model::default_checkpoint_dir().filter(|d| d.join("tokenizer.json").exists()) else {
        eprintln!("skipped: no checkpoint");
        return None;
    };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let engine = dgx_server::mock_engine(&tok, MockMode::Echo { eos_after_echo: true }, Duration::ZERO).unwrap();
    let vision = VisionConfig { enabled: true, ..VisionConfig::default() };
    let state = dgx_server::app_state_with_vision(&d, engine, "qwen3.8-flash-next", 262_144, vision).unwrap();
    Some(dgx_server::api::router(state))
}

async fn post(app: &axum::Router, path: &str, body: &Value) -> (StatusCode, Value) {
    let req = Request::post(path).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&bytes).unwrap_or_else(|_| json!({"raw": String::from_utf8_lossy(&bytes)})))
}

/// A listener that nothing should reach, and URLs that name it: the `http(s)` ones, which get
/// [`REMOTE_DISABLED`], then others, which are refused as no `data:` URI.
struct Trap {
    listener: TcpListener,
    remote: Vec<String>,
    other: Vec<String>,
}

impl Trap {
    fn new() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let at = listener.local_addr().unwrap();
        let port = at.port();
        let remote = vec![
            format!("http://{at}/a.png"),
            format!("https://{at}/a.png"),
            format!("HTTP://{at}/a.png"),
            format!("http://localhost:{port}/a.png"),
        ];
        let other = vec![format!("//{at}/a.png"), format!("ftp://{at}/a.png"), format!(" http://{at}/a.png")];
        Self { listener, remote, other }
    }

    /// Every URL with the text its refusal must hold.
    fn urls(&self) -> Vec<(&str, &str)> {
        let remote = self.remote.iter().map(|u| (u.as_str(), REMOTE_DISABLED));
        remote.chain(self.other.iter().map(|u| (u.as_str(), "must be inline data:"))).collect()
    }

    async fn assert_untouched(&self) {
        // A fetch left running after its response would have connected by now.
        tokio::time::sleep(Duration::from_millis(200)).await;
        match self.listener.accept() {
            Err(e) if e.kind() == ErrorKind::WouldBlock => {}
            other => panic!("the server connected to a picture's URL: {other:?}"),
        }
        // The listener does see a connection when there is one.
        let _control = TcpStream::connect(self.listener.local_addr().unwrap()).unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(self.listener.accept().is_ok(), "the listener missed a connection");
    }
}

/// Posts `body` to `path` and checks the 400 and its message.
async fn refused(app: &axum::Router, path: &str, body: &Value, needle: &str) {
    let (status, r) = post(app, path, body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{path} {body}: {r}");
    let message = r["error"]["message"].as_str().unwrap_or_default();
    assert!(message.contains(needle) && message.contains(ADVICE), "{path} {body}: {r}");
}

#[tokio::test]
async fn chat_completions_refuses_a_remote_picture_url() {
    let Some(app) = server() else { return };
    assert!(REMOTE_DISABLED.contains(ADVICE));
    let trap = Trap::new();
    for (url, needle) in trap.urls() {
        let parts = [
            json!({"type": "image_url", "image_url": {"url": url}}),
            json!({"type": "image_url", "image_url": url}),
            json!({"type": "input_image", "image_url": url}),
            json!({"type": "image", "image": url}),
        ];
        for part in parts {
            for stream in [false, true] {
                let body = json!({"model": "m", "max_tokens": 5, "stream": stream, "messages": [{"role": "user", "content": [part]}]});
                refused(&app, "/v1/chat/completions", &body, needle).await;
            }
        }
        let tool = json!({"model": "m", "max_tokens": 5, "messages": [
            {"role": "user", "content": "Take a screenshot."},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "shot", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": [{"type": "image_url", "image_url": {"url": url}}]}]});
        refused(&app, "/v1/chat/completions", &tool, needle).await;
        refused(&app, "/tokenize", &tool, needle).await;
    }
    trap.assert_untouched().await;
}

#[tokio::test]
async fn messages_refuses_a_remote_picture_url() {
    let Some(app) = server() else { return };
    let trap = Trap::new();
    for (url, needle) in trap.urls() {
        let image = json!({"type": "image", "source": {"type": "url", "url": url}});
        let user = json!({"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": [image]}]});
        let tool = json!({"model": "m", "max_tokens": 5,
            "tools": [{"name": "shot", "input_schema": {"type": "object", "properties": {}}}],
            "messages": [
                {"role": "user", "content": "Take a screenshot."},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "shot", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [image]}]}]});
        for path in ["/v1/messages", "/v1/messages/count_tokens"] {
            for body in [&user, &tool] {
                refused(&app, path, body, needle).await;
                let (_, r) = post(&app, path, body).await;
                assert_eq!((&r["type"], &r["error"]["type"]), (&json!("error"), &json!("invalid_request_error")), "{r}");
            }
        }
    }
    trap.assert_untouched().await;
}

#[tokio::test]
async fn responses_refuses_a_remote_picture_url() {
    let Some(app) = server() else { return };
    let trap = Trap::new();
    for (url, needle) in trap.urls() {
        for part in [json!({"type": "input_image", "image_url": url}), json!({"type": "input_image", "image_url": {"url": url}})] {
            let user = json!({"model": "m", "max_output_tokens": 5, "input": [{"role": "user", "content": [part]}]});
            let tool = json!({"model": "m", "max_output_tokens": 5,
                "tools": [{"type": "function", "name": "shot", "parameters": {"type": "object", "properties": {}}}],
                "input": [{"role": "user", "content": "Take a screenshot."},
                          {"type": "function_call", "call_id": "c1", "name": "shot", "arguments": "{}"},
                          {"type": "function_call_output", "call_id": "c1", "output": [part]}]});
            refused(&app, "/v1/responses", &user, needle).await;
            refused(&app, "/v1/responses", &tool, needle).await;
        }
    }
    trap.assert_untouched().await;
}
