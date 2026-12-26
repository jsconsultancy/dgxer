//! Prints the prompt ids of chat requests with pictures, rendered as the chat route renders them with image input on.
//!
//! Usage: qwen4_picture_ids CHECKPOINT REQUESTS
//!
//! CHECKPOINT is a model folder (tokenizer, template, configs). REQUESTS is a JSON file holding a list of
//! `{"name": ..., "body": ...}`, each body a chat request whose pictures are data URIs. One JSON line per request goes
//! to stdout: `{"name", "ids", "pictures": [[offset, tokens], ...]}`, the offset being that of the picture's first
//! `<|image_pad|>` id. A request the server refuses gives `{"name", "error"}` and exit code 1. Each body is written
//! out again from the parsed file, so an integer beyond 64 bits would arrive as a float.
//!
//! Build with the model the checkpoint belongs to, for example `DGX_MODEL=qwen4`.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use dgx_server::mock::MockMode;
use dgx_server::tokenizer::Tokenizer;
use dgx_server::vision::VisionConfig;
use serde_json::{json, Value};

#[derive(serde::Deserialize)]
struct Request {
    name: String,
    body: Value,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [ckpt, requests] = args.as_slice() else { anyhow::bail!("usage: qwen4_picture_ids CHECKPOINT REQUESTS") };
    let ckpt = Path::new(ckpt);
    let text = std::fs::read(requests).with_context(|| format!("reading {requests}"))?;
    let requests: Vec<Request> = serde_json::from_slice(&text).with_context(|| format!("reading {requests}"))?;

    // Nothing generates: the engine is there because the server state needs one.
    let tok = Tokenizer::from_file(&ckpt.join("tokenizer.json"))?;
    let engine = dgx_server::mock_engine(&tok, MockMode::Script(Arc::new(|_: &[u32]| Vec::new())), Duration::ZERO)?;
    let vision = VisionConfig { enabled: true, ..VisionConfig::default() };
    let st = dgx_server::app_state_with_vision(ckpt, engine, "m", 1 << 20, vision)?;

    let mut refused = 0;
    for request in requests {
        let raw = serde_json::to_vec(&request.body)?;
        match dgx_server::api::chat_prompt_with_pictures(&st, &raw) {
            Ok((ids, pictures)) => println!("{}", json!({ "name": request.name, "ids": ids, "pictures": pictures })),
            Err(error) => {
                refused += 1;
                println!("{}", json!({ "name": request.name, "error": error }));
            }
        }
    }
    anyhow::ensure!(refused == 0, "{refused} requests were refused");
    Ok(())
}
