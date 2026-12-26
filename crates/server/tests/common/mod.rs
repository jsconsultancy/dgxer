//! What the server tests share: which model a checkpoint is of, and the server state of tests whose requests think
//! only when they ask for it.
#![allow(dead_code)]

use std::path::Path;
use std::sync::Arc;

use dgx_server::api::{AppState, DefaultEffort};
use dgx_server::engine::Engine;
use dgx_server::vision::VisionConfig;
use dgx_server::ModelFiles;
use serde_json::Value;

/// Whether the checkpoint is Qwen4's, by the `model_type` of its `config.json`, which also decides the server's chat
/// format.
pub fn qwen4(ckpt: &Path) -> bool {
    let config: Value = serde_json::from_slice(&std::fs::read(ckpt.join("config.json")).expect("the checkpoint's config.json")).unwrap();
    config["model_type"] == "qwen4_moe"
}

/// The server state of a test written for requests that think only when they ask for it. Qwen3.8 does so by its
/// template settings. Qwen4 does so with the server setting `qwen4_default_effort` "off", which Qwen3.8 does not read.
/// Its built-in value is "high"; tests/qwen4_default_thinking.rs covers that.
pub fn app_state_thinking_off(ckpt: &Path, engine: Arc<dyn Engine>, model_name: &str, max_model_len: usize) -> anyhow::Result<Arc<AppState>> {
    let files = ModelFiles { qwen4_default_effort: DefaultEffort::parse("off").unwrap(), ..ModelFiles::default() };
    dgx_server::app_state_with_files(ckpt, files, engine, model_name, max_model_len, VisionConfig::default())
}
