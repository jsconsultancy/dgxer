//! API-key authentication (`dgx-serve --api-key KEY | --api-key-file PATH`).
//!
//! With a key configured, every route but `/health` requires it, as
//! `Authorization: Bearer <key>` (OpenAI clients) or `x-api-key: <key>`
//! (Anthropic clients). A missing or wrong key gets HTTP 401 with the OpenAI
//! error body, or the Anthropic envelope under `/v1/messages`. The key is
//! compared in constant time and never logged.
//!
//! Without a key, [`guard`] lets a request through when its `Host` is an IP
//! address, `localhost`, the machine's own name, that name's `.local` form or
//! a name of the setting `allowed_hosts`. Any other name gets HTTP 403.

use std::path::Path;
use std::sync::Arc;

use anyhow::Context;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::{Json, Router};
use serde_json::json;

/// The key from `--api-key-file` (its contents, trimmed) if given, else from
/// `--api-key`; None when neither is given. An empty key is an error.
pub fn load_api_key(key: Option<String>, file: Option<&Path>) -> anyhow::Result<Option<String>> {
    let k = match (file, key) {
        (Some(p), _) => std::fs::read_to_string(p).with_context(|| format!("reading the API key file {}", p.display()))?.trim().to_string(),
        (None, Some(k)) => k.trim().to_string(),
        (None, None) => return Ok(None),
    };
    anyhow::ensure!(!k.is_empty(), "the API key is empty");
    Ok(Some(k))
}

/// `app` behind the key check when `key` is Some; `app` unchanged otherwise.
pub fn protect(app: Router, key: Option<String>) -> Router {
    match key {
        Some(k) => app.layer(middleware::from_fn_with_state(Arc::<str>::from(k), require_key)),
        None => app,
    }
}

/// `app` behind the key check when `key` is Some, else behind the host check with `hosts`. A server with a key needs no
/// host check: a web page of another site does not have the key.
pub fn guard(app: Router, key: Option<String>, hosts: HostNames) -> Router {
    match key {
        Some(k) => protect(app, Some(k)),
        None => app.layer(middleware::from_fn_with_state(Arc::new(hosts), require_host)),
    }
}

/// The names under which a server without a key answers, besides `localhost` and every IP address. A web page can make
/// its own name point to this machine's address and then send requests from a browser on this network. Such a request
/// carries the page's name in `Host`, so a name that is not known here is refused.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostNames(Vec<String>);

impl HostNames {
    /// The machine's name `own`, its `.local` name, the address `bound` that the server binds (it may be a name), and the
    /// names of the setting `allowed_hosts`.
    pub fn new(own: Option<&str>, bound: &str, allowed: &str) -> Result<Self, String> {
        let mut names = parse_allowed_hosts(allowed)?;
        names.extend(Some(plain_name(bound)).filter(|n| !n.is_empty()));
        if let Some(own) = own.map(plain_name).filter(|n| !n.is_empty()) {
            names.push(format!("{}.local", own.split('.').next().unwrap_or(&own)));
            names.push(own);
        }
        Ok(Self(names))
    }

    /// Whether the value of a `Host` header, with or without a port, names this server.
    fn accepts(&self, host: &str) -> bool {
        let Ok(a) = host.trim().parse::<axum::http::uri::Authority>() else { return false };
        // `Authority` keeps the brackets of an IPv6 address and drops a port. A user name before an `@` is no part of a Host.
        if a.as_str().contains('@') {
            return false;
        }
        let h = a.host();
        if let Some(v6) = h.strip_prefix('[').and_then(|h| h.strip_suffix(']')) {
            return v6.parse::<std::net::Ipv6Addr>().is_ok();
        }
        let h = plain_name(h);
        h == "localhost" || h.parse::<std::net::Ipv4Addr>().is_ok() || self.0.contains(&h)
    }
}

/// A host name for comparison: lower case, without spaces around it and without the dot that may end a full name.
fn plain_name(n: &str) -> String {
    let n = n.trim();
    n.strip_suffix('.').unwrap_or(n).to_ascii_lowercase()
}

/// The names of the setting `allowed_hosts`: separated by commas, without scheme, port or path.
pub fn parse_allowed_hosts(v: &str) -> Result<Vec<String>, String> {
    v.split(',')
        .map(plain_name)
        .filter(|n| !n.is_empty())
        .map(|n| {
            let ok = n.split('.').all(|l| !l.is_empty() && l.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'));
            if ok { Ok(n) } else { Err(format!("{n:?} is not a host name: give names separated by commas, without http://, port or path")) }
        })
        .collect()
}

/// This machine's host name, as the kernel has it.
pub fn own_host_name() -> Option<String> {
    std::fs::read_to_string("/proc/sys/kernel/hostname").ok()
}

async fn require_host(State(hosts): State<Arc<HostNames>>, req: Request, next: Next) -> Response {
    // HTTP/1.1 carries the name in `Host`, HTTP/2 in the URI. Every name that is there must be known. A request with none
    // cannot come from a browser.
    let headers = req.headers().get_all(header::HOST).iter().map(|v| v.to_str().unwrap_or(""));
    let bad = headers.chain(req.uri().authority().map(|a| a.as_str())).find(|h| !hosts.accepts(h)).map(str::to_string);
    match bad {
        None => next.run(req).await,
        Some(h) => unknown_host(req.uri().path(), &h),
    }
}

fn unknown_host(path: &str, host: &str) -> Response {
    let host: String = host.chars().take(100).collect();
    let message = format!(
        "This server has no API key and does not know the host name {host:?}. Use its IP address, add the name to the setting \
         allowed_hosts (--allowed-hosts NAME,...), or start the server with an API key."
    );
    let body = if path.starts_with("/v1/messages") {
        json!({"type": "error", "error": {"type": "permission_error", "message": message}})
    } else {
        json!({"error": {"message": message, "type": "PermissionDeniedError", "param": null, "code": 403}})
    };
    (StatusCode::FORBIDDEN, Json(body)).into_response()
}

async fn require_key(State(key): State<Arc<str>>, req: Request, next: Next) -> Response {
    let ok = req.uri().path() == "/health" || presented(req.headers()).iter().any(|k| ct_eq(k.as_bytes(), key.as_bytes()));
    if ok {
        return next.run(req).await;
    }
    unauthorized(req.uri().path())
}

/// The keys a request presents: the `Authorization: Bearer` token and the
/// `x-api-key` header, each if present.
fn presented(h: &HeaderMap) -> Vec<&str> {
    let mut out = Vec::new();
    if let Some(v) = h.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) {
        let v = v.trim();
        if v.get(..7).is_some_and(|s| s.eq_ignore_ascii_case("bearer ")) {
            out.push(v[7..].trim());
        }
    }
    if let Some(v) = h.get("x-api-key").and_then(|v| v.to_str().ok()) {
        out.push(v.trim());
    }
    out
}

/// Equality whose time depends on the lengths only, not on where the bytes differ.
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = (a.len() ^ b.len()) as u64;
    for i in 0..a.len().max(b.len()) {
        diff |= u64::from(a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0));
    }
    std::hint::black_box(diff) == 0
}

fn unauthorized(path: &str) -> Response {
    let body = if path.starts_with("/v1/messages") {
        json!({"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}})
    } else {
        json!({"error": {"message": "Invalid or missing API key: send Authorization: Bearer <key> or x-api-key: <key>.",
                         "type": "AuthenticationError", "param": null, "code": 401}})
    };
    (StatusCode::UNAUTHORIZED, [(header::WWW_AUTHENTICATE, "Bearer")], Json(body)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ct_eq_compares_whole_keys() {
        assert!(ct_eq(b"secret", b"secret"));
        assert!(!ct_eq(b"secret", b"secreT"));
        assert!(!ct_eq(b"secret", b"secret2"));
        assert!(!ct_eq(b"", b"x"));
    }

    #[test]
    fn a_server_without_a_key_knows_its_names() {
        let h = HostNames::new(Some("Spark-12ab\n"), "0.0.0.0", "gateway.example, Models").unwrap();
        for ok in [
            "localhost", "LOCALHOST:8011", "localhost.", "127.0.0.1:8011", "192.168.1.20", "[::1]:8011", "[fe80::1]", "spark-12ab:8011",
            "spark-12ab.local", "Spark-12ab.Local.:80", "gateway.example:443", "models",
        ] {
            assert!(h.accepts(ok), "{ok}");
        }
        for bad in [
            "", "other.example", "other.example:8011", "spark-12ab.example", "spark-12ab.local.example", "127.0.0.1.example", "localhost.example",
            "x.gateway.example", "127.0.0.1@other.example", "localhost@other.example:80", "[::1", "a b",
        ] {
            assert!(!h.accepts(bad), "{bad}");
        }
        // A full host name: itself and the first label's .local name, not the first label alone.
        let h = HostNames::new(Some("spark.lan"), "::", "").unwrap();
        assert!(h.accepts("spark.lan") && h.accepts("spark.local") && !h.accepts("spark"));
        // The name in the setting `host`: dgxer itself asks /health under it.
        let h = HostNames::new(None, "Models.lan", "").unwrap();
        assert!(h.accepts("models.lan:8011") && !h.accepts("spark"));
        assert!(!HostNames::new(Some("\n"), "", "").unwrap().accepts(".local"));
        for bad in ["http://gateway.example", "gateway.example:80", "a/b", "*", "a..b"] {
            assert!(parse_allowed_hosts(bad).is_err(), "{bad}");
        }
        assert_eq!(parse_allowed_hosts(" , ").unwrap(), Vec::<String>::new());
    }

    #[test]
    fn bearer_and_x_api_key_are_read() {
        let mut h = HeaderMap::new();
        h.insert(header::AUTHORIZATION, "bearer  k1 ".parse().unwrap());
        h.insert("x-api-key", "k2".parse().unwrap());
        assert_eq!(presented(&h), vec!["k1", "k2"]);
        let mut h = HeaderMap::new();
        h.insert(header::AUTHORIZATION, "Basic k1".parse().unwrap());
        assert!(presented(&h).is_empty());
    }
}
