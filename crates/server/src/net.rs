//! The listening socket of both server binaries, and what every accepted connection is set to.

use std::io;
use std::time::Duration;

use axum::serve::{ListenerExt as _, TapIo};
use socket2::{SockRef, TcpKeepalive};
use tokio::net::{TcpListener, TcpStream};

/// A client whose system answers nothing for this long is gone: its connection closes, and with it the request. A client
/// that waits for its answer is not: its system answers the keepalive probes, however long the request takes. A client that
/// stops reading for this long can lose its connection too, once the connection's buffers are full.
pub const GONE_AFTER: Duration = Duration::from_secs(300);
/// A connection without traffic is asked for a sign of life after this time, and then again at each [`KEEPALIVE_EVERY`].
const KEEPALIVE_AFTER: Duration = Duration::from_secs(30);
const KEEPALIVE_EVERY: Duration = Duration::from_secs(10);
/// Probes without an answer that make [`GONE_AFTER`].
const KEEPALIVE_PROBES: u32 = ((GONE_AFTER.as_secs() - KEEPALIVE_AFTER.as_secs()) / KEEPALIVE_EVERY.as_secs()) as u32;

/// Binds `host`:`port` for `axum::serve`; each connection is set up with [`connection`].
pub async fn listen(host: &str, port: u16) -> io::Result<TapIo<TcpListener, fn(&mut TcpStream)>> {
    Ok(TcpListener::bind((host, port)).await?.tap_io(connection as fn(&mut TcpStream)))
}

/// Sends each token's bytes at once instead of holding them for the acknowledgement of the bytes before, and notices a
/// client that is gone without a word: by its missing acknowledgements while there is something to send, else by
/// keepalive. A setting that fails is left as the system has it: the connection works without it.
fn connection(s: &mut TcpStream) {
    let _ = s.set_nodelay(true);
    let s = SockRef::from(&*s);
    let _ = s.set_tcp_keepalive(&TcpKeepalive::new().with_time(KEEPALIVE_AFTER).with_interval(KEEPALIVE_EVERY).with_retries(KEEPALIVE_PROBES));
    let _ = s.set_tcp_user_timeout(Some(GONE_AFTER));
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::serve::Listener as _;

    #[tokio::test]
    async fn an_accepted_connection_sends_at_once_and_notices_a_lost_client() {
        let mut l = listen("127.0.0.1", 0).await.unwrap();
        let addr = l.local_addr().unwrap();
        let (_client, (s, _)) = tokio::join!(TcpStream::connect(addr), l.accept());
        assert!(s.nodelay().unwrap());
        let s = SockRef::from(&s);
        assert!(s.keepalive().unwrap());
        assert_eq!((s.tcp_keepalive_time().unwrap(), s.tcp_keepalive_interval().unwrap(), s.tcp_keepalive_retries().unwrap()), (KEEPALIVE_AFTER, KEEPALIVE_EVERY, KEEPALIVE_PROBES));
        assert_eq!(s.tcp_user_timeout().unwrap(), Some(GONE_AFTER));
    }
}
