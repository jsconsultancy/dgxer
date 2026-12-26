//! What the server does when the engine stops making progress without any error: a GPU round that never ends, or a
//! worker that never comes back from a CUDA call. Nothing in the process can end such a call. The watch is a thread
//! that is independent of the worker. It makes `/health` unhealthy after [`UNHEALTHY`] and ends the process after
//! [`LIMIT`], for a supervisor (systemd, `docker --restart`) to restart it.
//!
//! Progress is something the GPU has finished: the worker records an event on the stream, and counts one beat when a
//! later look finds it done (`Worker::beat`). A loop that only spins therefore gives no beat. An idle worker, one with
//! no request, has nothing to finish and is never hung.

use std::sync::Weak;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use crate::Counts;

/// The time without progress after which the process exits. The longest healthy pass is far below it, near 10 s.
pub(crate) const LIMIT: Duration = Duration::from_secs(120);
/// The time without progress after which `/health` is unhealthy.
pub(crate) const UNHEALTHY: Duration = Duration::from_secs(60);
/// How often the watch looks.
const POLL: Duration = Duration::from_secs(1);

/// What the worker tells the watch.
#[derive(Default)]
pub(crate) struct Progress {
    /// Counts the times that the GPU has finished what the worker last marked.
    beats: AtomicU64,
    /// The worker has work: false while it waits for a request.
    working: AtomicBool,
    /// Seconds without progress, as the watch counts them.
    stuck_s: AtomicU64,
}

impl Progress {
    pub(crate) fn beat(&self) {
        self.beats.fetch_add(1, Ordering::Relaxed);
    }

    /// The worker starts (true) or stops (false) having work. Both count as progress.
    pub(crate) fn working(&self, on: bool) {
        self.beat();
        self.working.store(on, Ordering::Relaxed);
    }

    /// The seconds without progress, once they are enough to call the server unhealthy.
    pub(crate) fn stuck(&self) -> Option<u64> {
        Some(self.stuck_s.load(Ordering::Relaxed)).filter(|&s| s >= UNHEALTHY.as_secs())
    }
}

/// The watch's own count of the time without progress. It adds up its looks, not the clock: a process that was stopped
/// and continued, or a machine that slept, has not hung.
#[derive(Default)]
struct Watch {
    beats: u64,
    stuck: Duration,
}

impl Watch {
    /// One look, [`POLL`] after the last one. Returns the time without progress.
    fn look(&mut self, p: &Progress) -> Duration {
        let beats = p.beats.load(Ordering::Relaxed);
        if beats != self.beats || !p.working.load(Ordering::Relaxed) {
            (self.beats, self.stuck) = (beats, Duration::ZERO);
        } else {
            self.stuck += POLL;
        }
        p.stuck_s.store(self.stuck.as_secs(), Ordering::Relaxed);
        self.stuck
    }
}

/// Starts the watch. It ends by itself once the engine is gone. `exit` is `std::process::exit` in the server.
pub(crate) fn spawn(counts: Weak<Counts>, exit: impl Fn(i32) + Send + 'static) -> std::io::Result<std::thread::JoinHandle<()>> {
    std::thread::Builder::new().name("hang-watch".into()).spawn(move || {
        let mut w = Watch::default();
        loop {
            std::thread::sleep(POLL);
            let Some(c) = counts.upgrade() else { return };
            if w.look(&c.progress) >= LIMIT {
                let code = crate::EXIT_WORKER_STOPPED;
                crate::log::say_aside(format!("dgx-engine: no GPU work has finished for {} s; exiting with code {code}", LIMIT.as_secs()));
                // A moment for the line.
                std::thread::sleep(Duration::from_millis(50));
                exit(code);
                return;
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn looks(w: &mut Watch, p: &Progress, n: u64) -> Duration {
        (0..n).map(|_| w.look(p)).last().unwrap()
    }

    #[test]
    fn only_a_worker_with_work_and_no_progress_is_stuck() {
        let (mut w, p) = (Watch::default(), Progress::default());
        assert_eq!(looks(&mut w, &p, 1000), Duration::ZERO, "idle");
        p.working(true);
        assert_eq!(looks(&mut w, &p, 1), Duration::ZERO, "the look that sees the change");
        assert_eq!(looks(&mut w, &p, 59), Duration::from_secs(59));
        assert_eq!(p.stuck(), None);
        assert_eq!(looks(&mut w, &p, 1), Duration::from_secs(60));
        assert_eq!(p.stuck(), Some(60));
        p.beat();
        assert_eq!(looks(&mut w, &p, 1), Duration::ZERO, "progress");
        assert_eq!(p.stuck(), None);
        assert!(looks(&mut w, &p, LIMIT.as_secs()) >= LIMIT);
        p.working(false);
        assert_eq!(looks(&mut w, &p, 1000), Duration::ZERO, "idle again");
    }

    #[test]
    fn the_watch_ends_with_the_engine() {
        let c = std::sync::Arc::new(Counts::default());
        let h = spawn(std::sync::Arc::downgrade(&c), |_| panic!("no exit")).unwrap();
        drop(c);
        h.join().unwrap();
    }
}
