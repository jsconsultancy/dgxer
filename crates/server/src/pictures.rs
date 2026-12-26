//! Pictures on their way from a request to the engine.
//!
//! The routes decode a picture once, before they submit the request, and hand the engine its resized pixels, 3 bytes
//! each. The patches, which are larger, are made for one picture at a time when the vision tower takes it. All pictures
//! that wait for the tower share one [`HostBudget`].
//!
//! The engine keeps the finished rows of recent pictures. [`PictureIndex`] says which: a route that finds a picture there
//! takes a [`Hold`], skips the decode, and the engine does not drop those rows while the hold lives.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// Pictures that the vision tower began to read, in this process. A picture whose rows the engine still has is not counted.
pub static PICTURES_READ_TOTAL: AtomicU64 = AtomicU64::new(0);

/// The `/metrics` lines of a server with a vision tower.
pub fn metrics_text() -> String {
    format!(
        "# HELP dgx_pictures_read_total Pictures that the vision tower read. A picture whose result is still kept is not read again.\n\
         # TYPE dgx_pictures_read_total counter\ndgx_pictures_read_total {}\n",
        PICTURES_READ_TOTAL.load(Ordering::Relaxed)
    )
}

/// What a picture's rows depend on: the bytes as sent, and the size in tokens. One server resizes by one rule, so equal
/// ids mean equal pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PictureId {
    /// SHA-256 of the encoded picture ([`crate::vision::MediaSpan::digest`]).
    pub digest: [u8; 32],
    /// Height and width in tokens.
    pub h: u32,
    pub w: u32,
}

/// A picture of a request: its `h * w` tokens stand in the prompt from `start` on.
#[derive(Debug)]
pub struct PictureInput {
    pub start: usize,
    pub id: PictureId,
    pub pixels: Pixels,
}

impl PictureInput {
    pub fn tokens(&self) -> usize {
        self.id.h as usize * self.id.w as usize
    }
}

#[derive(Debug)]
pub enum Pixels {
    /// The engine has this picture's rows and keeps them while the hold lives.
    Held(Hold),
    /// The upright, resized picture: `32 h` rows of `32 w` RGB pixels, and its share of the host memory.
    New(Vec<u8>, Arc<HostBytes>),
}

/// Keeps a picture's rows in the engine. Cloned only under the index's lock, so [`PictureIndex::evict`] cannot miss one.
#[derive(Debug)]
pub struct Hold(Arc<()>);

impl Hold {
    /// Nothing else holds these rows. Final once [`PictureIndex::forget`] has taken them out of the index.
    pub fn alone(&self) -> bool {
        Arc::strong_count(&self.0) == 1
    }
}

/// Which pictures' rows the engine has. The engine writes it, the routes ask it.
#[derive(Debug, Default)]
pub struct PictureIndex(Mutex<HashMap<PictureId, Arc<()>>>);

impl PictureIndex {
    fn map(&self) -> MutexGuard<'_, HashMap<PictureId, Arc<()>>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The engine has the rows of `id` now, or it had them already.
    pub fn insert(&self, id: PictureId) -> Hold {
        Hold(self.map().entry(id).or_default().clone())
    }

    /// Keeps the rows of `id`, if the engine has them.
    pub fn hold(&self, id: &PictureId) -> Option<Hold> {
        self.map().get(id).map(|t| Hold(t.clone()))
    }

    /// Takes `id` out if nothing holds it. True: the engine may drop its rows.
    pub fn evict(&self, id: &PictureId) -> bool {
        let mut m = self.map();
        let free = m.get(id).is_some_and(|t| Arc::strong_count(t) == 1);
        if free {
            m.remove(id);
        }
        free
    }

    /// The engine has the rows of `id`. This keeps nothing: they can be gone a moment later.
    pub fn contains(&self, id: &PictureId) -> bool {
        self.map().contains_key(id)
    }

    /// Whether something other than the index holds the rows of `id`.
    pub fn is_held(&self, id: &PictureId) -> bool {
        self.map().get(id).is_some_and(|t| Arc::strong_count(t) > 1)
    }

    /// Takes `id` out, held or not: nobody new gets its rows. The engine may reuse them when the returned hold is
    /// [`alone`](Hold::alone).
    pub fn forget(&self, id: &PictureId) -> Option<Hold> {
        self.map().remove(id).map(Hold)
    }
}

/// A budget of host memory, handed out first come, first served. The server has one for the decoded pictures that wait
/// for the vision tower, and each [`DecodePool`](crate::pixels::DecodePool) one for the decodes that run.
#[derive(Clone, Debug)]
pub struct HostBudget {
    free: Arc<Semaphore>,
    /// In [`HostBudget::UNIT`]s.
    total: u32,
}

/// A request's share of a [`HostBudget`], given back on drop.
#[derive(Debug)]
pub struct HostBytes(#[allow(dead_code)] OwnedSemaphorePermit);

impl HostBudget {
    const UNIT: u64 = 64 << 10;

    pub fn new(bytes: u64) -> Self {
        let total = u32::try_from((bytes / Self::UNIT).max(1)).unwrap_or(u32::MAX).min(Semaphore::MAX_PERMITS as u32);
        Self { free: Arc::new(Semaphore::new(total as usize)), total }
    }

    /// For tests: the size of the whole budget, to the unit below.
    #[doc(hidden)]
    pub fn total_bytes(&self) -> u64 {
        u64::from(self.total) * Self::UNIT
    }

    /// `bytes` of the budget, waiting up to `wait` for them. A caller takes all it needs from a budget at once (a request
    /// the share of all its pictures), so two of them never wait for each other. More than the whole budget is all of it,
    /// and that caller runs alone. None: no room in time.
    pub async fn take(&self, bytes: u64, wait: Duration) -> Option<Arc<HostBytes>> {
        let n = u32::try_from(bytes.div_ceil(Self::UNIT)).unwrap_or(u32::MAX).clamp(1, self.total);
        let permit = tokio::time::timeout(wait, self.free.clone().acquire_many_owned(n)).await.ok()?.ok()?;
        Some(Arc::new(HostBytes(permit)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(k: u8) -> PictureId {
        PictureId { digest: [k; 32], h: 8, w: 8 }
    }

    #[test]
    fn held_rows_are_not_dropped() {
        let ix = PictureIndex::default();
        assert!(ix.hold(&id(1)).is_none() && !ix.evict(&id(1)));
        let engine = ix.insert(id(1));
        let request = ix.hold(&id(1)).unwrap();
        drop(engine);
        assert!(!ix.evict(&id(1)), "the request still holds it");
        drop(request);
        assert!(ix.evict(&id(1)));
        assert!(ix.hold(&id(1)).is_none());
        // Forgotten while a request holds it: gone for everyone else, and free when that request is done.
        let request = ix.insert(id(3));
        let last = ix.forget(&id(3)).unwrap();
        assert!(ix.hold(&id(3)).is_none() && !last.alone());
        drop(request);
        assert!(last.alone());
        // The same bytes at another size are another picture.
        let _a = ix.insert(id(2));
        assert!(ix.hold(&PictureId { h: 4, w: 16, ..id(2) }).is_none());
    }

    #[tokio::test]
    async fn the_budget_bounds_what_waits() {
        const MB: u64 = 1 << 20;
        let (b, wait) = (HostBudget::new(4 * MB), Duration::from_millis(20));
        let first = b.take(3 * MB, wait).await.unwrap();
        assert!(b.take(2 * MB, wait).await.is_none(), "no room within the wait");
        let second = b.take(MB, wait).await.unwrap();
        drop((first, second));
        // Larger than the whole budget: it runs, alone.
        let big = b.take(100 * MB, wait).await.unwrap();
        assert!(b.take(1, wait).await.is_none());
        drop(big);
        assert!(b.take(4 * MB, wait).await.is_some());
    }
}
