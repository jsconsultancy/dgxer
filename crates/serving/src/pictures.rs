//! Pictures in the worker: which encoder rows the engine has, and when the vision tower runs.
//!
//! A request with a new picture waits in a queue of its own until the tower has made its rows. Then it joins the requests
//! that wait for a lane, like one without pictures. Other requests go on in the meantime.
//!
//! The tower shares the engine's stream with the decode rounds. A queued round needs the host for its rows of the n-gram
//! table, so the host must never block (`dgx_engine`'s staging.rs). Hence [`Sight::advance`] waits for nothing, and it
//! keeps few launches queued: one step while anything decodes or a prompt is read, else [`IDLE_STEPS`] in each of two
//! batches. The worker calls it once per pass of its loop, with at most one round queued.
//!
//! [`Store`] shares out the engine's fixed number of rows. A picture's rows may lie in several parts. Rows stay after their
//! request, for the next request with the same picture, until others need the room. The oldest unused ones go first.
//! Everything that reads or writes rows is ordered on the one stream, so a part can be given to a new picture while work
//! that reads the old one is still queued.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, mpsc};

use tokio::sync::oneshot;

use dgx_engine::media::{LaneMedia, MediaRows, Picture, RopePlan};
use dgx_sched::media_key::{PictureKey, cache_ids};
use dgx_server::engine::EngineEvent;
use dgx_server::pictures::{Hold, HostBytes, PictureId, PictureIndex, PictureInput, Pixels};

/// Steps of the tower in one batch while the GPU has nothing else to do.
const IDLE_STEPS: usize = 4;

/// A part of the store: `n` rows from `row0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Part {
    pub row0: usize,
    pub n: usize,
}

/// The rows that no picture has, as parts that do not touch.
struct Free(BTreeMap<usize, usize>);

impl Free {
    fn left(&self) -> usize {
        self.0.values().sum()
    }

    fn take(&mut self, mut n: usize) -> Vec<Part> {
        let mut out = Vec::new();
        while n > 0 {
            let (row0, len) = self.0.pop_first().expect("the caller compares with left()");
            let k = len.min(n);
            if k < len {
                self.0.insert(row0 + k, len - k);
            }
            out.push(Part { row0, n: k });
            n -= k;
        }
        out
    }

    fn give(&mut self, p: Part) {
        let (mut row0, mut n) = (p.row0, p.n);
        if let Some((&at, &len)) = self.0.range(..row0).next_back()
            && at + len == row0
        {
            self.0.remove(&at);
            (row0, n) = (at, n + len);
        }
        if let Some(len) = self.0.remove(&(row0 + n)) {
            n += len;
        }
        self.0.insert(row0, n);
    }
}

struct Kept {
    at: Vec<Part>,
    used: u64,
}

pub(crate) struct Store {
    rows: usize,
    free: Free,
    kept: HashMap<PictureId, Kept>,
    /// Rows that nobody new may get, until their last request is done.
    leaving: Vec<(Vec<Part>, Hold)>,
    index: Arc<PictureIndex>,
    clock: u64,
}

fn rows_in(at: &[Part]) -> usize {
    at.iter().map(|p| p.n).sum()
}

impl Store {
    pub fn new(rows: usize, index: Arc<PictureIndex>) -> Self {
        Self { rows, free: Free(BTreeMap::from([(0, rows)])), kept: HashMap::new(), leaving: Vec::new(), index, clock: 0 }
    }

    /// The rows of `id`, if the store has them, now used.
    fn get(&mut self, id: &PictureId) -> Option<(Vec<Part>, Hold)> {
        let hold = self.index.hold(id)?;
        self.clock += 1;
        let k = self.kept.get_mut(id)?;
        k.used = self.clock;
        Some((k.at.clone(), hold))
    }

    /// Room for pictures of these sizes, for all of them or for none.
    fn reserve(&mut self, sizes: &[usize]) -> Option<Vec<Vec<Part>>> {
        let need: usize = sizes.iter().sum();
        let (done, leaving): (Vec<_>, Vec<_>) = std::mem::take(&mut self.leaving).into_iter().partition(|(_, h)| h.alone());
        self.leaving = leaving;
        done.into_iter().for_each(|(at, _)| self.give(at));
        let mut old: Vec<(u64, PictureId, usize)> =
            self.kept.iter().filter(|(id, _)| !self.index.is_held(id)).map(|(id, k)| (k.used, *id, rows_in(&k.at))).collect();
        if self.free.left() + old.iter().map(|o| o.2).sum::<usize>() < need {
            return None;
        }
        old.sort_unstable_by_key(|o| o.0);
        for (_, id, _) in old {
            if self.free.left() >= need {
                break;
            }
            // A request can have taken a hold since the look above: then its rows stay.
            if self.index.evict(&id) {
                let k = self.kept.remove(&id).expect("listed above");
                self.give(k.at);
            }
        }
        (self.free.left() >= need).then(|| sizes.iter().map(|&n| self.free.take(n)).collect())
    }

    fn give(&mut self, at: Vec<Part>) {
        at.into_iter().for_each(|p| self.free.give(p));
    }

    /// The rows of `id` are in `at` now.
    fn keep(&mut self, id: PictureId, at: Vec<Part>) -> Hold {
        self.clock += 1;
        let old = self.kept.insert(id, Kept { at, used: self.clock });
        assert!(old.is_none(), "a picture has rows twice");
        self.index.insert(id)
    }

    /// Nobody new gets the rows of `id`: a request with them had a value that is no number.
    pub fn forget(&mut self, id: &PictureId) {
        if let (Some(hold), Some(k)) = (self.index.forget(id), self.kept.remove(id)) {
            self.leaving.push((k.at, hold));
        }
    }

    /// The store's contents cannot be trusted any more, and no request that goes on has rows in it.
    fn clear(&mut self) {
        for id in self.kept.keys() {
            self.index.forget(id);
        }
        self.kept.clear();
        self.leaving.clear();
        self.free = Free(BTreeMap::from([(0, self.rows)]));
    }
}

enum Have {
    /// The rows, and what keeps them (None once the prompt is read).
    Rows(Vec<Part>, Option<Hold>),
    /// The resized pixels and their share of the host memory, and the room for the rows once the request has it.
    Pixels(Vec<u8>, Arc<HostBytes>, Option<Vec<Part>>),
    /// The tower has the pixels.
    Running,
}

struct Pic {
    start: usize,
    id: PictureId,
    have: Have,
}

impl Pic {
    fn tokens(&self) -> usize {
        self.id.h as usize * self.id.w as usize
    }
}

/// The pictures of one request.
pub(crate) struct ReqMedia {
    /// What the prefix cache sees in place of the prompt's ids: two pictures of one size have the same ids.
    pub key: Vec<u32>,
    plan: RopePlan,
    pics: Vec<Pic>,
}

impl ReqMedia {
    /// None: no pictures. The error is the request's last event.
    pub fn new(prompt: &[u32], pictures: Vec<PictureInput>, store: Option<&mut Store>) -> Result<Option<Box<Self>>, EngineEvent> {
        if pictures.is_empty() {
            return Ok(None);
        }
        let fault = |why: String| EngineEvent::Error(format!("the prompt's pictures do not fit it: {why}"));
        let store = store.ok_or_else(|| fault("this engine takes none".into()))?;
        let grid = |p: &PictureInput| (p.start, p.id.h as usize, p.id.w as usize);
        let plan = RopePlan::new(&pictures.iter().map(grid).map(|(start, h, w)| Picture { start, h, w }).collect::<Vec<_>>()).map_err(fault)?;
        if plan.rows.len() >= prompt.len() {
            return Err(fault(format!("one ends at token {} of a prompt of {}", plan.rows.len(), prompt.len())));
        }
        let keys: Vec<PictureKey> = pictures.iter().map(|p| (grid(p), p.id.digest)).map(|((start, h, w), digest)| PictureKey { start, h, w, digest }).collect();
        let mut pics = Vec::with_capacity(pictures.len());
        for p in pictures {
            let have = match p.pixels {
                Pixels::New(rgb, bytes) => {
                    if rgb.len() != 32 * 32 * 3 * p.id.h as usize * p.id.w as usize {
                        return Err(fault(format!("{} bytes of pixels for {} x {} tokens", rgb.len(), p.id.h, p.id.w)));
                    }
                    Have::Pixels(rgb, bytes, None)
                }
                Pixels::Held(hold) => {
                    let gone = || EngineEvent::Unavailable("a picture of this request is no longer in the server's memory; retry".into());
                    let (at, _) = store.get(&p.id).ok_or_else(gone)?;
                    Have::Rows(at, Some(hold))
                }
            };
            pics.push(Pic { start: p.start, id: p.id, have });
        }
        Ok(Some(Box::new(Self { key: cache_ids(prompt, &keys), plan, pics })))
    }

    /// The end of the last picture.
    pub fn end(&self) -> usize {
        self.plan.rows.len()
    }

    /// Every picture has its rows.
    pub fn ready(&self) -> bool {
        self.pics.iter().all(|p| matches!(p.have, Have::Rows(..)))
    }

    /// What the request's lane needs.
    pub fn lane(&self) -> LaneMedia {
        let mut rows = Vec::new();
        for p in &self.pics {
            let Have::Rows(at, _) = &p.have else { unreachable!("the request joined the queue for a lane before its pictures were ready") };
            let mut start = p.start;
            for a in at {
                rows.push(MediaRows { start, n: a.n, row0: a.row0 });
                start += a.n;
            }
        }
        LaneMedia { plan: self.plan.clone(), rows }
    }

    /// The prompt is read: the request needs its rows no more.
    pub fn release(&mut self) {
        for p in &mut self.pics {
            if let Have::Rows(_, hold) = &mut p.have {
                *hold = None;
            }
        }
    }

    pub fn holds_rows(&self) -> bool {
        self.pics.iter().any(|p| matches!(p.have, Have::Rows(_, Some(_)) | Have::Pixels(_, _, Some(_))))
    }

    pub fn ids(&self) -> impl Iterator<Item = &PictureId> {
        self.pics.iter().map(|p| &p.id)
    }
}

/// What [`Sight`] needs from the GPU. Nothing here waits.
pub(crate) trait Tower {
    /// Whether `begin` can start.
    fn ready(&mut self) -> anyhow::Result<bool>;
    /// A picture of `h` x `w` patches, as BF16 bits.
    fn begin(&mut self, patches: &[u16], h: u32, w: u32) -> anyhow::Result<()>;
    /// Queues the run's next step. True while more remain.
    fn step(&mut self) -> anyhow::Result<bool>;
    /// Queues the copy of the finished run's rows from `src` on into the store.
    fn copy(&mut self, src: usize, to: Part) -> anyhow::Result<()>;
    /// Marks the end of a batch of steps.
    fn mark(&mut self) -> anyhow::Result<()>;
    /// The marked batches that the GPU has not finished.
    fn queued(&mut self) -> anyhow::Result<usize>;
    /// Drops the run.
    fn abandon(&mut self);
}

enum Stage {
    /// The helper thread makes the patches and sends them here. A run that ends takes this with it, and then the thread
    /// drops what it has for the run: nothing stays behind for a request that left.
    Patches(oneshot::Receiver<Made>),
    /// They wait for the tower to take them.
    Begin(Vec<u16>),
    Steps,
}

struct Run {
    /// The request, and the picture's place in it.
    req: u64,
    pic: usize,
    id: PictureId,
    at: Vec<Part>,
    /// The picture's host memory stays counted until the tower has the patches.
    bytes: Option<Arc<HostBytes>>,
    stage: Stage,
}

struct Job {
    rgb: Vec<u8>,
    /// The pixels' share of the host memory. The run can end before the thread is done with them.
    bytes: Arc<HostBytes>,
    w: usize,
    h: usize,
    done: oneshot::Sender<Made>,
}

type Made = Result<Vec<u16>, String>;

/// What [`Sight::advance`] found.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Seen {
    /// Go on; the caller may have more to do now.
    Going,
    /// The oldest request's pictures find no room, because others hold rows.
    NoRoom,
    /// This request must end with this message.
    Failed(u64, String),
}

/// The tower's schedule: one picture at a time, for the oldest request that needs one.
pub(crate) struct Sight {
    pub store: Store,
    run: Option<Run>,
    #[cfg(test)]
    runs: u64,
    jobs: mpsc::Sender<Job>,
}

impl Sight {
    /// `patches` turns resized RGB pixels, `w` x `h`, into the tower's BF16 patches. It runs on a thread of its own, because
    /// it takes tens of milliseconds for the largest picture.
    pub fn new(rows: usize, index: Arc<PictureIndex>, patches: fn(&[u8], usize, usize) -> Result<Vec<u16>, String>) -> std::io::Result<Self> {
        let (jobs, todo) = mpsc::channel::<Job>();
        std::thread::Builder::new().name("dgx-patches".into()).spawn(move || {
            for Job { rgb, bytes, w, h, done } in todo {
                // The run has ended.
                if done.is_closed() {
                    continue;
                }
                let made = std::panic::catch_unwind(|| patches(&rgb, w, h)).unwrap_or_else(|_| Err("preparing the picture failed".into()));
                drop(rgb);
                // Without the run this drops the patches here.
                let _ = done.send(made);
                drop(bytes);
            }
        })?;
        Ok(Self {
            store: Store::new(rows, index),
            run: None,
            #[cfg(test)]
            runs: 0,
            jobs,
        })
    }

    /// Whether the tower has a picture.
    #[cfg(test)]
    pub fn busy(&self) -> bool {
        self.run.is_some()
    }

    /// Goes on with the pictures of `queue`, oldest request first. `idle`: nothing decodes and no prompt is read.
    pub fn advance(&mut self, queue: &mut [(u64, &mut ReqMedia)], tower: &mut dyn Tower, idle: bool) -> anyhow::Result<Seen> {
        if self.run.is_none() {
            let Some((req, m)) = queue.iter_mut().find(|(_, m)| !m.ready()) else { return Ok(Seen::Going) };
            if !self.start(*req, m)? {
                return Ok(Seen::NoRoom);
            }
        }
        let Some(run) = self.run.as_mut() else { return Ok(Seen::Going) };
        let (req, h, w) = (run.req, run.id.h, run.id.w);
        if let Stage::Patches(made) = &mut run.stage {
            match made.try_recv() {
                Ok(Ok(p)) => run.stage = Stage::Begin(p),
                Ok(Err(e)) => {
                    self.abandon(req, tower);
                    return Ok(Seen::Failed(req, e));
                }
                Err(oneshot::error::TryRecvError::Empty) => return Ok(Seen::Going),
                Err(oneshot::error::TryRecvError::Closed) => anyhow::bail!("the thread that prepares pictures has ended"),
            }
        }
        if let Stage::Begin(p) = &run.stage {
            if !tower.ready()? {
                return Ok(Seen::Going);
            }
            if let Err(e) = tower.begin(p, 2 * h, 2 * w) {
                self.abandon(req, tower);
                return Ok(Seen::Failed(req, format!("the vision tower refused a picture: {e:#}")));
            }
            run.stage = Stage::Steps;
            run.bytes = None;
        }
        let (batches, steps) = if idle { (2, IDLE_STEPS) } else { (1, 1) };
        if tower.queued()? >= batches {
            return Ok(Seen::Going);
        }
        let mut more = true;
        for _ in 0..steps {
            more = tower.step()?;
            if !more {
                break;
            }
        }
        if !more {
            let run = self.run.take().expect("a run");
            let mut src = 0;
            for &p in &run.at {
                tower.copy(src, p)?;
                src += p.n;
            }
            let hold = self.store.keep(run.id, run.at.clone());
            let (_, m) = queue.iter_mut().find(|(r, _)| *r == run.req).expect("a request that leaves takes its run along (abandon)");
            m.pics[run.pic].have = Have::Rows(run.at, Some(hold));
        }
        tower.mark()?;
        Ok(Seen::Going)
    }

    /// Gives the tower the next picture of a request, or finds that the store has them all by now. False: no room.
    fn start(&mut self, req: u64, m: &mut ReqMedia) -> anyhow::Result<bool> {
        // Another request may have brought a picture in the meantime, or the same request may hold it twice.
        for p in &mut m.pics {
            if let Have::Pixels(_, _, at) = &mut p.have
                && let Some((there, hold)) = self.store.get(&p.id)
            {
                if let Some(at) = at.take() {
                    self.store.give(at);
                }
                p.have = Have::Rows(there, Some(hold));
            }
        }
        // Room for all of them at once: two requests that each wait for the other's rows would wait for ever.
        let mut want: Vec<usize> = Vec::new();
        for (i, p) in m.pics.iter().enumerate() {
            let twin = |q: &Pic| q.id == p.id && matches!(q.have, Have::Pixels(_, _, Some(_)));
            if matches!(p.have, Have::Pixels(_, _, None)) && !want.iter().any(|&j| m.pics[j].id == p.id) && !m.pics.iter().any(twin) {
                want.push(i);
            }
        }
        if !want.is_empty() {
            let Some(room) = self.store.reserve(&want.iter().map(|&i| m.pics[i].tokens()).collect::<Vec<_>>()) else { return Ok(false) };
            for (i, part) in want.into_iter().zip(room) {
                if let Have::Pixels(_, _, at) = &mut m.pics[i].have {
                    *at = Some(part);
                }
            }
        }
        let Some(pic) = m.pics.iter().position(|p| matches!(p.have, Have::Pixels(_, _, Some(_)))) else { return Ok(true) };
        let p = &mut m.pics[pic];
        let Have::Pixels(rgb, bytes, Some(at)) = std::mem::replace(&mut p.have, Have::Running) else { unreachable!() };
        #[cfg(test)]
        {
            self.runs += 1;
        }
        dgx_server::pictures::PICTURES_READ_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (done, made) = oneshot::channel();
        let job = Job { rgb, bytes: bytes.clone(), w: 32 * p.id.w as usize, h: 32 * p.id.h as usize, done };
        anyhow::ensure!(self.jobs.send(job).is_ok(), "the thread that prepares pictures has ended");
        self.run = Some(Run { req, pic, id: p.id, at, bytes: Some(bytes), stage: Stage::Patches(made) });
        Ok(true)
    }

    /// The tower's run ends if it is for `req`.
    fn abandon(&mut self, req: u64, tower: &mut dyn Tower) {
        if let Some(run) = self.run.take_if(|r| r.req == req) {
            if matches!(run.stage, Stage::Steps) {
                tower.abandon();
            }
            self.store.give(run.at);
        }
    }

    /// After a device error: no picture has rows, and none is on its way. Every request with pictures has ended.
    pub fn reset(&mut self, tower: &mut dyn Tower) {
        if self.run.take().is_some_and(|r| matches!(r.stage, Stage::Steps)) {
            tower.abandon();
        }
        self.store.clear();
    }

    /// Request `req` ends before its pictures are ready: its run and its room go back.
    pub fn drop_request(&mut self, req: u64, m: &mut ReqMedia, tower: &mut dyn Tower) {
        self.abandon(req, tower);
        for p in &mut m.pics {
            if let Have::Pixels(_, _, at) = &mut p.have
                && let Some(at) = at.take()
            {
                self.store.give(at);
            }
        }
    }
}

/// Which request must give way when the oldest one that waits for the tower finds no room ([`Seen::NoRoom`]).
/// `reading`: a request that waits for a lane, or whose prompt is read, holds rows, and will give them back. `holds`: for
/// each request that waits for the tower, oldest first, whether it holds rows. None: wait. The room is as large as the
/// context, so a request alone always fits. What is in its way is then a request behind it, or a request that a route
/// still prepares: that one arrives here or ends, because the wait for host memory has a limit.
pub(crate) fn gives_way(reading: bool, holds: &[bool]) -> Option<usize> {
    if reading {
        return None;
    }
    holds.iter().rposition(|&h| h).filter(|&i| i > 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tower whose runs take `len` steps, and a GPU that finishes `lag` batches late.
    #[derive(Default)]
    struct Fake {
        len: usize,
        left: Option<usize>,
        begun: Vec<(u32, u32, u16)>,
        copies: Vec<(usize, Part)>,
        steps: usize,
        /// Batches marked and not finished; the most there were.
        queued: usize,
        most: usize,
        in_batch: usize,
        largest: usize,
        abandoned: usize,
        busy_upload: bool,
        refuse: bool,
    }

    impl Tower for Fake {
        fn ready(&mut self) -> anyhow::Result<bool> {
            Ok(!self.busy_upload)
        }
        fn begin(&mut self, p: &[u16], h: u32, w: u32) -> anyhow::Result<()> {
            anyhow::ensure!(!self.refuse, "no");
            assert!(self.left.is_none(), "a run began over another");
            self.left = Some(self.len);
            self.begun.push((h, w, p[0]));
            Ok(())
        }
        fn step(&mut self) -> anyhow::Result<bool> {
            let l = self.left.as_mut().expect("a step without a run");
            *l -= 1;
            (self.steps, self.in_batch) = (self.steps + 1, self.in_batch + 1);
            self.largest = self.largest.max(self.in_batch);
            Ok(*l > 0)
        }
        fn copy(&mut self, src: usize, to: Part) -> anyhow::Result<()> {
            assert_eq!(self.left, Some(0), "rows of an unfinished run");
            self.copies.push((src, to));
            Ok(())
        }
        fn mark(&mut self) -> anyhow::Result<()> {
            if self.left == Some(0) {
                self.left = None;
            }
            (self.queued, self.in_batch) = (self.queued + 1, 0);
            self.most = self.most.max(self.queued);
            Ok(())
        }
        fn queued(&mut self) -> anyhow::Result<usize> {
            Ok(self.queued)
        }
        fn abandon(&mut self) {
            self.left = None;
            self.abandoned += 1;
        }
    }

    fn id(k: u8, h: u32, w: u32) -> PictureId {
        PictureId { digest: [k; 32], h, w }
    }

    fn first(rgb: &[u8], w: usize, h: usize) -> Result<Vec<u16>, String> {
        assert_eq!(rgb.len(), 3 * w * h);
        match rgb[0] {
            255 => Err("bad pixels".into()),
            254 => panic!("a fault while a picture is prepared"),
            k => Ok(vec![k as u16]),
        }
    }

    /// A request with these pictures, one text token between them and one at the end.
    fn request(s: &mut Sight, bytes: &Arc<HostBytes>, ids: &[PictureId]) -> Result<Box<ReqMedia>, EngineEvent> {
        let (mut start, mut list) = (1, Vec::new());
        for &id in ids {
            let n = (id.h * id.w) as usize;
            let pixels = match s.store.index.hold(&id) {
                Some(h) => Pixels::Held(h),
                None => Pixels::New(vec![id.digest[0]; 3072 * n], bytes.clone()),
            };
            list.push(PictureInput { start, id, pixels });
            start += n + 1;
        }
        ReqMedia::new(&vec![5; start + 1], list, Some(&mut s.store)).map(|m| m.unwrap())
    }

    fn bytes() -> Arc<HostBytes> {
        let rt = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
        rt.block_on(dgx_server::pictures::HostBudget::new(1 << 20).take(1, std::time::Duration::from_secs(1))).unwrap()
    }

    fn sight(rows: usize) -> Sight {
        Sight::new(rows, Arc::default(), first).unwrap()
    }

    /// Calls `advance` until it wants something or the queue's first request is ready. The GPU finishes one batch a call.
    fn run(s: &mut Sight, t: &mut Fake, queue: &mut [(u64, &mut ReqMedia)], idle: bool) -> Seen {
        for _ in 0..2_000_000 {
            if queue[0].1.ready() {
                return Seen::Going;
            }
            let seen = s.advance(queue, t, idle).unwrap();
            if seen != Seen::Going {
                return seen;
            }
            t.queued = t.queued.saturating_sub(1);
            std::thread::yield_now();
        }
        panic!("the picture never got ready");
    }

    /// Rows free, kept and leaving are the whole store, with no row twice.
    fn whole(s: &Store, rows: usize, elsewhere: &[Part]) {
        let mut all: Vec<Part> = s.free.0.iter().map(|(&row0, &n)| Part { row0, n }).collect();
        all.extend(s.kept.values().flat_map(|k| k.at.iter().copied()));
        all.extend(s.leaving.iter().flat_map(|l| l.0.iter().copied()));
        all.extend(elsewhere);
        all.sort_unstable_by_key(|p| p.row0);
        let end = all.iter().fold(0, |at, p| {
            assert_eq!(p.row0, at, "a gap or a row twice: {all:?}");
            at + p.n
        });
        assert_eq!(end, rows);
    }

    #[test]
    fn parts_join_when_they_come_back() {
        let mut f = Free(BTreeMap::from([(0, 100)]));
        let (a, b, c) = (f.take(30), f.take(30), f.take(30));
        f.give(a[0]);
        f.give(c[0]);
        assert_eq!((f.0.len(), f.left()), (2, 70));
        let split = f.take(50);
        assert_eq!(split, [Part { row0: 0, n: 30 }, Part { row0: 60, n: 20 }]);
        f.give(b[0]);
        split.into_iter().for_each(|p| f.give(p));
        assert_eq!(f.0, BTreeMap::from([(0, 100)]));
    }

    #[test]
    fn a_new_picture_runs_once_and_the_next_request_with_it_needs_no_run() {
        let (mut s, b) = (sight(1000), bytes());
        let mut t = Fake { len: 29, ..Fake::default() };
        // The same picture twice, and one of another size between them.
        let (x, y) = (id(1, 8, 8), id(2, 4, 16));
        let mut m = request(&mut s, &b, &[x, y, x]).unwrap();
        assert_eq!(run(&mut s, &mut t, &mut [(7, &mut m)], false), Seen::Going);
        assert_eq!(t.begun, [(16, 16, 1), (8, 32, 2)]);
        assert_eq!((t.steps, t.largest, t.most), (58, 1, 1), "beside decoding: one step a batch, one batch at a time");
        let l = m.lane();
        assert_eq!(l.rows.iter().map(|r| (r.start, r.n)).collect::<Vec<_>>(), [(1, 64), (66, 64), (131, 64)]);
        assert!(l.rows[0].row0 == l.rows[2].row0 && l.rows[0].row0 != l.rows[1].row0);
        assert_eq!(l.plan.rows.len(), 195);
        assert!(m.key[1] != m.key[66] && m.key[1..65] == m.key[131..195] && m.key[0] == 5);
        m.release();
        assert!(!m.holds_rows());
        let again = request(&mut s, &b, &[y]).unwrap();
        assert!(again.ready() && !s.busy());
        assert_eq!(again.lane().rows[0].row0, l.rows[1].row0);
        whole(&s.store, 1000, &[]);
    }

    #[test]
    fn an_idle_gpu_gets_larger_batches() {
        let (mut s, b) = (sight(1000), bytes());
        let mut t = Fake { len: 29, ..Fake::default() };
        let mut m = request(&mut s, &b, &[id(1, 8, 8)]).unwrap();
        assert_eq!(run(&mut s, &mut t, &mut [(7, &mut m)], true), Seen::Going);
        assert_eq!((t.steps, t.largest), (29, IDLE_STEPS));
        // A GPU that finishes nothing gets no more than two batches.
        let mut t = Fake { len: 29, ..Fake::default() };
        let mut m = request(&mut s, &b, &[id(2, 8, 8)]).unwrap();
        while t.most < 2 {
            s.advance(&mut [(8, &mut m)], &mut t, true).unwrap();
        }
        for _ in 0..100 {
            s.advance(&mut [(8, &mut m)], &mut t, true).unwrap();
        }
        assert_eq!((t.most, t.steps), (2, 2 * IDLE_STEPS));
    }

    #[test]
    fn the_oldest_unused_picture_leaves_first_and_a_held_one_stays() {
        let (mut s, b) = (sight(192), bytes());
        let mut t = Fake { len: 1, ..Fake::default() };
        let ids = [1, 2, 3, 4].map(|k| id(k, 8, 8));
        let mut held = request(&mut s, &b, &[ids[0]]).unwrap();
        run(&mut s, &mut t, &mut [(1, &mut held)], true);
        for (req, x) in [(2, ids[1]), (3, ids[2])] {
            let mut m = request(&mut s, &b, &[x]).unwrap();
            run(&mut s, &mut t, &mut [(req, &mut m)], true);
        }
        // The second is used again, so the third is the oldest that nothing holds.
        drop(request(&mut s, &b, &[ids[1]]).unwrap());
        let mut m = request(&mut s, &b, &[ids[3]]).unwrap();
        run(&mut s, &mut t, &mut [(4, &mut m)], true);
        assert_eq!(ids.map(|x| s.store.kept.contains_key(&x)), [true, true, false, true]);
        // No room for two: nothing is dropped for a request that does not fit anyway.
        let mut big = request(&mut s, &b, &[id(9, 8, 16)]).unwrap();
        assert_eq!(run(&mut s, &mut t, &mut [(5, &mut big)], true), Seen::NoRoom);
        assert_eq!(s.store.kept.len(), 3);
        held.release();
        assert_eq!(run(&mut s, &mut t, &mut [(5, &mut big)], true), Seen::Going);
        assert_eq!(big.lane().rows.iter().map(|r| r.n).sum::<usize>(), 128);
        whole(&s.store, 192, &[]);
    }

    #[test]
    fn a_request_that_leaves_gives_everything_back() {
        for stage in 0..3 {
            let (mut s, b) = (sight(300), bytes());
            let mut t = Fake { len: 9, busy_upload: stage == 1, ..Fake::default() };
            let mut m = request(&mut s, &b, &[id(1, 8, 8), id(2, 8, 8)]).unwrap();
            s.advance(&mut [(1, &mut m)], &mut t, false).unwrap();
            while stage == 1 && !matches!(s.run.as_ref().unwrap().stage, Stage::Begin(_)) || stage == 2 && t.steps < 3 {
                s.advance(&mut [(1, &mut m)], &mut t, false).unwrap();
                t.queued = 0;
            }
            s.drop_request(1, &mut m, &mut t);
            drop(m);
            assert!(!s.busy());
            assert_eq!((t.abandoned, s.store.free.left()), ((stage == 2) as usize, 300), "stage {stage}");
            // The next picture is not taken for the dropped one, whose patches may still arrive.
            t.busy_upload = false;
            let mut n = request(&mut s, &b, &[id(3, 4, 4)]).unwrap();
            assert_eq!(run(&mut s, &mut t, &mut [(2, &mut n)], false), Seen::Going);
            assert_eq!(t.begun.last(), Some(&(8, 8, 3)));
            whole(&s.store, 300, &[]);
        }
    }

    #[test]
    fn pictures_of_requests_that_left_do_not_pile_up() {
        /// Patches of 64 MiB, after a while.
        fn slow(_: &[u8], _: usize, _: usize) -> Result<Vec<u16>, String> {
            std::thread::sleep(std::time::Duration::from_millis(40));
            Ok(vec![1; 32 << 20])
        }
        let anonymous_mib = || {
            let s = std::fs::read_to_string("/proc/self/status").unwrap();
            let l = s.lines().find(|l| l.starts_with("RssAnon")).unwrap();
            l.split_whitespace().nth(1).unwrap().parse::<u64>().unwrap() >> 10
        };
        let (mut s, b) = (Sight::new(300, Arc::default(), slow).unwrap(), bytes());
        let mut t = Fake { len: 9, ..Fake::default() };
        let before = anonymous_mib();
        for k in 0..8 {
            let mut m = request(&mut s, &b, &[id(k, 8, 8)]).unwrap();
            s.advance(&mut [(k as u64, &mut m)], &mut t, false).unwrap();
            s.drop_request(k as u64, &mut m, &mut t);
        }
        // Longer than eight pictures take. No other picture comes that could clear away what is left.
        std::thread::sleep(std::time::Duration::from_millis(1500));
        let more = anonymous_mib().saturating_sub(before);
        assert!(more < 160, "{more} MiB stay after eight requests that left");
    }

    #[test]
    fn the_share_of_a_request_that_left_is_kept_until_its_pixels_are_freed() {
        use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
        static BEGUN: AtomicBool = AtomicBool::new(false);
        static GO_ON: AtomicBool = AtomicBool::new(false);
        fn waits(_: &[u8], _: usize, _: usize) -> Result<Vec<u16>, String> {
            BEGUN.store(true, SeqCst);
            while !GO_ON.load(SeqCst) {
                std::thread::yield_now();
            }
            Ok(vec![1])
        }
        let rt = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
        let budget = dgx_server::pictures::HostBudget::new(1 << 20);
        let whole = |ms| rt.block_on(budget.take(1 << 20, std::time::Duration::from_millis(ms)));
        let b = whole(100).unwrap();
        let mut s = Sight::new(300, Arc::default(), waits).unwrap();
        let mut t = Fake { len: 9, ..Fake::default() };
        let mut m = request(&mut s, &b, &[id(1, 8, 8)]).unwrap();
        s.advance(&mut [(1, &mut m)], &mut t, false).unwrap();
        while !BEGUN.load(SeqCst) {
            std::thread::yield_now();
        }
        s.drop_request(1, &mut m, &mut t);
        drop((m, b));
        let early = whole(20).is_some();
        GO_ON.store(true, SeqCst);
        assert!(!early, "the helper thread still had the pixels");
        assert!(whole(10_000).is_some(), "the share never came back");
    }

    #[test]
    fn a_picture_that_cannot_be_prepared_ends_its_request_alone() {
        let (mut s, b) = (sight(300), bytes());
        for (k, refuse, want) in [(255, false, "bad pixels"), (254, false, "preparing the picture failed"), (1, true, "the vision tower refused a picture: no")] {
            let mut t = Fake { len: 9, refuse, ..Fake::default() };
            let mut m = request(&mut s, &b, &[id(k, 8, 8), id(2, 8, 8)]).unwrap();
            assert_eq!(run(&mut s, &mut t, &mut [(1, &mut m)], false), Seen::Failed(1, want.into()));
            s.drop_request(1, &mut m, &mut t);
            assert_eq!(s.store.free.left(), 300);
        }
        let mut t = Fake { len: 9, ..Fake::default() };
        let mut m = request(&mut s, &b, &[id(2, 8, 8)]).unwrap();
        assert_eq!(run(&mut s, &mut t, &mut [(2, &mut m)], false), Seen::Going);
    }

    #[test]
    fn forgotten_rows_stay_with_their_request_and_the_picture_runs_again() {
        let (mut s, b) = (sight(128), bytes());
        let mut t = Fake { len: 2, ..Fake::default() };
        let x = id(1, 8, 8);
        let mut m = request(&mut s, &b, &[x]).unwrap();
        run(&mut s, &mut t, &mut [(1, &mut m)], false);
        s.store.forget(&x);
        s.store.forget(&x);
        whole(&s.store, 128, &[]);
        let mut n = request(&mut s, &b, &[x]).unwrap();
        assert!(!n.ready());
        run(&mut s, &mut t, &mut [(2, &mut n)], false);
        assert_ne!(m.lane().rows[0].row0, n.lane().rows[0].row0);
        // A request that holds the picture twice, and loses it between its two places.
        n.release();
        s.store.forget(&x);
        m.release();
        let mut twice = request(&mut s, &b, &[x, x]).unwrap();
        while !matches!(twice.pics[0].have, Have::Rows(..)) {
            s.advance(&mut [(3, &mut twice)], &mut t, false).unwrap();
            t.queued = 0;
        }
        s.store.forget(&x);
        assert_eq!(run(&mut s, &mut t, &mut [(3, &mut twice)], false), Seen::Going);
        whole(&s.store, 128, &[]);
    }

    #[test]
    fn a_list_that_does_not_fit_the_prompt_is_an_error() {
        let (mut s, b) = (sight(128), bytes());
        let pic = |start, len| vec![PictureInput { start, id: id(1, 8, 8), pixels: Pixels::New(vec![0; len], b.clone()) }];
        let new = |s: &mut Sight, n: usize, p| ReqMedia::new(&vec![5; n], p, Some(&mut s.store));
        let full = 3072 * 64;
        assert!(new(&mut s, 66, pic(1, full)).unwrap().is_some());
        // The last token must be text: the first round feeds it.
        assert!(matches!(new(&mut s, 65, pic(1, full)), Err(EngineEvent::Error(_))));
        assert!(matches!(new(&mut s, 66, pic(1, full - 1)), Err(EngineEvent::Error(_))));
        assert!(matches!(ReqMedia::new(&[5; 66], pic(1, full), None), Err(EngineEvent::Error(_))));
        assert!(ReqMedia::new(&[5; 66], Vec::new(), None).unwrap().is_none());
        // A hold on rows that the engine forgot before the request arrived.
        let hold = s.store.index.insert(id(1, 8, 8));
        s.store.index.forget(&id(1, 8, 8));
        let late = vec![PictureInput { start: 1, id: id(1, 8, 8), pixels: Pixels::Held(hold) }];
        assert!(matches!(new(&mut s, 66, late), Err(EngineEvent::Unavailable(_))));
    }

    #[test]
    fn who_gives_way() {
        assert_eq!(gives_way(true, &[false, true]), None, "a prompt that is read gives its rows back");
        assert_eq!(gives_way(false, &[false, true, true, false]), Some(2), "the youngest that holds rows");
        assert_eq!(gives_way(false, &[true, false]), None, "the oldest never ends for its own rows");
        assert_eq!(gives_way(false, &[false, false]), None, "a request that is not here yet holds them");
    }

    #[test]
    fn a_reset_leaves_an_empty_store_and_the_next_picture_runs() {
        let (mut s, b) = (sight(128), bytes());
        let mut t = Fake { len: 5, ..Fake::default() };
        let (x, y) = (id(1, 8, 8), id(2, 8, 8));
        let mut m = request(&mut s, &b, &[x]).unwrap();
        run(&mut s, &mut t, &mut [(1, &mut m)], false);
        let mut n = request(&mut s, &b, &[y]).unwrap();
        let before = t.steps;
        while t.steps == before {
            s.advance(&mut [(2, &mut n)], &mut t, false).unwrap();
            t.queued = 0;
        }
        // A route has looked the first picture up, and its request arrives after the reset.
        let late = Pixels::Held(s.store.index.hold(&x).unwrap());
        drop((m, n));
        s.reset(&mut t);
        assert_eq!((t.abandoned, s.busy(), s.store.free.left()), (1, false, 128));
        let list = vec![PictureInput { start: 1, id: x, pixels: late }];
        assert!(matches!(ReqMedia::new(&[5; 66], list, Some(&mut s.store)), Err(EngineEvent::Unavailable(_))));
        t.queued = 0;
        let mut m = request(&mut s, &b, &[x]).unwrap();
        assert!(!m.ready());
        assert_eq!(run(&mut s, &mut t, &mut [(3, &mut m)], false), Seen::Going);
        whole(&s.store, 128, &[]);
    }

    /// Many requests over few pictures in a small store, with cancels, forgotten pictures and prompts that are read late:
    /// every request ends, and no row is ever lost or given twice.
    #[test]
    fn no_request_waits_for_ever() {
        const ROWS: usize = 256;
        let b = bytes();
        let (mut done, mut gave_way) = (0, 0);
        for seed in 0..60u64 {
            let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let mut rnd = |n: u64| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 11) % n
            };
            let (mut s, mut t) = (sight(ROWS), Fake { len: 3, ..Fake::default() });
            let (mut seeing, mut reading): (Vec<(u64, Box<ReqMedia>)>, Vec<Box<ReqMedia>>) = Default::default();
            let (mut next, mut turns, mut prepared) = (0u64, 0u64, 0);
            while next < 40 || !seeing.is_empty() || !reading.is_empty() {
                turns += 1;
                assert!(turns < 4_000_000, "seed {seed}: stuck with {} requests", seeing.len());
                if next < 40 && seeing.len() < 5 && rnd(4) == 0 {
                    let ids: Vec<PictureId> = (0..1 + rnd(3)).map(|_| [id(1, 4, 4), id(2, 8, 8), id(3, 8, 9), id(4, 5, 13), id(5, 8, 10), id(6, 4, 8)][rnd(6) as usize]).collect();
                    if ids.iter().map(|i| (i.h * i.w) as usize + 1).sum::<usize>() < ROWS {
                        match request(&mut s, &b, &ids) {
                            Ok(m) => seeing.push((next, m)),
                            Err(e) => panic!("{e:?}"),
                        }
                    }
                    next += 1;
                }
                // Turns that only wait for the helper thread take as long as the machine likes: a run is cancelled or its
                // picture forgotten in the first of them, not in each, so that the count below does not depend on its speed.
                let waits = prepared == s.runs && matches!(&s.run, Some(r) if matches!(r.stage, Stage::Patches(_)));
                prepared = s.runs;
                if !waits && rnd(400) == 0 && !seeing.is_empty() {
                    let (req, mut m) = seeing.remove(rnd(seeing.len() as u64) as usize);
                    s.drop_request(req, &mut m, &mut t);
                }
                if !waits && rnd(300) == 0 {
                    s.store.forget(&id(2, 8, 8));
                }
                let mut q: Vec<(u64, &mut ReqMedia)> = seeing.iter_mut().map(|(r, m)| (*r, &mut **m)).collect();
                match s.advance(&mut q, &mut t, rnd(2) == 0).unwrap() {
                    Seen::Going => {}
                    Seen::Failed(..) => panic!("nothing fails here"),
                    Seen::NoRoom => {
                        let holds: Vec<bool> = seeing.iter().map(|(_, m)| m.holds_rows()).collect();
                        if let Some(i) = gives_way(!reading.is_empty(), &holds) {
                            let (req, mut m) = seeing.remove(i);
                            s.drop_request(req, &mut m, &mut t);
                            gave_way += 1;
                        }
                    }
                }
                t.queued = t.queued.saturating_sub(rnd(2) as usize);
                while let Some(i) = seeing.iter().position(|(_, m)| m.ready()) {
                    let m = seeing.remove(i).1;
                    let l = m.lane();
                    assert_eq!(l.rows.iter().map(|r| r.n).sum::<usize>(), m.pics.iter().map(Pic::tokens).sum::<usize>());
                    reading.push(m);
                }
                if !reading.is_empty() && rnd(20) == 0 {
                    reading.remove(0).release();
                    done += 1;
                }
                let mut out: Vec<Part> = s.run.iter().flat_map(|r| r.at.clone()).collect();
                for (_, m) in &seeing {
                    out.extend(m.pics.iter().filter_map(|p| if let Have::Pixels(_, _, Some(at)) = &p.have { Some(at.clone()) } else { None }).flatten());
                }
                whole(&s.store, ROWS, &out);
            }
        }
        assert!(done > 1500, "{done} requests done, {gave_way} gave way");
    }
}
