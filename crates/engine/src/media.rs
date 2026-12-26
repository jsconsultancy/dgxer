//! Pictures in a prompt: the positions of its tokens on the three rotary axes, and the engine's state per lane.
//!
//! A token's KV slot is its index in the prompt. Its rotary position is a triple (time, height, width). Text has the same
//! number on all three axes. A picture of h x w tokens that starts where the next text token would be at p gives its
//! token (i, j) the triple (p, p + i, p + j), and the text after it goes on at p + max(h, w). So a position is never above
//! its slot, and the table of [`crate::rope`] is long enough.
//!
//! A row of the rotary table has 32 frequencies. Frequency d belongs to time, height or width as d % 3 is 0, 1 or 2. For a
//! prompt with pictures the host builds one ready row per slot, up to the end of the last picture, each taken from the
//! three table rows of the slot's triple. Every later slot, of the prompt and of the answer, uses the table row
//! `slot - delta`. The `qsa_prep_mm_*` kernels read both from the lane's entry ([`lane_entry`]); a lane without a picture
//! has an entry of zeros and gives the same rows as the text kernels.
//!
//! All memory is taken when the engine loads: ready rows for every slot of every lane, and one store of encoder rows, a
//! row for every token of the largest context. While the engine serves, nothing here allocates, frees or waits, for the
//! reason in [`crate::staging`]. Every write is ordered on the engine's stream, so work queued before it still reads what
//! was there.

use std::sync::Arc;

use dgx_gpu::{args, DeviceBuffer, Function};

use crate::staging::Staging;
use crate::{zeros, Engine, Error, Result, HID, XW};

/// Words of one row of the rotary table: 32 cosines, then 32 sines.
const ROW: usize = 64;

/// A picture's tokens in a prompt: `h * w` slots from `start`, row by row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Picture {
    pub start: usize,
    pub h: usize,
    pub w: usize,
}

/// The rotary positions of a prompt with pictures.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RopePlan {
    /// (time, height, width) of each slot up to the end of the last picture.
    pub rows: Vec<[u32; 3]>,
    /// The position of every later slot is `slot - delta` on all three axes.
    pub delta: usize,
}

impl RopePlan {
    /// The positions for `pictures`, which are in the order of the prompt and do not overlap.
    pub fn new(pictures: &[Picture]) -> std::result::Result<Self, String> {
        let end = pictures.last().map_or(0, |p| p.start + p.h * p.w);
        let (mut rows, mut next) = (Vec::with_capacity(end), 0u32);
        for p in pictures {
            if p.h == 0 || p.w == 0 {
                return Err(format!("a picture of {} x {} tokens", p.h, p.w));
            }
            if p.start < rows.len() {
                return Err(format!("the picture at token {} starts before the end of the one before it at {}", p.start, rows.len()));
            }
            while rows.len() < p.start {
                rows.push([next; 3]);
                next += 1;
            }
            for i in 0..p.h as u32 {
                for j in 0..p.w as u32 {
                    rows.push([next, next + i, next + j]);
                }
            }
            next += p.h.max(p.w) as u32;
        }
        let delta = rows.len() - next as usize;
        Ok(Self { rows, delta })
    }

    /// The ready rows, 64 words per slot, from the rotary `table`.
    pub fn compose(&self, table: &[u16]) -> Vec<u16> {
        let mut out = Vec::with_capacity(self.rows.len() * ROW);
        for p in &self.rows {
            for half in [0, ROW / 2] {
                out.extend((0..ROW / 2).map(|d| table[p[d % 3] as usize * ROW + half + d]));
            }
        }
        out
    }
}

/// A lane's entry for the `qsa_prep_mm_*` kernels: the address of its ready rows (low word, high word), the slots they
/// cover, and `delta`.
pub fn lane_entry(rows: u64, end: usize, delta: usize) -> [i32; 4] {
    [rows as u32 as i32, (rows >> 32) as u32 as i32, end as i32, delta as i32]
}

/// Encoder rows for a run of a prompt's slots: slots `start .. start + n` take rows `row0 .. row0 + n` of the engine's
/// store ([`Engine::media_rows`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaRows {
    pub start: usize,
    pub n: usize,
    pub row0: usize,
}

/// What a lane's prompt with pictures needs: its positions, and the encoder rows of the slots that a pass will compute.
/// Slots that come from the prefix cache need positions but no encoder rows.
#[derive(Clone, Default)]
pub struct LaneMedia {
    pub plan: RopePlan,
    pub rows: Vec<MediaRows>,
}

/// The part of `r` inside slots `from .. from + n`: (first slot, count).
fn overlap(r: &MediaRows, from: usize, n: usize) -> Option<(usize, usize)> {
    let (a, b) = (r.start.max(from), (r.start + r.n).min(from + n));
    (a < b).then(|| (a, b - a))
}

/// Why `lm` does not fit a context of `max_ctx` tokens and a store of as many rows; None: it fits.
fn misfit(lm: &LaneMedia, max_ctx: usize) -> Option<String> {
    let end = lm.plan.rows.len();
    if end == 0 || end > max_ctx || lm.plan.delta > end {
        return Some(format!("pictures up to token {end} of a context of {max_ctx}, delta {}", lm.plan.delta));
    }
    let r = lm.rows.iter().find(|r| r.start + r.n > end || r.row0 + r.n > max_ctx)?;
    Some(format!("encoder rows {}..{} of {max_ctx} for tokens {}..{} of {end}", r.row0, r.row0 + r.n, r.start, r.start + r.n))
}

/// The engine's state for pictures; it exists when [`crate::Options::vision`] is on.
pub(crate) struct MediaState {
    /// [lanes][4]: [`lane_entry`] per lane.
    pub entries: DeviceBuffer<i32>,
    /// [lanes][max_ctx][ROW]: each lane's ready rows.
    rope: DeviceBuffer<u16>,
    /// [max_ctx][hidden] BF16: the store of encoder rows.
    rows: DeviceBuffer<u16>,
    /// For the ready rows of one full context: more than the engine's own ring holds.
    staging: Staging,
    embed: Function,
    table: Vec<u16>,
    max_ctx: usize,
    lanes: Vec<Held>,
}

#[derive(Clone, Default)]
struct Held {
    /// The lane's entry is not zero.
    entry: bool,
    rows: Vec<MediaRows>,
}

/// The device memory that pictures take, without the vision tower.
pub fn device_bytes(max_ctx: usize, lanes: usize) -> usize {
    2 * max_ctx * (lanes * ROW + HID) + 16 * lanes
}

impl MediaState {
    pub fn new(ctx: &Arc<dgx_gpu::Context>, embed: Function, table: Vec<u16>, lanes: usize, max_ctx: usize) -> Result<Self> {
        Ok(Self {
            entries: zeros(ctx, 4 * lanes)?,
            rope: DeviceBuffer::alloc(ctx, lanes * max_ctx * ROW)?,
            rows: DeviceBuffer::alloc(ctx, max_ctx * HID)?,
            staging: Staging::with_bytes(ctx, max_ctx * ROW * 2)?,
            embed,
            table,
            max_ctx,
            lanes: vec![Held::default(); lanes],
        })
    }
}

impl Engine {
    /// Address of the lanes' entries for the `qsa_prep_mm_*` kernels; None: the engine was loaded without pictures.
    pub fn rope_entries(&self) -> Option<u64> {
        self.media.as_ref().map(|m| m.entries.device_ptr())
    }

    /// The rotary table from which a lane's rows are composed; None: the engine was loaded without pictures.
    pub fn rope_table(&self) -> Option<&[u16]> {
        self.media.as_ref().map(|m| &m.table[..])
    }

    /// The store of encoder rows, `[max_ctx][hidden]` BF16, for writes in the order of the engine's stream. Who writes it
    /// also decides which rows are free. None: the engine was loaded without pictures.
    pub fn media_rows(&self) -> Option<&DeviceBuffer<u16>> {
        self.media.as_ref().map(|m| &m.rows)
    }

    /// Writes `rows` from the host into the store, from row `row0` on. Waits for the stream: for checks, not for a server.
    pub fn write_media_rows(&mut self, row0: usize, rows: &[u16]) -> Result<()> {
        let m = self.media.as_mut().ok_or_else(|| Error::Other("the engine was loaded without pictures".into()))?;
        if !rows.len().is_multiple_of(HID) || row0 + rows.len() / HID > m.max_ctx {
            return Err(Error::Other(format!("{} values from row {row0} of a store of {} rows", rows.len(), m.max_ctx)));
        }
        let most = (m.max_ctx * ROW / HID).max(1);
        for (i, part) in rows.chunks(most * HID).enumerate() {
            m.staging.upload(&self.stream, m.rows.device_ptr() + ((row0 + i * most) * HID * 2) as u64, part)?;
            self.stream.synchronize()?;
        }
        Ok(())
    }

    /// Whether [`set_lane_media`](Self::set_lane_media) can take pictures that end at token `end` now. False while the rows
    /// of a prompt before it are still on their way; ask again later.
    pub fn media_room(&mut self, end: usize) -> bool {
        self.media.as_mut().is_none_or(|m| m.staging.has_room(end * ROW * 2))
    }

    /// Sets what `lane`'s next prompt needs, None for a prompt without a picture. Call it for every prompt that a lane
    /// starts, before its first pass or round. Takes effect in stream order; work queued before keeps what it had.
    pub fn set_lane_media(&mut self, lane: usize, media: Option<LaneMedia>) -> Result<()> {
        let Some(m) = self.media.as_mut() else {
            return if media.is_none() { Ok(()) } else { Err(Error::Other("the engine was loaded without pictures".into())) };
        };
        if lane >= m.lanes.len() {
            return Err(Error::Other(format!("lane {lane} outside the engine's {}", m.lanes.len())));
        }
        if media.is_none() && !m.lanes[lane].entry {
            return Ok(());
        }
        let (mut held, mut entry) = (Held::default(), lane_entry(0, 0, 0));
        if let Some(lm) = media {
            if let Some(why) = misfit(&lm, m.max_ctx) {
                return Err(Error::Other(why));
            }
            let at = m.rope.device_ptr() + (lane * m.max_ctx * ROW * 2) as u64;
            m.staging.upload(&self.stream, at, &lm.plan.compose(&m.table))?;
            entry = lane_entry(at, lm.plan.rows.len(), lm.plan.delta);
            held = Held { entry: true, rows: lm.rows };
        }
        self.staging.upload(&self.stream, m.entries.device_ptr() + (lane * 16) as u64, &entry)?;
        m.lanes[lane] = held;
        Ok(())
    }

    /// Writes the encoder rows of `lane`'s slots `pos0 .. pos0 + n` over the token embeddings at `x`, the pass's row of
    /// slot `pos0`.
    ///
    /// # Safety
    /// `x` holds `n` rows of the pass's X.
    pub(crate) unsafe fn embed_media(&self, lane: usize, pos0: usize, n: usize, x: u64) -> Result<()> {
        let Some(m) = &self.media else { return Ok(()) };
        for r in &m.lanes[lane].rows {
            let Some((slot, k)) = overlap(r, pos0, n) else { continue };
            let src = m.rows.device_ptr() + ((r.row0 + slot - r.start) * HID * 2) as u64;
            let (xp, ldx) = (x + ((slot - pos0) * XW * 2) as u64, XW as i32);
            let cfg = dgx_gpu::LaunchConfig { grid: (k as u32, dgx_shapes::HC as u32, 1), block: ((HID / 8) as u32, 1, 1), shared_mem_bytes: 0, pdl: false };
            unsafe { self.stream.launch(&m.embed, &cfg, &mut args![src, xp, ldx])? };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A table whose word (p, k) names its place, so that a composed row shows where each word came from.
    fn table(n: usize) -> Vec<u16> {
        (0..n * ROW).map(|i| i as u16).collect()
    }

    #[test]
    fn positions_of_text_and_pictures() {
        // Two text tokens, a picture of 2 x 3, one text token, a picture of 3 x 1.
        let plan = RopePlan::new(&[Picture { start: 2, h: 2, w: 3 }, Picture { start: 9, h: 3, w: 1 }]).unwrap();
        let want = [
            [0, 0, 0], [1, 1, 1],
            [2, 2, 2], [2, 2, 3], [2, 2, 4], [2, 3, 2], [2, 3, 3], [2, 3, 4],
            [5, 5, 5],
            [6, 6, 6], [6, 7, 6], [6, 8, 6],
        ];
        assert_eq!(plan.rows, want);
        // The next text token, slot 12, is at 6 + 3 = 9.
        assert_eq!(plan.delta, 3);
    }

    /// 48 prompts with one to three pictures, up to 10,240 picture tokens: every position equals the reference's.
    #[test]
    fn positions_equal_the_recorded_ones() {
        let mut n = 0;
        for l in include_str!("media_positions.txt").lines().filter(|l| !l.starts_with('#')) {
            let f: Vec<&str> = l.split(' ').collect();
            let pics: Vec<Picture> = f[2]
                .split(',')
                .map(|p| {
                    let v: Vec<usize> = p.split(':').map(|x| x.parse().unwrap()).collect();
                    Picture { start: v[0], h: v[1], w: v[2] }
                })
                .collect();
            let plan = RopePlan::new(&pics).unwrap();
            let fnv = plan.rows.iter().flatten().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3));
            assert_eq!((plan.rows.len(), plan.delta, format!("{fnv:016x}")), (f[3].parse().unwrap(), f[4].parse().unwrap(), f[5].to_string()), "{} {}", f[0], f[1]);
            n += 1;
        }
        assert_eq!(n, 48);
    }

    #[test]
    fn a_position_is_never_above_its_slot() {
        let pics = [Picture { start: 0, h: 1, w: 1 }, Picture { start: 1, h: 40, w: 1 }, Picture { start: 60, h: 7, w: 9 }];
        let plan = RopePlan::new(&pics).unwrap();
        assert!(plan.rows.iter().enumerate().all(|(slot, p)| p.iter().all(|&a| a as usize <= slot)));
        assert_eq!(plan.rows.len(), 123);
        assert_eq!(plan.delta, 63 - 9);
    }

    #[test]
    fn wrong_pictures_are_refused() {
        assert!(RopePlan::new(&[Picture { start: 0, h: 0, w: 4 }]).is_err());
        assert!(RopePlan::new(&[Picture { start: 0, h: 2, w: 4 }, Picture { start: 7, h: 1, w: 1 }]).is_err());
        assert_eq!(RopePlan::new(&[]).unwrap(), RopePlan::default());
    }

    #[test]
    fn a_ready_row_takes_each_frequency_from_its_axis() {
        let t = table(8);
        let plan = RopePlan { rows: vec![[1, 1, 1], [2, 5, 7]], delta: 0 };
        let out = plan.compose(&t);
        assert_eq!(out[..ROW], t[ROW..2 * ROW], "text keeps its table row");
        for d in 0..32 {
            let p = [2, 5, 7][d % 3];
            assert_eq!(out[ROW + d], t[p * ROW + d], "cosine {d}");
            assert_eq!(out[ROW + 32 + d], t[p * ROW + 32 + d], "sine {d}");
        }
        // The published sections are 11 frequencies of time, 11 of height and 10 of width.
        assert_eq!([0, 1, 2].map(|a| (0..32).filter(|d| d % 3 == a).count()), [11, 11, 10]);
    }

    #[test]
    fn what_does_not_fit_is_named() {
        let plan = RopePlan::new(&[Picture { start: 4, h: 8, w: 8 }]).unwrap();
        let lm = |start, n, row0| LaneMedia { plan: plan.clone(), rows: vec![MediaRows { start, n, row0 }] };
        assert_eq!(misfit(&lm(4, 64, 36), 100), None);
        assert!(misfit(&lm(4, 64, 37), 100).unwrap().contains("rows 37..101 of 100"));
        assert!(misfit(&lm(5, 64, 0), 100).unwrap().contains("tokens 5..69 of 68"));
        assert!(misfit(&lm(4, 64, 0), 67).unwrap().contains("context of 67"));
        assert!(misfit(&LaneMedia::default(), 100).is_some());
    }

    /// A picture whose rows lie in two parts of the store: a pass takes each token's row from the right part.
    #[test]
    fn a_pass_takes_the_rows_of_its_slots() {
        let parts = [MediaRows { start: 10, n: 40, row0: 500 }, MediaRows { start: 50, n: 24, row0: 0 }];
        let row_of = |slot: usize| parts.iter().find_map(|r| overlap(r, slot, 1).map(|(s, _)| r.row0 + s - r.start));
        assert_eq!([9, 10, 49, 50, 73, 74].map(row_of), [None, Some(500), Some(539), Some(0), Some(23), None]);
        assert_eq!(overlap(&parts[0], 30, 64), Some((30, 20)));
        assert_eq!(overlap(&parts[1], 30, 64), Some((50, 24)));
        assert_eq!(overlap(&parts[1], 74, 64), None);
    }

    #[test]
    fn an_entry_holds_a_whole_address() {
        let e = lane_entry(0xFEDC_BA98_7654_3210, 77, 5);
        assert_eq!((e[1] as u32 as u64) << 32 | e[0] as u32 as u64, 0xFEDC_BA98_7654_3210);
        assert_eq!(e[2..], [77, 5]);
    }
}
