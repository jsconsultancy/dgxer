//! Runs the vision tower (`kernels/vision.cu`) on a stream the caller may share
//! with text decode: [`VisionTower::begin`] (or [`VisionTower::begin_bf16`])
//! takes the patches of one or more images, [`VisionTower::step`] launches a
//! bounded piece of the work, and [`VisionTower::finish`] gives the device
//! buffer of image tokens, which [`VisionTower::copy_rows`] copies out.
//!
//! After [`VisionTower::new`] nothing here allocates device or pinned memory,
//! synchronizes a stream or waits: `begin` uploads through pinned buffers in
//! stream order, and `step` and `copy_rows` only queue work.
//!
//! A run that is no longer wanted is dropped with [`VisionTower::abandon`].
//!
//! A run goes through: patch embedding (plus positions), the 27 blocks, the
//! merger. A run of at most `step_rows` patches takes one step per block (and
//! one each for the embedding and the merger). A larger run splits each block
//! into three phases (LayerNorm + qkv + rope; attention; projection +
//! MLP) and each phase into chunks of `step_rows` patches. The patch embedding
//! and the merger are chunked the same way.
//!
//! Attention is inside one image (or video frame); the other kernels work patch
//! by patch, so several images make one run.

use std::sync::Arc;

use dgx_gpu::sys::{self, CUdeviceptr};
use dgx_gpu::{Context, DeviceBuffer, Event, Function, HostBuffer, LaunchConfig, Module, Stream, args};
use dgx_kernels::names;
use dgx_kernels::vision::{self as vk, Epilogue, HIDDEN, MAX_GRID, MLP, PATCH_IN, PosSum, QKV};
use dgx_loader::vision::{DEPTH, MERGED, POSITIONS, VisionWeights, f32_to_bf16};

use crate::{Error, Result};

/// Alignment of a tensor inside the weight buffer, in BF16 values (256 bytes).
const ALIGN: usize = 128;

/// The image tokens of a finished run.
#[derive(Clone, Copy, Debug)]
pub struct VisionTokens {
    /// BF16 `[rows][width]`, images in the order given to `begin`. Valid until the next run's steps are launched.
    pub ptr: CUdeviceptr,
    pub rows: usize,
    pub width: usize,
}

/// One linear layer's weight and bias, as offsets (in values) into the weight buffer.
#[derive(Clone, Copy, Debug)]
struct Lin {
    w: usize,
    bias: usize,
}

#[derive(Clone, Copy, Debug)]
struct Nrm {
    w: usize,
    b: usize,
}

#[derive(Clone, Copy, Debug)]
struct Blk {
    norm1: Nrm,
    qkv: Lin,
    proj: Lin,
    norm2: Nrm,
    fc1: Lin,
    fc2: Lin,
}

/// Where each tensor sits in the weight buffer.
#[derive(Debug)]
struct Layout {
    patch: Lin,
    pos: usize,
    blocks: Vec<Blk>,
    norm: Nrm,
    fc1: Lin,
    fc2: Lin,
    rope: usize,
    /// Values in all.
    len: usize,
}

impl Layout {
    /// The layout for output width `width`, and (offset, values) of every tensor in the order of
    /// [`tensors`].
    fn new(width: usize) -> (Self, Vec<(usize, usize)>) {
        /// A linear layer with `k` inputs and `n` outputs.
        fn lin(put: &mut dyn FnMut(usize) -> usize, k: usize, n: usize) -> Lin {
            Lin { w: put(n * k), bias: put(n) }
        }
        fn nrm(put: &mut dyn FnMut(usize) -> usize) -> Nrm {
            Nrm { w: put(HIDDEN), b: put(HIDDEN) }
        }
        let mut spans = Vec::new();
        let mut len = 0usize;
        let mut put = |n: usize| {
            let at = len;
            spans.push((at, n));
            len = (at + n).next_multiple_of(ALIGN);
            at
        };
        let patch = lin(&mut put, PATCH_IN, HIDDEN);
        let pos = put(POSITIONS * HIDDEN);
        let blocks = (0..DEPTH)
            .map(|_| Blk {
                norm1: nrm(&mut put),
                qkv: lin(&mut put, HIDDEN, QKV),
                proj: lin(&mut put, HIDDEN, HIDDEN),
                norm2: nrm(&mut put),
                fc1: lin(&mut put, HIDDEN, MLP),
                fc2: lin(&mut put, MLP, HIDDEN),
            })
            .collect();
        let norm = nrm(&mut put);
        let fc1 = lin(&mut put, MERGED, MERGED);
        let fc2 = lin(&mut put, MERGED, width);
        let rope = put(2 * MAX_GRID * vk::ROPE_FREQS);
        (Self { patch, pos, blocks, norm, fc1, fc2, rope, len }, spans)
    }
}

/// The tensors of `w` and the rope table, in the order [`Layout::new`] places them.
fn tensors<'a>(w: &'a VisionWeights, rope: &'a [u16]) -> Vec<&'a [u16]> {
    let mut t: Vec<&[u16]> = vec![&w.patch_embed.w, &w.patch_embed.bias, &w.pos_embed];
    for b in &w.blocks {
        t.extend([&b.norm1.weight, &b.norm1.bias, &b.qkv.w, &b.qkv.bias, &b.proj.w, &b.proj.bias].map(|v| &v[..]));
        t.extend([&b.norm2.weight, &b.norm2.bias, &b.fc1.w, &b.fc1.bias, &b.fc2.w, &b.fc2.bias].map(|v| &v[..]));
    }
    t.extend([&w.norm.weight, &w.norm.bias, &w.fc1.w, &w.fc1.bias, &w.fc2.w, &w.fc2.bias].map(|v| &v[..]));
    t.push(rope);
    t
}

/// Values of the run buffers.
struct Sizes {
    /// The hidden states, `[patches][HIDDEN]`.
    x: usize,
    /// A LayerNorm's output, then the attention's, `[patches][HIDDEN]`.
    ln: usize,
    /// The patches, then in each block qkv `[patches][QKV]` and the MLP's inner rows `[chunk][MLP]`.
    scratch: usize,
    out: usize,
}

fn sizes(max_patches: usize, step_rows: usize, width: usize) -> Sizes {
    Sizes {
        x: max_patches * HIDDEN,
        ln: max_patches * HIDDEN,
        scratch: (max_patches * QKV).max(max_patches.min(step_rows) * MLP),
        out: max_patches / 4 * width,
    }
}

/// Bytes of the buffers of a tower for runs of up to `max_patches` patches: device and pinned memory, without the
/// weights ([`weight_bytes`]).
pub fn buffer_bytes(max_patches: usize, step_rows: usize, width: usize) -> usize {
    let s = sizes(max_patches, step_rows, width);
    let device = 2 * (s.x + s.ln + s.scratch + s.out) + 4 * max_patches;
    device + pinned_bytes(max_patches)
}

/// The part of [`buffer_bytes`] that is pinned host memory: the patches and their positions on their way up.
pub fn pinned_bytes(max_patches: usize) -> usize {
    2 * max_patches * PATCH_IN + 4 * max_patches
}

/// Bytes of the weight buffer of a tower with output width `width`.
pub fn weight_bytes(width: usize) -> usize {
    2 * Layout::new(width).0.len
}

/// `row | column << 16` of each patch of an `h x w` image (both even), in spatial-merge order: the 2 x 2 blocks in
/// raster order, the four patches of a block in raster order.
pub fn patch_ids(h: usize, w: usize) -> Vec<u32> {
    let mut ids = Vec::with_capacity(h * w);
    for br in 0..h / 2 {
        for bc in 0..w / 2 {
            for lr in 0..2 {
                for lc in 0..2 {
                    ids.push(((2 * br + lr) | ((2 * bc + lc) << 16)) as u32);
                }
            }
        }
    }
    ids
}

#[derive(Clone, Copy, Debug)]
struct Image {
    start: usize,
    rows: usize,
    h: usize,
    w: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Embed,
    /// LayerNorm, qkv, rope.
    Pre,
    Attend,
    /// Projection, LayerNorm, MLP.
    Post,
    Merge,
    Done,
}

/// The images of `grid_thw`, every frame one image, and their patches in all. An error for a grid the tower does
/// not take, and for more than `max_patches` patches.
fn plan_images(grid_thw: &[[u32; 3]], max_patches: usize) -> Result<(Vec<Image>, usize)> {
    let (mut images, mut total) = (Vec::new(), 0usize);
    for &[t, h, w] in grid_thw {
        let (h, w) = (h as usize, w as usize);
        if t == 0 || h < 2 || w < 2 || h % 2 != 0 || w % 2 != 0 || h > MAX_GRID || w > MAX_GRID {
            return Err(Error::Other(format!("vision: unusable image grid (t, h, w) = ({t}, {h}, {w})")));
        }
        for _ in 0..t {
            let rows = h.saturating_mul(w);
            if rows > max_patches - total {
                return Err(Error::Other(format!("vision: more than {max_patches} patches")));
            }
            images.push(Image { start: total, rows, h, w });
            total += rows;
        }
    }
    Ok((images, total))
}

/// `values` patch values are those of `total` patches, and there is a patch.
fn check_patches(values: usize, total: usize) -> Result<()> {
    if total == 0 || values != total * PATCH_IN {
        return Err(Error::Other(format!("vision: {values} patch values for {total} patches of {PATCH_IN}")));
    }
    Ok(())
}

/// The copy of rows `src_row .. src_row + n` of a run of `rows` rows of `width` values into a buffer of `len`
/// values from its row `dst_row` on: (first value in the source, first value in the buffer, values).
fn copy_span(rows: usize, width: usize, src_row: usize, n: usize, dst_row: usize, len: usize) -> Result<(usize, usize, usize)> {
    if src_row.checked_add(n).is_none_or(|end| end > rows) {
        return Err(Error::Other(format!("vision: {n} rows from row {src_row} of a run of {rows} rows")));
    }
    let end = dst_row.checked_add(n).and_then(|end| end.checked_mul(width));
    if end.is_none_or(|end| end > len) {
        return Err(Error::Other(format!("vision: {n} rows of {width} from row {dst_row} do not fit {len} values")));
    }
    Ok((src_row * width, dst_row * width, n * width))
}

/// The place in a run after the step that took `phase` up to row `end` of `rows`. A run of at most `step_rows`
/// patches takes a whole block in the step of its `Pre`.
fn advance(phase: Phase, block: usize, end: usize, rows: usize, step_rows: usize) -> (Phase, usize, usize) {
    if end < rows {
        return (phase, block, end);
    }
    let phase = if phase == Phase::Pre && rows <= step_rows { Phase::Post } else { phase };
    let (next, block) = match phase {
        Phase::Embed => (Phase::Pre, block),
        Phase::Pre => (Phase::Attend, block),
        Phase::Attend => (Phase::Post, block),
        Phase::Post if block + 1 < DEPTH => (Phase::Pre, block + 1),
        Phase::Post => (Phase::Merge, block + 1),
        Phase::Merge | Phase::Done => (Phase::Done, block),
    };
    (next, block, 0)
}

/// The number of [`VisionTower::step`] calls of a run of `patches` patches by a tower with `step_rows`. It does not
/// depend on how the patches divide into images.
pub fn step_count(patches: usize, step_rows: usize) -> usize {
    match patches.div_ceil(step_rows) {
        // The embedding, the blocks, the merger.
        0 | 1 => DEPTH + 2,
        chunks => chunks * (3 * DEPTH + 2),
    }
}

struct Kernels {
    pos: Function,
    norm: Function,
    rope: Function,
    attend: Function,
    gemm: Function,
}

pub struct VisionTower {
    k: Kernels,
    at: Layout,
    width: usize,
    max_patches: usize,
    step_rows: usize,
    weights: DeviceBuffer<u16>,
    x: DeviceBuffer<u16>,
    ln: DeviceBuffer<u16>,
    scratch: DeviceBuffer<u16>,
    out: DeviceBuffer<u16>,
    ids: DeviceBuffer<u32>,
    host_patches: HostBuffer<u16>,
    host_ids: HostBuffer<u32>,
    /// After the last `begin`'s uploads: until it completes, the pinned buffers must not change.
    uploaded: Event,
    images: Vec<Image>,
    /// See `VisionTower::set_wrong_positions`.
    #[cfg(feature = "vision-control")]
    wrong_positions: bool,
    rows: usize,
    phase: Phase,
    block: usize,
    row: usize,
}

fn cuda(rc: sys::CUresult, what: &str) -> Result<()> {
    if rc == sys::CUresult::CUDA_SUCCESS { Ok(()) } else { Err(Error::Other(format!("vision: {what}: {rc:?}"))) }
}

/// The address of value `at` of a BF16 buffer.
fn bf16_at(b: &DeviceBuffer<u16>, at: usize) -> CUdeviceptr {
    b.device_ptr() + 2 * at as u64
}

impl VisionTower {
    /// Loads the kernels from `module` (a `dgx_kernels` image), uploads the weights and allocates every buffer for
    /// runs of up to `max_patches` patches. `step_rows` (a multiple of 4) bounds a step's work: the patches that one
    /// step takes through a phase. `pos_sum` picks the rounding of the position embeddings.
    pub fn new(
        ctx: &Arc<Context>,
        module: &Arc<Module>,
        w: VisionWeights,
        max_patches: usize,
        step_rows: usize,
        pos_sum: PosSum,
    ) -> Result<Self> {
        if step_rows < 4 || !step_rows.is_multiple_of(4) || max_patches < 4 || !max_patches.is_multiple_of(4) {
            return Err(Error::Other(format!(
                "vision: max_patches {max_patches} and step_rows {step_rows} must be multiples of 4, at least 4"
            )));
        }
        let k = Kernels {
            pos: module.function(pos_sum.kernel())?,
            norm: module.function(names::VIT_NORM)?,
            rope: module.function(names::VIT_ROPE)?,
            attend: module.function(names::VIT_ATTEND)?,
            gemm: module.function(names::VIT_GEMM)?,
        };
        let width = w.out_width();
        let (at, spans) = Layout::new(width);
        let weights = DeviceBuffer::<u16>::alloc(ctx, at.len)?;
        let rope = vk::rope_table();
        let upload = Stream::new(ctx)?;
        let parts = tensors(&w, &rope);
        assert_eq!(parts.len(), spans.len(), "the layout and the tensor list differ");
        // Every length is checked before the first copy: a panic must not unwind with copies queued.
        assert!(parts.iter().zip(&spans).all(|(t, &(_, n))| t.len() == n), "the layout and the tensor list differ");
        let mut queued = Ok(());
        for (t, &(off, n)) in parts.iter().zip(&spans) {
            // SAFETY: the source lives until the synchronize below, and the span lies in the buffer.
            let rc = unsafe { sys::cuMemcpyHtoDAsync_v2(bf16_at(&weights, off), t.as_ptr().cast(), 2 * n, upload.raw()) };
            queued = cuda(rc, "weight upload");
            if queued.is_err() {
                break;
            }
        }
        // Also after a failed copy: the earlier ones still read the sources.
        let done = upload.synchronize();
        queued?;
        done?;
        let s = sizes(max_patches, step_rows, width);
        Ok(Self {
            k,
            at,
            width,
            max_patches,
            step_rows,
            weights,
            x: DeviceBuffer::alloc(ctx, s.x)?,
            ln: DeviceBuffer::alloc(ctx, s.ln)?,
            scratch: DeviceBuffer::alloc(ctx, s.scratch)?,
            out: DeviceBuffer::alloc(ctx, s.out)?,
            ids: DeviceBuffer::alloc(ctx, max_patches)?,
            host_patches: HostBuffer::alloc_zeroed(ctx, max_patches * PATCH_IN)?,
            host_ids: HostBuffer::alloc_zeroed(ctx, max_patches)?,
            uploaded: Event::new(ctx)?,
            images: Vec::new(),
            #[cfg(feature = "vision-control")]
            wrong_positions: false,
            rows: 0,
            phase: Phase::Done,
            block: 0,
            row: 0,
        })
    }

    pub fn out_width(&self) -> usize {
        self.width
    }

    pub fn max_patches(&self) -> usize {
        self.max_patches
    }

    /// The number of [`step`](Self::step) calls of a run of `patches` patches ([`step_count`]).
    pub fn steps_for(&self, patches: usize) -> usize {
        step_count(patches, self.step_rows)
    }

    /// For a check's control, from the next `begin` on: each patch of an image gets the position (embedding and rope)
    /// of the image's patch from the other end, while its pixels and its place in the output stay.
    #[cfg(feature = "vision-control")]
    pub fn set_wrong_positions(&mut self, on: bool) {
        self.wrong_positions = on;
    }

    /// Whether [`begin`](Self::begin) can start now: the last run's uploads are done. Its steps need not be.
    pub fn ready(&self) -> Result<bool> {
        Ok(self.uploaded.query()?)
    }

    /// Starts a run. `grid_thw` has the processor's (t, h, w) of each image, h and w in patches; every frame is an
    /// image of its own. `patches` is `[sum of t h w][1536]`, f32, in the processor's order: frame by frame, patches in
    /// spatial-merge order, each patch's values as channel, frame pair, row, column. An earlier run is dropped, as by
    /// [`abandon`](Self::abandon).
    ///
    /// Fails, without waiting, while the previous `begin`'s uploads are still queued behind other work on their stream
    /// (see [`ready`](Self::ready)). A call that fails a check changes nothing.
    pub fn begin(&mut self, stream: &Stream, patches: &[f32], grid_thw: &[[u32; 3]]) -> Result<()> {
        // The reference casts the patches to BF16 before its first layer. They are cast into the pinned buffer, so a
        // run makes no copy of its own.
        self.start(stream, patches.len(), grid_thw, |to| {
            for (to, &v) in to.iter_mut().zip(patches) {
                *to = f32_to_bf16(v);
            }
        })
    }

    /// [`begin`](Self::begin) for patches that are BF16 bits already: one copy into the pinned buffer.
    pub fn begin_bf16(&mut self, stream: &Stream, patches: &[u16], grid_thw: &[[u32; 3]]) -> Result<()> {
        self.start(stream, patches.len(), grid_thw, |to| to.copy_from_slice(patches))
    }

    /// Drops the run, if there is one: for a cancelled request or a reset. It has no tokens then.
    ///
    /// Steps of the dropped run that are still queued run as they were launched, and harm nothing. A kernel got its
    /// arguments at its launch and touches only the tower's device buffers. The next `begin` writes those only by
    /// copies queued on the stream, so after those kernels; what it writes at once, on the CPU, is the pinned
    /// buffers, which only the previous uploads read, and it refuses until they are done. This holds when the next run
    /// is on the same stream, or on one ordered after the dropped run's work: after a reset that makes a new stream,
    /// synchronize the old one first.
    pub fn abandon(&mut self) {
        self.phase = Phase::Done;
        self.rows = 0;
        self.block = 0;
        self.row = 0;
        self.images.clear();
    }

    /// Fills the pinned patch buffer with `fill` and queues the uploads of a run of `values` patch values.
    fn start(&mut self, stream: &Stream, values: usize, grid_thw: &[[u32; 3]], fill: impl FnOnce(&mut [u16])) -> Result<()> {
        if !self.ready()? {
            return Err(Error::Other("vision: the previous run's patches are not uploaded yet".into()));
        }
        let (images, total) = plan_images(grid_thw, self.max_patches)?;
        check_patches(values, total)?;
        // Every check is passed: from here on the tower changes.
        self.abandon();
        self.images = images;
        fill(&mut self.host_patches.as_mut_slice()[..values]);
        for im in &self.images {
            let ids = &mut self.host_ids.as_mut_slice()[im.start..im.start + im.rows];
            ids.copy_from_slice(&patch_ids(im.h, im.w));
            #[cfg(feature = "vision-control")]
            if self.wrong_positions {
                ids.reverse();
            }
        }
        // SAFETY: both sources are pinned and unchanged until `uploaded` completes; both targets are large enough.
        let rc = unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                self.scratch.device_ptr(),
                self.host_patches.as_slice().as_ptr().cast(),
                2 * total * PATCH_IN,
                stream.raw(),
            )
        };
        cuda(rc, "patch upload")?;
        // SAFETY: as above.
        let rc = unsafe {
            sys::cuMemcpyHtoDAsync_v2(self.ids.device_ptr(), self.host_ids.as_slice().as_ptr().cast(), 4 * total, stream.raw())
        };
        // Recorded also when the second copy fails: the first one still reads its pinned buffer.
        self.uploaded.record(stream)?;
        cuda(rc, "patch position upload")?;
        self.rows = total;
        self.phase = Phase::Embed;
        Ok(())
    }

    /// Launches the next piece of the run on `stream` (the stream of `begin`, or one ordered after it). True while
    /// more steps remain.
    pub fn step(&mut self, stream: &Stream) -> Result<bool> {
        let (r0, r1) = (self.row, (self.row + self.step_rows).min(self.rows));
        match self.phase {
            Phase::Done => return Ok(false),
            Phase::Embed => self.embed(stream, r0, r1)?,
            Phase::Pre if self.rows <= self.step_rows => {
                self.pre(stream, 0, self.rows)?;
                self.attend(stream, 0, self.rows)?;
                self.post(stream, 0, self.rows)?;
            }
            Phase::Pre => self.pre(stream, r0, r1)?,
            Phase::Attend => self.attend(stream, r0, r1)?,
            Phase::Post => self.post(stream, r0, r1)?,
            Phase::Merge => self.merge(stream, r0, r1)?,
        }
        (self.phase, self.block, self.row) = advance(self.phase, self.block, r1, self.rows, self.step_rows);
        Ok(self.phase != Phase::Done)
    }

    /// Queues on `stream` a copy of rows `src_row .. src_row + n` of the finished run's image tokens,
    /// `[rows][width]`, into `dst` from its row `dst_row` on: the tower's own buffer holds them only until the next
    /// run. Both ranges are checked. `stream` is the run's stream or one ordered after it; the next run may begin at
    /// once if it runs behind this copy. `dst` must live until the stream has passed the copy. Nothing waits.
    pub fn copy_rows(&self, stream: &Stream, src_row: usize, n: usize, dst: &DeviceBuffer<u16>, dst_row: usize) -> Result<()> {
        let tokens = self.finish()?;
        let (from, to, values) = copy_span(tokens.rows, tokens.width, src_row, n, dst_row, dst.len())?;
        if values == 0 {
            return Ok(());
        }
        // SAFETY: `copy_span` placed the source inside the run's rows and the target inside `dst`.
        let rc = unsafe { sys::cuMemcpyDtoDAsync_v2(bf16_at(dst, to), tokens.ptr + 2 * from as u64, 2 * values, stream.raw()) };
        cuda(rc, "image token copy")
    }

    /// The image tokens, once `step` has returned false. They are on the device when the stream reaches this point.
    pub fn finish(&self) -> Result<VisionTokens> {
        if self.phase != Phase::Done || self.rows == 0 {
            return Err(Error::Other("vision: the run has steps left, or there is no run".into()));
        }
        Ok(VisionTokens { ptr: self.out.device_ptr(), rows: self.rows / 4, width: self.width })
    }

    /// For comparisons with the reference: how many whole states the run has produced so far (the patch embedding,
    /// then one per block). Right after the step that raises this number, [`hidden`](Self::hidden) holds that state.
    pub fn states_done(&self) -> usize {
        match self.phase {
            Phase::Embed => 0,
            Phase::Pre | Phase::Attend | Phase::Post => 1 + self.block,
            Phase::Merge | Phase::Done if self.rows > 0 => 1 + DEPTH,
            Phase::Merge | Phase::Done => 0,
        }
    }

    /// The hidden states, BF16 `[patches][1152]`, and the number of patches. Read only after synchronizing the stream.
    pub fn hidden(&self) -> (&DeviceBuffer<u16>, usize) {
        (&self.x, self.rows)
    }

    /// The parts of rows `r0 .. r1` by image: (image, first, end), relative to the image.
    fn by_image(&self, r0: usize, r1: usize) -> impl Iterator<Item = (Image, usize, usize)> + '_ {
        self.images.iter().filter_map(move |&im| {
            let (a, b) = (r0.max(im.start), r1.min(im.start + im.rows));
            (a < b).then(|| (im, a - im.start, b - im.start))
        })
    }

    fn weight(&self, at: usize) -> CUdeviceptr {
        bf16_at(&self.weights, at)
    }

    /// `y[m][n] = mode(x[m][k] w^T + bias, res)` with `vit_gemm`.
    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        stream: &Stream,
        x: CUdeviceptr,
        lin: Lin,
        res: CUdeviceptr,
        y: CUdeviceptr,
        (m, k, n): (usize, usize, usize),
        mode: Epilogue,
    ) -> Result<()> {
        let (gx, gy) = vk::gemm_grid(m, n);
        let cfg = LaunchConfig { grid: (gx, gy, 1), block: (vk::THREADS, 1, 1), shared_mem_bytes: 0, pdl: false };
        let (w, bias) = (self.weight(lin.w), self.weight(lin.bias));
        let (m, k, n, mode) = (m as i32, k as i32, n as i32, mode as i32);
        // SAFETY: the parameters are vit_gemm's; every buffer holds its matrix.
        unsafe { stream.launch(&self.k.gemm, &cfg, &mut args![x, w, bias, res, y, m, k, n, mode])? };
        Ok(())
    }

    fn norm(&self, stream: &Stream, x: CUdeviceptr, norm: Nrm, y: CUdeviceptr, rows: usize) -> Result<()> {
        let cfg = LaunchConfig::linear(vk::norm_grid(rows), vk::THREADS);
        let (w, b, rows) = (self.weight(norm.w), self.weight(norm.b), rows as i32);
        // SAFETY: the parameters are vit_norm's.
        unsafe { stream.launch(&self.k.norm, &cfg, &mut args![x, w, b, rows, y])? };
        Ok(())
    }

    fn embed(&self, stream: &Stream, r0: usize, r1: usize) -> Result<()> {
        let table = self.weight(self.at.pos);
        for (im, a, b) in self.by_image(r0, r1) {
            let first = im.start + a;
            let ids = self.ids.device_ptr() + 4 * first as u64;
            let out = bf16_at(&self.x, first * HIDDEN);
            let (rows, h_scale, w_scale) = ((b - a) as i32, vk::pos_scale(im.h), vk::pos_scale(im.w));
            let cfg = LaunchConfig::linear(vk::elem_grid((b - a) * HIDDEN), vk::THREADS);
            // SAFETY: the parameters are vit_pos's.
            unsafe { stream.launch(&self.k.pos, &cfg, &mut args![table, ids, rows, h_scale, w_scale, out])? };
        }
        let x = bf16_at(&self.x, r0 * HIDDEN);
        let patches = bf16_at(&self.scratch, r0 * PATCH_IN);
        self.gemm(stream, patches, self.at.patch, x, x, (r1 - r0, PATCH_IN, HIDDEN), Epilogue::Add)
    }

    fn pre(&self, stream: &Stream, r0: usize, r1: usize) -> Result<()> {
        let (b, m) = (self.at.blocks[self.block], r1 - r0);
        let (x, ln) = (bf16_at(&self.x, r0 * HIDDEN), bf16_at(&self.ln, r0 * HIDDEN));
        let qkv = bf16_at(&self.scratch, r0 * QKV);
        self.norm(stream, x, b.norm1, ln, m)?;
        self.gemm(stream, ln, b.qkv, 0, qkv, (m, HIDDEN, QKV), Epilogue::Plain)?;
        let ids = self.ids.device_ptr() + 4 * r0 as u64;
        let (table, max_pos, rows) = (self.weight(self.at.rope), MAX_GRID as i32, m as i32);
        let cfg = LaunchConfig::linear(vk::elem_grid(m * HIDDEN), vk::THREADS);
        // SAFETY: the parameters are vit_rope's.
        unsafe { stream.launch(&self.k.rope, &cfg, &mut args![qkv, ids, table, max_pos, rows])? };
        Ok(())
    }

    /// Attention for the query rows `r0 .. r1`; every row's qkv is ready.
    fn attend(&self, stream: &Stream, r0: usize, r1: usize) -> Result<()> {
        let (qkv, out) = (self.scratch.device_ptr(), self.ln.device_ptr());
        for (im, a, b) in self.by_image(r0, r1) {
            let (gx, gy) = vk::attend_grid(b - a);
            let cfg = LaunchConfig { grid: (gx, gy, 1), block: (vk::ATTEND_THREADS, 1, 1), shared_mem_bytes: 0, pdl: false };
            let (seg0, n, q0, q1) = (im.start as i32, im.rows as i32, a as i32, b as i32);
            // SAFETY: the parameters are vit_attend's.
            unsafe { stream.launch(&self.k.attend, &cfg, &mut args![qkv, seg0, n, q0, q1, out])? };
        }
        Ok(())
    }

    fn post(&self, stream: &Stream, r0: usize, r1: usize) -> Result<()> {
        let (b, m) = (self.at.blocks[self.block], r1 - r0);
        let (x, ln) = (bf16_at(&self.x, r0 * HIDDEN), bf16_at(&self.ln, r0 * HIDDEN));
        // The qkv rows are no longer needed: the MLP's inner rows go to the start of the scratch buffer.
        let inner = self.scratch.device_ptr();
        self.gemm(stream, ln, b.proj, x, x, (m, HIDDEN, HIDDEN), Epilogue::Add)?;
        self.norm(stream, x, b.norm2, ln, m)?;
        self.gemm(stream, ln, b.fc1, 0, inner, (m, HIDDEN, MLP), Epilogue::GeluTanh)?;
        self.gemm(stream, inner, b.fc2, x, x, (m, MLP, HIDDEN), Epilogue::Add)
    }

    fn merge(&self, stream: &Stream, r0: usize, r1: usize) -> Result<()> {
        let (m, tokens) = (r1 - r0, (r1 - r0) / 4);
        let (x, ln) = (bf16_at(&self.x, r0 * HIDDEN), bf16_at(&self.ln, r0 * HIDDEN));
        let inner = self.scratch.device_ptr();
        let out = bf16_at(&self.out, r0 / 4 * self.width);
        self.norm(stream, x, self.at.norm, ln, m)?;
        // Four rows of the normalised states are one row of MERGED values.
        self.gemm(stream, ln, self.at.fc1, 0, inner, (tokens, MERGED, MERGED), Epilogue::Gelu)?;
        self.gemm(stream, inner, self.at.fc2, 0, out, (tokens, MERGED, self.width), Epilogue::Plain)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patches_are_in_spatial_merge_order() {
        let got: Vec<(u32, u32)> = patch_ids(4, 6).iter().map(|&v| (v & 0xffff, v >> 16)).collect();
        // Two rows of three 2 x 2 blocks.
        assert_eq!(got.len(), 24);
        assert_eq!(got[..8], [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3)]);
        assert_eq!(got[12..16], [(2, 0), (2, 1), (3, 0), (3, 1)]);
        assert_eq!(got[23], (3, 5));
    }

    #[test]
    fn the_memory_for_a_4096_by_4096_picture() {
        // 256 x 256 patches in one image, steps of 4096 patches.
        let pinned = pinned_bytes(65_536);
        assert_eq!(pinned, 201_588_736);
        for (width, buffers, weights) in [(2048, 1_023_934_464, 893_734_912), (2560, 1_040_711_680, 898_454_528)] {
            let (b, w) = (buffer_bytes(65_536, 4096, width), weight_bytes(width));
            println!("width {width}: {} B on the device, {pinned} B pinned", b - pinned + w);
            assert_eq!((b, w), (buffers, weights));
        }
    }

    #[test]
    fn grids_are_checked_and_frames_are_images() {
        let (images, total) = plan_images(&[[1, 4, 6], [2, 2, 2]], 32).unwrap();
        let spans: Vec<(usize, usize, usize, usize)> = images.iter().map(|i| (i.start, i.rows, i.h, i.w)).collect();
        assert_eq!((spans, total), (vec![(0, 24, 4, 6), (24, 4, 2, 2), (28, 4, 2, 2)], 32));
        // No image is no error here: a run without patches is, in `check_patches`.
        assert_eq!(plan_images(&[], 32).unwrap().1, 0);
        for bad in [[0, 4, 4], [1, 3, 4], [1, 4, 0], [1, 0, 4], [1, MAX_GRID as u32 + 2, 4]] {
            let e = plan_images(&[[1, 2, 2], bad], 1 << 20).unwrap_err().to_string();
            assert!(e.contains("unusable image grid"), "{bad:?}: {e}");
        }
        // One patch too many: in one image, over two, and over very many frames.
        for grids in [&[[1, 4, 10]][..], &[[1, 4, 6], [1, 2, 6]], &[[u32::MAX, 2, 2]], &[[1, 8192, 8192]]] {
            let e = plan_images(grids, 32).unwrap_err().to_string();
            assert!(e.contains("more than 32 patches"), "{grids:?}: {e}");
        }
    }

    #[test]
    fn patch_values_must_match_the_grids() {
        assert!(check_patches(4 * PATCH_IN, 4).is_ok());
        for (values, total) in [(0, 0), (4 * PATCH_IN - 1, 4), (4 * PATCH_IN + 1, 4), (0, 4), (PATCH_IN, 0)] {
            assert!(check_patches(values, total).is_err(), "{values} values, {total} patches");
        }
    }

    #[test]
    fn copied_rows_stay_inside_the_run_and_the_destination() {
        const W: usize = 2048;
        // A run of 8 rows into a buffer of 11.
        let span = |src_row, n, dst_row| copy_span(8, W, src_row, n, dst_row, 11 * W);
        assert_eq!(span(0, 8, 0).unwrap(), (0, 0, 8 * W));
        assert_eq!(span(3, 5, 6).unwrap(), (3 * W, 6 * W, 5 * W));
        assert_eq!(span(8, 0, 11).unwrap().2, 0);
        for (src_row, n) in [(0, 9), (5, 4), (8, 1), (9, 0), (usize::MAX, 1), (1, usize::MAX)] {
            let e = span(src_row, n, 0).unwrap_err().to_string();
            assert!(e.contains("of a run of 8 rows"), "{n} from {src_row}: {e}");
        }
        for (n, dst_row) in [(8, 4), (1, 11), (0, 12), (1, usize::MAX), (2, usize::MAX / 2)] {
            let e = span(0, n, dst_row).unwrap_err().to_string();
            assert!(e.contains("do not fit"), "{n} at {dst_row}: {e}");
        }
        // One value short of the last row.
        assert!(copy_span(8, W, 0, 8, 0, 8 * W - 1).is_err());
    }

    /// Walks a run's places as `step` does: (steps, patches taken through each phase of each block).
    fn walk(rows: usize, step_rows: usize) -> (usize, [usize; 3]) {
        let (mut phase, mut block, mut row) = (Phase::Embed, 0, 0);
        let (mut steps, mut seen) = (0, [0usize; 3]);
        let (mut blocks_of_attend, mut last) = (0, None);
        while phase != Phase::Done {
            let end = (row + step_rows).min(rows);
            let small = phase == Phase::Pre && rows <= step_rows;
            match phase {
                Phase::Pre if small => (seen, blocks_of_attend) = ([seen[0] + rows, seen[1] + rows, seen[2] + rows], blocks_of_attend + 1),
                Phase::Pre => seen[0] += end - row,
                Phase::Attend => seen[1] += end - row,
                Phase::Post => seen[2] += end - row,
                Phase::Embed | Phase::Merge | Phase::Done => {}
            }
            if phase == Phase::Attend && last != Some((Phase::Attend, block)) {
                blocks_of_attend += 1;
            }
            last = Some((phase, block));
            steps += 1;
            assert!(steps <= 100_000, "the run does not end");
            (phase, block, row) = advance(phase, block, end, rows, step_rows);
        }
        assert_eq!((block, blocks_of_attend), (DEPTH, DEPTH), "{rows} patches in steps of {step_rows}");
        (steps, seen)
    }

    #[test]
    fn a_run_takes_step_count_steps_and_every_patch_through_every_phase() {
        for (rows, step_rows, steps) in [
            (4, 4096, 29),
            (1024, 4096, 29),
            (4096, 4096, 29),
            (4100, 4096, 166),
            (16_384, 4096, 332),
            (65_536, 4096, 1328),
            (65_536, 1024, 5312),
        ] {
            assert_eq!(step_count(rows, step_rows), steps, "{rows} patches in steps of {step_rows}");
            assert_eq!(walk(rows, step_rows), (steps, [rows * DEPTH; 3]), "{rows} patches in steps of {step_rows}");
        }
    }

    #[test]
    fn the_weight_layout_is_aligned_and_disjoint() {
        let (at, spans) = Layout::new(2048);
        // 3 patch and position tensors, 12 a block, 6 of the merger, the rope table.
        assert_eq!(spans.len(), 3 + 12 * DEPTH + 6 + 1);
        let mut end = 0;
        for &(off, n) in &spans {
            assert!(off.is_multiple_of(ALIGN) && off >= end && n > 0);
            end = off + n;
        }
        assert!(end <= at.len);
        assert_eq!((at.patch.w, at.patch.bias), (0, HIDDEN * PATCH_IN));
    }
}
