//! Runs the vision tower on one image's patches from a file, for comparison
//! with a dump of the reference, or times its steps. It uses the GPU.
//!
//! ```text
//! vision_run [--pos-once] CHECKPOINT_DIR PATCHES H W OUTPUT [STATES]
//! vision_run [--pos-once] --time CHECKPOINT_DIR
//! ```
//!
//! `--pos-once` adds the position embeddings' four products in FP32 and rounds
//! once ([`PosSum::Once`]); without it each partial sum is rounded to BF16.
//!
//! PATCHES: f32 little-endian `[H * W][1536]`, patches in spatial-merge order.
//! H, W: the grid in patches. OUTPUT: f32 little-endian `[H * W / 4][width]`.
//! STATES, if given: f32 little-endian `[28][H * W][1152]`, the patch embedding
//! (with positions) and then the output of each of the 27 blocks.
//!
//! `--time` runs one square image of 1,024, 4,096, 16,384 and 65,536 patches
//! through a tower for 65,536, in steps of 4,096 patches, on a stream of its
//! own. For each size it prints the number of steps, the longest step (the
//! median of three runs, by events on the stream) and the run. Then it checks,
//! at 1,024 and 16,384 patches, that a run which begins behind the queued steps
//! of an abandoned one gives the same bits as alone, and that `copy_rows`
//! keeps them while the next run is queued. A difference is an error.

use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context as _, Result, ensure};
use dgx_engine::vision::{VisionTower, buffer_bytes, step_count, weight_bytes};
use dgx_gpu::{Context, DeviceBuffer, Event, Module, Stream, sys};
use dgx_kernels::vision::{PATCH_IN, PosSum};
use dgx_loader::vision::f32_to_bf16;

const STEP_ROWS: usize = 4096;
/// The sizes of `--time`, as the sides of a square image in patches.
const SIDES: [u32; 4] = [32, 64, 128, 256];
/// Timed runs of each size, after one that is not timed.
const RUNS: usize = 3;

/// BF16 values at a device address.
fn read(ptr: sys::CUdeviceptr, n: usize) -> Result<Vec<u16>> {
    let mut v = vec![0u16; n];
    // SAFETY: `ptr` holds `n` values and the stream that wrote them is synchronized.
    let rc = unsafe { sys::cuMemcpyDtoH_v2(v.as_mut_ptr().cast(), ptr, 2 * n) };
    ensure!(rc == sys::CUresult::CUDA_SUCCESS, "cuMemcpyDtoH: {rc:?}");
    Ok(v)
}

/// BF16 values at a device address as f32 little-endian bytes.
fn read_bf16(ptr: sys::CUdeviceptr, n: usize) -> Result<Vec<u8>> {
    Ok(read(ptr, n)?.iter().flat_map(|&b| f32::from_bits((b as u32) << 16).to_le_bytes()).collect())
}

/// `n` BF16 values in -1 .. 1 that do not repeat soon.
fn noise(n: usize, seed: u64) -> Vec<u16> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            f32_to_bf16((x >> 40) as f32 / (1u64 << 23) as f32 - 1.0)
        })
        .collect()
}

/// Queues every step left of the run.
fn finish_steps(tower: &mut VisionTower, stream: &Stream) -> Result<()> {
    while tower.step(stream)? {}
    Ok(())
}

/// The table of `--time`.
fn time_steps(ctx: &Arc<Context>, tower: &mut VisionTower, stream: &Stream, patches: &[u16]) -> Result<()> {
    let largest = tower.max_patches();
    let events = (0..=step_count(largest, STEP_ROWS)).map(|_| Event::new(ctx)).collect::<Result<Vec<_>, _>>()?;
    println!("one square image, steps of {STEP_ROWS} patches");
    println!("patches  steps  longest_step_ms  at_step  run_ms");
    for side in SIDES {
        let n = (side * side) as usize;
        let (grid, patches, steps) = ([[1, side, side]], &patches[..n * PATCH_IN], step_count(n, STEP_ROWS));
        tower.begin_bf16(stream, patches, &grid)?;
        finish_steps(tower, stream)?;
        stream.synchronize()?;
        let mut ms = vec![[0.0f32; RUNS]; steps];
        for run in 0..RUNS {
            tower.begin_bf16(stream, patches, &grid)?;
            events[0].record(stream)?;
            let mut done = 0;
            loop {
                let more = tower.step(stream)?;
                done += 1;
                ensure!(done <= steps, "more than the {steps} steps of step_count");
                events[done].record(stream)?;
                if !more {
                    break;
                }
            }
            ensure!(done == steps, "{done} steps, step_count says {steps}");
            stream.synchronize()?;
            for (k, step) in ms.iter_mut().enumerate() {
                step[run] = events[k + 1].elapsed_ms_since(&events[k])?;
            }
        }
        let medians: Vec<f32> = ms
            .iter_mut()
            .map(|step| {
                step.sort_by(f32::total_cmp);
                step[RUNS / 2]
            })
            .collect();
        let (at, longest) = medians.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).context("no step")?;
        let total: f32 = medians.iter().sum();
        println!("{n:7}  {steps:5}  {longest:15.3}  {:7}  {total:.1}", at + 1);
    }
    Ok(())
}

/// A run behind the queued steps of an abandoned one, and `copy_rows` with the next run queued behind it.
fn check_abandon(ctx: &Arc<Context>, tower: &mut VisionTower, stream: &Stream, side: u32) -> Result<()> {
    let n = (side * side) as usize;
    let grid = [[1, side, side]];
    let (dropped, kept) = (noise(n * PATCH_IN, 2), noise(n * PATCH_IN, 3));
    let (rows, width) = (n / 4, tower.out_width());

    tower.begin_bf16(stream, &kept, &grid)?;
    finish_steps(tower, stream)?;
    let tokens = tower.finish()?;
    stream.synchronize()?;
    let alone = read(tokens.ptr, rows * width)?;

    tower.begin_bf16(stream, &dropped, &grid)?;
    for _ in 0..10 {
        tower.step(stream)?;
    }
    tower.abandon();
    ensure!(tower.finish().is_err(), "an abandoned run has tokens");
    while !tower.ready()? {
        std::thread::yield_now();
    }
    let queued = !stream.query()?;
    tower.begin_bf16(stream, &kept, &grid)?;
    finish_steps(tower, stream)?;

    // The rows are copied in two parts, the later ones first, behind 8 rows that stay zero.
    let (at, split) = (8, rows / 3);
    let mut dst = DeviceBuffer::<u16>::alloc(ctx, (at + rows) * width)?;
    dst.memset_u8(0)?;
    ensure!(tower.copy_rows(stream, 0, rows, &dst, at + 1).is_err(), "copy_rows took rows that do not fit");
    ensure!(tower.copy_rows(stream, 1, rows, &dst, 0).is_err(), "copy_rows took rows past the run");
    tower.copy_rows(stream, split, rows - split, &dst, at)?;
    tower.copy_rows(stream, 0, split, &dst, at + rows - split)?;
    // The next run is queued behind the copies before they are waited for.
    while !tower.ready()? {
        std::thread::yield_now();
    }
    tower.begin_bf16(stream, &dropped, &grid)?;
    finish_steps(tower, stream)?;
    stream.synchronize()?;
    let got = read(dst.device_ptr(), (at + rows) * width)?;
    ensure!(got[..at * width].iter().all(|&v| v == 0), "copy_rows wrote before its first row");
    let want = alone[split * width..].iter().chain(&alone[..split * width]);
    let differ = got[at * width..].iter().zip(want).filter(|(a, b)| a != b).count();
    println!(
        "abandon and copy_rows, {n} patches: {} values, {differ} differ, steps queued at the next begin: {queued}",
        rows * width
    );
    ensure!(differ == 0, "a run behind an abandoned one differs from the same run alone");
    Ok(())
}

/// `--time`.
fn time(checkpoint: &Path, pos_sum: PosSum) -> Result<()> {
    let largest = (SIDES[SIDES.len() - 1] * SIDES[SIDES.len() - 1]) as usize;
    let weights = dgx_loader::vision::load(checkpoint)?;
    let ctx = Context::new(0)?;
    let module = Module::load(&ctx, dgx_kernels::FATBIN)?;
    let mut tower = VisionTower::new(&ctx, &module, weights, largest, STEP_ROWS, pos_sum)?;
    let stream = Stream::new(&ctx)?;
    time_steps(&ctx, &mut tower, &stream, &noise(largest * PATCH_IN, 1))?;
    // One step per block, then the chunked phases.
    check_abandon(&ctx, &mut tower, &stream, SIDES[0])?;
    check_abandon(&ctx, &mut tower, &stream, SIDES[2])
}

fn main() -> Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let pos_sum = if args.first().is_some_and(|a| a == "--pos-once") {
        args.remove(0);
        PosSum::Once
    } else {
        PosSum::EachStep
    };
    let usage = "usage: vision_run [--pos-once] CHECKPOINT_DIR PATCHES H W OUTPUT [STATES], or [--pos-once] --time CHECKPOINT_DIR";
    if args.first().is_some_and(|a| a == "--time") {
        ensure!(args.len() == 2, "{usage}");
        return time(Path::new(&args[1]), pos_sum);
    }
    ensure!(args.len() == 5 || args.len() == 6, "{usage}");
    let h: u32 = args[2].parse().context("H")?;
    let w: u32 = args[3].parse().context("W")?;
    let rows = (h as usize).checked_mul(w as usize).context("H x W")?;
    ensure!(rows > 0 && rows % 4 == 0, "H and W must be even");
    let raw = std::fs::read(&args[1]).with_context(|| args[1].clone())?;
    ensure!(raw.len() == rows * PATCH_IN * 4, "{}: {} bytes, expected {}", args[1], raw.len(), rows * PATCH_IN * 4);
    let patches: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

    let weights = dgx_loader::vision::load(Path::new(&args[0]))?;
    let width = weights.out_width();
    let ctx = Context::new(0)?;
    let module = Module::load(&ctx, dgx_kernels::FATBIN)?;
    let mut tower = VisionTower::new(&ctx, &module, weights, rows, STEP_ROWS, pos_sum)?;
    let (wb, bb) = (weight_bytes(width), buffer_bytes(rows, STEP_ROWS, width));
    eprintln!("{rows} patches, width {width}: {wb} bytes of weights, {bb} of buffers");
    let stream = Stream::new(&ctx)?;
    let mut states = match args.get(5) {
        Some(p) => Some(std::io::BufWriter::new(std::fs::File::create(p).with_context(|| p.clone())?)),
        None => None,
    };

    tower.begin(&stream, &patches, &[[1, h, w]])?;
    let (mut steps, mut written) = (0, 0);
    loop {
        let more = tower.step(&stream)?;
        steps += 1;
        if let Some(f) = states.as_mut()
            && tower.states_done() > written
        {
            stream.synchronize()?;
            let (x, n): (&DeviceBuffer<u16>, usize) = tower.hidden();
            f.write_all(&read_bf16(x.device_ptr(), n * 1152)?)?;
            written = tower.states_done();
        }
        if !more {
            break;
        }
    }
    let tokens = tower.finish()?;
    stream.synchronize()?;
    std::fs::write(&args[4], read_bf16(tokens.ptr, tokens.rows * tokens.width)?).with_context(|| args[4].clone())?;
    if let Some(f) = states.as_mut() {
        f.flush()?;
    }
    eprintln!("{steps} steps, {} image tokens", tokens.rows);
    Ok(())
}
