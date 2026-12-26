//! Compares the vision tower with a reference's dumps.
//!
//! ```text
//! vision_check [--pos-once] [--dump DIR] --ref DIR.. --checkpoint DIR                (uses the GPU)
//! vision_check [--pos-once] [--dump DIR] --exact DIR --ref DIR.. --checkpoint DIR    (uses the GPU)
//! vision_check --in0-cpu --ref DIR.. --checkpoint DIR                                (CPU only)
//! ```
//!
//! `--ref` may be given several times. With more than one, a picture is named
//! `<n>/<name>` after the n-th `--ref`, and one that is in two folders is run
//! once for each.
//!
//! `--ref DIR` holds one folder per prompt, or is such a folder. Each has
//! `answer.json` (`shapes`, `grids` as (t, h, w) in patches) and, for a prompt
//! with pictures, little-endian BF16 files: `c0-patches.bf16` `[P][1536]`,
//! `c0-out.bf16` `[P / 4][width]` and, for some, `c0-in0.bf16` (the input of
//! block 0) and `c0-b00.bf16` .. `c0-b26.bf16` (each block's output), each
//! `[P][1][1152]`. A prompt without pictures lists no shape and is passed over.
//! Every file is checked for presence and size before anything runs.
//!
//! Without `--exact`, each picture prompt runs twice: with its patches, and as
//! a control with every patch replaced by the next one. Per state (in0, b00 ..
//! b26, out) it prints the relative RMS error `|got - ref| / |ref|` and the
//! largest absolute error of both runs. The exit code is not zero if a file is
//! missing or of the wrong size, if nothing was compared, if a value is not
//! finite, or if the control's RMS error at `in0` or `out` is not at least three
//! times the real one. It sets no limit on the real run's error: read it.
//!
//! With `--exact DIR` the judge is the same tower computed in FP32, and the
//! reference's server is measured against it too. `DIR` holds little-endian
//! FP32: `<name>.f32` `[P / 4][width]` and, for a prompt with block states,
//! `<name>-in0.f32` and `<name>-b00.f32` .. `-b26.f32`, each `[P][1152]`. A
//! prompt's line has `ours` (this tower) and `server` (the reference's dump),
//! each `|got - exact| / |exact|`, and their ratio; a line per block state
//! follows. The control runs with the patches' positions mirrored
//! (`CONTROL` lines). The last line is
//! `EXACT pictures N ours mean M max X server mean M max X`. The exit code only
//! says that everything ran: a missing, short or non-finite input is an error,
//! and no error limit is applied. The control is a part of the tower that only a
//! build with `--features vision-control` has; `--exact` is refused without it.
//!
//! `--dump DIR` writes what the real run computed, as little-endian BF16:
//! `DIR/<name>.bf16` `[P / 4][width]` and, for a prompt with block states,
//! `DIR/<name>-in0.bf16` and `DIR/<name>-b00.bf16` .. `-b26.bf16`, each
//! `[P][1152]`; with several `--ref` under `DIR/<n>/`.
//!
//! `--in0-cpu` computes patch embedding plus position embedding on the CPU, with
//! each way of rounding the position embedding, and counts the values equal in
//! bits to `c0-in0`.

use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, bail, ensure};
use dgx_engine::vision::{VisionTower, patch_ids};
use dgx_gpu::{Context, DeviceBuffer, Module, Stream, sys};
use dgx_kernels::vision::{HIDDEN, PATCH_IN, PosSum, pos_corners, pos_scale};
use dgx_loader::vision::{DEPTH, VisionWeights, f32_to_bf16};

const STEP_ROWS: usize = 4096;
/// How many times the real run's RMS error the control's must be.
const CLEARLY_WORSE: f64 = 3.0;

/// One prompt's pictures in the reference.
struct Picture {
    /// The prompt folder's name.
    name: String,
    /// Which `--ref` it came from, from 1.
    set: usize,
    /// The name in the report.
    label: String,
    dir: PathBuf,
    grids: Vec<[u32; 3]>,
    patches: usize,
    width: usize,
    /// It has in0 and every block's output.
    states: bool,
}

/// The name of state `s`: 0 is the input of block 0, then one per block, then the tower's output.
fn state_name(s: usize) -> String {
    match s {
        0 => "in0".into(),
        s if s <= DEPTH => format!("b{:02}", s - 1),
        _ => "out".into(),
    }
}

impl Picture {
    fn file(&self, what: &str) -> Result<Vec<u16>> {
        let path = self.dir.join(format!("c0-{what}.bf16"));
        let raw = std::fs::read(&path).with_context(|| path.display().to_string())?;
        Ok(raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    }
}

/// The prompt folder `dir`: None if it has no picture.
fn read_prompt(dir: &Path) -> Result<Option<Picture>> {
    let path = dir.join("answer.json");
    let text = std::fs::read_to_string(&path).with_context(|| path.display().to_string())?;
    let json: serde_json::Value = serde_json::from_str(&text).with_context(|| path.display().to_string())?;
    let numbers = |v: &serde_json::Value| -> Option<Vec<usize>> { v.as_array()?.iter().map(|x| Some(x.as_u64()? as usize)).collect() };
    let shapes = json["shapes"].as_object().with_context(|| format!("{}: no shapes", path.display()))?;
    let grids = json["grids"].as_array().with_context(|| format!("{}: no grids", path.display()))?;
    if shapes.is_empty() && grids.is_empty() {
        return Ok(None);
    }
    let grids = grids
        .iter()
        .map(|g| match numbers(g).as_deref() {
            Some(&[t, h, w]) => Ok([t as u32, h as u32, w as u32]),
            _ => bail!("{}: a grid is not (t, h, w)", path.display()),
        })
        .collect::<Result<Vec<_>>>()?;
    let patches: usize = grids.iter().map(|g| g.iter().map(|&v| v as usize).product::<usize>()).sum();
    ensure!(patches > 0 && patches % 4 == 0, "{}: {patches} patches", path.display());

    let states: Vec<String> = (0..=DEPTH).map(|s| format!("c0-{}.bf16", state_name(s))).collect();
    let has_states = states.iter().any(|f| shapes.contains_key(f));
    for name in shapes.keys() {
        let known = name == "c0-patches.bf16" || name == "c0-out.bf16" || states.contains(name);
        ensure!(known, "{}: it lists {name}, which this program does not compare", path.display());
    }
    // (file, shape); the output's width is read from the list and checked against the tower later.
    let shape_of = |name: &str| -> Result<Vec<usize>> {
        shapes.get(name).and_then(numbers).with_context(|| format!("{}: {name} is not listed", path.display()))
    };
    let out = shape_of("c0-out.bf16")?;
    ensure!(out.len() == 2 && out[0] == patches / 4, "{}: c0-out.bf16 is {out:?}", path.display());
    let mut files = vec![("c0-patches.bf16".to_string(), vec![patches, PATCH_IN]), ("c0-out.bf16".into(), out.clone())];
    if has_states {
        files.extend(states.iter().map(|f| (f.clone(), vec![patches, 1, HIDDEN])));
    }
    for (name, want) in &files {
        let got = shape_of(name)?;
        ensure!(&got == want, "{}: {name} is {got:?}, expected {want:?}", path.display());
        let file = dir.join(name);
        let len = std::fs::metadata(&file).with_context(|| format!("{}: missing", file.display()))?.len();
        let bytes = 2 * want.iter().product::<usize>() as u64;
        ensure!(len == bytes, "{}: {len} bytes, expected {bytes}", file.display());
    }
    let name = dir.file_name().map_or_else(|| dir.display().to_string(), |n| n.to_string_lossy().into_owned());
    let (set, label) = (1, name.clone());
    Ok(Some(Picture { name, set, label, dir: dir.to_path_buf(), grids, patches, width: out[1], states: has_states }))
}

/// Every picture prompt under `root`. All problems are reported together.
fn scan(root: &Path) -> Result<Vec<Picture>> {
    let mut dirs = if root.join("answer.json").is_file() {
        vec![root.to_path_buf()]
    } else {
        let entries = std::fs::read_dir(root).with_context(|| root.display().to_string())?;
        let mut dirs = Vec::new();
        for e in entries {
            let path = e?.path();
            if path.is_dir() {
                dirs.push(path);
            }
        }
        dirs
    };
    dirs.sort();
    let (mut pictures, mut problems) = (Vec::new(), Vec::new());
    for dir in &dirs {
        match read_prompt(dir) {
            Ok(Some(p)) => pictures.push(p),
            Ok(None) => {}
            Err(e) => problems.push(format!("{e:#}")),
        }
    }
    ensure!(problems.is_empty(), "the reference is not complete:\n{}", problems.join("\n"));
    ensure!(!pictures.is_empty(), "{}: no picture to compare", root.display());
    Ok(pictures)
}

fn widen(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// (relative RMS error, largest absolute error). NaN if a value is not finite.
fn errors(got: &[u16], want: &[u16]) -> Result<(f64, f64)> {
    ensure!(got.len() == want.len() && !got.is_empty(), "{} values against {}", got.len(), want.len());
    let (mut d2, mut r2, mut max) = (0.0f64, 0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want) {
        let (g, w) = (widen(g) as f64, widen(w) as f64);
        d2 += (g - w) * (g - w);
        r2 += w * w;
        max = max.max((g - w).abs());
    }
    let rms = (d2 / r2).sqrt();
    Ok(if d2.is_finite() && r2.is_finite() { (rms, max) } else { (f64::NAN, f64::NAN) })
}

fn read_device(ptr: sys::CUdeviceptr, n: usize) -> Result<Vec<u16>> {
    let mut v = vec![0u16; n];
    // SAFETY: `ptr` holds `n` values and the stream that wrote them is synchronized.
    let rc = unsafe { sys::cuMemcpyDtoH_v2(v.as_mut_ptr().cast(), ptr, 2 * n) };
    ensure!(rc == sys::CUresult::CUDA_SUCCESS, "cuMemcpyDtoH: {rc:?}");
    Ok(v)
}

/// Runs one picture prompt and gives each state to `state`: all of them if `all`, else only the output.
fn run(
    tower: &mut VisionTower,
    stream: &Stream,
    patches: &[f32],
    grids: &[[u32; 3]],
    all: bool,
    mut state: impl FnMut(usize, &[u16]) -> Result<()>,
) -> Result<()> {
    tower.begin(stream, patches, grids)?;
    let mut done = 0;
    loop {
        let more = tower.step(stream)?;
        if all && tower.states_done() > done {
            ensure!(tower.states_done() == done + 1, "a step finished two states");
            stream.synchronize()?;
            let (x, rows): (&DeviceBuffer<u16>, usize) = tower.hidden();
            state(done, &read_device(x.device_ptr(), rows * HIDDEN)?)?;
            done += 1;
        }
        if !more {
            break;
        }
    }
    ensure!(!all || done == DEPTH + 1, "{done} states, expected {}", DEPTH + 1);
    let tokens = tower.finish()?;
    stream.synchronize()?;
    state(DEPTH + 1, &read_device(tokens.ptr, tokens.rows * tokens.width)?)
}

/// The file of state `s` of prompt `name`: `<name>.<ext>` for the output, else `<name>-<state>.<ext>`.
fn state_file(name: &str, s: usize, ext: &str) -> String {
    if s == DEPTH + 1 { format!("{name}.{ext}") } else { format!("{name}-{}.{ext}", state_name(s)) }
}

/// Writes state `s` of prompt `p` into `dir`, or into `dir/<set>` when there are several reference folders.
fn write_state(dir: &Path, sets: usize, p: &Picture, s: usize, values: &[u16]) -> Result<()> {
    let dir = if sets > 1 { dir.join(p.set.to_string()) } else { dir.to_path_buf() };
    std::fs::create_dir_all(&dir).with_context(|| dir.display().to_string())?;
    let path = dir.join(state_file(&p.name, s, "bf16"));
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&path, bytes).with_context(|| path.display().to_string())
}

/// `values` finite little-endian FP32 values from `path`.
fn read_f32(path: &Path, values: usize) -> Result<Vec<f32>> {
    let raw = std::fs::read(path).with_context(|| format!("{}: missing", path.display()))?;
    ensure!(raw.len() == 4 * values, "{}: {} bytes, expected {}", path.display(), raw.len(), 4 * values);
    let v: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    ensure!(v.iter().all(|x| x.is_finite()), "{}: a value is not finite", path.display());
    Ok(v)
}

/// The states of `p` that are compared: every one with block states, else the output.
fn states_of(p: &Picture) -> std::ops::RangeInclusive<usize> {
    if p.states { 0..=DEPTH + 1 } else { DEPTH + 1..=DEPTH + 1 }
}

/// The FP32 values of state `s` of prompt `p`.
fn exact_state(dir: &Path, p: &Picture, s: usize) -> Result<Vec<f32>> {
    let values = if s == DEPTH + 1 { p.patches / 4 * p.width } else { p.patches * HIDDEN };
    read_f32(&dir.join(state_file(&p.name, s, "f32")), values)
}

/// Reads every FP32 file the run will need, so that a bad one stops it before the first launch.
fn check_exact(pictures: &[Picture], dir: &Path) -> Result<()> {
    let mut problems = Vec::new();
    for p in pictures {
        for s in states_of(p) {
            if let Err(e) = exact_state(dir, p, s) {
                problems.push(format!("{e:#}"));
            }
        }
    }
    ensure!(problems.is_empty(), "the FP32 reference is not complete:\n{}", problems.join("\n"));
    Ok(())
}

/// `|got - exact| / |exact|`, both sums of squares in FP64. An error if a value is not finite or `exact` is all zero.
fn relative_error(got: &[u16], exact: &[f32]) -> Result<f64> {
    ensure!(got.len() == exact.len() && !got.is_empty(), "{} values against {}", got.len(), exact.len());
    let (mut d2, mut e2) = (0.0f64, 0.0f64);
    for (&g, &e) in got.iter().zip(exact) {
        let (g, e) = (widen(g) as f64, e as f64);
        d2 += (g - e) * (g - e);
        e2 += e * e;
    }
    ensure!(d2.is_finite() && e2.is_finite(), "a value is not finite");
    ensure!(e2 > 0.0, "every exact value is zero");
    Ok((d2 / e2).sqrt())
}

/// Mean and largest of the pictures' errors.
#[derive(Clone, Copy, Debug, Default)]
struct Errors {
    n: usize,
    sum: f64,
    max: f64,
}

impl Errors {
    fn add(&mut self, e: f64) {
        self.n += 1;
        self.sum += e;
        self.max = self.max.max(e);
    }

    fn mean(&self) -> f64 {
        self.sum / self.n as f64
    }
}

/// The last line of a run with `--exact`.
fn exact_line(ours: &Errors, server: &Errors) -> String {
    let (m, x, sm, sx) = (ours.mean(), ours.max, server.mean(), server.max);
    format!("EXACT pictures {} ours mean {m:.4e} max {x:.4e} server mean {sm:.4e} max {sx:.4e}", ours.n)
}

/// The tower on the GPU, built for the largest of `pictures`.
struct Gpu {
    tower: VisionTower,
    stream: Stream,
}

impl Gpu {
    fn new(pictures: &[Picture], weights: VisionWeights, pos_sum: PosSum) -> Result<Self> {
        let width = weights.out_width();
        for p in pictures {
            ensure!(p.width == width, "{}: the reference's width is {}, the checkpoint's {width}", p.label, p.width);
        }
        let max = pictures.iter().map(|p| p.patches).max().context("no picture")?;
        let ctx = Context::new(0)?;
        let module = Module::load(&ctx, dgx_kernels::FATBIN)?;
        let tower = VisionTower::new(&ctx, &module, weights, max, STEP_ROWS, pos_sum)?;
        Ok(Self { tower, stream: Stream::new(&ctx)? })
    }
}

/// Whether this build has the control of `--exact`.
const HAS_CONTROL: bool = cfg!(feature = "vision-control");

/// Switches the control's mirrored positions on or off. Only called in a build that [`HAS_CONTROL`].
fn mirror_positions(tower: &mut VisionTower, on: bool) {
    #[cfg(feature = "vision-control")]
    tower.set_wrong_positions(on);
    #[cfg(not(feature = "vision-control"))]
    {
        let _ = (tower, on);
        unreachable!("--exact is refused without the vision-control feature");
    }
}

/// Every picture against the FP32 tower in `exact`: this tower, the reference's server, and the control.
fn against_exact(gpu: &mut Gpu, pictures: &[Picture], sets: usize, exact: &Path, dump: Option<&Path>) -> Result<()> {
    let (mut ours, mut server, mut control) = (Errors::default(), Errors::default(), Errors::default());
    for p in pictures {
        let patches: Vec<f32> = p.file("patches")?.iter().map(|&v| widen(v)).collect();
        // (state, ours, server)
        let mut states = Vec::new();
        run(&mut gpu.tower, &gpu.stream, &patches, &p.grids, p.states, |s, got| {
            if let Some(dir) = dump {
                write_state(dir, sets, p, s, got)?;
            }
            let want = exact_state(exact, p, s)?;
            let theirs = p.file(&state_name(s))?;
            let what = || format!("{} {}", p.label, state_name(s));
            states.push((s, relative_error(got, &want).with_context(what)?, relative_error(&theirs, &want).with_context(what)?));
            Ok(())
        })?;
        ensure!(states.len() == states_of(p).count(), "{}: {} states compared", p.label, states.len());
        let mut wrong = None;
        mirror_positions(&mut gpu.tower, true);
        let ran = run(&mut gpu.tower, &gpu.stream, &patches, &p.grids, false, |s, got| {
            wrong = Some(relative_error(got, &exact_state(exact, p, s)?).with_context(|| format!("{} control", p.label))?);
            Ok(())
        });
        mirror_positions(&mut gpu.tower, false);
        ran?;
        let wrong = wrong.context("the control gave no output")?;
        let &(_, o, t) = states.last().context("no state")?;
        let (label, patches) = (&p.label, p.patches);
        println!("{label:20} patches {patches:6} ours {o:.4e} server {t:.4e} ratio {:.3}", o / t);
        for &(s, o, t) in &states[..states.len() - 1] {
            println!("  {label:20} {:4} ours {o:.4e} server {t:.4e}", state_name(s));
        }
        println!("CONTROL {label:20} patches {patches:6} error {wrong:.4e}");
        ours.add(o);
        server.add(t);
        control.add(wrong);
    }
    ensure!(ours.n == pictures.len() && ours.n > 0, "{} of {} pictures compared", ours.n, pictures.len());
    println!("CONTROL pictures {} mean {:.4e} max {:.4e}", control.n, control.mean(), control.max);
    println!("{}", exact_line(&ours, &server));
    Ok(())
}

/// Every picture against the reference's dumps, with shifted patches as the control.
fn against_the_dumps(gpu: &mut Gpu, pictures: &[Picture], sets: usize, dump: Option<&Path>) -> Result<()> {
    let (tower, stream) = (&mut gpu.tower, &gpu.stream);
    let (mut compared, mut failures) = (0usize, Vec::new());
    for p in pictures {
        let patches: Vec<f32> = p.file("patches")?.iter().map(|&v| widen(v)).collect();
        let mut shifted = patches[PATCH_IN..].to_vec();
        shifted.extend_from_slice(&patches[..PATCH_IN]);
        let mut real = Vec::new();
        run(tower, stream, &patches, &p.grids, p.states, |s, got| {
            if let Some(dir) = dump {
                write_state(dir, sets, p, s, got)?;
            }
            real.push((s, errors(got, &p.file(&state_name(s))?)?));
            Ok(())
        })?;
        let mut control = Vec::new();
        run(tower, stream, &shifted, &p.grids, p.states, |s, got| {
            control.push((s, errors(got, &p.file(&state_name(s))?)?));
            Ok(())
        })?;
        ensure!(real.len() == control.len(), "{}: the runs have different states", p.label);
        for (&(s, (rms, max)), &(_, (c_rms, c_max))) in real.iter().zip(&control) {
            let state = state_name(s);
            let name = &p.label;
            println!("{name:16} {state:4} rel_rms {rms:.3e}  max {max:.3e}   control rel_rms {c_rms:.3e}  max {c_max:.3e}");
            compared += 1;
            if !(rms.is_finite() && c_rms.is_finite()) {
                failures.push(format!("{name} {state}: a value is not finite"));
            } else if (s == 0 || s == DEPTH + 1) && !(c_rms > 0.0 && c_rms >= CLEARLY_WORSE * rms) {
                failures.push(format!("{name} {state}: the control is not clearly worse ({c_rms:.3e} against {rms:.3e})"));
            }
        }
    }
    let with_states = pictures.iter().filter(|p| p.states).count();
    println!("{} picture prompts ({with_states} with every block), {compared} states compared", pictures.len());
    ensure!(compared > 0, "nothing was compared");
    ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

/// The ways of adding the four weighted table rows that `--in0-cpu` compares.
const WAYS: [&str; 3] = ["once", "steps", "fused"];

/// One position value for each of [`WAYS`], from the FP32 weights `w` and table values `e`:
/// - once: each product rounded to BF16, the FP32 sum rounded once (`vit_pos`);
/// - steps: each product and each partial sum rounded to BF16 (`vit_pos_steps`);
/// - fused: each partial sum rounded, with the product inside it unrounded (a fused multiply-add; no kernel does this).
fn position(w: [f32; 4], e: [f32; 4]) -> [f32; 3] {
    let round = |x: f32| widen(f32_to_bf16(x));
    let (mut once, mut steps, mut fused) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..4 {
        let w = round(w[i]);
        once += round(w * e[i]);
        steps = round(steps + round(w * e[i]));
        fused = round(w.mul_add(e[i], fused));
    }
    [round(once), steps, fused]
}

#[derive(Clone, Copy, Default)]
struct Tally {
    values: usize,
    equal: [usize; 3],
    max: [f32; 3],
    /// Values on which the ways do not all give the same bits, and how many of those each way matches.
    split: usize,
    split_equal: [usize; 3],
}

impl Tally {
    fn add(&mut self, other: &Tally) {
        self.values += other.values;
        self.split += other.split;
        for i in 0..3 {
            self.equal[i] += other.equal[i];
            self.split_equal[i] += other.split_equal[i];
            self.max[i] = self.max[i].max(other.max[i]);
        }
    }

    fn print(&self, name: &str) {
        println!("{name}: {} values, {} of them differ between the ways", self.values, self.split);
        for (i, way) in WAYS.iter().enumerate() {
            let (equal, max, split) = (self.equal[i], self.max[i], self.split_equal[i]);
            println!("  {way:5} equal {equal}  largest difference {max:.3e}  equal where the ways differ {split}");
        }
    }
}

/// The input of block 0 of one picture prompt against `c0-in0`.
fn in0_of(p: &Picture, w: &VisionWeights, columns: &[f32]) -> Result<Tally> {
    let patches: Vec<f32> = p.file("patches")?.iter().map(|&v| widen(v)).collect();
    let want = p.file("in0")?;
    let mut tally = Tally::default();
    let mut row = 0;
    for &[t, h, wide] in &p.grids {
        let (h, wide) = (h as usize, wide as usize);
        let (hs, ws) = (pos_scale(h), pos_scale(wide));
        for _ in 0..t {
            for id in patch_ids(h, wide) {
                // The patch embedding: the sum over the inputs in FP32 and in order, the bias, one rounding.
                let mut acc = [0.0f32; HIDDEN];
                for (&x, column) in patches[row * PATCH_IN..][..PATCH_IN].iter().zip(columns.chunks_exact(HIDDEN)) {
                    for (a, &c) in acc.iter_mut().zip(column) {
                        *a += x * c;
                    }
                }
                let (at, weights) = pos_corners((id & 0xffff) as usize, (id >> 16) as usize, hs, ws);
                for (n, &sum) in acc.iter().enumerate() {
                    let patch = widen(f32_to_bf16(sum + widen(w.patch_embed.bias[n])));
                    let e = at.map(|a| widen(w.pos_embed[a * HIDDEN + n]));
                    let got = position(weights, e).map(|pos| f32_to_bf16(patch + pos));
                    let reference = want[row * HIDDEN + n];
                    let split = got[1] != got[0] || got[2] != got[0];
                    tally.values += 1;
                    tally.split += split as usize;
                    for i in 0..3 {
                        let equal = (got[i] == reference) as usize;
                        tally.equal[i] += equal;
                        tally.split_equal[i] += equal * split as usize;
                        tally.max[i] = tally.max[i].max((widen(got[i]) - widen(reference)).abs());
                    }
                }
                row += 1;
            }
        }
    }
    Ok(tally)
}

fn on_the_cpu(pictures: &[Picture], w: &VisionWeights) -> Result<()> {
    // The patch embedding's weight by input: [PATCH_IN][HIDDEN].
    let mut columns = vec![0.0f32; PATCH_IN * HIDDEN];
    for n in 0..HIDDEN {
        for k in 0..PATCH_IN {
            columns[k * HIDDEN + n] = widen(w.patch_embed.w[n * PATCH_IN + k]);
        }
    }
    let mut all = Tally::default();
    for p in pictures.iter().filter(|p| p.states) {
        let tally = in0_of(p, w, &columns)?;
        tally.print(&p.label);
        all.add(&tally);
    }
    ensure!(all.values > 0, "no picture has c0-in0.bf16: nothing was compared");
    all.print("all");
    Ok(())
}

/// The pictures of every `--ref` folder, in the order of the arguments.
fn scan_all(references: &[String]) -> Result<Vec<Picture>> {
    let mut all = Vec::new();
    for (i, root) in references.iter().enumerate() {
        for mut p in scan(Path::new(root))? {
            p.set = i + 1;
            if references.len() > 1 {
                p.label = format!("{}/{}", p.set, p.name);
            }
            all.push(p);
        }
    }
    Ok(all)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut references, mut checkpoint, mut cpu, mut pos_sum) = (Vec::new(), None, false, PosSum::EachStep);
    let (mut dump, mut exact) = (None, None);
    while let Some(a) = args.next() {
        let mut value = || args.next().with_context(|| format!("{a} needs a folder"));
        match a.as_str() {
            "--ref" => references.push(value()?),
            "--checkpoint" => checkpoint = Some(value()?),
            "--dump" => dump = Some(value()?),
            "--exact" => exact = Some(value()?),
            "--in0-cpu" => cpu = true,
            "--pos-once" => pos_sum = PosSum::Once,
            _ => bail!("unknown argument {a}"),
        }
    }
    let usage = "usage: vision_check [--pos-once] [--dump DIR] [--exact DIR] --ref DIR.. --checkpoint DIR, or --in0-cpu";
    let checkpoint = checkpoint.context(usage)?;
    ensure!(!references.is_empty(), "{usage}");
    ensure!(!(cpu && (dump.is_some() || exact.is_some())), "--dump and --exact need a GPU run; --in0-cpu runs none");
    ensure!(exact.is_none() || HAS_CONTROL, "--exact needs a build with --features vision-control, for its control");
    let pictures = scan_all(&references)?;
    let (dump, exact) = (dump.as_deref().map(Path::new), exact.as_deref().map(Path::new));
    if let Some(exact) = exact {
        check_exact(&pictures, exact)?;
    }
    let weights = dgx_loader::vision::load(Path::new(&checkpoint))?;
    if cpu {
        return on_the_cpu(&pictures, &weights);
    }
    let mut gpu = Gpu::new(&pictures, weights, pos_sum)?;
    match exact {
        Some(exact) => against_exact(&mut gpu, &pictures, references.len(), exact, dump),
        None => against_the_dumps(&mut gpu, &pictures, references.len(), dump),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16(v: &[f32]) -> Vec<u16> {
        v.iter().map(|&x| f32_to_bf16(x)).collect()
    }

    #[test]
    fn relative_error_is_the_norm_of_the_difference_over_the_norm_of_the_exact() {
        // |(0, 4)| / |(3, 0)| = 4 / 3.
        assert_eq!(relative_error(&bf16(&[3.0, 4.0]), &[3.0, 0.0]).unwrap(), 4.0 / 3.0);
        assert_eq!(relative_error(&bf16(&[1.5, -2.0]), &[1.5, -2.0]).unwrap(), 0.0);
        // The exact value is FP32: 1 + 2^-10 is no BF16 value, so a right BF16 result still has an error.
        let exact = 1.0 + 1.0 / 1024.0;
        let e = relative_error(&bf16(&[exact]), &[exact]).unwrap();
        assert_eq!(e, (1.0 / 1024.0) / (1.0 + 1.0 / 1024.0));
    }

    #[test]
    fn relative_error_refuses_what_it_cannot_judge() {
        for (got, exact) in [
            (vec![f32::NAN], vec![1.0]),
            (vec![f32::INFINITY], vec![1.0]),
            (vec![1.0], vec![f32::NAN]),
            (vec![1.0], vec![0.0]),
            (vec![1.0, 2.0], vec![1.0]),
            (vec![], vec![]),
        ] {
            assert!(relative_error(&bf16(&got), &exact).is_err(), "{got:?} against {exact:?}");
        }
    }

    #[test]
    fn the_last_line_has_each_side_s_mean_and_largest() {
        let (mut ours, mut server) = (Errors::default(), Errors::default());
        for (o, s) in [(0.02, 0.09), (0.04, 0.03)] {
            ours.add(o);
            server.add(s);
        }
        assert_eq!(
            exact_line(&ours, &server),
            "EXACT pictures 2 ours mean 3.0000e-2 max 4.0000e-2 server mean 6.0000e-2 max 9.0000e-2"
        );
    }

    #[test]
    fn an_fp32_file_must_be_there_whole_and_finite() {
        let dir = std::env::temp_dir().join(format!("vision_check-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let write = |name: &str, v: &[f32]| {
            std::fs::write(dir.join(name), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        };
        write("good", &[1.0, -2.5]);
        write("nan", &[1.0, f32::NAN]);
        assert_eq!(read_f32(&dir.join("good"), 2).unwrap(), [1.0, -2.5]);
        for (name, values) in [("good", 3), ("good", 1), ("nan", 2), ("absent", 2)] {
            let e = format!("{:#}", read_f32(&dir.join(name), values).unwrap_err());
            assert!(e.contains(name), "{e}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn state_files_are_named_as_the_references_are() {
        assert_eq!(state_file("table", 0, "f32"), "table-in0.f32");
        assert_eq!(state_file("table", 1, "f32"), "table-b00.f32");
        assert_eq!(state_file("table", DEPTH, "f32"), "table-b26.f32");
        assert_eq!(state_file("table", DEPTH + 1, "f32"), "table.f32");
    }
}
