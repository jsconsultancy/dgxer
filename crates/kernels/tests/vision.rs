//! The vision tower's kernels (kernels/vision.cu) against f64 references on random inputs, with shapes that are not
//! multiples of the tiles. Each tolerance comes from the error analysis beside it, with u = 2^-24 (FP32) and
//! B = 2^-8 (the largest relative error of one rounding to BF16).
//!
//! Each case, its check and a CPU emulation of the kernel's arithmetic are functions, so that the checks run twice:
//! on the GPU's output (ignored tests), and without a GPU on the emulation, where a correct kernel must pass them and
//! a wrong one must fail them.
//!
//! Every check returns how many values it compared, and every test asserts the total: a test whose cases are gone, or
//! whose loop ends early, fails.

mod common;

use std::sync::Arc;

use common::*;
use dgx_gpu::{Context, DeviceBuffer, Function, LaunchConfig, Module, Stream, args};
use dgx_kernels::names;
use dgx_kernels::vision::{self as vk, Epilogue, HEAD_DIM, HEADS, HIDDEN, QKV, ROPE_FREQS};

const U: f64 = 1.0 / (1u64 << 24) as f64;
const B: f64 = 1.0 / 256.0;
/// A value no kernel writes, for rows that must stay untouched.
const UNTOUCHED: u16 = 0x1234;
const MODES: [Epilogue; 4] = [Epilogue::Plain, Epilogue::Add, Epilogue::GeluTanh, Epilogue::Gelu];

/// Outputs of all the random and of all the exact vit_gemm cases.
const GEMM_VALUES: usize = 40_436;
const GEMM_EXACT_VALUES: usize = 12_120;
/// Patches of all of [`POS_CASES`], and of the exact case.
const POS_PATCHES: usize = 401;
const POS_EXACT_PATCHES: usize = 64;
/// Query rows of all of [`ATTEND_CASES`], and of the exact cases.
const ATTEND_QUERIES: usize = 336;
const ATTEND_EXACT_QUERIES: usize = 268;

/// What an emulated kernel does wrong.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    None,
    /// One intermediate value is rounded to BF16 once more.
    Rounded,
    /// Each output row is made from the next patch's input.
    Shifted,
}

struct Rng(u64);

impl Rng {
    /// Uniform in [-1, 1).
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32) / (1u32 << 23) as f32 - 1.0
    }

    fn bf16s(&mut self, n: usize, scale: f32) -> Vec<u16> {
        (0..n).map(|_| f32_to_bf16(self.unit() * scale)).collect()
    }

    /// Integers in [-max, max] as BF16 (exact for max <= 256).
    fn ints(&mut self, n: usize, max: i32) -> Vec<u16> {
        (0..n).map(|_| f32_to_bf16((self.unit() * max as f32).round())).collect()
    }
}

fn val(b: u16) -> f64 {
    bf16_to_f32(b) as f64
}

/// `x` rounded to BF16 and back.
fn round(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(x))
}

fn kernel(module: &Arc<Module>, name: &std::ffi::CStr) -> Function {
    module.function(name).unwrap()
}

fn filled(ctx: &Arc<Context>, n: usize) -> DeviceBuffer<u16> {
    upload(ctx, &vec![UNTOUCHED; n])
}

fn within(what: &str, i: usize, got: f64, want: f64, tol: f64) -> Result<(), String> {
    if (got - want).abs() <= tol {
        Ok(())
    } else {
        Err(format!("{what} element {i}: {got} against {want}, tolerance {tol}"))
    }
}

/// The number of values a passing check compared.
fn pass(r: Result<usize, String>) -> usize {
    match r {
        Ok(compared) => compared,
        Err(e) => panic!("{e}"),
    }
}

/// erf by its series; for |x| <= 4 the cancellation costs under 1e-8, beyond it erf is +-1 to 2e-8.
fn erf(x: f64) -> f64 {
    if x.abs() >= 4.0 {
        return x.signum();
    }
    let (mut term, mut sum) = (x, x);
    for n in 1..90 {
        term *= -x * x / n as f64;
        sum += term / (2 * n + 1) as f64;
    }
    sum * 2.0 / std::f64::consts::PI.sqrt()
}

fn gelu(mode: Epilogue, v: f64) -> f64 {
    match mode {
        Epilogue::GeluTanh => 0.5 * v * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (v + 0.044715 * v * v * v)).tanh()),
        _ => 0.5 * v * (1.0 + erf(v * std::f64::consts::FRAC_1_SQRT_2)),
    }
}

// ----------------------------------------------------------------------------------------------------------- vit_gemm

struct GemmCase {
    m: usize,
    k: usize,
    n: usize,
    x: Vec<u16>,
    w: Vec<u16>,
    bias: Vec<u16>,
    res: Vec<u16>,
}

impl GemmCase {
    fn name(&self) -> String {
        format!("{}x{}x{}", self.m, self.k, self.n)
    }
}

fn gemm_cases() -> Vec<GemmCase> {
    let mut rng = Rng(1);
    [(131, 168, 90), (4, 8, 1), (128, 32, 64), (300, 4304, 66), (5, 1152, 130)]
        .into_iter()
        .map(|(m, k, n)| {
            let x = rng.bf16s(m * k, 1.0);
            let w = rng.bf16s(n * k, 1.5 / (k as f32).sqrt()); // outputs of order 1, where GELU bends
            GemmCase { m, k, n, x, w, bias: rng.bf16s(n, 0.5), res: rng.bf16s(m * n, 2.0) }
        })
        .collect()
}

/// Integer cases whose FP32 sums are exact in any order, so that Plain and Add have one right answer in bits.
fn gemm_exact_cases() -> Vec<GemmCase> {
    let mut rng = Rng(11);
    [(131, 168, 90, 63), (5, 4304, 66, 31)]
        .into_iter()
        .map(|(m, k, n, max)| {
            assert!(k * (max * max) as usize + 100 < 1 << 24);
            let (x, w) = (rng.ints(m * k, max), rng.ints(n * k, max));
            GemmCase { m, k, n, x, w, bias: rng.ints(n, 100), res: rng.ints(m * n, 100) }
        })
        .collect()
}

/// (s, sum of the magnitudes) of every output.
fn gemm_sums(c: &GemmCase) -> Vec<(f64, f64)> {
    (0..c.m * c.n)
        .map(|i| {
            let (r, col) = (i / c.n, i % c.n);
            (0..c.k).fold((val(c.bias[col]), val(c.bias[col]).abs()), |(s, a), j| {
                let p = val(c.x[r * c.k + j]) * val(c.w[col * c.k + j]);
                (s + p, a + p.abs())
            })
        })
        .collect()
}

/// The FP32 sum of K exact products and the bias is within (K + 1) u (sum |x w| + |b|) of the true sum s in any order:
/// call that a. h = bf16 of it is within e = a + B (|s| + a) of s.
/// - Plain: |y - s| <= e.
/// - Add: y = bf16(res + h), so |y - (res + s)| <= e + (B + u) (|res + s| + e).
/// - GELU: y = bf16(f(h)) with f in FP32. |f'| <= 1.13, so |f(h) - f(s)| <= 1.13 e. The FP32 evaluation of f, with
///   tanhf and erff good to a few ulp, is within 32 u (|h| + 1)^2. Then one more rounding.
fn gemm_check(c: &GemmCase, sums: &[(f64, f64)], mode: Epilogue, got: &[u16]) -> Result<usize, String> {
    let what = format!("{mode:?} {}", c.name());
    let outputs = c.m * c.n;
    if outputs == 0 || sums.len() != outputs || got.len() < outputs {
        return Err(format!("{what}: {} sums and {} results for {outputs} outputs", sums.len(), got.len()));
    }
    for (i, &(s, mag)) in sums.iter().enumerate() {
        let a = (c.k + 1) as f64 * U * mag;
        let e = a + B * (s.abs() + a);
        let (want, tol) = match mode {
            Epilogue::Plain => (s, e),
            Epilogue::Add => {
                let t = val(c.res[i]) + s;
                (t, e + (B + U) * (t.abs() + e))
            }
            _ => {
                let v = gelu(mode, s);
                let d = 1.13 * e + 32.0 * U * (s.abs() + e + 1.0).powi(2);
                (v, d + B * (v.abs() + d))
            }
        };
        within(&what, i, val(got[i]), want, tol)?;
    }
    Ok(sums.len())
}

/// vit_gemm's arithmetic: the sum in FP32 in input order, the bias, a rounding to BF16, then the epilogue.
fn gemm_emulated(c: &GemmCase, mode: Epilogue, fault: Fault) -> Vec<u16> {
    (0..c.m * c.n)
        .map(|i| {
            let (mut r, col) = (i / c.n, i % c.n);
            if fault == Fault::Shifted {
                r = (r + 1) % c.m;
            }
            let mut acc = 0.0f32;
            for j in 0..c.k {
                acc += bf16_to_f32(c.x[r * c.k + j]) * bf16_to_f32(c.w[col * c.k + j]);
            }
            if fault == Fault::Rounded {
                acc = round(acc);
            }
            let h = round(acc + bf16_to_f32(c.bias[col]));
            let v = match mode {
                Epilogue::Plain => h,
                Epilogue::Add => bf16_to_f32(c.res[i]) + h,
                Epilogue::GeluTanh => 0.5 * h * (1.0 + (0.797_884_6_f32 * (h + 0.044715 * h * h * h)).tanh()),
                Epilogue::Gelu => 0.5 * h * (1.0 + erf((h * std::f32::consts::FRAC_1_SQRT_2) as f64) as f32),
            };
            f32_to_bf16(v)
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn gemm(
    stream: &Stream,
    f: &Function,
    x: &DeviceBuffer<u16>,
    w: &DeviceBuffer<u16>,
    bias: &DeviceBuffer<u16>,
    res: &DeviceBuffer<u16>,
    y: &DeviceBuffer<u16>,
    (m, k, n): (usize, usize, usize),
    mode: Epilogue,
) {
    let (gx, gy) = vk::gemm_grid(m, n);
    let cfg = LaunchConfig { grid: (gx, gy, 1), block: (vk::THREADS, 1, 1), shared_mem_bytes: 0, pdl: false };
    let (x, w, bias, res, y) = (x.device_ptr(), w.device_ptr(), bias.device_ptr(), res.device_ptr(), y.device_ptr());
    let (m, k, n, mode) = (m as i32, k as i32, n as i32, mode as i32);
    unsafe { stream.launch(f, &cfg, &mut args![x, w, bias, res, y, m, k, n, mode]).unwrap() };
    stream.synchronize().unwrap();
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn gemm_matches_the_reference() {
    let (ctx, module) = setup();
    let stream = Stream::new(&ctx).unwrap();
    let f = kernel(&module, names::VIT_GEMM);
    let cases = gemm_cases().into_iter().map(|c| (c, false)).chain(gemm_exact_cases().into_iter().map(|c| (c, true)));
    // Values compared: within the tolerance, bit for bit in the exact cases, and in place.
    let (mut close, mut bits, mut in_place) = (0, 0, 0);
    for (c, exact) in cases {
        let (m, k, n) = (c.m, c.k, c.n);
        let (dx, dw, db, dr) = (upload(&ctx, &c.x), upload(&ctx, &c.w), upload(&ctx, &c.bias), upload(&ctx, &c.res));
        let sums = gemm_sums(&c);
        for mode in MODES {
            let y = filled(&ctx, m * n + 8);
            gemm(&stream, &f, &dx, &dw, &db, &dr, &y, (m, k, n), mode);
            let got = y.to_vec().unwrap();
            assert!(got[m * n..].iter().all(|&v| v == UNTOUCHED), "{mode:?} {}: wrote past the output", c.name());
            close += pass(gemm_check(&c, &sums, mode, &got));
            if exact && matches!(mode, Epilogue::Plain | Epilogue::Add) {
                assert_eq!(got[..m * n], gemm_emulated(&c, mode, Fault::None), "{mode:?} {}: exact case", c.name());
                bits += m * n;
            }
            if mode == Epilogue::Add {
                // In place, as the residual streams use it: the same bits.
                let inplace = upload(&ctx, &c.res);
                gemm(&stream, &f, &dx, &dw, &db, &inplace, &inplace, (m, k, n), mode);
                assert_eq!(inplace.to_vec().unwrap(), got[..m * n], "{} in place", c.name());
                in_place += m * n;
            }
        }
    }
    let all = GEMM_VALUES + GEMM_EXACT_VALUES;
    assert_eq!((close, bits, in_place), (MODES.len() * all, 2 * GEMM_EXACT_VALUES, all));
}

#[test]
fn gemm_check_passes_the_emulation_and_fails_a_wrong_kernel() {
    let cases = gemm_cases();
    let sums: Vec<_> = cases.iter().map(gemm_sums).collect();
    assert_eq!(sums.iter().map(Vec::len).sum::<usize>(), GEMM_VALUES);
    for mode in MODES {
        for fault in [Fault::None, Fault::Rounded, Fault::Shifted] {
            let failed = cases.iter().zip(&sums).filter(|(c, s)| gemm_check(c, s, mode, &gemm_emulated(c, mode, fault)).is_err()).count();
            println!("gemm {mode:?} {fault:?}: {failed} of {} cases fail", cases.len());
            assert_eq!(failed == 0, fault == Fault::None, "{mode:?} {fault:?}: {failed} cases fail");
        }
    }
    // The exact cases: one extra rounding changes bits.
    let mut compared = 0;
    for c in &gemm_exact_cases() {
        let s = gemm_sums(c);
        for mode in [Epilogue::Plain, Epilogue::Add] {
            let right = gemm_emulated(c, mode, Fault::None);
            compared += pass(gemm_check(c, &s, mode, &right));
            // The same bits as the exact sum in f64, rounded as the kernel rounds.
            let exact: Vec<u16> = s
                .iter()
                .enumerate()
                .map(|(i, &(s, _))| {
                    let h = round(s as f32);
                    f32_to_bf16(if mode == Epilogue::Add { bf16_to_f32(c.res[i]) + h } else { h })
                })
                .collect();
            assert_eq!(right, exact, "{mode:?} {}", c.name());
            assert_ne!(right, gemm_emulated(c, mode, Fault::Rounded), "{mode:?} {}", c.name());
            assert_ne!(right, gemm_emulated(c, mode, Fault::Shifted), "{mode:?} {}", c.name());
        }
    }
    assert_eq!(compared, 2 * GEMM_EXACT_VALUES);
}

// ----------------------------------------------------------------------------------------------------------- vit_norm

const NORM_ROWS: usize = 13;

struct NormCase {
    x: Vec<u16>,
    w: Vec<u16>,
    b: Vec<u16>,
}

fn norm_case() -> NormCase {
    let mut rng = Rng(2);
    let x = (0..NORM_ROWS * HIDDEN)
        .map(|i| {
            let r = i / HIDDEN;
            f32_to_bf16(rng.unit() * 0.25 * (r + 1) as f32 + (r as f32 - 6.0))
        })
        .collect();
    let w = rng.bf16s(HIDDEN, 2.0);
    NormCase { x, w, b: rng.bf16s(HIDDEN, 1.0) }
}

/// d = 1152. The FP32 mean is within dm = u sum |x| of the true one. With v = x - mean, the variance's relative error is
/// at most (d + 4) u + dm^2 / var, rsqrtf adds 2 ulp, so r is within rel = (d + 8) u + dm^2 / var relatively. Then
/// y = v r w + b is within |w| r dm + |v r w| (rel + 4 u) + u (|v r w| + |b|) before the rounding to BF16.
fn norm_check(c: &NormCase, got: &[u16]) -> Result<usize, String> {
    let d = HIDDEN as f64;
    let mut compared = 0;
    if got.len() < NORM_ROWS * HIDDEN {
        return Err(format!("norm: {} results", got.len()));
    }
    for r in 0..NORM_ROWS {
        let row = &c.x[r * HIDDEN..][..HIDDEN];
        let mean = row.iter().map(|&v| val(v)).sum::<f64>() / d;
        let var = row.iter().map(|&v| (val(v) - mean).powi(2)).sum::<f64>() / d;
        let inv = 1.0 / (var + 1e-6).sqrt();
        let dm = U * row.iter().map(|&v| val(v).abs()).sum::<f64>();
        let rel = (d + 8.0) * U + dm * dm / var;
        for i in 0..HIDDEN {
            let t = (val(row[i]) - mean) * inv * val(c.w[i]);
            let want = t + val(c.b[i]);
            let e = val(c.w[i]).abs() * inv * dm + t.abs() * (rel + 4.0 * U) + U * (t.abs() + val(c.b[i]).abs());
            within("norm", r * HIDDEN + i, val(got[r * HIDDEN + i]), want, e + B * (want.abs() + e))?;
            compared += 1;
        }
    }
    Ok(compared)
}

/// vit_norm's arithmetic: each of 32 lanes adds its 36 values, then a butterfly over the lanes; the same for the
/// squares, with fused multiply-adds.
fn norm_emulated(c: &NormCase, fault: Fault) -> Vec<u16> {
    let butterfly = |mut v: [f32; 32]| {
        for o in [16, 8, 4, 2, 1] {
            v = std::array::from_fn(|l| v[l] + v[l ^ o]);
        }
        v[0]
    };
    let lane = |l: usize| (0..HIDDEN / 128).flat_map(move |j| (0..4).map(move |i| 128 * j + 4 * l + i));
    let mut out = vec![0u16; NORM_ROWS * HIDDEN];
    for r in 0..NORM_ROWS {
        let from = if fault == Fault::Shifted { (r + 1) % NORM_ROWS } else { r };
        let row: Vec<f32> = c.x[from * HIDDEN..][..HIDDEN].iter().map(|&v| bf16_to_f32(v)).collect();
        let mean = butterfly(std::array::from_fn(|l| lane(l).map(|k| row[k]).sum())) / HIDDEN as f32;
        let var = butterfly(std::array::from_fn(|l| lane(l).fold(0.0f32, |a, k| (row[k] - mean).mul_add(row[k] - mean, a))));
        let inv = 1.0 / (var / HIDDEN as f32 + 1e-6).sqrt();
        for k in 0..HIDDEN {
            let mut v = (row[k] - mean) * inv;
            if fault == Fault::Rounded {
                v = round(v);
            }
            out[r * HIDDEN + k] = f32_to_bf16(v.mul_add(bf16_to_f32(c.w[k]), bf16_to_f32(c.b[k])));
        }
    }
    out
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn norm_matches_the_reference() {
    let (ctx, module) = setup();
    let stream = Stream::new(&ctx).unwrap();
    let f = kernel(&module, names::VIT_NORM);
    let c = norm_case();
    let (dx, dw, db) = (upload(&ctx, &c.x), upload(&ctx, &c.w), upload(&ctx, &c.b));
    let y = filled(&ctx, NORM_ROWS * HIDDEN + 8);
    let cfg = LaunchConfig::linear(vk::norm_grid(NORM_ROWS), vk::THREADS);
    let (px, pw, pb, py, n) = (dx.device_ptr(), dw.device_ptr(), db.device_ptr(), y.device_ptr(), NORM_ROWS as i32);
    unsafe { stream.launch(&f, &cfg, &mut args![px, pw, pb, n, py]).unwrap() };
    stream.synchronize().unwrap();
    let got = y.to_vec().unwrap();
    assert!(got[NORM_ROWS * HIDDEN..].iter().all(|&v| v == UNTOUCHED));
    assert_eq!(pass(norm_check(&c, &got)), 13 * 1152);
}

#[test]
fn norm_check_passes_the_emulation_and_fails_a_wrong_kernel() {
    let c = norm_case();
    assert_eq!(pass(norm_check(&c, &norm_emulated(&c, Fault::None))), 13 * 1152);
    for fault in [Fault::Rounded, Fault::Shifted] {
        let r = norm_check(&c, &norm_emulated(&c, fault));
        println!("norm {fault:?}: {r:?}");
        assert!(r.is_err(), "norm {fault:?} passes the check");
    }
}

// ------------------------------------------------------------------------------------------------------------ vit_pos

const POS_CASES: [(usize, usize); 5] = [(6, 10), (2, 2), (48, 4), (70, 2), (1, 5)];
/// The two variants, and the roundings of at most B |w e| each that precede the final one: the weights and the products
/// (2), and for vit_pos_steps also the three partial sums (5).
const VARIANTS: [(vk::PosSum, f64); 2] = [(vk::PosSum::Once, 2.0), (vk::PosSum::EachStep, 5.0)];

fn pos_table() -> Vec<u16> {
    Rng(3).bf16s(vk::POS_GRID * vk::POS_GRID * HIDDEN, 1.0)
}

/// Every patch of an h x w image, in raster order.
fn pos_ids(h: usize, w: usize) -> Vec<u32> {
    (0..h * w).map(|i| ((i / w) | ((i % w) << 16)) as u32).collect()
}

/// A case with one right answer in bits: the steps of a 189 x 95 image are 1/4 and 1/2, so every weight is exact in
/// FP32 and in BF16 however the compiler fuses the arithmetic.
fn pos_exact_case() -> (Vec<u32>, f32, f32) {
    let ids = (0..64).map(|i| ((i * 7 % 189) | ((i * 5 % 95) << 16)) as u32).collect();
    (ids, vk::pos_scale(189), vk::pos_scale(95))
}

/// The interpolation's weights: the true ones W from the FP32 fractions (the same on host and device). The kernel rounds
/// each FP32 weight to BF16 (relative error B, plus 4 u absolute from the FP32 steps, fused or not), then each product
/// (B), then the sum (B), and in vit_pos_steps each partial sum (B). With A = sum |W e|, E = sum |e| and
/// d = 1.02 R B A + 8 u E, R as in [`VARIANTS`]: |got - want| <= d + B (|want| + d).
fn pos_check(table: &[u16], ids: &[u32], hs: f32, ws: f32, roundings: f64, got: &[u16]) -> Result<usize, String> {
    let mut compared = 0;
    if ids.is_empty() || got.len() < ids.len() * HIDDEN {
        return Err(format!("pos: {} results for {} patches", got.len(), ids.len()));
    }
    for (p, &id) in ids.iter().enumerate() {
        let (row, col) = ((id & 0xffff) as usize, (id >> 16) as usize);
        let (at, _) = vk::pos_corners(row, col, hs, ws);
        let (y, x) = (row as f32 * hs, col as f32 * ws);
        let (dy, dx) = ((y - y.floor()) as f64, (x - x.floor()) as f64);
        let weights = [(1.0 - dy) * (1.0 - dx), (1.0 - dy) * dx, dy * (1.0 - dx), dy * dx];
        for c in 0..HIDDEN {
            let (mut want, mut a, mut e) = (0.0f64, 0.0f64, 0.0f64);
            for i in 0..4 {
                let v = val(table[at[i] * HIDDEN + c]);
                want += weights[i] * v;
                a += (weights[i] * v).abs();
                e += v.abs();
            }
            let d = 1.02 * roundings * B * a + 8.0 * U * e;
            within("pos", p * HIDDEN + c, val(got[p * HIDDEN + c]), want, d + B * (want.abs() + d))?;
            compared += 1;
        }
    }
    Ok(compared)
}

/// vit_pos's arithmetic (`sum` picks vit_pos or vit_pos_steps).
fn pos_emulated(table: &[u16], ids: &[u32], hs: f32, ws: f32, sum: vk::PosSum, fault: Fault) -> Vec<u16> {
    let mut out = Vec::with_capacity(ids.len() * HIDDEN);
    for p in 0..ids.len() {
        let id = ids[if fault == Fault::Shifted { (p + 1) % ids.len() } else { p }];
        let (at, w) = vk::pos_corners((id & 0xffff) as usize, (id >> 16) as usize, hs, ws);
        for c in 0..HIDDEN {
            let mut acc = 0.0f32;
            for i in 0..4 {
                acc += round(round(w[i]) * bf16_to_f32(table[at[i] * HIDDEN + c]));
                if sum == vk::PosSum::EachStep {
                    acc = round(acc);
                }
            }
            out.push(f32_to_bf16(acc));
        }
    }
    out
}

fn pos_launch(ctx: &Arc<Context>, stream: &Stream, f: &Function, table: &DeviceBuffer<u16>, ids: &[u32], hs: f32, ws: f32) -> Vec<u16> {
    let di = upload(ctx, ids);
    let n = ids.len() * HIDDEN;
    let out = filled(ctx, n + 8);
    let cfg = LaunchConfig::linear(vk::elem_grid(n), vk::THREADS);
    let (pt, pi, po, rows) = (table.device_ptr(), di.device_ptr(), out.device_ptr(), ids.len() as i32);
    unsafe { stream.launch(f, &cfg, &mut args![pt, pi, rows, hs, ws, po]).unwrap() };
    stream.synchronize().unwrap();
    let mut got = out.to_vec().unwrap();
    assert!(got[n..].iter().all(|&v| v == UNTOUCHED));
    got.truncate(n);
    got
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn position_table_matches_the_reference() {
    let (ctx, module) = setup();
    let stream = Stream::new(&ctx).unwrap();
    let table = pos_table();
    let dt = upload(&ctx, &table);
    let (mut close, mut bits) = (0, 0);
    for (sum, roundings) in VARIANTS {
        let f = kernel(&module, sum.kernel());
        for (h, w) in POS_CASES {
            let (ids, hs, ws) = (pos_ids(h, w), vk::pos_scale(h), vk::pos_scale(w));
            let got = pos_launch(&ctx, &stream, &f, &dt, &ids, hs, ws);
            close += pass(pos_check(&table, &ids, hs, ws, roundings, &got));
        }
        let (ids, hs, ws) = pos_exact_case();
        let got = pos_launch(&ctx, &stream, &f, &dt, &ids, hs, ws);
        assert_eq!(got, pos_emulated(&table, &ids, hs, ws, sum, Fault::None), "{sum:?}: exact case");
        bits += got.len();
    }
    assert_eq!((close, bits), (2 * POS_PATCHES * HIDDEN, 2 * POS_EXACT_PATCHES * HIDDEN));
}

/// A tolerance holds the worst case, so it cannot see one more rounding here: the exact case does.
#[test]
fn position_checks_pass_the_emulation_and_fail_a_wrong_kernel() {
    let table = pos_table();
    let mut compared = 0;
    for (sum, roundings) in VARIANTS {
        for (h, w) in POS_CASES {
            let (ids, hs, ws) = (pos_ids(h, w), vk::pos_scale(h), vk::pos_scale(w));
            compared += pass(pos_check(&table, &ids, hs, ws, roundings, &pos_emulated(&table, &ids, hs, ws, sum, Fault::None)));
            let shifted = pos_emulated(&table, &ids, hs, ws, sum, Fault::Shifted);
            assert!(pos_check(&table, &ids, hs, ws, roundings, &shifted).is_err(), "{sum:?} {h}x{w}: a shifted patch passes");
        }
    }
    assert_eq!(compared, 2 * POS_PATCHES * HIDDEN);
    let (ids, hs, ws) = pos_exact_case();
    assert_eq!((ids.len(), hs, ws), (POS_EXACT_PATCHES, 0.25, 0.5));
    let emulate = |sum, fault| pos_emulated(&table, &ids, hs, ws, sum, fault);
    let (once, steps) = (emulate(vk::PosSum::Once, Fault::None), emulate(vk::PosSum::EachStep, Fault::None));
    // The variants differ by the roundings of the partial sums, so each one's check fails the other.
    assert_ne!(once, steps);
    assert_ne!(once, emulate(vk::PosSum::Once, Fault::Shifted));
    assert_ne!(steps, emulate(vk::PosSum::EachStep, Fault::Shifted));
}

// ----------------------------------------------------------------------------------------------------------- vit_rope

/// Products of two BF16 values are exact in FP32, so the host's a c - b s rounds as the device's does (fused or not):
/// the results are equal bit for bit.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn rope_matches_the_reference_bit_for_bit() {
    let (ctx, module) = setup();
    let stream = Stream::new(&ctx).unwrap();
    let f = kernel(&module, names::VIT_ROPE);
    let mut rng = Rng(4);
    let (rows, max_pos) = (37usize, 16usize);
    let qkv = rng.bf16s(rows * QKV, 2.0);
    let table = rng.bf16s(2 * max_pos * ROPE_FREQS, 1.0);
    let ids: Vec<u32> = (0..rows).map(|r| (((r * 7) % max_pos) | (((r * 5 + 3) % max_pos) << 16)) as u32).collect();
    let (dq, dt, di) = (upload(&ctx, &qkv), upload(&ctx, &table), upload(&ctx, &ids));
    let cfg = LaunchConfig::linear(vk::elem_grid(rows * HIDDEN), vk::THREADS);
    let (pq, pi, pt, mp, n) = (dq.device_ptr(), di.device_ptr(), dt.device_ptr(), max_pos as i32, rows as i32);
    unsafe { stream.launch(&f, &cfg, &mut args![pq, pi, pt, mp, n]).unwrap() };
    stream.synchronize().unwrap();
    let got = dq.to_vec().unwrap();

    let pairs = HEAD_DIM / 2;
    let mut want = qkv.clone();
    for r in 0..rows {
        for head in 0..2 * HEADS {
            for p in 0..pairs {
                let pos = if p < ROPE_FREQS { ids[r] & 0xffff } else { ids[r] >> 16 } as usize;
                let at = pos * ROPE_FREQS + p % ROPE_FREQS;
                let (c, s) = (bf16_to_f32(table[at]), bf16_to_f32(table[max_pos * ROPE_FREQS + at]));
                let i = r * QKV + head * HEAD_DIM + p;
                let (a, b) = (bf16_to_f32(qkv[i]), bf16_to_f32(qkv[i + pairs]));
                want[i] = f32_to_bf16(a * c - b * s);
                want[i + pairs] = f32_to_bf16(b * c + a * s);
            }
        }
    }
    // 37 rows of q, k and v; the case must turn something, or a kernel that does nothing would pass.
    assert_eq!((got.len(), want.len()), (37 * 3456, 37 * 3456));
    assert_ne!(want, qkv);
    assert_eq!(got, want);
}

// --------------------------------------------------------------------------------------------------------- vit_attend

/// The first row of the image inside qkv, and the image sizes.
const SEG0: usize = 4;
const ATTEND_CASES: [usize; 4] = [4, 64, 68, 200];

/// qkv of `SEG0 + n + 4` rows for each image size.
fn attend_cases() -> Vec<(usize, Vec<u16>)> {
    let mut rng = Rng(5);
    ATTEND_CASES.into_iter().map(|n| (n, rng.bf16s((SEG0 + n + 4) * QKV, 2.0))).collect()
}

/// Head `head` of q (`which` 0), k (1) or v (2) of the image's row `r`.
fn head_of(qkv: &[u16], r: usize, which: usize, head: usize) -> &[u16] {
    &qkv[(SEG0 + r) * QKV + which * HIDDEN + head * HEAD_DIM..][..HEAD_DIM]
}

/// For one query row, with p the true softmax weights and A = sum p |v| (per output value):
/// - a score is an FP32 sum of at most 80 products (zeros included) times a constant, then less the maximum: its error
///   is at most 80 u sum |q k| / sqrt(72) + 4 u |score|; expf adds 2 ulp. Call the relative error of a weight rho.
/// - each later key block multiplies both sums by expf of the maximum's step: 8 u per block covers it.
/// - both sums add n terms in FP32 (n u each), and the weights in P v are rounded to BF16 (B).
///
/// So o / l is within t = (B + 2 rho + (2 n + 8 blocks + 8) u) A of the true value; then the rounding to BF16.
fn attention_check(qkv: &[u16], n: usize, got: &[u16]) -> Result<usize, String> {
    let blocks = n.div_ceil(64);
    let mut compared = 0;
    if n == 0 || got.len() < (SEG0 + n) * HIDDEN {
        return Err(format!("attention n {n}: {} results", got.len()));
    }
    for row in 0..n {
        for head in 0..HEADS {
            let q = head_of(qkv, row, 0, head);
            let mut scores = vec![0.0f64; n];
            let mut mag = 0.0f64;
            for (j, s) in scores.iter_mut().enumerate() {
                let k = head_of(qkv, j, 1, head);
                let (dot, abs) = q.iter().zip(k).fold((0.0f64, 0.0f64), |(d, a), (&x, &y)| {
                    (d + val(x) * val(y), a + (val(x) * val(y)).abs())
                });
                *s = dot / 72f64.sqrt();
                mag = mag.max(abs / 72f64.sqrt());
            }
            let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let largest = scores.iter().fold(0.0f64, |m, s| m.max(s.abs()));
            let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
            let sum: f64 = weights.iter().sum();
            let rho = 80.0 * U * mag + 4.0 * U * largest + 4.0 * U;
            let rel = B + 2.0 * rho + (2 * n + 8 * blocks + 8) as f64 * U;
            for c in 0..HEAD_DIM {
                let (mut want, mut a) = (0.0f64, 0.0f64);
                for (j, w) in weights.iter().enumerate() {
                    let v = val(head_of(qkv, j, 2, head)[c]);
                    want += w / sum * v;
                    a += w / sum * v.abs();
                }
                let t = rel * a + 1e-30;
                let i = (SEG0 + row) * HIDDEN + head * HEAD_DIM + c;
                within(&format!("attention n {n}"), i, val(got[i]), want, t + B * (want.abs() + t))?;
                compared += 1;
            }
        }
    }
    Ok(compared)
}

/// vit_attend's arithmetic for every query row: online softmax over key blocks of 64, the weights rounded to BF16.
/// `Fault::Rounded` rounds the sum of P v to BF16 before the division.
fn attention_emulated(qkv: &[u16], n: usize, fault: Fault) -> Vec<u16> {
    let mut out = vec![UNTOUCHED; (SEG0 + n + 4) * HIDDEN];
    let scale = 0.117_851_13_f32;
    for row in 0..n {
        let from = if fault == Fault::Shifted { (row + 1) % n } else { row };
        for head in 0..HEADS {
            let q: Vec<f32> = head_of(qkv, from, 0, head).iter().map(|&v| bf16_to_f32(v)).collect();
            let (mut m, mut l, mut o) = (f32::NEG_INFINITY, 0.0f32, [0.0f32; HEAD_DIM]);
            for first in (0..n).step_by(64) {
                let keys = first..(first + 64).min(n);
                let scores: Vec<f32> = keys
                    .clone()
                    .map(|j| q.iter().zip(head_of(qkv, j, 1, head)).fold(0.0f32, |a, (&x, &y)| a + x * bf16_to_f32(y)) * scale)
                    .collect();
                let top = scores.iter().copied().fold(m, f32::max);
                let alpha = (m - top).exp();
                m = top;
                let p: Vec<f32> = scores.iter().map(|&s| (s - m).exp()).collect();
                l = l * alpha + p.iter().sum::<f32>();
                o.iter_mut().for_each(|v| *v *= alpha);
                for (j, &p) in keys.zip(&p) {
                    for (o, &v) in o.iter_mut().zip(head_of(qkv, j, 2, head)) {
                        *o += round(p) * bf16_to_f32(v);
                    }
                }
            }
            let inv = 1.0 / l;
            for c in 0..HEAD_DIM {
                let sum = if fault == Fault::Rounded { round(o[c]) } else { o[c] };
                out[(SEG0 + row) * HIDDEN + head * HEAD_DIM + c] = f32_to_bf16(sum * inv);
            }
        }
    }
    out
}

/// A case with one right answer in bits. Every key is zero, so every score is zero and every weight exactly 1, and the
/// values are integers: each output is `sum v * (1 / n)` in FP32, rounded once. n is no power of two, and both sizes
/// take more than one key block.
fn attend_exact_cases() -> Vec<(usize, Vec<u16>)> {
    let mut rng = Rng(15);
    [68usize, 200]
        .into_iter()
        .map(|n| {
            let mut qkv = rng.ints((SEG0 + n + 4) * QKV, 63);
            for row in qkv.chunks_exact_mut(QKV) {
                row[HIDDEN..2 * HIDDEN].fill(0);
            }
            (n, qkv)
        })
        .collect()
}

fn attend(stream: &Stream, f: &Function, qkv: &DeviceBuffer<u16>, out: &DeviceBuffer<u16>, n: usize, q: (usize, usize)) {
    let (gx, gy) = vk::attend_grid(q.1 - q.0);
    let cfg = LaunchConfig { grid: (gx, gy, 1), block: (vk::ATTEND_THREADS, 1, 1), shared_mem_bytes: 0, pdl: false };
    let (pq, po, seg0, n, q0, q1) = (qkv.device_ptr(), out.device_ptr(), SEG0 as i32, n as i32, q.0 as i32, q.1 as i32);
    unsafe { stream.launch(f, &cfg, &mut args![pq, seg0, n, q0, q1, po]).unwrap() };
    stream.synchronize().unwrap();
}

/// A row's result does not depend on which other rows the launch computes: a sub-range gives the same bits.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn attention_matches_the_reference() {
    let (ctx, module) = setup();
    let stream = Stream::new(&ctx).unwrap();
    let f = kernel(&module, names::VIT_ATTEND);
    // Query rows compared with the tolerance and bit for bit, and sub-range launches checked.
    let (mut close, mut bits, mut ranges) = (0, 0, 0);
    for (n, qkv) in attend_cases() {
        let total = SEG0 + n + 4;
        let dq = upload(&ctx, &qkv);
        let out = filled(&ctx, total * HIDDEN);
        attend(&stream, &f, &dq, &out, n, (0, n));
        let got = out.to_vec().unwrap();
        for (i, &v) in got.iter().enumerate() {
            let row = i / HIDDEN;
            assert!(row >= SEG0 && row < SEG0 + n || v == UNTOUCHED, "n {n}: wrote row {row} outside the image");
        }
        close += pass(attention_check(&qkv, n, &got)) / HIDDEN;
        // A range of query rows that starts and ends inside a CTA's 64.
        if n > 8 {
            let (a, b) = (3, n - 5);
            let sub = filled(&ctx, total * HIDDEN);
            attend(&stream, &f, &dq, &sub, n, (a, b));
            let sub = sub.to_vec().unwrap();
            for (i, &v) in sub.iter().enumerate() {
                let row = i / HIDDEN;
                let want = if row >= SEG0 + a && row < SEG0 + b { got[i] } else { UNTOUCHED };
                assert_eq!(v, want, "n {n}, rows {a}..{b}: row {row}");
            }
            ranges += 1;
        }
    }
    for (n, qkv) in attend_exact_cases() {
        let out = filled(&ctx, (SEG0 + n + 4) * HIDDEN);
        attend(&stream, &f, &upload(&ctx, &qkv), &out, n, (0, n));
        assert_eq!(out.to_vec().unwrap(), attention_emulated(&qkv, n, Fault::None), "n {n}: exact case");
        bits += n;
    }
    // Sub-ranges: every case above 8 rows, three of them.
    assert_eq!((close, bits, ranges), (ATTEND_QUERIES, ATTEND_EXACT_QUERIES, 3));
}

/// The tolerance holds the worst case, so it cannot see one more rounding here: the exact cases do.
#[test]
fn attention_checks_pass_the_emulation_and_fail_a_wrong_kernel() {
    let cases = attend_cases();
    assert_eq!(cases.iter().map(|(n, _)| n).sum::<usize>(), ATTEND_QUERIES);
    for fault in [Fault::None, Fault::Rounded, Fault::Shifted] {
        let failed = cases.iter().filter(|(n, qkv)| attention_check(qkv, *n, &attention_emulated(qkv, *n, fault)).is_err()).count();
        println!("attention {fault:?}: {failed} of {} cases fail", cases.len());
        if fault != Fault::Rounded {
            assert_eq!(failed == 0, fault == Fault::None, "{fault:?}: {failed} cases fail");
        }
    }
    let mut queries = 0;
    for (n, qkv) in attend_exact_cases() {
        let right = attention_emulated(&qkv, n, Fault::None);
        queries += pass(attention_check(&qkv, n, &right)) / HIDDEN;
        // The same bits as the mean of v taken directly.
        for head in 0..HEADS {
            for c in 0..HEAD_DIM {
                let sum: f32 = (0..n).map(|j| bf16_to_f32(head_of(&qkv, j, 2, head)[c])).sum();
                let want = f32_to_bf16(sum * (1.0 / n as f32));
                assert!((0..n).all(|row| right[(SEG0 + row) * HIDDEN + head * HEAD_DIM + c] == want), "n {n} head {head} {c}");
            }
        }
        assert_ne!(right, attention_emulated(&qkv, n, Fault::Rounded), "n {n}");
    }
    assert_eq!(queries, ATTEND_EXACT_QUERIES);
}
