//! `ple_pf_kv` (the PLE key/value projection for prefill) against the decode
//! kernel `ple_kv` on the same random rows and weights: both are BF16 products
//! with FP32 accumulation, so they agree to within a BF16 rounding step. A Qwen4
//! build has a pair of kernels for each row format, FP8 and BF16; both are run.

mod common;

use std::ffi::CStr;

use common::*;
use dgx_gpu::{LaunchConfig, Stream};
use dgx_kernels::names;

const H: usize = dgx_shapes::HIDDEN;
const C: usize = dgx_shapes::XW;
/// Grid y of the prefill kernels: the (C + H) / 16 output tiles over 8 tiles per block. 100 for Qwen3.8, 80 for Qwen4.
const PF_TILES: u32 = ((C + H) / 128) as u32;

/// dgx_ple::kv_weights::tile, copied: [tile][kb][j][lane][8].
fn tile(key: &[u16], value: &[u16]) -> Vec<u16> {
    let row = |r: usize| if r < C { &key[r * H..][..H] } else { &value[(r - C) * H..][..H] };
    let mut out = Vec::with_capacity(key.len() + value.len());
    for t in 0..(C + H) / 16 {
        for kb in 0..H / 64 {
            for j in 0..4 {
                for lane in 0..32 {
                    let (g, q) = (lane / 4, lane % 4);
                    let r = 16 * t + g + 8 * (j / 2);
                    out.extend_from_slice(&row(r)[64 * kb + 16 * q + 8 * (j % 2)..][..8]);
                }
            }
        }
    }
    out
}

/// One row format of the build: the prefill kernel, the decode kernel, the bytes of a value, and the decode kernel's shared
/// memory for one row (0: it reads the tokens from global memory).
struct Format {
    prefill: &'static CStr,
    decode: &'static CStr,
    value_bytes: usize,
    row_smem: usize,
}

const FORMATS: &[Format] = if dgx_shapes::IS_QWEN4 {
    &[
        Format { prefill: names::PLE_PF_KV_F8, decode: names::PLE_KV_F8, value_bytes: 1, row_smem: 0 },
        Format { prefill: names::PLE_PF_KV, decode: names::PLE_KV, value_bytes: 2, row_smem: 0 },
    ]
} else {
    &[Format { prefill: names::PLE_PF_KV, decode: names::PLE_KV, value_bytes: 1, row_smem: H + 64 }]
};

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn ple_pf_kv_matches_decode_kernel() {
    for f in FORMATS {
        run(f);
    }
}

fn run(f: &Format) {
    let rows = 300;
    let mut x = 0x9e3779b9u32;
    let mut rnd = || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x
    };
    // Weights ~ N(0, 0.02)-ish BF16. Rows of FP8 codes with exponents 4..10 (no NaN codes), or of BF16 values of the same size.
    let mut wgen = |n: usize| -> Vec<u16> { (0..n).map(|_| f32_to_bf16(((rnd() % 2001) as f32 - 1000.0) * 4e-5)).collect() };
    let (key_w, value_w) = (wgen(C * H), wgen(H * H));
    let tiled = tile(&key_w, &value_w);
    let e8: Vec<u8> = if f.value_bytes == 1 {
        (0..rows * H)
            .map(|_| {
                let h = rnd();
                ((h & 0x80) | ((4 + (h >> 8) % 7) << 3) | ((h >> 12) & 7)) as u8
            })
            .collect()
    } else {
        (0..rows * H).flat_map(|_| f32_to_bf16(((rnd() % 2001) as f32 - 1000.0) * 1e-3).to_le_bytes()).collect()
    };
    let (token, scale) = (H * f.value_bytes, 0.0625f32);

    let (ctx, module) = setup();
    let stream = Stream::new(&ctx).unwrap();
    let (e8_d, w_d) = (upload(&ctx, &e8), upload(&ctx, &tiled));
    let (key_a, val_a) = (zeros::<u16>(&ctx, rows * C), zeros::<u16>(&ctx, rows * H));
    let (key_b, val_b) = (zeros::<u16>(&ctx, rows * C), zeros::<u16>(&ctx, rows * H));
    let pf = module.function(f.prefill).unwrap();
    pf.set_max_dynamic_shared_mem(dgx_kernels::PLE_PF_KV_SMEM).unwrap();
    let (ep, sc, rr, wp, kp, vp) = (e8_d.device_ptr(), scale, rows as i32, w_d.device_ptr(), key_a.device_ptr(), val_a.device_ptr());
    let cfg = LaunchConfig { grid: (rows.div_ceil(256) as u32, PF_TILES, 1), block: (256, 1, 1), shared_mem_bytes: dgx_kernels::PLE_PF_KV_SMEM, pdl: true };
    // Qwen4 builds take a row-scale pointer last (kernels/shapes.cuh DGX_RS_PARAM); 0 = none (here and below).
    unsafe { dgx_gpu::launch_plus!(stream, &pf, &cfg, dgx_shapes::IS_QWEN4, 0u64; ep, sc, rr, wp, kp, vp).unwrap() };
    // Decode kernel, 32 rows at a time.
    let kv = module.function(f.decode).unwrap();
    if f.row_smem > 0 {
        kv.set_max_dynamic_shared_mem((32 * f.row_smem) as u32).unwrap();
    }
    for r0 in (0..rows).step_by(32) {
        let n = 32.min(rows - r0);
        let (ep, kp, vp, nr) = (e8_d.device_ptr() + (r0 * token) as u64, key_b.device_ptr() + (r0 * C * 2) as u64, val_b.device_ptr() + (r0 * H * 2) as u64, n as u32);
        let cfg = LaunchConfig { grid: (48, 1, 1), block: (dgx_shapes::T_PLE_KV_WARPS as u32 * 32, 1, 1), shared_mem_bytes: (n.div_ceil(8) * 8 * f.row_smem) as u32, pdl: true };
        unsafe { dgx_gpu::launch_plus!(stream, &kv, &cfg, dgx_shapes::IS_QWEN4, 0u64; ep, scale, wp, kp, vp, nr).unwrap() };
    }
    stream.synchronize().unwrap();
    for (what, a, b) in [("key", &key_a, &key_b), ("value", &val_a, &val_b)] {
        let (a, b) = (bf16s(&a.to_vec().unwrap()), bf16s(&b.to_vec().unwrap()));
        assert!(b.iter().filter(|v| v.abs() > 0.0).count() > b.len() / 2, "{what}: the decode kernel left most of its output at zero");
        let d = compare(&a, &b, 2.0 / 256.0, 1.0 / 1024.0);
        println!("{} bytes a value, {what}: {d:?}", f.value_bytes);
        assert_eq!(d.bad, 0, "{} bytes a value, {what}: {d:?}", f.value_bytes);
    }
}
