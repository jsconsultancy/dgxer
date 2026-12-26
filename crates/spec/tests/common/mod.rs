//! The draft head's routed experts, packed by the standalone kernels from checkpoint bytes that the test reads itself.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, LaunchConfig, Module, Stream, args};
use dgx_kernels::names;
use dgx_model::CheckpointIndex;

const HIDDEN: usize = dgx_moe::HIDDEN;
const INTER: usize = dgx_moe::INTER;

/// `experts` in the T8 layout, one after the other, by the packer of this build's checkpoint format.
pub fn pack(ctx: &Arc<Context>, module: &Arc<Module>, stream: &Stream, index: &CheckpointIndex, experts: &[usize]) -> DeviceBuffer<u8> {
    if dgx_shapes::IS_QWEN4 { pack_fused_bf16(ctx, module, stream, index, experts) } else { pack_fp8(ctx, module, stream, index, experts) }
}

/// Qwen3.8: the FP8 bytes and BF16 block scales of each expert back to back, then `mtp_pack_experts`.
fn pack_fp8(ctx: &Arc<Context>, module: &Arc<Module>, stream: &Stream, index: &CheckpointIndex, experts: &[usize]) -> DeviceBuffer<u8> {
    let stride = (3 * INTER * HIDDEN + 3 * (INTER / 128) * (HIDDEN / 128) * 2).next_multiple_of(256);
    let mut src = vec![0u8; experts.len() * stride];
    for (i, &x) in experts.iter().enumerate() {
        let mut at = i * stride;
        for t in ["gate_proj.weight", "up_proj.weight", "down_proj.weight", "gate_proj.weight_scale_inv", "up_proj.weight_scale_inv", "down_proj.weight_scale_inv"] {
            let e = index.get(&format!("mtp.layers.0.mlp.experts.{x}.{t}")).unwrap();
            let n = e.bytes as usize;
            File::open(index.shard_path(e)).unwrap().read_exact_at(&mut src[at..at + n], e.offset).unwrap();
            at += n;
        }
    }
    let mut srcd = DeviceBuffer::<u8>::alloc(ctx, src.len()).unwrap();
    srcd.copy_from_host(&src).unwrap();
    let dst = DeviceBuffer::<u8>::alloc(ctx, experts.len() * dgx_moe::SHARED_BYTES).unwrap();
    let (d, s, n, sr) = (dst.device_ptr(), srcd.device_ptr(), experts.len() as i32, stride as i64);
    let f = module.function(names::MTP_PACK_EXPERTS).unwrap();
    unsafe { stream.launch(&f, &LaunchConfig::linear(48 * 8, 256), &mut args![d, s, n, sr]).unwrap() };
    stream.synchronize().unwrap();
    dst
}

/// Qwen4: `gate_up_proj` [E][gate rows, then up rows][HIDDEN] and `down_proj` [E][HIDDEN][INTER], BF16.
fn pack_fused_bf16(ctx: &Arc<Context>, module: &Arc<Module>, stream: &Stream, index: &CheckpointIndex, experts: &[usize]) -> DeviceBuffer<u8> {
    let part = INTER * HIDDEN * 2;
    let scales_of_one = (INTER / 128) * (HIDDEN / 128);
    let (f_scales, f_pack) = (module.function(c"moe_fp8_block_scales").unwrap(), module.function(c"moe_pack_fp8").unwrap());
    let dst = DeviceBuffer::<u8>::alloc(ctx, experts.len() * dgx_moe::SHARED_BYTES).unwrap();
    let mut src = DeviceBuffer::<u8>::alloc(ctx, 3 * part).unwrap();
    let scales = DeviceBuffer::<f32>::alloc(ctx, 3 * scales_of_one).unwrap();
    for (i, &x) in experts.iter().enumerate() {
        let mut host = vec![0u8; 3 * part];
        let (gate_up, down) = host.split_at_mut(2 * part);
        for (name, bytes) in [("gate_up_proj", gate_up), ("down_proj", down)] {
            let e = index.get(&format!("mtp.layers.0.mlp.experts.{name}")).unwrap();
            let at = e.offset + (x * bytes.len()) as u64;
            File::open(index.shard_path(e)).unwrap().read_exact_at(bytes, at).unwrap();
        }
        src.copy_from_host(&host).unwrap();
        let w = |i: usize| src.device_ptr() + (i * part) as u64;
        let s = |i: usize| scales.device_ptr() + (i * scales_of_one * 4) as u64;
        let (h, n) = (HIDDEN as i32, INTER as i32);
        let out = dst.device_ptr() + (i * dgx_moe::SHARED_BYTES) as u64;
        let grid = |bytes: usize| LaunchConfig::linear((bytes / 16).div_ceil(256) as u32, 256);
        unsafe {
            for (i, (rows, cols)) in [(n, h), (n, h), (h, n)].into_iter().enumerate() {
                let cfg = LaunchConfig { grid: ((cols / 128) as u32, (rows / 128) as u32, 1), ..LaunchConfig::linear(1, 256) };
                let (wp, sp) = (w(i), s(i));
                stream.launch(&f_scales, &cfg, &mut args![wp, rows, cols, sp]).unwrap();
            }
            let (w0, s0, w1, s1, w2, s2, null) = (w(0), s(0), w(1), s(1), w(2), s(2), 0u64);
            let out_down = out + dgx_moe::SHARED_GU_BYTES as u64;
            let (gu_slices, dn_slices) = (dgx_moe::A_UNITS as i32, dgx_moe::B_UNITS as i32);
            stream.launch(&f_pack, &grid(dgx_moe::SHARED_GU_BYTES), &mut args![out, w0, s0, w1, s1, gu_slices, h]).unwrap();
            stream.launch(&f_pack, &grid(dgx_moe::SHARED_BYTES - dgx_moe::SHARED_GU_BYTES), &mut args![out_down, w2, s2, null, null, dn_slices, n]).unwrap();
        }
        stream.synchronize().unwrap();
    }
    dst
}
