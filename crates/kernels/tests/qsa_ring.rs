//! The ring of raw indexer keys (`qsa_prep_*`) after a speculative round of which only the first rows stay.
//!
//! A round writes the keys of all its rows into the ring before it is known how many of them stay. The next round then
//! completes a group of 4 positions from up to 3 kept rows in the ring. So a key of a row that did not stay must not take
//! the slot of a kept one. Each case runs a round of `n` rows, of which `ne` stay, and then a round of 4 rows. The
//! compressed key of the group that the last round completes must equal that of a run in which the first round had only
//! its `ne` rows.

mod common;

use common::*;
use dgx_gpu::{DeviceBuffer, LaunchConfig, Stream, args};
use dgx_kernels::{QSA_RING_ROWS, names};
use dgx_shapes::{HEAD_DIM, NKV, NQ};

const ID: usize = 128;
/// Columns of a projection row; the indexer key is the last `ID` of them (qsa.cu IK_OFF).
const PROJ_W: usize = NQ * 2 * HEAD_DIM + 2 * NKV * HEAD_DIM + 4 * ID + ID;
const PAGE: usize = 64;
/// Compressed keys per page: one for 4 positions.
const CK_PER_PAGE: usize = 16;
/// Logical pages per sequence in the page table. The cases use the pages from `LP0` on.
const TW: usize = 80;
const LP0: usize = 64;

/// The raw key of position `p` of sequence `s`; `stays` false gives the values of a row that does not stay.
fn key(s: usize, p: usize, stays: bool) -> Vec<u16> {
    let mut x = ((s as u64) << 32 | (p as u64) << 1 | stays as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..ID)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            f32_to_bf16((x >> 40) as f32 / (1u64 << 23) as f32 - 1.0)
        })
        .collect()
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn a_row_that_does_not_stay_overwrites_no_key_of_the_next_group() {
    let (ctx, module) = setup();
    let stream = Stream::new(&ctx).unwrap();
    // (position of the round's first row, its rows, how many of them stay)
    let mut cases = vec![];
    for a in 0..4usize {
        for n in [4usize, 9, 13, 14, 15, 16, 17, 20, 24, 32] {
            for ne in 1..=n {
                cases.push((LP0 * PAGE + 4 * (cases.len() % 4) + a, n, ne));
            }
        }
    }
    let m = cases.len();
    let table: Vec<i32> = (0..m).flat_map(|s| (0..TW).map(move |lp| if (LP0..LP0 + 2).contains(&lp) { (2 * s + lp - LP0) as i32 } else { 0 })).collect();
    let cos_sin: Vec<u16> = (0..(LP0 + 2) * PAGE * 64)
        .map(|i| {
            let x = (i / 64) as f32 / 10000f32.powf((i % 32) as f32 / 32.0);
            f32_to_bf16(if i % 64 < 32 { x.cos() } else { x.sin() })
        })
        .collect();
    let (table_d, cs_d) = (upload(&ctx, &table), upload(&ctx, &cos_sin));
    // norm weights of 0 (the kernel adds 1) and scales of 1
    let (w_main, w_ix) = (zeros::<u16>(&ctx, HEAD_DIM), zeros::<u16>(&ctx, ID));

    // One launch of the kernel: (first position, raw keys of its rows) per sequence.
    let prep = |ring: &DeviceBuffer<u16>, ck: &DeviceBuffer<u8>, kv: &DeviceBuffer<u8>, rounds: &[(usize, Vec<Vec<u16>>)]| {
        let (mut seqs, mut proj) = (vec![], vec![]);
        for (s, (pos, rows)) in rounds.iter().enumerate() {
            seqs.extend([(proj.len() / PROJ_W) as i32, rows.len() as i32, *pos as i32, s as i32]);
            for k in rows {
                proj.resize(proj.len() + PROJ_W - ID, 0u16);
                proj.extend(k);
            }
        }
        let n_rows = proj.len() / PROJ_W;
        let (proj_d, seqs_d) = (upload(&ctx, &proj), upload(&ctx, &seqs));
        let (q, iq) = (zeros::<u16>(&ctx, n_rows * NQ * HEAD_DIM), zeros::<u8>(&ctx, n_rows * 4 * ID));
        let (pp, stride, sp, ns, tp, tw, csp) = (proj_d.device_ptr(), PROJ_W as i32, seqs_d.device_ptr(), m as i32, table_d.device_ptr(), TW as i32, cs_d.device_ptr());
        let (w0, w1, w2, w3, ks, vs) = (w_main.device_ptr(), w_main.device_ptr(), w_ix.device_ptr(), w_ix.device_ptr(), 1f32, 1f32);
        let (qo, iqo, kvp, ckp, rp) = (q.device_ptr(), iq.device_ptr(), kv.device_ptr(), ck.device_ptr(), ring.device_ptr());
        let f = module.function(names::QSA_PREP_KV8_IX8).unwrap();
        let cfg = LaunchConfig { grid: ((m + n_rows) as u32, 1, 1), block: (256, 1, 1), shared_mem_bytes: 0, pdl: false };
        unsafe { stream.launch(&f, &cfg, &mut args![pp, stride, sp, ns, tp, tw, csp, w0, w1, w2, w3, ks, vs, qo, iqo, kvp, ckp, rp]).unwrap() };
        stream.synchronize().unwrap();
    };
    // The compressed key of each case's last group. `all_rows`: the first round has all its rows, not only those that stay.
    let run = |all_rows: bool| -> Vec<Vec<u8>> {
        let ring = zeros::<u16>(&ctx, m * QSA_RING_ROWS * ID);
        let ck = zeros::<u8>(&ctx, 2 * m * CK_PER_PAGE * ID);
        let kv = zeros::<u8>(&ctx, 2 * m * NKV * PAGE * 2 * HEAD_DIM);
        let rounds = |f: &dyn Fn(usize, (usize, usize, usize)) -> (usize, Vec<Vec<u16>>)| cases.iter().enumerate().map(|(s, &c)| f(s, c)).collect::<Vec<_>>();
        // the 4 positions before the round, then the round, then the next one
        prep(&ring, &ck, &kv, &rounds(&|s, (p0, _, _)| (p0 - 4, (p0 - 4..p0).map(|p| key(s, p, true)).collect())));
        prep(&ring, &ck, &kv, &rounds(&|s, (p0, n, ne)| (p0, (0..if all_rows { n } else { ne }).map(|i| key(s, p0 + i, i < ne)).collect())));
        prep(&ring, &ck, &kv, &rounds(&|s, (p0, _, ne)| (p0 + ne, (p0 + ne..p0 + ne + 4).map(|p| key(s, p, true)).collect())));
        let h = ck.to_vec().unwrap();
        let group = |s: usize, p: usize| (table[s * TW + p / PAGE] as usize * CK_PER_PAGE + p % PAGE / 4) * ID;
        cases.iter().enumerate().map(|(s, &(p0, _, ne))| h[group(s, p0 + ne)..][..ID].to_vec()).collect()
    };
    let (got, want) = (run(true), run(false));
    assert!(want.iter().all(|k| k.iter().filter(|&&b| b & 0x7f != 0).count() > ID / 2), "the reference keys are real values");
    // Rows per round -> (groups with a wrong key, groups whose own keys are partly in the ring).
    let mut by_n = std::collections::BTreeMap::<usize, (usize, usize)>::new();
    for (s, &(p0, n, ne)) in cases.iter().enumerate() {
        let e = by_n.entry(n).or_default();
        e.0 += (got[s] != want[s]) as usize;
        e.1 += (!(p0 + ne).is_multiple_of(4)) as usize;
    }
    for (n, (wrong, open)) in &by_n {
        println!("RINGTEST {QSA_RING_ROWS} slots, rounds of {n:2} rows: {wrong} of {open} open groups have a wrong key");
    }
    assert_eq!(by_n.values().map(|e| e.0).sum::<usize>(), 0, "groups with a wrong key");
}
