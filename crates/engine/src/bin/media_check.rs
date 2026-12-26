//! Prompts with pictures against a recorded reference: the reference's own picture rows go into the prefill, so this checks
//! the embedding rows and the rotary positions without this repository's picture encoder.
//!
//! ```text
//! media_check --dgxw FILE --ref DIR [--only NAME] [--skip-controls]
//! ```
//! DIR holds a folder per prompt: `answer.json` (`prompt_ids`, `grids` [[t, h, w] in patches], `tokens`, `logprobs`: per
//! token the most likely [id, log probability]) and the encoder's output `c0-out.bf16` or `.f32`, `c1-out...` in call order.
//! The answer's tokens are forced one per step. Per position: KL(P || Q) with P the reference's listed tokens and one bucket
//! for the rest, and whether the most likely token is the same. The controls (`wrong_plans`) are
//! runs with one thing wrong.
//! Two engines never agree exactly, and that spread can hide what a control changes. So for each control there is also its
//! `place`: with r, c and p the log probabilities of the real run, the control and the reference (each token's listed ones,
//! less their mean weighted by p), the sum of (p - c)(r - c) over the sum of (r - c)^2, weighted by p. The reference lies at 1 when it does what
//! the real run does, at 0 when it does what the control does. A spread that both runs share, or that has no relation to the
//! control's change, does not move it. Its error is a jackknife over the prompts.
//! `--keys` compares inner values instead, with a BF16 key-value cache, for the prompts whose attention values the reference recorded: see
//! `check_keys`. `--layers [--again DIR2]` compares the inputs of the attention and of the MLP at every layer, for prompts of
//! one pass: see `check_layers`. DIR2 is the reference's second run, for its spread against itself.
//! Needs the whole model: run under the GPU lock. The exit status says only that everything ran: the caller judges the places.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use dgx_engine::round_forward::target_kv;
use dgx_engine::media::{LaneMedia, MediaRows, Picture, RopePlan};
use dgx_engine::{Engine, Options, HID, VOCAB};

#[path = "common/load.rs"]
mod load;

const IMAGE_PAD: u32 = 248_056;

struct Case {
    name: String,
    prompt: Vec<u32>,
    tokens: Vec<u32>,
    top: Vec<Vec<(u32, f64)>>,
    pictures: Vec<Picture>,
    rows: Vec<u16>,
}

fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    (b.wrapping_add(0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}

fn read_case(dir: &Path) -> Result<Case> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("answer.json"))?)?;
    let ids = |k: &str| -> Result<Vec<u32>> { Ok(v[k].as_array().with_context(|| format!("no {k}"))?.iter().map(|t| t.as_u64().unwrap() as u32).collect()) };
    let (prompt, tokens) = (ids("prompt_ids")?, ids("tokens")?);
    let top = v["logprobs"].as_array().context("no logprobs")?.iter().map(|p| p.as_array().unwrap().iter().map(|e| (e[0].as_u64().unwrap() as u32, e[1].as_f64().unwrap())).collect()).collect();
    let mut rows = Vec::new();
    for call in 0..v["calls"].as_u64().context("no calls")? {
        let (b, f) = (dir.join(format!("c{call}-out.bf16")), dir.join(format!("c{call}-out.f32")));
        if b.exists() {
            rows.extend(std::fs::read(&b)?.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])));
        } else {
            rows.extend(std::fs::read(&f)?.chunks_exact(4).map(|c| bf16(f32::from_le_bytes(c.try_into().unwrap()))));
        }
    }
    let (mut pictures, mut at) = (Vec::new(), 0);
    for g in v["grids"].as_array().context("no grids")? {
        let g: Vec<usize> = g.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        ensure!(g.len() == 3 && g[0] == 1 && g[1] % 2 == 0 && g[2] % 2 == 0, "grid {g:?}");
        let (h, w) = (g[1] / 2, g[2] / 2);
        let start = at + prompt[at..].iter().position(|&t| t == IMAGE_PAD).context("fewer runs of picture tokens than grids")?;
        ensure!(prompt[start..].iter().take_while(|&&t| t == IMAGE_PAD).count() == h * w, "the run at {start} is not {h} x {w}");
        pictures.push(Picture { start, h, w });
        at = start + h * w;
    }
    ensure!(!prompt[at..].contains(&IMAGE_PAD), "more runs of picture tokens than grids");
    ensure!(rows.len() == pictures.iter().map(|p| p.h * p.w).sum::<usize>() * HID, "{} words of encoder output for {pictures:?}", rows.len());
    Ok(Case { name: dir.file_name().unwrap().to_string_lossy().into_owned(), prompt, tokens, top, pictures, rows })
}

/// KL(P || Q) over P's listed tokens plus one bucket for the rest; `logits` over the whole vocabulary.
fn kl(top: &[(u32, f64)], logits: &[f32], lse: f64) -> f64 {
    let (mut k, mut ps, mut qs) = (0f64, 0f64, 0f64);
    for &(t, lp) in top {
        let lq = logits[t as usize] as f64 - lse;
        k += lp.exp() * (lp - lq);
        ps += lp.exp();
        qs += lq.exp();
    }
    let (pt, qt) = ((1.0 - ps).max(0.0), (1.0 - qs).max(1e-12));
    if pt > 1e-12 { k + pt * (pt / qt).ln() } else { k }
}

#[derive(Default, Clone, Copy)]
struct Score {
    kl: f64,
    same: usize,
    n: usize,
}

impl Score {
    fn add(&mut self, o: Score) {
        (self.kl, self.same, self.n) = (self.kl + o.kl, self.same + o.same, self.n + o.n);
    }
    fn show(&self) -> String {
        format!("KL {:.5}, same first token {}/{}", self.kl / self.n.max(1) as f64, self.same, self.n)
    }
}

const NO_ROWS: &str = "no picture rows";

/// The controls: each is wrong in one way only.
/// - positions of text: every token at its slot;
/// - height and width exchanged;
/// - text after a picture at the picture's token count, not at its longer side;
/// - the pictures' rows left as the embedding of their placeholder.
fn wrong_plans(plan: &RopePlan, pictures: &[Picture]) -> [(&'static str, RopePlan); 4] {
    let end = plan.rows.len();
    let flat = RopePlan { rows: (0..end as u32).map(|i| [i; 3]).collect(), delta: 0 };
    let exchanged = RopePlan { rows: plan.rows.iter().map(|&[t, h, w]| [t, w, h]).collect(), delta: plan.delta };
    let mut by_count = flat.clone();
    for p in pictures {
        for (n, r) in by_count.rows[p.start..p.start + p.h * p.w].iter_mut().enumerate() {
            *r = [p.start as u32, (p.start + n / p.w) as u32, (p.start + n % p.w) as u32];
        }
    }
    [("positions of text", flat), ("height and width exchanged", exchanged), ("text after a picture by token count", by_count), (NO_ROWS, plan.clone())]
}

/// The two sums of a place's quotient, and what says how many tokens carry it.
#[derive(Clone, Copy, Default)]
struct Place {
    num: f64,
    den: f64,
    /// The sum of the squares of each token's part of `den`: den^2 / squares is the number of tokens that carry the result.
    squares: f64,
}

/// The place of the reference between a control (0) and the real run (1). A token counts by the square of the difference
/// between the two runs, so one where they agree counts nothing.
fn place(top: &[Vec<(u32, f64)>], real: &[Vec<f64>], control: &[Vec<f64>]) -> Place {
    let mut out = Place::default();
    for ((t, r), c) in top.iter().zip(real).zip(control) {
        let w: Vec<f64> = t.iter().map(|e| e.1.exp()).collect();
        let sum: f64 = w.iter().sum();
        let mean = |x: &dyn Fn(usize) -> f64| w.iter().enumerate().map(|(i, w)| w * x(i)).sum::<f64>() / sum;
        let (mp, mr, mc) = (mean(&|i| t[i].1), mean(&|i| r[i]), mean(&|i| c[i]));
        let mut den = 0.0;
        for i in 0..t.len() {
            let d = (r[i] - mr) - (c[i] - mc);
            out.num += w[i] * ((t[i].1 - mp) - (c[i] - mc)) * d;
            den += w[i] * d * d;
        }
        out.den += den;
        out.squares += den * den;
    }
    out
}

/// The place over all prompts and its standard error (jackknife over the prompts).
fn place_of(v: &[Place]) -> (f64, f64) {
    let (n, d) = v.iter().fold((0.0, 0.0), |a, x| (a.0 + x.num, a.1 + x.den));
    let k = v.len() as f64;
    let without: Vec<f64> = v.iter().map(|x| (n - x.num) / (d - x.den)).collect();
    let mean = without.iter().sum::<f64>() / k;
    (n / d, ((k - 1.0) / k * without.iter().map(|x| (x - mean).powi(2)).sum::<f64>()).sqrt())
}

/// The score of a run, and per answer token the log probabilities of the reference's listed tokens.
fn run(eng: &mut Engine, c: &Case, media: Option<LaneMedia>) -> Result<(Score, Vec<Vec<f64>>)> {
    eng.reset()?;
    let lane = eng.lane;
    eng.set_lane_media(lane, media)?;
    let (mut out, mut lps) = (Score::default(), Vec::with_capacity(c.tokens.len()));
    let mut o = eng.prefill(&c.prompt)?;
    for j in 0..c.tokens.len() {
        if j > 0 {
            o = eng.step(&[c.tokens[j - 1]], None)?;
        }
        let logits = eng.logits_all(1)?;
        let best = c.top[j].iter().fold((0, f64::MIN), |b, &(t, lp)| if lp > b.1 { (t, lp) } else { b }).0;
        let k = kl(&c.top[j], &logits[..VOCAB], o.lse[0] as f64);
        ensure!(k.is_finite(), "{}: KL {k} at answer token {j}", c.name);
        lps.push(c.top[j].iter().map(|&(t, _)| logits[t as usize] as f64 - o.lse[0] as f64).collect());
        out.add(Score { kl: k, same: (o.top_idx[0][0] == best) as usize, n: 1 });
    }
    Ok((out, lps))
}

const PAGE: usize = 64;
const NKV: usize = dgx_shapes::NKV;
const HD: usize = dgx_shapes::HEAD_DIM;

/// The attention values that the reference recorded for a prompt (`qk-LAYER-WHAT-PART.bf16`), its parts in order, or None.
fn recorded(dir: &Path, layer: &str, what: &str, width: usize, n: usize) -> Result<Option<Vec<f32>>> {
    let mut out = Vec::new();
    for part in 1.. {
        let (b, f) = (dir.join(format!("qk-{layer}-{what}-{part}.bf16")), dir.join(format!("qk-{layer}-{what}-{part}.f32")));
        if b.exists() {
            out.extend(std::fs::read(&b)?.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)));
        } else if f.exists() {
            out.extend(std::fs::read(&f)?.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())));
        } else {
            break;
        }
    }
    ensure!(out.is_empty() || out.len() == n * width, "{}: {layer} {what}: {} values, want {n} x {width}", dir.display(), out.len());
    Ok((!out.is_empty()).then_some(out))
}

/// The rotated keys of attention layer `qi`, rows 0..n of the current lane, from the BF16 key-value pool: [n][NKV HD].
fn keys(eng: &Engine, qi: usize, n: usize) -> Result<Vec<f32>> {
    let (kv, table, width) = target_kv(eng, qi);
    let copy = |to: *mut std::ffi::c_void, from: u64, bytes: usize| -> Result<()> {
        // SAFETY: `to` holds `bytes`, and `from` lies in the engine's pool or table.
        let r = unsafe { dgx_gpu::sys::cuMemcpyDtoH_v2(to, from, bytes) };
        ensure!(r == dgx_gpu::sys::CUresult::CUDA_SUCCESS, "copy from the device: {r:?}");
        Ok(())
    };
    ensure!(n.div_ceil(PAGE) <= width, "{n} rows do not fit the page table");
    let mut row = vec![0i32; n.div_ceil(PAGE)];
    copy(row.as_mut_ptr().cast(), table, row.len() * 4)?;
    let mut out = vec![0f32; n * NKV * HD];
    let mut page = vec![0u16; 2 * PAGE * NKV * HD]; // [NKV][PAGE][K | V]
    for (i, &p) in row.iter().enumerate() {
        copy(page.as_mut_ptr().cast(), kv + (p as usize * page.len() * 2) as u64, page.len() * 2)?;
        for (h, r) in (0..NKV).flat_map(|h| (0..PAGE.min(n - i * PAGE)).map(move |r| (h, r))) {
            let from = &page[(h * PAGE + r) * 2 * HD..][..HD];
            let to = &mut out[((i * PAGE + r) * NKV + h) * HD..][..HD];
            to.iter_mut().zip(from).for_each(|(t, &b)| *t = f32::from_bits((b as u32) << 16));
        }
    }
    Ok(out)
}

/// |a - b| over |b|.
fn relative(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let sq = |x: f64| x * x;
    (a.iter().zip(b).map(|(x, y)| sq(*x as f64 - *y as f64)).sum::<f64>() / b.iter().map(|y| sq(*y as f64)).sum::<f64>()).sqrt()
}

/// The position of slot `i`.
fn at(p: &RopePlan, i: usize) -> [u32; 3] {
    p.rows.get(i).copied().unwrap_or([(i - p.delta) as u32; 3])
}

/// The positions that the reference gave to its first attention layer (`qk-first-pos-PART.f32`: [3 or 1][slots of the part]), per slot.
fn recorded_positions(dir: &Path, n: usize) -> Result<Vec<[u32; 3]>> {
    let mut out = Vec::new();
    for part in 1.. {
        let f = dir.join(format!("qk-first-pos-{part}.f32"));
        if !f.exists() {
            break;
        }
        let k = std::fs::metadata(dir.join(format!("qk-first-k-{part}.bf16")))?.len() as usize / (2 * NKV * HD);
        let v: Vec<f32> = std::fs::read(&f)?.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        ensure!(k > 0 && (v.len() == k || v.len() == 3 * k), "{}: {} values for {k} slots", f.display(), v.len());
        ensure!(v.iter().all(|x| *x >= 0.0 && x.fract() == 0.0), "{}: a position is no whole number", f.display());
        out.extend((0..k).map(|i| [0, 1, 2].map(|a| v[if v.len() == k { i } else { a * k + i }] as u32)));
    }
    ensure!(out.len() == n, "{}: {} recorded positions, want {n}", dir.display(), out.len());
    Ok(out)
}

/// Copies `out.len()` words from the device.
fn from_device<T>(out: &mut [T], from: u64) -> Result<()> {
    // SAFETY: `out` holds the bytes, and `from` lies in a buffer that the engine keeps while its lane has this prompt.
    let r = unsafe { dgx_gpu::sys::cuMemcpyDtoH_v2(out.as_mut_ptr().cast(), from, std::mem::size_of_val(out)) };
    ensure!(r == dgx_gpu::sys::CUresult::CUDA_SUCCESS, "copy from the device: {r:?}");
    Ok(())
}

/// How many slots have the positions `want` in what the attention kernels read on the GPU: the lane's entry and its ready rows. A row must have the
/// very bits that the wanted position gives.
fn on_gpu(eng: &Engine, want: &[[u32; 3]]) -> Result<usize> {
    let (entries, table) = (eng.rope_entries().context("no entries")?, eng.rope_table().context("no table")?);
    let mut e = [0i32; 4];
    from_device(&mut e, entries + (eng.lane * 16) as u64)?;
    let (rows, end, delta) = (e[0] as u32 as u64 | (e[1] as u32 as u64) << 32, e[2] as usize, e[3] as usize);
    ensure!(end <= want.len() && delta <= end, "the lane's entry is {e:?}");
    let mut got = vec![0u16; end * 64];
    if end > 0 {
        from_device(&mut got, rows)?;
    }
    let bits = RopePlan { rows: want[..end].to_vec(), delta: 0 }.compose(table);
    let ready = got.chunks_exact(64).zip(bits.chunks_exact(64)).filter(|(a, b)| a == b).count();
    Ok(ready + (end..want.len()).filter(|&i| want[i] == [(i - delta) as u32; 3]).count())
}

/// The slots below `n` that `wrong` puts at another position than `real`.
fn moved(real: &RopePlan, wrong: &RopePlan, n: usize) -> Vec<usize> {
    (0..n).filter(|&i| at(real, i) != at(wrong, i)).collect()
}

/// The rows `at` of `x`, each `width` wide.
fn rows_of(x: &[f32], at: &[usize], width: usize) -> Vec<f32> {
    at.iter().flat_map(|&i| &x[i * width..][..width]).copied().collect()
}

/// `--keys`: the first and the last attention layer against the reference's: the layer's input, the rotated keys, and the input of the
/// layer's MLP, which holds the attention's output. For the real plan and for each wrong one; a wrong one's line ends with the number of slots
/// that it moves, and with the error of the real and of the wrong keys over these slots alone. Returns the lines that it printed.
fn check_keys(eng: &mut Engine, dir: &Path, c: &Case, media: Option<(&RopePlan, &[MediaRows])>) -> Result<usize> {
    let n = c.prompt.len();
    let layers: Vec<usize> = eng.layout().0.iter().enumerate().filter(|(_, t)| !matches!(t, dgx_model::config::LayerType::LinearAttention)).map(|(l, _)| l).collect();
    let picks = [("first", 0), ("last", layers.len() - 1)];
    let Some(_) = recorded(dir, "first", "k", NKV * HD, n)? else { return Ok(0) };
    let mut runs = vec![("real", media.map(|(p, r)| LaneMedia { plan: p.clone(), rows: r.to_vec() }))];
    if let Some((p, r)) = media {
        runs.extend(wrong_plans(p, &c.pictures).into_iter().filter(|w| w.0 != NO_ROWS).map(|(what, plan)| (what, Some(LaneMedia { plan, rows: r.to_vec() }))));
    }
    let plan = media.map(|(p, _)| p.clone()).unwrap_or_default();
    let positions = recorded_positions(dir, n)?;
    let (mut lines, mut real_keys) = (0, Vec::new());
    // The generated tokens: their keys after single steps, against one prefill of the prompt with them, with the real plan and with the text after a picture misplaced.
    let t = c.tokens.len().min(16);
    let all: Vec<_> = c.prompt.iter().chain(&c.tokens[..t]).copied().collect();
    let mut by_steps: Vec<Vec<f32>> = Vec::new();
    let mut says = vec![String::new(); picks.len()];
    let last_slots: Vec<usize> = (n..n + t).collect();
    let tail_runs = std::iter::once(("steps", true, plan.clone())).chain(std::iter::once(("prefill", false, plan.clone()))).chain(media.map(|(p, _)| ("moved", false, wrong_plans(p, &c.pictures)[2].1.clone())));
    for (what, steps, plan) in tail_runs {
        eng.reset()?;
        let lane = eng.lane;
        eng.set_lane_media(lane, media.map(|(_, r)| LaneMedia { plan, rows: r.to_vec() }))?;
        eng.prefill(if steps { &c.prompt } else { &all })?;
        for &x in c.tokens[..t].iter().filter(|_| steps) {
            eng.step(&[x], None)?;
        }
        eng.sync()?;
        for (pick, (_, qi)) in picks.into_iter().enumerate() {
            let k = rows_of(&keys(eng, qi, n + t)?, &last_slots, NKV * HD);
            if steps {
                by_steps.push(k);
            } else {
                says[pick] += &format!(" {what} {:.5}", relative(&by_steps[pick], &k));
            }
        }
    }
    for ((tag, _), say) in picks.iter().zip(&says) {
        println!("STEPS {} {tag}: tokens {t}{say}", c.name);
        lines += 1;
    }
    for (what, m) in runs {
        let slots = match (&media, &m) {
            (Some((real, _)), Some(m)) if what != "real" => moved(real, &m.plan, n),
            _ => Vec::new(),
        };
        eng.reset()?;
        let lane = eng.lane;
        eng.set_lane_media(lane, m)?;
        eng.prefill_capture = Some(Vec::new());
        eng.prefill(&c.prompt)?;
        eng.sync()?;
        println!("POSITIONS {} {}: {} of {n} slots on the GPU are the reference's, {} moved", c.name, what.replace(' ', "-"), on_gpu(eng, &positions)?, slots.len());
        lines += 1;
        let cap: BTreeMap<String, Vec<u16>> = eng.prefill_capture.take().unwrap().into_iter().collect();
        for (pick, (tag, qi)) in picks.into_iter().enumerate() {
            let ours_k = keys(eng, qi, n)?;
            let mut say = format!("KEYS {} {tag} {}:", c.name, what.replace(' ', "-"));
            let state = |k: String| -> Result<Vec<f32>> {
                Ok(cap.get(&k).with_context(|| format!("no captured {k}"))?.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect())
            };
            for (name, ours, w) in [
                ("in", state(format!("layers.{}.attn_hc.block_input", layers[qi]))?, HID),
                ("k", ours_k.clone(), NKV * HD),
                ("mlpin", state(format!("layers.{}.mlp_hc.block_input", layers[qi]))?, HID),
            ] {
                let theirs = recorded(dir, tag, name, w, n)?.with_context(|| format!("no recorded {tag} {name}"))?;
                let e = relative(&ours, &theirs);
                ensure!(e.is_finite(), "{}: {tag} {name} is not finite", c.name);
                say += &format!(" {name} {e:.5}");
            }
            if what == "real" {
                real_keys.push(ours_k);
            } else {
                ensure!(!slots.is_empty(), "{}: {what} moves no slot", c.name);
                let w = NKV * HD;
                let theirs = rows_of(&recorded(dir, tag, "k", w, n)?.with_context(|| format!("no recorded {tag} k"))?, &slots, w);
                let e = |k: &[f32]| relative(&rows_of(k, &slots, w), &theirs);
                say += &format!(" moved {} kreal {:.5} kwrong {:.5}", slots.len(), e(&real_keys[pick]), e(&ours_k));
            }
            println!("{say}");
            lines += 1;
        }
    }
    Ok(lines)
}

/// The slots of a prompt by their place: before the first picture, in a picture, the first 32 after a picture, later.
/// A prompt without pictures has one place, `text`.
fn places(pictures: &[Picture], n: usize) -> Vec<(&'static str, Vec<usize>)> {
    if pictures.is_empty() {
        return vec![("text", (0..n).collect())];
    }
    let mut out = vec![("before", Vec::new()), ("picture", Vec::new()), ("after32", Vec::new()), ("later", Vec::new())];
    for i in 0..n {
        let k = match pictures.iter().rfind(|p| p.start <= i) {
            None => 0,
            Some(p) => match i - p.start {
                d if d < p.h * p.w => 1,
                d if d < p.h * p.w + 32 => 2,
                _ => 3,
            },
        };
        out[k].1.push(i);
    }
    out.retain(|(_, v)| !v.is_empty());
    out
}

/// The median and the 90th of 100 of the relative error of each row in `at`, and the relative error of all of them.
fn row_errors(ours: &[f32], theirs: &[f32], at: &[usize], width: usize) -> [f64; 3] {
    let mut e: Vec<f64> = at.iter().map(|&i| relative(&ours[i * width..][..width], &theirs[i * width..][..width])).collect();
    e.sort_by(f64::total_cmp);
    [e[e.len() / 2], e[e.len() * 9 / 10], relative(&rows_of(ours, at, width), &rows_of(theirs, at, width))]
}

/// The inputs of the attention and of the MLP at every layer (`qk-lNN-attn-PART`, `qk-lNN-mlp-PART`) against the
/// reference's, by the place of a slot in the prompt; with `again`, also the reference's second run against its first.
fn check_layers(eng: &mut Engine, dir: &Path, again: Option<&Path>, c: &Case, media: Option<LaneMedia>) -> Result<usize> {
    let n = c.prompt.len();
    eng.reset()?;
    let lane = eng.lane;
    eng.set_lane_media(lane, media)?;
    eng.prefill_capture = Some(Vec::new());
    eng.prefill(&c.prompt)?;
    eng.sync()?;
    let cap: BTreeMap<String, Vec<u16>> = eng.prefill_capture.take().unwrap().into_iter().collect();
    let mut lines = 0;
    for l in 0..eng.layer_count() {
        for (tap, name) in [("attn", "attn_hc"), ("mlp", "mlp_hc")] {
            let ours = cap.get(&format!("layers.{l}.{name}.block_input")).with_context(|| format!("no captured layer {l} {tap}"))?;
            ensure!(ours.len() == n * HID, "{}: layer {l} {tap}: {} values captured, want {n} x {HID}; the prompt must fit one pass", c.name, ours.len());
            let ours: Vec<f32> = ours.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
            let read = |d: &Path| recorded(d, &format!("l{l:02}"), tap, HID, n)?.with_context(|| format!("{}: no recorded layer {l} {tap}", d.display()));
            let theirs = read(dir)?;
            let second = again.map(|a| read(&a.join(&c.name))).transpose()?;
            for (place, at) in places(&c.pictures, n) {
                let e = row_errors(&ours, &theirs, &at, HID);
                ensure!(e.iter().all(|x| x.is_finite()), "{}: layer {l} {tap} {place} is not finite", c.name);
                let mut say = format!("LAYER {} {l} {tap} {place} {}: {:.5} {:.5} {:.5}", c.name, at.len(), e[0], e[1], e[2]);
                if let Some(s) = &second {
                    let e = row_errors(s, &theirs, &at, HID);
                    say += &format!(" again {:.5} {:.5} {:.5}", e[0], e[1], e[2]);
                }
                println!("{say}");
                lines += 1;
            }
        }
    }
    Ok(lines)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opt = |flag: &str| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned();
    let dgxw: PathBuf = opt("--dgxw").context("--dgxw FILE")?.into();
    let dir: PathBuf = opt("--ref").context("--ref DIR")?.into();
    let (only, controls) = (opt("--only"), !args.iter().any(|a| a == "--skip-controls"));
    let by_keys = args.iter().any(|a| a == "--keys");
    let (by_layers, again) = (args.iter().any(|a| a == "--layers"), opt("--again").map(PathBuf::from));
    ensure!(!(by_keys && by_layers), "--keys or --layers, not both");
    let mut cases = Vec::new();
    let mut names: Vec<PathBuf> = std::fs::read_dir(&dir)?.map(|e| e.map(|e| e.path())).collect::<std::io::Result<_>>()?;
    names.sort();
    // A prompt that the reference refused has no answer.
    names.retain(|d| only.as_deref().is_none_or(|o| d.ends_with(o)) && d.join("answer.json").exists());
    for d in &names {
        cases.push(read_case(d).with_context(|| d.display().to_string())?);
    }
    ensure!(!cases.is_empty(), "no prompt in {}", dir.display());
    let longest = cases.iter().map(|c| c.prompt.len() + c.tokens.len()).max().unwrap();
    let mut eng = load::engine_from_dgxw(&dgxw, Options { max_ctx: (longest + 64).next_multiple_of(64).max(4096), vision: true, kv_fp8: !by_keys && Options::default().kv_fp8, ..Options::default() })?;
    let (mut key_lines, mut layer_lines) = (0, 0);
    let mut sums: BTreeMap<&str, Score> = BTreeMap::new();
    let mut places = [const { Vec::new() }; 4];
    for (c, d) in cases.iter().zip(&names) {
        if c.pictures.is_empty() && by_layers {
            layer_lines += check_layers(&mut eng, d, again.as_deref(), c, None)?;
            continue;
        }
        if c.pictures.is_empty() && by_keys {
            key_lines += check_keys(&mut eng, d, c, None)?;
            continue;
        }
        if c.pictures.is_empty() {
            let (s, _) = run(&mut eng, c, None)?;
            println!("{:16} {:6} tokens, text only: {}", c.name, c.prompt.len(), s.show());
            sums.entry("text").or_default().add(s);
            continue;
        }
        eng.write_media_rows(0, &c.rows)?;
        let mut row0 = 0;
        let rows: Vec<MediaRows> = c
            .pictures
            .iter()
            .map(|p| {
                let r = MediaRows { start: p.start, n: p.h * p.w, row0 };
                row0 += r.n;
                r
            })
            .collect();
        let plan = RopePlan::new(&c.pictures).map_err(anyhow::Error::msg)?;
        if by_layers {
            layer_lines += check_layers(&mut eng, d, again.as_deref(), c, Some(LaneMedia { plan, rows }))?;
            continue;
        }
        if by_keys {
            key_lines += check_keys(&mut eng, d, c, Some((&plan, &rows)))?;
            continue;
        }
        let (real, lr) = run(&mut eng, c, Some(LaneMedia { plan: plan.clone(), rows: rows.clone() }))?;
        println!("{:16} {:6} tokens, {} of pictures: {}", c.name, c.prompt.len(), row0, real.show());
        sums.entry("pictures").or_default().add(real);
        if controls {
            for (k, (what, wrong)) in wrong_plans(&plan, &c.pictures).into_iter().enumerate() {
                let rows = if what == NO_ROWS { Vec::new() } else { rows.clone() };
                let (a, la) = run(&mut eng, c, Some(LaneMedia { plan: wrong, rows }))?;
                let p = place(&c.top, &lr, &la);
                println!("{:16}        control, {what}: {}, place {:.3}", "", a.show(), p.num / p.den);
                sums.entry(what).or_default().add(a);
                places[k].push(p);
            }
        }
    }
    for (k, s) in &sums {
        println!("ALL {k}: {}", s.show());
    }
    let tokens: usize = cases.iter().filter(|c| !c.pictures.is_empty()).map(|c| c.tokens.len()).sum();
    for ((what, _), v) in wrong_plans(&RopePlan::default(), &[]).iter().zip(&places).filter(|(_, v)| v.len() > 1) {
        let (p, e) = place_of(v);
        let (den, squares) = v.iter().fold((0.0, 0.0), |a, x| (a.0 + x.den, a.1 + x.squares));
        println!("PLACE from {what}: {p:.4} +- {e:.4} over {} prompts, {tokens} tokens, carried by {:.0}", v.len(), den * den / squares);
    }
    ensure!(!by_keys || key_lines > 0, "--keys: no prompt in {} has recorded keys", dir.display());
    let more = match (by_keys, by_layers) {
        (true, _) => format!(", {key_lines} lines of keys"),
        (_, true) => format!(", {layer_lines} lines of layers"),
        _ => String::new(),
    };
    println!("media_check: {} prompts done{more}", cases.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small generator (splitmix64) for spreads with a mean of about 0.
    fn noise(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }

    #[test]
    fn moved_slots_are_those_with_another_position() {
        // Two text tokens, a picture of 2 x 3 at slots 2..8, three text tokens.
        let pictures = [Picture { start: 2, h: 2, w: 3 }];
        let real = RopePlan::new(&pictures).unwrap();
        let got: Vec<Vec<usize>> = wrong_plans(&real, &pictures).iter().map(|(_, p)| moved(&real, p, 11)).collect();
        // Text positions: only the picture's first token keeps its place. Exchanged: the tokens on the diagonal stay. By count: only the text after it moves.
        assert_eq!(got, [vec![3, 4, 5, 6, 7, 8, 9, 10], vec![3, 4, 5, 7], vec![8, 9, 10], vec![]]);
        assert_eq!(rows_of(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[0, 2], 2), [0.0, 1.0, 4.0, 5.0]);
    }

    #[test]
    fn each_slot_has_one_place_and_a_wrong_row_shows_in_its_place_only() {
        // Two text tokens, a picture of 2 x 3 at slots 2..8, 40 text tokens, a picture of 1 x 2 at slots 48..50, one text token.
        let pictures = [Picture { start: 2, h: 2, w: 3 }, Picture { start: 48, h: 1, w: 2 }];
        let got = places(&pictures, 51);
        let range = |a: usize, b: usize| (a..b).collect::<Vec<_>>();
        let want = [("before", range(0, 2)), ("picture", [range(2, 8), range(48, 50)].concat()), ("after32", [range(8, 40), vec![50]].concat()), ("later", range(40, 48))];
        assert_eq!(got, want);
        assert_eq!(places(&[], 3), [("text", range(0, 3))]);
        let theirs = vec![1f32; 51 * 2];
        let mut ours = theirs.clone();
        ours[45 * 2] = 3.0;
        for (place, at) in &got {
            let e = row_errors(&ours, &theirs, at, 2);
            assert_eq!((e[0], e[2] > 0.0), (0.0, *place == "later"), "{place}");
        }
        assert!((row_errors(&ours, &theirs, &[45], 2)[0] - 2f64.sqrt()).abs() < 1e-6);
    }

    /// One text token, a picture of 2 x 3, one text token: what each control changes, and nothing else.
    #[test]
    fn each_control_is_wrong_in_one_way() {
        let pics = [Picture { start: 1, h: 2, w: 3 }];
        let mut plan = RopePlan::new(&pics).unwrap();
        plan.rows.push([4; 3]);
        assert_eq!((plan.rows[4], plan.delta), ([1, 2, 1], 3));
        let w = wrong_plans(&plan, &pics);
        assert_eq!(w[0].1.rows, (0..8).map(|i| [i; 3]).collect::<Vec<_>>());
        assert_eq!((w[1].1.rows[3], w[1].1.rows[4], w[1].1.rows[7], w[1].1.delta), ([1, 3, 1], [1, 1, 2], [4; 3], 3));
        assert_eq!((w[2].1.rows[..7].to_vec(), w[2].1.rows[7], w[2].1.delta), (plan.rows[..7].to_vec(), [7; 3], 0));
        assert_eq!(w[3].1, plan);
    }

    /// The place finds what the reference does, also when the engines' own spread is several times the control's change.
    #[test]
    fn the_place_is_one_for_the_real_run_and_zero_for_the_control() {
        let mut seed = 7;
        for truth in [1.0, 0.0, 0.5] {
            let mut v = Vec::new();
            for _ in 0..24 {
                let (mut top, mut real, mut control) = (Vec::new(), Vec::new(), Vec::new());
                for _ in 0..64 {
                    let base: Vec<f64> = (0..20).map(|i| -0.4 * i as f64 - 1.2 + noise(&mut seed)).collect();
                    let change: Vec<f64> = (0..20).map(|_| 0.3 * noise(&mut seed)).collect();
                    // The reference: `truth` of the way, plus a spread three times as large, plus an offset for all tokens.
                    top.push((0..20).map(|i| (i as u32, base[i] + truth * change[i] + 0.9 * noise(&mut seed) + 0.2)).collect::<Vec<_>>());
                    real.push((0..20).map(|i| base[i] + change[i]).collect::<Vec<_>>());
                    control.push(base);
                }
                v.push(place(&top, &real, &control));
            }
            let (p, e) = place_of(&v);
            assert!((p - truth).abs() < 4.0 * e && e < 0.1, "truth {truth}: place {p:.3} +- {e:.3}");
        }
    }
}
