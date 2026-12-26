//! The vision tower of each checkpoint that is in the Hugging Face cache. The plan test reads headers only: names,
//! shapes, dtypes and the tensor count. The load test reads every weight and checks the expanded values are finite.
//! Both read the cache only. A checkpoint that is not there is skipped with a note (`--nocapture` shows it); a test
//! that finds none fails.

use std::env;
use std::path::{Path, PathBuf};

use dgx_loader::vision::{DEPTH, HEADS, HIDDEN, Linear, MERGED, MLP, Norm, PATCH_IN, POSITIONS, VisionPlan, load, plan};
use dgx_model::index::{INDEX_FILE, read_weight_map};

/// (repository, snapshot, tensors of the tower, output width).
const CHECKPOINTS: [(&str, &str, usize, usize); 5] = [
    ("nvidia/Qwen4-35B-A3B-NVFP4", "00b1f612ea8c24739c2fc38d010d92ce54349e22", 333, 2048),
    ("nvidia/Qwen4-35B-NVFP4", "8e5a3e908c39c939720386f56dccabdcc4da79d1", 333, 2048),
    ("nvidia/Qwen4-35B-A3B-FP4-Local", "fffdb878884da620f04712f9f7c787ef8c5cd546", 499, 2048),
    ("nvidia/Qwen3.8-Flash-Next-NVFP4", "fc694b54fb0174e0913e6adf86691ef85a4ead47", 333, 2560),
    ("nvidia/Qwen3.8-Flash-Next-FP4-Local", "3c1a551a78413644741ed0057952b51e4d9df940", 499, 2560),
];

/// The hub cache, in Hugging Face's order: HF_HUB_CACHE, HF_HOME/hub, XDG_CACHE_HOME/huggingface/hub,
/// ~/.cache/huggingface/hub.
fn hub() -> Option<PathBuf> {
    let var = |k: &str| env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    var("HF_HUB_CACHE")
        .or_else(|| var("HF_HOME").map(|h| h.join("hub")))
        .or_else(|| var("XDG_CACHE_HOME").map(|c| c.join("huggingface/hub")))
        .or_else(|| var("HOME").map(|h| h.join(".cache/huggingface/hub")))
}

fn finite(name: &str, v: &[u16], len: usize) {
    assert_eq!(v.len(), len, "{name}: length");
    // BF16: infinity and NaN have every exponent bit set.
    let bad = v.iter().filter(|&&x| x & 0x7F80 == 0x7F80).count();
    assert_eq!(bad, 0, "{name}: values that are not finite");
}

fn linear(name: &str, l: &Linear, inputs: usize, outputs: usize) {
    assert_eq!((l.inputs, l.outputs), (inputs, outputs), "{name}: shape");
    finite(name, &l.w, inputs * outputs);
    finite(name, &l.bias, outputs);
}

fn norm(name: &str, n: &Norm) {
    finite(name, &n.weight, HIDDEN);
    finite(name, &n.bias, HIDDEN);
}

/// Runs `f` on each checkpoint that is in the cache, after checking the number of tower tensors its index lists.
/// One that is not there is passed over; none at all is a failure, since nothing was checked.
fn on_disk(mut f: impl FnMut(&str, &Path, usize, usize)) {
    let hub = hub().expect("no home directory to find the Hugging Face cache in");
    let mut checked = 0;
    for (repo, snapshot, tensors, width) in CHECKPOINTS {
        let dir = hub.join(format!("models--{}", repo.replace('/', "--"))).join("snapshots").join(snapshot);
        let index = [dir.join(INDEX_FILE), dir.join("tensors").join(INDEX_FILE)].into_iter().find(|p| p.is_file());
        let Some(index) = index else {
            eprintln!("skipped: {repo} {snapshot} is not in the cache");
            continue;
        };
        let map = read_weight_map(&index).unwrap();
        let count = map.keys().filter(|n| n.starts_with("model.visual.")).count();
        assert_eq!(count, tensors, "{repo}: tensors of the tower");
        f(repo, &dir, tensors, width);
        checked += 1;
    }
    assert!(checked > 0, "no checkpoint of {CHECKPOINTS:?} is in {}: nothing was checked", hub.display());
}

#[test]
fn the_towers_on_disk_have_the_planned_tensors() {
    on_disk(|repo, dir, tensors, width| {
        let got = plan(dir).unwrap_or_else(|e| panic!("{repo}: {e}"));
        assert_eq!(got, VisionPlan { tensors, out_width: width }, "{repo}");
        eprintln!("headers: {repo}, {tensors} tensors, width {width}");
    });
}

#[test]
#[ignore = "reads every weight of each tower, about 1 GB a checkpoint"]
fn the_towers_on_disk_load() {
    assert_eq!((HIDDEN % HEADS, MERGED), (0, 4 * HIDDEN));
    on_disk(|repo, dir, tensors, width| {
        let t = load(dir).unwrap_or_else(|e| panic!("{repo}: {e}"));
        linear("patch_embed", &t.patch_embed, PATCH_IN, HIDDEN);
        finite("pos_embed", &t.pos_embed, POSITIONS * HIDDEN);
        assert_eq!(t.blocks.len(), DEPTH);
        for b in &t.blocks {
            norm("norm1", &b.norm1);
            linear("qkv", &b.qkv, HIDDEN, 3 * HIDDEN);
            linear("proj", &b.proj, HIDDEN, HIDDEN);
            norm("norm2", &b.norm2);
            linear("linear_fc1", &b.fc1, HIDDEN, MLP);
            linear("linear_fc2", &b.fc2, MLP, HIDDEN);
        }
        norm("merger.norm", &t.norm);
        linear("merger.linear_fc1", &t.fc1, MERGED, MERGED);
        linear("merger.linear_fc2", &t.fc2, MERGED, width);
        assert_eq!(t.out_width(), width);
        eprintln!("loaded: {repo}, {tensors} tensors, width {width}");
    });
}
