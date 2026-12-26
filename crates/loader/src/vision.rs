//! The vision tower's weights (`model.visual.*`), read from the checkpoint at
//! start and expanded once, on the CPU, to BF16. The packed weight file does
//! not hold them.
//!
//! Two checkpoint formats:
//! - BF16: every tensor as it is (333 tensors).
//! - FP4-Local (499 tensors): attention `qkv` and `proj` are MXFP8 (E4M3 with a
//!   U8 `weight_scale` per row per 32 inputs, the power of two 2^(e - 127));
//!   the MLP and merger linears are NVFP4 (two E2M1 codes a byte, low nibble
//!   first; an E4M3 `weight_scale` per row per 16 inputs; one F32
//!   `weight_scale_2`). Everything else is BF16.
//!
//! The format is read per tensor from its dtype.

use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use dgx_model::index::{INDEX_FILE, read_weight_map};
use dgx_model::{CheckpointIndex, TensorEntry, config::VisionConfig};
use dgx_ple::{e2m1_to_f32, fp8_e4m3fn_to_f32};

use crate::{Error, Result};

pub const DEPTH: usize = 27;
pub const HIDDEN: usize = 1152;
pub const HEADS: usize = 16;
pub const MLP: usize = 4304;
/// Values of one input patch: 3 channels x 2 frames x 16 x 16 pixels, in that order.
pub const PATCH_IN: usize = 1536;
/// Rows of the position table: a 48 x 48 grid.
pub const POSITIONS: usize = 48 * 48;
/// Inputs of the merger's MLP: the four patches of a 2 x 2 block.
pub const MERGED: usize = 4 * HIDDEN;

const PREFIX: &str = "model.visual.";

/// One linear layer, `y = x w^T + bias`: `w` is `[outputs][inputs]` row-major, BF16 bit patterns.
pub struct Linear {
    pub inputs: usize,
    pub outputs: usize,
    pub w: Vec<u16>,
    pub bias: Vec<u16>,
}

/// One LayerNorm's gain and bias.
pub struct Norm {
    pub weight: Vec<u16>,
    pub bias: Vec<u16>,
}

pub struct Block {
    pub norm1: Norm,
    pub qkv: Linear,
    pub proj: Linear,
    pub norm2: Norm,
    pub fc1: Linear,
    pub fc2: Linear,
}

pub struct VisionWeights {
    /// The patch convolution as a linear layer over the flattened patch.
    pub patch_embed: Linear,
    /// `[POSITIONS][HIDDEN]`.
    pub pos_embed: Vec<u16>,
    pub blocks: Vec<Block>,
    /// The merger's LayerNorm, over HIDDEN.
    pub norm: Norm,
    pub fc1: Linear,
    pub fc2: Linear,
}

impl VisionWeights {
    /// Width of one output token.
    pub fn out_width(&self) -> usize {
        self.fc2.outputs
    }
}

/// f32 to BF16 bits, rounding to nearest even (subnormals included); a NaN stays a quiet NaN.
pub fn f32_to_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    if x.is_nan() {
        return ((u >> 16) | 0x40) as u16;
    }
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}

/// MXFP8 to BF16: `values[i] = e4m3(codes[i]) * 2^(scales[i / 32] - 127)`. The rows' length must be a multiple of 32,
/// so that flat indices find the scales.
///
/// The product is exact in FP32 up to FP32's range (above it: infinity). It is exact in BF16 except below BF16's
/// subnormal spacing, where it rounds to nearest even.
pub fn expand_mxfp8(codes: &[u8], scales: &[u8]) -> Vec<u16> {
    assert_eq!(codes.len(), scales.len() * 32);
    let e4m3: [f64; 256] = std::array::from_fn(|c| fp8_e4m3fn_to_f32(c as u8) as f64);
    let mut out = Vec::with_capacity(codes.len());
    for (group, &s) in codes.chunks_exact(32).zip(scales) {
        let scale = 2f64.powi(s as i32 - 127);
        out.extend(group.iter().map(|&c| f32_to_bf16((e4m3[c as usize] * scale) as f32)));
    }
    out
}

/// NVFP4 to BF16: `values[i] = e2m1(nibble i) * (e4m3(scales[i / 16]) * scale2)`, low nibble first. The rows' length
/// must be a multiple of 16.
///
/// Both products are FP32, as for the PLE's NVFP4 rows (`dgx_ple`), and the result is rounded to BF16 once, to nearest
/// even: the product of a 4-bit, an E4M3 and an FP32 value is in general not a BF16 value.
pub fn expand_nvfp4(codes: &[u8], scales: &[u8], scale2: f32) -> Vec<u16> {
    assert_eq!(codes.len(), scales.len() * 8);
    let e4m3: [f32; 256] = std::array::from_fn(|c| fp8_e4m3fn_to_f32(c as u8));
    let e2m1: [f32; 16] = std::array::from_fn(|c| e2m1_to_f32(c as u8));
    let mut out = Vec::with_capacity(codes.len() * 2);
    for (group, &s) in codes.chunks_exact(8).zip(scales) {
        let scale = e4m3[s as usize] * scale2;
        let lut: [u16; 16] = std::array::from_fn(|c| f32_to_bf16(e2m1[c] * scale));
        for &b in group {
            out.push(lut[(b & 15) as usize]);
            out.push(lut[(b >> 4) as usize]);
        }
    }
    out
}

fn io_error(path: &Path, what: impl Into<String>) -> Error {
    Error::Io(path.display().to_string(), io::Error::new(io::ErrorKind::InvalidData, what.into()))
}

/// The index file of the checkpoint in `dir`, if it has one: beside the config, or in `tensors/`.
fn index_file(dir: &Path) -> Option<PathBuf> {
    [dir.join(INDEX_FILE), dir.join("tensors").join(INDEX_FILE)].into_iter().find(|p| p.is_file())
}

/// The shard files that hold the tower's tensors, as the index file of `dir` lists them, or None without an index
/// file. A listed shard that is not there is an error that names the file.
pub fn shard_files(dir: &Path) -> Result<Option<Vec<PathBuf>>> {
    let Some(index) = index_file(dir) else { return Ok(None) };
    let base = index.parent().unwrap_or(dir).to_path_buf();
    let mut names: Vec<(String, String)> = read_weight_map(&index)?.into_iter().filter(|(n, _)| n.starts_with(PREFIX)).collect();
    names.sort();
    if names.is_empty() {
        return Err(io_error(&index, format!("it lists no {PREFIX}* tensor: this checkpoint has no vision tower")));
    }
    // Shard file -> the first tensor, by name, that it holds.
    let mut shards: BTreeMap<PathBuf, String> = BTreeMap::new();
    for (name, file) in names {
        shards.entry(base.join(file)).or_insert(name);
    }
    if let Some((path, name)) = shards.iter().find(|(p, _)| !p.is_file()) {
        let what = format!("its shard file {} (listed in {}) is missing", path.display(), index.display());
        return Err(Error::Tensor(name.clone(), what));
    }
    Ok(Some(shards.into_keys().collect()))
}

/// The index of the tower's shards (without an index file: of every shard in `dir`, or in `dir/tensors`).
pub fn open_index(dir: &Path) -> Result<CheckpointIndex> {
    if let Some(shards) = shard_files(dir)? {
        return Ok(CheckpointIndex::open_shards(dir, shards)?);
    }
    let idx = CheckpointIndex::open(dir)?;
    let sub = dir.join("tensors");
    if idx.shards.is_empty() && sub.is_dir() {
        return Ok(CheckpointIndex::open(&sub)?);
    }
    Ok(idx)
}

struct Reader {
    index: CheckpointIndex,
    files: Vec<File>,
    used: HashSet<String>,
    /// Check names, shapes and dtypes and read no tensor data: every tensor comes back empty.
    headers_only: bool,
}

impl Reader {
    fn entry(&self, name: &str) -> Result<&TensorEntry> {
        self.index.get(name).ok_or_else(|| Error::Tensor(name.into(), "missing".into()))
    }

    fn dtype(&self, name: &str) -> Result<String> {
        Ok(format!("{:?}", self.entry(name)?.dtype))
    }

    /// The bytes of tensor `name`, which must have dtype `dtype` and shape `shape`.
    fn bytes(&mut self, name: &str, dtype: &str, shape: &[usize]) -> Result<Vec<u8>> {
        let t = self.entry(name)?;
        if format!("{:?}", t.dtype) != dtype || t.shape != shape {
            return Err(Error::Tensor(name.into(), format!("expected {dtype} {shape:?}, found {:?} {:?}", t.dtype, t.shape)));
        }
        let mut buf = vec![0u8; if self.headers_only { 0 } else { t.bytes as usize }];
        let path = self.index.shard_path(t);
        self.files[t.shard].read_exact_at(&mut buf, t.offset).map_err(|e| Error::Io(path.display().to_string(), e))?;
        self.used.insert(name.into());
        Ok(buf)
    }

    fn bf16(&mut self, name: &str, shape: &[usize]) -> Result<Vec<u16>> {
        Ok(self.bytes(name, "BF16", shape)?.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    }

    /// The weight `{prefix}.weight` as `[outputs][inputs]` BF16, from any of the three formats.
    fn weight(&mut self, prefix: &str, outputs: usize, inputs: usize) -> Result<Vec<u16>> {
        let name = format!("{prefix}.weight");
        let scale = format!("{prefix}.weight_scale");
        match self.dtype(&name)?.as_str() {
            "BF16" => self.bf16(&name, &[outputs, inputs]),
            "F8_E4M3" => {
                let codes = self.bytes(&name, "F8_E4M3", &[outputs, inputs])?;
                let scales = self.bytes(&scale, "U8", &[outputs, inputs / 32])?;
                Ok(expand_mxfp8(&codes, &scales))
            }
            "U8" => {
                let codes = self.bytes(&name, "U8", &[outputs, inputs / 2])?;
                let scales = self.bytes(&scale, "F8_E4M3", &[outputs, inputs / 16])?;
                let name2 = format!("{prefix}.weight_scale_2");
                let t = self.entry(&name2)?;
                let shape: &[usize] = if t.shape.is_empty() { &[] } else { &[1] };
                let s2 = self.bytes(&name2, "F32", shape)?;
                let scale2 = s2.first_chunk().map_or(0.0, |b| f32::from_le_bytes(*b));
                if !scale2.is_finite() {
                    return Err(Error::Tensor(name2, format!("not a finite scale: {scale2}")));
                }
                Ok(expand_nvfp4(&codes, &scales, scale2))
            }
            d => Err(Error::Tensor(name, format!("unexpected dtype {d}: expected BF16, F8_E4M3 or NVFP4 (U8)"))),
        }
    }

    fn linear(&mut self, prefix: &str, outputs: usize, inputs: usize) -> Result<Linear> {
        let w = self.weight(prefix, outputs, inputs)?;
        let bias = self.bf16(&format!("{prefix}.bias"), &[outputs])?;
        Ok(Linear { inputs, outputs, w, bias })
    }

    fn norm(&mut self, prefix: &str) -> Result<Norm> {
        let weight = self.bf16(&format!("{prefix}.weight"), &[HIDDEN])?;
        let bias = self.bf16(&format!("{prefix}.bias"), &[HIDDEN])?;
        Ok(Norm { weight, bias })
    }
}

/// Refuses a `vision_config` that the tower's kernels are not built for.
fn check_config(path: &Path, c: &VisionConfig) -> Result<()> {
    if !c.deepstack_visual_indexes.is_empty() {
        let v = &c.deepstack_visual_indexes;
        return Err(io_error(path, format!("vision_config.deepstack_visual_indexes is {v:?}: deepstack is not supported")));
    }
    for (name, got, want) in [
        ("depth", c.depth, DEPTH),
        ("hidden_size", c.hidden_size, HIDDEN),
        ("num_heads", c.num_heads, HEADS),
        ("intermediate_size", c.intermediate_size, MLP),
        ("patch_size", c.patch_size, 16),
        ("temporal_patch_size", c.temporal_patch_size, 2),
        ("spatial_merge_size", c.spatial_merge_size, 2),
    ] {
        if got != want {
            return Err(io_error(path, format!("vision_config.{name} is {got}; the tower is built for {want}")));
        }
    }
    Ok(())
}

/// What the headers of a checkpoint say about its tower.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionPlan {
    /// Tensors of the tower, the scales included.
    pub tensors: usize,
    /// Width of one output token.
    pub out_width: usize,
}

/// Every check of [`load`] that needs no tensor data: the config, and each tensor's name, shape and dtype.
pub fn plan(dir: &Path) -> Result<VisionPlan> {
    let (w, tensors) = read(dir, true)?;
    Ok(VisionPlan { tensors, out_width: w.out_width() })
}

/// Reads and expands the tower of the checkpoint in `dir`.
pub fn load(dir: &Path) -> Result<VisionWeights> {
    Ok(read(dir, false)?.0)
}

/// The tower and the number of its tensors; with `headers_only` every value vector is empty.
fn read(dir: &Path, headers_only: bool) -> Result<(VisionWeights, usize)> {
    let config_path = dir.join("config.json");
    let config = VisionConfig::from_config_file(&config_path).map_err(|e| io_error(&config_path, e.to_string()))?;
    check_config(&config_path, &config)?;
    let index = open_index(dir)?;
    let files = index
        .shards
        .iter()
        .map(|s| File::open(&s.path).map_err(|e| Error::Io(s.path.display().to_string(), e)))
        .collect::<Result<Vec<_>>>()?;
    let mut r = Reader { index, files, used: HashSet::new(), headers_only };

    // [HIDDEN][3][2][16][16]: flattened, the linear layer over a patch.
    let patch = "model.visual.patch_embed.proj";
    let patch_embed = Linear {
        inputs: PATCH_IN,
        outputs: HIDDEN,
        w: r.bf16(&format!("{patch}.weight"), &[HIDDEN, 3, 2, 16, 16])?,
        bias: r.bf16(&format!("{patch}.bias"), &[HIDDEN])?,
    };
    let pos_embed = r.bf16("model.visual.pos_embed.weight", &[POSITIONS, HIDDEN])?;
    let mut blocks = Vec::with_capacity(DEPTH);
    for i in 0..DEPTH {
        let p = format!("{PREFIX}blocks.{i}");
        blocks.push(Block {
            norm1: r.norm(&format!("{p}.norm1"))?,
            qkv: r.linear(&format!("{p}.attn.qkv"), 3 * HIDDEN, HIDDEN)?,
            proj: r.linear(&format!("{p}.attn.proj"), HIDDEN, HIDDEN)?,
            norm2: r.norm(&format!("{p}.norm2"))?,
            fc1: r.linear(&format!("{p}.mlp.linear_fc1"), MLP, HIDDEN)?,
            fc2: r.linear(&format!("{p}.mlp.linear_fc2"), HIDDEN, MLP)?,
        });
    }
    let norm = r.norm("model.visual.merger.norm")?;
    let fc1 = r.linear("model.visual.merger.linear_fc1", MERGED, MERGED)?;
    // The output width is the model's text width: read from the tensor, and it must agree with the config.
    let last = "model.visual.merger.linear_fc2";
    let shape = &r.entry(&format!("{last}.weight"))?.shape;
    let width = shape.first().copied().unwrap_or(0);
    if width != config.out_hidden_size {
        let what = format!("shape {shape:?}, but vision_config.out_hidden_size is {}", config.out_hidden_size);
        return Err(Error::Tensor(format!("{last}.weight"), what));
    }
    let fc2 = r.linear(last, width, MERGED)?;

    let extra = r.index.tensors.iter().filter(|t| t.name.starts_with(PREFIX) && !r.used.contains(&t.name)).map(|t| &t.name).min();
    if let Some(name) = extra {
        return Err(Error::Tensor(name.clone(), "not a tensor of this tower".into()));
    }
    Ok((VisionWeights { patch_embed, pos_embed, blocks, norm, fc1, fc2 }, r.used.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One MXFP8 group of 32: `code` at index 0, zeros after it, scale byte `s`; the first value.
    fn mx(code: u8, s: u8) -> u16 {
        let mut codes = [0u8; 32];
        codes[0] = code;
        expand_mxfp8(&codes, &[s])[0]
    }

    #[test]
    fn mxfp8_values() {
        assert_eq!(mx(0x38, 127), 0x3F80); // 1.0
        assert_eq!(mx(0xB8, 128), 0xC000); // -1.0 * 2
        assert_eq!(mx(0x80, 127), 0x8000); // -0.0 keeps its sign
        assert_eq!(mx(0x00, 255), 0x0000); // zero at the largest scale
        assert_eq!(mx(0x30, 255), 0x7F00); // 0.5 * 2^128 = 2^127
        assert_eq!(mx(0x38, 255), 0x7F80); // 2^128 is above the range
        // E4M3 subnormals: 0x01 = 2^-9, 0x07 = 7 * 2^-9.
        assert_eq!(mx(0x01, 127), 0x3B00); // 2^-9
        assert_eq!(mx(0x07, 127), 0x3C60); // 1.75 * 2^-7
        // BF16 subnormals: the spacing is 2^-133. 2^-6 * 2^-127 = 2^-133.
        assert_eq!(mx(0x08, 0), 0x0001);
        assert_eq!(mx(0x0C, 0), 0x0002); // 1.5 spacings: tie, to even
        assert_eq!(mx(0x04, 0), 0x0000); // 0.5 spacings: tie, to even
        assert_eq!(mx(0x07, 0), 0x0001); // 0.875 spacings
        assert_eq!(mx(0x81, 0), 0x8000); // 0.125 spacings, negative
    }

    #[test]
    fn mxfp8_scales_change_every_32_values() {
        let out = expand_mxfp8(&[0x38; 64], &[127, 129]);
        assert!(out[..32].iter().all(|&v| v == 0x3F80));
        assert!(out[32..].iter().all(|&v| v == 0x4080)); // 4.0
    }

    /// One NVFP4 group: `bytes` then zeros, E4M3 scale 1.0.
    fn nv(bytes: &[u8], scale2: f32) -> Vec<u16> {
        let mut codes = [0u8; 8];
        codes[..bytes.len()].copy_from_slice(bytes);
        expand_nvfp4(&codes, &[0x38], scale2)
    }

    #[test]
    fn nvfp4_values() {
        // Low nibble first: 0x21 is 0.5 then 1.0; 0x8F is -6.0 then -0.0.
        assert_eq!(nv(&[0x21, 0x8F], 0.25)[..4], [0x3E00, 0x3E80, 0xBFC0, 0x8000]);
        assert_eq!(nv(&[0x07], 1.0)[0], 0x40C0); // the largest code, 6.0
        // 3 * (1 + 2^-8) = 3.01171875 is 0.75 spacings above 3.0: rounds up.
        let s = f32::from_bits(0x3F80_8000);
        assert_eq!(nv(&[0x25], s)[0], 0x4041);
        // 1 + 2^-8 is halfway between 1 and 1 + 2^-7: to even.
        assert_eq!(nv(&[0x25], s)[1], 0x3F80);
        // Subnormals: scale2 = 2^-133, BF16's spacing.
        let tiny = f32::from_bits(0x0001_0000);
        assert_eq!(nv(&[0x31, 0x0B], tiny)[..3], [0x0000, 0x0002, 0x8002]); // 0.5, 1.5, -1.5 spacings: to even
    }

    #[test]
    fn nvfp4_takes_the_scale_of_each_group_of_16() {
        let out = expand_nvfp4(&[0x22; 16], &[0x38, 0x40], 1.0); // scales 1.0 and 2.0
        assert!(out[..16].iter().all(|&v| v == 0x3F80));
        assert!(out[16..].iter().all(|&v| v == 0x4000));
    }

    #[test]
    fn bf16_rounding_is_nearest_even() {
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F80_8000)), 0x3F80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F81_8000)), 0x3F82);
        assert_eq!(f32_to_bf16(f32::MAX), 0x7F80);
        assert_eq!(f32_to_bf16(-0.0), 0x8000);
    }

    #[test]
    fn a_missing_shard_is_named() {
        let dir = std::env::temp_dir().join(format!("dgx-vision-shards-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("tensors")).unwrap();
        let map = r#"{"weight_map":{"model.visual.pos_embed.weight":"tensors/absent-00001.safetensors"}}"#;
        std::fs::write(dir.join(INDEX_FILE), map).unwrap();
        let e = shard_files(&dir).unwrap_err().to_string();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(e.contains("absent-00001.safetensors") && e.contains("model.visual.pos_embed.weight"), "{e}");
    }
}
