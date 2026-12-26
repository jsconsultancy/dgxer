//! Shapes, launch grids and host tables of the vision tower's kernels
//! (`kernels/vision.cu`, symbols `vit_*` in [`crate::names`]).

/// Width of the tower; the same in every supported checkpoint.
pub const HIDDEN: usize = 1152;
pub const HEADS: usize = 16;
pub const HEAD_DIM: usize = 72;
/// A row of qkv: q, k and v, each `HEADS x HEAD_DIM`.
pub const QKV: usize = 3 * HIDDEN;
pub const MLP: usize = 4304;
/// Values of one input patch.
pub const PATCH_IN: usize = 1536;
/// The position table is a `POS_GRID x POS_GRID` grid.
pub const POS_GRID: usize = 48;
/// Rope frequencies per axis: the row turns 18 pairs of a head, the column the other 18.
pub const ROPE_FREQS: usize = HEAD_DIM / 4;
/// Longest side of an image in patches: the rows of the rope table.
pub const MAX_GRID: usize = dgx_shapes::VISION_MAX_GRID;

/// Threads per block: `vit_pos`, `vit_norm`, `vit_rope`, `vit_gemm`.
pub const THREADS: u32 = 256;
pub const ATTEND_THREADS: u32 = 128;
/// Output tile of one `vit_gemm` CTA.
pub const GEMM_TILE: (usize, usize) = (128, 64);
/// Query rows of one `vit_attend` CTA.
pub const ATTEND_ROWS: usize = 64;

/// The `mode` argument of `vit_gemm`: what happens to `h = bf16(x w^T + bias)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Epilogue {
    Plain = 0,
    /// `bf16(res + h)`.
    Add = 1,
    GeluTanh = 2,
    Gelu = 3,
}

/// How the position-table kernel adds the four weighted table rows. Both ways stay built until a comparison with the
/// reference picks one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PosSum {
    /// `vit_pos`: in FP32, and the sum is rounded to BF16.
    Once,
    /// `vit_pos_steps`: each partial sum is rounded to BF16.
    #[default]
    EachStep,
}

impl PosSum {
    pub fn kernel(self) -> &'static std::ffi::CStr {
        match self {
            Self::Once => crate::names::VIT_POS,
            Self::EachStep => crate::names::VIT_POS_STEPS,
        }
    }
}

/// Grid of the elementwise kernels (`vit_pos`, `vit_rope`) over `n` elements.
pub fn elem_grid(n: usize) -> u32 {
    n.div_ceil(THREADS as usize).clamp(1, 2048) as u32
}

/// `vit_norm` grid: one warp per row.
pub fn norm_grid(rows: usize) -> u32 {
    rows.div_ceil(8) as u32
}

/// `vit_gemm` grid for an `m x n` output.
pub fn gemm_grid(m: usize, n: usize) -> (u32, u32) {
    (m.div_ceil(GEMM_TILE.0) as u32, n.div_ceil(GEMM_TILE.1) as u32)
}

/// `vit_attend` grid for `rows` query rows.
pub fn attend_grid(rows: usize) -> (u32, u32) {
    (rows.div_ceil(ATTEND_ROWS) as u32, HEADS as u32)
}

/// f32 to BF16 bits, rounding to nearest even (finite input).
fn bf16(x: f32) -> u16 {
    let u = x.to_bits();
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}

/// The `table` argument of `vit_rope` with `max_pos` = [`MAX_GRID`]: `cos [MAX_GRID][18]`, then `sin [MAX_GRID][18]`,
/// frequency f being `10000^(-2 f / 36)` (the rotary part is half of a head). Angles and functions are FP32; the table
/// is rounded to BF16, the dtype the reference keeps it in.
pub fn rope_table() -> Vec<u16> {
    let inv: [f32; ROPE_FREQS] = std::array::from_fn(|f| 1.0 / 10000f32.powf((2 * f) as f32 / (2 * ROPE_FREQS) as f32));
    let mut out = vec![0u16; 2 * MAX_GRID * ROPE_FREQS];
    let (cos, sin) = out.split_at_mut(MAX_GRID * ROPE_FREQS);
    for p in 0..MAX_GRID {
        for f in 0..ROPE_FREQS {
            let angle = p as f32 * inv[f];
            cos[p * ROPE_FREQS + f] = bf16(angle.cos());
            sin[p * ROPE_FREQS + f] = bf16(angle.sin());
        }
    }
    out
}

/// Position-table step per patch for a side of `n` patches.
pub fn pos_scale(n: usize) -> f32 {
    if n > 1 { ((POS_GRID - 1) as f64 / (n - 1) as f64) as f32 } else { 0.0 }
}

/// The four position-table rows `vit_pos` mixes for the patch at (`row`, `col`), and their FP32 weights before the
/// rounding to BF16.
pub fn pos_corners(row: usize, col: usize, h_scale: f32, w_scale: f32) -> ([usize; 4], [f32; 4]) {
    let (y, x) = (row as f32 * h_scale, col as f32 * w_scale);
    let (y0, x0) = (y.floor() as usize, x.floor() as usize);
    let (y1, x1) = ((y0 + 1).min(POS_GRID - 1), (x0 + 1).min(POS_GRID - 1));
    let (dy, dx) = (y - y0 as f32, x - x0 as f32);
    let w11 = dy * dx;
    let (w10, w01) = (dy - w11, dx - w11);
    let w00 = 1.0 - dy - w01;
    let at = [y0 * POS_GRID + x0, y0 * POS_GRID + x1, y1 * POS_GRID + x0, y1 * POS_GRID + x1];
    (at, [w00, w01, w10, w11])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    #[test]
    fn rope_table_values() {
        let t = rope_table();
        assert_eq!(t.len(), 2 * MAX_GRID * ROPE_FREQS);
        let sin = MAX_GRID * ROPE_FREQS;
        // Position 0: cos 1, sin 0 at every frequency.
        assert!((0..ROPE_FREQS).all(|f| t[f] == 0x3F80 && t[sin + f] == 0));
        // Position 1, frequency 0 (inv_freq 1): cos(1) = 0.5403, sin(1) = 0.8415.
        assert!((value(t[ROPE_FREQS]) - 0.5403023).abs() <= 1.0 / 512.0);
        assert!((value(t[sin + ROPE_FREQS]) - 0.84147096).abs() <= 1.0 / 256.0);
        // Position 100, frequency 9 (inv_freq 10000^-0.5 = 0.01): the angle is 1 again.
        assert!((value(t[100 * ROPE_FREQS + 9]) - 0.5403023).abs() <= 1.0 / 256.0);
        assert!((value(t[sin + 100 * ROPE_FREQS + 9]) - 0.84147096).abs() <= 1.0 / 128.0);
    }

    #[test]
    fn position_weights() {
        // A 48 x 48 image sits on the table's own points.
        assert_eq!(pos_scale(48), 1.0);
        assert_eq!(pos_corners(3, 5, 1.0, 1.0), ([149, 150, 197, 198], [1.0, 0.0, 0.0, 0.0]));
        // h = 1: no vertical step.
        assert_eq!(pos_scale(1), 0.0);
        // A side of 3 patches steps by 23.5: row 1 is halfway between table rows 23 and 24.
        assert_eq!(pos_scale(3), 23.5);
        let (at, w) = pos_corners(1, 1, 23.5, 23.5);
        assert_eq!(at, [23 * 48 + 23, 23 * 48 + 24, 24 * 48 + 23, 24 * 48 + 24]);
        assert_eq!(w, [0.25; 4]);
        // The last patch lands on the last table point; the far corners are clamped to it.
        let (at, w) = pos_corners(2, 2, 23.5, 23.5);
        assert_eq!((at, w), ([2303; 4], [1.0, 0.0, 0.0, 0.0]));
    }
}
