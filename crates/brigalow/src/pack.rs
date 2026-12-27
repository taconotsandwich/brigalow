//! Stage 4: Minimum-area 2D convex-hull bounding-box alignment, 64-bit word-packed `BitImage`
//! chart rasterization, bilinear + padding dilation, 4x4 `block_align` / 90-degree / `brute_force`
//! atlas packing, 32-bit debug `image` synthesis, and output `Mesh` assembly.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use glam::Vec2;
use hashbrown::HashMap;
use rustc_hash::FxBuildHasher;

use crate::mesh::InternalMesh;
use crate::param::FlatParamChart;
use crate::types::{
    Chart, Mesh, PackOptions, Vertex, IMAGE_CHART_INDEX_MASK, IMAGE_HAS_CHART_INDEX_BIT,
    IMAGE_IS_BILINEAR_BIT, IMAGE_IS_PADDING_BIT,
};

/// Marsaglia `KISS` deterministic pseudo-random generator matching `xatlas::KISSRng`.
#[must_use]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct KissRng {
    x: u32,
    y: u32,
    z: u32,
    c: u32,
}

impl Default for KissRng {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl KissRng {
    /// Default `xatlas` seed state (`x = 123456789, y = 362436000, z = 521288629, c = 7654321`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            x: 123_456_789,
            y: 362_436_000,
            z: 521_288_629,
            c: 7_654_321,
        }
    }

    /// Advances state and returns the next deterministic `u32`.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        self.x = 69_069_u32.wrapping_mul(self.x).wrapping_add(12_345);
        self.y ^= self.y << 13;
        self.y ^= self.y >> 17;
        self.y ^= self.y << 5;
        let t = 698_769_069_u64
            .wrapping_mul(u64::from(self.z))
            .wrapping_add(u64::from(self.c));
        #[allow(clippy::cast_possible_truncation)]
        {
            self.c = (t >> 32) as u32;
            self.z = t as u32;
        }
        self.x.wrapping_add(self.y).wrapping_add(self.z)
    }
}

/// Aligns a coordinate upward to a 4-texel `BCn` block boundary (`(pos + 3) & !3`).
#[must_use]
#[inline]
pub const fn align_to_block4(pos: u32) -> u32 {
    pos.saturating_add(3) & !3_u32
}

/// Smallest power of two `>= x` (`1` for `x <= 1`).
#[must_use]
#[inline]
pub const fn next_power_of_two_u32(x: u32) -> u32 {
    if x <= 1 {
        return 1;
    }
    let mut v = x - 1;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    v.saturating_add(1)
}

/// 64-bit word-packed 2D occupancy bitmap (`xatlas::BitImage`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitImage {
    width: u32,
    height: u32,
    row_stride: u32,
    words: Vec<u64>,
}

impl BitImage {
    /// Allocates a zeroed `width x height` bitmap (`row_stride = (width + 63) >> 6`).
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        let row_stride = width.saturating_add(63) >> 6;
        let len = (row_stride as usize).saturating_mul(height as usize);
        Self {
            width,
            height,
            row_stride,
            words: vec![0_u64; len],
        }
    }

    /// Reuses the underlying word buffer for a zeroed `width x height` bitmap.
    #[inline]
    pub(crate) fn reset_zero(&mut self, width: u32, height: u32) {
        let row_stride = width.saturating_add(63).wrapping_shr(6);
        let len = (row_stride as usize).saturating_mul(height as usize);
        if self.words.len() < len {
            self.words.resize(len, 0_u64);
        }
        self.words[..len].fill(0_u64);
        self.width = width;
        self.height = height;
        self.row_stride = row_stride;
    }

    /// Bitmap width in texels.
    #[must_use]
    #[inline]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Bitmap height in texels.
    #[must_use]
    #[inline]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Stride in `u64` words per scanline.
    #[must_use]
    #[inline]
    pub const fn row_stride(&self) -> u32 {
        self.row_stride
    }

    /// Reads bit `(x, y)` (`false` if out of bounds).
    #[must_use]
    #[inline]
    pub fn get(&self, x: u32, y: u32) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }
        let idx = (y as usize) * (self.row_stride as usize) + ((x >> 6) as usize);
        let bit = x & 63;
        ((self.words[idx] >> bit) & 1) != 0
    }

    /// Sets bit `(x, y)` to `1` if within bounds.
    #[inline]
    pub fn set(&mut self, x: u32, y: u32) {
        if x < self.width && y < self.height {
            let idx = (y as usize) * (self.row_stride as usize) + ((x >> 6) as usize);
            let bit = x & 63;
            self.words[idx] |= 1_u64 << bit;
        }
    }

    /// Sets inclusive span `[x_start..=x_end]` on scanline `y` using 64-bit word masks.
    #[inline]
    pub(crate) fn set_span(&mut self, y: u32, x_start: u32, x_end: u32) {
        if y >= self.height || x_start > x_end || x_start >= self.width {
            return;
        }
        let xe = x_end.min(self.width - 1);
        let row_base = (y as usize) * (self.row_stride as usize);
        let w0 = (x_start >> 6) as usize;
        let w1 = (xe >> 6) as usize;
        let start_mask = u64::MAX << (x_start & 63);
        let end_mask = u64::MAX >> (63 - (xe & 63));
        if w0 == w1 {
            self.words[row_base + w0] |= start_mask & end_mask;
        } else {
            self.words[row_base + w0] |= start_mask;
            self.words[row_base + w0 + 1..row_base + w1].fill(u64::MAX);
            self.words[row_base + w1] |= end_mask;
        }
    }

    /// Expands capacity to at least `(new_w, new_h)` preserving existing set bits.
    pub fn resize_preserve(&mut self, new_w: u32, new_h: u32) {
        let target_w = self.width.max(new_w);
        let target_h = self.height.max(new_h);
        if target_w == self.width && target_h == self.height {
            return;
        }
        let new_stride = target_w.saturating_add(63) >> 6;
        let mut next_words = vec![0_u64; (new_stride as usize) * (target_h as usize)];
        let copy_words = self.row_stride as usize;
        for y in 0..(self.height as usize) {
            let src_off = y * copy_words;
            let dst_off = y * (new_stride as usize);
            next_words[dst_off..dst_off + copy_words]
                .copy_from_slice(&self.words[src_off..src_off + copy_words]);
        }
        self.width = target_w;
        self.height = target_h;
        self.row_stride = new_stride;
        self.words = next_words;
    }

    /// Tests whether a single 64-bit `mask` shifted to `(dst_x, dst_y)` collides with any set bit.
    ///
    /// Uses the Z3-verified `bit_off == 0` guard to prevent 64-bit shift UB/wrap.
    #[must_use]
    #[inline]
    pub fn can_blit_word(&self, dst_x: u32, dst_y: u32, mask: u64) -> bool {
        if mask == 0 {
            return true;
        }
        if dst_y >= self.height || dst_x >= self.width {
            return false;
        }
        let word_idx = (dst_y as usize) * (self.row_stride as usize) + ((dst_x >> 6) as usize);
        let bit_off = dst_x & 63;
        let new_w0 = mask << bit_off;
        if (self.words[word_idx] & new_w0) != 0 {
            return false;
        }
        let new_w1 = if bit_off == 0 {
            0_u64
        } else {
            mask >> (64 - bit_off)
        };
        if new_w1 != 0 {
            let next_col = ((dst_x >> 6) + 1) as usize;
            if next_col >= (self.row_stride as usize) {
                return false;
            }
            if (self.words[word_idx + 1] & new_w1) != 0 {
                return false;
            }
        }
        true
    }

    /// Blits a single 64-bit `mask` at `(dst_x, dst_y)`.
    #[inline]
    pub fn blit_word(&mut self, dst_x: u32, dst_y: u32, mask: u64) {
        if mask == 0 || dst_y >= self.height || dst_x >= self.width {
            return;
        }
        let word_idx = (dst_y as usize) * (self.row_stride as usize) + ((dst_x >> 6) as usize);
        let bit_off = dst_x & 63;
        self.words[word_idx] |= mask << bit_off;
        let new_w1 = if bit_off == 0 {
            0_u64
        } else {
            mask >> (64 - bit_off)
        };
        if new_w1 != 0 && (((dst_x >> 6) + 1) as usize) < (self.row_stride as usize) {
            self.words[word_idx + 1] |= new_w1;
        }
    }

    /// Tests whether `src` placed at `(ox, oy)` fits inside `self` with zero bit collisions.
    #[must_use]
    pub fn can_blit_image(&self, src: &Self, ox: u32, oy: u32) -> bool {
        if ox.saturating_add(src.width) > self.width || oy.saturating_add(src.height) > self.height
        {
            return false;
        }
        let src_stride = src.row_stride as usize;
        for sy in 0..(src.height as usize) {
            let row_base = sy * src_stride;
            for sw in 0..src_stride {
                let mask = src.words[row_base + sw];
                if mask != 0 {
                    #[allow(clippy::cast_possible_truncation)]
                    let wx = ox + (sw as u32) * 64;
                    #[allow(clippy::cast_possible_truncation)]
                    let wy = oy + (sy as u32);
                    if !self.can_blit_word(wx, wy, mask) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Blits `src` into `self` at `(ox, oy)`.
    pub fn blit_image(&mut self, src: &Self, ox: u32, oy: u32) {
        let src_stride = src.row_stride as usize;
        for sy in 0..(src.height as usize) {
            let row_base = sy * src_stride;
            for sw in 0..src_stride {
                let mask = src.words[row_base + sw];
                if mask != 0 {
                    #[allow(clippy::cast_possible_truncation)]
                    let wx = ox + (sw as u32) * 64;
                    #[allow(clippy::cast_possible_truncation)]
                    let wy = oy + (sy as u32);
                    self.blit_word(wx, wy, mask);
                }
            }
        }
    }

    /// Rotates a `W x H` bitmap 90 degrees clockwise into an `H x W` bitmap (`(x, y) -> (H - 1 - y, x)`).
    #[must_use]
    pub fn rotated_90(&self) -> Self {
        let mut out = Self::new(self.height, self.width);
        self.rotated_90_into(&mut out);
        out
    }

    /// Rotates `self` 90 degrees clockwise into reusable destination buffer `out`.
    pub(crate) fn rotated_90_into(&self, out: &mut Self) {
        out.reset_zero(self.height, self.width);
        let rs = self.row_stride as usize;
        for y in 0..self.height {
            let row_off = (y as usize) * rs;
            for sw in 0..rs {
                let mut word = self.words[row_off + sw];
                if word == 0 {
                    continue;
                }
                #[allow(clippy::cast_possible_truncation)]
                let x_base = (sw as u32) * 64;
                while word != 0 {
                    let tz = word.trailing_zeros();
                    let x = x_base + tz;
                    if x < self.width {
                        out.set(self.height - 1 - y, x);
                    }
                    word &= word - 1;
                }
            }
        }
    }

    /// Counts total set bits (`1`s) in the bitmap.
    #[must_use]
    pub fn count_ones(&self) -> u64 {
        let mut total = 0_u64;
        let mut i = 0_usize;
        while i < self.words.len() {
            total += u64::from(self.words[i].count_ones());
            i += 1;
        }
        total
    }
}

/// Compact representation of non-zero 64-bit words in a `BitImage` for fast collision testing.
#[cfg(any(kani, test))]
#[derive(Clone)]
pub(crate) struct SparseMask {
    width: u32,
    height: u32,
    /// `(sy, sw, word)` entries sorted with high-popcount words first to reject collisions quickly.
    test_words: Vec<(u32, u32, u64)>,
}

#[cfg(any(kani, test))]
impl SparseMask {
    pub(crate) fn from_bit_image(img: &BitImage) -> Self {
        let rs = img.row_stride as usize;
        let mut test_words = Vec::with_capacity(rs * (img.height as usize));
        for sy in 0..img.height {
            let row_off = (sy as usize) * rs;
            for sw in 0..rs {
                let word = img.words[row_off + sw];
                if word != 0 {
                    #[allow(clippy::cast_possible_truncation)]
                    test_words.push((sy, sw as u32, word));
                }
            }
        }
        // Check densest words first for faster rejection in `can_blit_sparse`.
        let mut i = 1_usize;
        while i < test_words.len() {
            let cur = test_words[i];
            let cur_pop = cur.2.count_ones();
            let mut j = i;
            while j > 0 && test_words[j - 1].2.count_ones() < cur_pop {
                test_words[j] = test_words[j - 1];
                j -= 1;
            }
            test_words[j] = cur;
            i += 1;
        }
        Self {
            width: img.width,
            height: img.height,
            test_words,
        }
    }

    #[inline]
    pub(crate) fn can_blit_onto(&self, sheet: &BitImage, ox: u32, oy: u32) -> bool {
        if ox.saturating_add(self.width) > sheet.width
            || oy.saturating_add(self.height) > sheet.height
        {
            return false;
        }
        let rs = sheet.row_stride as usize;
        let base_word_x = (ox >> 6) as usize;
        let bit_off = ox & 63;
        let words = sheet.words.as_slice();
        if bit_off == 0 {
            let mut i = 0_usize;
            while i < self.test_words.len() {
                let (sy, sw, mask) = self.test_words[i];
                let idx = (oy as usize + sy as usize) * rs + base_word_x + sw as usize;
                if let Some(&dst) = words.get(idx) {
                    if (dst & mask) != 0 {
                        return false;
                    }
                } else {
                    return false;
                }
                i += 1;
            }
        } else {
            let inv_shift = 64 - bit_off;
            let mut i = 0_usize;
            while i < self.test_words.len() {
                let (sy, sw, mask) = self.test_words[i];
                let idx = (oy as usize + sy as usize) * rs + base_word_x + sw as usize;
                let w0 = mask << bit_off;
                if let Some(&dst0) = words.get(idx) {
                    if (dst0 & w0) != 0 {
                        return false;
                    }
                } else {
                    return false;
                }
                let w1 = mask >> inv_shift;
                if w1 != 0 {
                    if let Some(&dst1) = words.get(idx + 1) {
                        if (dst1 & w1) != 0 {
                            return false;
                        }
                    } else {
                        return false;
                    }
                }
                i += 1;
            }
        }
        true
    }

    #[inline]
    pub(crate) fn blit_onto(&self, sheet: &mut BitImage, ox: u32, oy: u32) {
        let rs = sheet.row_stride as usize;
        let base_word_x = (ox >> 6) as usize;
        let bit_off = ox & 63;
        let words = sheet.words.as_mut_slice();
        if bit_off == 0 {
            let mut i = 0_usize;
            while i < self.test_words.len() {
                let (sy, sw, mask) = self.test_words[i];
                let idx = (oy as usize + sy as usize) * rs + base_word_x + sw as usize;
                if let Some(dst) = words.get_mut(idx) {
                    *dst |= mask;
                }
                i += 1;
            }
        } else {
            let inv_shift = 64 - bit_off;
            let mut i = 0_usize;
            while i < self.test_words.len() {
                let (sy, sw, mask) = self.test_words[i];
                let idx = (oy as usize + sy as usize) * rs + base_word_x + sw as usize;
                if let Some(dst0) = words.get_mut(idx) {
                    *dst0 |= mask << bit_off;
                }
                let w1 = mask >> inv_shift;
                if w1 != 0 {
                    if let Some(dst1) = words.get_mut(idx + 1) {
                        *dst1 |= w1;
                    }
                }
                i += 1;
            }
        }
    }
}

/// Compact 16-byte entry for a non-zero 64-bit word in an arena-backed sparse mask.
#[derive(Copy, Clone)]
struct SparseWord {
    sy: u16,
    sw: u16,
    mask: u64,
}

/// Lightweight handle to a slice of [`SparseWord`] entries inside [`SparseArena`].
#[derive(Copy, Clone, Default)]
struct SparseRange {
    width: u32,
    height: u32,
    start: u32,
    len: u32,
    pop_bits: u64,
}

impl SparseRange {
    #[inline]
    fn words(self, arena: &SparseArena) -> &[SparseWord] {
        let s = self.start as usize;
        let e = s + self.len as usize;
        &arena.words[s..e]
    }

    #[inline]
    fn can_blit_onto(self, arena: &SparseArena, sheet: &BitImage, ox: u32, oy: u32) -> bool {
        if ox.saturating_add(self.width) > sheet.width
            || oy.saturating_add(self.height) > sheet.height
        {
            return false;
        }
        let rs = sheet.row_stride as usize;
        let base_word_x = (ox >> 6) as usize;
        let bit_off = ox & 63;
        let dst_words = sheet.words.as_slice();
        let src_words = self.words(arena);
        if bit_off == 0 {
            for w in src_words {
                let idx = (oy as usize + usize::from(w.sy)) * rs + base_word_x + usize::from(w.sw);
                if let Some(&dst) = dst_words.get(idx) {
                    if (dst & w.mask) != 0 {
                        return false;
                    }
                } else {
                    return false;
                }
            }
        } else {
            let inv_shift = 64 - bit_off;
            for w in src_words {
                let idx = (oy as usize + usize::from(w.sy)) * rs + base_word_x + usize::from(w.sw);
                let w0 = w.mask << bit_off;
                if let Some(&dst0) = dst_words.get(idx) {
                    if (dst0 & w0) != 0 {
                        return false;
                    }
                } else {
                    return false;
                }
                let w1 = w.mask >> inv_shift;
                if w1 != 0 {
                    if let Some(&dst1) = dst_words.get(idx + 1) {
                        if (dst1 & w1) != 0 {
                            return false;
                        }
                    } else {
                        return false;
                    }
                }
            }
        }
        true
    }

    #[inline]
    fn blit_onto(self, arena: &SparseArena, sheet: &mut BitImage, ox: u32, oy: u32) {
        let rs = sheet.row_stride as usize;
        let base_word_x = (ox >> 6) as usize;
        let bit_off = ox & 63;
        let dst_words = sheet.words.as_mut_slice();
        let src_words = self.words(arena);
        if bit_off == 0 {
            for w in src_words {
                let idx = (oy as usize + usize::from(w.sy)) * rs + base_word_x + usize::from(w.sw);
                if let Some(dst) = dst_words.get_mut(idx) {
                    *dst |= w.mask;
                }
            }
        } else {
            let inv_shift = 64 - bit_off;
            for w in src_words {
                let idx = (oy as usize + usize::from(w.sy)) * rs + base_word_x + usize::from(w.sw);
                if let Some(dst0) = dst_words.get_mut(idx) {
                    *dst0 |= w.mask << bit_off;
                }
                let w1 = w.mask >> inv_shift;
                if w1 != 0 {
                    if let Some(dst1) = dst_words.get_mut(idx + 1) {
                        *dst1 |= w1;
                    }
                }
            }
        }
    }
}

/// Shared flat arena storing all charts' active 64-bit mask words in a single allocation.
struct SparseArena {
    words: Vec<SparseWord>,
}

impl SparseArena {
    fn with_capacity(cap: usize) -> Self {
        Self {
            words: Vec::with_capacity(cap),
        }
    }

    fn push_from_bit_image(&mut self, img: &BitImage) -> SparseRange {
        let start = self.words.len();
        let rs = img.row_stride as usize;
        let mut pop_bits = 0_u64;
        for sy in 0..img.height {
            let row_off = (sy as usize) * rs;
            for (sw, &mask) in img.words[row_off..row_off + rs].iter().enumerate() {
                if mask != 0 {
                    pop_bits += u64::from(mask.count_ones());
                    #[allow(clippy::cast_possible_truncation)]
                    self.words.push(SparseWord {
                        sy: sy as u16,
                        sw: sw as u16,
                        mask,
                    });
                }
            }
        }
        let end = self.words.len();
        self.words[start..end].sort_unstable_by_key(|a| core::cmp::Reverse(a.mask.count_ones()));
        #[allow(clippy::cast_possible_truncation)]
        SparseRange {
            width: img.width,
            height: img.height,
            start: start as u32,
            len: (end - start) as u32,
            pop_bits,
        }
    }

    fn push_diff_from_bit_images(&mut self, a: &BitImage, b: &BitImage) -> SparseRange {
        let start = self.words.len();
        let rs = a.row_stride as usize;
        let mut pop_bits = 0_u64;
        for sy in 0..a.height {
            let row_off = (sy as usize) * rs;
            for (sw, (&wa, &wb)) in a.words[row_off..row_off + rs]
                .iter()
                .zip(b.words[row_off..row_off + rs].iter())
                .enumerate()
            {
                let mask = wa & !wb;
                if mask != 0 {
                    pop_bits += u64::from(mask.count_ones());
                    #[allow(clippy::cast_possible_truncation)]
                    self.words.push(SparseWord {
                        sy: sy as u16,
                        sw: sw as u16,
                        mask,
                    });
                }
            }
        }
        let end = self.words.len();
        #[allow(clippy::cast_possible_truncation)]
        SparseRange {
            width: a.width,
            height: a.height,
            start: start as u32,
            len: (end - start) as u32,
            pop_bits,
        }
    }
}

pub(crate) struct PackedAtlasResult {
    pub meshes: Vec<Mesh>,
    pub image: Vec<u32>,
    pub utilization: Vec<f32>,
    pub width: u32,
    pub height: u32,
    pub atlas_count: u32,
    pub chart_count: u32,
    pub texels_per_unit: f32,
}

struct RasterChart {
    chart_id: usize,
    foot_w: u32,
    foot_h: u32,
    uv_start: u32,
    uv_len: u32,
}

struct PackScratch {
    interior: BitImage,
    bil: BitImage,
    horiz: BitImage,
    full: BitImage,
    rot: BitImage,
    prev_horiz: Vec<u64>,
    right_row: Vec<u64>,
    left_row: Vec<u64>,
    tmp_row: Vec<u64>,
    down: Vec<u64>,
    up: Vec<u64>,
    hull_pts: Vec<Vec2>,
    hull_buf: Vec<Vec2>,
}

impl PackScratch {
    fn new() -> Self {
        Self {
            interior: BitImage::new(0, 0),
            bil: BitImage::new(0, 0),
            horiz: BitImage::new(0, 0),
            full: BitImage::new(0, 0),
            rot: BitImage::new(0, 0),
            prev_horiz: Vec::new(),
            right_row: Vec::new(),
            left_row: Vec::new(),
            tmp_row: Vec::new(),
            down: Vec::new(),
            up: Vec::new(),
            hull_pts: Vec::new(),
            hull_buf: Vec::new(),
        }
    }
}

struct Placement {
    atlas_index: u32,
    ox: u32,
    oy: u32,
    rot90: bool,
}

#[allow(clippy::too_many_lines)]
pub(crate) fn pack_and_build_meshes(
    internal_meshes: &[InternalMesh],
    param_charts: &[FlatParamChart],
    param_faces: &[u32],
    param_face_uvs: &[[Vec2; 3]],
    options: &PackOptions,
) -> PackedAtlasResult {
    if param_charts.is_empty() {
        let empty_meshes = internal_meshes
            .iter()
            .map(build_unassigned_only_mesh)
            .collect();
        return PackedAtlasResult {
            meshes: empty_meshes,
            image: Vec::new(),
            utilization: Vec::new(),
            width: 0,
            height: 0,
            atlas_count: 0,
            chart_count: 0,
            texels_per_unit: options.texels_per_unit,
        };
    }

    // 1. Clone flat chart UVs into working arena and align/normalize in-place (zero uv_ranges alloc!)
    let mut uv_arena: Vec<[Vec2; 3]> = param_face_uvs.to_vec();
    let mut scratch = PackScratch::new();

    for c in param_charts {
        let start = c.face_start as usize;
        let len = c.face_len as usize;
        let slice = &mut uv_arena[start..(start + len)];
        if options.rotate_charts_to_axis {
            align_chart_to_min_bbox_with_scratch(
                slice,
                &mut scratch.hull_pts,
                &mut scratch.hull_buf,
            );
        } else {
            normalize_uvs_to_origin(slice);
        }
    }

    // 2. Solve `texels_per_unit` targeting 75% utilization when unspecified (`<= 0.0`)
    let total_area: f32 = param_charts
        .iter()
        .map(|c| c.parametric_area_2d)
        .sum::<f32>()
        .max(1.0e-8);
    let pad = options.padding.min(128);
    let bil = u32::from(options.bilinear);
    let target_res = if options.resolution > 0 {
        options.resolution.clamp(8, 16_384)
    } else {
        1024_u32
    };
    let has_explicit_tpu = options.texels_per_unit.is_finite() && options.texels_per_unit > 0.0;
    let mut texels_per_unit = if has_explicit_tpu {
        options.texels_per_unit.clamp(0.01, 4096.0)
    } else {
        #[allow(clippy::cast_precision_loss)]
        let avail_texels = (target_res as f32) * (target_res as f32) * 0.75;
        libm::sqrtf(avail_texels / total_area).clamp(0.5, 4096.0)
    };

    // Ensure a single-sheet `resolution == 0` default doesn't blow up single tiny triangles past target_res
    if !has_explicit_tpu {
        let mut max_raw_extent = 0.0_f32;
        for c in param_charts {
            let (start, len) = (c.face_start, c.face_len);
            let ext = compute_uv_max(&uv_arena[(start as usize)..(start as usize + len as usize)]);
            max_raw_extent = max_raw_extent.max(ext.x).max(ext.y);
        }
        #[allow(clippy::cast_precision_loss)]
        let pad_extra = (pad.saturating_mul(2).saturating_add(bil).saturating_add(4)) as f32;
        #[allow(clippy::cast_precision_loss)]
        let usable = ((target_res as f32) - pad_extra).max(4.0);
        if max_raw_extent * texels_per_unit > usable && max_raw_extent > 1.0e-8 {
            texels_per_unit = usable / max_raw_extent;
        }
    }

    // 3. Compute scaled UVs and footprints for all charts (no BitImages or sparse words retained!)
    let mut rasters: Vec<RasterChart> = Vec::with_capacity(param_charts.len());
    for (ci, c) in param_charts.iter().enumerate() {
        let (uv_start, uv_len) = (c.face_start, c.face_len);
        let uvs = &mut uv_arena[(uv_start as usize)..(uv_start as usize + uv_len as usize)];
        rasters.push(compute_chart_footprint(
            ci,
            uvs,
            uv_start,
            uv_len,
            texels_per_unit,
            pad,
            bil,
            options.max_chart_size,
        ));
    }

    // 4. Deterministic strict weak order: `(perimeter_desc, chart_id_asc)`
    let mut order: Vec<usize> = (0..rasters.len()).collect();
    order.sort_by(|&a, &b| {
        let pa = rasters[a].foot_w.saturating_add(rasters[a].foot_h);
        let pb = rasters[b].foot_w.saturating_add(rasters[b].foot_h);
        match pb.cmp(&pa) {
            Ordering::Equal => rasters[a].chart_id.cmp(&rasters[b].chart_id),
            other => other,
        }
    });

    // 5. Pack charts onto 1 or more atlas sheets, rasterizing each chart on the fly into reusable scratch
    let mut placements: Vec<Placement> = (0..rasters.len())
        .map(|_| Placement {
            atlas_index: 0,
            ox: 0,
            oy: 0,
            rot90: false,
        })
        .collect();

    // Match upstream `xatlas` (`maxResolution = texelsPerUnit > 0.0f ? resolution : 0`):
    // multi-page splitting is only enforced when both `resolution > 0` and an explicit
    // `texels_per_unit > 0.0` are given; default automatic `texels_per_unit` packs onto 1 page.
    let fixed_sheet_cap = if has_explicit_tpu && options.resolution > 0 {
        Some(options.resolution.clamp(4, 16_384))
    } else {
        None
    };

    let mut max_foot = 4_u32;
    let mut sum_foot_area = 0_u64;
    for rc in &rasters {
        max_foot = max_foot.max(rc.foot_w).max(rc.foot_h);
        sum_foot_area += u64::from(rc.foot_w) * u64::from(rc.foot_h);
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let est_side = (libm::sqrt(sum_foot_area as f64 * 1.40) as u32)
        .max(max_foot)
        .max(8);
    let init_side = if let Some(cap) = fixed_sheet_cap {
        cap.max(max_foot)
    } else if options.block_align {
        align_to_block4(est_side)
    } else {
        est_side
    };

    let mut sheets: Vec<BitImage> = vec![BitImage::new(init_side, init_side)];
    let mut sheet_used: Vec<(u32, u32)> = vec![(0_u32, 0_u32)];
    let mut sheet_pop: Vec<u64> = vec![0_u64];
    let mut start_positions: Vec<(u32, u32)> = vec![(0_u32, 0_u32)];
    let mut rng = KissRng::new();
    let mut sparse_arena = SparseArena::with_capacity(if options.create_image {
        param_charts.len().saturating_mul(16)
    } else {
        128
    });
    let mut image_masks: Vec<[SparseRange; 3]> = if options.create_image {
        vec![[SparseRange::default(); 3]; rasters.len()]
    } else {
        Vec::new()
    };

    for &ci in &order {
        let rc = &rasters[ci];
        let uvs = &uv_arena[(rc.uv_start as usize)..(rc.uv_start as usize + rc.uv_len as usize)];
        if !options.create_image {
            sparse_arena.words.clear();
        }
        let (sparse0, sparse90, interior_sp, bilinear_sp, padding_sp) = rasterize_chart_masks(
            uvs,
            rc.foot_w,
            rc.foot_h,
            pad,
            bil,
            options.rotate_charts,
            options.create_image,
            &mut scratch,
            &mut sparse_arena,
        );
        if options.create_image {
            image_masks[ci] = [interior_sp, bilinear_sp, padding_sp];
        }

        let mut placed: Option<Placement> = None;
        for (si, sheet) in sheets.iter_mut().enumerate() {
            let fits_dims = (sparse0.width <= sheet.width && sparse0.height <= sheet.height)
                || sparse90
                    .is_some_and(|s90| s90.width <= sheet.width && s90.height <= sheet.height);
            if !fits_dims {
                continue;
            }
            let sheet_cap = u64::from(sheet.width).saturating_mul(u64::from(sheet.height));
            if sheet_pop[si].saturating_add(sparse0.pop_bits) > sheet_cap {
                continue;
            }
            let (uw, uh) = sheet_used[si];
            let sp = start_positions[si];
            if let Some((ox, oy, rot90)) = find_best_spot(
                sheet,
                &sparse_arena,
                sparse0,
                sparse90,
                uw,
                uh,
                sp,
                &mut rng,
                options,
            ) {
                let (cw, ch, cpop) = if rot90 {
                    if let Some(s90) = sparse90 {
                        s90.blit_onto(&sparse_arena, sheet, ox, oy);
                        (s90.width, s90.height, s90.pop_bits)
                    } else {
                        sparse0.blit_onto(&sparse_arena, sheet, ox, oy);
                        (sparse0.width, sparse0.height, sparse0.pop_bits)
                    }
                } else {
                    sparse0.blit_onto(&sparse_arena, sheet, ox, oy);
                    (sparse0.width, sparse0.height, sparse0.pop_bits)
                };
                if options.brute_force {
                    if ox.saturating_add(cw) > uw || oy.saturating_add(ch) > uh {
                        start_positions.fill((0, 0));
                    } else {
                        start_positions[si] = (ox, oy);
                    }
                }
                sheet_used[si] = (uw.max(ox.saturating_add(cw)), uh.max(oy.saturating_add(ch)));
                sheet_pop[si] = sheet_pop[si].saturating_add(cpop);
                #[allow(clippy::cast_possible_truncation)]
                {
                    placed = Some(Placement {
                        atlas_index: si as u32,
                        ox,
                        oy,
                        rot90,
                    });
                }
                break;
            }
        }

        if placed.is_none() {
            if let Some(cap) = fixed_sheet_cap {
                // Multi-atlas mode: open a fresh sheet
                let side = cap.max(rc.foot_w).max(rc.foot_h);
                let mut new_sheet = BitImage::new(side, side);
                sparse0.blit_onto(&sparse_arena, &mut new_sheet, 0, 0);
                #[allow(clippy::cast_possible_truncation)]
                let si = sheets.len() as u32;
                sheets.push(new_sheet);
                sheet_used.push((rc.foot_w, rc.foot_h));
                sheet_pop.push(sparse0.pop_bits);
                start_positions.push((0, 0));
                placed = Some(Placement {
                    atlas_index: si,
                    ox: 0,
                    oy: 0,
                    rot90: false,
                });
            } else {
                // Single dynamic atlas mode: grow sheet up to 16_384, spilling to a new page if saturated
                let mut grow_steps = 0_u32;
                loop {
                    grow_steps += 1;
                    let next_w = align_to_block4(
                        sheets[0]
                            .width()
                            .saturating_add((sheets[0].width() / 2).max(rc.foot_w))
                            .min(16_384),
                    );
                    let next_h = align_to_block4(
                        sheets[0]
                            .height()
                            .saturating_add((sheets[0].height() / 2).max(rc.foot_h))
                            .min(16_384),
                    );
                    sheets[0].resize_preserve(next_w, next_h);
                    let (uw, uh) = sheet_used[0];
                    if let Some((ox, oy, rot90)) = find_best_spot(
                        &sheets[0],
                        &sparse_arena,
                        sparse0,
                        sparse90,
                        uw,
                        uh,
                        (0, 0),
                        &mut rng,
                        options,
                    ) {
                        let (cw, ch) = if rot90 {
                            if let Some(s90) = sparse90 {
                                s90.blit_onto(&sparse_arena, &mut sheets[0], ox, oy);
                                (s90.width, s90.height)
                            } else {
                                sparse0.blit_onto(&sparse_arena, &mut sheets[0], ox, oy);
                                (sparse0.width, sparse0.height)
                            }
                        } else {
                            sparse0.blit_onto(&sparse_arena, &mut sheets[0], ox, oy);
                            (sparse0.width, sparse0.height)
                        };
                        sheet_used[0] =
                            (uw.max(ox.saturating_add(cw)), uh.max(oy.saturating_add(ch)));
                        sheet_pop[0] = sheet_pop[0].saturating_add(sparse0.pop_bits);
                        start_positions.fill((0, 0));
                        placed = Some(Placement {
                            atlas_index: 0,
                            ox,
                            oy,
                            rot90,
                        });
                        break;
                    }
                    if (next_w >= 16_384 && next_h >= 16_384) || grow_steps >= 16 {
                        let side = align_to_block4(rc.foot_w.max(rc.foot_h).max(8));
                        let mut new_sheet = BitImage::new(side, side);
                        sparse0.blit_onto(&sparse_arena, &mut new_sheet, 0, 0);
                        #[allow(clippy::cast_possible_truncation)]
                        let si = sheets.len() as u32;
                        sheets.push(new_sheet);
                        sheet_used.push((rc.foot_w, rc.foot_h));
                        sheet_pop.push(sparse0.pop_bits);
                        start_positions.push((0, 0));
                        placed = Some(Placement {
                            atlas_index: si,
                            ox: 0,
                            oy: 0,
                            rot90: false,
                        });
                        break;
                    }
                }
            }
        }

        if let Some(p) = placed {
            placements[ci] = p;
        }
    }
    drop(scratch);

    let mut used_w = 0_u32;
    let mut used_h = 0_u32;
    for &(uw, uh) in &sheet_used {
        used_w = used_w.max(uw);
        used_h = used_h.max(uh);
    }

    let final_w = if let Some(cap) = fixed_sheet_cap {
        cap.max(used_w)
    } else if options.block_align {
        align_to_block4(used_w.max(4))
    } else {
        align_even(used_w.max(2))
    };
    let final_h = if let Some(cap) = fixed_sheet_cap {
        cap.max(used_h)
    } else if options.block_align {
        align_to_block4(used_h.max(4))
    } else {
        align_even(used_h.max(2))
    };

    #[allow(clippy::cast_possible_truncation)]
    let atlas_count = sheets.len() as u32;
    #[allow(clippy::cast_precision_loss)]
    let sheet_pixels = (u64::from(final_w) * u64::from(final_h)).max(1) as f32;
    let utilization: Vec<f32> = sheets
        .iter()
        .map(|s| {
            #[allow(clippy::cast_precision_loss)]
            let occ = s.count_ones() as f32;
            (occ / sheet_pixels).clamp(0.0, 1.0)
        })
        .collect();
    // Free packed bitmaps before allocating output meshes/image to lower peak heap.
    drop(sheets);

    // 6. Optional 32-bit debug occupancy image (`width * height * atlas_count`)
    let mut image = if options.create_image {
        vec![0_u32; (final_w as usize) * (final_h as usize) * (atlas_count as usize)]
    } else {
        Vec::new()
    };

    // 7. Transform final texel-space UVs in-place in `uv_arena` and populate debug image if requested
    let bil_offset = if options.bilinear { 0.5_f32 } else { 0.0_f32 };
    #[allow(clippy::cast_precision_loss)]
    let max_bound = Vec2::new(final_w as f32, final_h as f32);
    for (ci, rc) in rasters.iter().enumerate() {
        let pl = &placements[ci];
        #[allow(clippy::cast_precision_loss)]
        let base = Vec2::new(
            (pl.ox + pad) as f32 + bil_offset,
            (pl.oy + pad) as f32 + bil_offset,
        );
        #[allow(clippy::cast_precision_loss)]
        let rot_y_max = rc.foot_h.saturating_sub(1 + pad.saturating_mul(2) + bil) as f32;
        let uvs =
            &mut uv_arena[(rc.uv_start as usize)..(rc.uv_start as usize + rc.uv_len as usize)];
        for tri in uvs.iter_mut() {
            for uv in tri.iter_mut() {
                let local = if pl.rot90 {
                    Vec2::new(rot_y_max - uv.y, uv.x)
                } else {
                    *uv
                };
                *uv = (base + local).clamp(Vec2::ZERO, max_bound);
            }
        }

        if options.create_image {
            let [interior_sp, bilinear_sp, padding_sp] = image_masks[ci];
            #[allow(clippy::cast_possible_truncation)]
            let chart_bits = (ci as u32) & IMAGE_CHART_INDEX_MASK;
            let page_off = (pl.atlas_index as usize) * (final_w as usize) * (final_h as usize);
            let fw_u = final_w as usize;
            stamp_sparse_to_image(
                &mut image,
                page_off,
                fw_u,
                final_w,
                final_h,
                pl.ox,
                pl.oy,
                pl.rot90,
                &sparse_arena,
                padding_sp,
                IMAGE_HAS_CHART_INDEX_BIT | IMAGE_IS_PADDING_BIT | chart_bits,
            );
            stamp_sparse_to_image(
                &mut image,
                page_off,
                fw_u,
                final_w,
                final_h,
                pl.ox,
                pl.oy,
                pl.rot90,
                &sparse_arena,
                bilinear_sp,
                IMAGE_HAS_CHART_INDEX_BIT | IMAGE_IS_BILINEAR_BIT | chart_bits,
            );
            stamp_sparse_to_image(
                &mut image,
                page_off,
                fw_u,
                final_w,
                final_h,
                pl.ox,
                pl.oy,
                pl.rot90,
                &sparse_arena,
                interior_sp,
                IMAGE_HAS_CHART_INDEX_BIT | chart_bits,
            );
        }
    }
    drop(image_masks);
    drop(sparse_arena);
    drop(rasters);
    drop(order);
    drop(sheet_used);
    drop(start_positions);

    // 8. Build output `Mesh` structs preserving input triangle index ordering and chart vertex deduplication
    let meshes = build_output_meshes(
        internal_meshes,
        param_charts,
        param_faces,
        &placements,
        &uv_arena,
    );
    #[allow(clippy::cast_possible_truncation)]
    let chart_count = param_charts.len() as u32;

    PackedAtlasResult {
        meshes,
        image,
        utilization,
        width: final_w,
        height: final_h,
        atlas_count,
        chart_count,
        texels_per_unit,
    }
}

#[allow(clippy::too_many_arguments)]
fn stamp_sparse_to_image(
    image: &mut [u32],
    page_off: usize,
    stride: usize,
    final_w: u32,
    final_h: u32,
    ox: u32,
    oy: u32,
    rot90: bool,
    arena: &SparseArena,
    range: SparseRange,
    pixel_val: u32,
) {
    let mh = range.height;
    let mw = range.width;
    for w in range.words(arena) {
        let mut word = w.mask;
        let y = u32::from(w.sy);
        let x_base = u32::from(w.sw) * 64;
        while word != 0 {
            let tz = word.trailing_zeros();
            let lx = x_base + tz;
            if lx < mw {
                let (dx, dy) = if rot90 {
                    (ox.saturating_add(mh - 1 - y), oy.saturating_add(lx))
                } else {
                    (ox.saturating_add(lx), oy.saturating_add(y))
                };
                if dx < final_w && dy < final_h {
                    let idx = page_off + (dy as usize) * stride + (dx as usize);
                    if let Some(slot) = image.get_mut(idx) {
                        *slot = pixel_val;
                    }
                }
            }
            word &= word - 1;
        }
    }
}

#[inline]
const fn align_even(v: u32) -> u32 {
    v.saturating_add(1) & !1_u32
}

#[inline]
pub(crate) fn pack_metric(
    used_w: u32,
    used_h: u32,
    x: u32,
    y: u32,
    cw: u32,
    ch: u32,
) -> (u64, u32) {
    let ext_x = used_w.max(x.saturating_add(cw));
    let ext_y = used_h.max(y.saturating_add(ch));
    let ext_x_64 = u64::from(ext_x);
    let ext_y_64 = u64::from(ext_y);
    let area = ext_x_64.saturating_mul(ext_y_64);
    let extents = ext_x.max(ext_y);
    let ext_64 = u64::from(extents);
    (ext_64.saturating_mul(ext_64).saturating_add(area), extents)
}

#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
fn find_best_spot(
    sheet: &BitImage,
    arena: &SparseArena,
    mask0: SparseRange,
    mask90: Option<SparseRange>,
    used_w: u32,
    used_h: u32,
    start_pos: (u32, u32),
    rng: &mut KissRng,
    options: &PackOptions,
) -> Option<(u32, u32, bool)> {
    // Empty sheet fast path.
    if used_w == 0 && used_h == 0 && mask0.width <= sheet.width && mask0.height <= sheet.height {
        return Some((0, 0, false));
    }

    let step = if options.block_align { 4_u32 } else { 1_u32 };
    let search_area = u64::from(used_w.max(1)).saturating_mul(u64::from(used_h.max(1)));
    let attempts = 4096_u32;

    if !options.brute_force && u64::from(attempts) < search_area {
        return find_spot_random(
            sheet, arena, mask0, mask90, used_w, used_h, attempts, rng, options,
        );
    }

    find_spot_bruteforce(sheet, arena, mask0, mask90, used_w, used_h, start_pos, step)
}

#[allow(clippy::too_many_arguments)]
fn find_spot_random(
    sheet: &BitImage,
    arena: &SparseArena,
    mask0: SparseRange,
    mask90: Option<SparseRange>,
    used_w: u32,
    used_h: u32,
    attempts: u32,
    rng: &mut KissRng,
    options: &PackOptions,
) -> Option<(u32, u32, bool)> {
    let mut best_metric = u64::MAX;
    let mut best_min_xy = u32::MAX;
    let mut best: Option<(u32, u32, bool)> = None;
    let can_rotate = mask90.is_some();

    for _ in 0..attempts {
        let rot90 = can_rotate && (rng.next_u32() & 1) != 0;
        let m = if rot90 {
            mask90.unwrap_or(mask0)
        } else {
            mask0
        };
        if m.width > sheet.width || m.height > sheet.height {
            continue;
        }
        let max_x = sheet.width - m.width;
        let max_y = sheet.height - m.height;
        let x_range = used_w.saturating_add(1).min(max_x).saturating_add(1);
        let y_range = used_h.saturating_add(1).min(max_y).saturating_add(1);
        let mut x = if x_range > 1 {
            rng.next_u32() % x_range
        } else {
            0
        };
        let mut y = if y_range > 1 {
            rng.next_u32() % y_range
        } else {
            0
        };
        if options.block_align {
            x = align_to_block4(x);
            y = align_to_block4(y);
            if x > max_x || y > max_y {
                continue;
            }
        }
        let (metric, _ext) = pack_metric(used_w, used_h, x, y, m.width, m.height);
        if metric > best_metric {
            continue;
        }
        let min_xy = x.min(y);
        if metric == best_metric && min_xy > best_min_xy {
            continue;
        }
        if m.can_blit_onto(arena, sheet, x, y) {
            best_metric = metric;
            best_min_xy = min_xy;
            best = Some((x, y, rot90));
            if x.saturating_add(m.width) <= used_w && y.saturating_add(m.height) <= used_h {
                return best;
            }
        }
    }

    if best.is_none() {
        best = probe_frontier_edges(sheet, arena, mask0, mask90, used_w, used_h, options);
    }

    best
}

#[allow(clippy::too_many_lines)]
fn probe_frontier_edges(
    sheet: &BitImage,
    arena: &SparseArena,
    mask0: SparseRange,
    mask90: Option<SparseRange>,
    used_w: u32,
    used_h: u32,
    options: &PackOptions,
) -> Option<(u32, u32, bool)> {
    let mut best_metric = u64::MAX;
    let mut best_min_xy = u32::MAX;
    let mut best: Option<(u32, u32, bool)> = None;
    let cands: [(bool, SparseRange); 2] = if let Some(m90) = mask90 {
        [(false, mask0), (true, m90)]
    } else {
        [(false, mask0), (false, mask0)]
    };
    let nc = if mask90.is_some() { 2 } else { 1 };
    let fx = if options.block_align {
        align_to_block4(used_w)
    } else {
        used_w
    };
    let fy = if options.block_align {
        align_to_block4(used_h)
    } else {
        used_h
    };

    for &(rot90, m) in cands.iter().take(nc) {
        if m.width > sheet.width || m.height > sheet.height {
            continue;
        }
        let max_x = sheet.width - m.width;
        let max_y = sheet.height - m.height;
        for k in 0..16_u32 {
            let off_y = (used_h >> 4).saturating_mul(k);
            let py = if options.block_align {
                align_to_block4(off_y).min(max_y)
            } else {
                off_y.min(max_y)
            };
            if fx <= max_x {
                let (metric, _) = pack_metric(used_w, used_h, fx, py, m.width, m.height);
                let min_xy = fx.min(py);
                if (metric < best_metric || (metric == best_metric && min_xy < best_min_xy))
                    && m.can_blit_onto(arena, sheet, fx, py)
                {
                    best_metric = metric;
                    best_min_xy = min_xy;
                    best = Some((fx, py, rot90));
                }
            }
            let off_x = (used_w >> 4).saturating_mul(k);
            let px = if options.block_align {
                align_to_block4(off_x).min(max_x)
            } else {
                off_x.min(max_x)
            };
            if fy <= max_y {
                let (metric, _) = pack_metric(used_w, used_h, px, fy, m.width, m.height);
                let min_xy = px.min(fy);
                if (metric < best_metric || (metric == best_metric && min_xy < best_min_xy))
                    && m.can_blit_onto(arena, sheet, px, fy)
                {
                    best_metric = metric;
                    best_min_xy = min_xy;
                    best = Some((px, fy, rot90));
                }
            }
        }
    }

    if best.is_none() {
        for &(rot90, m) in cands.iter().take(nc) {
            if m.width > sheet.width || m.height > sheet.height {
                continue;
            }
            let max_x = sheet.width - m.width;
            let max_y = sheet.height - m.height;
            let mut prev_py = u32::MAX;
            for gy in 0..=16_u32 {
                #[allow(clippy::cast_possible_truncation)]
                let raw_y = ((u64::from(max_y) * u64::from(gy)) >> 4) as u32;
                let py = if options.block_align {
                    let ay = align_to_block4(raw_y);
                    if ay <= max_y {
                        ay
                    } else {
                        max_y & !3
                    }
                } else {
                    raw_y
                };
                if py == prev_py || py > max_y {
                    continue;
                }
                prev_py = py;
                let mut prev_px = u32::MAX;
                for gx in 0..=16_u32 {
                    #[allow(clippy::cast_possible_truncation)]
                    let raw_x = ((u64::from(max_x) * u64::from(gx)) >> 4) as u32;
                    let px = if options.block_align {
                        let ax = align_to_block4(raw_x);
                        if ax <= max_x {
                            ax
                        } else {
                            max_x & !3
                        }
                    } else {
                        raw_x
                    };
                    if px == prev_px || px > max_x {
                        continue;
                    }
                    prev_px = px;
                    let (metric, _) = pack_metric(used_w, used_h, px, py, m.width, m.height);
                    let min_xy = px.min(py);
                    if (metric < best_metric || (metric == best_metric && min_xy < best_min_xy))
                        && m.can_blit_onto(arena, sheet, px, py)
                    {
                        best_metric = metric;
                        best_min_xy = min_xy;
                        best = Some((px, py, rot90));
                    }
                }
            }
        }
    }
    best
}

#[allow(clippy::too_many_arguments)]
fn find_spot_bruteforce(
    sheet: &BitImage,
    arena: &SparseArena,
    mask0: SparseRange,
    mask90: Option<SparseRange>,
    used_w: u32,
    used_h: u32,
    start_pos: (u32, u32),
    step: u32,
) -> Option<(u32, u32, bool)> {
    let mut best_metric = u64::MAX;
    let mut best_max_xy = u32::MAX;
    let mut best_ext = u32::MAX;
    let mut best: Option<(u32, u32, bool)> = None;

    let candidates: [(bool, SparseRange); 2] = if let Some(m90) = mask90 {
        [(false, mask0), (true, m90)]
    } else {
        [(false, mask0), (false, mask0)]
    };
    let num_cands = if mask90.is_some() { 2 } else { 1 };

    for &(rot90, m) in candidates.iter().take(num_cands) {
        if m.width > sheet.width || m.height > sheet.height {
            continue;
        }
        let max_x = sheet.width - m.width;
        let max_y = sheet.height - m.height;
        let y_limit = used_h.saturating_add(step).min(max_y);
        let x_limit = used_w.saturating_add(step).min(max_x);
        let mut y = start_pos.1.min(max_y);
        while y <= y_limit {
            if y.saturating_add(m.height) > best_ext {
                break;
            }
            let mut x = if y == start_pos.1 {
                start_pos.0.min(max_x)
            } else {
                0
            };
            while x <= x_limit {
                if x.saturating_add(m.width) > best_ext {
                    break;
                }
                let (metric, ext) = pack_metric(used_w, used_h, x, y, m.width, m.height);
                if metric > best_metric {
                    x = x.saturating_add(step);
                    continue;
                }
                let max_xy = x.max(y);
                if metric == best_metric && max_xy >= best_max_xy {
                    x = x.saturating_add(step);
                    continue;
                }
                if m.can_blit_onto(arena, sheet, x, y) {
                    best_metric = metric;
                    best_max_xy = max_xy;
                    best_ext = ext;
                    best = Some((x, y, rot90));
                    if x.saturating_add(m.width) <= used_w && y.saturating_add(m.height) <= used_h {
                        return best;
                    }
                    break;
                }
                x = x.saturating_add(step);
            }
            y = y.saturating_add(step);
        }
    }

    best
}

#[allow(clippy::too_many_arguments)]
fn compute_chart_footprint(
    chart_id: usize,
    uvs: &mut [[Vec2; 3]],
    uv_start: u32,
    uv_len: u32,
    texels_per_unit: f32,
    pad: u32,
    bil: u32,
    max_chart_size: u32,
) -> RasterChart {
    const HARD_MAX_CHART_SIDE: u32 = 4096;
    let raw_max = compute_uv_max(uvs);
    let mut scale = if texels_per_unit.is_finite() && texels_per_unit > 0.0 {
        texels_per_unit
    } else {
        1.0
    };
    let effective_max = if max_chart_size > 0 {
        max_chart_size.min(HARD_MAX_CHART_SIDE)
    } else {
        HARD_MAX_CHART_SIDE
    };
    let extra = pad.saturating_mul(2).saturating_add(bil).saturating_add(1);
    let max_inner = effective_max.saturating_sub(extra).max(1);
    let raw_big = raw_max.x.max(raw_max.y);
    #[allow(clippy::cast_precision_loss)]
    if raw_big > 1.0e-8
        && (!((raw_big * scale).is_finite()) || raw_big * scale > (max_inner as f32))
    {
        scale = (max_inner as f32) / raw_big;
    }

    let mut scaled_max = Vec2::ZERO;
    #[allow(clippy::cast_precision_loss)]
    let max_inner_f = max_inner as f32;
    for tri in uvs.iter_mut() {
        for v in tri.iter_mut() {
            let prod = *v * scale;
            let sv = if prod.is_finite() {
                prod.clamp(Vec2::ZERO, Vec2::splat(max_inner_f))
            } else {
                Vec2::ZERO
            };
            scaled_max = scaled_max.max(sv);
            *v = sv;
        }
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let inner_w = (libm::ceilf(scaled_max.x).clamp(0.0, 4096.0_f32) as u32)
        .saturating_add(1)
        .max(1);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let inner_h = (libm::ceilf(scaled_max.y).clamp(0.0, 4096.0_f32) as u32)
        .saturating_add(1)
        .max(1);
    let foot_w = inner_w
        .saturating_add(pad.saturating_mul(2))
        .saturating_add(bil);
    let foot_h = inner_h
        .saturating_add(pad.saturating_mul(2))
        .saturating_add(bil);

    RasterChart {
        chart_id,
        foot_w,
        foot_h,
        uv_start,
        uv_len,
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_chart_masks(
    uvs: &[[Vec2; 3]],
    foot_w: u32,
    foot_h: u32,
    pad: u32,
    bil: u32,
    rotate_charts: bool,
    create_image: bool,
    scratch: &mut PackScratch,
    sparse_arena: &mut SparseArena,
) -> (
    SparseRange,
    Option<SparseRange>,
    SparseRange,
    SparseRange,
    SparseRange,
) {
    scratch.interior.reset_zero(foot_w, foot_h);
    let mut any_pixel = false;
    #[allow(clippy::cast_precision_loss)]
    let pad_vec = Vec2::splat(pad as f32);

    for &[a, b, c] in uvs {
        let pa = a + pad_vec;
        let pb = b + pad_vec;
        let pc = c + pad_vec;
        any_pixel |= rasterize_triangle_conservative(&mut scratch.interior, pa, pb, pc);
    }
    if !any_pixel {
        scratch.interior.set(pad, pad);
    }

    let interior_sparse = if create_image {
        sparse_arena.push_from_bit_image(&scratch.interior)
    } else {
        SparseRange::default()
    };

    // Word-parallel bilinear expansion (`+1` right, down, diagonal)
    let chart_plus_bil: &BitImage = if bil > 0 {
        dilate_bilinear_into(&scratch.interior, &mut scratch.bil, &mut scratch.prev_horiz);
        &scratch.bil
    } else {
        &scratch.interior
    };

    let bilinear_sparse = if create_image && bil > 0 {
        sparse_arena.push_diff_from_bit_images(chart_plus_bil, &scratch.interior)
    } else {
        SparseRange::default()
    };

    // Separable word-parallel Chebyshev dilation by `pad` texels around `chart_plus_bil`
    let full_mask: &BitImage = if pad > 0 {
        dilate_chebyshev_into(
            chart_plus_bil,
            pad,
            &mut scratch.horiz,
            &mut scratch.full,
            &mut scratch.right_row,
            &mut scratch.left_row,
            &mut scratch.tmp_row,
            &mut scratch.down,
            &mut scratch.up,
        );
        &scratch.full
    } else {
        chart_plus_bil
    };

    let padding_sparse = if create_image && pad > 0 {
        sparse_arena.push_diff_from_bit_images(full_mask, chart_plus_bil)
    } else {
        SparseRange::default()
    };

    let sparse0 = sparse_arena.push_from_bit_image(full_mask);
    let sparse90 = if rotate_charts && foot_w != foot_h {
        full_mask.rotated_90_into(&mut scratch.rot);
        Some(sparse_arena.push_from_bit_image(&scratch.rot))
    } else {
        None
    };

    (
        sparse0,
        sparse90,
        interior_sparse,
        bilinear_sparse,
        padding_sparse,
    )
}

/// Word-parallel `+1` right, down, and diagonal dilation.
#[cfg(any(kani, test))]
pub(crate) fn dilate_bilinear_word(src: &BitImage) -> BitImage {
    let mut out = BitImage::new(src.width, src.height);
    let mut prev_horiz = Vec::new();
    dilate_bilinear_into(src, &mut out, &mut prev_horiz);
    out
}

fn dilate_bilinear_into(src: &BitImage, out: &mut BitImage, prev_horiz: &mut Vec<u64>) {
    let w = src.width;
    let h = src.height;
    let rs = src.row_stride as usize;
    out.reset_zero(w, h);
    if w == 0 || h == 0 || rs == 0 {
        return;
    }
    let tail_bits = w & 63;
    let last_mask = if tail_bits == 0 {
        u64::MAX
    } else {
        (1_u64 << tail_bits) - 1
    };
    if prev_horiz.len() < rs {
        prev_horiz.resize(rs, 0_u64);
    }
    prev_horiz[..rs].fill(0_u64);
    for y in 0..(h as usize) {
        let row_off = y * rs;
        let src_row = &src.words[row_off..row_off + rs];
        let out_row = &mut out.words[row_off..row_off + rs];
        let prev_row = &mut prev_horiz[..rs];
        let mut carry = 0_u64;
        for (sw, ((&cur, out_word), prev_word)) in src_row
            .iter()
            .zip(out_row.iter_mut())
            .zip(prev_row.iter_mut())
            .enumerate()
        {
            let shifted_right = (cur << 1) | carry;
            carry = cur >> 63;
            let mut horiz = cur | shifted_right;
            if sw + 1 == rs {
                horiz &= last_mask;
            }
            *out_word = horiz | *prev_word;
            *prev_word = horiz;
        }
    }
}

/// Exact separable 2D Chebyshev (`L_inf` radius `pad`) morphological dilation on `BitImage`.
///
/// Runs in `O(W * H + (W / 64) * H * log2(pad))` time instead of `O(W * H * pad^2)`, eliminating
/// quadratic blowup when `padding = 128` on large `4096 x 4096` charts while staying bit-identical.
#[cfg(any(kani, test))]
pub(crate) fn dilate_chebyshev(src: &BitImage, pad: u32) -> BitImage {
    if pad == 0 || src.width == 0 || src.height == 0 {
        return src.clone();
    }
    let mut horiz = BitImage::new(0, 0);
    let mut out = BitImage::new(0, 0);
    let mut right_row = Vec::new();
    let mut left_row = Vec::new();
    let mut tmp_row = Vec::new();
    let mut down = Vec::new();
    let mut up = Vec::new();
    dilate_chebyshev_into(
        src,
        pad,
        &mut horiz,
        &mut out,
        &mut right_row,
        &mut left_row,
        &mut tmp_row,
        &mut down,
        &mut up,
    );
    out
}

#[allow(clippy::too_many_arguments)]
fn dilate_chebyshev_into(
    src: &BitImage,
    pad: u32,
    horiz: &mut BitImage,
    out: &mut BitImage,
    right_row: &mut Vec<u64>,
    left_row: &mut Vec<u64>,
    tmp_row: &mut Vec<u64>,
    down: &mut Vec<u64>,
    up: &mut Vec<u64>,
) {
    let (w, h, rs) = (src.width, src.height, src.row_stride as usize);
    if pad == 0 || w == 0 || h == 0 || rs == 0 {
        out.reset_zero(w, h);
        let n = out.words.len().min(src.words.len());
        out.words[..n].copy_from_slice(&src.words[..n]);
        return;
    }
    let hu = h as usize;
    let tail_bits = w & 63;
    let last_mask = if tail_bits == 0 {
        u64::MAX
    } else {
        (1_u64 << tail_bits) - 1
    };
    let target_len = (pad as usize) + 1;

    horiz.reset_zero(w, h);
    for buf in [&mut *right_row, &mut *left_row, &mut *tmp_row] {
        if buf.len() < rs {
            buf.resize(rs, 0_u64);
        }
    }
    for y in 0..hu {
        let row_off = y * rs;
        let src_row = &src.words[row_off..row_off + rs];
        if src_row.iter().all(|&word| word == 0) {
            continue;
        }
        right_row[..rs].copy_from_slice(src_row);
        left_row[..rs].copy_from_slice(src_row);
        let mut cur_len = 1_usize;
        while cur_len < target_len {
            let step = cur_len.min(target_len - cur_len).min(63);
            let inv = 64 - step;
            tmp_row[..rs].copy_from_slice(&right_row[..rs]);
            let mut carry = 0_u64;
            for (&v, r_word) in tmp_row[..rs].iter().zip(right_row[..rs].iter_mut()) {
                *r_word |= (v << step) | carry;
                carry = v >> inv;
            }
            tmp_row[..rs].copy_from_slice(&left_row[..rs]);
            let mut borrow = 0_u64;
            for (&v, l_word) in tmp_row[..rs]
                .iter()
                .rev()
                .zip(left_row[..rs].iter_mut().rev())
            {
                *l_word |= (v >> step) | borrow;
                borrow = v << inv;
            }
            cur_len += step;
        }
        let dst_row = &mut horiz.words[row_off..row_off + rs];
        for (sw, ((&rw, &lw), dst_w)) in right_row[..rs]
            .iter()
            .zip(left_row[..rs].iter())
            .zip(dst_row.iter_mut())
            .enumerate()
        {
            *dst_w = if sw + 1 == rs {
                (rw | lw) & last_mask
            } else {
                rw | lw
            };
        }
    }

    out.reset_zero(w, h);
    for buf in [&mut *down, &mut *up] {
        if buf.len() < hu {
            buf.resize(hu, 0_u64);
        }
    }
    for wx in 0..rs {
        let mut any = false;
        for (y, (d_slot, u_slot)) in down[..hu].iter_mut().zip(up[..hu].iter_mut()).enumerate() {
            let v = horiz.words[y * rs + wx];
            *d_slot = v;
            *u_slot = v;
            any |= v != 0;
        }
        if !any {
            continue;
        }
        let mut cur_len = 1_usize;
        while cur_len < target_len {
            let step = cur_len.min(target_len - cur_len);
            for y in (step..hu).rev() {
                down[y] |= down[y - step];
            }
            for y in 0..hu.saturating_sub(step) {
                up[y] |= up[y + step];
            }
            cur_len += step;
        }
        for (y, (&dv, &uv)) in down[..hu].iter().zip(up[..hu].iter()).enumerate() {
            out.words[y * rs + wx] = dv | uv;
        }
    }
}

/// Conservative 2D triangle-box overlap rasterizer ensuring every texel touched by a triangle is marked.
#[allow(clippy::too_many_lines)]
fn rasterize_triangle_conservative(img: &mut BitImage, a: Vec2, b: Vec2, c: Vec2) -> bool {
    if img.width() == 0 || img.height() == 0 {
        return false;
    }
    let min_p = a.min(b).min(c).max(Vec2::ZERO);
    let max_p = a.max(b).max(c);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let x0 = (libm::floorf(min_p.x) as u32).min(img.width() - 1);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let y0 = (libm::floorf(min_p.y) as u32).min(img.height() - 1);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let x1 = (libm::floorf(max_p.x) as u32).min(img.width() - 1);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let y1 = (libm::floorf(max_p.y) as u32).min(img.height() - 1);

    let e0 = b - a;
    let e1 = c - b;
    let e2 = a - c;
    let edges = [e0, e1, e2];
    let area2 = e0.x * (c.y - a.y) - e0.y * (c.x - a.x);
    let sign = if area2 >= 0.0 { 1.0_f32 } else { -1.0_f32 };

    if x1 - x0 <= 16 {
        let mut marked = false;
        for py in y0..=y1 {
            #[allow(clippy::cast_precision_loss)]
            let py_f = py as f32;
            let py1_f = py_f + 1.0;
            for px in x0..=x1 {
                #[allow(clippy::cast_precision_loss)]
                let px_f = px as f32;
                if tri_overlaps_texel_box(
                    a,
                    b,
                    c,
                    edges,
                    sign,
                    Vec2::new(px_f, py_f),
                    Vec2::new(px_f + 1.0, py1_f),
                ) {
                    img.set(px, py);
                    marked = true;
                }
            }
        }
        return marked;
    }

    let verts = [a, b, c];
    let mut vx = [0.0_f64; 3];
    let mut vy = [0.0_f64; 3];
    let mut nx = [0.0_f64; 3];
    let mut ny = [0.0_f64; 3];
    for i in 0..3 {
        let es = edges[i] * sign;
        vx[i] = f64::from(verts[i].x);
        vy[i] = f64::from(verts[i].y);
        nx[i] = f64::from(-es.y);
        ny[i] = f64::from(es.x);
    }
    let x0_f64 = f64::from(x0);
    let x1_f64 = f64::from(x1);

    let mut marked = false;
    'scanline: for py in y0..=y1 {
        let mut rx0 = x0;
        let mut rx1 = x1;
        let py_f64 = f64::from(py);
        let py1_f64 = py_f64 + 1.0;

        for i in 0..3 {
            let best_y = if ny[i] >= 0.0 { py1_f64 } else { py_f64 };
            let dy_term = (best_y - vy[i]) * ny[i] + 1.0e-5;
            if nx[i] > 1.0e-4 {
                let lo = libm::floor(vx[i] - (dy_term / nx[i]) - 3.0);
                if lo > x1_f64 {
                    continue 'scanline;
                }
                if lo > f64::from(rx0) {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    {
                        rx0 = lo as u32;
                    }
                }
            } else if nx[i] < -1.0e-4 {
                let hi = libm::ceil(vx[i] - (dy_term / nx[i]) + 2.0);
                if hi < x0_f64 {
                    continue 'scanline;
                }
                if hi < f64::from(rx1) {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    {
                        rx1 = hi as u32;
                    }
                }
            } else {
                let best_x = if nx[i] >= 0.0 { x1_f64 + 1.0 } else { x0_f64 };
                if (best_x - vx[i]) * nx[i] + dy_term < -1.0e-4 {
                    continue 'scanline;
                }
            }
        }
        if rx0 > rx1 {
            continue;
        }
        #[allow(clippy::cast_precision_loss)]
        let py_f = py as f32;
        let py1_f = py_f + 1.0;
        while rx0 <= rx1 {
            #[allow(clippy::cast_precision_loss)]
            let px_f = rx0 as f32;
            if tri_overlaps_texel_box(
                a,
                b,
                c,
                edges,
                sign,
                Vec2::new(px_f, py_f),
                Vec2::new(px_f + 1.0, py1_f),
            ) {
                break;
            }
            rx0 += 1;
        }
        if rx0 > rx1 {
            continue;
        }
        while rx1 > rx0 {
            #[allow(clippy::cast_precision_loss)]
            let px_f = rx1 as f32;
            if tri_overlaps_texel_box(
                a,
                b,
                c,
                edges,
                sign,
                Vec2::new(px_f, py_f),
                Vec2::new(px_f + 1.0, py1_f),
            ) {
                break;
            }
            rx1 -= 1;
        }
        img.set_span(py, rx0, rx1);
        marked = true;
    }
    marked
}

#[inline]
fn tri_overlaps_texel_box(
    a: Vec2,
    b: Vec2,
    c: Vec2,
    edges: [Vec2; 3],
    sign: f32,
    box_min: Vec2,
    box_max: Vec2,
) -> bool {
    let verts = [a, b, c];
    for i in 0..3 {
        let e = edges[i] * sign;
        // Outward normal is `(e.y, -e.x)`; inward normal is `(-e.y, e.x)`
        let n_in = Vec2::new(-e.y, e.x);
        let best_corner = Vec2::new(
            if n_in.x >= 0.0 { box_max.x } else { box_min.x },
            if n_in.y >= 0.0 { box_max.y } else { box_min.y },
        );
        if (best_corner - verts[i]).dot(n_in) < -1.0e-5 {
            return false;
        }
    }
    true
}

fn compute_uv_max(uvs: &[[Vec2; 3]]) -> Vec2 {
    let mut m = Vec2::ZERO;
    for tri in uvs {
        for &v in tri {
            m = m.max(v);
        }
    }
    m
}

fn normalize_uvs_to_origin(uvs: &mut [[Vec2; 3]]) {
    let mut min_p = Vec2::splat(f32::INFINITY);
    for tri in uvs.iter() {
        for &v in tri {
            min_p = min_p.min(v);
        }
    }
    if min_p.is_finite() {
        for tri in uvs.iter_mut() {
            for v in tri.iter_mut() {
                *v -= min_p;
            }
        }
    }
}

/// Computes the 2D monotone-chain convex hull and rotates `uvs` to minimize bounding-box area.
#[allow(dead_code)]
pub(crate) fn align_chart_to_min_bbox(uvs: &mut [[Vec2; 3]]) {
    let mut pts = Vec::new();
    let mut hull = Vec::new();
    align_chart_to_min_bbox_with_scratch(uvs, &mut pts, &mut hull);
}

fn align_chart_to_min_bbox_with_scratch(
    uvs: &mut [[Vec2; 3]],
    pts: &mut Vec<Vec2>,
    hull: &mut Vec<Vec2>,
) {
    pts.clear();
    pts.reserve(uvs.len() * 3);
    for tri in uvs.iter() {
        pts.extend_from_slice(tri);
    }
    if pts.len() < 3 {
        normalize_uvs_to_origin(uvs);
        return;
    }

    pts.sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));
    pts.dedup_by(|a, b| a.distance_squared(*b) <= 1.0e-12);
    if pts.len() < 2 {
        normalize_uvs_to_origin(uvs);
        return;
    }

    let cross = |o: Vec2, a: Vec2, b: Vec2| -> f32 {
        (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
    };

    hull.clear();
    hull.reserve(pts.len() * 2);
    for &p in pts.iter() {
        while hull.len() >= 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0 {
            hull.pop();
        }
        hull.push(p);
    }
    let lower_len = hull.len();
    for &p in pts.iter().rev().skip(1) {
        while hull.len() > lower_len && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0
        {
            hull.pop();
        }
        hull.push(p);
    }
    if hull.len() > 1 {
        hull.pop();
    }

    let mut best_cos = 1.0_f32;
    let mut best_sin = 0.0_f32;
    let mut best_area = f32::INFINITY;

    for i in 0..hull.len() {
        let p0 = hull[i];
        let p1 = hull[(i + 1) % hull.len()];
        let edge = p1 - p0;
        let len = edge.length();
        if len <= 1.0e-8 {
            continue;
        }
        let cos_a = edge.x / len;
        let sin_a = -edge.y / len;

        let mut min_r = Vec2::splat(f32::INFINITY);
        let mut max_r = Vec2::splat(f32::NEG_INFINITY);
        for &hp in hull.iter() {
            let rx = hp.x * cos_a - hp.y * sin_a;
            let ry = hp.x * sin_a + hp.y * cos_a;
            min_r = min_r.min(Vec2::new(rx, ry));
            max_r = max_r.max(Vec2::new(rx, ry));
        }
        let ext = max_r - min_r;
        let area = ext.x * ext.y;
        if area < best_area {
            best_area = area;
            if ext.x >= ext.y {
                best_cos = cos_a;
                best_sin = sin_a;
            } else {
                // Rotate an additional +90 deg so width >= height
                best_cos = -sin_a;
                best_sin = cos_a;
            }
        }
    }

    let mut min_p = Vec2::splat(f32::INFINITY);
    for tri in uvs.iter_mut() {
        for v in tri.iter_mut() {
            let rx = v.x * best_cos - v.y * best_sin;
            let ry = v.x * best_sin + v.y * best_cos;
            *v = Vec2::new(rx, ry);
            min_p = min_p.min(*v);
        }
    }
    if min_p.is_finite() {
        for tri in uvs.iter_mut() {
            for v in tri.iter_mut() {
                *v -= min_p;
            }
        }
    }
}

fn build_unassigned_only_mesh(im: &InternalMesh) -> Mesh {
    let num_tris = im.num_tris();
    let mut vertices: Vec<Vertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::with_capacity(num_tris * 3);
    let mut unass_map: HashMap<u32, u32, FxBuildHasher> =
        HashMap::with_capacity_and_hasher(num_tris, FxBuildHasher);

    for &[a, b, c] in &im.tri_orig_verts {
        for orig in [a, b, c] {
            let vid = *unass_map.entry(orig).or_insert_with(|| {
                #[allow(clippy::cast_possible_truncation)]
                let id = vertices.len() as u32;
                vertices.push(Vertex {
                    atlas_index: -1,
                    chart_index: -1,
                    uv: [0.0, 0.0],
                    xref: orig,
                });
                id
            });
            indices.push(vid);
        }
    }

    Mesh {
        charts: Vec::new(),
        indices,
        vertices,
    }
}

#[allow(clippy::too_many_lines)]
fn build_output_meshes(
    internal_meshes: &[InternalMesh],
    param_charts: &[FlatParamChart],
    param_faces: &[u32],
    placements: &[Placement],
    uv_arena: &[[Vec2; 3]],
) -> Vec<Mesh> {
    // Group global chart indices per input mesh (flat CSR avoiding per-mesh Vec allocs when len==1)
    let mut mesh_chart_counts: Vec<usize> = vec![0; internal_meshes.len()];
    for pc in param_charts {
        let mi = pc.mesh_index as usize;
        if mi < mesh_chart_counts.len() {
            mesh_chart_counts[mi] += 1;
        }
    }
    let mut mesh_chart_offsets: Vec<usize> = Vec::with_capacity(internal_meshes.len() + 1);
    let mut acc = 0_usize;
    mesh_chart_offsets.push(0);
    for &c in &mesh_chart_counts {
        acc += c;
        mesh_chart_offsets.push(acc);
    }
    let mut flat_charts: Vec<usize> = vec![0; acc];
    let mut cursors = mesh_chart_offsets[..internal_meshes.len()].to_vec();
    for (global_ci, pc) in param_charts.iter().enumerate() {
        let mi = pc.mesh_index as usize;
        if mi < cursors.len() {
            let slot = cursors[mi];
            flat_charts[slot] = global_ci;
            cursors[mi] = slot + 1;
        }
    }

    let mut out_meshes = Vec::with_capacity(internal_meshes.len());
    for (mi, im) in internal_meshes.iter().enumerate() {
        debug_assert!(im
            .tri_orig_verts
            .iter()
            .flatten()
            .all(|&v| v < im.input_vertex_count));
        let num_tris = im.num_tris();
        let chart_slice = &flat_charts[mesh_chart_offsets[mi]..mesh_chart_offsets[mi + 1]];
        let mut mesh_charts: Vec<Chart> = Vec::with_capacity(chart_slice.len());
        let mut vertices: Vec<Vertex> = Vec::with_capacity(num_tris * 2);
        let mut indices: Vec<u32> = vec![u32::MAX; num_tris * 3];
        // Tiny reused per-chart dedup map (`(orig_xref, quant_u, quant_v) -> out_vid`).
        let mut chart_dedup: HashMap<(u32, i32, i32), u32, FxBuildHasher> =
            HashMap::with_hasher(FxBuildHasher);

        for &global_ci in chart_slice {
            let pc = &param_charts[global_ci];
            let pl = &placements[global_ci];
            let uv_start = pc.face_start;
            let f_slice =
                &param_faces[(pc.face_start as usize)..((pc.face_start + pc.face_len) as usize)];
            chart_dedup.clear();

            for (fi, &f) in f_slice.iter().enumerate() {
                let t = f as usize;
                if t >= num_tris {
                    continue;
                }
                let orig_tri = im.tri_orig_verts[t];
                let uv_tri = uv_arena[(uv_start as usize) + fi];
                for corner in 0..3 {
                    let orig_v = orig_tri[corner];
                    let uv = uv_tri[corner];
                    #[allow(clippy::cast_possible_truncation)]
                    let qu = libm::roundf(uv.x * 16_384.0) as i32;
                    #[allow(clippy::cast_possible_truncation)]
                    let qv = libm::roundf(uv.y * 16_384.0) as i32;
                    let key = (orig_v, qu, qv);
                    let out_vid = *chart_dedup.entry(key).or_insert_with(|| {
                        #[allow(clippy::cast_possible_truncation)]
                        let id = vertices.len() as u32;
                        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                        vertices.push(Vertex {
                            atlas_index: pl.atlas_index as i32,
                            chart_index: global_ci as i32,
                            uv: [uv.x, uv.y],
                            xref: orig_v,
                        });
                        id
                    });
                    indices[t * 3 + corner] = out_vid;
                }
            }

            mesh_charts.push(Chart {
                faces: f_slice.to_vec(),
                atlas_index: pl.atlas_index,
                chart_type: pc.chart_type,
                material: pc.material,
            });
        }

        // Fill any ignored or zero-area triangles (left with `u32::MAX` sentinel).
        let mut unass_dedup: Option<HashMap<u32, u32, FxBuildHasher>> = None;
        for (t, &orig_tri) in im.tri_orig_verts.iter().enumerate() {
            if indices[t * 3] == u32::MAX {
                let map = unass_dedup.get_or_insert_with(|| HashMap::with_hasher(FxBuildHasher));
                for (corner, &orig_v) in orig_tri.iter().enumerate() {
                    let out_vid = *map.entry(orig_v).or_insert_with(|| {
                        #[allow(clippy::cast_possible_truncation)]
                        let id = vertices.len() as u32;
                        let ignored_chart_idx = -1_i32;
                        vertices.push(Vertex {
                            atlas_index: -1,
                            chart_index: ignored_chart_idx,
                            uv: [0.0, 0.0],
                            xref: orig_v,
                        });
                        id
                    });
                    indices[t * 3 + corner] = out_vid;
                }
            }
        }

        out_meshes.push(Mesh {
            charts: mesh_charts,
            indices,
            vertices,
        });
    }

    out_meshes
}

#[cfg(test)]
mod scanline_raster_parity_tests {
    use super::*;

    fn rasterize_naive_ref(img: &mut BitImage, a: Vec2, b: Vec2, c: Vec2) -> bool {
        let min_p = a.min(b).min(c).max(Vec2::ZERO);
        let max_p = a.max(b).max(c);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let x0 = (libm::floorf(min_p.x) as u32).min(img.width().saturating_sub(1));
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let y0 = (libm::floorf(min_p.y) as u32).min(img.height().saturating_sub(1));
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let x1 = (libm::floorf(max_p.x) as u32).min(img.width().saturating_sub(1));
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let y1 = (libm::floorf(max_p.y) as u32).min(img.height().saturating_sub(1));
        let e0 = b - a;
        let e1 = c - b;
        let e2 = a - c;
        let area2 = e0.x * (c.y - a.y) - e0.y * (c.x - a.x);
        let sign = if area2 >= 0.0 { 1.0_f32 } else { -1.0_f32 };
        let mut marked = false;
        for py in y0..=y1 {
            for px in x0..=x1 {
                #[allow(clippy::cast_precision_loss)]
                let box_min = Vec2::new(px as f32, py as f32);
                let box_max = box_min + Vec2::ONE;
                if tri_overlaps_texel_box(a, b, c, [e0, e1, e2], sign, box_min, box_max) {
                    img.set(px, py);
                    marked = true;
                }
            }
        }
        marked
    }

    #[test]
    fn scanline_interval_rasterizer_is_bit_exact_with_naive_aabb_across_1000_triangles() {
        let mut rng = KissRng::new();
        let (grid, tri_count, huge_dim, huge_count) = if cfg!(miri) {
            (64_u32, 15_u32, 128_u32, 3_u32)
        } else {
            (256_u32, 1000_u32, 4096_u32, 120_u32)
        };
        #[allow(clippy::cast_precision_loss)]
        let grid_f = (grid as f32) - 0.01;
        let mut fast_img = BitImage::new(grid, grid);
        let mut ref_img = BitImage::new(grid, grid);
        for t in 0..tri_count {
            fast_img.reset_zero(grid, grid);
            ref_img.reset_zero(grid, grid);
            let rf = |r: &mut KissRng| -> f32 {
                #[allow(clippy::cast_precision_loss)]
                {
                    ((r.next_u32() & 0xFFFF) as f32) * (grid_f / 65535.0)
                }
            };
            let (a, b, c) = match t % 5 {
                0 => (
                    Vec2::new(0.01, 0.02),
                    Vec2::new(grid_f - 0.09, grid_f - 0.19),
                    Vec2::new(0.03, 0.09),
                ),
                1 => {
                    let y = rf(&mut rng);
                    (
                        Vec2::new(2.3, y),
                        Vec2::new(grid_f - 5.29, y + 1.0e-4),
                        Vec2::new(grid_f * 0.47, y + 0.4),
                    )
                }
                _ => (
                    Vec2::new(rf(&mut rng), rf(&mut rng)),
                    Vec2::new(rf(&mut rng), rf(&mut rng)),
                    Vec2::new(rf(&mut rng), rf(&mut rng)),
                ),
            };
            let m_fast = rasterize_triangle_conservative(&mut fast_img, a, b, c);
            let m_ref = rasterize_naive_ref(&mut ref_img, a, b, c);
            assert_eq!(m_fast, m_ref, "marked mismatch on tri {t}");
            assert_eq!(
                fast_img.words, ref_img.words,
                "bitmask mismatch on tri {t}: {a:?} {b:?} {c:?}"
            );
        }

        // Verify skinny diagonal triangles complete instantaneously
        let mut huge = BitImage::new(huge_dim, huge_dim);
        #[allow(clippy::cast_precision_loss)]
        let huge_max = (huge_dim as f32) - 0.5;
        for k in 0..huge_count {
            #[allow(clippy::cast_precision_loss)]
            let off = (k as f32) * 0.25;
            let ok = rasterize_triangle_conservative(
                &mut huge,
                Vec2::new(0.1, 0.1 + off),
                Vec2::new(huge_max, huge_max - 0.3),
                Vec2::new(0.4 + off, 0.2),
            );
            assert!(ok);
        }
    }
}
