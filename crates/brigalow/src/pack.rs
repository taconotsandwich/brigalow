//! Public `#![no_std]` + `alloc` atlas packing primitives: `KissRng`, 4x4 block alignment,
//! power-of-two helpers, and 64-bit word-packed `BitImage` occupancy bitmaps.

use alloc::vec;
use alloc::vec::Vec;
#[cfg(test)]
use glam::Vec2;

use crate::types::Mesh;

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

    /// Returns a deterministic value in `0..=range`, returning `0` without advancing state when
    /// `range == 0` (exact match to `xatlas::internal::KISSRng::getRange`).
    #[inline]
    pub fn get_range(&mut self, range: u32) -> u32 {
        if range == 0 {
            return 0;
        }
        self.next_u32() % (range + 1)
    }

    /// Advances state by exact `n` calls to [`Self::next_u32`] using precomputed linear constants.
    #[inline]
    fn skip_with_constants(
        &mut self,
        n: u32,
        lcg_a: u32,
        lcg_b: u32,
        xorshift_cols: &[u32; 32],
        mwc_mult: u64,
    ) {
        const MWC_MOD: u128 = 698_769_069_u128 * (1_u128 << 32) - 1;
        let s = u128::from(self.z) + (u128::from(self.c) << 32);
        if s == 0 || s >= MWC_MOD {
            for _ in 0..n {
                let _ = self.next_u32();
            }
            return;
        }
        self.x = lcg_a.wrapping_mul(self.x).wrapping_add(lcg_b);
        let mut y_out = 0_u32;
        let mut y_in = self.y;
        while y_in != 0 {
            let bit = y_in.trailing_zeros() as usize;
            y_out ^= xorshift_cols[bit];
            y_in &= y_in - 1;
        }
        self.y = y_out;
        let sn = (s * u128::from(mwc_mult)) % MWC_MOD;
        #[allow(clippy::cast_possible_truncation)]
        {
            self.z = sn as u32;
            self.c = (sn >> 32) as u32;
        }
    }

    /// Exact O(1) jump equivalent to 8,192 calls to [`Self::next_u32`].
    pub(crate) fn skip_8192(&mut self) {
        const XORSHIFT_8192: [u32; 32] = [
            0xd5d5_e09d,
            0xfa52_93a5,
            0x0b78_4c30,
            0x8dde_7ba2,
            0x73eb_fb94,
            0x30b5_153e,
            0xb90c_e7c4,
            0xc2c2_851d,
            0xe760_2b6f,
            0x9f7a_9d18,
            0x9062_0861,
            0x6c66_6384,
            0x295b_e16b,
            0xcc7e_e3be,
            0x727b_8496,
            0xf621_8816,
            0xdffc_d50a,
            0x5a41_5810,
            0x7816_eda3,
            0x9dcf_6181,
            0x62ac_a594,
            0xa2ab_c1d0,
            0xcc06_0de7,
            0x4bde_9e4a,
            0x1a65_fe12,
            0x3dc7_78a2,
            0xc69e_98c4,
            0xd636_9cc2,
            0x0451_c06b,
            0xe0a6_ee85,
            0x9e60_d8d8,
            0x8edb_d3ad,
        ];
        self.skip_with_constants(
            8192,
            0xf3d0_8001,
            0xa0b0_6000,
            &XORSHIFT_8192,
            0x05cb_8939_fa96_5304,
        );
    }

    /// Exact O(1) jump equivalent to 12,288 calls to [`Self::next_u32`].
    pub(crate) fn skip_12288(&mut self) {
        const XORSHIFT_12288: [u32; 32] = [
            0xf9f0_c520,
            0xbe6a_e7c7,
            0x3629_d078,
            0xb596_d842,
            0x05a9_3416,
            0x214c_1830,
            0xdc74_ecd9,
            0x5930_38f0,
            0x8126_010b,
            0x74d2_5b20,
            0x091d_a62d,
            0x4aef_e816,
            0xf6eb_e230,
            0x6d49_8f3e,
            0x187b_3d19,
            0x6f8c_94e6,
            0xdbbd_828c,
            0x5299_06b4,
            0x7e37_56e4,
            0xcab9_9149,
            0x8869_6765,
            0x5246_1568,
            0xbd09_e171,
            0xdf7b_8852,
            0x4f29_14e0,
            0x88ee_8feb,
            0xaebd_84e3,
            0x308f_e2ce,
            0x29a2_feb7,
            0x3be3_ab5a,
            0x1fea_aefc,
            0x1808_7749,
        ];
        self.skip_with_constants(
            12288,
            0x85b8_c001,
            0xc308_9000,
            &XORSHIFT_12288,
            0x1644_1876_f262_8aad,
        );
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
    #[cfg(test)]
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

#[cfg(any(kani, test))]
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

/// Word-parallel `+1` right, down, and diagonal dilation.
#[cfg(any(kani, test))]
pub(crate) fn dilate_bilinear_word(src: &BitImage) -> BitImage {
    let mut out = BitImage::new(src.width, src.height);
    let mut prev_horiz = Vec::new();
    dilate_bilinear_into(src, &mut out, &mut prev_horiz);
    out
}

#[cfg(any(kani, test))]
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

#[cfg(any(kani, test))]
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
#[cfg(test)]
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

#[cfg(test)]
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

    #[test]
    fn kiss_rng_skip_8192_and_12288_match_stepwise_iteration() {
        let mut r_ref = KissRng::new();
        // Advance to an arbitrary mid-stream state first
        let warmup = if cfg!(miri) { 17 } else { 1337 };
        for _ in 0..warmup {
            let _ = r_ref.next_u32();
        }
        let mut r_skip = r_ref;
        r_skip.skip_8192();
        for _ in 0..8192 {
            let _ = r_ref.next_u32();
        }
        assert_eq!(r_skip, r_ref);

        r_skip.skip_12288();
        for _ in 0..12288 {
            let _ = r_ref.next_u32();
        }
        assert_eq!(r_skip, r_ref);
    }
}
