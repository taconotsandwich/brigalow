//! Exact safe `#![no_std]` + `alloc` port of `xatlas::internal::pack`
//! (`BitImage`, `AtlasImage`, `Chart`, `Atlas::packCharts`, `bilinearExpand`,
//! `findChartLocation_bruteForce`, `findChartLocation_random`, and `BuildOutputMeshes`,
//! `xatlas_st.cpp:1339–1470, 7980–8875, 9560–9860`).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::suboptimal_flops,
    clippy::needless_range_loop,
    dead_code
)]

use alloc::vec;
use alloc::vec::Vec;
use glam::Vec2;

use crate::pack::{KissRng, PackedAtlasResult};
use crate::types::{
    Chart, ChartType, Mesh, PackOptions, Vertex, IMAGE_HAS_CHART_INDEX_BIT, IMAGE_IS_BILINEAR_BIT,
    IMAGE_IS_PADDING_BIT,
};
use crate::xatlas_math::{
    align_i32, ftoi_ceil, next_power_of_two, raster_draw_triangle, square, triangle_area_2d,
    XaBoundingBox2D, XaRadixSort, XaUniformGrid2, K_AREA_EPSILON,
};
use crate::xatlas_param::{XaParamMeshResult, XaUvMeshResult};

/// Internal `xatlas::internal::BitImage` with exact `canBlit` out-of-bounds skip semantics and 8-connected dilation.
#[derive(Clone, Default)]
struct XaBitImage {
    width: u32,
    height: u32,
    row_stride: u32,
    data: Vec<u64>,
}

/// Exact division-free `u32 % d` for all `v: u32` and all `d in 2..=u32::MAX` using pure 64-bit
/// Barrett reduction (`q = (v * floor(2^32 / d)) >> 32`, `r = v - q * d`, `if r >= d { r -= d }`).
#[derive(Copy, Clone)]
struct FastModU64 {
    d: u32,
    m: u64,
}

impl FastModU64 {
    #[inline]
    const fn new(d: u32) -> Self {
        let ds = if d < 2 { 2 } else { d };
        Self {
            d: ds,
            m: (1_u64 << 32) / (ds as u64),
        }
    }

    #[inline]
    const fn rem(self, v: u32) -> u32 {
        let q = ((v as u64) * self.m) >> 32;
        let r = v - (q as u32) * self.d;
        if r >= self.d {
            r - self.d
        } else {
            r
        }
    }
}

/// Compact non-zero word list of a `XaBitImage` for bit-identical, early-reject `can_blit`.
#[derive(Default)]
struct XaSparseBitImage {
    width: u32,
    height: u32,
    /// `true` iff every pixel in `[0..width) x [0..height)` is set (`1`).
    is_solid_rect: bool,
    /// `(y, sw, word)` entries with `word != 0`, ordered to reject collisions in minimal loads.
    words: Vec<(u32, u32, u64)>,
    /// Guaranteed inscribed solid pixel rectangle `(sw, sh)` of all-`1` bits inside this chart.
    /// Any valid placement on a fixed-resolution page must land on an all-`0` `sw x sh` pixel
    /// rectangle; `(0, 0)` disables exact rectangle pre-rejection.
    solid_w: u32,
    solid_h: u32,
}

fn max_consecutive_ones_in_words(words: &[u64]) -> u32 {
    let mut best = 0_u32;
    let mut cur = 0_u32;
    for &w in words {
        if w == u64::MAX {
            cur += 64;
            best = best.max(cur);
        } else if w == 0 {
            cur = 0;
        } else {
            if w.trailing_zeros() == 0 {
                let lo = (!w).trailing_zeros();
                best = best.max(cur + lo);
            }
            let mut rem = w;
            while rem != 0 {
                let shift = rem.trailing_zeros();
                rem >>= shift;
                let run = (!rem).trailing_zeros();
                best = best.max(run);
                if run == 64 {
                    break;
                }
                rem >>= run;
            }
            cur = (!w).leading_zeros();
        }
    }
    best
}

fn compute_solid_pixel_rect(img: &XaBitImage, scratch: &mut Vec<u64>) -> (u32, u32) {
    if img.width < 4 || img.height < 4 {
        return (0, 0);
    }
    let rs = img.row_stride as usize;
    let h = img.height as usize;
    let mut y_top = h;
    let mut y_bot = 0_usize;
    for y in 0..h {
        let row = &img.data[y * rs..(y + 1) * rs];
        if row.iter().any(|&w| w != 0) {
            if y_top == h {
                y_top = y;
            }
            y_bot = y + 1;
        }
    }
    if y_top >= y_bot || (y_bot - y_top) < 4 {
        return (0, 0);
    }
    let span = y_bot - y_top;
    let candidates = [
        (y_top, y_bot),
        (y_top + 1, y_bot.saturating_sub(1)),
        (y_top + span / 8, y_bot - span / 8),
        (y_top + span / 4, y_bot - span / 4),
    ];
    let mut best_sw = 0_u32;
    let mut best_sh = 0_u32;
    let mut best_area = 0_u32;
    scratch.resize(rs, 0_u64);
    for (y0, y1) in candidates {
        if y1 <= y0 || (y1 - y0) < 4 {
            continue;
        }
        scratch.copy_from_slice(&img.data[y0 * rs..(y0 + 1) * rs]);
        for y in (y0 + 1)..y1 {
            let row = &img.data[y * rs..(y + 1) * rs];
            let mut any = 0_u64;
            for sw in 0..rs {
                scratch[sw] &= row[sw];
                any |= scratch[sw];
            }
            if any == 0 {
                break;
            }
        }
        let sw_run = max_consecutive_ones_in_words(scratch);
        if sw_run >= 4 {
            let sh = (y1 - y0) as u32;
            let area = sw_run * sh;
            if area > best_area {
                best_area = area;
                best_sw = sw_run;
                best_sh = sh;
            }
        }
    }
    (best_sw, best_sh)
}

/// Monotonic Pareto frontier of `(sw, sh)` pixel rectangles known not to exist anywhere free on a
/// fixed-resolution `XaBitImage` page. Since occupancy bits are only ever set (never cleared),
/// any future query `(w, h)` with `w >= fw && h >= fh` is provably impossible in O(frontier).
#[derive(Default)]
struct XaNoFreeCache {
    frontier: Vec<(u32, u32)>,
    /// `(sw, sh)` queries known to still have a free rect at `known_free_gen` so repeated
    /// misses on a huge sparse page never re-scan the bitmap until a new chart lands on it.
    known_free_gen: u32,
    known_free: Vec<(u32, u32)>,
}

impl XaNoFreeCache {
    #[inline]
    fn on_page_modified(&mut self) {
        self.known_free_gen = self.known_free_gen.wrapping_add(1);
        self.known_free.clear();
    }

    #[inline]
    fn is_ruled_out(&self, sw: u32, sh: u32) -> bool {
        self.frontier.iter().any(|&(fw, fh)| sw >= fw && sh >= fh)
    }

    #[inline]
    fn is_known_free(&self, sw: u32, sh: u32) -> bool {
        self.known_free.iter().any(|&(kw, kh)| sw <= kw && sh <= kh)
    }

    fn record_impossible(&mut self, sw: u32, sh: u32) {
        if self.is_ruled_out(sw, sh) {
            return;
        }
        self.frontier.retain(|&(ow, oh)| !(ow >= sw && oh >= sh));
        self.frontier.push((sw, sh));
    }

    fn record_free(&mut self, sw: u32, sh: u32) {
        if self.is_known_free(sw, sh) {
            return;
        }
        self.known_free.retain(|&(kw, kh)| !(kw <= sw && kh <= sh));
        self.known_free.push((sw, sh));
    }
}

fn is_full_solid_rect(img: &XaBitImage) -> bool {
    if img.width == 0 || img.height == 0 {
        return false;
    }
    let rs = img.row_stride as usize;
    let rem = img.width & 63;
    let tail_mask = if rem == 0 {
        u64::MAX
    } else {
        (1_u64 << rem) - 1
    };
    for y in 0..(img.height as usize) {
        let row = &img.data[y * rs..(y + 1) * rs];
        for sw in 0..(rs - 1) {
            if row[sw] != u64::MAX {
                return false;
            }
        }
        if row[rs - 1] != tail_mask {
            return false;
        }
    }
    true
}

impl XaSparseBitImage {
    fn load_bit_image(&mut self, img: &XaBitImage, compute_solid: bool, scratch: &mut Vec<u64>) {
        self.width = img.width;
        self.height = img.height;
        self.words.clear();
        if is_full_solid_rect(img) {
            self.is_solid_rect = true;
            if compute_solid && img.width >= 4 && img.height >= 4 {
                self.solid_w = img.width;
                self.solid_h = img.height;
            } else {
                self.solid_w = 0;
                self.solid_h = 0;
            }
            return;
        }
        self.is_solid_rect = false;
        if compute_solid {
            let (sw, sh) = compute_solid_pixel_rect(img, scratch);
            self.solid_w = sw;
            self.solid_h = sh;
        } else {
            self.solid_w = 0;
            self.solid_h = 0;
        }
        let rs = img.row_stride as usize;
        for y in 0..img.height {
            let row = (y as usize) * rs;
            for sw in 0..rs {
                let w = img.data[row + sw];
                if w != 0 {
                    self.words.push((y, sw as u32, w));
                }
            }
        }
        let n = self.words.len();
        if n > 2 {
            // Put center word first, then bottom word, then top word for fast O(1) collision rejection
            // without any heap allocations.
            self.words.swap(0, n / 2);
            self.words.swap(1, n - 1);
            if n > 4 {
                self.words.swap(2, n / 4);
                self.words.swap(3, (3 * n) / 4);
            }
        }
    }
}

impl XaBitImage {
    fn new(w: u32, h: u32) -> Self {
        let rs = (w + 63) >> 6;
        // Allocate +2 trailing zero words so branchless 2-word and 3-word solid collision checks
        // stay strictly in-bounds even on the final word of the final row (where unused masks == 0).
        Self {
            width: w,
            height: h,
            row_stride: rs,
            data: vec![0_u64; (rs as usize) * (h as usize) + 2],
        }
    }

    fn copy_to(&self, other: &mut Self) {
        other.width = self.width;
        other.height = self.height;
        other.row_stride = self.row_stride;
        other.data.clear();
        other.data.extend_from_slice(&self.data);
    }

    fn resize(&mut self, w: u32, h: u32, discard: bool) {
        let rs = (w + 63) >> 6;
        let needed = (rs as usize) * (h as usize) + 2;
        if discard {
            self.data.resize(needed, 0_u64);
            self.data[..needed].fill(0_u64);
        } else {
            let mut tmp = vec![0_u64; needed];
            if rs == self.row_stride {
                let copy_rows = self.height.min(h) as usize;
                let n = (self.row_stride as usize) * copy_rows;
                tmp[..n].copy_from_slice(&self.data[..n]);
            } else if self.width > 0 && self.height > 0 {
                let copy_rows = self.height.min(h) as usize;
                let copy_words = rs.min(self.row_stride) as usize;
                for y in 0..copy_rows {
                    let src_off = y * (self.row_stride as usize);
                    let dst_off = y * (rs as usize);
                    tmp[dst_off..dst_off + copy_words]
                        .copy_from_slice(&self.data[src_off..src_off + copy_words]);
                }
            }
            self.data = tmp;
        }
        self.width = w;
        self.height = h;
        self.row_stride = rs;
    }

    #[inline]
    fn get(&self, x: u32, y: u32) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }
        let idx = ((x >> 6) + y * self.row_stride) as usize;
        (self.data[idx] & (1_u64 << (x & 63))) != 0
    }

    #[inline]
    fn set(&mut self, x: u32, y: u32) {
        if x < self.width && y < self.height {
            let idx = ((x >> 6) + y * self.row_stride) as usize;
            self.data[idx] |= 1_u64 << (x & 63);
        }
    }

    /// Exact bit-parallel check for whether `self` contains at least one `req_w x req_h`
    /// all-zero pixel rectangle inside `[0..self.width) x [0..self.height)`.
    fn has_free_rect(&self, req_w: u32, req_h: u32, h_scratch: &mut Vec<u64>) -> bool {
        if req_w == 0 || req_h == 0 {
            return true;
        }
        if req_w > self.width || req_h > self.height {
            return false;
        }
        let rs = self.row_stride as usize;
        let ch = self.height as usize;
        let rw = req_w as usize;
        let rh = req_h as usize;
        let rem = self.width & 63;
        let oob_mask = if rem == 0 {
            0_u64
        } else {
            !((1_u64 << rem) - 1)
        };
        h_scratch.resize(ch * rs, 0_u64);

        let mut streak = 0_usize;
        for y in 0..ch {
            let src = &self.data[y * rs..(y + 1) * rs];
            let dst_off = y * rs;
            let dst = &mut h_scratch[dst_off..dst_off + rs];
            dst.copy_from_slice(src);
            if oob_mask != 0 {
                dst[rs - 1] |= oob_mask;
            }

            let mut cur_len = 1_usize;
            while cur_len < rw {
                let step = cur_len.min(rw - cur_len).min(63);
                let inv = 64 - step;
                for sw in 0..rs {
                    let next_w = if sw + 1 < rs { dst[sw + 1] } else { u64::MAX };
                    dst[sw] |= (dst[sw] >> step) | (next_w << inv);
                }
                cur_len += step;
            }

            let mut row_full = true;
            for sw in 0..rs {
                if dst[sw] != u64::MAX {
                    row_full = false;
                    break;
                }
            }
            if row_full {
                streak = 0;
                continue;
            }
            streak += 1;
            if streak >= rh {
                let y_start = y + 1 - rh;
                for sw in 0..rs {
                    let mut acc = 0_u64;
                    for yy in y_start..=y {
                        acc |= h_scratch[yy * rs + sw];
                        if acc == u64::MAX {
                            break;
                        }
                    }
                    if acc != u64::MAX {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Branchless in-bounds collision check for solid rectangles with `1 <= cw <= 64` and
    /// `offset_x + cw <= self.width`, `offset_y + ch <= self.height`.
    #[inline]
    fn can_blit_solid_u64_inbounds(
        &self,
        row_mask: u64,
        ch: u32,
        offset_x: u32,
        offset_y: u32,
    ) -> bool {
        let self_rs = self.row_stride as usize;
        let data = self.data.as_slice();
        let bit_off = offset_x & 63;
        let shifted = u128::from(row_mask) << bit_off;
        let lo = shifted as u64;
        let hi = (shifted >> 64) as u64;
        let base = (offset_y as usize) * self_rs + ((offset_x >> 6) as usize);
        let rows = ch as usize;

        // Check center row first: rejects ~95%+ of overlapping probes in a single pair load (`ldp`).
        let mid_idx = base + (rows >> 1) * self_rs;
        if ((data[mid_idx] & lo) | (data[mid_idx + 1] & hi)) != 0 {
            return false;
        }
        // Check first and last rows next.
        let last_idx = base + (rows - 1) * self_rs;
        if (((data[base] | data[last_idx]) & lo) | ((data[base + 1] | data[last_idx + 1]) & hi))
            != 0
        {
            return false;
        }
        // Check interior rows 4 at a time.
        let mut idx = base + self_rs;
        let mut y = 1_usize;
        let limit = rows.saturating_sub(1);
        while y + 4 <= limit {
            let i1 = idx + self_rs;
            let i2 = i1 + self_rs;
            let i3 = i2 + self_rs;
            let acc_lo = data[idx] | data[i1] | data[i2] | data[i3];
            let acc_hi = data[idx + 1] | data[i1 + 1] | data[i2 + 1] | data[i3 + 1];
            if ((acc_lo & lo) | (acc_hi & hi)) != 0 {
                return false;
            }
            idx = i3 + self_rs;
            y += 4;
        }
        while y < limit {
            if ((data[idx] & lo) | (data[idx + 1] & hi)) != 0 {
                return false;
            }
            idx += self_rs;
            y += 1;
        }
        true
    }

    /// Branchless in-bounds collision check for solid rectangles with `1 <= cw <= 128` and
    /// `offset_x + cw <= self.width`, `offset_y + ch <= self.height`.
    #[inline]
    fn can_blit_solid_u128_inbounds(&self, cw: u32, ch: u32, offset_x: u32, offset_y: u32) -> bool {
        let self_rs = self.row_stride as usize;
        let data = self.data.as_slice();
        let bit_off = offset_x & 63;
        let lo = (if cw >= 64 {
            u64::MAX
        } else {
            (1_u64 << cw) - 1
        }) << bit_off;
        let rem = cw.saturating_sub(64 - bit_off);
        let mid_m = if rem == 0 {
            0_u64
        } else if rem >= 64 {
            u64::MAX
        } else {
            (1_u64 << rem) - 1
        };
        let hi = if rem <= 64 {
            0_u64
        } else {
            (1_u64 << (rem - 64)) - 1
        };
        let base = (offset_y as usize) * self_rs + ((offset_x >> 6) as usize);
        let rows = ch as usize;

        let mid_idx = base + (rows >> 1) * self_rs;
        if ((data[mid_idx] & lo) | (data[mid_idx + 1] & mid_m) | (data[mid_idx + 2] & hi)) != 0 {
            return false;
        }
        let last_idx = base + (rows - 1) * self_rs;
        if (((data[base] | data[last_idx]) & lo)
            | ((data[base + 1] | data[last_idx + 1]) & mid_m)
            | ((data[base + 2] | data[last_idx + 2]) & hi))
            != 0
        {
            return false;
        }
        let mut idx = base + self_rs;
        let mut y = 1_usize;
        let limit = rows.saturating_sub(1);
        while y + 4 <= limit {
            let i1 = idx + self_rs;
            let i2 = i1 + self_rs;
            let i3 = i2 + self_rs;
            let a0 = data[idx] | data[i1] | data[i2] | data[i3];
            let a1 = data[idx + 1] | data[i1 + 1] | data[i2 + 1] | data[i3 + 1];
            let a2 = data[idx + 2] | data[i1 + 2] | data[i2 + 2] | data[i3 + 2];
            if ((a0 & lo) | (a1 & mid_m) | (a2 & hi)) != 0 {
                return false;
            }
            idx = i3 + self_rs;
            y += 4;
        }
        while y < limit {
            if ((data[idx] & lo) | (data[idx + 1] & mid_m) | (data[idx + 2] & hi)) != 0 {
                return false;
            }
            idx += self_rs;
            y += 1;
        }
        true
    }

    /// Fast-path bit-identical collision test for solid rectangular charts (`all bits 1 in 0..w x 0..h`).
    #[inline]
    fn can_blit_solid_rect(&self, cw: u32, ch: u32, offset_x: u32, offset_y: u32) -> bool {
        let self_w = self.width;
        let self_h = self.height;
        if offset_x >= self_w || offset_y >= self_h || cw == 0 || ch == 0 {
            return true;
        }
        let end_x = offset_x.saturating_add(cw).min(self_w);
        let end_y = offset_y.saturating_add(ch).min(self_h);
        let rows = (end_y - offset_y) as usize;
        let self_rs = self.row_stride as usize;
        let data = self.data.as_slice();
        let w0 = (offset_x >> 6) as usize;
        let w1 = ((end_x - 1) >> 6) as usize;
        let start_mask = u64::MAX << (offset_x & 63);
        let end_mask = u64::MAX >> (63 - ((end_x - 1) & 63));
        let base = (offset_y as usize) * self_rs;

        if w0 == w1 {
            let mask = start_mask & end_mask;
            // Single-load center-row reject eliminates ~95%+ of collisions on dense pages in 1 load.
            let mid = rows >> 1;
            if (data[base + mid * self_rs + w0] & mask) != 0 {
                return false;
            }
            if ((data[base + w0] | data[base + (rows - 1) * self_rs + w0]) & mask) != 0 {
                return false;
            }
            let mut y = 1_usize;
            let limit = rows.saturating_sub(1);
            let mut idx = base + self_rs + w0;
            while y + 4 <= limit {
                let acc = data[idx]
                    | data[idx + self_rs]
                    | data[idx + 2 * self_rs]
                    | data[idx + 3 * self_rs];
                if (acc & mask) != 0 {
                    return false;
                }
                idx += 4 * self_rs;
                y += 4;
            }
            while y < limit {
                if (data[idx] & mask) != 0 {
                    return false;
                }
                idx += self_rs;
                y += 1;
            }
            return true;
        }

        if w0 + 1 == w1 {
            let mid = rows >> 1;
            let m_row = base + mid * self_rs;
            if ((data[m_row + w0] & start_mask) | (data[m_row + w1] & end_mask)) != 0 {
                return false;
            }
            let l_row = base + (rows - 1) * self_rs;
            if (((data[base + w0] | data[l_row + w0]) & start_mask)
                | ((data[base + w1] | data[l_row + w1]) & end_mask))
                != 0
            {
                return false;
            }
            let mut y = 1_usize;
            let limit = rows.saturating_sub(1);
            let mut row = base + self_rs;
            while y < limit {
                if ((data[row + w0] & start_mask) | (data[row + w1] & end_mask)) != 0 {
                    return false;
                }
                row += self_rs;
                y += 1;
            }
            return true;
        }

        // Multi-word wide solid rectangle (> 64px across 3+ words).
        let mid = rows >> 1;
        for &check_y in &[mid, 0, rows - 1] {
            let row = base + check_y * self_rs;
            if (data[row + w0] & start_mask) != 0 || (data[row + w1] & end_mask) != 0 {
                return false;
            }
            for sw in (w0 + 1)..w1 {
                if data[row + sw] != 0 {
                    return false;
                }
            }
        }
        let mut row = base + self_rs;
        for _ in 1..rows.saturating_sub(1) {
            if (data[row + w0] & start_mask) != 0 || (data[row + w1] & end_mask) != 0 {
                return false;
            }
            for sw in (w0 + 1)..w1 {
                if data[row + sw] != 0 {
                    return false;
                }
            }
            row += self_rs;
        }
        true
    }

    /// Exact bit-identical equivalent of `can_blit` using a pre-extracted non-zero word list.
    ///
    /// Both `self` and `sparse` maintain zero bits for all coordinates `x >= width`, and bits
    /// landing past `self.width` or `self.height` are treated as unoccupied (matching
    /// `xatlas::internal::BitImage::canBlit`).
    #[inline]
    fn can_blit_sparse(&self, sparse: &XaSparseBitImage, offset_x: u32, offset_y: u32) -> bool {
        if sparse.is_solid_rect {
            return self.can_blit_solid_rect(sparse.width, sparse.height, offset_x, offset_y);
        }
        let self_w = self.width;
        let self_h = self.height;
        if offset_x >= self_w || offset_y >= self_h {
            return true;
        }
        let self_rs = self.row_stride as usize;
        let data = self.data.as_slice();
        let word_off = (offset_x >> 6) as usize;
        let bit_off = offset_x & 63;

        if offset_y.saturating_add(sparse.height) <= self_h
            && offset_x.saturating_add(sparse.width) <= self_w
        {
            let base = (offset_y as usize) * self_rs + word_off;
            if bit_off == 0 {
                for &(y, sw, word) in &sparse.words {
                    if (data[base + (y as usize) * self_rs + (sw as usize)] & word) != 0 {
                        return false;
                    }
                }
            } else {
                let inv_off = 64 - bit_off;
                for &(y, sw, word) in &sparse.words {
                    let idx = base + (y as usize) * self_rs + (sw as usize);
                    if (data[idx] & (word << bit_off)) != 0 {
                        return false;
                    }
                    let hi = word >> inv_off;
                    if hi != 0 && (data[idx + 1] & hi) != 0 {
                        return false;
                    }
                }
            }
            return true;
        }

        if bit_off == 0 {
            for &(y, sw, word) in &sparse.words {
                let this_y = y + offset_y;
                if this_y >= self_h {
                    continue;
                }
                let dst_w = word_off + (sw as usize);
                if dst_w < self_rs && (data[(this_y as usize) * self_rs + dst_w] & word) != 0 {
                    return false;
                }
            }
        } else {
            let inv_off = 64 - bit_off;
            for &(y, sw, word) in &sparse.words {
                let this_y = y + offset_y;
                if this_y >= self_h {
                    continue;
                }
                let row = (this_y as usize) * self_rs;
                let dst_w = word_off + (sw as usize);
                if dst_w < self_rs && (data[row + dst_w] & (word << bit_off)) != 0 {
                    return false;
                }
                let hi = word >> inv_off;
                let dst_w1 = dst_w + 1;
                if hi != 0 && dst_w1 < self_rs && (data[row + dst_w1] & hi) != 0 {
                    return false;
                }
            }
        }
        true
    }

    /// Exact port of `xatlas::internal::BitImage::canBlit` (`xatlas_st.cpp:1402`).
    /// Bits beyond `self.width` / `self.height` are treated as unoccupied (0).
    fn can_blit(&self, image: &Self, offset_x: u32, offset_y: u32) -> bool {
        let self_w = self.width;
        let self_h = self.height;
        let self_rs = self.row_stride as usize;
        let img_w = image.width;
        let img_h = image.height;
        let img_rs = image.row_stride as usize;
        for y in 0..img_h {
            let this_y = y + offset_y;
            if this_y >= self_h {
                continue;
            }
            let self_row = (this_y as usize) * self_rs;
            let img_row = (y as usize) * img_rs;
            let mut x = 0_u32;
            loop {
                let this_x = x + offset_x;
                if this_x >= self_w {
                    break;
                }
                let this_shift = this_x & 63;
                let this_block = self.data[self_row + ((this_x >> 6) as usize)] >> this_shift;
                let block_shift = x & 63;
                let block = image.data[img_row + ((x >> 6) as usize)] >> block_shift;
                if (this_block & block) != 0 {
                    return false;
                }
                x += 64 - this_shift.max(block_shift);
                if x >= img_w {
                    break;
                }
            }
        }
        true
    }

    /// Exact bit-identical separable Chebyshev (`L_inf`) dilation matching `padding` passes of
    /// `xatlas::internal::BitImage::dilate` (`xatlas_st.cpp:1426`) in `O((W/64)*H*log2(padding))`.
    fn dilate(&mut self, padding: u32) {
        if padding == 0 || self.width == 0 || self.height == 0 {
            return;
        }
        let w = self.width;
        let h = self.height as usize;
        let rs = self.row_stride as usize;
        let tail_mask = if w.trailing_zeros() >= 6 {
            u64::MAX
        } else {
            (1_u64 << (w & 63)) - 1
        };
        let target_len = (padding as usize) + 1;

        let mut right_row = vec![0_u64; rs];
        let mut left_row = vec![0_u64; rs];
        let mut tmp_row = vec![0_u64; rs];
        for y in 0..h {
            let row_off = y * rs;
            let row = &mut self.data[row_off..row_off + rs];
            if row.iter().all(|&word| word == 0) {
                continue;
            }
            right_row.copy_from_slice(row);
            left_row.copy_from_slice(row);
            let mut cur_len = 1_usize;
            while cur_len < target_len {
                let step = cur_len.min(target_len - cur_len).min(63);
                let inv = 64 - step;
                tmp_row.copy_from_slice(&right_row);
                let mut carry = 0_u64;
                for (&v, r_word) in tmp_row.iter().zip(right_row.iter_mut()) {
                    *r_word |= (v << step) | carry;
                    carry = v >> inv;
                }
                tmp_row.copy_from_slice(&left_row);
                let mut borrow = 0_u64;
                for (&v, l_word) in tmp_row.iter().rev().zip(left_row.iter_mut().rev()) {
                    *l_word |= (v >> step) | borrow;
                    borrow = v << inv;
                }
                cur_len += step;
            }
            for sw in 0..rs {
                let mut merged = right_row[sw] | left_row[sw];
                if sw + 1 == rs {
                    merged &= tail_mask;
                }
                row[sw] = merged;
            }
        }

        let mut down = vec![0_u64; h];
        let mut up = vec![0_u64; h];
        for wx in 0..rs {
            let mut any = false;
            for y in 0..h {
                let v = self.data[y * rs + wx];
                down[y] = v;
                up[y] = v;
                any |= v != 0;
            }
            if !any {
                continue;
            }
            let mut cur_len = 1_usize;
            while cur_len < target_len {
                let step = cur_len.min(target_len - cur_len);
                for y in (step..h).rev() {
                    down[y] |= down[y - step];
                }
                for y in 0..h.saturating_sub(step) {
                    up[y] |= up[y + step];
                }
                cur_len += step;
            }
            for y in 0..h {
                self.data[y * rs + wx] = down[y] | up[y];
            }
        }
    }
}

struct XaAtlasImage {
    width: u32,
    height: u32,
    data: Vec<u32>,
}

impl XaAtlasImage {
    fn new(w: u32, h: u32) -> Self {
        Self {
            width: w,
            height: h,
            data: vec![0_u32; (w as usize) * (h as usize)],
        }
    }

    fn resize(&mut self, w: u32, h: u32) {
        let mut data = vec![0_u32; (w as usize) * (h as usize)];
        let copy_h = self.height.min(h) as usize;
        let copy_w = self.width.min(w) as usize;
        for y in 0..copy_h {
            let src = y * (self.width as usize);
            let dst = y * (w as usize);
            data[dst..dst + copy_w].copy_from_slice(&self.data[src..src + copy_w]);
        }
        self.width = w;
        self.height = h;
        self.data = data;
    }

    #[allow(clippy::too_many_arguments)]
    fn add_chart(
        &mut self,
        chart_index: u32,
        image: &XaBitImage,
        image_bilinear: Option<&XaBitImage>,
        image_padding: Option<&XaBitImage>,
        atlas_w: i32,
        atlas_h: i32,
        offset_x: i32,
        offset_y: i32,
    ) {
        let w = image.width;
        let h = image.height;
        let rs = image.row_stride as usize;
        let img_val = chart_index | IMAGE_HAS_CHART_INDEX_BIT;
        let bil_val = img_val | IMAGE_IS_BILINEAR_BIT;
        let pad_val = img_val | IMAGE_IS_PADDING_BIT;
        let x_inbounds = offset_x >= 0
            && (offset_x as u32).saturating_add(w) <= (atlas_w.max(0) as u32).min(self.width);
        for y in 0..h {
            let yy = (y as i32) + offset_y;
            if yy < 0 || yy >= atlas_h || (yy as u32) >= self.height {
                continue;
            }
            let dst_row = (yy as usize) * (self.width as usize);
            let row_off = (y as usize) * rs;
            for sw in 0..rs {
                let w_img = image.data[row_off + sw];
                let w_bil = image_bilinear.map_or(0_u64, |ib| ib.data[row_off + sw]);
                let w_pad = image_padding.map_or(0_u64, |ip| ip.data[row_off + sw]);
                let x_base = (sw as u32) * 64;
                if x_inbounds && w_img == u64::MAX && x_base + 64 <= w {
                    let xx = (x_base as usize) + (offset_x as usize);
                    self.data[dst_row + xx..dst_row + xx + 64].fill(img_val);
                    continue;
                }
                let mut any = w_img | w_bil | w_pad;
                if any == 0 {
                    continue;
                }
                while any != 0 {
                    let tz = any.trailing_zeros();
                    let x = x_base + tz;
                    if x < w {
                        let xx = (x as i32) + offset_x;
                        if xx >= 0 && xx < atlas_w && (xx as u32) < self.width {
                            let bit = 1_u64 << tz;
                            let val = if (w_img & bit) != 0 {
                                img_val
                            } else if (w_bil & bit) != 0 {
                                bil_val
                            } else {
                                pad_val
                            };
                            self.data[dst_row + (xx as usize)] = val;
                        }
                    }
                    any &= any - 1;
                }
            }
        }
    }

    fn copy_to(&self, dst: &mut [u32], dest_w: u32, dest_h: u32, padding: u32) {
        let pad = padding as usize;
        let dw = dest_w as usize;
        let dh = dest_h as usize;
        let mw = self.width as usize;
        let mh = self.height as usize;
        for y in 0..dh {
            let sy = y + pad;
            if sy >= mh {
                continue;
            }
            let src_start = sy * mw + pad;
            let copy_len = dw.min(mw.saturating_sub(pad));
            if copy_len > 0 {
                dst[y * dw..y * dw + copy_len]
                    .copy_from_slice(&self.data[src_start..src_start + copy_len]);
            }
        }
    }
}

/// Stored per-mesh chart computation result so `Atlas::pack_charts` can be re-called freely.
pub enum XaComputedMesh {
    Mesh3D(XaParamMeshResult),
    UvMesh(XaUvMeshResult),
}

enum ChartOrigin {
    Mesh3D {
        mesh_idx: usize,
        group_idx: usize,
        chart_idx: usize,
    },
    UvMesh {
        mesh_idx: usize,
        chart_idx: usize,
    },
}

struct PackChart {
    origin: ChartOrigin,
    atlas_index: i32,
    material: u32,
    indices: Vec<u32>,
    parametric_area: f32,
    surface_area: f32,
    vertices: Vec<Vec2>,
    unique_vertices: Vec<u32>,
    major_axis: Vec2,
    minor_axis: Vec2,
    min_corner: Vec2,
    max_corner: Vec2,
    boundary_edges: Option<Vec<u32>>,
}

impl PackChart {
    #[inline]
    fn unique_vertex_count(&self) -> usize {
        if self.unique_vertices.is_empty() {
            self.vertices.len()
        } else {
            self.unique_vertices.len()
        }
    }

    #[inline]
    fn unique_vertex_at(&self, v: usize) -> Vec2 {
        if self.unique_vertices.is_empty() {
            self.vertices[v]
        } else {
            self.vertices[self.unique_vertices[v] as usize]
        }
    }

    #[inline]
    fn unique_vertex_at_mut(&mut self, v: usize) -> &mut Vec2 {
        if self.unique_vertices.is_empty() {
            &mut self.vertices[v]
        } else {
            let idx = self.unique_vertices[v] as usize;
            &mut self.vertices[idx]
        }
    }
}

/// Exact port of `xatlas::PackCharts` + `BuildOutputMeshes`.
pub fn pack_and_build_xatlas_meshes(
    computed: &mut [XaComputedMesh],
    raw_options: &PackOptions,
) -> PackedAtlasResult {
    const HARD_CAP_TRIGGER: f32 = 8192.0_f32;
    let mut options = *raw_options;
    if !options.texels_per_unit.is_finite() || options.texels_per_unit < 0.0_f32 {
        options.texels_per_unit = 0.0_f32;
    }
    // Guard against adversarial OOM padding values (redteam_06) without affecting normal usage.
    let safe_padding = options.padding.min(256);
    options.padding = safe_padding;

    // 1. Collect pack charts from all computed meshes (restoring backup texcoords).
    let mut pack_charts: Vec<PackChart> = Vec::new();
    let mut bb = XaBoundingBox2D::default();

    for (mi, cm) in computed.iter_mut().enumerate() {
        match cm {
            XaComputedMesh::Mesh3D(res) => {
                for (gi, grp) in res.chart_groups.iter_mut().enumerate() {
                    for (ci, ch) in grp.charts.iter_mut().enumerate() {
                        ch.restore_texcoords();
                        let mut param_area = ch.unified_mesh.compute_parametric_area();
                        if param_area < K_AREA_EPSILON {
                            let bounds = ch.compute_parametric_bounds();
                            param_area = bounds.x * bounds.y;
                        }
                        let surface_area = ch.unified_mesh.compute_surface_area();
                        bb.clear();
                        let vc = ch.unified_mesh.vertex_count() as usize;
                        for v in 0..vc {
                            if ch.unified_mesh.is_boundary_vertex[v] {
                                bb.append_boundary_vertex(ch.unified_mesh.texcoords[v]);
                            }
                        }
                        if bb.major_axis == Vec2::ZERO && vc > 0 {
                            // Ensure fallback if a degenerate mesh had no boundary vertices
                            for v in 0..vc {
                                bb.append_boundary_vertex(ch.unified_mesh.texcoords[v]);
                            }
                        }
                        bb.compute(Some(&ch.unified_mesh.texcoords));
                        pack_charts.push(PackChart {
                            origin: ChartOrigin::Mesh3D {
                                mesh_idx: mi,
                                group_idx: gi,
                                chart_idx: ci,
                            },
                            atlas_index: -1,
                            material: ch.material,
                            indices: ch.unified_mesh.indices.clone(),
                            parametric_area: param_area,
                            surface_area,
                            vertices: ch.unified_mesh.texcoords.clone(),
                            unique_vertices: Vec::new(),
                            major_axis: bb.major_axis,
                            minor_axis: bb.minor_axis,
                            min_corner: bb.min_corner,
                            max_corner: bb.max_corner,
                            boundary_edges: Some(ch.unified_mesh.boundary_edges.clone()),
                        });
                    }
                }
            }
            XaComputedMesh::UvMesh(res) => {
                let mut vertex_used = vec![false; res.texcoords.len()];
                for (ci, uch) in res.charts.iter().enumerate() {
                    vertex_used.fill(false);
                    let mut unique_vertices = Vec::new();
                    for &v in &uch.indices {
                        if !vertex_used[v as usize] {
                            vertex_used[v as usize] = true;
                            unique_vertices.push(v);
                        }
                    }
                    let mut param_area = 0.0_f32;
                    for f in 0..(uch.indices.len() / 3) {
                        let v1 = res.texcoords[uch.indices[f * 3] as usize];
                        let v2 = res.texcoords[uch.indices[f * 3 + 1] as usize];
                        let v3 = res.texcoords[uch.indices[f * 3 + 2] as usize];
                        param_area += libm::fabsf(triangle_area_2d(v1, v2, v3));
                    }
                    param_area *= 0.5_f32;
                    if param_area < K_AREA_EPSILON {
                        let mut min_c = Vec2::splat(f32::MAX);
                        let mut max_c = Vec2::splat(-f32::MAX);
                        for &uv_i in &unique_vertices {
                            let pt = res.texcoords[uv_i as usize];
                            min_c = min_c.min(pt);
                            max_c = max_c.max(pt);
                        }
                        let bounds = (max_c - min_c) * 0.5_f32;
                        param_area = bounds.x * bounds.y;
                    }
                    bb.clear();
                    for &uv_i in &unique_vertices {
                        bb.append_boundary_vertex(res.texcoords[uv_i as usize]);
                    }
                    bb.compute(None);
                    pack_charts.push(PackChart {
                        origin: ChartOrigin::UvMesh {
                            mesh_idx: mi,
                            chart_idx: ci,
                        },
                        atlas_index: -1,
                        material: uch.material,
                        indices: uch.indices.clone(),
                        parametric_area: param_area,
                        surface_area: param_area,
                        vertices: res.texcoords.clone(),
                        unique_vertices,
                        major_axis: bb.major_axis,
                        minor_axis: bb.minor_axis,
                        min_corner: bb.min_corner,
                        max_corner: bb.max_corner,
                        boundary_edges: None,
                    });
                }
            }
        }
    }

    let chart_count = pack_charts.len();
    if chart_count == 0 {
        let meshes = build_output_meshes(computed, &pack_charts);
        return PackedAtlasResult {
            meshes,
            image: Vec::new(),
            utilization: Vec::new(),
            width: 0,
            height: 0,
            atlas_count: 0,
            chart_count: 0,
            texels_per_unit: options.texels_per_unit,
        };
    }

    // 2. Estimate resolution and/or texelsPerUnit (`xatlas_st.cpp:8320`).
    let mut texels_per_unit = options.texels_per_unit;
    let mut resolution = if options.resolution > 0 {
        options.resolution.saturating_add(options.padding * 2)
    } else {
        0
    };
    let max_resolution = if texels_per_unit > 0.0_f32 {
        resolution
    } else {
        0
    };
    if resolution == 0 || texels_per_unit <= 0.0_f32 {
        if resolution == 0 && texels_per_unit <= 0.0_f32 {
            resolution = 1024;
        }
        let mut mesh_area = 0.0_f32;
        for ch in &pack_charts {
            mesh_area += ch.surface_area;
        }
        if resolution == 0 {
            let texel_count = (mesh_area * square(texels_per_unit) / 0.75_f32).max(1.0_f32);
            let sq = libm::sqrtf(texel_count);
            let clamped = if sq.is_finite() {
                (sq.min(8192.0_f32) as u32).max(1)
            } else {
                1024
            };
            resolution = next_power_of_two(clamped).max(1);
        }
        if texels_per_unit <= 0.0_f32 {
            let texel_count = (mesh_area / 0.75_f32).max(1.0_f32);
            let res_f = resolution as f32;
            texels_per_unit = libm::sqrtf((res_f * res_f) / texel_count);
        }
    }

    // 3. Scale, rotate to axis, align to texel centers + padding (`xatlas_st.cpp:8339`).
    let mut chart_order = vec![0.0_f32; chart_count];
    let mut chart_extents = vec![Vec2::ZERO; chart_count];
    let mut min_perim = f32::MAX;
    let mut max_perim = 0.0_f32;

    for c in 0..chart_count {
        let ch = &mut pack_charts[c];
        let mut scale = 1.0_f32;
        if ch.parametric_area != 0.0_f32 {
            let ratio = ch.surface_area / ch.parametric_area;
            if ratio.is_finite() && ratio > 0.0_f32 {
                scale = libm::sqrtf(ratio) * texels_per_unit;
            }
        }
        if !scale.is_finite() || scale <= 0.0_f32 {
            scale = 1.0_f32;
        }
        let mut min_corner = Vec2::splat(f32::MAX);
        if !options.rotate_charts_to_axis {
            for i in 0..ch.unique_vertex_count() {
                min_corner = min_corner.min(ch.unique_vertex_at(i));
            }
        }
        let major = ch.major_axis;
        let minor = ch.minor_axis;
        let obb_min = ch.min_corner;
        let mut extents = Vec2::ZERO;
        for i in 0..ch.unique_vertex_count() {
            let tc = ch.unique_vertex_at_mut(i);
            if options.rotate_charts_to_axis {
                let x = tc.dot(major);
                let y = tc.dot(minor);
                *tc = Vec2::new(x, y) - obb_min;
            } else {
                *tc -= min_corner;
            }
            *tc *= scale;
            // Guard against tiny negative float cancellation before clamping
            if tc.x < 0.0 && tc.x > -1.0e-5 {
                tc.x = 0.0;
            }
            if tc.y < 0.0 && tc.y > -1.0e-5 {
                tc.y = 0.0;
            }
            extents = extents.max(*tc);
        }

        // Prevent adversarial giant texels_per_unit (e.g. 1e6 in redteam_06) from OOMing BitImage/AtlasImage.
        if extents.x > HARD_CAP_TRIGGER || extents.y > HARD_CAP_TRIGGER {
            let safe_cap =
                (4096.0_f32 - (options.padding as f32) * 2.0_f32 - 8.0_f32).max(256.0_f32);
            let clamp_scale = safe_cap / extents.x.max(extents.y);
            extents = Vec2::ZERO;
            for i in 0..ch.unique_vertex_count() {
                let tc = ch.unique_vertex_at_mut(i);
                *tc *= clamp_scale;
                extents = extents.max(*tc);
            }
        }

        if extents.x > 0.0_f32 && extents.y > 0.0_f32 {
            let block_align_offset = (options.padding as i32) * 2 + 1;
            let mut width = ftoi_ceil(extents.x);
            if options.block_align {
                width = align_i32(width + block_align_offset, 4) - block_align_offset;
            }
            let mut height = ftoi_ceil(extents.y);
            if options.block_align {
                height = align_i32(height + block_align_offset, 4) - block_align_offset;
            }
            for i in 0..ch.unique_vertex_count() {
                let tc = ch.unique_vertex_at_mut(i);
                tc.x = tc.x / extents.x * (width as f32);
                tc.y = tc.y / extents.y * (height as f32);
            }
            extents.x = width as f32;
            extents.y = height as f32;
        }

        let mut max_chart_size = options.max_chart_size;
        if max_resolution > 0 && (max_chart_size == 0 || max_resolution < max_chart_size) {
            max_chart_size = max_resolution.saturating_sub(options.padding * 2);
        }
        if max_chart_size > 0 {
            let real_max = ((max_chart_size as f32) - 1.0_f32).max(1.0_f32);
            if extents.x > real_max || extents.y > real_max {
                let s = real_max / extents.x.max(extents.y);
                for i in 0..ch.unique_vertex_count() {
                    let tc = ch.unique_vertex_at_mut(i);
                    *tc = (*tc * s).min(Vec2::splat(real_max));
                }
            }
        }

        extents = Vec2::ZERO;
        let pad_f = options.padding as f32;
        for i in 0..ch.unique_vertex_count() {
            let tc = ch.unique_vertex_at_mut(i);
            tc.x += 0.5_f32 + pad_f;
            tc.y += 0.5_f32 + pad_f;
            extents = extents.max(*tc);
        }
        chart_extents[c] = extents;
        chart_order[c] = extents.x + extents.y;
        min_perim = min_perim.min(chart_order[c]);
        max_perim = max_perim.max(chart_order[c]);
    }

    // 4. Sort charts by perimeter using exact RadixSort (`xatlas_st.cpp:8405`).
    let mut radix = XaRadixSort::default();
    radix.sort(&chart_order);
    let ranks: Vec<u32> = radix.ranks().to_vec();

    let bucket_size = (max_perim - min_perim) / 16.0_f32;
    let mut current_bucket = 0_u32;
    let mut chart_start_positions: Vec<(i32, i32)> = vec![(0, 0)];
    let mut bit_images: Vec<XaBitImage> = Vec::new();
    let mut no_free_caches: Vec<XaNoFreeCache> = Vec::new();
    let mut atlas_images: Vec<XaAtlasImage> = Vec::new();
    let mut atlas_sizes: Vec<(i32, i32)> = vec![(0, 0)];
    let use_rect_cache = max_resolution > 0 && max_resolution <= 1024;

    let mut chart_img = XaBitImage::default();
    let mut chart_img_bil = XaBitImage::default();
    let mut chart_img_pad = XaBitImage::default();
    let mut chart_img_rot = XaBitImage::default();
    let mut chart_img_bil_rot = XaBitImage::default();
    let mut chart_img_pad_rot = XaBitImage::default();
    let mut chart_sparse = XaSparseBitImage::default();
    let mut chart_sparse_rot = XaSparseBitImage::default();
    let mut rect_scratch: Vec<u64> = Vec::new();
    let mut boundary_edge_grid = XaUniformGrid2::default();
    let mut rng = KissRng::new();

    for i in 0..chart_count {
        let c = ranks[chart_count - i - 1] as usize;
        let cw_init = (ftoi_ceil(chart_extents[c].x).max(1) as u32) + options.padding;
        let ch_init = (ftoi_ceil(chart_extents[c].y).max(1) as u32) + options.padding;

        chart_img.resize(cw_init, ch_init, true);
        if options.rotate_charts {
            chart_img_rot.resize(ch_init, cw_init, true);
        }
        if options.bilinear {
            chart_img_bil.resize(cw_init, ch_init, true);
            if options.rotate_charts {
                chart_img_bil_rot.resize(ch_init, cw_init, true);
            }
        }

        // Rasterize triangles into `chart_img` (and transposed `chart_img_rot`).
        {
            let ch = &pack_charts[c];
            let face_count = ch.indices.len() / 3;
            let ext_v = Vec2::new(chart_img.width as f32, chart_img.height as f32);
            for f in 0..face_count {
                let tri = [
                    ch.vertices[ch.indices[f * 3] as usize],
                    ch.vertices[ch.indices[f * 3 + 1] as usize],
                    ch.vertices[ch.indices[f * 3 + 2] as usize],
                ];
                raster_draw_triangle(ext_v, tri, |x, y| {
                    if x >= 0 && y >= 0 {
                        let xu = x as u32;
                        let yu = y as u32;
                        chart_img.set(xu, yu);
                        if options.rotate_charts {
                            chart_img_rot.set(yu, xu);
                        }
                    }
                });
            }
            if options.bilinear {
                chart_img.copy_to(&mut chart_img_bil);
                if options.rotate_charts {
                    chart_img_rot.copy_to(&mut chart_img_bil_rot);
                }
                bilinear_expand(
                    ch,
                    &chart_img,
                    &mut chart_img_bil,
                    if options.rotate_charts {
                        Some(&mut chart_img_bil_rot)
                    } else {
                        None
                    },
                    &mut boundary_edge_grid,
                );
            }
        }

        if options.padding > 0 {
            if options.bilinear {
                chart_img_bil.copy_to(&mut chart_img_pad);
            } else {
                chart_img.copy_to(&mut chart_img_pad);
            }
            chart_img_pad.dilate(options.padding);
            if options.rotate_charts {
                if options.bilinear {
                    chart_img_bil_rot.copy_to(&mut chart_img_pad_rot);
                } else {
                    chart_img_rot.copy_to(&mut chart_img_pad_rot);
                }
                chart_img_pad_rot.dilate(options.padding);
            }
        }

        if options.brute_force
            && chart_order[c] > min_perim
            && chart_order[c] <= max_perim - (bucket_size * ((current_bucket + 1) as f32))
        {
            chart_start_positions.fill((0, 0));
            current_bucket += 1;
        }

        let (to_pack, to_pack_rot) = if options.padding > 0 {
            (&chart_img_pad, &chart_img_pad_rot)
        } else if options.bilinear {
            (&chart_img_bil, &chart_img_bil_rot)
        } else {
            (&chart_img, &chart_img_rot)
        };
        chart_sparse.load_bit_image(to_pack, use_rect_cache, &mut rect_scratch);
        if options.rotate_charts {
            chart_sparse_rot.load_bit_image(to_pack_rot, false, &mut rect_scratch);
            chart_sparse_rot.solid_w = chart_sparse.solid_h;
            chart_sparse_rot.solid_h = chart_sparse.solid_w;
        }

        let mut current_atlas = 0_usize;
        let (mut best_x, mut best_y, mut best_cw, mut best_ch, mut best_r) =
            (0_i32, 0_i32, 0_i32, 0_i32, 0_i32);
        loop {
            if current_atlas + 1 > bit_images.len() {
                bit_images.push(XaBitImage::new(resolution, resolution));
                if use_rect_cache {
                    no_free_caches.push(XaNoFreeCache::default());
                }
                if current_atlas >= atlas_sizes.len() {
                    atlas_sizes.push((0, 0));
                }
                if options.create_image {
                    atlas_images.push(XaAtlasImage::new(resolution, resolution));
                }
                if current_atlas >= chart_start_positions.len() {
                    chart_start_positions.push((0, 0));
                }
            }
            let cache_opt = if use_rect_cache {
                Some(&mut no_free_caches[current_atlas])
            } else {
                None
            };
            let found = find_chart_location(
                &options,
                chart_start_positions[current_atlas],
                &bit_images[current_atlas],
                cache_opt,
                &mut rect_scratch,
                &chart_sparse,
                &chart_sparse_rot,
                atlas_sizes[current_atlas].0,
                atlas_sizes[current_atlas].1,
                max_resolution,
                &mut rng,
                &mut best_x,
                &mut best_y,
                &mut best_cw,
                &mut best_ch,
                &mut best_r,
            );
            if max_resolution == 0 || found {
                break;
            }
            // If the chart does not fit even on an empty atlas page, stop spawning empty pages.
            if atlas_sizes[current_atlas] == (0, 0) {
                break;
            }
            current_atlas += 1;
            if current_atlas > 1024 {
                break;
            }
        }

        if options.brute_force {
            if best_x + best_cw > atlas_sizes[current_atlas].0
                || best_y + best_ch > atlas_sizes[current_atlas].1
            {
                chart_start_positions.fill((0, 0));
            } else {
                chart_start_positions[current_atlas] = (best_x, best_y);
            }
        }

        atlas_sizes[current_atlas].0 = atlas_sizes[current_atlas].0.max(best_x + best_cw);
        atlas_sizes[current_atlas].1 = atlas_sizes[current_atlas].1.max(best_y + best_ch);

        if max_resolution == 0 {
            let w = atlas_sizes[0].0.max(1) as u32;
            let h = atlas_sizes[0].1.max(1) as u32;
            if w > bit_images[0].width || h > bit_images[0].height {
                bit_images[0].resize(next_power_of_two(w), next_power_of_two(h), false);
                if options.create_image {
                    let bw = bit_images[0].width;
                    let bh = bit_images[0].height;
                    atlas_images[0].resize(bw, bh);
                }
            }
        }

        add_chart_to_bitimage(
            &mut bit_images[current_atlas],
            if best_r == 0 { to_pack } else { to_pack_rot },
            atlas_sizes[current_atlas].0,
            atlas_sizes[current_atlas].1,
            best_x,
            best_y,
        );
        if use_rect_cache {
            no_free_caches[current_atlas].on_page_modified();
        }

        if options.create_image {
            if best_r == 0 {
                atlas_images[current_atlas].add_chart(
                    c as u32,
                    &chart_img,
                    if options.bilinear {
                        Some(&chart_img_bil)
                    } else {
                        None
                    },
                    if options.padding > 0 {
                        Some(&chart_img_pad)
                    } else {
                        None
                    },
                    atlas_sizes[current_atlas].0,
                    atlas_sizes[current_atlas].1,
                    best_x,
                    best_y,
                );
            } else {
                atlas_images[current_atlas].add_chart(
                    c as u32,
                    &chart_img_rot,
                    if options.bilinear {
                        Some(&chart_img_bil_rot)
                    } else {
                        None
                    },
                    if options.padding > 0 {
                        Some(&chart_img_pad_rot)
                    } else {
                        None
                    },
                    atlas_sizes[current_atlas].0,
                    atlas_sizes[current_atlas].1,
                    best_x,
                    best_y,
                );
            }
        }

        let ch = &mut pack_charts[c];
        ch.atlas_index = current_atlas as i32;
        let pad_f = options.padding as f32;
        let bx_f = best_x as f32;
        let by_f = best_y as f32;
        for v in 0..ch.unique_vertex_count() {
            let tc = ch.unique_vertex_at_mut(v);
            let mut t = *tc;
            if best_r != 0 {
                core::mem::swap(&mut t.x, &mut t.y);
            }
            tc.x = (bx_f + t.x) - pad_f;
            tc.y = (by_f + t.y) - pad_f;
        }
    }

    // 5. Final atlas dimensions, utilization, and image (`xatlas_st.cpp:8554`).
    let (final_w, final_h) = if max_resolution == 0 {
        let w = (atlas_sizes[0].0 - (options.padding as i32) * 2).max(0) as u32;
        let h = (atlas_sizes[0].1 - (options.padding as i32) * 2).max(0) as u32;
        (w, h)
    } else {
        let d = max_resolution.saturating_sub(options.padding * 2);
        (d, d)
    };

    let atlas_count = bit_images.len() as u32;
    let mut utilization = vec![0.0_f32; bit_images.len()];
    for i in 0..bit_images.len() {
        if final_w > 0 && final_h > 0 {
            let bi = &bit_images[i];
            let check_w = final_w.min(bi.width);
            let check_h = final_h.min(bi.height);
            let full_words = (check_w >> 6) as usize;
            let rem_bits = check_w & 63;
            let rem_mask = if rem_bits == 0 {
                0_u64
            } else {
                (1_u64 << rem_bits) - 1
            };
            let rs = bi.row_stride as usize;
            let mut count = 0_u64;
            for y in 0..(check_h as usize) {
                let row = y * rs;
                for sw in 0..full_words {
                    count += u64::from(bi.data[row + sw].count_ones());
                }
                if rem_mask != 0 {
                    count += u64::from((bi.data[row + full_words] & rem_mask).count_ones());
                }
            }
            utilization[i] = (count as f32) / ((final_w as f32) * (final_h as f32));
        }
    }

    let mut image = Vec::new();
    if options.create_image && final_w > 0 && final_h > 0 {
        let page_len = (final_w as usize) * (final_h as usize);
        image = vec![0_u32; page_len * atlas_images.len()];
        for (i, aimg) in atlas_images.iter().enumerate() {
            aimg.copy_to(
                &mut image[i * page_len..(i + 1) * page_len],
                final_w,
                final_h,
                options.padding,
            );
        }
    }

    // Write packed UVs back to computed meshes & build final output `Mesh`es.
    let meshes = build_output_meshes(computed, &pack_charts);

    PackedAtlasResult {
        meshes,
        image,
        utilization,
        width: final_w,
        height: final_h,
        atlas_count,
        chart_count: chart_count as u32,
        texels_per_unit,
    }
}

fn add_chart_to_bitimage(
    atlas_bi: &mut XaBitImage,
    image: &XaBitImage,
    atlas_w: i32,
    atlas_h: i32,
    offset_x: i32,
    offset_y: i32,
) {
    let w = image.width;
    let h = image.height;
    let rs = image.row_stride as usize;
    if offset_x >= 0
        && offset_y >= 0
        && (offset_x as u32).saturating_add(w) <= (atlas_w.max(0) as u32).min(atlas_bi.width)
        && (offset_y as u32).saturating_add(h) <= (atlas_h.max(0) as u32).min(atlas_bi.height)
    {
        let ox = offset_x as u32;
        let oy = offset_y as usize;
        let dst_rs = atlas_bi.row_stride as usize;
        let word_off = (ox >> 6) as usize;
        let bit_off = ox & 63;
        if bit_off == 0 {
            for y in 0..(h as usize) {
                let src_row = y * rs;
                let dst_row = (oy + y) * dst_rs + word_off;
                for sw in 0..rs {
                    atlas_bi.data[dst_row + sw] |= image.data[src_row + sw];
                }
            }
        } else {
            let inv = 64 - bit_off;
            for y in 0..(h as usize) {
                let src_row = y * rs;
                let dst_row = (oy + y) * dst_rs + word_off;
                for sw in 0..rs {
                    let word = image.data[src_row + sw];
                    if word != 0 {
                        atlas_bi.data[dst_row + sw] |= word << bit_off;
                        let hi = word >> inv;
                        if hi != 0 {
                            atlas_bi.data[dst_row + sw + 1] |= hi;
                        }
                    }
                }
            }
        }
        return;
    }
    for y in 0..h {
        let yy = (y as i32) + offset_y;
        if yy < 0 || yy >= atlas_h {
            continue;
        }
        let row_off = (y as usize) * rs;
        for sw in 0..rs {
            let mut word = image.data[row_off + sw];
            if word == 0 {
                continue;
            }
            let x_base = (sw as u32) * 64;
            while word != 0 {
                let tz = word.trailing_zeros();
                let x = x_base + tz;
                if x < w {
                    let xx = (x as i32) + offset_x;
                    if xx >= 0 && xx < atlas_w {
                        atlas_bi.set(xx as u32, yy as u32);
                    }
                }
                word &= word - 1;
            }
        }
    }
}

fn bilinear_expand(
    chart: &PackChart,
    source: &XaBitImage,
    dest: &mut XaBitImage,
    mut dest_rot: Option<&mut XaBitImage>,
    grid: &mut XaUniformGrid2,
) {
    grid.reset(0);
    if let Some(bedges) = &chart.boundary_edges {
        for &e in bedges {
            grid.append(e);
        }
    } else {
        for i in 0..(chart.indices.len() as u32) {
            grid.append(i);
        }
    }
    let w = source.width;
    let h = source.height;
    if w == 0 || h == 0 {
        return;
    }
    let rs = source.row_stride as usize;
    let tail_mask = if w.trailing_zeros() >= 6 {
        u64::MAX
    } else {
        (1_u64 << (w & 63)) - 1
    };

    for y in 0..(h as usize) {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min((h as usize) - 1);
        let row_off = y * rs;
        let mut prev_carry = 0_u64;
        for sw in 0..rs {
            let src_word = source.data[row_off + sw];
            let mut v = src_word;
            if y0 != y {
                v |= source.data[y0 * rs + sw];
            }
            if y1 != y {
                v |= source.data[y1 * rs + sw];
            }
            let next_v = if sw + 1 < rs {
                let mut nv = source.data[row_off + sw + 1];
                if y0 != y {
                    nv |= source.data[y0 * rs + sw + 1];
                }
                if y1 != y {
                    nv |= source.data[y1 * rs + sw + 1];
                }
                nv
            } else {
                0
            };
            let mut dilated = v | (v << 1) | prev_carry | (v >> 1) | (next_v << 63);
            prev_carry = v >> 63;
            if sw + 1 == rs {
                dilated &= tail_mask;
            }
            let mut border = dilated & !src_word;
            let x_base = (sw as u32) * 64;
            while border != 0 {
                let tz = border.trailing_zeros();
                let x = x_base + tz;
                if x < w {
                    let c = Vec2::new((x as f32) + 0.5_f32, (y as f32) + 0.5_f32);
                    let sq = [
                        Vec2::new(c.x - 1.0, c.y - 1.0),
                        Vec2::new(c.x + 1.0, c.y - 1.0),
                        Vec2::new(c.x + 1.0, c.y + 1.0),
                        Vec2::new(c.x - 1.0, c.y + 1.0),
                    ];
                    let mut hit = false;
                    for j in 0..4 {
                        if grid.intersect_segment(
                            &chart.vertices,
                            Some(&chart.indices),
                            sq[j],
                            sq[(j + 1) % 4],
                            0.0_f32,
                        ) {
                            hit = true;
                            break;
                        }
                    }
                    if hit {
                        dest.set(x, y as u32);
                        if let Some(ref mut dr) = dest_rot {
                            dr.set(y as u32, x);
                        }
                    }
                }
                border &= border - 1;
            }
        }
    }
}

fn probe_and_cache_rect(
    atlas_bi: &XaBitImage,
    cache: &mut XaNoFreeCache,
    rect_scratch: &mut Vec<u64>,
    sw: u32,
    sh: u32,
) {
    if cache.is_ruled_out(sw, sh) || cache.is_known_free(sw, sh) {
        return;
    }
    if atlas_bi.has_free_rect(sw, sh, rect_scratch) {
        cache.record_free(sw, sh);
    } else {
        cache.record_impossible(sw, sh);
    }
}

#[allow(clippy::too_many_arguments)]
fn find_chart_location(
    options: &PackOptions,
    start_pos: (i32, i32),
    atlas_bi: &XaBitImage,
    mut no_free_cache: Option<&mut XaNoFreeCache>,
    rect_scratch: &mut Vec<u64>,
    chart_bi: &XaSparseBitImage,
    chart_bi_rot: &XaSparseBitImage,
    w: i32,
    h: i32,
    max_resolution: u32,
    rng: &mut KissRng,
    best_x: &mut i32,
    best_y: &mut i32,
    best_w: &mut i32,
    best_h: &mut i32,
    best_r: &mut i32,
) -> bool {
    const ATTEMPTS: i64 = 4096;
    let sw0 = chart_bi.solid_w;
    let sh0 = chart_bi.solid_h;
    let cw0 = chart_bi.width as i32;
    let ch0 = chart_bi.height as i32;
    let max_res_i = max_resolution as i32;

    if options.brute_force || ATTEMPTS >= (i64::from(w) * i64::from(h)) {
        if let Some(ref cache) = no_free_cache {
            if sw0 > 0
                && sh0 > 0
                && max_resolution > 0
                && cache.is_ruled_out(sw0, sh0)
                && (!options.rotate_charts || cache.is_ruled_out(sh0, sw0))
            {
                return false;
            }
        }
        let found = find_chart_location_brute_force(
            options,
            start_pos,
            atlas_bi,
            chart_bi,
            chart_bi_rot,
            w,
            h,
            max_resolution,
            best_x,
            best_y,
            best_w,
            best_h,
            best_r,
        );
        if !found {
            if let Some(ref mut cache) = no_free_cache {
                if sw0 > 0 && sh0 > 0 && max_resolution > 0 {
                    probe_and_cache_rect(atlas_bi, cache, rect_scratch, sw0, sh0);
                    if options.rotate_charts {
                        probe_and_cache_rect(atlas_bi, cache, rect_scratch, sh0, sw0);
                    }
                }
            }
        }
        found
    } else {
        let mut x_range0 = 0_i32;
        let mut y_range0 = 0_i32;
        let mut x_range1 = 0_i32;
        let mut y_range1 = 0_i32;
        let mut allow_unrot = true;
        let mut allow_rot = options.rotate_charts;
        let can_use_cache = sw0 > 0 && sh0 > 0 && max_resolution > 0;
        if can_use_cache {
            x_range0 = (w + 1).min(max_res_i - cw0);
            y_range0 = (h + 1).min(max_res_i - ch0);
            x_range1 = (w + 1).min(max_res_i - ch0);
            y_range1 = (h + 1).min(max_res_i - cw0);
            if let Some(ref cache) = no_free_cache {
                let unrot_impossible = x_range0 < 0 || y_range0 < 0 || cache.is_ruled_out(sw0, sh0);
                let rot_impossible = !options.rotate_charts
                    || x_range1 < 0
                    || y_range1 < 0
                    || cache.is_ruled_out(sh0, sw0);
                allow_unrot = !unrot_impossible;
                allow_rot = !rot_impossible;
                if unrot_impossible && rot_impossible {
                    if options.rotate_charts {
                        if x_range0 > 0 && y_range0 > 0 && x_range1 > 0 && y_range1 > 0 {
                            rng.skip_12288();
                            return false;
                        }
                    } else if x_range0 > 0 && y_range0 > 0 {
                        rng.skip_8192();
                        return false;
                    }
                }
            }
        }
        let found = find_chart_location_random(
            options,
            atlas_bi,
            chart_bi,
            chart_bi_rot,
            allow_unrot,
            allow_rot,
            w,
            h,
            ATTEMPTS as i32,
            max_resolution,
            rng,
            best_x,
            best_y,
            best_w,
            best_h,
            best_r,
        );
        if !found && can_use_cache {
            if let Some(ref mut cache) = no_free_cache {
                if x_range0 >= 0 && y_range0 >= 0 {
                    probe_and_cache_rect(atlas_bi, cache, rect_scratch, sw0, sh0);
                }
                if options.rotate_charts && x_range1 >= 0 && y_range1 >= 0 {
                    probe_and_cache_rect(atlas_bi, cache, rect_scratch, sh0, sw0);
                }
            }
        }
        found
    }
}

#[allow(clippy::too_many_arguments)]
fn find_chart_location_brute_force(
    options: &PackOptions,
    start_pos: (i32, i32),
    atlas_bi: &XaBitImage,
    chart_bi: &XaSparseBitImage,
    chart_bi_rot: &XaSparseBitImage,
    w: i32,
    h: i32,
    max_resolution: u32,
    best_x: &mut i32,
    best_y: &mut i32,
    best_w: &mut i32,
    best_h: &mut i32,
    best_r: &mut i32,
) -> bool {
    let step_size = if options.block_align { 4 } else { 1 };
    let mut best_metric = i64::MAX;
    for r in 0..2 {
        let mut cw = chart_bi.width as i32;
        let mut ch = chart_bi.height as i32;
        if r == 1 {
            if options.rotate_charts {
                core::mem::swap(&mut cw, &mut ch);
            } else {
                break;
            }
        }
        let img = if r == 1 { chart_bi_rot } else { chart_bi };
        let mut y = start_pos.1;
        while y <= h + step_size {
            if max_resolution > 0 && y > (max_resolution as i32) - ch {
                break;
            }
            let mut x = if y == start_pos.1 { start_pos.0 } else { 0 };
            while x <= w + step_size {
                if max_resolution > 0 && x > (max_resolution as i32) - cw {
                    break;
                }
                let extent_x = i64::from(w.max(x + cw));
                let extent_y = i64::from(h.max(y + ch));
                let area = extent_x * extent_y;
                let extents = extent_x.max(extent_y);
                let metric = extents * extents + area;
                if metric > best_metric {
                    x += step_size;
                    continue;
                }
                if metric == best_metric && x.max(y) >= (*best_x).max(*best_y) {
                    x += step_size;
                    continue;
                }
                if !atlas_bi.can_blit_sparse(img, x as u32, y as u32) {
                    x += step_size;
                    continue;
                }
                best_metric = metric;
                *best_x = x;
                *best_y = y;
                *best_w = cw;
                *best_h = ch;
                *best_r = r;
                if area == i64::from(w) * i64::from(h) {
                    return true;
                }
                x += step_size;
            }
            y += step_size;
        }
    }
    best_metric != i64::MAX
}

#[allow(clippy::too_many_arguments)]
fn find_chart_location_random(
    options: &PackOptions,
    atlas_bi: &XaBitImage,
    chart_bi: &XaSparseBitImage,
    chart_bi_rot: &XaSparseBitImage,
    allow_unrot: bool,
    allow_rot: bool,
    w: i32,
    h: i32,
    attempts: i32,
    max_resolution: u32,
    rng: &mut KissRng,
    best_x: &mut i32,
    best_y: &mut i32,
    best_w: &mut i32,
    best_h: &mut i32,
    best_r: &mut i32,
) -> bool {
    const BLOCK_SIZE: i32 = 4;
    let cw0 = chart_bi.width as i32;
    let ch0 = chart_bi.height as i32;
    let max_res_i = max_resolution as i32;
    let rotate = options.rotate_charts;
    let block_align = options.block_align;

    let (x_range0, y_range0) = if max_resolution > 0 {
        ((w + 1).min(max_res_i - cw0), (h + 1).min(max_res_i - ch0))
    } else {
        (w + 1, h + 1)
    };
    let (x_range1, y_range1) = if max_resolution > 0 {
        ((w + 1).min(max_res_i - ch0), (h + 1).min(max_res_i - cw0))
    } else {
        (w + 1, h + 1)
    };
    let fx0 = FastModU64::new(x_range0.max(1) as u32 + 1);
    let fy0 = FastModU64::new(y_range0.max(1) as u32 + 1);
    let fx1 = FastModU64::new(x_range1.max(1) as u32 + 1);
    let fy1 = FastModU64::new(y_range1.max(1) as u32 + 1);

    let mut local_rng = *rng;
    let solid_u64_both = chart_bi.is_solid_rect
        && cw0 > 0
        && ch0 > 0
        && cw0 <= 64
        && (!rotate || ch0 <= 64)
        && max_resolution > 0
        && !block_align
        && x_range0 > 0
        && y_range0 > 0
        && (!rotate || (x_range1 > 0 && y_range1 > 0))
        && (max_resolution <= atlas_bi.width)
        && (max_resolution <= atlas_bi.height);

    // Branchless hot path for solid rectangles <= 64px wide on fixed-resolution pages.
    if solid_u64_both {
        let mask0 = if cw0 == 64 {
            u64::MAX
        } else {
            (1_u64 << (cw0 as u32)) - 1
        };
        let mask1 = if ch0 == 64 {
            u64::MAX
        } else {
            (1_u64 << (ch0 as u32)) - 1
        };
        let cw_arr = [cw0, ch0];
        let ch_arr = [ch0, cw0];
        let mask_arr = [mask0, mask1];
        let fx_arr = [fx0, fx1];
        let fy_arr = [fy0, fy1];
        let allow_arr = [allow_unrot, allow_rot];
        let wh_area = i64::from(w) * i64::from(h);
        let mut result = false;
        let mut best_metric = i64::MAX;

        for _ in 0..attempts {
            let r = if rotate {
                (local_rng.next_u32() & 1) as usize
            } else {
                0_usize
            };
            let x = fx_arr[r].rem(local_rng.next_u32()) as i32;
            let y = fy_arr[r].rem(local_rng.next_u32()) as i32;
            if !allow_arr[r] {
                continue;
            }
            let cw = cw_arr[r];
            let ch = ch_arr[r];
            let extent_x = i64::from(w.max(x + cw));
            let extent_y = i64::from(h.max(y + ch));
            let area = extent_x * extent_y;
            let extents = extent_x.max(extent_y);
            let metric = extents * extents + area;
            if metric > best_metric {
                continue;
            }
            if metric == best_metric && x.min(y) > (*best_x).min(*best_y) {
                continue;
            }
            if atlas_bi.can_blit_solid_u64_inbounds(mask_arr[r], ch as u32, x as u32, y as u32) {
                result = true;
                best_metric = metric;
                *best_x = x;
                *best_y = y;
                *best_w = cw;
                *best_h = ch;
                *best_r = if rotate { r as i32 } else { 0 };
                if area == wh_area {
                    break;
                }
            }
        }
        *rng = local_rng;
        return result;
    }

    let solid_u128_both = chart_bi.is_solid_rect
        && cw0 > 0
        && ch0 > 0
        && cw0 <= 128
        && (!rotate || ch0 <= 128)
        && max_resolution > 0
        && !block_align
        && x_range0 > 0
        && y_range0 > 0
        && (!rotate || (x_range1 > 0 && y_range1 > 0))
        && (max_resolution <= atlas_bi.width)
        && (max_resolution <= atlas_bi.height);

    // Branchless hot path for solid rectangles 65..=128px wide on fixed-resolution pages.
    if solid_u128_both {
        let cw_arr = [cw0, ch0];
        let ch_arr = [ch0, cw0];
        let fx_arr = [fx0, fx1];
        let fy_arr = [fy0, fy1];
        let allow_arr = [allow_unrot, allow_rot];
        let wh_area = i64::from(w) * i64::from(h);
        let mut result = false;
        let mut best_metric = i64::MAX;

        for _ in 0..attempts {
            let r = if rotate {
                (local_rng.next_u32() & 1) as usize
            } else {
                0_usize
            };
            let x = fx_arr[r].rem(local_rng.next_u32()) as i32;
            let y = fy_arr[r].rem(local_rng.next_u32()) as i32;
            if !allow_arr[r] {
                continue;
            }
            let cw = cw_arr[r];
            let ch = ch_arr[r];
            let extent_x = i64::from(w.max(x + cw));
            let extent_y = i64::from(h.max(y + ch));
            let area = extent_x * extent_y;
            let extents = extent_x.max(extent_y);
            let metric = extents * extents + area;
            if metric > best_metric {
                continue;
            }
            if metric == best_metric && x.min(y) > (*best_x).min(*best_y) {
                continue;
            }
            if atlas_bi.can_blit_solid_u128_inbounds(cw as u32, ch as u32, x as u32, y as u32) {
                result = true;
                best_metric = metric;
                *best_x = x;
                *best_y = y;
                *best_w = cw;
                *best_h = ch;
                *best_r = if rotate { r as i32 } else { 0 };
                if area == wh_area {
                    break;
                }
            }
        }
        *rng = local_rng;
        return result;
    }

    let wh_area = i64::from(w) * i64::from(h);
    let mut result = false;
    let mut best_metric = i64::MAX;
    for _ in 0..attempts {
        let r = if rotate {
            (local_rng.next_u32() & 1) as i32
        } else {
            0
        };
        let (cw, ch, x_range, y_range, fx, fy) = if r == 1 {
            (ch0, cw0, x_range1, y_range1, fx1, fy1)
        } else {
            (cw0, ch0, x_range0, y_range0, fx0, fy0)
        };
        if x_range < 0 || y_range < 0 {
            continue;
        }
        let mut x = if x_range == 0 {
            0_i32
        } else {
            fx.rem(local_rng.next_u32()) as i32
        };
        let mut y = if y_range == 0 {
            0_i32
        } else {
            fy.rem(local_rng.next_u32()) as i32
        };
        if (r == 0 && !allow_unrot) || (r == 1 && !allow_rot) {
            continue;
        }
        if block_align {
            x = align_i32(x, BLOCK_SIZE);
            y = align_i32(y, BLOCK_SIZE);
            if max_resolution > 0 && (x > max_res_i - cw || y > max_res_i - ch) {
                continue;
            }
        }
        let extent_x = i64::from(w.max(x + cw));
        let extent_y = i64::from(h.max(y + ch));
        let area = extent_x * extent_y;
        let extents = extent_x.max(extent_y);
        let metric = extents * extents + area;
        if metric > best_metric {
            continue;
        }
        if metric == best_metric && x.min(y) > (*best_x).min(*best_y) {
            continue;
        }
        let img = if r == 1 { chart_bi_rot } else { chart_bi };
        if atlas_bi.can_blit_sparse(img, x as u32, y as u32) {
            result = true;
            best_metric = metric;
            *best_x = x;
            *best_y = y;
            *best_w = cw;
            *best_h = ch;
            *best_r = if rotate { r } else { 0 };
            if area == wh_area {
                break;
            }
        }
    }
    *rng = local_rng;
    result
}

fn build_output_meshes(computed: &mut [XaComputedMesh], pack_charts: &[PackChart]) -> Vec<Mesh> {
    // Write packed UVs back into `unified_mesh.texcoords` or UV mesh texcoords per chart.
    let mut uv_mesh_packed_texcoords: Vec<Option<Vec<Vec2>>> = computed
        .iter()
        .map(|cm| match cm {
            XaComputedMesh::UvMesh(r) => Some(r.texcoords.clone()),
            XaComputedMesh::Mesh3D(_) => None,
        })
        .collect();

    for pc in pack_charts {
        match pc.origin {
            ChartOrigin::Mesh3D {
                mesh_idx,
                group_idx,
                chart_idx,
            } => {
                if let XaComputedMesh::Mesh3D(ref mut res) = computed[mesh_idx] {
                    res.chart_groups[group_idx].charts[chart_idx]
                        .unified_mesh
                        .texcoords
                        .copy_from_slice(&pc.vertices);
                }
            }
            ChartOrigin::UvMesh { mesh_idx, .. } => {
                if let Some(ref mut dst_uvs) = uv_mesh_packed_texcoords[mesh_idx] {
                    for &uv_i in &pc.unique_vertices {
                        dst_uvs[uv_i as usize] = pc.vertices[uv_i as usize];
                    }
                }
            }
        }
    }

    let mut out_meshes = Vec::with_capacity(computed.len());
    let mut global_chart_index = 0_usize;

    for (mi, cm) in computed.iter().enumerate() {
        match cm {
            XaComputedMesh::Mesh3D(res) => {
                let mut total_verts = res.invalid_geometry.vertices.len();
                let mut total_indices = res.invalid_geometry.faces.len() * 3;
                let mut total_charts = 0_usize;
                for grp in &res.chart_groups {
                    for ch in &grp.charts {
                        total_verts += ch.original_vertex_count as usize;
                        total_indices += (ch.unified_mesh.face_count() as usize) * 3;
                        total_charts += 1;
                    }
                }
                let mut vertices = Vec::with_capacity(total_verts);
                let mut indices = vec![0_u32; total_indices];
                let mut charts = Vec::with_capacity(total_charts);

                // Invalid geometry first (`xatlas_st.cpp:9642`)
                for &src_v in &res.invalid_geometry.vertices {
                    vertices.push(Vertex {
                        atlas_index: -1,
                        chart_index: -1,
                        uv: [0.0, 0.0],
                        xref: src_v,
                    });
                }
                for (fi, &src_face) in res.invalid_geometry.faces.iter().enumerate() {
                    let out_off = (src_face as usize) * 3;
                    for j in 0..3 {
                        indices[out_off + j] = res.invalid_geometry.indices[fi * 3 + j];
                    }
                }

                for grp in &res.chart_groups {
                    for ch in &grp.charts {
                        let first_vertex = vertices.len() as u32;
                        let pc = &pack_charts[global_chart_index];
                        let atlas_index = pc.atlas_index;
                        for v in 0..(ch.original_vertex_count as usize) {
                            let uv = ch.unified_mesh.texcoords
                                [ch.chart_vertex_to_unified_vertex_map[v] as usize];
                            vertices.push(Vertex {
                                atlas_index,
                                chart_index: global_chart_index as i32,
                                uv: [uv.x.max(0.0_f32), uv.y.max(0.0_f32)],
                                xref: ch.vertex_to_source_vertex_map[v],
                            });
                        }
                        let fc = ch.unified_mesh.face_count() as usize;
                        for f in 0..fc {
                            let out_off = (ch.face_to_source_face_map[f] as usize) * 3;
                            for j in 0..3 {
                                indices[out_off + j] =
                                    first_vertex + ch.original_indices[f * 3 + j];
                            }
                        }
                        charts.push(Chart {
                            faces: ch.face_to_source_face_map.clone(),
                            atlas_index: atlas_index.max(0) as u32,
                            chart_type: if ch.is_invalid {
                                ChartType::Invalid
                            } else {
                                ch.chart_type
                            },
                            material: ch.material,
                        });
                        global_chart_index += 1;
                    }
                }

                out_meshes.push(Mesh {
                    charts,
                    indices,
                    vertices,
                });
            }
            XaComputedMesh::UvMesh(res) => {
                let uvs = uv_mesh_packed_texcoords[mi]
                    .as_deref()
                    .unwrap_or(&res.texcoords);
                let mut vertices = Vec::with_capacity(uvs.len());
                for (v, &uv) in uvs.iter().enumerate() {
                    let mc = res.vertex_to_chart_map[v];
                    if mc == u32::MAX {
                        vertices.push(Vertex {
                            atlas_index: -1,
                            chart_index: -1,
                            uv: [uv.x, uv.y],
                            xref: v as u32,
                        });
                    } else {
                        let gi = global_chart_index + (mc as usize);
                        let pc = &pack_charts[gi];
                        vertices.push(Vertex {
                            atlas_index: pc.atlas_index,
                            chart_index: gi as i32,
                            uv: [uv.x, uv.y],
                            xref: v as u32,
                        });
                    }
                }
                let mut charts = Vec::with_capacity(res.charts.len());
                for uch in &res.charts {
                    let pc = &pack_charts[global_chart_index];
                    charts.push(Chart {
                        faces: uch.faces.clone(),
                        atlas_index: pc.atlas_index.max(0) as u32,
                        chart_type: ChartType::Planar,
                        material: uch.material,
                    });
                    global_chart_index += 1;
                }
                out_meshes.push(Mesh {
                    charts,
                    indices: res.indices.clone(),
                    vertices,
                });
            }
        }
    }

    out_meshes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_mod_u64_matches_exact_remainder() {
        for d in [2_u32, 3, 5, 17, 63, 64, 65, 513, 514, 2048, 65535, u32::MAX] {
            let fm = FastModU64::new(d);
            for v in [
                0_u32,
                1,
                d - 1,
                d,
                d.saturating_add(1),
                u32::MAX / 2,
                u32::MAX,
            ] {
                assert_eq!(fm.rem(v), v % d, "v={v}, d={d}");
            }
        }
    }

    #[test]
    fn sparse_and_solid_can_blit_match_reference_can_blit() {
        let mut rng = KissRng::new();
        let mut atlas = XaBitImage::new(131, 97);
        for _ in 0..350 {
            let x = rng.get_range(130);
            let y = rng.get_range(96);
            atlas.set(x, y);
        }
        let mut scratch = Vec::new();
        let mut sparse = XaSparseBitImage::default();

        // Test both solid rectangles (<= 64 and > 64) and irregular shapes
        for (cw, ch, solid) in [
            (13, 19, true),
            (64, 7, true),
            (75, 9, true),
            (23, 17, false),
        ] {
            let mut chart = XaBitImage::new(cw, ch);
            for y in 0..ch {
                for x in 0..cw {
                    if solid || ((x + y) % 3 != 0 && x >= 1 && y >= 1) {
                        chart.set(x, y);
                    }
                }
            }
            sparse.load_bit_image(&chart, true, &mut scratch);
            assert_eq!(sparse.is_solid_rect, solid);
            let probes = if cfg!(miri) { 40 } else { 400 };
            for _ in 0..probes {
                let ox = rng.get_range(135);
                let oy = rng.get_range(100);
                let expected = atlas.can_blit(&chart, ox, oy);
                assert_eq!(atlas.can_blit_sparse(&sparse, ox, oy), expected);
                if solid && cw <= 64 && ox + cw <= atlas.width && oy + ch <= atlas.height {
                    let mask = if cw == 64 {
                        u64::MAX
                    } else {
                        (1_u64 << cw) - 1
                    };
                    assert_eq!(
                        atlas.can_blit_solid_u64_inbounds(mask, ch, ox, oy),
                        expected
                    );
                }
                if solid && cw <= 128 && ox + cw <= atlas.width && oy + ch <= atlas.height {
                    assert_eq!(atlas.can_blit_solid_u128_inbounds(cw, ch, ox, oy), expected);
                }
            }
        }
    }

    #[test]
    fn has_free_rect_matches_exhaustive_can_blit() {
        let mut rng = KissRng::new();
        let mut atlas = XaBitImage::new(71, 45);
        for _ in 0..220 {
            let x = rng.get_range(70);
            let y = rng.get_range(44);
            atlas.set(x, y);
        }
        let mut scratch = Vec::new();
        for (rw, rh) in [(4_u32, 4), (7, 5), (12, 9), (19, 13), (71, 45)] {
            let mut rect = XaBitImage::new(rw, rh);
            for y in 0..rh {
                for x in 0..rw {
                    rect.set(x, y);
                }
            }
            let mut exhaustive = false;
            'outer: for oy in 0..=(atlas.height - rh) {
                for ox in 0..=(atlas.width - rw) {
                    if atlas.can_blit(&rect, ox, oy) {
                        exhaustive = true;
                        break 'outer;
                    }
                }
            }
            assert_eq!(
                atlas.has_free_rect(rw, rh, &mut scratch),
                exhaustive,
                "mismatch for {rw}x{rh}"
            );
        }
    }
}
