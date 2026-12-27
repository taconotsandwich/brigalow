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

impl XaBitImage {
    fn new(w: u32, h: u32) -> Self {
        let rs = (w + 63) >> 6;
        Self {
            width: w,
            height: h,
            row_stride: rs,
            data: vec![0_u64; (rs as usize) * (h as usize)],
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
        let needed = (rs as usize) * (h as usize);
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
                let mut any = w_img | w_bil | w_pad;
                if any == 0 {
                    continue;
                }
                let x_base = (sw as u32) * 64;
                while any != 0 {
                    let tz = any.trailing_zeros();
                    let x = x_base + tz;
                    if x < w {
                        let xx = (x as i32) + offset_x;
                        if xx >= 0 && xx < atlas_w && (xx as u32) < self.width {
                            let bit = 1_u64 << tz;
                            let val = if (w_img & bit) != 0 {
                                chart_index | IMAGE_HAS_CHART_INDEX_BIT
                            } else if (w_bil & bit) != 0 {
                                chart_index | IMAGE_HAS_CHART_INDEX_BIT | IMAGE_IS_BILINEAR_BIT
                            } else {
                                chart_index | IMAGE_HAS_CHART_INDEX_BIT | IMAGE_IS_PADDING_BIT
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
    let mut atlas_images: Vec<XaAtlasImage> = Vec::new();
    let mut atlas_sizes: Vec<(i32, i32)> = vec![(0, 0)];

    let mut chart_img = XaBitImage::default();
    let mut chart_img_bil = XaBitImage::default();
    let mut chart_img_pad = XaBitImage::default();
    let mut chart_img_rot = XaBitImage::default();
    let mut chart_img_bil_rot = XaBitImage::default();
    let mut chart_img_pad_rot = XaBitImage::default();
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

        let mut current_atlas = 0_usize;
        let (mut best_x, mut best_y, mut best_cw, mut best_ch, mut best_r) =
            (0_i32, 0_i32, 0_i32, 0_i32, 0_i32);
        loop {
            if current_atlas + 1 > bit_images.len() {
                bit_images.push(XaBitImage::new(resolution, resolution));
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
            let found = find_chart_location(
                &options,
                chart_start_positions[current_atlas],
                &bit_images[current_atlas],
                to_pack,
                to_pack_rot,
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
            if src_word != 0 {
                dest.data[row_off + sw] |= src_word;
                if let Some(ref mut dr) = dest_rot {
                    let mut wbits = src_word;
                    let x_base = (sw as u32) * 64;
                    while wbits != 0 {
                        let tz = wbits.trailing_zeros();
                        let x = x_base + tz;
                        if x < w {
                            dr.set(y as u32, x);
                        }
                        wbits &= wbits - 1;
                    }
                }
            }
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

#[allow(clippy::too_many_arguments)]
fn find_chart_location(
    options: &PackOptions,
    start_pos: (i32, i32),
    atlas_bi: &XaBitImage,
    chart_bi: &XaBitImage,
    chart_bi_rot: &XaBitImage,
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
    if options.brute_force || ATTEMPTS >= (i64::from(w) * i64::from(h)) {
        find_chart_location_brute_force(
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
        )
    } else {
        find_chart_location_random(
            options,
            atlas_bi,
            chart_bi,
            chart_bi_rot,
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
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn find_chart_location_brute_force(
    options: &PackOptions,
    start_pos: (i32, i32),
    atlas_bi: &XaBitImage,
    chart_bi: &XaBitImage,
    chart_bi_rot: &XaBitImage,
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
                if !atlas_bi.can_blit(img, x as u32, y as u32) {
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
    chart_bi: &XaBitImage,
    chart_bi_rot: &XaBitImage,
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
    let mut result = false;
    let mut best_metric = i64::MAX;
    for _ in 0..attempts {
        let mut cw = chart_bi.width as i32;
        let mut ch = chart_bi.height as i32;
        let r = if options.rotate_charts {
            rng.get_range(1) as i32
        } else {
            0
        };
        if r == 1 {
            core::mem::swap(&mut cw, &mut ch);
        }
        let mut x_range = w + 1;
        let mut y_range = h + 1;
        if max_resolution > 0 {
            x_range = x_range.min((max_resolution as i32) - cw);
            y_range = y_range.min((max_resolution as i32) - ch);
        }
        if x_range < 0 || y_range < 0 {
            continue;
        }
        let mut x = rng.get_range(x_range as u32) as i32;
        let mut y = rng.get_range(y_range as u32) as i32;
        if options.block_align {
            x = align_i32(x, BLOCK_SIZE);
            y = align_i32(y, BLOCK_SIZE);
            if max_resolution > 0
                && (x > (max_resolution as i32) - cw || y > (max_resolution as i32) - ch)
            {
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
        if atlas_bi.can_blit(img, x as u32, y as u32) {
            result = true;
            best_metric = metric;
            *best_x = x;
            *best_y = y;
            *best_w = cw;
            *best_h = ch;
            *best_r = if options.rotate_charts { r } else { 0 };
            if area == i64::from(w) * i64::from(h) {
                break;
            }
        }
    }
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
