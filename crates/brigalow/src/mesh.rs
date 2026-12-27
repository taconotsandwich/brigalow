//! Stage 1: Strided mesh validation, N-gon fan triangulation, deterministic `FxBuildHasher`
//! spatial vertex welding, and half-edge manifold adjacency construction.

use alloc::vec;
use alloc::vec::Vec;
use glam::{Vec2, Vec3};
use hashbrown::HashMap;
use rustc_hash::FxBuildHasher;
use smallvec::SmallVec;

use crate::types::{AddMeshError, IndexFormat, MeshDecl, UvMeshDecl};

/// Sentinel half-edge / face index representing an open boundary (`u32::MAX`).
pub const INVALID_INDEX: u32 = u32::MAX;

#[derive(Clone, Debug)]
pub(crate) struct InternalMesh {
    pub input_vertex_count: u32,
    pub is_uv_mesh: bool,
    pub positions: Vec<Vec3>,
    pub normals: Option<Vec<Vec3>>,
    pub input_uvs: Option<Vec<Vec2>>,
    /// Triangulated original input vertex indices (`3 * num_tris`).
    pub tri_orig_verts: Vec<[u32; 3]>,
    /// Welded position canonical vertex indices (`3 * num_tris`).
    pub tri_weld_verts: Vec<[u32; 3]>,
    pub tri_normals: Vec<Vec3>,
    pub tri_areas: Vec<f32>,
    pub tri_ignored: Vec<bool>,
    pub tri_material: Vec<u32>,
    /// Opposite half-edge index for each `he = 3 * tri + local_edge` (`INVALID_INDEX` if boundary/seam).
    pub halfedge_twin: Vec<u32>,
}

impl InternalMesh {
    #[inline]
    pub const fn num_tris(&self) -> usize {
        self.tri_orig_verts.len()
    }

    #[cfg(any(kani, test))]
    #[inline]
    pub const fn halfedge_next(he: u32) -> u32 {
        let tri = he / 3;
        let e = he % 3;
        tri * 3 + if e == 2 { 0 } else { e + 1 }
    }

    #[cfg(any(kani, test))]
    #[inline]
    pub const fn halfedge_prev(he: u32) -> u32 {
        let tri = he / 3;
        let e = he % 3;
        tri * 3 + if e == 0 { 2 } else { e - 1 }
    }

    #[allow(clippy::too_many_lines)]
    pub fn from_mesh_decl(decl: &MeshDecl<'_>) -> Result<Self, AddMeshError> {
        let vcount = decl.vertex_count as usize;
        if vcount == 0 {
            if decl.vertex_position_stride != 0 && decl.vertex_position_stride < 12 {
                return Err(AddMeshError::Error);
            }
            if decl.vertex_normal_data.is_some()
                && decl.vertex_normal_stride != 0
                && decl.vertex_normal_stride < 12
            {
                return Err(AddMeshError::Error);
            }
            if decl.vertex_uv_data.is_some()
                && decl.vertex_uv_stride != 0
                && decl.vertex_uv_stride < 8
            {
                return Err(AddMeshError::Error);
            }
            if decl.face_count != 0 {
                return Err(AddMeshError::InvalidFaceVertexCount);
            }
            if decl.index_count != 0 {
                return Err(AddMeshError::InvalidIndexCount);
            }
            return Ok(Self::empty(0, false));
        }

        let pos_stride = if decl.vertex_position_stride == 0 {
            12_usize
        } else {
            decl.vertex_position_stride as usize
        };
        if pos_stride < 12 {
            return Err(AddMeshError::Error);
        }
        let needed_pos_bytes = (vcount - 1)
            .checked_mul(pos_stride)
            .and_then(|o| o.checked_add(12))
            .ok_or(AddMeshError::Error)?;
        if decl.vertex_position_data.len() < needed_pos_bytes {
            return Err(AddMeshError::Error);
        }

        let mut positions = Vec::with_capacity(vcount);
        for i in 0..vcount {
            let off = i * pos_stride;
            let p = read_vec3_le(decl.vertex_position_data, off).ok_or(AddMeshError::Error)?;
            if !p.is_finite() {
                return Err(AddMeshError::Error);
            }
            positions.push(p);
        }

        let normals = if let Some(nbuf) = decl.vertex_normal_data {
            let nstride = if decl.vertex_normal_stride == 0 {
                12_usize
            } else {
                decl.vertex_normal_stride as usize
            };
            if nstride < 12 {
                return Err(AddMeshError::Error);
            }
            let needed = (vcount - 1)
                .checked_mul(nstride)
                .and_then(|o| o.checked_add(12))
                .ok_or(AddMeshError::Error)?;
            if nbuf.len() < needed {
                return Err(AddMeshError::Error);
            }
            let mut out = Vec::with_capacity(vcount);
            for i in 0..vcount {
                out.push(
                    read_vec3_le(nbuf, i * nstride)
                        .ok_or(AddMeshError::Error)?
                        .normalize_or_zero(),
                );
            }
            Some(out)
        } else {
            None
        };

        let input_uvs = if let Some(ubuf) = decl.vertex_uv_data {
            let ustride = if decl.vertex_uv_stride == 0 {
                8_usize
            } else {
                decl.vertex_uv_stride as usize
            };
            if ustride < 8 {
                return Err(AddMeshError::Error);
            }
            let needed = (vcount - 1)
                .checked_mul(ustride)
                .and_then(|o| o.checked_add(8))
                .ok_or(AddMeshError::Error)?;
            if ubuf.len() < needed {
                return Err(AddMeshError::Error);
            }
            let mut out = Vec::with_capacity(vcount);
            for i in 0..vcount {
                let uv = read_vec2_le(ubuf, i * ustride).ok_or(AddMeshError::Error)?;
                out.push(if uv.is_finite() { uv } else { Vec2::ZERO });
            }
            Some(out)
        } else {
            None
        };

        // Parse & validate polygon faces + indices
        let raw_index_count = if decl.index_data.is_some() {
            decl.index_count as usize
        } else {
            vcount
        };

        let mut tri_orig_verts: Vec<[u32; 3]> = Vec::new();
        let mut tri_ignored: Vec<bool> = Vec::new();
        let mut tri_material: Vec<u32> = Vec::new();

        if let Some(fvc) = decl.face_vertex_count {
            let fcount = decl.face_count as usize;
            if fvc.len() < fcount {
                return Err(AddMeshError::InvalidFaceVertexCount);
            }
            let mut expected_indices = 0_usize;
            for &cnt in fvc.iter().take(fcount) {
                if cnt < 3 {
                    return Err(AddMeshError::InvalidFaceVertexCount);
                }
                expected_indices = expected_indices
                    .checked_add(usize::from(cnt))
                    .ok_or(AddMeshError::InvalidIndexCount)?;
            }
            if expected_indices != raw_index_count {
                return Err(AddMeshError::InvalidIndexCount);
            }
            let mut cursor = 0_usize;
            for (face_idx, &cnt) in fvc.iter().take(fcount).enumerate() {
                let n = usize::from(cnt);
                let ignored = decl
                    .face_ignore_data
                    .and_then(|s| s.get(face_idx).copied())
                    .unwrap_or(false);
                let mat = decl
                    .face_material_data
                    .and_then(|s| s.get(face_idx).copied())
                    .unwrap_or(0);
                let i0 = resolve_index(
                    decl.index_data,
                    decl.index_format,
                    decl.index_offset,
                    cursor,
                    decl.vertex_count,
                )?;
                let mut prev = resolve_index(
                    decl.index_data,
                    decl.index_format,
                    decl.index_offset,
                    cursor + 1,
                    decl.vertex_count,
                )?;
                for k in 2..n {
                    let cur = resolve_index(
                        decl.index_data,
                        decl.index_format,
                        decl.index_offset,
                        cursor + k,
                        decl.vertex_count,
                    )?;
                    tri_orig_verts.push([i0, prev, cur]);
                    tri_ignored.push(ignored);
                    tri_material.push(mat);
                    prev = cur;
                }
                cursor += n;
            }
        } else {
            if !raw_index_count.is_multiple_of(3) {
                return Err(AddMeshError::InvalidIndexCount);
            }
            let num_tris = raw_index_count / 3;
            tri_orig_verts.reserve(num_tris);
            tri_ignored.reserve(num_tris);
            tri_material.reserve(num_tris);
            for t in 0..num_tris {
                let a = resolve_index(
                    decl.index_data,
                    decl.index_format,
                    decl.index_offset,
                    t * 3,
                    decl.vertex_count,
                )?;
                let b = resolve_index(
                    decl.index_data,
                    decl.index_format,
                    decl.index_offset,
                    t * 3 + 1,
                    decl.vertex_count,
                )?;
                let c = resolve_index(
                    decl.index_data,
                    decl.index_format,
                    decl.index_offset,
                    t * 3 + 2,
                    decl.vertex_count,
                )?;
                let ignored = decl
                    .face_ignore_data
                    .and_then(|s| s.get(t).copied())
                    .unwrap_or(false);
                let mat = decl
                    .face_material_data
                    .and_then(|s| s.get(t).copied())
                    .unwrap_or(0);
                tri_orig_verts.push([a, b, c]);
                tri_ignored.push(ignored);
                tri_material.push(mat);
            }
        }

        // Deterministic spatial vertex welding with NaN/Inf-sanitized epsilon
        let safe_eps = if decl.epsilon.is_finite() && decl.epsilon > 0.0 {
            decl.epsilon.max(1.0e-9)
        } else {
            1.0e-9
        };
        let weld_map = weld_positions(&positions, safe_eps);
        let num_tris = tri_orig_verts.len();
        let mut tri_weld_verts = Vec::with_capacity(num_tris);
        let mut tri_normals = Vec::with_capacity(num_tris);
        let mut tri_areas = Vec::with_capacity(num_tris);

        for t in 0..num_tris {
            let [a, b, c] = tri_orig_verts[t];
            let wa = weld_map[a as usize];
            let wb = weld_map[b as usize];
            let wc = weld_map[c as usize];
            tri_weld_verts.push([wa, wb, wc]);

            let pa = positions[a as usize];
            let pb = positions[b as usize];
            let pc = positions[c as usize];
            let cross = (pb - pa).cross(pc - pa);
            let len = cross.length();
            let area = 0.5 * len;
            if len <= 1.0e-12 || wa == wb || wb == wc || wc == wa {
                tri_ignored[t] = true;
                tri_normals.push(Vec3::Z);
                tri_areas.push(0.0);
            } else {
                tri_normals.push(cross / len);
                tri_areas.push(area);
            }
        }

        let halfedge_twin = build_halfedge_twins(
            &tri_orig_verts,
            &tri_weld_verts,
            &tri_ignored,
            &tri_material,
            normals.as_deref(),
            None,
        );

        Ok(Self {
            input_vertex_count: decl.vertex_count,
            is_uv_mesh: false,
            positions,
            normals,
            input_uvs,
            tri_orig_verts,
            tri_weld_verts,
            tri_normals,
            tri_areas,
            tri_ignored,
            tri_material,
            halfedge_twin,
        })
    }

    #[allow(clippy::too_many_lines)]
    pub fn from_uv_mesh_decl(decl: &UvMeshDecl<'_>) -> Result<Self, AddMeshError> {
        let vcount = decl.vertex_count as usize;
        if vcount == 0 {
            if decl.vertex_stride != 0 && decl.vertex_stride < 8 {
                return Err(AddMeshError::Error);
            }
            if decl.index_count != 0 {
                return Err(AddMeshError::InvalidIndexCount);
            }
            return Ok(Self::empty(0, true));
        }
        let stride = if decl.vertex_stride == 0 {
            8_usize
        } else {
            decl.vertex_stride as usize
        };
        if stride < 8 {
            return Err(AddMeshError::Error);
        }
        let needed = (vcount - 1)
            .checked_mul(stride)
            .and_then(|o| o.checked_add(8))
            .ok_or(AddMeshError::Error)?;
        if decl.vertex_uv_data.len() < needed {
            return Err(AddMeshError::Error);
        }

        let mut uvs = Vec::with_capacity(vcount);
        for i in 0..vcount {
            let uv = read_vec2_le(decl.vertex_uv_data, i * stride).ok_or(AddMeshError::Error)?;
            if !uv.is_finite() {
                return Err(AddMeshError::Error);
            }
            uvs.push(uv);
        }

        let raw_index_count = if decl.index_data.is_some() {
            decl.index_count as usize
        } else {
            vcount
        };
        if !raw_index_count.is_multiple_of(3) {
            return Err(AddMeshError::InvalidIndexCount);
        }
        let num_tris = raw_index_count / 3;
        let mut tri_orig_verts = Vec::with_capacity(num_tris);
        let mut tri_ignored = vec![false; num_tris];
        let mut tri_material = Vec::with_capacity(num_tris);

        for (t, ign_slot) in tri_ignored.iter_mut().enumerate() {
            let a = resolve_index(
                decl.index_data,
                decl.index_format,
                decl.index_offset,
                t * 3,
                decl.vertex_count,
            )?;
            let b = resolve_index(
                decl.index_data,
                decl.index_format,
                decl.index_offset,
                t * 3 + 1,
                decl.vertex_count,
            )?;
            let c = resolve_index(
                decl.index_data,
                decl.index_format,
                decl.index_offset,
                t * 3 + 2,
                decl.vertex_count,
            )?;
            tri_orig_verts.push([a, b, c]);
            let mat = decl
                .face_material_data
                .and_then(|s| s.get(t).copied())
                .unwrap_or(0);
            tri_material.push(mat);

            let ua = uvs[a as usize];
            let ub = uvs[b as usize];
            let uc = uvs[c as usize];
            let signed2 = (ub.x - ua.x) * (uc.y - ua.y) - (ub.y - ua.y) * (uc.x - ua.x);
            if 0.5 * signed2.abs() <= 1.0e-12 {
                *ign_slot = true;
            }
        }

        let weld_uv = weld_uv_positions(&uvs, 1.0e-6);
        let mut tri_weld_verts = Vec::with_capacity(num_tris);
        for &[a, b, c] in &tri_orig_verts {
            tri_weld_verts.push([
                weld_uv[a as usize],
                weld_uv[b as usize],
                weld_uv[c as usize],
            ]);
        }
        drop(weld_uv);

        Ok(Self {
            input_vertex_count: decl.vertex_count,
            is_uv_mesh: true,
            positions: Vec::new(),
            normals: None,
            input_uvs: Some(uvs),
            tri_orig_verts,
            tri_weld_verts,
            tri_normals: Vec::new(),
            tri_areas: Vec::new(),
            tri_ignored,
            tri_material,
            halfedge_twin: Vec::new(),
        })
    }

    pub fn rebuild_adjacencies(&mut self, use_input_uvs: bool, fix_winding: bool) {
        if !self.is_uv_mesh && !use_input_uvs && !fix_winding && !self.halfedge_twin.is_empty() {
            return;
        }
        self.halfedge_twin = Vec::new();
        if fix_winding && !self.is_uv_mesh {
            fix_connected_winding(
                &mut self.tri_orig_verts,
                &mut self.tri_weld_verts,
                &mut self.tri_normals,
                &self.tri_ignored,
            );
        }
        let uv_ref = if use_input_uvs || self.is_uv_mesh {
            self.input_uvs.as_deref()
        } else {
            None
        };
        self.halfedge_twin = build_halfedge_twins(
            &self.tri_orig_verts,
            &self.tri_weld_verts,
            &self.tri_ignored,
            &self.tri_material,
            self.normals.as_deref(),
            uv_ref,
        );
    }

    #[inline]
    pub fn release_transient_topology(&mut self) {
        self.halfedge_twin = Vec::new();
    }

    fn empty(input_vertex_count: u32, is_uv_mesh: bool) -> Self {
        Self {
            input_vertex_count,
            is_uv_mesh,
            positions: Vec::new(),
            normals: None,
            input_uvs: None,
            tri_orig_verts: Vec::new(),
            tri_weld_verts: Vec::new(),
            tri_normals: Vec::new(),
            tri_areas: Vec::new(),
            tri_ignored: Vec::new(),
            tri_material: Vec::new(),
            halfedge_twin: Vec::new(),
        }
    }
}

#[inline]
fn read_f32_le(buf: &[u8], off: usize) -> Option<f32> {
    let b = buf.get(off..off + 4)?;
    Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

#[inline]
fn read_vec2_le(buf: &[u8], off: usize) -> Option<Vec2> {
    Some(Vec2::new(
        read_f32_le(buf, off)?,
        read_f32_le(buf, off + 4)?,
    ))
}

#[inline]
fn read_vec3_le(buf: &[u8], off: usize) -> Option<Vec3> {
    Some(Vec3::new(
        read_f32_le(buf, off)?,
        read_f32_le(buf, off + 4)?,
        read_f32_le(buf, off + 8)?,
    ))
}

#[inline]
fn resolve_index(
    index_data: Option<&[u8]>,
    format: IndexFormat,
    index_offset: i32,
    idx_pos: usize,
    vertex_count: u32,
) -> Result<u32, AddMeshError> {
    let raw: i64 = if let Some(ibuf) = index_data {
        match format {
            IndexFormat::UInt16 => {
                let off = idx_pos
                    .checked_mul(2)
                    .ok_or(AddMeshError::InvalidIndexCount)?;
                let b = ibuf
                    .get(off..off + 2)
                    .ok_or(AddMeshError::InvalidIndexCount)?;
                i64::from(u16::from_le_bytes([b[0], b[1]]))
            }
            IndexFormat::UInt32 => {
                let off = idx_pos
                    .checked_mul(4)
                    .ok_or(AddMeshError::InvalidIndexCount)?;
                let b = ibuf
                    .get(off..off + 4)
                    .ok_or(AddMeshError::InvalidIndexCount)?;
                i64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            }
        }
    } else {
        #[allow(clippy::cast_possible_wrap)]
        {
            idx_pos as i64
        }
    };
    let shifted = raw + i64::from(index_offset);
    if shifted < 0 || shifted >= i64::from(vertex_count) {
        return Err(AddMeshError::IndexOutOfRange);
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Ok(shifted as u32)
}

/// Deterministic 2D UV spatial vertex welding using integer 2D grid buckets with `FxBuildHasher`.
pub(crate) fn weld_uv_positions(uvs: &[Vec2], epsilon: f32) -> Vec<u32> {
    const MAX_GRID_COORD: f64 = 4.0e18;
    let n = uvs.len();
    let mut canonical = vec![0_u32; n];
    let safe_eps = if epsilon.is_finite() && epsilon > 0.0 {
        f64::from(epsilon).max(1.0e-9)
    } else {
        1.0e-9
    };
    let inv_cell = 1.0 / (safe_eps * 2.0).max(1.0e-9);
    let eps_sq = safe_eps * safe_eps;
    let mut grid: HashMap<[i64; 2], SmallVec<[u32; 4]>, FxBuildHasher> =
        HashMap::with_capacity_and_hasher(n, FxBuildHasher);

    for (i, &p) in uvs.iter().enumerate() {
        #[allow(clippy::cast_possible_truncation)]
        let self_id = i as u32;
        if !p.is_finite() {
            canonical[i] = self_id;
            continue;
        }
        let fx = libm::floor(f64::from(p.x) * inv_cell);
        let fy = libm::floor(f64::from(p.y) * inv_cell);
        if !fx.is_finite()
            || !fy.is_finite()
            || fx.abs() > MAX_GRID_COORD
            || fy.abs() > MAX_GRID_COORD
        {
            canonical[i] = self_id;
            continue;
        }
        #[allow(clippy::cast_possible_truncation)]
        let cell = [fx as i64, fy as i64];
        let mut found: Option<u32> = None;
        'search: for dx in -1_i64..=1 {
            for dy in -1_i64..=1 {
                let (Some(nx), Some(ny)) = (cell[0].checked_add(dx), cell[1].checked_add(dy))
                else {
                    continue;
                };
                if let Some(bucket) = grid.get(&[nx, ny]) {
                    for &cand in bucket {
                        let q = uvs[cand as usize];
                        let ddx = f64::from(q.x) - f64::from(p.x);
                        let ddy = f64::from(q.y) - f64::from(p.y);
                        if ddx * ddx + ddy * ddy <= eps_sq {
                            found = Some(cand);
                            break 'search;
                        }
                    }
                }
            }
        }
        if let Some(c) = found {
            canonical[i] = c;
        } else {
            canonical[i] = self_id;
            grid.entry(cell).or_default().push(self_id);
        }
    }
    canonical
}

fn weld_positions_small(positions: &[Vec3], eps_sq: f64) -> Vec<u32> {
    let n = positions.len();
    let mut canonical = vec![0_u32; n];
    let mut i = 0_usize;
    while i < n {
        #[allow(clippy::cast_possible_truncation)]
        let self_id = i as u32;
        let p = positions[i];
        if !p.is_finite() {
            canonical[i] = self_id;
            i += 1;
            continue;
        }
        let mut found = self_id;
        let mut j = 0_usize;
        while j < i {
            if canonical[j] as usize == j {
                let q = positions[j];
                if q.is_finite() {
                    let ddx = f64::from(q.x) - f64::from(p.x);
                    let ddy = f64::from(q.y) - f64::from(p.y);
                    let ddz = f64::from(q.z) - f64::from(p.z);
                    if ddx * ddx + ddy * ddy + ddz * ddz <= eps_sq {
                        #[allow(clippy::cast_possible_truncation)]
                        {
                            found = j as u32;
                        }
                        break;
                    }
                }
            }
            j += 1;
        }
        canonical[i] = found;
        i += 1;
    }
    canonical
}

pub(crate) fn weld_positions(positions: &[Vec3], epsilon: f32) -> Vec<u32> {
    const MAX_GRID_COORD: f64 = 4.0e18;
    let n = positions.len();
    let safe_eps = if epsilon.is_finite() && epsilon > 0.0 {
        f64::from(epsilon).max(1.0e-9)
    } else {
        1.0e-9
    };
    let eps_sq = safe_eps * safe_eps;
    if n <= 16 {
        return weld_positions_small(positions, eps_sq);
    }
    let mut canonical = vec![0_u32; n];
    let inv_cell = 1.0 / (safe_eps * 2.0).max(1.0e-9);
    let mut grid: HashMap<[i64; 3], SmallVec<[u32; 4]>, FxBuildHasher> =
        HashMap::with_capacity_and_hasher(n, FxBuildHasher);

    for (i, &p) in positions.iter().enumerate() {
        #[allow(clippy::cast_possible_truncation)]
        let self_id = i as u32;
        if !p.is_finite() {
            canonical[i] = self_id;
            continue;
        }
        let fx = libm::floor(f64::from(p.x) * inv_cell);
        let fy = libm::floor(f64::from(p.y) * inv_cell);
        let fz = libm::floor(f64::from(p.z) * inv_cell);
        if !fx.is_finite()
            || !fy.is_finite()
            || !fz.is_finite()
            || fx.abs() > MAX_GRID_COORD
            || fy.abs() > MAX_GRID_COORD
            || fz.abs() > MAX_GRID_COORD
        {
            canonical[i] = self_id;
            continue;
        }
        #[allow(clippy::cast_possible_truncation)]
        let cell = [fx as i64, fy as i64, fz as i64];
        let mut found: Option<u32> = None;
        'search: for dx in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dz in -1_i64..=1 {
                    let (Some(nx), Some(ny), Some(nz)) = (
                        cell[0].checked_add(dx),
                        cell[1].checked_add(dy),
                        cell[2].checked_add(dz),
                    ) else {
                        continue;
                    };
                    if let Some(bucket) = grid.get(&[nx, ny, nz]) {
                        for &cand in bucket {
                            let q = positions[cand as usize];
                            let ddx = f64::from(q.x) - f64::from(p.x);
                            let ddy = f64::from(q.y) - f64::from(p.y);
                            let ddz = f64::from(q.z) - f64::from(p.z);
                            if ddx * ddx + ddy * ddy + ddz * ddz <= eps_sq {
                                found = Some(cand);
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        if let Some(c) = found {
            canonical[i] = c;
        } else {
            canonical[i] = self_id;
            grid.entry(cell).or_default().push(self_id);
        }
    }
    canonical
}

fn build_halfedge_twins(
    tri_orig: &[[u32; 3]],
    tri_weld: &[[u32; 3]],
    tri_ignored: &[bool],
    tri_material: &[u32],
    vtx_normals: Option<&[Vec3]>,
    vtx_uvs: Option<&[Vec2]>,
) -> Vec<u32> {
    let num_tris = tri_weld.len();
    let num_he = num_tris * 3;
    let mut twins = vec![INVALID_INDEX; num_he];
    // Directed edge map `(weld_u, weld_v) -> SmallVec<[u32; 2]>`
    let mut directed: HashMap<(u32, u32), SmallVec<[u32; 2]>, FxBuildHasher> =
        HashMap::with_capacity_and_hasher(num_he, FxBuildHasher);

    for (t, &wv) in tri_weld.iter().enumerate() {
        if tri_ignored[t] {
            continue;
        }
        for e in 0..3 {
            let u = wv[e];
            let v = wv[(e + 1) % 3];
            #[allow(clippy::cast_possible_truncation)]
            let he = (t * 3 + e) as u32;
            directed.entry((u, v)).or_default().push(he);
        }
    }

    for (t, &wv) in tri_weld.iter().enumerate() {
        if tri_ignored[t] {
            continue;
        }
        for e in 0..3 {
            let he = t * 3 + e;
            if twins[he] != INVALID_INDEX {
                continue;
            }
            let u = wv[e];
            let v = wv[(e + 1) % 3];
            // Manifold opposite edge must run `(v, u)`
            let Some(cands) = directed.get(&(v, u)) else {
                continue;
            };
            // Non-manifold (>1 opposite candidates): treat as seam boundary for safety
            if cands.len() != 1 {
                continue;
            }
            let opp = cands[0] as usize;
            if twins[opp] != INVALID_INDEX {
                continue;
            }
            let opp_t = opp / 3;
            let opp_e = opp % 3;
            if tri_material[t] != tri_material[opp_t] {
                continue;
            }
            let oa0 = tri_orig[t][e] as usize;
            let oa1 = tri_orig[t][(e + 1) % 3] as usize;
            let ob0 = tri_orig[opp_t][opp_e] as usize;
            let ob1 = tri_orig[opp_t][(opp_e + 1) % 3] as usize;

            if let Some(nrms) = vtx_normals {
                // `oa0` pairs with `ob1`, `oa1` pairs with `ob0`
                if nrms[oa0].dot(nrms[ob1]) < 0.999 || nrms[oa1].dot(nrms[ob0]) < 0.999 {
                    continue;
                }
            }
            if let Some(uvs) = vtx_uvs {
                if uvs[oa0].distance_squared(uvs[ob1]) > 1.0e-10
                    || uvs[oa1].distance_squared(uvs[ob0]) > 1.0e-10
                {
                    continue;
                }
            }

            #[allow(clippy::cast_possible_truncation)]
            {
                twins[he] = opp as u32;
                twins[opp] = he as u32;
            }
        }
    }
    twins
}

fn fix_connected_winding(
    tri_orig: &mut [[u32; 3]],
    tri_weld: &mut [[u32; 3]],
    tri_normals: &mut [Vec3],
    tri_ignored: &[bool],
) {
    type UndirectedEdgeMap = HashMap<(u32, u32), SmallVec<[(usize, u32, u32); 2]>, FxBuildHasher>;
    let n = tri_weld.len();
    let mut undirected: UndirectedEdgeMap = HashMap::with_capacity_and_hasher(n * 3, FxBuildHasher);
    for (t, &wv) in tri_weld.iter().enumerate() {
        if tri_ignored[t] {
            continue;
        }
        for e in 0..3 {
            let u = wv[e];
            let v = wv[(e + 1) % 3];
            let key = if u < v { (u, v) } else { (v, u) };
            undirected.entry(key).or_default().push((t, u, v));
        }
    }
    let mut visited = vec![false; n];
    let mut queue = Vec::new();
    for start in 0..n {
        if visited[start] || tri_ignored[start] {
            continue;
        }
        visited[start] = true;
        queue.push(start);
        while let Some(cur) = queue.pop() {
            let wv = tri_weld[cur];
            for e in 0..3 {
                let u = wv[e];
                let v = wv[(e + 1) % 3];
                let key = if u < v { (u, v) } else { (v, u) };
                if let Some(entries) = undirected.get(&key) {
                    if entries.len() == 2 {
                        for &(nb_t, nb_u, nb_v) in entries {
                            if nb_t != cur && !visited[nb_t] {
                                visited[nb_t] = true;
                                // Consistent winding requires opposite edge direction `(nb_u == v && nb_v == u)`
                                if nb_u == u && nb_v == v {
                                    tri_orig[nb_t].swap(1, 2);
                                    tri_weld[nb_t].swap(1, 2);
                                    tri_normals[nb_t] = -tri_normals[nb_t];
                                }
                                queue.push(nb_t);
                            }
                        }
                    }
                }
            }
        }
    }
}
