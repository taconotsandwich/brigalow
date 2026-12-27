//! Stage 3: Planar/Ortho projection, Least-Squares Conformal Maps (`LSCM`) via `#![no_std]`
//! CSR Jacobi-preconditioned Conjugate Gradient (`tol = 1e-6`), `UniformGrid2` self-intersection
//! verification, and `Piecewise` chart-splitting fallback.

use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;
use glam::{Vec2, Vec3};
use hashbrown::{HashMap, HashSet};
use rustc_hash::FxBuildHasher;
use smallvec::SmallVec;

use crate::mesh::{InternalMesh, INVALID_INDEX};
use crate::segment::{is_topological_disk, SegmentedChart};
use crate::types::{ChartOptions, ChartType};

/// Stateful custom UV parameterization callback slice signature.
pub type ParamCallback<'a> = &'a mut dyn FnMut(&[[f32; 3]], &mut [[f32; 2]], &[u32]);

#[derive(Copy, Clone, Debug)]
pub(crate) struct FlatParamChart {
    pub mesh_index: u32,
    pub material: u32,
    pub chart_type: ChartType,
    pub face_start: u32,
    pub face_len: u32,
    pub parametric_area_2d: f32,
}

#[derive(Clone, Debug)]
pub(crate) struct ParameterizedChart {
    pub mesh_index: usize,
    pub material: u32,
    pub chart_type: ChartType,
    pub faces: Vec<u32>,
    /// Per-face corner UVs in chart-local coordinates (area-scaled to match 3D surface area).
    pub face_uvs: Vec<[Vec2; 3]>,
    pub surface_area_3d: f32,
    pub parametric_area_2d: f32,
}

/// Compressed Sparse Row (`CSR`) symmetric matrix for `#![no_std]` + `alloc` Jacobi-PCG solving.
#[derive(Clone, Debug)]
pub struct CsrMatrix {
    /// Number of rows / columns.
    pub dim: usize,
    /// Row pointer offsets (`len == dim + 1`).
    pub row_ptr: Vec<usize>,
    /// Column indices (`len == values.len()`).
    pub col_idx: Vec<usize>,
    /// Non-zero entries (`f64` for LSCM normal-equation stability).
    pub values: Vec<f64>,
    /// Main diagonal entries (`len == dim`).
    pub diag: Vec<f64>,
}

impl CsrMatrix {
    /// Builds a `CsrMatrix` from coordinate triplets `(row, col, val)`.
    #[must_use]
    pub fn from_triplets(dim: usize, triplets: &[(usize, usize, f64)]) -> Self {
        let mut row_maps: Vec<SmallVec<[(usize, f64); 12]>> = vec![SmallVec::new(); dim];
        for &(r, c, v) in triplets {
            if r >= dim || c >= dim || !v.is_finite() || v.abs() == 0.0 {
                continue;
            }
            let row = &mut row_maps[r];
            let mut idx = 0_usize;
            while idx < row.len() {
                if row[idx].0 == c {
                    row[idx].1 += v;
                    break;
                }
                idx += 1;
            }
            if idx == row.len() {
                row.push((c, v));
            }
        }

        let mut row_ptr = Vec::with_capacity(dim + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        let mut diag = vec![1.0_f64; dim];
        row_ptr.push(0);

        for (r, row) in row_maps.iter_mut().enumerate() {
            if row.len() <= 16 {
                let mut i = 1_usize;
                while i < row.len() {
                    let cur = row[i];
                    let mut j = i;
                    while j > 0 && row[j - 1].0 > cur.0 {
                        row[j] = row[j - 1];
                        j -= 1;
                    }
                    row[j] = cur;
                    i += 1;
                }
            } else {
                row.sort_unstable_by_key(|&(c, _)| c);
            }
            for &(c, v) in row.iter() {
                if !v.is_finite() || v.abs() == 0.0 {
                    continue;
                }
                if r == c && v.abs() > 1.0e-18 {
                    diag[r] = v;
                }
                col_idx.push(c);
                values.push(v);
            }
            row_ptr.push(col_idx.len());
        }

        Self {
            dim,
            row_ptr,
            col_idx,
            values,
            diag,
        }
    }

    /// Computes `out = self * x`.
    pub fn mul_vec(&self, x: &[f64], out: &mut [f64]) {
        let limit = self.dim.min(out.len());
        if x.len() < self.dim {
            out[..limit].fill(0.0);
            return;
        }
        for (r, out_slot) in out.iter_mut().enumerate().take(limit) {
            let mut sum = 0.0_f64;
            for idx in self.row_ptr[r]..self.row_ptr[r + 1] {
                sum += self.values[idx] * x[self.col_idx[idx]];
            }
            *out_slot = sum;
        }
    }

    /// Solves `A x = b` via Jacobi-preconditioned Conjugate Gradient (`tol`, `max_iter`).
    #[must_use]
    pub fn solve_jacobi_pcg(&self, b: &[f64], tol: f64, max_iter: usize) -> Vec<f64> {
        let n = self.dim;
        let mut x = vec![0.0_f64; n];
        if n == 0 || b.len() < n || !tol.is_finite() {
            return x;
        }
        let b = &b[..n];
        if b.iter().any(|v| !v.is_finite()) {
            return x;
        }
        let inv_diag: Vec<f64> = self
            .diag
            .iter()
            .map(|&d| if d > 1.0e-15 { 1.0 / d } else { 1.0 })
            .collect();

        let b_norm = libm::sqrt(dot_f64(b, b));
        if b_norm <= 1.0e-15 {
            return x;
        }
        let tol_scaled = tol * b_norm.max(1.0);
        let abs_tol_sq = tol_scaled * tol_scaled;

        let mut r = b.to_vec();
        let mut z: Vec<f64> = r.iter().zip(&inv_diag).map(|(&ri, &di)| ri * di).collect();
        let mut p = z.clone();
        let mut ap = vec![0.0_f64; n];
        let mut rz = dot_f64(&r, &z);

        for _ in 0..max_iter {
            if dot_f64(&r, &r) <= abs_tol_sq {
                break;
            }
            self.mul_vec(&p, &mut ap);
            let pap = dot_f64(&p, &ap);
            if pap <= 1.0e-24 || !pap.is_finite() {
                break;
            }
            let alpha = rz / pap;
            for i in 0..n {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }
            if dot_f64(&r, &r) <= abs_tol_sq {
                break;
            }
            for i in 0..n {
                z[i] = r[i] * inv_diag[i];
            }
            let rz_new = dot_f64(&r, &z);
            if rz.abs() <= 1.0e-30 {
                break;
            }
            let beta = rz_new / rz;
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
            rz = rz_new;
        }
        x
    }
}

#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

pub(crate) fn parameterize_segmented_chart(
    seg: SegmentedChart,
    mesh: &InternalMesh,
    options: &ChartOptions,
) -> Vec<ParameterizedChart> {
    if mesh.is_uv_mesh {
        return vec![parameterize_existing_uv_chart(seg, mesh)];
    }
    let mut results = Vec::new();
    parameterize_recursive(&seg, mesh, options, 0, &mut results);
    results
}

fn parameterize_existing_uv_chart(seg: SegmentedChart, mesh: &InternalMesh) -> ParameterizedChart {
    let uvs = mesh.input_uvs.as_deref().unwrap_or(&[]);
    let mut face_uvs = Vec::with_capacity(seg.faces.len());
    let mut area_2d = 0.0_f32;
    for &f in &seg.faces {
        let [a, b, c] = mesh.tri_orig_verts[f as usize];
        let ua = uvs.get(a as usize).copied().unwrap_or(Vec2::ZERO);
        let ub = uvs.get(b as usize).copied().unwrap_or(Vec2::ZERO);
        let uc = uvs.get(c as usize).copied().unwrap_or(Vec2::ZERO);
        area_2d += 0.5 * ((ub.x - ua.x) * (uc.y - ua.y) - (ub.y - ua.y) * (uc.x - ua.x)).abs();
        face_uvs.push([ua, ub, uc]);
    }
    ParameterizedChart {
        mesh_index: seg.mesh_index,
        material: seg.material,
        chart_type: ChartType::Planar,
        faces: seg.faces,
        face_uvs,
        surface_area_3d: area_2d.max(1.0e-6),
        parametric_area_2d: area_2d.max(1.0e-6),
    }
}

fn parameterize_recursive(
    seg: &SegmentedChart,
    mesh: &InternalMesh,
    options: &ChartOptions,
    depth: u32,
    out: &mut Vec<ParameterizedChart>,
) {
    let surf_area: f32 = seg
        .faces
        .iter()
        .map(|&f| mesh.tri_areas[f as usize])
        .sum::<f32>()
        .max(1.0e-8);

    // Single triangle is always planar & flip-free
    if seg.faces.len() == 1 {
        let f = seg.faces[0] as usize;
        let uv_tri = project_single_triangle(mesh, f);
        let ctype = if depth > 0 {
            ChartType::Piecewise
        } else {
            ChartType::Planar
        };
        let mut chart = build_scaled_chart(seg, ctype, vec![uv_tri], surf_area);
        apply_custom_param_if_set(&mut chart, mesh, options);
        out.push(chart);
        return;
    }

    // 1. Planar fast-path
    if seg.initial_type == ChartType::Planar {
        let planar_uvs = project_faces_onto_plane(mesh, &seg.faces, seg.proxy_normal);
        if validate_chart_uvs(mesh, &seg.faces, &planar_uvs) {
            let ctype = if depth > 0 {
                ChartType::Piecewise
            } else {
                ChartType::Planar
            };
            let mut chart = build_scaled_chart(seg, ctype, planar_uvs, surf_area);
            apply_custom_param_if_set(&mut chart, mesh, options);
            out.push(chart);
            return;
        }
    }

    // 2. Low-curvature Ortho projection trial
    let max_ndev = seg
        .faces
        .iter()
        .map(|&f| 1.0 - mesh.tri_normals[f as usize].dot(seg.proxy_normal))
        .fold(0.0_f32, f32::max);
    if max_ndev < 0.08 {
        let ortho_uvs = project_faces_onto_plane(mesh, &seg.faces, seg.proxy_normal);
        if validate_chart_uvs(mesh, &seg.faces, &ortho_uvs) {
            let ctype = if depth > 0 {
                ChartType::Piecewise
            } else {
                ChartType::Ortho
            };
            let mut chart = build_scaled_chart(seg, ctype, ortho_uvs, surf_area);
            apply_custom_param_if_set(&mut chart, mesh, options);
            out.push(chart);
            return;
        }
    }

    // 3. Full Least-Squares Conformal Maps (`LSCM`) via CSR Jacobi-PCG
    if let Some(lscm_uvs) = solve_chart_lscm(mesh, &seg.faces) {
        if validate_chart_uvs(mesh, &seg.faces, &lscm_uvs) {
            let ctype = if depth > 0 {
                ChartType::Piecewise
            } else {
                ChartType::Lscm
            };
            let mut chart = build_scaled_chart(seg, ctype, lscm_uvs, surf_area);
            apply_custom_param_if_set(&mut chart, mesh, options);
            out.push(chart);
            return;
        }
    }

    // 4. Piecewise fallback: bisect chart into two connected halves (or individual triangles at max depth)
    if depth < 8 {
        if let Some((part_a, part_b)) = bisect_chart_faces(mesh, &seg.faces) {
            for sub_faces in [part_a, part_b] {
                let n_avg = average_normal(mesh, &sub_faces);
                let sub_seg = SegmentedChart {
                    mesh_index: seg.mesh_index,
                    material: seg.material,
                    faces: sub_faces,
                    initial_type: ChartType::Piecewise,
                    proxy_normal: n_avg,
                };
                parameterize_recursive(&sub_seg, mesh, options, depth + 1, out);
            }
            return;
        }
    }

    for &f in &seg.faces {
        let uv_tri = project_single_triangle(mesh, f as usize);
        let fa = mesh.tri_areas[f as usize].max(1.0e-8);
        let sub_seg = SegmentedChart {
            mesh_index: seg.mesh_index,
            material: seg.material,
            faces: vec![f],
            initial_type: ChartType::Piecewise,
            proxy_normal: mesh.tri_normals[f as usize],
        };
        let mut chart = build_scaled_chart(&sub_seg, ChartType::Piecewise, vec![uv_tri], fa);
        apply_custom_param_if_set(&mut chart, mesh, options);
        out.push(chart);
    }
}

fn apply_custom_param_if_set(
    chart: &mut ParameterizedChart,
    mesh: &InternalMesh,
    options: &ChartOptions,
) {
    if let Some(mut cb) = options.param_func {
        apply_custom_param_fn(chart, mesh, &mut cb);
    }
}

pub(crate) fn apply_custom_param_fn(
    chart: &mut ParameterizedChart,
    mesh: &InternalMesh,
    cb: ParamCallback<'_>,
) {
    // Build compact chart vertex/index buffers pre-populated with valid UVs
    let mut vert_map: HashMap<u32, u32, FxBuildHasher> =
        HashMap::with_capacity_and_hasher(chart.faces.len() * 2, FxBuildHasher);
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut texcoords: Vec<[f32; 2]> = Vec::new();
    let mut indices: Vec<u32> = Vec::with_capacity(chart.faces.len() * 3);

    for (fi, &f) in chart.faces.iter().enumerate() {
        let wv = mesh.tri_weld_verts[f as usize];
        let orig = mesh.tri_orig_verts[f as usize];
        for c in 0..3 {
            let id = *vert_map.entry(wv[c]).or_insert_with(|| {
                #[allow(clippy::cast_possible_truncation)]
                let next = positions.len() as u32;
                positions.push(mesh.positions[orig[c] as usize].to_array());
                texcoords.push(chart.face_uvs[fi][c].to_array());
                next
            });
            indices.push(id);
        }
    }

    cb(&positions, &mut texcoords, &indices);

    // Adopt custom UVs only if finite, non-degenerate in f64, and free of flips/self-intersections
    let all_finite = !texcoords.is_empty()
        && texcoords
            .iter()
            .all(|uv| uv[0].is_finite() && uv[1].is_finite());
    if all_finite {
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        for uv in &texcoords {
            min_x = min_x.min(f64::from(uv[0]));
            min_y = min_y.min(f64::from(uv[1]));
        }
        let mut total_a = 0.0_f64;
        for tri in indices.chunks_exact(3) {
            let a = texcoords[tri[0] as usize];
            let b = texcoords[tri[1] as usize];
            let c = texcoords[tri[2] as usize];
            let ax = f64::from(a[0]) - min_x;
            let ay = f64::from(a[1]) - min_y;
            let bx = f64::from(b[0]) - min_x;
            let by = f64::from(b[1]) - min_y;
            let cx = f64::from(c[0]) - min_x;
            let cy = f64::from(c[1]) - min_y;
            total_a += 0.5 * ((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)).abs();
        }
        if total_a.is_finite() && total_a > 1.0e-14 {
            let scale = libm::sqrt(f64::from(chart.surface_area_3d) / total_a);
            if scale.is_finite() && scale > 0.0 {
                let mut custom_face_uvs = Vec::with_capacity(chart.faces.len());
                let mut scaled_finite = true;
                for tri in indices.chunks_exact(3) {
                    let mut out_tri = [Vec2::ZERO; 3];
                    for (k, &vi) in tri.iter().enumerate() {
                        let raw = texcoords[vi as usize];
                        #[allow(clippy::cast_possible_truncation)]
                        let sx = ((f64::from(raw[0]) - min_x) * scale) as f32;
                        #[allow(clippy::cast_possible_truncation)]
                        let sy = ((f64::from(raw[1]) - min_y) * scale) as f32;
                        let v = Vec2::new(sx, sy);
                        if !v.is_finite() {
                            scaled_finite = false;
                        }
                        out_tri[k] = v;
                    }
                    custom_face_uvs.push(out_tri);
                }
                if scaled_finite && validate_chart_uvs(mesh, &chart.faces, &custom_face_uvs) {
                    chart.face_uvs = custom_face_uvs;
                    chart.parametric_area_2d = chart.surface_area_3d;
                }
            }
        }
    }
}

fn build_scaled_chart(
    seg: &SegmentedChart,
    chart_type: ChartType,
    mut face_uvs: Vec<[Vec2; 3]>,
    surface_area_3d: f32,
) -> ParameterizedChart {
    let mut raw_2d_area = 0.0_f32;
    for &[a, b, c] in &face_uvs {
        raw_2d_area += 0.5 * ((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)).abs();
    }
    let scale = if raw_2d_area > 1.0e-12 {
        libm::sqrtf(surface_area_3d / raw_2d_area)
    } else {
        1.0
    };
    let mut min_uv = Vec2::splat(f32::INFINITY);
    for tri in &mut face_uvs {
        for v in tri.iter_mut() {
            *v *= scale;
            min_uv = min_uv.min(*v);
        }
    }
    if min_uv.is_finite() {
        for tri in &mut face_uvs {
            for v in tri.iter_mut() {
                *v -= min_uv;
            }
        }
    }
    ParameterizedChart {
        mesh_index: seg.mesh_index,
        material: seg.material,
        chart_type,
        faces: seg.faces.clone(),
        face_uvs,
        surface_area_3d,
        parametric_area_2d: surface_area_3d,
    }
}

fn project_single_triangle(mesh: &InternalMesh, f: usize) -> [Vec2; 3] {
    let [a, b, c] = mesh.tri_orig_verts[f];
    let pa = mesh.positions[a as usize];
    let pb = mesh.positions[b as usize];
    let pc = mesh.positions[c as usize];
    let e1 = pb - pa;
    let l1 = e1.length().max(1.0e-8);
    let u_axis = e1 / l1;
    let n = mesh.tri_normals[f];
    let v_axis = n.cross(u_axis).normalize_or_zero();
    let d2 = pc - pa;
    [
        Vec2::ZERO,
        Vec2::new(l1, 0.0),
        Vec2::new(d2.dot(u_axis), d2.dot(v_axis).max(1.0e-6)),
    ]
}

fn project_faces_onto_plane(mesh: &InternalMesh, faces: &[u32], normal: Vec3) -> Vec<[Vec2; 3]> {
    let n = normal.normalize_or_zero();
    let ref_up = if n.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
    let u_axis = ref_up.cross(n).normalize_or_zero();
    let v_axis = n.cross(u_axis).normalize_or_zero();

    let origin = mesh.positions[mesh.tri_orig_verts[faces[0] as usize][0] as usize];
    faces
        .iter()
        .map(|&f| {
            let [a, b, c] = mesh.tri_orig_verts[f as usize];
            let pa = mesh.positions[a as usize] - origin;
            let pb = mesh.positions[b as usize] - origin;
            let pc = mesh.positions[c as usize] - origin;
            [
                Vec2::new(pa.dot(u_axis), pa.dot(v_axis)),
                Vec2::new(pb.dot(u_axis), pb.dot(v_axis)),
                Vec2::new(pc.dot(u_axis), pc.dot(v_axis)),
            ]
        })
        .collect()
}

/// Solves Least-Squares Conformal Maps (`LSCM`) on a chart via 2-pinned-vertex CSR Jacobi-PCG.
#[allow(clippy::too_many_lines)]
fn solve_chart_lscm(mesh: &InternalMesh, faces: &[u32]) -> Option<Vec<[Vec2; 3]>> {
    if !is_topological_disk(mesh, faces) {
        return None;
    }

    // Map chart welded vertices to local IDs `0..num_v`
    let mut weld_to_local: HashMap<u32, usize, FxBuildHasher> =
        HashMap::with_capacity_and_hasher(faces.len() * 2, FxBuildHasher);
    let mut local_pos: Vec<Vec3> = Vec::new();
    let face_set: HashSet<u32, FxBuildHasher> = faces.iter().copied().collect();
    let mut boundary_verts: Vec<usize> = Vec::new();
    let mut boundary_seen: HashSet<usize, FxBuildHasher> =
        HashSet::with_capacity_and_hasher(64, FxBuildHasher);

    for &f in faces {
        let t = f as usize;
        let wv = mesh.tri_weld_verts[t];
        let orig = mesh.tri_orig_verts[t];
        let mut lv = [0_usize; 3];
        for k in 0..3 {
            lv[k] = *weld_to_local.entry(wv[k]).or_insert_with(|| {
                let id = local_pos.len();
                local_pos.push(mesh.positions[orig[k] as usize]);
                id
            });
        }
        for e in 0..3 {
            let twin = mesh.halfedge_twin[t * 3 + e];
            if twin == INVALID_INDEX || !face_set.contains(&(twin / 3)) {
                for ep in [lv[e], lv[(e + 1) % 3]] {
                    if boundary_seen.insert(ep) {
                        boundary_verts.push(ep);
                    }
                }
            }
        }
    }

    let num_v = local_pos.len();
    if num_v < 3 || boundary_verts.len() < 2 {
        return None;
    }

    // Choose 2 farthest boundary vertices as pins: pin0 -> (0, 0), pin1 -> (1, 0)
    let mut pin0 = boundary_verts[0];
    let mut pin1 = boundary_verts[1];
    let mut best_dist = -1.0_f32;
    for (idx_a, &va) in boundary_verts.iter().enumerate() {
        for &vb in boundary_verts.iter().skip(idx_a + 1) {
            let d = local_pos[va].distance_squared(local_pos[vb]);
            if d > best_dist {
                best_dist = d;
                pin0 = va;
                pin1 = vb;
            }
        }
    }
    if pin0 == pin1 {
        return None;
    }

    // Free variable mapping: each free vertex gets `(2 * slot, 2 * slot + 1)`
    let mut var_slot = vec![usize::MAX; num_v];
    let mut num_free = 0_usize;
    for (v, slot) in var_slot.iter_mut().enumerate() {
        if v != pin0 && v != pin1 {
            *slot = num_free;
            num_free += 1;
        }
    }

    let mut uvs = vec![Vec2::ZERO; num_v];
    uvs[pin0] = Vec2::new(0.0, 0.0);
    uvs[pin1] = Vec2::new(1.0, 0.0);

    if num_free > 0 {
        let sys_dim = num_free * 2;
        let mut triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(faces.len() * 36);
        let mut rhs = vec![0.0_f64; sys_dim];

        for &f in faces {
            let t = f as usize;
            let wv = mesh.tri_weld_verts[t];
            let orig = mesh.tri_orig_verts[t];
            let lv = [
                weld_to_local[&wv[0]],
                weld_to_local[&wv[1]],
                weld_to_local[&wv[2]],
            ];
            let p0 = mesh.positions[orig[0] as usize];
            let p1 = mesh.positions[orig[1] as usize];
            let p2 = mesh.positions[orig[2] as usize];

            let e1 = p1 - p0;
            let x1 = f64::from(e1.length());
            if x1 <= 1.0e-12 {
                continue;
            }
            #[allow(clippy::cast_possible_truncation)]
            let u_ax = e1 / (x1 as f32);
            let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
            let v_ax = n.cross(u_ax).normalize_or_zero();
            let d2 = p2 - p0;
            let x2 = f64::from(d2.dot(u_ax));
            let y2 = f64::from(d2.dot(v_ax));
            let area2 = x1 * y2;
            if area2 <= 1.0e-15 {
                continue;
            }
            let inv_area2 = 1.0 / area2;

            // Complex LSCM weights W_k = a_k + i b_k
            let a = [x2 - x1, -x2, x1];
            let b = [y2, -y2, 0.0];

            // Row 1 (real Cauchy-Riemann): sum_k (a_k u_k - b_k v_k)
            // Row 2 (imag Cauchy-Riemann): sum_k (b_k u_k + a_k v_k)
            let mut row_re: SmallVec<[(usize, f64); 6]> = SmallVec::new();
            let mut row_im: SmallVec<[(usize, f64); 6]> = SmallVec::new();
            let mut const_re = 0.0_f64;
            let mut const_im = 0.0_f64;

            for k in 0..3 {
                let vid = lv[k];
                let slot = var_slot[vid];
                if slot == usize::MAX {
                    let pu = f64::from(uvs[vid].x);
                    let pv = f64::from(uvs[vid].y);
                    const_re += a[k] * pu - b[k] * pv;
                    const_im += b[k] * pu + a[k] * pv;
                } else {
                    row_re.push((slot * 2, a[k]));
                    row_re.push((slot * 2 + 1, -b[k]));
                    row_im.push((slot * 2, b[k]));
                    row_im.push((slot * 2 + 1, a[k]));
                }
            }

            for (row, c_val) in [(&row_re, const_re), (&row_im, const_im)] {
                for &(i_var, ci) in row {
                    rhs[i_var] -= inv_area2 * ci * c_val;
                    for &(j_var, cj) in row {
                        triplets.push((i_var, j_var, inv_area2 * ci * cj));
                    }
                }
            }
        }

        let csr = CsrMatrix::from_triplets(sys_dim, &triplets);
        let sol = csr.solve_jacobi_pcg(&rhs, 1.0e-6, (5 * sys_dim).max(64));
        if sol.iter().any(|v| !v.is_finite()) {
            return None;
        }
        for v in 0..num_v {
            let slot = var_slot[v];
            if slot != usize::MAX {
                #[allow(clippy::cast_possible_truncation)]
                {
                    uvs[v] = Vec2::new(sol[slot * 2] as f32, sol[slot * 2 + 1] as f32);
                }
            }
        }
    }

    let face_uvs: Vec<[Vec2; 3]> = faces
        .iter()
        .map(|&f| {
            let wv = mesh.tri_weld_verts[f as usize];
            [
                uvs[weld_to_local[&wv[0]]],
                uvs[weld_to_local[&wv[1]]],
                uvs[weld_to_local[&wv[2]]],
            ]
        })
        .collect();
    Some(face_uvs)
}

/// Checks positive 2D triangle winding and `UniformGrid2` non-intersecting boundary edges.
pub(crate) fn validate_chart_uvs(
    mesh: &InternalMesh,
    faces: &[u32],
    face_uvs: &[[Vec2; 3]],
) -> bool {
    let mut min_uv = Vec2::splat(f32::INFINITY);
    let mut max_uv = Vec2::splat(f32::NEG_INFINITY);
    let mut pos_count = 0_usize;
    let mut neg_count = 0_usize;

    for &[a, b, c] in face_uvs {
        if !a.is_finite() || !b.is_finite() || !c.is_finite() {
            return false;
        }
        min_uv = min_uv.min(a).min(b).min(c);
        max_uv = max_uv.max(a).max(b).max(c);
        let s2 = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        if s2 > 1.0e-11 {
            pos_count += 1;
        } else if s2 < -1.0e-11 {
            neg_count += 1;
        } else {
            return false;
        }
    }
    // All triangles must share the same 2D orientation (zero relative flips)
    if pos_count > 0 && neg_count > 0 {
        return false;
    }

    // Collect boundary segments `(weld_u, weld_v, p0, p1)` and check intersections via UniformGrid2
    let face_set: Option<HashSet<u32, FxBuildHasher>> = if faces.len() > 16 {
        Some(faces.iter().copied().collect())
    } else {
        None
    };
    let mut segments: Vec<(u32, u32, Vec2, Vec2)> = Vec::new();
    for (fi, &f) in faces.iter().enumerate() {
        let t = f as usize;
        let wv = mesh.tri_weld_verts[t];
        let fuv = face_uvs[fi];
        for e in 0..3 {
            let twin = mesh.halfedge_twin[t * 3 + e];
            let in_chart = twin != INVALID_INDEX
                && match &face_set {
                    Some(set) => set.contains(&(twin / 3)),
                    None => faces.contains(&(twin / 3)),
                };
            if !in_chart {
                segments.push((wv[e], wv[(e + 1) % 3], fuv[e], fuv[(e + 1) % 3]));
            }
        }
    }

    !boundary_segments_self_intersect(&segments, min_uv, max_uv)
}

/// 2D uniform spatial grid accelerating boundary segment self-intersection checks (`UniformGrid2`).
fn boundary_segments_self_intersect(
    segments: &[(u32, u32, Vec2, Vec2)],
    min_uv: Vec2,
    max_uv: Vec2,
) -> bool {
    if segments.len() < 4 {
        return false;
    }
    if segments.len() <= 16 {
        let mut i = 0_usize;
        while i < segments.len() {
            let (u0, v0, p0, p1) = segments[i];
            let mut j = i + 1;
            while j < segments.len() {
                let (u1, v1, q0, q1) = segments[j];
                if u0 != u1
                    && u0 != v1
                    && v0 != u1
                    && v0 != v1
                    && segments_properly_intersect_2d(p0, p1, q0, q1)
                {
                    return true;
                }
                j += 1;
            }
            i += 1;
        }
        return false;
    }
    let extent = (max_uv - min_uv).max(Vec2::splat(1.0e-6));
    let grid_res = 16_i32;
    #[allow(clippy::cast_precision_loss)]
    let cell_scale = (grid_res as f32) / extent;
    #[allow(clippy::cast_sign_loss)]
    let mut cells: Vec<SmallVec<[usize; 6]>> =
        vec![SmallVec::new(); (grid_res * grid_res) as usize];

    for (si, &(_, _, a, b)) in segments.iter().enumerate() {
        let lo = ((a.min(b) - min_uv) * cell_scale).floor();
        let hi = ((a.max(b) - min_uv) * cell_scale).floor();
        #[allow(clippy::cast_possible_truncation)]
        let x0 = (lo.x as i32).clamp(0, grid_res - 1);
        #[allow(clippy::cast_possible_truncation)]
        let x1 = (hi.x as i32).clamp(0, grid_res - 1);
        #[allow(clippy::cast_possible_truncation)]
        let y0 = (lo.y as i32).clamp(0, grid_res - 1);
        #[allow(clippy::cast_possible_truncation)]
        let y1 = (hi.y as i32).clamp(0, grid_res - 1);

        for cy in y0..=y1 {
            for cx in x0..=x1 {
                #[allow(clippy::cast_sign_loss)]
                let bucket = &mut cells[(cy * grid_res + cx) as usize];
                for &other in bucket.iter() {
                    let (u0, v0, p0, p1) = segments[si];
                    let (u1, v1, q0, q1) = segments[other];
                    // Skip segments sharing a welded endpoint
                    if u0 == u1 || u0 == v1 || v0 == u1 || v0 == v1 {
                        continue;
                    }
                    if segments_properly_intersect_2d(p0, p1, q0, q1) {
                        return true;
                    }
                }
                bucket.push(si);
            }
        }
    }
    false
}

/// Exact 2D segment intersection test (including interior touch).
#[must_use]
pub fn segments_properly_intersect_2d(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2) -> bool {
    let min_a = a0.min(a1);
    let max_a = a0.max(a1);
    let min_b = b0.min(b1);
    let max_b = b0.max(b1);
    if max_a.x < min_b.x || max_b.x < min_a.x || max_a.y < min_b.y || max_b.y < min_a.y {
        return false;
    }
    let orient = |p: Vec2, q: Vec2, r: Vec2| -> f32 {
        (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x)
    };
    let o1 = orient(a0, a1, b0);
    let o2 = orient(a0, a1, b1);
    let o3 = orient(b0, b1, a0);
    let o4 = orient(b0, b1, a1);
    (o1 * o2 < 0.0) && (o3 * o4 < 0.0)
}

fn bisect_chart_faces(mesh: &InternalMesh, faces: &[u32]) -> Option<(Vec<u32>, Vec<u32>)> {
    if faces.len() < 2 {
        return None;
    }
    let face_set: HashSet<u32, FxBuildHasher> = faces.iter().copied().collect();
    let bfs_farthest = |start: u32| -> (u32, HashMap<u32, u32, FxBuildHasher>) {
        let mut dist: HashMap<u32, u32, FxBuildHasher> =
            HashMap::with_capacity_and_hasher(faces.len(), FxBuildHasher);
        let mut q = VecDeque::new();
        dist.insert(start, 0);
        q.push_back(start);
        let mut last = start;
        while let Some(cur) = q.pop_front() {
            last = cur;
            let d = dist[&cur];
            for e in 0..3 {
                let twin = mesh.halfedge_twin[(cur as usize) * 3 + e];
                if twin != INVALID_INDEX {
                    let nb = twin / 3;
                    if face_set.contains(&nb) && !dist.contains_key(&nb) {
                        dist.insert(nb, d + 1);
                        q.push_back(nb);
                    }
                }
            }
        }
        (last, dist)
    };

    let (seed_a, _) = bfs_farthest(faces[0]);
    let (seed_b, dist_a) = bfs_farthest(seed_a);
    if seed_a == seed_b {
        let mid = faces.len() / 2;
        return Some((faces[..mid].to_vec(), faces[mid..].to_vec()));
    }
    let (_, dist_b) = bfs_farthest(seed_b);

    let mut group_a = Vec::new();
    let mut group_b = Vec::new();
    for &f in faces {
        let da = dist_a.get(&f).copied().unwrap_or(u32::MAX);
        let db = dist_b.get(&f).copied().unwrap_or(u32::MAX);
        if da <= db {
            group_a.push(f);
        } else {
            group_b.push(f);
        }
    }
    if group_a.is_empty() || group_b.is_empty() {
        let mid = faces.len() / 2;
        return Some((faces[..mid].to_vec(), faces[mid..].to_vec()));
    }
    Some((group_a, group_b))
}

fn average_normal(mesh: &InternalMesh, faces: &[u32]) -> Vec3 {
    let mut n = Vec3::ZERO;
    for &f in faces {
        n += mesh.tri_normals[f as usize] * mesh.tri_areas[f as usize];
    }
    let unit = n.normalize_or_zero();
    if unit.length_squared() > 0.5 {
        unit
    } else {
        Vec3::Z
    }
}
