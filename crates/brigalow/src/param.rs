//! Public `#![no_std]` + `alloc` parameterization primitives: custom parameterizer callback type,
//! CSR Jacobi-preconditioned Conjugate Gradient solver, and 2D segment intersection checks.

use alloc::vec;
use alloc::vec::Vec;
use glam::Vec2;
#[cfg(any(kani, test))]
use hashbrown::HashSet;
#[cfg(any(kani, test))]
use rustc_hash::FxBuildHasher;
use smallvec::SmallVec;

#[cfg(any(kani, test))]
use crate::mesh::{InternalMesh, INVALID_INDEX};

/// Stateful custom UV parameterization callback slice signature.
pub type ParamCallback<'a> = &'a mut dyn FnMut(&[[f32; 3]], &mut [[f32; 2]], &[u32]);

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

/// Checks positive 2D triangle winding and `UniformGrid2` non-intersecting boundary edges.
#[cfg(any(kani, test))]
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
#[cfg(any(kani, test))]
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
