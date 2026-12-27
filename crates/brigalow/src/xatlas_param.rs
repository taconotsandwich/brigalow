//! Exact safe `#![no_std]` + `alloc` port of `xatlas::internal::param`
//! (`findApproximateDiameterVertices`, `setup_abf_relations`, `computeLeastSquaresConformalMap`,
//! `PiecewiseParam`, `Quality`, `Chart`, `ChartGroup`, `Atlas`, `xatlas_st.cpp:6336–7978`).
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
use glam::{Vec2, Vec3};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::param::ParamCallback;
use crate::types::{ChartOptions, ChartType};
use crate::xatlas_math::{
    equal_vec2, is_zero, length_vec2, length_vec3, mesh_edge_face, mesh_edge_index0,
    mesh_edge_index1, normalize_vec3, square, triangle_area_2d, XaBasis, XaHashMap, XaOpenNl,
    XaUniformGrid2, K_AREA_EPSILON, K_PI,
};
use crate::xatlas_mesh::{XaInvalidMeshGeometry, XaMesh, XaMeshFaceGroups, MESH_FLAG_HAS_NORMALS};
use crate::xatlas_segment::{segment_chart_group_mesh, ChartGeneratorType};

fn find_approximate_diameter_vertices(mesh: &XaMesh) -> Option<(u32, u32)> {
    let vc = mesh.vertex_count();
    let mut min_v = [u32::MAX; 3];
    let mut max_v = [u32::MAX; 3];
    for v in 1..vc {
        if mesh.is_boundary_vertex[v as usize] {
            min_v = [v; 3];
            max_v = [v; 3];
            break;
        }
    }
    if min_v[0] == u32::MAX {
        return None;
    }
    for v in 1..vc {
        if !mesh.is_boundary_vertex[v as usize] {
            continue;
        }
        let pos = mesh.positions[v as usize];
        if pos.x < mesh.positions[min_v[0] as usize].x {
            min_v[0] = v;
        } else if pos.x > mesh.positions[max_v[0] as usize].x {
            max_v[0] = v;
        }
        if pos.y < mesh.positions[min_v[1] as usize].y {
            min_v[1] = v;
        } else if pos.y > mesh.positions[max_v[1] as usize].y {
            max_v[1] = v;
        }
        if pos.z < mesh.positions[min_v[2] as usize].z {
            min_v[2] = v;
        } else if pos.z > mesh.positions[max_v[2] as usize].z {
            max_v[2] = v;
        }
    }
    let lengths = [
        length_vec3(mesh.positions[min_v[0] as usize] - mesh.positions[max_v[0] as usize]),
        length_vec3(mesh.positions[min_v[1] as usize] - mesh.positions[max_v[1] as usize]),
        length_vec3(mesh.positions[min_v[2] as usize] - mesh.positions[max_v[2] as usize]),
    ];
    if lengths[0] > lengths[1] && lengths[0] > lengths[2] {
        Some((min_v[0], max_v[0]))
    } else if lengths[1] > lengths[2] {
        Some((min_v[1], max_v[1]))
    } else {
        Some((min_v[2], max_v[2]))
    }
}

fn project_triangle(p0: Vec3, p1: Vec3, p2: Vec3) -> (Vec2, Vec2, Vec2) {
    let x = normalize_vec3(p1 - p0);
    let z = normalize_vec3(x.cross(p2 - p0));
    let y = z.cross(x);
    let z0 = Vec2::ZERO;
    let z1 = Vec2::new(length_vec3(p1 - p0), 0.0);
    let z2 = Vec2::new((p2 - p0).dot(x), (p2 - p0).dot(y));
    (z0, z1, z2)
}

#[inline]
fn vec_angle_cos(v1: Vec3, v2: Vec3, v3: Vec3) -> f32 {
    let d1 = v1 - v2;
    let d2 = v3 - v2;
    let denom = length_vec3(d1) * length_vec3(d2);
    if denom > 0.0 {
        (d1.dot(d2) / denom).clamp(-1.0_f32, 1.0_f32)
    } else {
        1.0_f32
    }
}

#[inline]
fn vec_angle(v1: Vec3, v2: Vec3, v3: Vec3) -> f32 {
    libm::acos(f64::from(vec_angle_cos(v1, v2, v3))) as f32
}

#[inline]
fn triangle_angles(v1: Vec3, v2: Vec3, v3: Vec3) -> (f32, f32, f32) {
    let a1 = vec_angle(v3, v1, v2);
    let a2 = vec_angle(v1, v2, v3);
    let a3 = K_PI - a2 - a1;
    (a1, a2, a3)
}

fn setup_abf_relations(
    ctx: &mut XaOpenNl,
    mut id0: u32,
    mut id1: u32,
    mut id2: u32,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
) -> bool {
    let (mut a0, mut a1, mut a2) = triangle_angles(p0, p1, p2);
    if a0 == 0.0_f32 || a1 == 0.0_f32 || a2 == 0.0_f32 {
        return false;
    }
    let mut s0 = libm::sin(f64::from(a0)) as f32;
    let mut s1 = libm::sin(f64::from(a1)) as f32;
    let mut s2 = libm::sin(f64::from(a2)) as f32;
    if s1 > s0 && s1 > s2 {
        core::mem::swap(&mut s1, &mut s2);
        core::mem::swap(&mut s0, &mut s1);
        core::mem::swap(&mut a1, &mut a2);
        core::mem::swap(&mut a0, &mut a1);
        core::mem::swap(&mut id1, &mut id2);
        core::mem::swap(&mut id0, &mut id1);
    } else if s0 > s1 && s0 > s2 {
        core::mem::swap(&mut s0, &mut s2);
        core::mem::swap(&mut s0, &mut s1);
        core::mem::swap(&mut a0, &mut a2);
        core::mem::swap(&mut a0, &mut a1);
        core::mem::swap(&mut id0, &mut id2);
        core::mem::swap(&mut id0, &mut id1);
    }
    let c0 = libm::cos(f64::from(a0)) as f32;
    let ratio = if s2 == 0.0_f32 { 1.0_f32 } else { s1 / s2 };
    let cosine_f = c0 * ratio;
    let sine_f = s0 * ratio;
    let cosine_m1 = f64::from(cosine_f - 1.0_f32);
    let cosine = f64::from(cosine_f);
    let sine = f64::from(sine_f);
    let u0_id = (2 * id0) as usize;
    let v0_id = (2 * id0 + 1) as usize;
    let u1_id = (2 * id1) as usize;
    let v1_id = (2 * id1 + 1) as usize;
    let u2_id = (2 * id2) as usize;
    let v2_id = (2 * id2 + 1) as usize;

    ctx.begin_row();
    ctx.coefficient(u0_id, cosine_m1);
    ctx.coefficient(v0_id, -sine);
    ctx.coefficient(u1_id, -cosine);
    ctx.coefficient(v1_id, sine);
    ctx.coefficient(u2_id, 1.0);
    ctx.end_row();

    ctx.begin_row();
    ctx.coefficient(u0_id, sine);
    ctx.coefficient(v0_id, cosine_m1);
    ctx.coefficient(u1_id, -sine);
    ctx.coefficient(v1_id, -cosine);
    ctx.coefficient(v2_id, 1.0);
    ctx.end_row();
    true
}

fn compute_least_squares_conformal_map(mesh: &mut XaMesh) -> bool {
    let Some((locked0, locked1)) = find_approximate_diameter_vertices(mesh) else {
        return false;
    };
    let vc = mesh.vertex_count() as usize;
    let mut ctx = XaOpenNl::new(2 * vc, (5 * vc) as u32);
    for i in 0..vc {
        ctx.set_variable(2 * i, f64::from(mesh.texcoords[i].x));
        ctx.set_variable(2 * i + 1, f64::from(mesh.texcoords[i].y));
        if i as u32 == locked0 || i as u32 == locked1 {
            ctx.lock_variable(2 * i);
            ctx.lock_variable(2 * i + 1);
        }
    }
    ctx.begin_matrix();
    let fc = mesh.face_count() as usize;
    for f in 0..fc {
        let v0 = mesh.indices[f * 3];
        let v1 = mesh.indices[f * 3 + 1];
        let v2 = mesh.indices[f * 3 + 2];
        if !setup_abf_relations(
            &mut ctx,
            v0,
            v1,
            v2,
            mesh.positions[v0 as usize],
            mesh.positions[v1 as usize],
            mesh.positions[v2 as usize],
        ) {
            let (z0, z1, z2) = project_triangle(
                mesh.positions[v0 as usize],
                mesh.positions[v1 as usize],
                mesh.positions[v2 as usize],
            );
            let a = f64::from(z1.x - z0.x);
            let b = f64::from(z1.y - z0.y);
            let c = f64::from(z2.x - z0.x);
            let d = f64::from(z2.y - z0.y);
            let u0_id = (2 * v0) as usize;
            let v0_id = (2 * v0 + 1) as usize;
            let u1_id = (2 * v1) as usize;
            let v1_id = (2 * v1 + 1) as usize;
            let u2_id = (2 * v2) as usize;
            let v2_id = (2 * v2 + 1) as usize;

            ctx.begin_row();
            ctx.coefficient(u0_id, -a + c);
            ctx.coefficient(v0_id, b - d);
            ctx.coefficient(u1_id, -c);
            ctx.coefficient(v1_id, d);
            ctx.coefficient(u2_id, a);
            ctx.end_row();

            ctx.begin_row();
            ctx.coefficient(u0_id, -b + d);
            ctx.coefficient(v0_id, -a + c);
            ctx.coefficient(u1_id, -d);
            ctx.coefficient(v1_id, -c);
            ctx.coefficient(v2_id, a);
            ctx.end_row();
        }
    }
    if !ctx.solve() {
        return false;
    }
    for i in 0..vc {
        let u = ctx.get_variable(2 * i) as f32;
        let v = ctx.get_variable(2 * i + 1) as f32;
        if u.is_finite() && v.is_finite() {
            mesh.texcoords[i] = Vec2::new(u, v);
        }
    }
    true
}

#[derive(Copy, Clone)]
struct PiecewiseCandidate {
    face: u32,
    vertex: u32,
    prev: usize,
    next: usize,
    position: Vec2,
    cost: f32,
    max_cost: f32,
    patch_edge: u32,
    patch_vertex_orient: f32,
}

/// Exact safe port of `xatlas::internal::param::PiecewiseParam`.
struct PiecewiseParam<'a> {
    mesh: &'a XaMesh,
    texcoords: Vec<Vec2>,
    face_in_any_patch: Vec<bool>,
    pool: Vec<PiecewiseCandidate>,
    candidates: Vec<usize>,
    face_to_candidate: Vec<usize>,
    patch: Vec<u32>,
    face_in_patch: Vec<bool>,
    vertex_in_patch: Vec<bool>,
    face_invalid: Vec<bool>,
    boundary_grid: XaUniformGrid2,
    new_boundary_edges: Vec<u32>,
    ignore_boundary_edges: Vec<u32>,
}

impl<'a> PiecewiseParam<'a> {
    fn new(mesh: &'a XaMesh) -> Self {
        let fc = mesh.face_count() as usize;
        let vc = mesh.vertex_count() as usize;
        Self {
            mesh,
            texcoords: vec![Vec2::ZERO; vc],
            face_in_any_patch: vec![false; fc],
            pool: Vec::with_capacity(fc),
            candidates: Vec::with_capacity(fc),
            face_to_candidate: vec![usize::MAX; fc],
            patch: Vec::with_capacity(fc),
            face_in_patch: vec![false; fc],
            vertex_in_patch: vec![false; vc],
            face_invalid: vec![false; fc],
            boundary_grid: XaUniformGrid2::default(),
            new_boundary_edges: Vec::new(),
            ignore_boundary_edges: Vec::new(),
        }
    }

    fn compute_chart(&mut self) -> bool {
        self.patch.clear();
        self.candidates.clear();
        self.pool.clear();
        self.face_to_candidate.fill(usize::MAX);
        self.face_invalid.fill(false);
        self.face_in_patch.fill(false);
        self.vertex_in_patch.fill(false);

        let fc = self.mesh.face_count();
        let mut seed = u32::MAX;
        for f in 0..fc {
            if self.face_in_any_patch[f as usize] {
                continue;
            }
            seed = f;
            let tcs = self.ortho_project_face(seed);
            for i in 0..3_u32 {
                let v = self.mesh.vertex_at(seed * 3 + i) as usize;
                self.vertex_in_patch[v] = true;
                self.texcoords[v] = tcs[i as usize];
            }
            self.add_face_to_patch(seed);
            self.boundary_grid.reset(0);
            for re in 0..3_u32 {
                self.boundary_grid.append(seed * 3 + re);
            }
            break;
        }
        if seed == u32::MAX {
            return false;
        }

        loop {
            let mut lowest_cost = f32::MAX;
            let mut best_cand = usize::MAX;
            for &cid in &self.candidates {
                let c = &self.pool[cid];
                if c.max_cost < lowest_cost {
                    lowest_cost = c.max_cost;
                    best_cand = cid;
                }
            }
            if best_cand == usize::MAX {
                break;
            }
            let head = self.linked_head(best_cand);
            let mut position = Vec2::ZERO;
            let mut n = 0_u32;
            let mut cur = head;
            while cur != usize::MAX {
                position += self.pool[cur].position;
                n += 1;
                cur = self.pool[cur].next;
            }
            position *= 1.0_f32 / (n as f32);
            let free_vertex = self.pool[head].vertex;
            self.texcoords[free_vertex as usize] = position;

            let mut invalid = false;
            cur = head;
            while cur != usize::MAX {
                let c = self.pool[cur];
                let v0 = self.mesh.vertex_at(mesh_edge_index0(c.patch_edge)) as usize;
                let v1 = self.mesh.vertex_at(mesh_edge_index1(c.patch_edge)) as usize;
                let f_orient =
                    Self::orient_to_edge(self.texcoords[v0], self.texcoords[v1], position);
                if (c.patch_vertex_orient < 0.0 && f_orient < 0.0)
                    || (c.patch_vertex_orient > 0.0 && f_orient > 0.0)
                {
                    invalid = true;
                    break;
                }
                cur = c.next;
            }
            if !invalid {
                cur = head;
                while cur != usize::MAX {
                    let f = self.pool[cur].face;
                    let a = self.texcoords[self.mesh.vertex_at(f * 3) as usize];
                    let b = self.texcoords[self.mesh.vertex_at(f * 3 + 1) as usize];
                    let c = self.texcoords[self.mesh.vertex_at(f * 3 + 2) as usize];
                    if triangle_area_2d(a, b, c) <= 0.0_f32 {
                        invalid = true;
                        break;
                    }
                    cur = self.pool[cur].next;
                }
            }
            if !invalid {
                self.new_boundary_edges.clear();
                self.ignore_boundary_edges.clear();
                cur = head;
                while cur != usize::MAX {
                    let cf = self.pool[cur].face;
                    for re in 0..3_u32 {
                        let edge = cf * 3 + re;
                        let oedge = self.mesh.opposite_edges[edge as usize];
                        let oface = if oedge == u32::MAX {
                            u32::MAX
                        } else {
                            mesh_edge_face(oedge)
                        };
                        if oface == u32::MAX || !self.face_in_patch[oface as usize] {
                            self.new_boundary_edges.push(edge);
                        }
                        if oface != u32::MAX && self.face_in_patch[oface as usize] {
                            self.ignore_boundary_edges.push(oedge);
                        }
                    }
                    cur = self.pool[cur].next;
                }
                invalid = self.boundary_grid.intersect_edges(
                    &self.texcoords,
                    Some(&self.mesh.indices),
                    self.mesh.epsilon,
                    &self.new_boundary_edges,
                    &self.ignore_boundary_edges,
                );
            }

            if invalid {
                cur = head;
                while cur != usize::MAX {
                    let f = self.pool[cur].face;
                    self.face_invalid[f as usize] = true;
                    cur = self.pool[cur].next;
                }
                self.remove_linked_candidates(head);
            } else {
                self.vertex_in_patch[free_vertex as usize] = true;
                // Collect faces first because `add_face_to_patch` pushes new candidates.
                let mut linked_faces = Vec::new();
                cur = head;
                while cur != usize::MAX {
                    linked_faces.push(self.pool[cur].face);
                    cur = self.pool[cur].next;
                }
                for f in linked_faces {
                    self.add_face_to_patch(f);
                }
                self.remove_linked_candidates(head);
                self.boundary_grid.reset(0);
                for &pf in &self.patch {
                    for re in 0..3_u32 {
                        let edge = pf * 3 + re;
                        let oedge = self.mesh.opposite_edges[edge as usize];
                        let oface = if oedge == u32::MAX {
                            u32::MAX
                        } else {
                            mesh_edge_face(oedge)
                        };
                        if oface == u32::MAX || !self.face_in_patch[oface as usize] {
                            self.boundary_grid.append(edge);
                        }
                    }
                }
            }
        }
        true
    }

    fn add_face_to_patch(&mut self, face: u32) {
        self.patch.push(face);
        self.face_in_patch[face as usize] = true;
        self.face_in_any_patch[face as usize] = true;
        for re in 0..3_u32 {
            let edge = face * 3 + re;
            let oedge = self.mesh.opposite_edges[edge as usize];
            if oedge == u32::MAX {
                continue;
            }
            let oface = mesh_edge_face(oedge);
            if self.face_in_any_patch[oface as usize]
                || self.face_to_candidate[oface as usize] != usize::MAX
            {
                continue;
            }
            let v0 = self.mesh.vertex_at(mesh_edge_index0(edge));
            let v1 = self.mesh.vertex_at(mesh_edge_index1(edge));
            let mut free_vertex = u32::MAX;
            let mut orient = 0.0_f32;
            for j in 0..3_u32 {
                let v = self.mesh.vertex_at(oface * 3 + j);
                if v != v0 && v != v1 {
                    free_vertex = v;
                    let other_pv = self.mesh.vertex_at(face * 3 + j);
                    orient = Self::orient_to_edge(
                        self.texcoords[v0 as usize],
                        self.texcoords[v1 as usize],
                        self.texcoords[other_pv as usize],
                    );
                    break;
                }
            }
            if free_vertex == u32::MAX || self.vertex_in_patch[free_vertex as usize] {
                continue;
            }
            if self.face_invalid[oface as usize] {
                continue;
            }
            self.add_candidate_face(edge, orient, oface, oedge, free_vertex);
        }
    }

    fn add_candidate_face(
        &mut self,
        patch_edge: u32,
        patch_vertex_orient: f32,
        face: u32,
        edge: u32,
        free_vertex: u32,
    ) {
        let mut tcs = self.ortho_project_face(face);
        let vertex0 = self.mesh.vertex_at(mesh_edge_index0(patch_edge));
        let vertex1 = self.mesh.vertex_at(mesh_edge_index1(patch_edge));
        let ev0 = self.mesh.vertex_at(mesh_edge_index0(edge));
        let ev1 = self.mesh.vertex_at(mesh_edge_index1(edge));
        let mut local_v0 = usize::MAX;
        let mut local_v1 = usize::MAX;
        let mut local_free = usize::MAX;
        for i in 0..3_usize {
            let v = self.mesh.vertex_at(face * 3 + (i as u32));
            if v == ev1 {
                local_v0 = i;
            } else if v == ev0 {
                local_v1 = i;
            } else {
                local_free = i;
            }
        }
        if local_v0 == usize::MAX || local_v1 == usize::MAX || local_free == usize::MAX {
            self.face_invalid[face as usize] = true;
            return;
        }
        let patch_edge_vec = self.texcoords[vertex1 as usize] - self.texcoords[vertex0 as usize];
        let local_edge_vec = tcs[local_v1] - tcs[local_v0];
        let len1 = length_vec2(patch_edge_vec);
        let len2 = length_vec2(local_edge_vec);
        if len1 <= 0.0_f32 || len2 <= 0.0_f32 {
            return;
        }
        let scale = len1 / len2;
        for uv in &mut tcs {
            *uv *= scale;
        }
        let translate = self.texcoords[vertex0 as usize] - tcs[local_v0];
        for uv in &mut tcs {
            *uv += translate;
        }
        let angle = libm::atan2f(patch_edge_vec.y, patch_edge_vec.x)
            - libm::atan2f(local_edge_vec.y, local_edge_vec.x);
        let c = libm::cosf(angle);
        let s = libm::sinf(angle);
        let anchor = tcs[local_v0];
        for i in 0..3 {
            if i == local_v0 {
                continue;
            }
            let rel = tcs[i] - anchor;
            tcs[i] = Vec2::new(
                rel.x * c - rel.y * s + anchor.x,
                rel.y * c + rel.x * s + anchor.y,
            );
        }
        if !tcs[local_free].x.is_finite() || !tcs[local_free].y.is_finite() {
            self.face_invalid[face as usize] = true;
            return;
        }
        let f_orient = Self::orient_to_edge(
            self.texcoords[vertex0 as usize],
            self.texcoords[vertex1 as usize],
            tcs[local_free],
        );
        if (patch_vertex_orient < 0.0 && f_orient < 0.0)
            || (patch_vertex_orient > 0.0 && f_orient > 0.0)
        {
            self.face_invalid[face as usize] = true;
            return;
        }
        let stretch = Self::compute_stretch(
            self.mesh.positions[vertex0 as usize],
            self.mesh.positions[vertex1 as usize],
            self.mesh.positions[free_vertex as usize],
            tcs[0],
            tcs[1],
            tcs[2],
        );
        if stretch >= f32::MAX {
            self.face_invalid[face as usize] = true;
            return;
        }
        let cost = libm::fabsf(stretch - 1.0_f32);
        if cost > 0.5_f32 {
            self.face_invalid[face as usize] = true;
            return;
        }

        let cid = self.pool.len();
        self.pool.push(PiecewiseCandidate {
            face,
            vertex: free_vertex,
            prev: usize::MAX,
            next: usize::MAX,
            position: tcs[local_free],
            cost,
            max_cost: cost,
            patch_edge,
            patch_vertex_orient,
        });
        self.candidates.push(cid);
        self.face_to_candidate[face as usize] = cid;

        // Link with existing candidates sharing `free_vertex`.
        let prev_len = self.candidates.len() - 1;
        for i in 0..prev_len {
            let other = self.candidates[i];
            if self.pool[other].vertex == free_vertex {
                let mut tail = other;
                while self.pool[tail].next != usize::MAX {
                    tail = self.pool[tail].next;
                }
                self.pool[cid].prev = tail;
                self.pool[cid].next = usize::MAX;
                self.pool[tail].next = cid;
                break;
            }
        }
        let head = self.linked_head(cid);
        let mut max_cost = 0.0_f32;
        let mut cur = head;
        while cur != usize::MAX {
            max_cost = max_cost.max(self.pool[cur].cost);
            cur = self.pool[cur].next;
        }
        cur = head;
        while cur != usize::MAX {
            self.pool[cur].max_cost = max_cost;
            cur = self.pool[cur].next;
        }
    }

    #[inline]
    fn linked_head(&self, mut cid: usize) -> usize {
        while self.pool[cid].prev != usize::MAX {
            cid = self.pool[cid].prev;
        }
        cid
    }

    fn remove_linked_candidates(&mut self, head: usize) {
        let mut cur = head;
        while cur != usize::MAX {
            let next = self.pool[cur].next;
            let f = self.pool[cur].face as usize;
            self.face_to_candidate[f] = usize::MAX;
            if let Some(pos) = self.candidates.iter().position(|&c| c == cur) {
                self.candidates.remove(pos);
            }
            cur = next;
        }
    }

    fn ortho_project_face(&self, face: u32) -> [Vec2; 3] {
        let normal = -self.mesh.compute_face_normal(face);
        let p0 = self.mesh.positions[self.mesh.vertex_at(face * 3) as usize];
        let p1 = self.mesh.positions[self.mesh.vertex_at(face * 3 + 1) as usize];
        let tangent = normalize_vec3(p1 - p0);
        let bitangent = normal.cross(tangent);
        let mut out = [Vec2::ZERO; 3];
        for i in 0..3_u32 {
            let pos = self.mesh.positions[self.mesh.vertex_at(face * 3 + i) as usize];
            out[i as usize] = Vec2::new(tangent.dot(pos), bitangent.dot(pos));
        }
        out
    }

    fn compute_stretch(p1: Vec3, p2: Vec3, p3: Vec3, t1: Vec2, t2: Vec2, t3: Vec2) -> f32 {
        let mut param_area = ((t2.y - t1.y) * (t3.x - t1.x) - (t3.y - t1.y) * (t2.x - t1.x)) * 0.5;
        if is_zero(param_area, K_AREA_EPSILON) {
            return f32::MAX;
        }
        if param_area < 0.0 {
            param_area = libm::fabsf(param_area);
        }
        let geom_area = length_vec3((p2 - p1).cross(p3 - p1)) * 0.5_f32;
        if param_area <= geom_area {
            param_area / geom_area
        } else {
            geom_area / param_area
        }
    }

    #[inline]
    fn orient_to_edge(e0: Vec2, e1: Vec2, pt: Vec2) -> f32 {
        (e0.x - pt.x) * (e1.y - pt.y) - (e0.y - pt.y) * (e1.x - pt.x)
    }
}

/// Exact port of `xatlas::internal::param::Quality`.
#[derive(Default)]
pub struct XaQuality {
    pub boundary_intersection: bool,
    pub total_triangle_count: u32,
    pub flipped_triangle_count: u32,
    pub zero_area_triangle_count: u32,
    pub total_parametric_area: f32,
    pub total_geometric_area: f32,
    pub stretch_metric: f32,
    pub max_stretch_metric: f32,
    pub conformal_metric: f32,
    pub authalic_metric: f32,
}

impl XaQuality {
    pub fn compute_boundary_intersection(&mut self, mesh: &XaMesh, grid: &mut XaUniformGrid2) {
        grid.reset(mesh.boundary_edges.len());
        for &e in &mesh.boundary_edges {
            grid.append(e);
        }
        self.boundary_intersection =
            grid.intersect_edges(&mesh.texcoords, Some(&mesh.indices), mesh.epsilon, &[], &[]);
    }

    pub fn compute_flipped_faces(&mut self, mesh: &XaMesh) {
        self.total_triangle_count = 0;
        self.flipped_triangle_count = 0;
        self.zero_area_triangle_count = 0;
        let fc = mesh.face_count();
        for f in 0..fc {
            let t0 = mesh.texcoords[mesh.vertex_at(f * 3) as usize];
            let t1 = mesh.texcoords[mesh.vertex_at(f * 3 + 1) as usize];
            let t2 = mesh.texcoords[mesh.vertex_at(f * 3 + 2) as usize];
            self.total_triangle_count += 1;
            let param_area = ((t1.y - t0.y) * (t2.x - t0.x) - (t2.y - t0.y) * (t1.x - t0.x)) * 0.5;
            if is_zero(param_area, K_AREA_EPSILON) {
                self.zero_area_triangle_count += 1;
                continue;
            }
            if param_area < 0.0_f32 {
                self.flipped_triangle_count += 1;
            }
        }
        if self.flipped_triangle_count + self.zero_area_triangle_count == self.total_triangle_count
        {
            self.flipped_triangle_count = 0;
        }
        if self.flipped_triangle_count > self.total_triangle_count / 2 {
            self.flipped_triangle_count = self.total_triangle_count - self.flipped_triangle_count;
        }
    }

    pub fn compute_metrics(&mut self, mesh: &XaMesh) {
        self.total_geometric_area = 0.0;
        self.total_parametric_area = 0.0;
        self.stretch_metric = 0.0;
        self.max_stretch_metric = 0.0;
        self.conformal_metric = 0.0;
        self.authalic_metric = 0.0;
        let fc = mesh.face_count();
        for f in 0..fc {
            let v0 = mesh.vertex_at(f * 3) as usize;
            let v1 = mesh.vertex_at(f * 3 + 1) as usize;
            let v2 = mesh.vertex_at(f * 3 + 2) as usize;
            let p0 = mesh.positions[v0];
            let p1 = mesh.positions[v1];
            let p2 = mesh.positions[v2];
            let tc0 = mesh.texcoords[v0];
            let tc1 = mesh.texcoords[v1];
            let tc2 = mesh.texcoords[v2];
            let (t1, s1) = (tc0.x, tc0.y);
            let (t2, s2) = (tc1.x, tc1.y);
            let (t3, s3) = (tc2.x, tc2.y);
            let mut param_area = ((s2 - s1) * (t3 - t1) - (s3 - s1) * (t2 - t1)) * 0.5_f32;
            if is_zero(param_area, K_AREA_EPSILON) {
                continue;
            }
            if param_area < 0.0 {
                param_area = libm::fabsf(param_area);
            }
            let geom_area = length_vec3((p1 - p0).cross(p2 - p0)) / 2.0_f32;
            let inv2a = 1.0_f32 / (2.0_f32 * param_area);
            let ss = (p0 * (t2 - t3) + p1 * (t3 - t1) + p2 * (t1 - t2)) * inv2a;
            let st = (p0 * (s3 - s2) + p1 * (s1 - s3) + p2 * (s2 - s1)) * inv2a;
            let a = ss.dot(ss);
            let b = ss.dot(st);
            let c = st.dot(st);
            let disc = libm::sqrtf(square(a - c) + 4.0 * square(b));
            let sigma1 = libm::sqrtf(0.5_f32 * (a + c - disc).max(0.0_f32));
            let sigma2 = libm::sqrtf(0.5_f32 * (a + c + disc).max(0.0_f32));
            let rms_stretch = libm::sqrtf(f32::midpoint(a, c));
            self.stretch_metric += square(rms_stretch) * geom_area;
            self.max_stretch_metric = self.max_stretch_metric.max(sigma2);
            if !is_zero(sigma1, 0.000_001_f32) {
                self.conformal_metric += (sigma2 / sigma1) * geom_area;
            }
            self.authalic_metric += (sigma1 * sigma2) * geom_area;
            self.total_geometric_area += geom_area;
            self.total_parametric_area += param_area;
        }
        if self.total_geometric_area > 0.0_f32 {
            let norm_factor = libm::sqrtf(self.total_parametric_area / self.total_geometric_area);
            self.stretch_metric =
                libm::sqrtf(self.stretch_metric / self.total_geometric_area) * norm_factor;
            self.max_stretch_metric *= norm_factor;
            self.conformal_metric = libm::sqrtf(self.conformal_metric / self.total_geometric_area);
            self.authalic_metric = libm::sqrtf(self.authalic_metric / self.total_geometric_area);
        }
    }
}

/// Exact port of `xatlas::internal::param::Chart`.
pub struct XaParamChart {
    pub basis: XaBasis,
    pub unified_mesh: XaMesh,
    pub chart_type: ChartType,
    pub generator_type: ChartGeneratorType,
    pub original_vertex_count: u32,
    pub original_indices: Vec<u32>,
    pub face_to_source_face_map: Vec<u32>,
    pub vertex_to_source_vertex_map: Vec<u32>,
    pub chart_vertex_to_unified_vertex_map: Vec<u32>,
    pub backup_texcoords: Vec<Vec2>,
    pub quality: XaQuality,
    pub is_invalid: bool,
    pub material: u32,
}

impl XaParamChart {
    pub fn from_segmented(
        basis: XaBasis,
        generator_type: ChartGeneratorType,
        faces: &[u32],
        source_mesh: &XaMesh,
        material: u32,
    ) -> Self {
        let fc = faces.len();
        let approx_vc = (fc * 3).min(source_mesh.vertex_count() as usize);
        let mut unified_mesh = XaMesh::new(source_mesh.epsilon, approx_vc, fc, 0);
        let mut src_to_unified = XaHashMap::new((approx_vc as u32).max(1), |v: u32| v);
        let mut src_to_chart = XaHashMap::new((approx_vc as u32).max(1), |v: u32| v);
        let mut original_indices = vec![0_u32; fc * 3];
        let mut vertex_to_source_vertex_map = Vec::with_capacity(approx_vc);
        let mut chart_vertex_to_unified_vertex_map = Vec::with_capacity(approx_vc);
        let mut original_vertex_count = 0_u32;

        for f in 0..fc {
            let src_face = faces[f];
            let mut u_tri = [0_u32; 3];
            for i in 0..3 {
                let src_v = source_mesh.vertex_at(src_face * 3 + (i as u32));
                let mut src_unified = source_mesh.first_colocal_vertex[src_v as usize];
                if generator_type == ChartGeneratorType::OriginalUv
                    && src_v != src_unified
                    && !equal_vec2(
                        source_mesh.texcoords[src_v as usize],
                        source_mesh.texcoords[src_unified as usize],
                        source_mesh.epsilon,
                    )
                {
                    src_unified = src_v;
                }
                let mut uv_idx = src_to_unified.get(src_unified);
                if uv_idx == u32::MAX {
                    uv_idx = src_to_unified.add(src_unified);
                    unified_mesh.add_vertex(
                        source_mesh.positions[src_v as usize],
                        Vec3::ZERO,
                        source_mesh.texcoords[src_v as usize],
                    );
                }
                let mut cv_idx = src_to_chart.get(src_v);
                if cv_idx == u32::MAX {
                    cv_idx = src_to_chart.add(src_v);
                    vertex_to_source_vertex_map.push(src_v);
                    chart_vertex_to_unified_vertex_map.push(uv_idx);
                    original_vertex_count += 1;
                }
                original_indices[f * 3 + i] = cv_idx;
                u_tri[i] = uv_idx;
            }
            unified_mesh.add_face(u_tri, false, u32::MAX);
        }
        unified_mesh.create_boundaries();
        let chart_type = if generator_type == ChartGeneratorType::Planar {
            ChartType::Planar
        } else {
            ChartType::Lscm
        };

        Self {
            basis,
            unified_mesh,
            chart_type,
            generator_type,
            original_vertex_count,
            original_indices,
            face_to_source_face_map: faces.to_vec(),
            vertex_to_source_vertex_map,
            chart_vertex_to_unified_vertex_map,
            backup_texcoords: Vec::new(),
            quality: XaQuality::default(),
            is_invalid: false,
            material,
        }
    }

    pub fn from_piecewise(
        parent: &Self,
        faces: &[u32],
        texcoords: &[Vec2],
        source_mesh: &XaMesh,
    ) -> Self {
        let fc = faces.len();
        let face_to_source_face_map: Vec<u32> = faces
            .iter()
            .map(|&f| parent.face_to_source_face_map[f as usize])
            .collect();
        let mut chart_mesh_indices = vec![u32::MAX; source_mesh.vertex_count() as usize];
        let mut unified_mesh = XaMesh::new(source_mesh.epsilon, fc * 3, fc, 0);
        let mut src_to_unified = XaHashMap::new(((fc * 3) as u32).max(1), |v: u32| v);
        let mut original_vertex_count = 0_u32;
        let mut vertex_to_source_vertex_map = Vec::new();
        let mut chart_vertex_to_unified_vertex_map = Vec::new();

        for f in 0..fc {
            let src_face = face_to_source_face_map[f];
            let p_face = faces[f];
            for i in 0..3_u32 {
                let v = source_mesh.vertex_at(src_face * 3 + i);
                let src_unified = source_mesh.first_colocal_vertex[v as usize];
                let parent_v = parent.unified_mesh.vertex_at(p_face * 3 + i);
                let mut u_idx = src_to_unified.get(src_unified);
                if u_idx == u32::MAX {
                    u_idx = src_to_unified.add(src_unified);
                    unified_mesh.add_vertex(
                        source_mesh.positions[v as usize],
                        Vec3::ZERO,
                        texcoords[parent_v as usize],
                    );
                }
                if chart_mesh_indices[v as usize] == u32::MAX {
                    chart_mesh_indices[v as usize] = original_vertex_count;
                    original_vertex_count += 1;
                    vertex_to_source_vertex_map.push(v);
                    chart_vertex_to_unified_vertex_map.push(u_idx);
                }
            }
        }
        let mut original_indices = vec![0_u32; fc * 3];
        for f in 0..fc {
            let src_face = face_to_source_face_map[f];
            let mut u_tri = [0_u32; 3];
            for i in 0..3 {
                let v = source_mesh.vertex_at(src_face * 3 + (i as u32));
                original_indices[f * 3 + i] = chart_mesh_indices[v as usize];
                let src_unified = source_mesh.first_colocal_vertex[v as usize];
                u_tri[i] = src_to_unified.get(src_unified);
            }
            unified_mesh.add_face(u_tri, false, u32::MAX);
        }
        unified_mesh.create_boundaries();
        let backup_texcoords = unified_mesh.texcoords.clone();
        Self {
            basis: XaBasis::default(),
            unified_mesh,
            chart_type: ChartType::Piecewise,
            generator_type: ChartGeneratorType::Piecewise,
            original_vertex_count,
            original_indices,
            face_to_source_face_map,
            vertex_to_source_vertex_map,
            chart_vertex_to_unified_vertex_map,
            backup_texcoords,
            quality: XaQuality::default(),
            is_invalid: false,
            material: parent.material,
        }
    }

    pub fn parameterize(
        &mut self,
        options: &ChartOptions,
        boundary_grid: &mut XaUniformGrid2,
        external_param: &mut Option<ParamCallback<'_>>,
    ) {
        let uvc = self.unified_mesh.vertex_count() as usize;
        if self.generator_type != ChartGeneratorType::OriginalUv {
            for i in 0..uvc {
                let pos = self.unified_mesh.positions[i];
                self.unified_mesh.texcoords[i] =
                    Vec2::new(self.basis.tangent.dot(pos), self.basis.bitangent.dot(pos));
            }
            if self.chart_type != ChartType::Planar {
                self.quality
                    .compute_boundary_intersection(&self.unified_mesh, boundary_grid);
                self.quality.compute_flipped_faces(&self.unified_mesh);
                self.quality.compute_metrics(&self.unified_mesh);
                if !self.quality.boundary_intersection
                    && self.quality.flipped_triangle_count == 0
                    && self.quality.zero_area_triangle_count == 0
                    && self.quality.total_geometric_area > 0.0_f32
                    && self.quality.stretch_metric <= 1.1_f32
                    && self.quality.max_stretch_metric <= 1.25_f32
                {
                    self.chart_type = ChartType::Ortho;
                }
            }
            if self.chart_type == ChartType::Lscm {
                if let Some(pf) = options.param_func {
                    self.apply_custom_param_checked(pf, boundary_grid);
                } else if let Some(cb) = external_param.as_deref_mut() {
                    self.apply_custom_param_checked(|p, u, idx| cb(p, u, idx), boundary_grid);
                } else {
                    compute_least_squares_conformal_map(&mut self.unified_mesh);
                }
                self.quality
                    .compute_boundary_intersection(&self.unified_mesh, boundary_grid);
                self.quality.compute_flipped_faces(&self.unified_mesh);
                if self.quality.boundary_intersection
                    || self.quality.flipped_triangle_count > 0
                    || self.quality.zero_area_triangle_count > 0
                {
                    self.is_invalid = true;
                }
            } else if options.param_func.is_some() || external_param.is_some() {
                // Allow custom callbacks to customize even planar/ortho charts safely if valid.
                if let Some(pf) = options.param_func {
                    self.apply_custom_param_checked(pf, boundary_grid);
                } else if let Some(cb) = external_param.as_deref_mut() {
                    self.apply_custom_param_checked(|p, u, idx| cb(p, u, idx), boundary_grid);
                }
            }
        }
        if options.fix_winding
            && self.unified_mesh.face_count() > 0
            && self.unified_mesh.compute_face_parametric_area(0) < 0.0_f32
        {
            for uv in &mut self.unified_mesh.texcoords {
                uv.x = -uv.x;
            }
        }
        self.backup_texcoords = self.unified_mesh.texcoords.clone();
    }

    fn apply_custom_param_checked<F: FnMut(&[[f32; 3]], &mut [[f32; 2]], &[u32])>(
        &mut self,
        mut cb: F,
        boundary_grid: &mut XaUniformGrid2,
    ) {
        let old_uvs = self.unified_mesh.texcoords.clone();
        let pos_arr: Vec<[f32; 3]> = self
            .unified_mesh
            .positions
            .iter()
            .map(|p| [p.x, p.y, p.z])
            .collect();
        let mut uv_arr: Vec<[f32; 2]> = self
            .unified_mesh
            .texcoords
            .iter()
            .map(|u| [u.x, u.y])
            .collect();
        cb(&pos_arr, &mut uv_arr, &self.unified_mesh.indices);
        // Normalize extreme valid scales in f64 so huge valid coordinates (e.g. 1e20) do not overflow f32 areas.
        let mut all_finite = true;
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &[u, v] in &uv_arr {
            if !u.is_finite() || !v.is_finite() {
                all_finite = false;
                break;
            }
            min_x = min_x.min(f64::from(u));
            min_y = min_y.min(f64::from(v));
            max_x = max_x.max(f64::from(u));
            max_y = max_y.max(f64::from(v));
        }
        if !all_finite {
            return;
        }
        let span = (max_x - min_x).max(max_y - min_y);
        if span <= 0.0 || !span.is_finite() {
            return;
        }
        let rescale = !(1.0e-8..=1.0e8).contains(&span);
        let inv_span = if rescale { 1.0 / span } else { 1.0 };
        for (i, &[u, v]) in uv_arr.iter().enumerate() {
            if rescale {
                self.unified_mesh.texcoords[i] = Vec2::new(
                    ((f64::from(u) - min_x) * inv_span) as f32,
                    ((f64::from(v) - min_y) * inv_span) as f32,
                );
            } else {
                self.unified_mesh.texcoords[i] = Vec2::new(u, v);
            }
        }
        let mut q = XaQuality::default();
        q.compute_boundary_intersection(&self.unified_mesh, boundary_grid);
        q.compute_flipped_faces(&self.unified_mesh);
        if q.boundary_intersection || q.flipped_triangle_count > 0 || q.zero_area_triangle_count > 0
        {
            // Reject self-intersecting / flipped custom UVs.
            self.unified_mesh.texcoords = old_uvs;
        }
    }

    pub fn restore_texcoords(&mut self) {
        self.unified_mesh
            .texcoords
            .copy_from_slice(&self.backup_texcoords);
    }

    pub fn compute_parametric_bounds(&self) -> Vec2 {
        let mut min_c = Vec2::splat(f32::MAX);
        let mut max_c = Vec2::splat(-f32::MAX);
        for &tc in &self.unified_mesh.texcoords {
            min_c = min_c.min(tc);
            max_c = max_c.max(tc);
        }
        (max_c - min_c) * 0.5_f32
    }
}

/// Exact port of `xatlas::internal::param::ChartGroup`.
pub struct XaParamChartGroup {
    pub charts: Vec<XaParamChart>,
}

impl XaParamChartGroup {
    pub fn compute(
        source_mesh: &XaMesh,
        group_faces: &[u32],
        options: &ChartOptions,
        boundary_grid: &mut XaUniformGrid2,
        external_param: &mut Option<ParamCallback<'_>>,
    ) -> Self {
        let fc = group_faces.len();
        let approx_vc = (fc * 3).min(source_mesh.vertex_count() as usize);
        let group_flags = source_mesh.flags & MESH_FLAG_HAS_NORMALS;
        let mut sub_mesh = XaMesh::new(source_mesh.epsilon, approx_vc, fc, group_flags);
        let mut src_to_sub = XaHashMap::new((approx_vc as u32).max(1), |v: u32| v);

        for &face in group_faces {
            for i in 0..3_u32 {
                let v = source_mesh.vertex_at(face * 3 + i);
                if src_to_sub.get(v) == u32::MAX {
                    src_to_sub.add(v);
                    let n = if (group_flags & MESH_FLAG_HAS_NORMALS) != 0 {
                        source_mesh.normals[v as usize]
                    } else {
                        Vec3::ZERO
                    };
                    sub_mesh.add_vertex(
                        source_mesh.positions[v as usize],
                        n,
                        source_mesh.texcoords[v as usize],
                    );
                }
            }
        }
        for &face in group_faces {
            let mut tri = [0_u32; 3];
            for i in 0..3 {
                let v = source_mesh.vertex_at(face * 3 + (i as u32));
                tri[i] = src_to_sub.get(v);
            }
            sub_mesh.add_face(tri, false, u32::MAX);
        }
        sub_mesh.create_colocals();
        sub_mesh.create_boundaries();
        sub_mesh.destroy_edge_map();

        let segmented = segment_chart_group_mesh(&sub_mesh, options);
        let material = if fc > 0 {
            let m = source_mesh.face_material(group_faces[0]);
            if m == u32::MAX {
                0
            } else {
                m
            }
        } else {
            0
        };

        let mut valid_charts: Vec<XaParamChart> = Vec::new();
        let mut recomputed_charts: Vec<XaParamChart> = Vec::new();

        for seg in segmented {
            let mapped_faces: Vec<u32> =
                seg.faces.iter().map(|&f| group_faces[f as usize]).collect();
            let mut chart = XaParamChart::from_segmented(
                seg.basis,
                seg.generator_type,
                &mapped_faces,
                source_mesh,
                material,
            );
            chart.parameterize(options, boundary_grid, external_param);
            if chart.is_invalid {
                // Recompute invalid chart via PiecewiseParam (`XA_RECOMPUTE_CHARTS == 1`).
                let mut pp = PiecewiseParam::new(&chart.unified_mesh);
                while pp.compute_chart() {
                    let sub_chart =
                        XaParamChart::from_piecewise(&chart, &pp.patch, &pp.texcoords, source_mesh);
                    recomputed_charts.push(sub_chart);
                }
            } else {
                valid_charts.push(chart);
            }
        }
        // Exact xatlas order: valid charts first, followed by recomputed piecewise charts.
        valid_charts.extend(recomputed_charts);
        Self {
            charts: valid_charts,
        }
    }
}

/// Output of `param::Atlas::computeCharts` for one 3D mesh.
pub struct XaParamMeshResult {
    pub invalid_geometry: XaInvalidMeshGeometry,
    pub chart_groups: Vec<XaParamChartGroup>,
}

impl XaParamMeshResult {
    pub fn compute(
        source_mesh: &XaMesh,
        options: &ChartOptions,
        external_param: &mut Option<ParamCallback<'_>>,
    ) -> Self {
        let face_groups = XaMeshFaceGroups::compute(source_mesh);
        let invalid_geometry = XaInvalidMeshGeometry::extract(source_mesh, &face_groups);
        let group_count = face_groups.face_counts.len();

        #[cfg(feature = "parallel")]
        let chart_groups =
            if external_param.is_none() && options.param_func.is_none() && group_count > 1 {
                (0..group_count)
                    .into_par_iter()
                    .map(|g| {
                        let g_faces = face_groups.collect_group_faces(g);
                        let mut boundary_grid = XaUniformGrid2::default();
                        XaParamChartGroup::compute(
                            source_mesh,
                            &g_faces,
                            options,
                            &mut boundary_grid,
                            &mut None,
                        )
                    })
                    .collect()
            } else {
                let mut groups = Vec::with_capacity(group_count);
                let mut boundary_grid = XaUniformGrid2::default();
                for g in 0..group_count {
                    let g_faces = face_groups.collect_group_faces(g);
                    groups.push(XaParamChartGroup::compute(
                        source_mesh,
                        &g_faces,
                        options,
                        &mut boundary_grid,
                        external_param,
                    ));
                }
                groups
            };

        #[cfg(not(feature = "parallel"))]
        let chart_groups = {
            let mut groups = Vec::with_capacity(group_count);
            let mut boundary_grid = XaUniformGrid2::default();
            for g in 0..group_count {
                let g_faces = face_groups.collect_group_faces(g);
                groups.push(XaParamChartGroup::compute(
                    source_mesh,
                    &g_faces,
                    options,
                    &mut boundary_grid,
                    external_param,
                ));
            }
            groups
        };

        Self {
            invalid_geometry,
            chart_groups,
        }
    }
}

/// UV mesh chart result matching `xatlas::internal::segment::ComputeUvMeshChartsTask`.
pub struct XaUvMeshChart {
    pub faces: Vec<u32>,
    pub indices: Vec<u32>,
    pub material: u32,
}

pub struct XaUvMeshResult {
    pub texcoords: Vec<Vec2>,
    pub indices: Vec<u32>,
    pub vertex_to_chart_map: Vec<u32>,
    pub charts: Vec<XaUvMeshChart>,
}

impl XaUvMeshResult {
    pub fn compute(
        texcoords: &[Vec2],
        indices: &[u32],
        face_ignore: &[bool],
        face_materials: &[u32],
        has_materials: bool,
    ) -> Self {
        use crate::xatlas_math::hash_vec2_bytes;
        let vc = texcoords.len();
        let ic = indices.len();
        let fc = ic / 3;
        let mut vertex_to_chart_map = vec![u32::MAX; vc];
        let mut uv_to_edge_map = XaHashMap::new((ic as u32).max(1), |v: Vec2| hash_vec2_bytes(v));
        for &idx in indices {
            uv_to_edge_map.add(texcoords[idx as usize]);
        }
        let mut face_assigned = vec![false; fc];
        let mut charts: Vec<XaUvMeshChart> = Vec::new();

        let can_add = |chart_idx: u32,
                       face: usize,
                       charts_ref: &[XaUvMeshChart],
                       fa: &[bool],
                       v2c: &[u32]|
         -> bool {
            if fa[face] || face_ignore[face] {
                return false;
            }
            if has_materials
                && (chart_idx as usize) < charts_ref.len()
                && face_materials[face] != charts_ref[chart_idx as usize].material
            {
                return false;
            }
            for i in 0..3 {
                let v = indices[face * 3 + i] as usize;
                if v2c[v] != u32::MAX && v2c[v] != chart_idx {
                    return false;
                }
            }
            true
        };

        for f in 0..fc {
            let chart_idx = charts.len() as u32;
            if !can_add(chart_idx, f, &charts, &face_assigned, &vertex_to_chart_map) {
                continue;
            }
            let mat = if has_materials { face_materials[f] } else { 0 };
            charts.push(XaUvMeshChart {
                faces: Vec::new(),
                indices: Vec::new(),
                material: mat,
            });
            // Add seed face
            {
                let ch = charts.last_mut().expect("chart");
                face_assigned[f] = true;
                ch.faces.push(f as u32);
                for i in 0..3 {
                    let v = indices[f * 3 + i];
                    vertex_to_chart_map[v as usize] = chart_idx;
                    ch.indices.push(v);
                }
            }
            let mut f2 = 0_usize;
            loop {
                let mut new_assigned = false;
                let fc2 = charts[chart_idx as usize].faces.len();
                while f2 < fc2 {
                    let face = charts[chart_idx as usize].faces[f2] as usize;
                    for i in 0..3 {
                        let uv = texcoords[indices[face * 3 + i] as usize];
                        let mut edge = uv_to_edge_map.get(uv);
                        while edge != u32::MAX {
                            let new_face = (edge / 3) as usize;
                            if can_add(
                                chart_idx,
                                new_face,
                                &charts,
                                &face_assigned,
                                &vertex_to_chart_map,
                            ) {
                                face_assigned[new_face] = true;
                                let ch = &mut charts[chart_idx as usize];
                                ch.faces.push(new_face as u32);
                                for k in 0..3 {
                                    let v = indices[new_face * 3 + k];
                                    vertex_to_chart_map[v as usize] = chart_idx;
                                    ch.indices.push(v);
                                }
                                new_assigned = true;
                            }
                            edge = uv_to_edge_map.get_next(uv, edge);
                        }
                    }
                    f2 += 1;
                }
                if !new_assigned {
                    break;
                }
            }
        }

        Self {
            texcoords: texcoords.to_vec(),
            indices: indices.to_vec(),
            vertex_to_chart_map,
            charts,
        }
    }
}
