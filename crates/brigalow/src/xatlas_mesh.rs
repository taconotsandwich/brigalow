//! Exact safe `#![no_std]` + `alloc` port of `xatlas::internal::Mesh`, `MeshFaceGroups`, and
//! `InvalidMeshGeometry` (`xatlas_st.cpp:2365–3058`).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::float_cmp,
    dead_code
)]

use alloc::vec;
use alloc::vec::Vec;
use glam::{Vec2, Vec3};

use crate::mesh::InternalMesh;
use crate::xatlas_math::{
    equal_vec3, hash_vec3_bytes, length_vec3, mesh_edge_face, mesh_edge_index0, mesh_edge_index1,
    normalize_safe_vec3, triangle_area_2d, XaAabb, XaBvh, XaHashMap, K_AREA_EPSILON,
};

#[derive(Copy, Clone, PartialEq, Eq)]
pub struct EdgeKey {
    pub v0: u32,
    pub v1: u32,
}

#[inline]
pub fn edge_key_hash(k: EdgeKey) -> u32 {
    k.v0.wrapping_mul(32_768).wrapping_add(k.v1)
}

#[derive(Copy, Clone, PartialEq, Eq)]
struct ExactVec3Key(u32, u32, u32);

impl ExactVec3Key {
    #[inline]
    fn from_vec3(v: Vec3) -> Self {
        Self(v.x.to_bits(), v.y.to_bits(), v.z.to_bits())
    }
}

pub const MESH_FLAG_HAS_IGNORED_FACES: u32 = 1 << 0;
pub const MESH_FLAG_HAS_NORMALS: u32 = 1 << 1;
pub const MESH_FLAG_HAS_MATERIALS: u32 = 1 << 2;

/// Exact port of `xatlas::internal::Mesh`.
pub struct XaMesh {
    pub epsilon: f32,
    pub flags: u32,
    pub face_ignore: Vec<bool>,
    pub face_materials: Vec<u32>,
    pub indices: Vec<u32>,
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub texcoords: Vec<Vec2>,
    pub next_colocal_vertex: Vec<u32>,
    pub first_colocal_vertex: Vec<u32>,
    pub is_boundary_vertex: Vec<bool>,
    pub boundary_edges: Vec<u32>,
    pub opposite_edges: Vec<u32>,
    edge_map: XaHashMap<EdgeKey, fn(EdgeKey) -> u32>,
}

impl XaMesh {
    pub fn new(epsilon: f32, approx_verts: usize, approx_faces: usize, flags: u32) -> Self {
        Self {
            epsilon,
            flags,
            face_ignore: if (flags & MESH_FLAG_HAS_IGNORED_FACES) != 0 {
                Vec::with_capacity(approx_faces)
            } else {
                Vec::new()
            },
            face_materials: if (flags & MESH_FLAG_HAS_MATERIALS) != 0 {
                Vec::with_capacity(approx_faces)
            } else {
                Vec::new()
            },
            indices: Vec::with_capacity(approx_faces * 3),
            positions: Vec::with_capacity(approx_verts),
            normals: if (flags & MESH_FLAG_HAS_NORMALS) != 0 {
                Vec::with_capacity(approx_verts)
            } else {
                Vec::new()
            },
            texcoords: Vec::with_capacity(approx_verts),
            next_colocal_vertex: Vec::new(),
            first_colocal_vertex: Vec::new(),
            is_boundary_vertex: Vec::new(),
            boundary_edges: Vec::new(),
            opposite_edges: Vec::new(),
            edge_map: XaHashMap::new(((approx_faces * 3) as u32).max(1), edge_key_hash),
        }
    }

    /// Builds an `xatlas::internal::Mesh` directly from validated `InternalMesh` buffers.
    pub fn from_internal_mesh(im: &InternalMesh) -> Self {
        let mut flags = MESH_FLAG_HAS_IGNORED_FACES;
        if im.normals.is_some() {
            flags |= MESH_FLAG_HAS_NORMALS;
        }
        if im.has_materials {
            flags |= MESH_FLAG_HAS_MATERIALS;
        }
        let mut mesh = Self::new(
            im.epsilon,
            im.positions.len(),
            im.tri_orig_verts.len(),
            flags,
        );
        for i in 0..im.positions.len() {
            let n = im.normals.as_ref().map_or(Vec3::ZERO, |ns| ns[i]);
            let uv = im.input_uvs.as_ref().map_or(Vec2::ZERO, |us| us[i]);
            mesh.add_vertex(im.positions[i], n, uv);
        }
        for f in 0..im.tri_orig_verts.len() {
            let tri = im.tri_orig_verts[f];
            let mut ignore = im.tri_ignored_raw[f];
            if !ignore {
                for i in 0..3 {
                    let i1 = tri[i];
                    let i2 = tri[(i + 1) % 3];
                    if i1 == i2 {
                        ignore = true;
                        break;
                    }
                    let p1 = mesh.positions[i1 as usize];
                    let p2 = mesh.positions[i2 as usize];
                    if length_vec3(p2 - p1) <= 0.0_f32 {
                        ignore = true;
                        break;
                    }
                }
            }
            if !ignore {
                let a = mesh.positions[tri[0] as usize];
                let b = mesh.positions[tri[1] as usize];
                let c = mesh.positions[tri[2] as usize];
                let area = length_vec3((b - a).cross(c - a)) * 0.5_f32;
                if area <= K_AREA_EPSILON {
                    ignore = true;
                }
            }
            let mat = if im.has_materials {
                im.tri_material[f]
            } else {
                u32::MAX
            };
            mesh.add_face(tri, ignore, mat);
        }
        mesh.create_colocals();
        mesh
    }

    #[inline]
    pub fn add_vertex(&mut self, pos: Vec3, normal: Vec3, texcoord: Vec2) {
        self.positions.push(pos);
        if (self.flags & MESH_FLAG_HAS_NORMALS) != 0 {
            self.normals.push(normal);
        }
        self.texcoords.push(texcoord);
    }

    #[inline]
    pub fn add_face(&mut self, tri: [u32; 3], ignore: bool, material: u32) {
        if (self.flags & MESH_FLAG_HAS_IGNORED_FACES) != 0 {
            self.face_ignore.push(ignore);
        }
        if (self.flags & MESH_FLAG_HAS_MATERIALS) != 0 {
            self.face_materials.push(material);
        }
        let first_idx = self.indices.len();
        self.indices.extend_from_slice(&tri);
        for i in 0..3 {
            let v0 = self.indices[first_idx + i];
            let v1 = self.indices[first_idx + (i + 1) % 3];
            self.edge_map.add(EdgeKey { v0, v1 });
        }
    }

    pub fn create_colocals(&mut self) {
        if self.epsilon <= f32::EPSILON {
            self.create_colocals_hash();
        } else {
            self.create_colocals_bvh();
        }
    }

    fn create_colocals_hash(&mut self) {
        let vc = self.positions.len();
        let mut pos_map = XaHashMap::new((vc as u32).max(1), |v: Vec3| hash_vec3_bytes(v));
        for &p in &self.positions {
            pos_map.add(p);
        }
        self.next_colocal_vertex = vec![u32::MAX; vc];
        self.first_colocal_vertex = vec![u32::MAX; vc];
        let mut colocals: Vec<u32> = Vec::new();
        for i in 0..vc {
            if self.next_colocal_vertex[i] != u32::MAX {
                continue;
            }
            colocals.clear();
            colocals.push(i as u32);
            let pi = self.positions[i];
            let mut other = pos_map.get(pi);
            while other != u32::MAX {
                let ou = other as usize;
                if ou != i
                    && equal_vec3(pi, self.positions[ou], self.epsilon)
                    && self.next_colocal_vertex[ou] == u32::MAX
                {
                    colocals.push(other);
                }
                other = pos_map.get_next(pi, other);
            }
            if colocals.len() == 1 {
                self.next_colocal_vertex[i] = i as u32;
                self.first_colocal_vertex[i] = i as u32;
                continue;
            }
            colocals.sort_unstable();
            let clen = colocals.len();
            for j in 0..clen {
                let cur = colocals[j] as usize;
                self.next_colocal_vertex[cur] = colocals[(j + 1) % clen];
                self.first_colocal_vertex[cur] = colocals[0];
            }
        }
    }

    fn create_colocals_bvh(&mut self) {
        let vc = self.positions.len();
        let aabbs: Vec<XaAabb> = self
            .positions
            .iter()
            .map(|&p| XaAabb::from_point_radius(p, self.epsilon))
            .collect();
        let bvh = XaBvh::new(&aabbs, 4);
        self.next_colocal_vertex = vec![u32::MAX; vc];
        self.first_colocal_vertex = vec![u32::MAX; vc];
        let mut colocals: Vec<u32> = Vec::new();
        let mut potential: Vec<u32> = Vec::new();
        for i in 0..vc {
            if self.next_colocal_vertex[i] != u32::MAX {
                continue;
            }
            colocals.clear();
            colocals.push(i as u32);
            let pi = self.positions[i];
            bvh.query(XaAabb::from_point_radius(pi, self.epsilon), &mut potential);
            for &other in &potential {
                let ou = other as usize;
                if ou != i
                    && equal_vec3(pi, self.positions[ou], self.epsilon)
                    && self.next_colocal_vertex[ou] == u32::MAX
                {
                    colocals.push(other);
                }
            }
            if colocals.len() == 1 {
                self.next_colocal_vertex[i] = i as u32;
                self.first_colocal_vertex[i] = i as u32;
                continue;
            }
            colocals.sort_unstable();
            let clen = colocals.len();
            for j in 0..clen {
                let cur = colocals[j] as usize;
                self.next_colocal_vertex[cur] = colocals[(j + 1) % clen];
                self.first_colocal_vertex[cur] = colocals[0];
            }
        }
    }

    pub fn create_boundaries(&mut self) {
        let edge_count = self.indices.len();
        let vertex_count = self.positions.len();
        self.opposite_edges = vec![u32::MAX; edge_count];
        self.boundary_edges.clear();
        self.boundary_edges.reserve(edge_count / 10);
        self.is_boundary_vertex = vec![false; vertex_count];
        let face_count = edge_count / 3;
        for f in 0..face_count {
            if self.is_face_ignored(f as u32) {
                continue;
            }
            for j in 0..3 {
                let edge = f * 3 + j;
                let v0 = self.indices[edge];
                let v1 = self.indices[f * 3 + (j + 1) % 3];
                let opposite = self.find_edge(v1, v0);
                if opposite == u32::MAX {
                    self.boundary_edges.push(edge as u32);
                    self.is_boundary_vertex[v0 as usize] = true;
                    self.is_boundary_vertex[v1 as usize] = true;
                } else {
                    self.opposite_edges[edge] = opposite;
                }
            }
        }
    }

    pub fn find_edge(&self, v0: u32, v1: u32) -> u32 {
        let key = EdgeKey { v0, v1 };
        let mut edge = self.edge_map.get(key);
        while edge != u32::MAX {
            if !self.is_face_ignored(mesh_edge_face(edge)) {
                return edge;
            }
            edge = self.edge_map.get_next(key, edge);
        }
        if !self.next_colocal_vertex.is_empty() {
            let mut cv0 = v0;
            loop {
                let mut cv1 = v1;
                loop {
                    let ckey = EdgeKey { v0: cv0, v1: cv1 };
                    let mut cedge = self.edge_map.get(ckey);
                    while cedge != u32::MAX {
                        if !self.is_face_ignored(mesh_edge_face(cedge)) {
                            return cedge;
                        }
                        cedge = self.edge_map.get_next(ckey, cedge);
                    }
                    cv1 = self.next_colocal_vertex[cv1 as usize];
                    if cv1 == v1 {
                        break;
                    }
                }
                cv0 = self.next_colocal_vertex[cv0 as usize];
                if cv0 == v0 {
                    break;
                }
            }
        }
        u32::MAX
    }

    pub fn destroy_edge_map(&mut self) {
        self.edge_map.destroy();
    }

    #[inline]
    pub fn vertex_count(&self) -> u32 {
        self.positions.len() as u32
    }

    #[inline]
    pub fn face_count(&self) -> u32 {
        (self.indices.len() / 3) as u32
    }

    #[inline]
    pub fn edge_count(&self) -> u32 {
        self.indices.len() as u32
    }

    #[inline]
    pub fn vertex_at(&self, i: u32) -> u32 {
        self.indices[i as usize]
    }

    #[inline]
    pub fn is_face_ignored(&self, face: u32) -> bool {
        (self.flags & MESH_FLAG_HAS_IGNORED_FACES) != 0 && self.face_ignore[face as usize]
    }

    #[inline]
    pub fn face_material(&self, face: u32) -> u32 {
        if (self.flags & MESH_FLAG_HAS_MATERIALS) != 0 {
            self.face_materials[face as usize]
        } else {
            u32::MAX
        }
    }

    #[inline]
    pub fn compute_face_area(&self, face: u32) -> f32 {
        let base = (face as usize) * 3;
        let p0 = self.positions[self.indices[base] as usize];
        let p1 = self.positions[self.indices[base + 1] as usize];
        let p2 = self.positions[self.indices[base + 2] as usize];
        length_vec3((p1 - p0).cross(p2 - p0)) * 0.5_f32
    }

    #[inline]
    pub fn compute_surface_area(&self) -> f32 {
        let mut area = 0.0_f32;
        for f in 0..self.face_count() {
            area += self.compute_face_area(f);
        }
        area
    }

    #[inline]
    pub fn compute_face_parametric_area(&self, face: u32) -> f32 {
        let base = (face as usize) * 3;
        let t0 = self.texcoords[self.indices[base] as usize];
        let t1 = self.texcoords[self.indices[base + 1] as usize];
        let t2 = self.texcoords[self.indices[base + 2] as usize];
        triangle_area_2d(t0, t1, t2)
    }

    #[inline]
    pub fn compute_parametric_area(&self) -> f32 {
        let mut area = 0.0_f32;
        for f in 0..self.face_count() {
            area += libm::fabsf(self.compute_face_parametric_area(f));
        }
        area
    }

    #[inline]
    pub fn compute_face_center(&self, face: u32) -> Vec3 {
        let base = (face as usize) * 3;
        let p0 = self.positions[self.indices[base] as usize];
        let p1 = self.positions[self.indices[base + 1] as usize];
        let p2 = self.positions[self.indices[base + 2] as usize];
        let l0 = length_vec3(p1 - p0);
        let l1 = length_vec3(p2 - p1);
        let l2 = length_vec3(p0 - p2);
        let denom = l0 + l1 + l2;
        let inv = 1.0_f32 / denom;
        let m0 = (p0 + p1) * l0 * inv;
        let m1 = (p1 + p2) * l1 * inv;
        let m2 = (p2 + p0) * l2 * inv;
        m0 + m1 + m2
    }

    /// Exact `xatlas::internal::Mesh::computeFaceNormal`: `normalizeSafe(cross(p2 - p0, p1 - p0), (0, 0, 1))`.
    #[inline]
    pub fn compute_face_normal(&self, face: u32) -> Vec3 {
        let base = (face as usize) * 3;
        let p0 = self.positions[self.indices[base] as usize];
        let p1 = self.positions[self.indices[base + 1] as usize];
        let p2 = self.positions[self.indices[base + 2] as usize];
        let e0 = p2 - p0;
        let e1 = p1 - p0;
        normalize_safe_vec3(e0.cross(e1), Vec3::new(0.0, 0.0, 1.0))
    }

    #[inline]
    pub fn is_seam(&self, edge: u32) -> bool {
        let oedge = self.opposite_edges[edge as usize];
        if oedge == u32::MAX {
            return false;
        }
        let e0 = mesh_edge_index0(edge) as usize;
        let e1 = mesh_edge_index1(edge) as usize;
        let oe0 = mesh_edge_index0(oedge) as usize;
        let oe1 = mesh_edge_index1(oedge) as usize;
        self.indices[e0] != self.indices[oe1] || self.indices[e1] != self.indices[oe0]
    }

    #[inline]
    pub fn is_texture_seam(&self, edge: u32) -> bool {
        let oedge = self.opposite_edges[edge as usize];
        if oedge == u32::MAX {
            return false;
        }
        let e0 = mesh_edge_index0(edge) as usize;
        let e1 = mesh_edge_index1(edge) as usize;
        let oe0 = mesh_edge_index0(oedge) as usize;
        let oe1 = mesh_edge_index1(oedge) as usize;
        self.texcoords[self.indices[e0] as usize] != self.texcoords[self.indices[oe1] as usize]
            || self.texcoords[self.indices[e1] as usize]
                != self.texcoords[self.indices[oe0] as usize]
    }
}

/// Exact port of `xatlas::internal::MeshFaceGroups`.
pub struct XaMeshFaceGroups {
    pub groups: Vec<u32>,
    pub first_face: Vec<u32>,
    pub next_face: Vec<u32>,
    pub face_counts: Vec<u32>,
}

impl XaMeshFaceGroups {
    pub const INVALID: u32 = u32::MAX;

    pub fn compute(mesh: &XaMesh) -> Self {
        let n = mesh.face_count() as usize;
        let mut groups = vec![Self::INVALID; n];
        let mut first_face = Vec::new();
        let mut next_face = vec![u32::MAX; n];
        let mut face_counts = Vec::new();
        let mut grow_faces: Vec<u32> = Vec::new();
        let mut first_unassigned = 0_usize;
        let mut group = 0_u32;

        loop {
            let mut seed = u32::MAX;
            for (f, &g) in groups.iter().enumerate().skip(first_unassigned) {
                if g == Self::INVALID && !mesh.is_face_ignored(f as u32) {
                    seed = f as u32;
                    first_unassigned = f + 1;
                    break;
                }
            }
            if seed == u32::MAX {
                break;
            }
            groups[seed as usize] = group;
            next_face[seed as usize] = u32::MAX;
            first_face.push(seed);
            grow_faces.clear();
            grow_faces.push(seed);
            let mut prev_face = seed;
            let mut group_face_count = 1_u32;

            while let Some(f) = grow_faces.pop() {
                let material = mesh.face_material(f);
                let fbase = (f as usize) * 3;
                for re in 0..3 {
                    let v0 = mesh.indices[fbase + re];
                    let v1 = mesh.indices[fbase + (re + 1) % 3];
                    let oedge = mesh.find_edge(v1, v0);
                    if oedge == u32::MAX {
                        continue;
                    }
                    let oface = mesh_edge_face(oedge);
                    if mesh.is_face_ignored(oface) {
                        continue;
                    }
                    if mesh.face_material(oface) != material {
                        continue;
                    }
                    if groups[oface as usize] != Self::INVALID {
                        continue;
                    }
                    groups[oface as usize] = group;
                    next_face[oface as usize] = u32::MAX;
                    if prev_face != u32::MAX {
                        next_face[prev_face as usize] = oface;
                    }
                    prev_face = oface;
                    group_face_count += 1;
                    grow_faces.push(oface);
                }
            }
            face_counts.push(group_face_count);
            group += 1;
        }

        Self {
            groups,
            first_face,
            next_face,
            face_counts,
        }
    }

    pub fn collect_group_faces(&self, group: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.face_counts[group] as usize);
        let mut cur = self.first_face[group];
        while cur != u32::MAX {
            out.push(cur);
            cur = self.next_face[cur as usize];
        }
        out
    }
}

/// Exact port of `xatlas::internal::InvalidMeshGeometry`.
#[derive(Default)]
pub struct XaInvalidMeshGeometry {
    pub faces: Vec<u32>,
    pub indices: Vec<u32>,
    pub vertices: Vec<u32>,
}

impl XaInvalidMeshGeometry {
    pub fn extract(mesh: &XaMesh, groups: &XaMeshFaceGroups) -> Self {
        let mut faces = Vec::new();
        for f in 0..mesh.face_count() {
            if groups.groups[f as usize] == XaMeshFaceGroups::INVALID {
                faces.push(f);
            }
        }
        let fc = faces.len();
        let mut indices = vec![0_u32; fc * 3];
        let approx_vc = (fc * 3).min(mesh.vertex_count() as usize);
        let mut vertices = Vec::with_capacity(approx_vc);
        let mut src_to_new = XaHashMap::new((approx_vc as u32).max(1), |v: u32| v);
        for (fi, &face) in faces.iter().enumerate() {
            for i in 0..3 {
                let v = mesh.vertex_at(face * 3 + i);
                let mut nv = src_to_new.get(v);
                if nv == u32::MAX {
                    nv = src_to_new.add(v);
                    vertices.push(v);
                }
                indices[fi * 3 + (i as usize)] = nv;
            }
        }
        Self {
            faces,
            indices,
            vertices,
        }
    }
}
