//! Exact safe `#![no_std]` + `alloc` ports of `jpcy/xatlas` math, geometry, spatial,
//! linear-algebra (`opennl`), convex-hull (`BoundingBox2D`), and conservative AA rasterization
//! primitives (`xatlas_st.cpp`).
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
    clippy::manual_memcpy,
    clippy::needless_range_loop,
    clippy::doc_markdown,
    dead_code
)]

use alloc::vec;
use alloc::vec::Vec;
use glam::{Vec2, Vec3};

pub const K_PI: f32 = core::f32::consts::PI;
pub const K_EPSILON: f32 = 0.0001_f32;
pub const K_AREA_EPSILON: f32 = f32::EPSILON;
pub const K_NORMAL_EPSILON: f32 = 0.001_f32;

#[inline]
pub fn align_i32(x: i32, a: i32) -> i32 {
    (x + a - 1) & !(a - 1)
}

#[inline]
pub fn equal_f32(f0: f32, f1: f32, epsilon: f32) -> bool {
    let m = 1.0_f32.max(libm::fabsf(f0).max(libm::fabsf(f1)));
    libm::fabsf(f0 - f1) <= epsilon * m
}

#[inline]
pub fn is_zero(f: f32, epsilon: f32) -> bool {
    libm::fabsf(f) <= epsilon
}

#[inline]
pub fn square(f: f32) -> f32 {
    f * f
}

#[inline]
pub fn ftoi_ceil(val: f32) -> i32 {
    libm::ceilf(val) as i32
}

#[inline]
pub const fn next_power_of_two(mut x: u32) -> u32 {
    if x == 0 {
        return 1;
    }
    x -= 1;
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    x |= x >> 16;
    x.wrapping_add(1)
}

#[inline]
pub fn length_vec2(v: Vec2) -> f32 {
    libm::sqrtf(v.x * v.x + v.y * v.y)
}

#[inline]
pub fn normalize_vec2(v: Vec2) -> Vec2 {
    let l = length_vec2(v);
    if l > 0.0 {
        v * (1.0_f32 / l)
    } else {
        Vec2::ZERO
    }
}

#[inline]
pub fn normalize_safe_vec2(v: Vec2, fallback: Vec2) -> Vec2 {
    let l = length_vec2(v);
    if l > 0.0 {
        v * (1.0_f32 / l)
    } else {
        fallback
    }
}

#[inline]
pub fn equal_vec2(v1: Vec2, v2: Vec2, epsilon: f32) -> bool {
    equal_f32(v1.x, v2.x, epsilon) && equal_f32(v1.y, v2.y, epsilon)
}

#[inline]
pub fn length_vec3(v: Vec3) -> f32 {
    libm::sqrtf(v.x * v.x + v.y * v.y + v.z * v.z)
}

#[inline]
pub fn normalize_vec3(v: Vec3) -> Vec3 {
    let l = length_vec3(v);
    if l > 0.0 {
        v * (1.0_f32 / l)
    } else {
        Vec3::ZERO
    }
}

#[inline]
pub fn normalize_safe_vec3(v: Vec3, fallback: Vec3) -> Vec3 {
    let l = length_vec3(v);
    if l > 0.0 {
        v * (1.0_f32 / l)
    } else {
        fallback
    }
}

#[inline]
pub fn equal_vec3(v0: Vec3, v1: Vec3, epsilon: f32) -> bool {
    libm::fabsf(v0.x - v1.x) <= epsilon
        && libm::fabsf(v0.y - v1.y) <= epsilon
        && libm::fabsf(v0.z - v1.z) <= epsilon
}

#[inline]
pub fn is_normalized_vec3(v: Vec3) -> bool {
    equal_f32(length_vec3(v), 1.0_f32, K_NORMAL_EPSILON)
}

#[inline]
pub fn triangle_area_2d(a: Vec2, b: Vec2, c: Vec2) -> f32 {
    let v0 = a - c;
    let v1 = b - c;
    (v0.x * v1.y - v0.y * v1.x) * 0.5_f32
}

#[inline]
pub fn lines_intersect(a1: Vec2, a2: Vec2, b1: Vec2, b2: Vec2, epsilon: f32) -> bool {
    let v0 = a2 - a1;
    let v1 = b2 - b1;
    let denom = -v1.x * v0.y + v0.x * v1.y;
    if equal_f32(denom, 0.0_f32, epsilon) {
        return false;
    }
    let s = (-v0.y * (a1.x - b1.x) + v0.x * (a1.y - b1.y)) / denom;
    if s > epsilon && s < 1.0_f32 - epsilon {
        let t = (v1.x * (a1.y - b1.y) - v1.y * (a1.x - b1.x)) / denom;
        return t > epsilon && t < 1.0_f32 - epsilon;
    }
    false
}

#[inline]
pub const fn mesh_edge_face(edge: u32) -> u32 {
    edge / 3
}

#[inline]
pub const fn mesh_edge_index0(edge: u32) -> u32 {
    edge
}

#[inline]
pub const fn mesh_edge_index1(edge: u32) -> u32 {
    let face_first = (edge / 3) * 3;
    face_first + (edge - face_first + 1) % 3
}

#[derive(Copy, Clone, Debug, Default)]
pub struct XaBasis {
    pub tangent: Vec3,
    pub bitangent: Vec3,
    pub normal: Vec3,
}

impl XaBasis {
    #[inline]
    pub fn compute_tangent(normal: Vec3) -> Vec3 {
        let ax = libm::fabsf(normal.x);
        let ay = libm::fabsf(normal.y);
        let az = libm::fabsf(normal.z);
        let mut tangent = if ax < ay && ax < az {
            Vec3::new(1.0, 0.0, 0.0)
        } else if ay < az {
            Vec3::new(0.0, 1.0, 0.0)
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
        tangent -= normal * normal.dot(tangent);
        normalize_vec3(tangent)
    }

    #[inline]
    pub fn compute_bitangent(normal: Vec3, tangent: Vec3) -> Vec3 {
        normal.cross(tangent)
    }
}

/// Exact port of `xatlas::internal::Fit` (least-squares plane fit + 3x3 Householder/QL eigensolver).
pub struct XaFit;

impl XaFit {
    pub fn compute_basis(points: &[Vec3], basis: &mut XaBasis) -> bool {
        if Self::compute_least_squares_normal(points, &mut basis.normal) {
            basis.tangent = XaBasis::compute_tangent(basis.normal);
            basis.bitangent = XaBasis::compute_bitangent(basis.normal, basis.tangent);
            return true;
        }
        Self::compute_eigen(points, basis)
    }

    fn compute_least_squares_normal(points: &[Vec3], normal: &mut Vec3) -> bool {
        if points.len() < 3 {
            return false;
        }
        if points.len() == 3 {
            *normal = normalize_vec3((points[2] - points[0]).cross(points[1] - points[0]));
            return true;
        }
        let inv_n = 1.0_f32 / (points.len() as f32);
        let mut centroid = Vec3::ZERO;
        for &p in points {
            centroid += p;
        }
        centroid *= inv_n;

        let (mut xx, mut xy, mut xz, mut yy, mut yz, mut zz) =
            (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
        for &p in points {
            let r = p - centroid;
            xx += r.x * r.x;
            xy += r.x * r.y;
            xz += r.x * r.z;
            yy += r.y * r.y;
            yz += r.y * r.z;
            zz += r.z * r.z;
        }
        let det_x = yy * zz - yz * yz;
        let det_y = xx * zz - xz * xz;
        let det_z = xx * yy - xy * xy;
        let det_max = det_x.max(det_y.max(det_z));
        if det_max <= 0.0_f32 {
            return false;
        }
        let dir = if det_max == det_x {
            Vec3::new(det_x, xz * yz - xy * zz, xy * yz - xz * yy)
        } else if det_max == det_y {
            Vec3::new(xz * yz - xy * zz, det_y, xy * xz - yz * xx)
        } else {
            Vec3::new(xy * yz - xz * yy, xy * xz - yz * xx, det_z)
        };
        let len = length_vec3(dir);
        if is_zero(len, K_EPSILON) {
            return false;
        }
        *normal = dir * (1.0_f32 / len);
        is_normalized_vec3(*normal)
    }

    fn compute_eigen(points: &[Vec3], basis: &mut XaBasis) -> bool {
        let mut matrix = [0.0_f32; 6];
        Self::compute_covariance(points, &mut matrix);
        if matrix[0] == 0.0 && matrix[3] == 0.0 && matrix[5] == 0.0 {
            return false;
        }
        let mut eigen_values = [0.0_f32; 3];
        let mut eigen_vectors = [Vec3::ZERO; 3];
        if !Self::eigen_solve_symmetric_3(&matrix, &mut eigen_values, &mut eigen_vectors) {
            return false;
        }
        basis.normal = normalize_vec3(eigen_vectors[2]);
        basis.tangent = normalize_vec3(eigen_vectors[0]);
        basis.bitangent = normalize_vec3(eigen_vectors[1]);
        true
    }

    fn compute_covariance(points: &[Vec3], covariance: &mut [f32; 6]) {
        let mut centroid = Vec3::ZERO;
        for &p in points {
            centroid += p;
        }
        let inv = 1.0_f32 / (points.len() as f32);
        centroid *= inv;
        *covariance = [0.0_f32; 6];
        for &p in points {
            let v = p - centroid;
            covariance[0] += v.x * v.x;
            covariance[1] += v.x * v.y;
            covariance[2] += v.x * v.z;
            covariance[3] += v.y * v.y;
            covariance[4] += v.y * v.z;
            covariance[5] += v.z * v.z;
        }
    }

    fn eigen_solve_symmetric_3(
        matrix: &[f32; 6],
        eigen_values: &mut [f32; 3],
        eigen_vectors: &mut [Vec3; 3],
    ) -> bool {
        let mut subd = [0.0_f32; 3];
        let mut diag = [0.0_f32; 3];
        let mut work = [
            [matrix[0], matrix[1], matrix[2]],
            [matrix[1], matrix[3], matrix[4]],
            [matrix[2], matrix[4], matrix[5]],
        ];
        Self::eigen_tridiagonal(&mut work, &mut diag, &mut subd);
        if !Self::eigen_ql(&mut work, &mut diag, &mut subd) {
            *eigen_values = [0.0; 3];
            *eigen_vectors = [Vec3::ZERO; 3];
            return false;
        }
        *eigen_values = diag;
        for j in 0..3 {
            eigen_vectors[j] = Vec3::new(work[0][j], work[1][j], work[2][j]);
        }
        if eigen_values[2] > eigen_values[0] && eigen_values[2] > eigen_values[1] {
            eigen_values.swap(0, 2);
            eigen_vectors.swap(0, 2);
        }
        if eigen_values[1] > eigen_values[0] {
            eigen_values.swap(0, 1);
            eigen_vectors.swap(0, 1);
        }
        if eigen_values[2] > eigen_values[1] {
            eigen_values.swap(1, 2);
            eigen_vectors.swap(1, 2);
        }
        true
    }

    fn eigen_tridiagonal(mat: &mut [[f32; 3]; 3], diag: &mut [f32; 3], subd: &mut [f32; 3]) {
        const EPSILON: f32 = 1e-08_f32;
        let a = mat[0][0];
        let mut b = mat[0][1];
        let mut c = mat[0][2];
        let d = mat[1][1];
        let e = mat[1][2];
        let f = mat[2][2];
        diag[0] = a;
        subd[2] = 0.0;
        if libm::fabsf(c) >= EPSILON {
            let ell = libm::sqrtf(b * b + c * c);
            b /= ell;
            c /= ell;
            let q = 2.0 * b * e + c * (f - d);
            diag[1] = d + c * q;
            diag[2] = f - c * q;
            subd[0] = ell;
            subd[1] = e - b * q;
            mat[0] = [1.0, 0.0, 0.0];
            mat[1] = [0.0, b, c];
            mat[2] = [0.0, c, -b];
        } else {
            diag[1] = d;
            diag[2] = f;
            subd[0] = b;
            subd[1] = e;
            mat[0] = [1.0, 0.0, 0.0];
            mat[1] = [0.0, 1.0, 0.0];
            mat[2] = [0.0, 0.0, 1.0];
        }
    }

    fn eigen_ql(mat: &mut [[f32; 3]; 3], diag: &mut [f32; 3], subd: &mut [f32; 3]) -> bool {
        const MAX_ITER: i32 = 32;
        for ell in 0..3 {
            let mut iter = 0;
            while iter < MAX_ITER {
                let mut m = ell;
                while m <= 1 {
                    let dd = libm::fabsf(diag[m]) + libm::fabsf(diag[m + 1]);
                    if libm::fabsf(subd[m]) + dd == dd {
                        break;
                    }
                    m += 1;
                }
                if m == ell {
                    break;
                }
                let mut g = (diag[ell + 1] - diag[ell]) / (2.0 * subd[ell]);
                let mut r = libm::sqrtf(g * g + 1.0);
                if g < 0.0 {
                    g = diag[m] - diag[ell] + subd[ell] / (g - r);
                } else {
                    g = diag[m] - diag[ell] + subd[ell] / (g + r);
                }
                let mut s = 1.0_f32;
                let mut c = 1.0_f32;
                let mut p = 0.0_f32;
                let mut i = (m as i32) - 1;
                while i >= ell as i32 {
                    let iu = i as usize;
                    let f = s * subd[iu];
                    let b = c * subd[iu];
                    if libm::fabsf(f) >= libm::fabsf(g) {
                        c = g / f;
                        r = libm::sqrtf(c * c + 1.0);
                        subd[iu + 1] = f * r;
                        s = 1.0 / r;
                        c *= s;
                    } else {
                        s = f / g;
                        r = libm::sqrtf(s * s + 1.0);
                        subd[iu + 1] = g * r;
                        c = 1.0 / r;
                        s *= c;
                    }
                    g = diag[iu + 1] - p;
                    r = (diag[iu] - g) * s + 2.0 * b * c;
                    p = s * r;
                    diag[iu + 1] = g + p;
                    g = c * r - b;
                    for k in 0..3 {
                        let fk = mat[k][iu + 1];
                        mat[k][iu + 1] = s * mat[k][iu] + c * fk;
                        mat[k][iu] = c * mat[k][iu] - s * fk;
                    }
                    i -= 1;
                }
                diag[ell] -= p;
                subd[ell] = g;
                subd[m] = 0.0;
                iter += 1;
            }
            if iter == MAX_ITER {
                return false;
            }
        }
        true
    }
}

/// Exact sdbm byte hash matching `xatlas::internal::sdbmHash`.
#[inline]
pub fn sdbm_hash_bytes(bytes: &[u8]) -> u32 {
    let mut h: u32 = 5381;
    for &b in bytes {
        h = (h << 16)
            .wrapping_add(h << 6)
            .wrapping_sub(h)
            .wrapping_add(u32::from(b));
    }
    h
}

#[inline]
pub fn hash_vec3_bytes(v: Vec3) -> u32 {
    let mut buf = [0_u8; 12];
    buf[0..4].copy_from_slice(&v.x.to_ne_bytes());
    buf[4..8].copy_from_slice(&v.y.to_ne_bytes());
    buf[8..12].copy_from_slice(&v.z.to_ne_bytes());
    sdbm_hash_bytes(&buf)
}

#[inline]
pub fn hash_vec2_bytes(v: Vec2) -> u32 {
    let mut buf = [0_u8; 8];
    buf[0..4].copy_from_slice(&v.x.to_ne_bytes());
    buf[4..8].copy_from_slice(&v.y.to_ne_bytes());
    sdbm_hash_bytes(&buf)
}

/// Exact port of `xatlas::internal::HashMap` (prepending linked bucket chains).
pub struct XaHashMap<K, H> {
    size_hint: u32,
    slots: Vec<u32>,
    keys: Vec<K>,
    next: Vec<u32>,
    hasher: H,
}

impl<K: PartialEq + Copy, H: Fn(K) -> u32> XaHashMap<K, H> {
    pub fn new(size_hint: u32, hasher: H) -> Self {
        Self {
            size_hint: size_hint.max(1),
            slots: Vec::new(),
            keys: Vec::new(),
            next: Vec::new(),
            hasher,
        }
    }

    pub fn destroy(&mut self) {
        self.slots.clear();
        self.slots.shrink_to_fit();
        self.keys.clear();
        self.keys.shrink_to_fit();
        self.next.clear();
        self.next.shrink_to_fit();
    }

    fn ensure_alloc(&mut self) {
        if !self.slots.is_empty() {
            return;
        }
        let mut num_slots = next_power_of_two(self.size_hint);
        let min_num_slots = (f64::from(self.size_hint) * 1.3) as u32;
        if num_slots < min_num_slots {
            num_slots = next_power_of_two(min_num_slots);
        }
        self.slots = vec![u32::MAX; num_slots as usize];
        self.keys.reserve(self.size_hint as usize);
        self.next.reserve(self.size_hint as usize);
    }

    #[inline]
    fn compute_slot(&self, key: K) -> usize {
        ((self.hasher)(key) & ((self.slots.len() as u32) - 1)) as usize
    }

    #[inline]
    pub fn add(&mut self, key: K) -> u32 {
        self.ensure_alloc();
        let slot = self.compute_slot(key);
        let id = self.keys.len() as u32;
        self.keys.push(key);
        self.next.push(self.slots[slot]);
        self.slots[slot] = id;
        id
    }

    #[inline]
    pub fn get(&self, key: K) -> u32 {
        if self.slots.is_empty() {
            return u32::MAX;
        }
        let slot = self.compute_slot(key);
        self.find(key, self.slots[slot])
    }

    #[inline]
    pub fn get_next(&self, key: K, current: u32) -> u32 {
        self.find(key, self.next[current as usize])
    }

    #[inline]
    fn find(&self, key: K, mut current: u32) -> u32 {
        while current != u32::MAX {
            if self.keys[current as usize] == key {
                return current;
            }
            current = self.next[current as usize];
        }
        u32::MAX
    }
}

/// Exact port of `xatlas::internal::RadixSort` for `f32` keys.
#[derive(Default)]
pub struct XaRadixSort {
    ranks: Vec<u32>,
    ranks2: Vec<u32>,
    flipped: Vec<u32>,
}

impl XaRadixSort {
    pub fn sort(&mut self, input: &[f32]) {
        let n = input.len();
        self.ranks.resize(n, 0);
        self.ranks2.resize(n, 0);
        if n == 0 {
            return;
        }
        if n < 32 {
            self.ranks[0] = 0;
            for i in 1..n {
                let rank = i as u32;
                self.ranks[i] = rank;
                let mut j = i;
                while j != 0 && input[rank as usize] < input[self.ranks[j - 1] as usize] {
                    self.ranks[j] = self.ranks[j - 1];
                    j -= 1;
                }
                if i != j {
                    self.ranks[j] = rank;
                }
            }
            return;
        }

        self.flipped.resize(n, 0);
        for (i, &f) in input.iter().enumerate() {
            let bits = f.to_bits();
            let mask = (((bits as i32) >> 31) as u32) | 0x8000_0000_u32;
            self.flipped[i] = bits ^ mask;
        }

        let mut histogram = [0_u32; 256 * 4];
        for &u in &self.flipped {
            let b = u.to_le_bytes();
            histogram[usize::from(b[0])] += 1;
            histogram[256 + usize::from(b[1])] += 1;
            histogram[512 + usize::from(b[2])] += 1;
            histogram[768 + usize::from(b[3])] += 1;
        }

        let mut valid_ranks = false;
        let mut offsets = [0_usize; 256];
        for pass in 0..4_usize {
            let h = &histogram[pass * 256..(pass + 1) * 256];
            let first_byte = self.flipped[0].to_le_bytes()[pass];
            if h[usize::from(first_byte)] as usize == n {
                continue;
            }
            offsets[0] = 0;
            for i in 1..256 {
                offsets[i] = offsets[i - 1] + (h[i - 1] as usize);
            }
            if valid_ranks {
                for i in 0..n {
                    let idx = self.ranks[i];
                    let bucket = usize::from(self.flipped[idx as usize].to_le_bytes()[pass]);
                    let dst = offsets[bucket];
                    offsets[bucket] = dst + 1;
                    self.ranks2[dst] = idx;
                }
            } else {
                for i in 0..n {
                    let bucket = usize::from(self.flipped[i].to_le_bytes()[pass]);
                    let dst = offsets[bucket];
                    offsets[bucket] = dst + 1;
                    self.ranks2[dst] = i as u32;
                }
                valid_ranks = true;
            }
            core::mem::swap(&mut self.ranks, &mut self.ranks2);
        }
        if !valid_ranks {
            for i in 0..n {
                self.ranks[i] = i as u32;
            }
        }
    }

    #[inline]
    pub fn ranks(&self) -> &[u32] {
        &self.ranks
    }
}

/// Exact port of `xatlas::internal::AABB`.
#[derive(Copy, Clone, Debug)]
pub struct XaAabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl XaAabb {
    #[inline]
    pub fn from_point_radius(p: Vec3, radius: f32) -> Self {
        let r = Vec3::splat(radius);
        Self {
            min: p - r,
            max: p + r,
        }
    }

    #[inline]
    pub fn from_point(p: Vec3) -> Self {
        Self { min: p, max: p }
    }

    #[inline]
    pub fn expand_to_include(&mut self, other: Self) {
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }

    #[inline]
    pub fn expand_point(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    #[inline]
    pub fn centroid(self) -> Vec3 {
        (self.min + self.max) * 0.5_f32
    }

    #[inline]
    pub fn max_dimension(self) -> usize {
        let e = self.max - self.min;
        if e.x > e.y && e.x > e.z {
            0
        } else if e.y > e.z {
            1
        } else {
            2
        }
    }

    #[inline]
    pub fn intersect(self, other: Self) -> bool {
        self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
            && self.min.z <= other.max.z
            && self.max.z >= other.min.z
    }
}

#[derive(Copy, Clone)]
struct BvhNode {
    aabb: XaAabb,
    start: u32,
    n_prims: u32,
    right_offset: u32,
}

/// Exact port of `xatlas::internal::BVH` (Fast-BVH).
pub struct XaBvh<'a> {
    object_aabbs: &'a [XaAabb],
    object_ids: Vec<u32>,
    nodes: Vec<BvhNode>,
}

impl<'a> XaBvh<'a> {
    pub fn new(object_aabbs: &'a [XaAabb], leaf_size: u32) -> Self {
        const K_ROOT: u32 = 0xFFFF_FFFC;
        const K_UNTOUCHED: u32 = 0xFFFF_FFFF;
        const K_TOUCHED_TWICE: u32 = 0xFFFF_FFFD;

        if object_aabbs.is_empty() {
            return Self {
                object_aabbs,
                object_ids: Vec::new(),
                nodes: Vec::new(),
            };
        }
        let mut object_ids: Vec<u32> = (0..(object_aabbs.len() as u32)).collect();
        let mut nodes = Vec::with_capacity(object_aabbs.len() * 2);

        let mut todo: Vec<(u32, u32, u32)> = Vec::with_capacity(128);
        todo.push((K_ROOT, 0, object_aabbs.len() as u32));

        while let Some((parent, start, end)) = todo.pop() {
            let n_prims = end - start;
            let n_nodes = (nodes.len() as u32) + 1;
            let mut bb = object_aabbs[object_ids[start as usize] as usize];
            let mut bc = XaAabb::from_point(bb.centroid());
            for p in (start + 1)..end {
                let ab = object_aabbs[object_ids[p as usize] as usize];
                bb.expand_to_include(ab);
                bc.expand_point(ab.centroid());
            }
            let right_offset = if n_prims <= leaf_size { 0 } else { K_UNTOUCHED };
            nodes.push(BvhNode {
                aabb: bb,
                start,
                n_prims,
                right_offset,
            });
            if parent != K_ROOT {
                nodes[parent as usize].right_offset =
                    nodes[parent as usize].right_offset.wrapping_sub(1);
                if nodes[parent as usize].right_offset == K_TOUCHED_TWICE {
                    nodes[parent as usize].right_offset = (n_nodes - 1) - parent;
                }
            }
            if right_offset == 0 {
                continue;
            }
            let split_dim = bc.max_dimension();
            let split_coord = f32::midpoint(bc.min[split_dim], bc.max[split_dim]);
            let mut mid = start;
            for i in start..end {
                let c = object_aabbs[object_ids[i as usize] as usize].centroid();
                if c[split_dim] < split_coord {
                    object_ids.swap(i as usize, mid as usize);
                    mid += 1;
                }
            }
            if mid == start || mid == end {
                mid = start + (end - start) / 2;
            }
            todo.push((n_nodes - 1, mid, end));
            todo.push((n_nodes - 1, start, mid));
        }

        Self {
            object_aabbs,
            object_ids,
            nodes,
        }
    }

    pub fn query(&self, query_aabb: XaAabb, result: &mut Vec<u32>) {
        result.clear();
        if self.nodes.is_empty() {
            return;
        }
        let mut todo: Vec<usize> = Vec::with_capacity(64);
        todo.push(0);
        while let Some(ni) = todo.pop() {
            let node = self.nodes[ni];
            if node.right_offset == 0 {
                for o in 0..node.n_prims {
                    let oid = self.object_ids[(node.start + o) as usize];
                    if query_aabb.intersect(self.object_aabbs[oid as usize]) {
                        result.push(oid);
                    }
                }
            } else {
                let left = ni + 1;
                let right = ni + (node.right_offset as usize);
                if query_aabb.intersect(self.nodes[left].aabb) {
                    todo.push(left);
                }
                if query_aabb.intersect(self.nodes[right].aabb) {
                    todo.push(right);
                }
            }
        }
    }
}

#[derive(Copy, Clone)]
struct Extents2 {
    min: Vec2,
    max: Vec2,
}

impl Extents2 {
    #[inline]
    fn from_pair(p1: Vec2, p2: Vec2) -> Self {
        Self {
            min: p1.min(p2),
            max: p1.max(p2),
        }
    }

    #[inline]
    fn empty() -> Self {
        Self {
            min: Vec2::splat(f32::MAX),
            max: Vec2::splat(-f32::MAX),
        }
    }

    #[inline]
    fn add(&mut self, p: Vec2) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    #[inline]
    fn intersect(e1: Self, e2: Self) -> bool {
        e1.min.x <= e2.max.x && e1.max.x >= e2.min.x && e1.min.y <= e2.max.y && e1.max.y >= e2.min.y
    }
}

/// Exact port of `xatlas::internal::UniformGrid2`.
#[derive(Default)]
pub struct XaUniformGrid2 {
    edges: Vec<u32>,
    cell_size: f32,
    grid_origin: Vec2,
    grid_width: u32,
    grid_height: u32,
    cell_data_offsets: Vec<u32>,
    cell_data: Vec<u32>,
    potential_edges: Vec<u32>,
    traversed_cell_offsets: Vec<u32>,
}

impl XaUniformGrid2 {
    pub fn reset(&mut self, reserve_edge_count: usize) {
        self.edges.clear();
        if reserve_edge_count > self.edges.capacity() {
            self.edges.reserve(reserve_edge_count - self.edges.len());
        }
        self.cell_data_offsets.clear();
    }

    #[inline]
    pub fn append(&mut self, edge: u32) {
        self.edges.push(edge);
    }

    #[inline]
    fn vertex_at(indices: Option<&[u32]>, index: u32) -> u32 {
        match indices {
            Some(idx) => idx[index as usize],
            None => index,
        }
    }

    #[inline]
    fn edge_pos0(positions: &[Vec2], indices: Option<&[u32]>, edge: u32) -> Vec2 {
        positions[Self::vertex_at(indices, mesh_edge_index0(edge)) as usize]
    }

    #[inline]
    fn edge_pos1(positions: &[Vec2], indices: Option<&[u32]>, edge: u32) -> Vec2 {
        positions[Self::vertex_at(indices, mesh_edge_index1(edge)) as usize]
    }

    pub fn intersect_segment(
        &mut self,
        positions: &[Vec2],
        indices: Option<&[u32]>,
        v1: Vec2,
        v2: Vec2,
        epsilon: f32,
    ) -> bool {
        let edge_count = self.edges.len();
        let mut brute_force = edge_count <= 20;
        if !brute_force && self.cell_data_offsets.is_empty() {
            brute_force = !self.create_grid(positions, indices);
        }
        if brute_force {
            for &edge in &self.edges {
                if lines_intersect(
                    v1,
                    v2,
                    Self::edge_pos0(positions, indices, edge),
                    Self::edge_pos1(positions, indices, edge),
                    epsilon,
                ) {
                    return true;
                }
            }
        } else {
            self.compute_potential_edges(v1, v2);
            let mut prev_edge = u32::MAX;
            for &edge in &self.potential_edges {
                if edge == prev_edge {
                    continue;
                }
                if lines_intersect(
                    v1,
                    v2,
                    Self::edge_pos0(positions, indices, edge),
                    Self::edge_pos1(positions, indices, edge),
                    epsilon,
                ) {
                    return true;
                }
                prev_edge = edge;
            }
        }
        false
    }

    pub fn intersect_edges(
        &mut self,
        positions: &[Vec2],
        indices: Option<&[u32]>,
        epsilon: f32,
        edges: &[u32],
        ignore_edges: &[u32],
    ) -> bool {
        let mut brute_force = self.edges.len() <= 20;
        if !brute_force && self.cell_data_offsets.is_empty() {
            brute_force = !self.create_grid(positions, indices);
        }
        let self_test = edges.is_empty();
        let edges1_count = if self_test {
            self.edges.len()
        } else {
            edges.len()
        };
        for i in 0..edges1_count {
            let edge1 = if self_test { self.edges[i] } else { edges[i] };
            let e1v0 = Self::vertex_at(indices, mesh_edge_index0(edge1));
            let e1v1 = Self::vertex_at(indices, mesh_edge_index1(edge1));
            let e1p0 = positions[e1v0 as usize];
            let e1p1 = positions[e1v1 as usize];
            let e1_ext = Extents2::from_pair(e1p0, e1p1);
            let mut j = 0_usize;
            if brute_force {
                if self_test {
                    j = i + 1;
                    if j == edges1_count {
                        break;
                    }
                }
            } else {
                self.compute_potential_edges(e1p0, e1p1);
            }
            let edges2_len = if brute_force {
                self.edges.len()
            } else {
                self.potential_edges.len()
            };
            let mut prev_edge = u32::MAX;
            while j < edges2_len {
                let edge2 = if brute_force {
                    self.edges[j]
                } else {
                    self.potential_edges[j]
                };
                j += 1;
                if edge1 == edge2 || edge2 == prev_edge {
                    continue;
                }
                prev_edge = edge2;
                if ignore_edges.contains(&edge2) {
                    continue;
                }
                let e2v0 = Self::vertex_at(indices, mesh_edge_index0(edge2));
                let e2v1 = Self::vertex_at(indices, mesh_edge_index1(edge2));
                if e1v0 == e2v0 || e1v0 == e2v1 || e1v1 == e2v0 || e1v1 == e2v1 {
                    continue;
                }
                let e2p0 = positions[e2v0 as usize];
                let e2p1 = positions[e2v1 as usize];
                if !Extents2::intersect(e1_ext, Extents2::from_pair(e2p0, e2p1)) {
                    continue;
                }
                if lines_intersect(e1p0, e1p1, e2p0, e2p1, epsilon) {
                    return true;
                }
            }
        }
        false
    }

    fn create_grid(&mut self, positions: &[Vec2], indices: Option<&[u32]>) -> bool {
        let edge_count = self.edges.len() as u32;
        let mut ext = Extents2::empty();
        for &edge in &self.edges {
            ext.add(Self::edge_pos0(positions, indices, edge));
            ext.add(Self::edge_pos1(positions, indices, edge));
        }
        self.grid_origin = ext.min;
        let extents_size = ext.max - ext.min;
        let clamped_cnt = edge_count.clamp(32, 512) as f32;
        self.cell_size = extents_size.x.max(extents_size.y) / clamped_cnt;
        if !self.cell_size.is_finite() || self.cell_size <= 0.0_f32 {
            return false;
        }
        let gw = libm::ceilf(extents_size.x / self.cell_size);
        let gh = libm::ceilf(extents_size.y / self.cell_size);
        if !gw.is_finite()
            || !gh.is_finite()
            || gw <= 1.0
            || gh <= 1.0
            || gw > 4096.0
            || gh > 4096.0
        {
            return false;
        }
        self.grid_width = gw as u32;
        self.grid_height = gh as u32;
        let total_cells = (self.grid_width as usize) * (self.grid_height as usize);
        self.cell_data_offsets.clear();
        self.cell_data_offsets.resize(total_cells, u32::MAX);
        self.cell_data.clear();
        self.cell_data.reserve(self.edges.len() * 2);

        for ei in 0..self.edges.len() {
            let edge = self.edges[ei];
            let p0 = Self::edge_pos0(positions, indices, edge);
            let p1 = Self::edge_pos1(positions, indices, edge);
            self.traverse(p0, p1);
            for ti in 0..self.traversed_cell_offsets.len() {
                let cell = self.traversed_cell_offsets[ti] as usize;
                let mut offset = self.cell_data_offsets[cell];
                let new_off = self.cell_data.len() as u32;
                if offset == u32::MAX {
                    self.cell_data_offsets[cell] = new_off;
                } else {
                    loop {
                        let next_off = self.cell_data[(offset + 1) as usize];
                        if next_off == u32::MAX {
                            self.cell_data[(offset + 1) as usize] = new_off;
                            break;
                        }
                        offset = next_off;
                    }
                }
                self.cell_data.push(edge);
                self.cell_data.push(u32::MAX);
            }
        }
        true
    }

    fn compute_potential_edges(&mut self, p1: Vec2, p2: Vec2) {
        self.potential_edges.clear();
        self.traverse(p1, p2);
        for ti in 0..self.traversed_cell_offsets.len() {
            let cell = self.traversed_cell_offsets[ti] as usize;
            let mut offset = self.cell_data_offsets[cell];
            while offset != u32::MAX {
                let edge2 = self.cell_data[offset as usize];
                self.potential_edges.push(edge2);
                offset = self.cell_data[(offset + 1) as usize];
            }
        }
        if self.potential_edges.is_empty() {
            return;
        }
        // Exact insertion sort
        for i in 1..self.potential_edges.len() {
            let x = self.potential_edges[i];
            let mut j = i;
            while j > 0 && x < self.potential_edges[j - 1] {
                self.potential_edges[j] = self.potential_edges[j - 1];
                j -= 1;
            }
            self.potential_edges[j] = x;
        }
    }

    fn traverse(&mut self, p1: Vec2, p2: Vec2) {
        let dir = p2 - p1;
        let normal = normalize_safe_vec2(dir, Vec2::ZERO);
        let step_x: i32 = if dir.x >= 0.0 { 1 } else { -1 };
        let step_y: i32 = if dir.y >= 0.0 { 1 } else { -1 };
        let first_cell = [self.cell_x(p1.x), self.cell_y(p1.y)];
        let last_cell = [self.cell_x(p2.x), self.cell_y(p2.y)];

        let dist_x = if step_x == 1 {
            ((first_cell[0] + 1) as f32) * self.cell_size - (p1.x - self.grid_origin.x)
        } else {
            (p1.x - self.grid_origin.x) - (first_cell[0] as f32) * self.cell_size
        };
        let dist_y = if step_y == 1 {
            ((first_cell[1] + 1) as f32) * self.cell_size - (p1.y - self.grid_origin.y)
        } else {
            (p1.y - self.grid_origin.y) - (first_cell[1] as f32) * self.cell_size
        };

        let (mut t_max_x, t_delta_x) = if normal.x > K_EPSILON || normal.x < -K_EPSILON {
            (
                (dist_x * (step_x as f32)) / normal.x,
                (self.cell_size * (step_x as f32)) / normal.x,
            )
        } else {
            (f32::MAX, f32::MAX)
        };
        let (mut t_max_y, t_delta_y) = if normal.y > K_EPSILON || normal.y < -K_EPSILON {
            (
                (dist_y * (step_y as f32)) / normal.y,
                (self.cell_size * (step_y as f32)) / normal.y,
            )
        } else {
            (f32::MAX, f32::MAX)
        };

        self.traversed_cell_offsets.clear();
        self.traversed_cell_offsets
            .push(first_cell[0] + first_cell[1] * self.grid_width);
        let mut cur = [first_cell[0], first_cell[1]];
        while !(cur[0] == last_cell[0] && cur[1] == last_cell[1]) {
            if t_max_x < t_max_y {
                t_max_x += t_delta_x;
                cur[0] = cur[0].wrapping_add(step_x as u32);
            } else {
                t_max_y += t_delta_y;
                cur[1] = cur[1].wrapping_add(step_y as u32);
            }
            if cur[0] >= self.grid_width || cur[1] >= self.grid_height {
                break;
            }
            if step_x == -1 && cur[0] < last_cell[0] {
                break;
            }
            if step_x == 1 && cur[0] > last_cell[0] {
                break;
            }
            if step_y == -1 && cur[1] < last_cell[1] {
                break;
            }
            if step_y == 1 && cur[1] > last_cell[1] {
                break;
            }
            self.traversed_cell_offsets
                .push(cur[0] + cur[1] * self.grid_width);
        }
    }

    #[inline]
    fn cell_x(&self, x: f32) -> u32 {
        let v = ((x - self.grid_origin.x) / self.cell_size).max(0.0_f32);
        (v as u32).min(self.grid_width - 1)
    }

    #[inline]
    fn cell_y(&self, y: f32) -> u32 {
        let v = ((y - self.grid_origin.y) / self.cell_size).max(0.0_f32);
        (v as u32).min(self.grid_height - 1)
    }
}

/// Exact port of `xatlas::internal::BoundingBox2D` (Graham scan + minimum-area hull edge OBB).
#[derive(Default)]
pub struct XaBoundingBox2D {
    pub major_axis: Vec2,
    pub minor_axis: Vec2,
    pub min_corner: Vec2,
    pub max_corner: Vec2,
    boundary_vertices: Vec<Vec2>,
    coords: Vec<f32>,
    top: Vec<Vec2>,
    bottom: Vec<Vec2>,
    hull: Vec<Vec2>,
    radix: XaRadixSort,
}

impl XaBoundingBox2D {
    pub fn clear(&mut self) {
        self.boundary_vertices.clear();
    }

    #[inline]
    pub fn append_boundary_vertex(&mut self, v: Vec2) {
        self.boundary_vertices.push(v);
    }

    pub fn compute(&mut self, vertices_opt: Option<&[Vec2]>) {
        if self.boundary_vertices.is_empty() {
            self.major_axis = Vec2::X;
            self.minor_axis = Vec2::Y;
            self.min_corner = Vec2::ZERO;
            self.max_corner = Vec2::ZERO;
            return;
        }
        self.convex_hull(0.00001_f32);
        let vertices: &[Vec2] = match vertices_opt {
            Some(v) if !v.is_empty() => v,
            _ => &self.boundary_vertices,
        };
        let mut best_area = f32::MAX;
        let mut best_min = Vec2::ZERO;
        let mut best_max = Vec2::ZERO;
        let mut best_axis = Vec2::X;
        let hull_count = self.hull.len();
        if hull_count >= 2 {
            let mut j = hull_count - 1;
            for i in 0..hull_count {
                let hi = self.hull[i];
                let hj = self.hull[j];
                j = i;
                if equal_vec2(hi, hj, K_EPSILON) {
                    continue;
                }
                let axis = normalize_vec2(hi - hj);
                let ortho = Vec2::new(-axis.y, axis.x);
                let mut box_min = Vec2::splat(f32::MAX);
                let mut box_max = Vec2::splat(-f32::MAX);
                for &pt in vertices {
                    let x = axis.dot(pt);
                    let y = ortho.dot(pt);
                    box_min.x = box_min.x.min(x);
                    box_max.x = box_max.x.max(x);
                    box_min.y = box_min.y.min(y);
                    box_max.y = box_max.y.max(y);
                }
                let area = (box_max.x - box_min.x) * (box_max.y - box_min.y);
                if area < best_area {
                    best_area = area;
                    best_min = box_min;
                    best_max = box_max;
                    best_axis = axis;
                }
            }
        }
        if best_area == f32::MAX {
            let mut box_min = Vec2::splat(f32::MAX);
            let mut box_max = Vec2::splat(-f32::MAX);
            for &pt in vertices {
                box_min = box_min.min(pt);
                box_max = box_max.max(pt);
            }
            best_axis = Vec2::X;
            best_min = box_min;
            best_max = box_max;
        }
        self.major_axis = best_axis;
        self.minor_axis = Vec2::new(-best_axis.y, best_axis.x);
        self.min_corner = best_min;
        self.max_corner = best_max;
    }

    fn convex_hull(&mut self, epsilon: f32) {
        let n = self.boundary_vertices.len();
        self.hull.clear();
        if n < 2 {
            self.hull.extend_from_slice(&self.boundary_vertices);
            return;
        }
        self.coords.resize(n, 0.0);
        for i in 0..n {
            self.coords[i] = self.boundary_vertices[i].x;
        }
        self.radix.sort(&self.coords);
        let ranks = self.radix.ranks();
        self.top.clear();
        self.bottom.clear();
        self.top.reserve(n);
        self.bottom.reserve(n);
        let p_first = self.boundary_vertices[ranks[0] as usize];
        let q_last = self.boundary_vertices[ranks[n - 1] as usize];
        let topy = p_first.y.max(q_last.y);
        let boty = p_first.y.min(q_last.y);
        for i in 0..n {
            let p = self.boundary_vertices[ranks[i] as usize];
            if p.y >= boty {
                self.top.push(p);
            }
        }
        for i in 0..n {
            let p = self.boundary_vertices[ranks[n - 1 - i] as usize];
            if p.y <= topy {
                self.bottom.push(p);
            }
        }
        if self.top.len() < 2 || self.bottom.len() < 2 {
            self.hull.extend_from_slice(&self.boundary_vertices);
            return;
        }
        self.hull.push(self.top[0]);
        self.hull.push(self.top[1]);
        let mut i = 2_usize;
        while i < self.top.len() {
            let a = self.hull[self.hull.len() - 2];
            let b = self.hull[self.hull.len() - 1];
            let c = self.top[i];
            let area = triangle_area_2d(a, b, c);
            if area >= -epsilon {
                self.hull.pop();
            }
            if area < -epsilon || self.hull.len() == 1 {
                self.hull.push(c);
                i += 1;
            }
        }
        let top_count = self.hull.len();
        self.hull.push(self.bottom[1]);
        let mut i = 2_usize;
        while i < self.bottom.len() {
            let a = self.hull[self.hull.len() - 2];
            let b = self.hull[self.hull.len() - 1];
            let c = self.bottom[i];
            let area = triangle_area_2d(a, b, c);
            if area >= -epsilon {
                self.hull.pop();
            }
            if area < -epsilon || self.hull.len() == top_count {
                self.hull.push(c);
                i += 1;
            }
        }
        if !self.hull.is_empty() {
            self.hull.pop();
        }
    }
}

/// Exact port of `xatlas::internal::opennl` least-squares Jacobi-PCG solver (`f64`).
pub struct XaOpenNl {
    nb_variables: usize,
    max_iterations: u32,
    threshold: f64,
    var_value: Vec<f64>,
    var_locked: Vec<bool>,
    var_index: Vec<u32>,
    n: usize,
    rows: Vec<Vec<(u32, f64)>>,
    diag: Vec<f64>,
    x: Vec<f64>,
    b: Vec<f64>,
    af: Vec<(u32, f64)>,
    al: Vec<(u32, f64)>,
}

impl XaOpenNl {
    pub fn new(nb_variables: usize, max_iterations: u32) -> Self {
        Self {
            nb_variables,
            max_iterations,
            threshold: 1.0e-6_f64,
            var_value: vec![0.0_f64; nb_variables],
            var_locked: vec![false; nb_variables],
            var_index: vec![0_u32; nb_variables],
            n: 0,
            rows: Vec::new(),
            diag: Vec::new(),
            x: Vec::new(),
            b: Vec::new(),
            af: Vec::with_capacity(8),
            al: Vec::with_capacity(8),
        }
    }

    #[inline]
    pub fn set_variable(&mut self, index: usize, value: f64) {
        self.var_value[index] = value;
    }

    #[inline]
    pub fn get_variable(&self, index: usize) -> f64 {
        self.var_value[index]
    }

    #[inline]
    pub fn lock_variable(&mut self, index: usize) {
        self.var_locked[index] = true;
    }

    pub fn begin_matrix(&mut self) {
        let mut n = 0_usize;
        for i in 0..self.nb_variables {
            if self.var_locked[i] {
                self.var_index[i] = u32::MAX;
            } else {
                self.var_index[i] = n as u32;
                n += 1;
            }
        }
        self.n = n;
        self.rows = vec![Vec::new(); n];
        self.diag = vec![0.0_f64; n];
        self.x = vec![0.0_f64; n];
        self.b = vec![0.0_f64; n];
        for i in 0..self.nb_variables {
            if !self.var_locked[i] {
                self.x[self.var_index[i] as usize] = self.var_value[i];
            }
        }
    }

    #[inline]
    pub fn begin_row(&mut self) {
        self.af.clear();
        self.al.clear();
    }

    #[inline]
    pub fn coefficient(&mut self, index: usize, value: f64) {
        if self.var_locked[index] {
            self.al.push((index as u32, value));
        } else {
            self.af.push((self.var_index[index], value));
        }
    }

    pub fn end_row(&mut self) {
        let nf = self.af.len();
        for i in 0..nf {
            let (ri, vi) = self.af[i];
            let r_row = &mut self.rows[ri as usize];
            for j in 0..nf {
                let (cj, vj) = self.af[j];
                let prod = vi * vj;
                if ri == cj {
                    self.diag[ri as usize] += prod;
                }
                let mut found = false;
                for entry in r_row.iter_mut() {
                    if entry.0 == cj {
                        entry.1 += prod;
                        found = true;
                        break;
                    }
                }
                if !found {
                    r_row.push((cj, prod));
                }
            }
        }
        let mut s = 0.0_f64;
        for &(j, v) in &self.al {
            s += v * self.var_value[j as usize];
        }
        for &(ci, vi) in &self.af {
            self.b[ci as usize] -= vi * s;
        }
    }

    pub fn solve(&mut self) -> bool {
        let n = self.n;
        if n == 0 {
            return true;
        }
        let mut diag_inv = vec![0.0_f64; n];
        for i in 0..n {
            diag_inv[i] = if self.diag[i] == 0.0 {
                1.0
            } else {
                1.0 / self.diag[i]
            };
        }
        // Compress to sorted CRS matching `nlCRSMatrixNewFromSparseMatrix`.
        let mut nnz = 0_usize;
        for row in &mut self.rows {
            row.sort_unstable_by_key(|&(c, _)| c);
            nnz += row.len();
        }
        let mut rowptr = Vec::with_capacity(n + 1);
        let mut colind = Vec::with_capacity(nnz);
        let mut val = Vec::with_capacity(nnz);
        rowptr.push(0_usize);
        for row in &self.rows {
            for &(c, v) in row {
                colind.push(c as usize);
                val.push(v);
            }
            rowptr.push(val.len());
        }

        let mult = |vec_in: &[f64], vec_out: &mut [f64]| {
            for i in 0..n {
                let mut sum = 0.0_f64;
                let s = rowptr[i];
                let e = rowptr[i + 1];
                for jj in s..e {
                    sum += val[jj] * vec_in[colind[jj]];
                }
                vec_out[i] = sum;
            }
        };
        let ddot = |a: &[f64], b: &[f64]| -> f64 {
            let mut sum = 0.0_f64;
            for i in 0..n {
                sum += a[i] * b[i];
            }
            sum
        };

        let mut r = vec![0.0_f64; n];
        let mut d = vec![0.0_f64; n];
        let mut h = vec![0.0_f64; n];
        let b_square = ddot(&self.b, &self.b);
        let err = self.threshold * self.threshold * b_square;

        mult(&self.x, &mut r);
        for i in 0..n {
            r[i] += -self.b[i];
            d[i] = r[i] * diag_inv[i];
            h[i] = d[i];
        }
        let mut rh = ddot(&r, &h);
        let mut curr_err = ddot(&r, &r);
        let mut its = 0_u32;

        while curr_err > err && its < self.max_iterations {
            mult(&d, &mut h); // h doubles as Ad
            let d_ad = ddot(&d, &h);
            if d_ad == 0.0 || !d_ad.is_finite() {
                break;
            }
            let alpha = rh / d_ad;
            if !alpha.is_finite() {
                break;
            }
            for i in 0..n {
                self.x[i] += (-alpha) * d[i];
                r[i] += (-alpha) * h[i];
            }
            for i in 0..n {
                h[i] = r[i] * diag_inv[i];
            }
            let beta_inv = 1.0 / rh;
            rh = ddot(&r, &h);
            let beta = beta_inv * rh;
            if !beta.is_finite() {
                break;
            }
            for i in 0..n {
                d[i] = d[i] * beta + h[i];
            }
            its += 1;
            curr_err = ddot(&r, &r);
        }

        for i in 0..self.nb_variables {
            if !self.var_locked[i] {
                self.var_value[i] = self.x[self.var_index[i] as usize];
            }
        }
        true
    }
}

/// Exact port of `xatlas::internal::raster` (8x8 block conservative AA triangle rasterizer).
struct ClippedTriangle {
    buf_a: [Vec2; 8],
    buf_b: [Vec2; 8],
    num_vertices: usize,
    active: usize,
    area: f32,
}

impl ClippedTriangle {
    #[inline]
    fn new(a: Vec2, b: Vec2, c: Vec2) -> Self {
        let mut buf_a = [Vec2::ZERO; 8];
        buf_a[0] = a;
        buf_a[1] = b;
        buf_a[2] = c;
        Self {
            buf_a,
            buf_b: [Vec2::ZERO; 8],
            num_vertices: 3,
            active: 0,
            area: 0.0,
        }
    }

    fn clip_horizontal_plane(&mut self, offset: f32, clip_dir: f32) {
        let n = self.num_vertices;
        if n == 0 {
            return;
        }
        let (src, dst) = if self.active == 0 {
            (&mut self.buf_a, &mut self.buf_b)
        } else {
            (&mut self.buf_b, &mut self.buf_a)
        };
        self.active ^= 1;
        src[n] = src[0];
        let mut dy1 = offset - src[0].y;
        let mut dy1_in = i32::from(clip_dir * dy1 >= 0.0);
        let mut p = 0_usize;
        for k in 0..n {
            let dy2 = offset - src[k + 1].y;
            let dy2_in = i32::from(clip_dir * dy2 >= 0.0);
            if dy1_in != 0 {
                dst[p] = src[k];
                p += 1;
            }
            if dy1_in + dy2_in == 1 {
                let dx = src[k + 1].x - src[k].x;
                let dy = src[k + 1].y - src[k].y;
                dst[p] = Vec2::new(src[k].x + dy1 * (dx / dy), offset);
                p += 1;
            }
            dy1 = dy2;
            dy1_in = dy2_in;
        }
        self.num_vertices = p;
    }

    fn clip_vertical_plane(&mut self, offset: f32, clip_dir: f32) {
        let n = self.num_vertices;
        if n == 0 {
            return;
        }
        let (src, dst) = if self.active == 0 {
            (&mut self.buf_a, &mut self.buf_b)
        } else {
            (&mut self.buf_b, &mut self.buf_a)
        };
        self.active ^= 1;
        src[n] = src[0];
        let mut dx1 = offset - src[0].x;
        let mut dx1_in = i32::from(clip_dir * dx1 >= 0.0);
        let mut p = 0_usize;
        for k in 0..n {
            let dx2 = offset - src[k + 1].x;
            let dx2_in = i32::from(clip_dir * dx2 >= 0.0);
            if dx1_in != 0 {
                dst[p] = src[k];
                p += 1;
            }
            if dx1_in + dx2_in == 1 {
                let dx = src[k + 1].x - src[k].x;
                let dy = src[k + 1].y - src[k].y;
                dst[p] = Vec2::new(offset, src[k].y + dx1 * (dy / dx));
                p += 1;
            }
            dx1 = dx2;
            dx1_in = dx2_in;
        }
        self.num_vertices = p;
    }

    fn compute_area(&mut self) {
        let n = self.num_vertices;
        if n == 0 {
            self.area = 0.0;
            return;
        }
        let v = if self.active == 0 {
            &mut self.buf_a
        } else {
            &mut self.buf_b
        };
        v[n] = v[0];
        let mut area = 0.0_f32;
        for k in 0..n {
            area += v[k].x * v[k + 1].y - v[k + 1].x * v[k].y;
        }
        self.area = 0.5_f32 * libm::fabsf(area);
    }

    fn clip_aabox(&mut self, x0: f32, y0: f32, x1: f32, y1: f32) {
        self.clip_vertical_plane(x0, -1.0);
        self.clip_horizontal_plane(y0, -1.0);
        self.clip_vertical_plane(x1, 1.0);
        self.clip_horizontal_plane(y1, 1.0);
        self.compute_area();
    }
}

/// Exact port of `xatlas::internal::raster::drawTriangle`.
pub fn raster_draw_triangle<F: FnMut(i32, i32)>(extents: Vec2, v: [Vec2; 3], mut cb: F) {
    let mut v1 = v[0];
    let mut v2 = v[2];
    let v3 = v[1];
    // flipBackface
    if (v3.x - v1.x) * (v2.y - v1.y) - (v3.y - v1.y) * (v2.x - v1.x) < 0.0 {
        core::mem::swap(&mut v1, &mut v2);
    }
    let e0 = v3 - v1;
    let e1 = v2 - v1;
    let area = e0.y * e1.x - e1.y * e0.x;
    if area == 0.0_f32 || !area.is_finite() {
        return;
    }
    let unit_inward = |a: Vec2, b: Vec2| -> Vec2 {
        let d = a - b;
        let n = Vec2::new(-d.y, d.x);
        let l = libm::sqrtf(n.dot(n));
        if l > 0.0 {
            n * (1.0_f32 / l)
        } else {
            Vec2::ZERO
        }
    };
    let n1 = unit_inward(v1, v2);
    let n2 = unit_inward(v2, v3);
    let n3 = unit_inward(v3, v1);

    let px_inside = 1.0_f32 / libm::sqrtf(2.0_f32);
    let px_outside = -px_inside;
    let bk_size = 8.0_f32;
    let bk_inside = libm::sqrtf(bk_size * bk_size / 2.0_f32);
    let bk_outside = -bk_inside;

    let minx = libm::floorf(v1.x.min(v2.x.min(v3.x)).max(0.0_f32)) + 0.5_f32;
    let miny = libm::floorf(v1.y.min(v2.y.min(v3.y)).max(0.0_f32)) + 0.5_f32;
    let maxx = libm::ceilf(v1.x.max(v2.x.max(v3.x)).min(extents.x - 1.0_f32)) + 0.5_f32;
    let maxy = libm::ceilf(v1.y.max(v2.y.max(v3.y)).min(extents.y - 1.0_f32)) + 0.5_f32;

    let c1 = n1.x * (-v1.x) + n1.y * (-v1.y);
    let c2 = n2.x * (-v2.x) + n2.y * (-v2.y);
    let c3 = n3.x * (-v3.x) + n3.y * (-v3.y);

    let mut y0 = miny;
    while y0 <= maxy {
        let mut x0 = minx;
        while x0 <= maxx {
            let xc = x0 + (bk_size - 1.0) / 2.0;
            let yc = y0 + (bk_size - 1.0) / 2.0;
            let a_c = c1 + n1.x * xc + n1.y * yc;
            let b_c = c2 + n2.x * xc + n2.y * yc;
            let c_c = c3 + n3.x * xc + n3.y * yc;
            if a_c <= bk_outside || b_c <= bk_outside || c_c <= bk_outside {
                x0 += bk_size;
                continue;
            }
            if a_c >= bk_inside && b_c >= bk_inside && c_c >= bk_inside {
                let mut y = y0;
                while y < y0 + bk_size {
                    let mut x = x0;
                    while x < x0 + bk_size {
                        cb(x as i32, y as i32);
                        x += 1.0;
                    }
                    y += 1.0;
                }
            } else {
                let mut cy1 = c1 + n1.x * x0 + n1.y * y0;
                let mut cy2 = c2 + n2.x * x0 + n2.y * y0;
                let mut cy3 = c3 + n3.x * x0 + n3.y * y0;
                let mut y = y0;
                while y < y0 + bk_size {
                    let mut cx1 = cy1;
                    let mut cx2 = cy2;
                    let mut cx3 = cy3;
                    let mut x = x0;
                    while x < x0 + bk_size {
                        if cx1 >= px_inside && cx2 >= px_inside && cx3 >= px_inside {
                            cb(x as i32, y as i32);
                        } else if cx1 >= px_outside && cx2 >= px_outside && cx3 >= px_outside {
                            let mut ct = ClippedTriangle::new(
                                v1 - Vec2::new(x, y),
                                v2 - Vec2::new(x, y),
                                v3 - Vec2::new(x, y),
                            );
                            ct.clip_aabox(-0.5, -0.5, 0.5, 0.5);
                            if ct.area > 0.0_f32 {
                                cb(x as i32, y as i32);
                            }
                        }
                        cx1 += n1.x;
                        cx2 += n2.x;
                        cx3 += n3.x;
                        x += 1.0;
                    }
                    cy1 += n1.y;
                    cy2 += n2.y;
                    cy3 += n3.y;
                    y += 1.0;
                }
            }
            x0 += bk_size;
        }
        y0 += bk_size;
    }
}
