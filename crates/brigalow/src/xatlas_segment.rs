//! Exact safe `#![no_std]` + `alloc` port of `xatlas::internal::segment`
//! (`CostQueue`, `AtlasData`, `OriginalUvCharts`, `PlanarCharts`, `ClusteredCharts`, `Atlas`,
//! and `ComputeUvMeshChartsTask`, `xatlas_st.cpp:4940–6335`).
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

use crate::types::ChartOptions;
use crate::xatlas_math::{
    equal_f32, equal_vec2, equal_vec3, is_zero, length_vec3, mesh_edge_face, mesh_edge_index0,
    mesh_edge_index1, normalize_vec3, square, XaBasis, XaFit, XaUniformGrid2, K_AREA_EPSILON,
    K_EPSILON, K_NORMAL_EPSILON,
};
use crate::xatlas_mesh::{XaMesh, MESH_FLAG_HAS_NORMALS};

const MERGE_CHARTS_MIN_NORMAL_DEVIATION: f32 = 0.5_f32;

/// Sanitizes non-finite or negative `ChartOptions` weights while preserving all valid values verbatim.
#[inline]
pub fn sanitize_chart_options(opt: &ChartOptions) -> ChartOptions {
    let d = ChartOptions::default();
    let finite_nonneg = |v: f32, fallback: f32| -> f32 {
        if v.is_finite() && v >= 0.0_f32 {
            v
        } else {
            fallback
        }
    };
    ChartOptions {
        param_func: opt.param_func,
        max_chart_area: finite_nonneg(opt.max_chart_area, d.max_chart_area),
        max_boundary_length: finite_nonneg(opt.max_boundary_length, d.max_boundary_length),
        normal_deviation_weight: finite_nonneg(
            opt.normal_deviation_weight,
            d.normal_deviation_weight,
        ),
        roundness_weight: finite_nonneg(opt.roundness_weight, d.roundness_weight),
        straightness_weight: finite_nonneg(opt.straightness_weight, d.straightness_weight),
        normal_seam_weight: finite_nonneg(opt.normal_seam_weight, d.normal_seam_weight),
        texture_seam_weight: finite_nonneg(opt.texture_seam_weight, d.texture_seam_weight),
        max_cost: finite_nonneg(opt.max_cost, d.max_cost),
        max_iterations: opt.max_iterations,
        use_input_mesh_uvs: opt.use_input_mesh_uvs,
        fix_winding: opt.fix_winding,
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ChartGeneratorType {
    OriginalUv,
    Planar,
    Clustered,
    Piecewise,
}

/// Exact port of `xatlas::internal::segment::CostQueue` (smallest cost at back).
struct CostQueue {
    max_size: usize,
    pairs: Vec<(f32, u32)>,
}

impl CostQueue {
    fn new(max_size: usize) -> Self {
        Self {
            max_size,
            pairs: Vec::new(),
        }
    }

    #[inline]
    fn peek_cost(&self) -> f32 {
        self.pairs.last().map_or(f32::MAX, |p| p.0)
    }

    #[inline]
    fn peek_face(&self) -> u32 {
        self.pairs.last().map_or(u32::MAX, |p| p.1)
    }

    #[inline]
    fn push(&mut self, cost: f32, face: u32) {
        if self.pairs.is_empty() || cost < self.peek_cost() {
            self.pairs.push((cost, face));
        } else {
            let mut i = 0_usize;
            let count = self.pairs.len();
            while i < count {
                if self.pairs[i].0 < cost {
                    break;
                }
                i += 1;
            }
            self.pairs.insert(i, (cost, face));
            if self.pairs.len() > self.max_size {
                self.pairs.remove(0);
            }
        }
    }

    #[inline]
    fn pop(&mut self) -> u32 {
        self.pairs.pop().map_or(u32::MAX, |p| p.1)
    }

    #[inline]
    fn clear(&mut self) {
        self.pairs.clear();
    }

    #[inline]
    fn count(&self) -> usize {
        self.pairs.len()
    }
}

struct AtlasData<'a> {
    options: ChartOptions,
    mesh: &'a XaMesh,
    edge_dihedral_angles: Vec<f32>,
    edge_lengths: Vec<f32>,
    face_areas: Vec<f32>,
    face_uv_areas: Vec<f32>,
    face_normals: Vec<Vec3>,
    is_face_in_chart: Vec<bool>,
}

impl<'a> AtlasData<'a> {
    fn compute(mesh: &'a XaMesh, options: ChartOptions) -> Self {
        let face_count = mesh.face_count() as usize;
        let edge_count = mesh.edge_count() as usize;
        let mut edge_dihedral_angles = vec![0.0_f32; edge_count];
        let mut edge_lengths = vec![0.0_f32; edge_count];
        let mut face_areas = vec![0.0_f32; face_count];
        let mut face_uv_areas = if options.use_input_mesh_uvs {
            vec![0.0_f32; face_count]
        } else {
            Vec::new()
        };
        let mut face_normals = vec![Vec3::ZERO; face_count];

        for f in 0..face_count {
            for i in 0..3 {
                let edge = (f * 3 + i) as u32;
                let p0 = mesh.positions[mesh.vertex_at(mesh_edge_index0(edge)) as usize];
                let p1 = mesh.positions[mesh.vertex_at(mesh_edge_index1(edge)) as usize];
                edge_lengths[edge as usize] = length_vec3(p1 - p0);
            }
            face_areas[f] = mesh.compute_face_area(f as u32);
            if options.use_input_mesh_uvs {
                face_uv_areas[f] = mesh.compute_face_parametric_area(f as u32);
            }
            face_normals[f] = mesh.compute_face_normal(f as u32);
        }

        for face in 0..face_count {
            for i in 0..3 {
                let edge = face * 3 + i;
                let oedge = mesh.opposite_edges[edge];
                if oedge == u32::MAX {
                    edge_dihedral_angles[edge] = f32::MAX;
                } else {
                    let oface = mesh_edge_face(oedge) as usize;
                    let d = face_normals[face].dot(face_normals[oface]);
                    edge_dihedral_angles[edge] = d;
                    edge_dihedral_angles[oedge as usize] = d;
                }
            }
        }

        Self {
            options,
            mesh,
            edge_dihedral_angles,
            edge_lengths,
            face_areas,
            face_uv_areas,
            face_normals,
            is_face_in_chart: vec![false; face_count],
        }
    }
}

struct SliceChart {
    first_face: usize,
    face_count: usize,
}

struct OriginalUvCharts {
    charts: Vec<SliceChart>,
    chart_basis: Vec<XaBasis>,
    chart_faces: Vec<u32>,
}

impl OriginalUvCharts {
    fn compute(data: &mut AtlasData<'_>) -> Self {
        let mut charts: Vec<SliceChart> = Vec::new();
        let mut chart_faces: Vec<u32> = Vec::new();
        let face_count = data.mesh.face_count() as usize;

        for f in 0..face_count {
            if data.is_face_in_chart[f] {
                continue;
            }
            if is_zero(data.face_uv_areas[f], K_AREA_EPSILON) {
                continue;
            }
            let mut chart = SliceChart {
                first_face: chart_faces.len(),
                face_count: 1,
            };
            chart_faces.push(f as u32);
            data.is_face_in_chart[f] = true;
            Self::floodfill_faces(data, &mut chart_faces, &mut chart);
            charts.push(chart);
        }

        let mut chart_basis = vec![XaBasis::default(); charts.len()];
        let mut temp_points: Vec<Vec3> = Vec::new();
        for (c, chart) in charts.iter().enumerate() {
            temp_points.clear();
            temp_points.reserve(chart.face_count * 3);
            for f in 0..chart.face_count {
                let face = chart_faces[chart.first_face + f];
                for i in 0..3 {
                    temp_points
                        .push(data.mesh.positions[data.mesh.vertex_at(face * 3 + i) as usize]);
                }
            }
            XaFit::compute_basis(&temp_points, &mut chart_basis[c]);
        }

        Self {
            charts,
            chart_basis,
            chart_faces,
        }
    }

    fn floodfill_faces(
        data: &mut AtlasData<'_>,
        chart_faces: &mut Vec<u32>,
        chart: &mut SliceChart,
    ) {
        let is_neg = data.face_uv_areas[chart_faces[chart.first_face] as usize] < 0.0_f32;
        loop {
            let mut new_face_added = false;
            let fc = chart.face_count;
            for f in 0..fc {
                let src_face = chart_faces[chart.first_face + f];
                for re in 0..3_u32 {
                    let edge = src_face * 3 + re;
                    let oedge = data.mesh.opposite_edges[edge as usize];
                    if oedge == u32::MAX {
                        continue;
                    }
                    let face = mesh_edge_face(oedge);
                    let fu = face as usize;
                    if data.is_face_in_chart[fu] {
                        continue;
                    }
                    if is_zero(data.face_uv_areas[fu], K_AREA_EPSILON) {
                        continue;
                    }
                    if (data.face_uv_areas[fu] < 0.0_f32) != is_neg {
                        continue;
                    }
                    let v0 = data.mesh.vertex_at(mesh_edge_index0(edge));
                    let v1 = data.mesh.vertex_at(mesh_edge_index1(edge));
                    let ov0 = data.mesh.vertex_at(mesh_edge_index0(oedge));
                    let ov1 = data.mesh.vertex_at(mesh_edge_index1(oedge));
                    let uv0 = data.mesh.texcoords[v0 as usize];
                    let uv1 = data.mesh.texcoords[v1 as usize];
                    let ouv0 = data.mesh.texcoords[ov0 as usize];
                    let ouv1 = data.mesh.texcoords[ov1 as usize];
                    if !equal_vec2(uv0, ouv1, data.mesh.epsilon)
                        || !equal_vec2(uv1, ouv0, data.mesh.epsilon)
                    {
                        continue;
                    }
                    chart_faces.push(face);
                    chart.face_count += 1;
                    data.is_face_in_chart[fu] = true;
                    new_face_added = true;
                }
            }
            if !new_face_added {
                break;
            }
        }
    }
}

struct PlanarCharts {
    region_first_face: Vec<u32>,
    next_region_face: Vec<u32>,
    face_to_region_id: Vec<u32>,
    region_areas: Vec<f32>,
    charts: Vec<SliceChart>,
    chart_faces: Vec<u32>,
    chart_basis: Vec<XaBasis>,
}

impl PlanarCharts {
    fn compute(data: &mut AtlasData<'_>) -> Self {
        let face_count = data.mesh.face_count() as usize;
        let mut region_first_face = Vec::new();
        let mut next_region_face: Vec<u32> = (0..(face_count as u32)).collect();
        let mut face_to_region_id = vec![u32::MAX; face_count];
        let mut face_stack: Vec<u32> = Vec::with_capacity(face_count.min(16));
        let mut region_count = 0_u32;

        for f in 0..face_count {
            let fu = f as u32;
            if next_region_face[f] != fu {
                continue;
            }
            if data.is_face_in_chart[f] {
                continue;
            }
            face_stack.clear();
            face_stack.push(fu);
            while let Some(face) = face_stack.pop() {
                face_to_region_id[face as usize] = region_count;
                for re in 0..3_u32 {
                    let edge = face * 3 + re;
                    let oedge = data.mesh.opposite_edges[edge as usize];
                    if oedge == u32::MAX {
                        continue;
                    }
                    let oface = mesh_edge_face(oedge);
                    let ofu = oface as usize;
                    if next_region_face[ofu] != oface {
                        continue;
                    }
                    if data.is_face_in_chart[ofu] {
                        continue;
                    }
                    if !equal_f32(
                        data.face_normals[face as usize].dot(data.face_normals[ofu]),
                        1.0_f32,
                        K_EPSILON,
                    ) {
                        continue;
                    }
                    let next = next_region_face[face as usize];
                    next_region_face[face as usize] = oface;
                    next_region_face[ofu] = next;
                    face_to_region_id[ofu] = region_count;
                    face_stack.push(oface);
                }
            }
            region_first_face.push(fu);
            region_count += 1;
        }

        let mut region_areas = vec![0.0_f32; region_count as usize];
        for f in 0..face_count {
            let rid = face_to_region_id[f];
            if rid != u32::MAX {
                region_areas[rid as usize] += data.face_areas[f];
            }
        }

        let mut charts: Vec<SliceChart> = Vec::new();
        let mut chart_faces: Vec<u32> = Vec::new();
        for region in 0..(region_count as usize) {
            let first_face = region_first_face[region];
            let mut face = first_face;
            let mut create_chart = true;
            loop {
                for re in 0..3_u32 {
                    let edge = face * 3 + re;
                    let oedge = data.mesh.opposite_edges[edge as usize];
                    if oedge == u32::MAX {
                        continue;
                    }
                    let oface = mesh_edge_face(oedge);
                    if face_to_region_id[oface as usize] == region as u32 {
                        continue;
                    }
                    let angle = data.edge_dihedral_angles[edge as usize];
                    if angle > 0.0_f32 && angle < f32::MAX {
                        create_chart = false;
                        break;
                    }
                }
                if !create_chart {
                    break;
                }
                face = next_region_face[face as usize];
                if face == first_face {
                    break;
                }
            }
            if create_chart {
                let first = chart_faces.len();
                let mut count = 0_usize;
                face = first_face;
                loop {
                    data.is_face_in_chart[face as usize] = true;
                    chart_faces.push(face);
                    count += 1;
                    face = next_region_face[face as usize];
                    if face == first_face {
                        break;
                    }
                }
                charts.push(SliceChart {
                    first_face: first,
                    face_count: count,
                });
            }
        }

        let mut chart_basis = vec![XaBasis::default(); charts.len()];
        for (c, chart) in charts.iter().enumerate() {
            let face = chart_faces[chart.first_face];
            let normal = data.face_normals[face as usize];
            let tangent = XaBasis::compute_tangent(normal);
            let bitangent = XaBasis::compute_bitangent(normal, tangent);
            chart_basis[c] = XaBasis {
                tangent,
                bitangent,
                normal,
            };
        }

        Self {
            region_first_face,
            next_region_face,
            face_to_region_id,
            region_areas,
            charts,
            chart_faces,
            chart_basis,
        }
    }
}

struct ClusterChart {
    id: i32,
    basis: XaBasis,
    area: f32,
    boundary_length: f32,
    centroid_sum: Vec3,
    centroid: Vec3,
    faces: Vec<u32>,
    failed_planar_regions: Vec<u32>,
    candidates: CostQueue,
    seed: u32,
}

impl ClusterChart {
    fn new(id: i32) -> Self {
        Self {
            id,
            basis: XaBasis::default(),
            area: 0.0,
            boundary_length: 0.0,
            centroid_sum: Vec3::ZERO,
            centroid: Vec3::ZERO,
            faces: Vec::new(),
            failed_planar_regions: Vec::new(),
            candidates: CostQueue::new(usize::MAX),
            seed: 0,
        }
    }
}

struct ClusteredCharts {
    charts: Vec<Option<ClusterChart>>,
    texcoords: Vec<Vec2>,
    faces_left: u32,
    face_charts: Vec<i32>,
    best_triangles: CostQueue,
    temp_points: Vec<Vec3>,
    boundary_grid: XaUniformGrid2,
    shared_boundary_lengths: Vec<f32>,
    shared_boundary_lengths_no_seams: Vec<f32>,
    shared_boundary_edge_count_no_seams: Vec<u32>,
}

impl ClusteredCharts {
    fn compute(data: &mut AtlasData<'_>, planar: &PlanarCharts) -> Self {
        let face_count = data.mesh.face_count() as usize;
        let mut faces_left = 0_u32;
        for f in 0..face_count {
            if !data.is_face_in_chart[f] {
                faces_left += 1;
            }
        }
        let mut this = Self {
            charts: Vec::new(),
            texcoords: vec![Vec2::ZERO; face_count * 3],
            faces_left,
            face_charts: vec![-1_i32; face_count],
            best_triangles: CostQueue::new(10),
            temp_points: Vec::new(),
            boundary_grid: XaUniformGrid2::default(),
            shared_boundary_lengths: Vec::new(),
            shared_boundary_lengths_no_seams: Vec::new(),
            shared_boundary_edge_count_no_seams: Vec::new(),
        };
        if this.faces_left == 0 {
            return this;
        }
        let half_max_cost = data.options.max_cost * 0.5_f32;
        this.place_seeds(data, planar, half_max_cost);
        if data.options.max_iterations == 0 {
            return this;
        }
        this.relocate_seeds(data);
        this.reset_charts(data, planar);

        let mut iteration = 0_u32;
        loop {
            this.grow_charts(data, planar, data.options.max_cost);
            this.fill_holes(data, planar, half_max_cost);
            this.merge_charts(data, planar);
            iteration += 1;
            if iteration == data.options.max_iterations {
                break;
            }
            if !this.relocate_seeds(data) {
                break;
            }
            this.reset_charts(data, planar);
        }
        this
    }

    fn place_seeds(&mut self, data: &mut AtlasData<'_>, planar: &PlanarCharts, threshold: f32) {
        while self.faces_left > 0 {
            self.create_chart(data, planar, threshold);
        }
    }

    fn fill_holes(&mut self, data: &mut AtlasData<'_>, planar: &PlanarCharts, threshold: f32) {
        while self.faces_left > 0 {
            self.create_chart(data, planar, threshold);
        }
    }

    fn create_chart(&mut self, data: &mut AtlasData<'_>, planar: &PlanarCharts, threshold: f32) {
        let chart_idx = self.charts.len();
        let mut chart = ClusterChart::new(chart_idx as i32);
        let mut seed = 0_u32;
        let mut largest_area = 0.0_f32;
        for f in 0..(data.mesh.face_count() as usize) {
            if data.is_face_in_chart[f] {
                continue;
            }
            let area = planar.region_areas[planar.face_to_region_id[f] as usize];
            if area > largest_area {
                largest_area = area;
                seed = f as u32;
            }
        }
        chart.seed = seed;
        self.charts.push(Some(chart));
        self.add_face_to_chart(chart_idx, seed, data, planar);
        loop {
            let pop_face = {
                let ch = self.charts[chart_idx].as_mut().expect("active chart");
                if ch.candidates.count() == 0 || ch.candidates.peek_cost() > threshold {
                    break;
                }
                ch.candidates.pop()
            };
            if data.is_face_in_chart[pop_face as usize] {
                continue;
            }
            if !self.add_face_to_chart(chart_idx, pop_face, data, planar) {
                if let Some(ch) = self.charts[chart_idx].as_mut() {
                    ch.failed_planar_regions
                        .push(planar.face_to_region_id[pop_face as usize]);
                }
            }
        }
    }

    fn grow_charts(&mut self, data: &mut AtlasData<'_>, planar: &PlanarCharts, threshold: f32) {
        loop {
            if self.faces_left == 0 {
                break;
            }
            let mut best_face = u32::MAX;
            let mut best_chart = usize::MAX;
            let mut lowest_cost = f32::MAX;
            for i in 0..self.charts.len() {
                let Some(ch) = self.charts[i].as_mut() else {
                    continue;
                };
                let mut face = u32::MAX;
                let mut cost = f32::MAX;
                while ch.candidates.count() > 0 {
                    cost = ch.candidates.peek_cost();
                    face = ch.candidates.peek_face();
                    if !data.is_face_in_chart[face as usize] {
                        break;
                    }
                    ch.candidates.pop();
                    face = u32::MAX;
                }
                if face == u32::MAX {
                    continue;
                }
                if cost < lowest_cost {
                    lowest_cost = cost;
                    best_face = face;
                    best_chart = i;
                }
            }
            if best_face == u32::MAX || lowest_cost > threshold {
                break;
            }
            if let Some(ch) = self.charts[best_chart].as_mut() {
                ch.candidates.pop();
            }
            if !self.add_face_to_chart(best_chart, best_face, data, planar) {
                if let Some(ch) = self.charts[best_chart].as_mut() {
                    ch.failed_planar_regions
                        .push(planar.face_to_region_id[best_face as usize]);
                }
            }
        }
    }

    fn reset_charts(&mut self, data: &mut AtlasData<'_>, planar: &PlanarCharts) {
        let face_count = data.mesh.face_count() as usize;
        for i in 0..face_count {
            if self.face_charts[i] != -1 {
                data.is_face_in_chart[i] = false;
            }
            self.face_charts[i] = -1;
        }
        self.faces_left = 0;
        for i in 0..face_count {
            if !data.is_face_in_chart[i] {
                self.faces_left += 1;
            }
        }
        let chart_count = self.charts.len();
        for i in 0..chart_count {
            let seed = {
                let Some(ch) = self.charts[i].as_mut() else {
                    continue;
                };
                ch.area = 0.0;
                ch.boundary_length = 0.0;
                ch.basis = XaBasis::default();
                ch.centroid_sum = Vec3::ZERO;
                ch.centroid = Vec3::ZERO;
                ch.faces.clear();
                ch.candidates.clear();
                ch.failed_planar_regions.clear();
                ch.seed
            };
            self.add_face_to_chart(i, seed, data, planar);
        }
    }

    fn relocate_seeds(&mut self, data: &AtlasData<'_>) -> bool {
        let mut any_changed = false;
        let chart_count = self.charts.len();
        for i in 0..chart_count {
            let Some(ch) = self.charts[i].as_mut() else {
                continue;
            };
            self.best_triangles.clear();
            for &f in &ch.faces {
                let cost = Self::compute_normal_deviation_metric(ch, f, data);
                self.best_triangles.push(cost, f);
            }
            let mut most_central = 0_u32;
            let mut min_dist = f32::MAX;
            while self.best_triangles.count() > 0 {
                let face = self.best_triangles.pop();
                let face_center = data.mesh.compute_face_center(face);
                let dist = length_vec3(ch.centroid - face_center);
                if dist < min_dist {
                    min_dist = dist;
                    most_central = face;
                }
            }
            if most_central != ch.seed {
                ch.seed = most_central;
                any_changed = true;
            }
        }
        any_changed
    }

    fn merge_charts(&mut self, data: &AtlasData<'_>, planar: &PlanarCharts) {
        let chart_count = self.charts.len();
        loop {
            let mut merged = false;
            let mut c = (chart_count as i32) - 1;
            while c >= 0 {
                let cu = c as usize;
                if self.charts[cu].is_none() {
                    c -= 1;
                    continue;
                }
                let mut external_boundary_length = 0.0_f32;
                self.shared_boundary_lengths.clear();
                self.shared_boundary_lengths.resize(chart_count, 0.0_f32);
                self.shared_boundary_lengths_no_seams.clear();
                self.shared_boundary_lengths_no_seams
                    .resize(chart_count, 0.0_f32);
                self.shared_boundary_edge_count_no_seams.clear();
                self.shared_boundary_edge_count_no_seams
                    .resize(chart_count, 0_u32);

                let (c_id, c_area, c_bl, c_faces_len, c_normal) = {
                    let ch = self.charts[cu].as_ref().expect("chart");
                    for &f in &ch.faces {
                        for re in 0..3_u32 {
                            let edge = f * 3 + re;
                            let l = data.edge_lengths[edge as usize];
                            let oedge = data.mesh.opposite_edges[edge as usize];
                            if oedge == u32::MAX {
                                external_boundary_length += l;
                            } else {
                                let oface = mesh_edge_face(oedge);
                                let neighbor = self.face_charts[oface as usize];
                                if neighbor == -1 {
                                    external_boundary_length += l;
                                } else if neighbor != ch.id {
                                    let nu = neighbor as usize;
                                    if data.mesh.is_seam(edge)
                                        && (Self::is_normal_seam(edge, data, planar)
                                            || data.mesh.is_texture_seam(edge))
                                    {
                                        external_boundary_length += l;
                                    } else {
                                        self.shared_boundary_lengths[nu] += l;
                                    }
                                    self.shared_boundary_lengths_no_seams[nu] += l;
                                    self.shared_boundary_edge_count_no_seams[nu] += 1;
                                }
                            }
                        }
                    }
                    (
                        ch.id,
                        ch.area,
                        ch.boundary_length,
                        ch.faces.len(),
                        ch.basis.normal,
                    )
                };
                let _ = c_id;

                let mut cc = (chart_count as i32) - 1;
                while cc >= 0 {
                    let ccu = cc as usize;
                    if ccu == cu {
                        cc -= 1;
                        continue;
                    }
                    let Some(ch2) = self.charts[ccu].as_ref() else {
                        cc -= 1;
                        continue;
                    };
                    if self.shared_boundary_lengths[ccu] <= 0.0_f32 {
                        cc -= 1;
                        continue;
                    }
                    if ch2.basis.normal.dot(c_normal) < MERGE_CHARTS_MIN_NORMAL_DEVIATION {
                        cc -= 1;
                        continue;
                    }
                    if data.options.max_chart_area > 0.0_f32
                        && c_area + ch2.area > data.options.max_chart_area
                    {
                        cc -= 1;
                        continue;
                    }
                    if data.options.max_boundary_length > 0.0_f32
                        && c_bl + ch2.boundary_length - self.shared_boundary_lengths_no_seams[ccu]
                            > data.options.max_boundary_length
                    {
                        cc -= 1;
                        continue;
                    }
                    let should_merge = (self.shared_boundary_lengths_no_seams[ccu] > 0.0_f32
                        && c_faces_len > 1
                        && ch2.faces.len() == 1
                        && ch2.area <= c_area * 0.1_f32)
                        || (ch2.faces.len() == 2
                            && self.shared_boundary_edge_count_no_seams[ccu] >= 2)
                        || (self.shared_boundary_lengths_no_seams[ccu] > 0.0_f32
                            && equal_f32(
                                self.shared_boundary_lengths_no_seams[ccu],
                                ch2.boundary_length,
                                K_EPSILON,
                            ))
                        || self.shared_boundary_lengths[ccu]
                            > 0.2_f32 * (c_bl - external_boundary_length).max(0.0_f32)
                        || self.shared_boundary_lengths[ccu] > 0.75_f32 * ch2.boundary_length;
                    if should_merge
                        && self.merge_chart(
                            cu,
                            ccu,
                            self.shared_boundary_lengths_no_seams[ccu],
                            data,
                        )
                    {
                        merged = true;
                        break;
                    }
                    cc -= 1;
                }
                if merged {
                    break;
                }
                c -= 1;
            }
            if !merged {
                break;
            }
        }

        // Compact deleted charts and remap `face_charts` exactly like `xatlas_st.cpp:5676`.
        let mut c = 0_usize;
        while c < self.charts.len() {
            if self.charts[c].is_none() {
                self.charts.remove(c);
                let ci = c as i32;
                for fc in &mut self.face_charts {
                    if *fc > ci {
                        *fc -= 1;
                    }
                }
            } else {
                if let Some(ch) = self.charts[c].as_mut() {
                    ch.id = c as i32;
                }
                c += 1;
            }
        }
    }

    fn merge_chart(
        &mut self,
        owner_idx: usize,
        chart_idx: usize,
        shared_boundary_length: f32,
        data: &AtlasData<'_>,
    ) -> bool {
        let mut chart = self.charts[chart_idx].take().expect("chart2");
        let mut owner = self.charts[owner_idx].take().expect("owner");
        let old_owner_fc = owner.faces.len();
        owner.faces.extend_from_slice(&chart.faces);
        for &f in &chart.faces {
            self.face_charts[f as usize] = owner.id;
        }

        let mut basis = XaBasis::default();
        if !self.compute_chart_basis(&owner, data, &mut basis) {
            owner.faces.truncate(old_owner_fc);
            for &f in &chart.faces {
                self.face_charts[f as usize] = chart.id;
            }
            self.charts[owner_idx] = Some(owner);
            self.charts[chart_idx] = Some(chart);
            return false;
        }
        if basis.normal.dot(data.face_normals[owner.faces[0] as usize]) < 0.0_f32 {
            basis.normal = -basis.normal;
        }
        // Exact xatlas order: parameterize with OLD `owner.basis` before assigning new `basis`!
        self.parameterize_chart(&owner, data);
        if !self.is_chart_parameterization_valid(&owner, data) {
            owner.faces.truncate(old_owner_fc);
            for &f in &chart.faces {
                self.face_charts[f as usize] = chart.id;
            }
            self.charts[owner_idx] = Some(owner);
            self.charts[chart_idx] = Some(chart);
            return false;
        }
        owner.basis = basis;
        owner
            .failed_planar_regions
            .extend_from_slice(&chart.failed_planar_regions);
        owner.area += chart.area;
        owner.boundary_length += chart.boundary_length - shared_boundary_length;
        chart.faces.clear();
        self.charts[owner_idx] = Some(owner);
        // `self.charts[chart_idx]` remains `None` (deleted).
        true
    }

    fn compute_chart_basis(
        &mut self,
        chart: &ClusterChart,
        data: &AtlasData<'_>,
        basis: &mut XaBasis,
    ) -> bool {
        self.temp_points.clear();
        self.temp_points.reserve(chart.faces.len() * 3);
        for &f in &chart.faces {
            for j in 0..3_u32 {
                self.temp_points
                    .push(data.mesh.positions[data.mesh.vertex_at(f * 3 + j) as usize]);
            }
        }
        XaFit::compute_basis(&self.temp_points, basis)
    }

    #[inline]
    fn is_face_flipped(&self, face: u32) -> bool {
        let base = (face as usize) * 3;
        let v1 = self.texcoords[base];
        let v2 = self.texcoords[base + 1];
        let v3 = self.texcoords[base + 2];
        let area = ((v2.x - v1.x) * (v3.y - v1.y) - (v3.x - v1.x) * (v2.y - v1.y)) * 0.5_f32;
        area < 0.0_f32
    }

    fn parameterize_chart(&mut self, chart: &ClusterChart, data: &AtlasData<'_>) {
        for &face in &chart.faces {
            for j in 0..3_u32 {
                let offset = (face * 3 + j) as usize;
                let pos = data.mesh.positions[data.mesh.vertex_at(offset as u32) as usize];
                self.texcoords[offset] =
                    Vec2::new(chart.basis.tangent.dot(pos), chart.basis.bitangent.dot(pos));
            }
        }
    }

    #[inline]
    fn is_chart_boundary_edge(
        &self,
        chart: &ClusterChart,
        edge: u32,
        data: &AtlasData<'_>,
    ) -> bool {
        let oedge = data.mesh.opposite_edges[edge as usize];
        oedge == u32::MAX || self.face_charts[mesh_edge_face(oedge) as usize] != chart.id
    }

    fn is_chart_parameterization_valid(
        &mut self,
        chart: &ClusterChart,
        data: &AtlasData<'_>,
    ) -> bool {
        let fc = chart.faces.len();
        let mut flipped = 0_usize;
        for &f in &chart.faces {
            if self.is_face_flipped(f) {
                flipped += 1;
            }
        }
        if flipped != 0 && flipped != fc {
            return false;
        }
        self.boundary_grid.reset(0);
        for &f in &chart.faces {
            for j in 0..3_u32 {
                let edge = f * 3 + j;
                if self.is_chart_boundary_edge(chart, edge, data) {
                    self.boundary_grid.append(edge);
                }
            }
        }
        !self
            .boundary_grid
            .intersect_edges(&self.texcoords, None, data.mesh.epsilon, &[], &[])
    }

    fn add_face_to_chart(
        &mut self,
        chart_idx: usize,
        face: u32,
        data: &mut AtlasData<'_>,
        planar: &PlanarCharts,
    ) -> bool {
        let mut chart = self.charts[chart_idx].take().expect("chart");
        let old_face_count = chart.faces.len();
        let first_face = old_face_count == 0;
        chart.faces.push(face);
        let mut coplanar = planar.next_region_face[face as usize];
        while coplanar != face {
            chart.faces.push(coplanar);
            coplanar = planar.next_region_face[coplanar as usize];
        }
        let face_count = chart.faces.len();

        let mut basis = XaBasis::default();
        if first_face {
            basis.normal = data.face_normals[face as usize];
            let p0 = data.mesh.positions[data.mesh.vertex_at(face * 3) as usize];
            let p1 = data.mesh.positions[data.mesh.vertex_at(face * 3 + 1) as usize];
            basis.tangent = normalize_vec3(p0 - p1);
            basis.bitangent = basis.normal.cross(basis.tangent);
        } else {
            if !self.compute_chart_basis(&chart, data, &mut basis) {
                chart.faces.truncate(old_face_count);
                self.charts[chart_idx] = Some(chart);
                return false;
            }
            if basis.normal.dot(data.face_normals[face as usize]) < 0.0_f32 {
                basis.normal = -basis.normal;
            }
        }

        if !first_face {
            self.parameterize_chart(&chart, data);
            for i in old_face_count..face_count {
                self.face_charts[chart.faces[i] as usize] = chart.id;
            }
            if !self.is_chart_parameterization_valid(&chart, data) {
                for i in old_face_count..face_count {
                    self.face_charts[chart.faces[i] as usize] = -1;
                }
                chart.faces.truncate(old_face_count);
                self.charts[chart_idx] = Some(chart);
                return false;
            }
        }

        chart.basis = basis;
        chart.area = Self::compute_area(&chart, face, data, planar);
        chart.boundary_length = self.compute_boundary_length(&chart, face, data, planar);
        for i in old_face_count..face_count {
            let f = chart.faces[i];
            self.face_charts[f as usize] = chart.id;
            self.faces_left -= 1;
            data.is_face_in_chart[f as usize] = true;
            chart.centroid_sum += data.mesh.compute_face_center(f);
        }
        chart.centroid = chart.centroid_sum * (1.0_f32 / (chart.faces.len() as f32));

        chart.candidates.clear();
        for i in 0..face_count {
            let f = chart.faces[i];
            for j in 0..3_u32 {
                let edge = f * 3 + j;
                let oedge = data.mesh.opposite_edges[edge as usize];
                if oedge == u32::MAX {
                    continue;
                }
                let oface = mesh_edge_face(oedge);
                if data.is_face_in_chart[oface as usize] {
                    continue;
                }
                let orid = planar.face_to_region_id[oface as usize];
                if chart.failed_planar_regions.contains(&orid) {
                    continue;
                }
                let cost = self.compute_cost(&chart, oface, data, planar);
                if cost < f32::MAX {
                    chart.candidates.push(cost, oface);
                }
            }
        }
        self.charts[chart_idx] = Some(chart);
        true
    }

    fn compute_cost(
        &self,
        chart: &ClusterChart,
        face: u32,
        data: &AtlasData<'_>,
        planar: &PlanarCharts,
    ) -> f32 {
        let new_area = Self::compute_area(chart, face, data, planar);
        let new_bl = self.compute_boundary_length(chart, face, data, planar);
        if data.options.max_chart_area > 0.0_f32 && new_area > data.options.max_chart_area {
            return f32::MAX;
        }
        if data.options.max_boundary_length > 0.0_f32 && new_bl > data.options.max_boundary_length {
            return f32::MAX;
        }
        let mut cost = 0.0_f32;
        let normal_dev = Self::compute_normal_deviation_metric(chart, face, data);
        if normal_dev >= 0.707_f32 {
            return f32::MAX;
        }
        cost += data.options.normal_deviation_weight * normal_dev;
        let normal_seam = self.compute_normal_seam_metric(chart, face, data, planar);
        if data.options.normal_seam_weight >= 1000.0_f32 && normal_seam > 0.0_f32 {
            return f32::MAX;
        }
        cost += data.options.normal_seam_weight * normal_seam;
        cost +=
            data.options.roundness_weight * Self::compute_roundness_metric(chart, new_bl, new_area);
        cost += data.options.straightness_weight
            * self.compute_straightness_metric(chart, face, data, planar);
        cost += data.options.texture_seam_weight
            * self.compute_texture_seam_metric(chart, face, data, planar);
        if cost.is_finite() {
            cost
        } else {
            f32::MAX
        }
    }

    #[inline]
    fn compute_normal_deviation_metric(
        chart: &ClusterChart,
        face: u32,
        data: &AtlasData<'_>,
    ) -> f32 {
        (1.0_f32 - data.face_normals[face as usize].dot(chart.basis.normal)).min(1.0_f32)
    }

    #[inline]
    fn compute_roundness_metric(chart: &ClusterChart, new_bl: f32, new_area: f32) -> f32 {
        let old_r = square(chart.boundary_length) / chart.area;
        let new_r = square(new_bl) / new_area;
        if new_r == 0.0_f32 {
            return 0.0_f32;
        }
        1.0_f32 - old_r / new_r
    }

    fn compute_straightness_metric(
        &self,
        chart: &ClusterChart,
        first_face: u32,
        data: &AtlasData<'_>,
        planar: &PlanarCharts,
    ) -> f32 {
        let mut l_out = 0.0_f32;
        let mut l_in = 0.0_f32;
        let planar_rid = planar.face_to_region_id[first_face as usize];
        let mut face = first_face;
        loop {
            for re in 0..3_u32 {
                let edge = face * 3 + re;
                let l = data.edge_lengths[edge as usize];
                let oedge = data.mesh.opposite_edges[edge as usize];
                if oedge == u32::MAX {
                    l_out += l;
                } else {
                    let oface = mesh_edge_face(oedge);
                    if planar.face_to_region_id[oface as usize] != planar_rid {
                        if self.face_charts[oface as usize] == chart.id {
                            l_in += l;
                        } else {
                            l_out += l;
                        }
                    }
                }
            }
            face = planar.next_region_face[face as usize];
            if face == first_face {
                break;
            }
        }
        let ratio = (l_out - l_in) / (l_out + l_in);
        ratio.min(0.0_f32)
    }

    fn is_normal_seam(edge: u32, data: &AtlasData<'_>, planar: &PlanarCharts) -> bool {
        let oedge = data.mesh.opposite_edges[edge as usize];
        if oedge == u32::MAX {
            return false;
        }
        if (data.mesh.flags & MESH_FLAG_HAS_NORMALS) != 0 {
            let v0 = data.mesh.vertex_at(mesh_edge_index0(edge));
            let v1 = data.mesh.vertex_at(mesh_edge_index1(edge));
            let ov0 = data.mesh.vertex_at(mesh_edge_index0(oedge));
            let ov1 = data.mesh.vertex_at(mesh_edge_index1(oedge));
            if v0 == ov1 && v1 == ov0 {
                return false;
            }
            return !equal_vec3(
                data.mesh.normals[v0 as usize],
                data.mesh.normals[ov1 as usize],
                K_NORMAL_EPSILON,
            ) || !equal_vec3(
                data.mesh.normals[v1 as usize],
                data.mesh.normals[ov0 as usize],
                K_NORMAL_EPSILON,
            );
        }
        let f0 = mesh_edge_face(edge);
        let f1 = mesh_edge_face(oedge);
        if planar.face_to_region_id[f0 as usize] == planar.face_to_region_id[f1 as usize] {
            return false;
        }
        !equal_vec3(
            data.face_normals[f0 as usize],
            data.face_normals[f1 as usize],
            K_NORMAL_EPSILON,
        )
    }

    fn compute_normal_seam_metric(
        &self,
        chart: &ClusterChart,
        first_face: u32,
        data: &AtlasData<'_>,
        planar: &PlanarCharts,
    ) -> f32 {
        let mut seam_factor = 0.0_f32;
        let mut total_length = 0.0_f32;
        let mut face = first_face;
        loop {
            for re in 0..3_u32 {
                let edge = face * 3 + re;
                let oedge = data.mesh.opposite_edges[edge as usize];
                if oedge == u32::MAX {
                    continue;
                }
                let oface = mesh_edge_face(oedge);
                if self.face_charts[oface as usize] != chart.id {
                    continue;
                }
                let mut l = data.edge_lengths[edge as usize];
                total_length += l;
                if !data.mesh.is_seam(edge) {
                    continue;
                }
                if Self::is_normal_seam(edge, data, planar) {
                    let d = if (data.mesh.flags & MESH_FLAG_HAS_NORMALS) != 0 {
                        let n0 =
                            data.mesh.normals[data.mesh.vertex_at(mesh_edge_index0(edge)) as usize];
                        let n1 =
                            data.mesh.normals[data.mesh.vertex_at(mesh_edge_index1(edge)) as usize];
                        let on0 = data.mesh.normals
                            [data.mesh.vertex_at(mesh_edge_index0(oedge)) as usize];
                        let on1 = data.mesh.normals
                            [data.mesh.vertex_at(mesh_edge_index1(oedge)) as usize];
                        let d0 = n0.dot(on1).clamp(0.0_f32, 1.0_f32);
                        let d1 = n1.dot(on0).clamp(0.0_f32, 1.0_f32);
                        f32::midpoint(d0, d1)
                    } else {
                        data.face_normals[face as usize]
                            .dot(data.face_normals[oface as usize])
                            .clamp(0.0_f32, 1.0_f32)
                    };
                    l *= 1.0_f32 - d;
                    seam_factor += l;
                }
            }
            face = planar.next_region_face[face as usize];
            if face == first_face {
                break;
            }
        }
        if seam_factor <= 0.0_f32 {
            0.0_f32
        } else {
            seam_factor / total_length
        }
    }

    fn compute_texture_seam_metric(
        &self,
        chart: &ClusterChart,
        first_face: u32,
        data: &AtlasData<'_>,
        planar: &PlanarCharts,
    ) -> f32 {
        let mut seam_length = 0.0_f32;
        let mut total_length = 0.0_f32;
        let mut face = first_face;
        loop {
            for re in 0..3_u32 {
                let edge = face * 3 + re;
                let oedge = data.mesh.opposite_edges[edge as usize];
                if oedge == u32::MAX {
                    continue;
                }
                let oface = mesh_edge_face(oedge);
                if self.face_charts[oface as usize] != chart.id {
                    continue;
                }
                let l = data.edge_lengths[edge as usize];
                total_length += l;
                if !data.mesh.is_seam(edge) {
                    continue;
                }
                if data.mesh.is_texture_seam(edge) {
                    seam_length += l;
                }
            }
            face = planar.next_region_face[face as usize];
            if face == first_face {
                break;
            }
        }
        if seam_length <= 0.0_f32 {
            0.0_f32
        } else {
            seam_length / total_length
        }
    }

    fn compute_area(
        chart: &ClusterChart,
        first_face: u32,
        data: &AtlasData<'_>,
        planar: &PlanarCharts,
    ) -> f32 {
        let mut area = chart.area;
        let mut face = first_face;
        loop {
            area += data.face_areas[face as usize];
            face = planar.next_region_face[face as usize];
            if face == first_face {
                break;
            }
        }
        area
    }

    fn compute_boundary_length(
        &self,
        chart: &ClusterChart,
        first_face: u32,
        data: &AtlasData<'_>,
        planar: &PlanarCharts,
    ) -> f32 {
        let mut bl = chart.boundary_length;
        let planar_rid = planar.face_to_region_id[first_face as usize];
        let mut face = first_face;
        loop {
            for re in 0..3_u32 {
                let edge = face * 3 + re;
                let el = data.edge_lengths[edge as usize];
                let oedge = data.mesh.opposite_edges[edge as usize];
                if oedge == u32::MAX {
                    bl += el;
                } else {
                    let oface = mesh_edge_face(oedge);
                    if planar.face_to_region_id[oface as usize] != planar_rid {
                        if self.face_charts[oface as usize] == chart.id {
                            bl -= el;
                        } else {
                            bl += el;
                        }
                    }
                }
            }
            face = planar.next_region_face[face as usize];
            if face == first_face {
                break;
            }
        }
        bl.max(0.0_f32)
    }
}

/// Output of `segment::Atlas::compute()`.
pub struct SegmentedChartRef {
    pub faces: Vec<u32>,
    pub basis: XaBasis,
    pub generator_type: ChartGeneratorType,
}

/// Exact port of `xatlas::internal::segment::Atlas`.
pub fn segment_chart_group_mesh(
    mesh: &XaMesh,
    raw_options: &ChartOptions,
) -> Vec<SegmentedChartRef> {
    let options = sanitize_chart_options(raw_options);
    let mut data = AtlasData::compute(mesh, options);
    let original_uv = if options.use_input_mesh_uvs {
        Some(OriginalUvCharts::compute(&mut data))
    } else {
        None
    };
    let planar = PlanarCharts::compute(&mut data);
    let clustered = ClusteredCharts::compute(&mut data, &planar);

    let mut out = Vec::new();
    if let Some(ouv) = original_uv {
        for (i, ch) in ouv.charts.iter().enumerate() {
            out.push(SegmentedChartRef {
                faces: ouv.chart_faces[ch.first_face..ch.first_face + ch.face_count].to_vec(),
                basis: ouv.chart_basis[i],
                generator_type: ChartGeneratorType::OriginalUv,
            });
        }
    }
    for (i, ch) in planar.charts.iter().enumerate() {
        out.push(SegmentedChartRef {
            faces: planar.chart_faces[ch.first_face..ch.first_face + ch.face_count].to_vec(),
            basis: planar.chart_basis[i],
            generator_type: ChartGeneratorType::Planar,
        });
    }
    for ch in clustered.charts.into_iter().flatten() {
        out.push(SegmentedChartRef {
            faces: ch.faces,
            basis: ch.basis,
            generator_type: ChartGeneratorType::Clustered,
        });
    }
    out
}
