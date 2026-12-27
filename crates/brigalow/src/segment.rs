//! Stage 2: Connected-component planar fast-path and Euler-disk-preserving Lloyd-Dijkstra
//! proxy chart segmentation.

use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;
use glam::Vec3;
use hashbrown::{HashMap, HashSet};
use rustc_hash::FxBuildHasher;

use crate::mesh::{InternalMesh, INVALID_INDEX};
use crate::types::{ChartOptions, ChartType};

#[derive(Clone, Debug)]
pub(crate) struct SegmentedChart {
    pub mesh_index: usize,
    pub material: u32,
    pub faces: Vec<u32>,
    pub initial_type: ChartType,
    pub proxy_normal: Vec3,
}

pub(crate) fn append_uv_mesh_flat_charts(
    mesh_index: usize,
    mesh: &InternalMesh,
    out_charts: &mut Vec<crate::param::FlatParamChart>,
    out_faces: &mut Vec<u32>,
    out_face_uvs: &mut Vec<[glam::Vec2; 3]>,
) {
    let num_tris = mesh.num_tris();
    if num_tris == 0 {
        return;
    }
    let uvs = mesh.input_uvs.as_deref().unwrap_or(&[]);
    out_faces.reserve(num_tris);
    out_face_uvs.reserve(num_tris);
    let mut visited = vec![false; num_tris];
    let mut bfs = VecDeque::new();

    for start_t in 0..num_tris {
        if visited[start_t] || mesh.tri_ignored[start_t] {
            continue;
        }
        #[allow(clippy::cast_possible_truncation)]
        let face_start = out_faces.len() as u32;
        let mat = mesh.tri_material[start_t];
        let mut area_2d = 0.0_f32;
        visited[start_t] = true;
        bfs.push_back(start_t);
        while let Some(t) = bfs.pop_front() {
            #[allow(clippy::cast_possible_truncation)]
            out_faces.push(t as u32);
            let [a, b, c] = mesh.tri_orig_verts[t];
            let ua = uvs.get(a as usize).copied().unwrap_or(glam::Vec2::ZERO);
            let ub = uvs.get(b as usize).copied().unwrap_or(glam::Vec2::ZERO);
            let uc = uvs.get(c as usize).copied().unwrap_or(glam::Vec2::ZERO);
            area_2d += 0.5 * ((ub.x - ua.x) * (uc.y - ua.y) - (ub.y - ua.y) * (uc.x - ua.x)).abs();
            out_face_uvs.push([ua, ub, uc]);

            for e in 0..3 {
                let twin = mesh.halfedge_twin[t * 3 + e];
                if twin != INVALID_INDEX {
                    let nb_t = (twin / 3) as usize;
                    if !visited[nb_t] && !mesh.tri_ignored[nb_t] {
                        visited[nb_t] = true;
                        bfs.push_back(nb_t);
                    }
                }
            }
        }
        #[allow(clippy::cast_possible_truncation)]
        let face_len = (out_faces.len() as u32) - face_start;
        #[allow(clippy::cast_possible_truncation)]
        out_charts.push(crate::param::FlatParamChart {
            mesh_index: mesh_index as u32,
            material: mat,
            chart_type: ChartType::Planar,
            face_start,
            face_len,
            parametric_area_2d: area_2d.max(1.0e-6),
        });
    }
}

pub(crate) fn segment_mesh_charts(
    mesh_index: usize,
    mesh: &InternalMesh,
    options: &ChartOptions,
) -> Vec<SegmentedChart> {
    let num_tris = mesh.num_tris();
    if num_tris == 0 {
        return Vec::new();
    }

    // Extract manifold connected components of active triangles
    let mut visited = vec![false; num_tris];
    let mut out_charts = Vec::new();
    let mut bfs = VecDeque::new();

    for start_t in 0..num_tris {
        if visited[start_t] || mesh.tri_ignored[start_t] {
            continue;
        }
        let mut comp = Vec::new();
        visited[start_t] = true;
        bfs.push_back(start_t);
        while let Some(t) = bfs.pop_front() {
            #[allow(clippy::cast_possible_truncation)]
            comp.push(t as u32);
            for e in 0..3 {
                let twin = mesh.halfedge_twin[t * 3 + e];
                if twin != INVALID_INDEX {
                    let nb_t = (twin / 3) as usize;
                    if !visited[nb_t] && !mesh.tri_ignored[nb_t] {
                        visited[nb_t] = true;
                        bfs.push_back(nb_t);
                    }
                }
            }
        }

        if mesh.is_uv_mesh {
            let mat = mesh.tri_material[comp[0] as usize];
            out_charts.push(SegmentedChart {
                mesh_index,
                material: mat,
                faces: comp,
                initial_type: ChartType::Planar,
                proxy_normal: Vec3::Z,
            });
            continue;
        }

        // Check coplanar fast-path
        if let Some(planar_normal) = check_coplanar_component(mesh, &comp, options) {
            if is_topological_disk(mesh, &comp) {
                let mat = mesh.tri_material[comp[0] as usize];
                out_charts.push(SegmentedChart {
                    mesh_index,
                    material: mat,
                    faces: comp,
                    initial_type: ChartType::Planar,
                    proxy_normal: planar_normal,
                });
                continue;
            }
        }

        // Multi-chart Lloyd-Dijkstra proxy segmentation preserving disk topology
        let sub_charts = grow_proxy_disk_charts(mesh_index, mesh, &comp, options);
        out_charts.extend(sub_charts);
    }

    out_charts
}

fn check_coplanar_component(
    mesh: &InternalMesh,
    comp: &[u32],
    options: &ChartOptions,
) -> Option<Vec3> {
    let mut weighted_normal = Vec3::ZERO;
    let mut total_area = 0.0_f32;
    for &f in comp {
        let idx = f as usize;
        let a = mesh.tri_areas[idx];
        weighted_normal += mesh.tri_normals[idx] * a;
        total_area += a;
    }
    if options.max_chart_area.is_finite()
        && options.max_chart_area > 0.0
        && total_area > options.max_chart_area
    {
        return None;
    }
    let avg_n = weighted_normal.normalize_or_zero();
    if avg_n.length_squared() < 0.5 {
        return None;
    }
    for &f in comp {
        if 1.0 - mesh.tri_normals[f as usize].dot(avg_n) > 1.0e-4 {
            return None;
        }
    }
    if options.max_boundary_length.is_finite() && options.max_boundary_length > 0.0 {
        let perim = compute_subset_perimeter(mesh, comp);
        if perim > options.max_boundary_length {
            return None;
        }
    }
    Some(avg_n)
}

fn compute_subset_perimeter(mesh: &InternalMesh, faces: &[u32]) -> f32 {
    let set: HashSet<u32, FxBuildHasher> = faces.iter().copied().collect();
    let mut perim = 0.0_f32;
    for &f in faces {
        let t = f as usize;
        let orig = mesh.tri_orig_verts[t];
        for e in 0..3 {
            let twin = mesh.halfedge_twin[t * 3 + e];
            let on_boundary = twin == INVALID_INDEX || !set.contains(&(twin / 3));
            if on_boundary {
                let p0 = mesh.positions[orig[e] as usize];
                let p1 = mesh.positions[orig[(e + 1) % 3] as usize];
                perim += p0.distance(p1);
            }
        }
    }
    perim
}

/// Checks manifold connectedness, single non-pinched boundary cycle, and Euler characteristic `V - E + F == 1`.
pub(crate) fn is_topological_disk(mesh: &InternalMesh, faces: &[u32]) -> bool {
    if faces.is_empty() {
        return false;
    }
    let face_set: HashSet<u32, FxBuildHasher> = faces.iter().copied().collect();
    if face_set.len() != faces.len() {
        return false;
    }

    // 1. Half-edge twin connectedness across `face_set`
    let mut seen_faces: HashSet<u32, FxBuildHasher> =
        HashSet::with_capacity_and_hasher(faces.len(), FxBuildHasher);
    let mut queue = VecDeque::with_capacity(faces.len());
    seen_faces.insert(faces[0]);
    queue.push_back(faces[0]);
    while let Some(f) = queue.pop_front() {
        let t = f as usize;
        for e in 0..3 {
            let twin = mesh.halfedge_twin[t * 3 + e];
            if twin != INVALID_INDEX {
                let nb = twin / 3;
                if face_set.contains(&nb) && seen_faces.insert(nb) {
                    queue.push_back(nb);
                }
            }
        }
    }
    if seen_faces.len() != faces.len() {
        return false;
    }

    // 2. Collect welded vertices, internal twin count, and directed boundary half-edges
    let mut verts: HashSet<u32, FxBuildHasher> =
        HashSet::with_capacity_and_hasher(faces.len() * 2, FxBuildHasher);
    let mut boundary_next: HashMap<u32, u32, FxBuildHasher> =
        HashMap::with_capacity_and_hasher(faces.len() + 3, FxBuildHasher);
    let mut start_boundary_vert: Option<u32> = None;
    let mut internal_twins = 0_usize;
    let mut boundary_edges = 0_usize;

    for &f in faces {
        let t = f as usize;
        let wv = mesh.tri_weld_verts[t];
        for &v in &wv {
            verts.insert(v);
        }
        for e in 0..3 {
            let twin = mesh.halfedge_twin[t * 3 + e];
            if twin != INVALID_INDEX && face_set.contains(&(twin / 3)) {
                internal_twins += 1;
            } else {
                boundary_edges += 1;
                let u = wv[e];
                let v = wv[(e + 1) % 3];
                if start_boundary_vert.is_none() {
                    start_boundary_vert = Some(u);
                }
                // Any boundary vertex with out-degree > 1 is a non-manifold pinch (figure-8 bowtie)
                if boundary_next.insert(u, v).is_some() {
                    return false;
                }
            }
        }
    }
    if boundary_edges < 3 || boundary_next.len() != boundary_edges {
        return false;
    }

    // 3. Walk single closed boundary loop and verify it visits all `boundary_edges` edges
    let Some(start_u) = start_boundary_vert else {
        return false;
    };
    let mut cur = start_u;
    for step in 0..boundary_edges {
        let Some(&nxt) = boundary_next.get(&cur) else {
            return false;
        };
        cur = nxt;
        if cur == start_u && step + 1 < boundary_edges {
            return false;
        }
    }
    if cur != start_u {
        return false;
    }

    // Total distinct mesh edges inside chart = internal_twins / 2 + boundary_edges
    let num_v = verts.len();
    let num_e = (internal_twins / 2) + boundary_edges;
    let num_f = faces.len();
    // Euler characteristic V - E + F == 1
    (num_v + num_f) == (num_e + 1)
}

#[allow(clippy::too_many_lines)]
fn grow_proxy_disk_charts(
    mesh_index: usize,
    mesh: &InternalMesh,
    comp: &[u32],
    options: &ChartOptions,
) -> Vec<SegmentedChart> {
    let comp_set: HashSet<u32, FxBuildHasher> = comp.iter().copied().collect();
    let mut assigned: HashSet<u32, FxBuildHasher> =
        HashSet::with_capacity_and_hasher(comp.len(), FxBuildHasher);
    let mut charts = Vec::new();
    let sanitized = SanitizedWeights::from_options(options);
    let max_cost = sanitized.max_cost;

    for &seed_candidate in comp {
        if assigned.contains(&seed_candidate) {
            continue;
        }

        // Optional Lloyd seed recentering (`max_iterations >= 2` picks most central face after trial growth)
        let mut seed = seed_candidate;
        let iters = options.max_iterations.clamp(1, 4);
        let mut grown_faces = Vec::new();
        let mut chart_normal = mesh.tri_normals[seed as usize];

        for iter in 0..iters {
            let mut cur_faces: Vec<u32> = vec![seed];
            let mut cur_face_set: HashSet<u32, FxBuildHasher> =
                HashSet::with_capacity_and_hasher(64, FxBuildHasher);
            cur_face_set.insert(seed);

            let mut cur_weld_verts: HashSet<u32, FxBuildHasher> =
                HashSet::with_capacity_and_hasher(64, FxBuildHasher);
            for &wv in &mesh.tri_weld_verts[seed as usize] {
                cur_weld_verts.insert(wv);
            }

            let mut weighted_n = mesh.tri_normals[seed as usize] * mesh.tri_areas[seed as usize];
            let mut chart_area = mesh.tri_areas[seed as usize];
            let mut chart_perim = triangle_perimeter(mesh, seed as usize);

            // Candidate pool around current chart boundary
            let mut frontier: Vec<u32> = Vec::new();
            push_unassigned_neighbors(
                mesh,
                seed,
                &comp_set,
                &assigned,
                &cur_face_set,
                &mut frontier,
            );

            while !frontier.is_empty() {
                let proxy_n = weighted_n.normalize_or_zero();
                let mut best_pos: Option<usize> = None;
                let mut best_cost = f32::INFINITY;
                let mut best_delta_perim = 0.0_f32;

                // Evaluate frontier in deterministic order
                let mut idx = 0;
                while idx < frontier.len() {
                    let cand = frontier[idx];
                    if assigned.contains(&cand) || cur_face_set.contains(&cand) {
                        frontier.swap_remove(idx);
                        continue;
                    }
                    if let Some((cost, delta_perim)) = evaluate_disk_candidate(
                        mesh,
                        cand,
                        proxy_n,
                        chart_area,
                        chart_perim,
                        &cur_face_set,
                        &cur_weld_verts,
                        &sanitized,
                        max_cost,
                    ) {
                        if cost < best_cost
                            || ((cost - best_cost).abs() <= 1.0e-7
                                && cand < frontier[best_pos.unwrap_or(idx)])
                        {
                            best_cost = cost;
                            best_pos = Some(idx);
                            best_delta_perim = delta_perim;
                        }
                    }
                    idx += 1;
                }

                let Some(win_idx) = best_pos else {
                    break;
                };
                let chosen = frontier.swap_remove(win_idx);
                cur_faces.push(chosen);
                cur_face_set.insert(chosen);
                for &wv in &mesh.tri_weld_verts[chosen as usize] {
                    cur_weld_verts.insert(wv);
                }
                let fa = mesh.tri_areas[chosen as usize];
                chart_area += fa;
                chart_perim = (chart_perim + best_delta_perim).max(1.0e-6);
                weighted_n += mesh.tri_normals[chosen as usize] * fa;
                push_unassigned_neighbors(
                    mesh,
                    chosen,
                    &comp_set,
                    &assigned,
                    &cur_face_set,
                    &mut frontier,
                );
            }

            chart_normal = weighted_n.normalize_or_zero();
            if iter + 1 < iters && cur_faces.len() > 2 {
                // Re-seed with face whose normal & centroid best match the grown chart
                let mut centroid = Vec3::ZERO;
                for &f in &cur_faces {
                    centroid += triangle_centroid(mesh, f as usize);
                }
                #[allow(clippy::cast_precision_loss)]
                {
                    centroid /= cur_faces.len() as f32;
                }
                let mut best_seed = seed;
                let mut best_score = f32::INFINITY;
                for &f in &cur_faces {
                    let dist = triangle_centroid(mesh, f as usize).distance_squared(centroid);
                    let ndev = 1.0 - mesh.tri_normals[f as usize].dot(chart_normal);
                    let sc = dist + ndev;
                    if sc < best_score {
                        best_score = sc;
                        best_seed = f;
                    }
                }
                seed = best_seed;
            }
            grown_faces = cur_faces;
        }

        for &f in &grown_faces {
            assigned.insert(f);
        }

        let is_coplanar = grown_faces
            .iter()
            .all(|&f| 1.0 - mesh.tri_normals[f as usize].dot(chart_normal) <= 1.0e-4);
        let ctype = if is_coplanar {
            ChartType::Planar
        } else {
            ChartType::Lscm
        };
        let mat = mesh.tri_material[grown_faces[0] as usize];
        charts.push(SegmentedChart {
            mesh_index,
            material: mat,
            faces: grown_faces,
            initial_type: ctype,
            proxy_normal: chart_normal,
        });
    }

    charts
}

fn push_unassigned_neighbors(
    mesh: &InternalMesh,
    face: u32,
    comp_set: &HashSet<u32, FxBuildHasher>,
    assigned: &HashSet<u32, FxBuildHasher>,
    cur_face_set: &HashSet<u32, FxBuildHasher>,
    frontier: &mut Vec<u32>,
) {
    let t = face as usize;
    for e in 0..3 {
        let twin = mesh.halfedge_twin[t * 3 + e];
        if twin != INVALID_INDEX {
            let nb = twin / 3;
            if comp_set.contains(&nb)
                && !assigned.contains(&nb)
                && !cur_face_set.contains(&nb)
                && !frontier.contains(&nb)
            {
                frontier.push(nb);
            }
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct SanitizedWeights {
    max_chart_area: f32,
    max_boundary_length: f32,
    normal_deviation_weight: f32,
    roundness_weight: f32,
    straightness_weight: f32,
    normal_seam_weight: f32,
    texture_seam_weight: f32,
    max_cost: f32,
}

impl SanitizedWeights {
    #[inline]
    fn clean_weight(w: f32, default: f32) -> f32 {
        if w.is_finite() {
            w.max(0.0)
        } else {
            default
        }
    }

    fn from_options(options: &ChartOptions) -> Self {
        let def = ChartOptions::default();
        Self {
            max_chart_area: if options.max_chart_area.is_finite() && options.max_chart_area > 0.0 {
                options.max_chart_area
            } else {
                0.0
            },
            max_boundary_length: if options.max_boundary_length.is_finite()
                && options.max_boundary_length > 0.0
            {
                options.max_boundary_length
            } else {
                0.0
            },
            normal_deviation_weight: Self::clean_weight(
                options.normal_deviation_weight,
                def.normal_deviation_weight,
            ),
            roundness_weight: Self::clean_weight(options.roundness_weight, def.roundness_weight),
            straightness_weight: Self::clean_weight(
                options.straightness_weight,
                def.straightness_weight,
            ),
            normal_seam_weight: Self::clean_weight(
                options.normal_seam_weight,
                def.normal_seam_weight,
            ),
            texture_seam_weight: Self::clean_weight(
                options.texture_seam_weight,
                def.texture_seam_weight,
            ),
            max_cost: if options.max_cost.is_finite() && options.max_cost > 0.0 {
                options.max_cost
            } else {
                def.max_cost
            },
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_disk_candidate(
    mesh: &InternalMesh,
    cand: u32,
    proxy_n: Vec3,
    chart_area: f32,
    chart_perim: f32,
    cur_face_set: &HashSet<u32, FxBuildHasher>,
    cur_weld_verts: &HashSet<u32, FxBuildHasher>,
    weights: &SanitizedWeights,
    max_cost: f32,
) -> Option<(f32, f32)> {
    let t = cand as usize;
    let cand_area = mesh.tri_areas[t];
    let new_area = chart_area + cand_area;
    if weights.max_chart_area > 0.0 && new_area > weights.max_chart_area {
        return None;
    }

    // Count shared edges with `cur_face_set` and enforce Euler-disk invariant!
    let wv = mesh.tri_weld_verts[t];
    let orig = mesh.tri_orig_verts[t];
    let mut shared_edges = 0_u8;
    let mut shared_mask = [false; 3];
    let mut shared_len = 0.0_f32;
    let mut unshared_len = 0.0_f32;
    let mut seam_penalty = 0.0_f32;

    for e in 0..3 {
        let p0 = mesh.positions[orig[e] as usize];
        let p1 = mesh.positions[orig[(e + 1) % 3] as usize];
        let elen = p0.distance(p1);
        let twin = mesh.halfedge_twin[t * 3 + e];
        if twin != INVALID_INDEX && cur_face_set.contains(&(twin / 3)) {
            shared_edges += 1;
            shared_mask[e] = true;
            shared_len += elen;
            let nb_t = (twin / 3) as usize;
            let nb_e = (twin % 3) as usize;
            let nb_n = mesh.tri_normals[nb_t];
            let dihedral = (1.0 - nb_n.dot(mesh.tri_normals[t])).max(0.0);
            if dihedral > 0.05 {
                seam_penalty += dihedral * 0.25 * weights.normal_seam_weight;
            }
            if weights.texture_seam_weight > 0.0 {
                if let Some(uvs) = mesh.input_uvs.as_deref() {
                    let nb_orig = mesh.tri_orig_verts[nb_t];
                    let uv_a0 = uvs[orig[e] as usize];
                    let uv_a1 = uvs[orig[(e + 1) % 3] as usize];
                    let uv_b0 = uvs[nb_orig[nb_e] as usize];
                    let uv_b1 = uvs[nb_orig[(nb_e + 1) % 3] as usize];
                    if uv_a0.distance_squared(uv_b1) > 1.0e-10
                        || uv_a1.distance_squared(uv_b0) > 1.0e-10
                    {
                        seam_penalty += 0.25 * weights.texture_seam_weight;
                    }
                }
            }
        } else {
            unshared_len += elen;
        }
    }

    // Disk-topology induction rule:
    // - `shared_edges == 1`: opposite vertex MUST NOT already belong to `cur_weld_verts`
    // - `shared_edges == 2`: always preserves disk topology (fills 2-edge boundary notch)
    // - `shared_edges == 0` or `3`: rejected (0 = disconnected, 3 = closes sphere / multi-boundary)
    match shared_edges {
        1 => {
            let shared_e = usize::from(shared_mask[1]) + 2 * usize::from(shared_mask[2]);
            let opp_v = wv[(shared_e + 2) % 3];
            if cur_weld_verts.contains(&opp_v) {
                return None;
            }
        }
        2 => {}
        _ => return None,
    }

    let delta_perim = unshared_len - shared_len;
    let new_perim = (chart_perim + delta_perim).max(1.0e-6);
    if weights.max_boundary_length > 0.0 && new_perim > weights.max_boundary_length {
        return None;
    }

    let normal_dev = (1.0 - proxy_n.dot(mesh.tri_normals[t])).max(0.0);
    let normal_cost = normal_dev * weights.normal_deviation_weight;

    // Isoperimetric roundness penalty: `P^2 / (4 * pi * A) - 1`
    let iso_ratio = (new_perim * new_perim) / (4.0 * core::f32::consts::PI * new_area.max(1.0e-9));
    let roundness_cost = (iso_ratio - 1.0).max(0.0) * weights.roundness_weight * 0.1;

    // Boundary straightness reward when `shared_edges == 2` (`delta_perim < 0`)
    let straight_cost = if delta_perim > 0.0 {
        (delta_perim / (unshared_len + shared_len).max(1.0e-6)) * weights.straightness_weight * 0.02
    } else {
        0.0
    };

    let total_cost = normal_cost + seam_penalty + roundness_cost + straight_cost;
    if !total_cost.is_finite() || total_cost > max_cost {
        return None;
    }
    Some((total_cost, delta_perim))
}

#[inline]
fn triangle_perimeter(mesh: &InternalMesh, t: usize) -> f32 {
    let [a, b, c] = mesh.tri_orig_verts[t];
    let pa = mesh.positions[a as usize];
    let pb = mesh.positions[b as usize];
    let pc = mesh.positions[c as usize];
    pa.distance(pb) + pb.distance(pc) + pc.distance(pa)
}

#[inline]
fn triangle_centroid(mesh: &InternalMesh, t: usize) -> Vec3 {
    let [a, b, c] = mesh.tri_orig_verts[t];
    (mesh.positions[a as usize] + mesh.positions[b as usize] + mesh.positions[c as usize]) / 3.0
}

#[cfg(test)]
mod segment_topology_tests {
    use super::*;
    use crate::types::{IndexFormat, MeshDecl};

    #[test]
    fn topological_disk_rejects_disconnected_and_pinched_bowtie_faces() {
        // 5 vertices forming two triangles sharing ONLY pinch vertex 0 (figure-8 bowtie: V=5, E=6, F=2 => V-E+F = 1!)
        let pos: [[f32; 3]; 7] = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [5.0, 0.0, 0.0],
            [5.0, 1.0, 0.0],
        ];
        // Tri 0: (0,1,2), Tri 1: (0,3,4) [pinched at 0], Tri 2: (5,6,1) [disconnected if paired with Tri 1]
        let idx: [u32; 9] = [0, 1, 2, 0, 3, 4, 5, 6, 2];
        let decl = MeshDecl {
            vertex_position_data: bytemuck::cast_slice(&pos),
            index_data: Some(bytemuck::cast_slice(&idx)),
            vertex_count: 7,
            vertex_position_stride: 12,
            index_count: 9,
            index_format: IndexFormat::UInt32,
            ..MeshDecl::default()
        };
        let imesh = InternalMesh::from_mesh_decl(&decl).expect("valid mesh");
        assert!(is_topological_disk(&imesh, &[0]));
        assert!(
            !is_topological_disk(&imesh, &[0, 1]),
            "figure-8 bowtie pinched at vertex 0 must be rejected"
        );
        assert!(
            !is_topological_disk(&imesh, &[1, 2]),
            "disconnected 2-triangle set must be rejected"
        );
    }
}
