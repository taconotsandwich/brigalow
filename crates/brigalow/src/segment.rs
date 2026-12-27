//! Topological disk verification helper and unit tests (`V - E + F == 1`).

use alloc::collections::VecDeque;
use hashbrown::{HashMap, HashSet};
use rustc_hash::FxBuildHasher;

use crate::mesh::{InternalMesh, INVALID_INDEX};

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
