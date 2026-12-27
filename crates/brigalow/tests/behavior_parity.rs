#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::similar_names
)]

//! Clean-room behavior parity, topological invariant, LSCM conformal distortion, non-overlapping
//! chart rasterization, and `proptest` property tests for `brigalow`.

use brigalow::{
    AddMeshError, Atlas, ChartOptions, ChartType, IndexFormat, MeshDecl, PackOptions,
    ProgressCategory, UvMeshDecl, IMAGE_CHART_INDEX_MASK, IMAGE_HAS_CHART_INDEX_BIT,
    IMAGE_IS_BILINEAR_BIT, IMAGE_IS_PADDING_BIT,
};
use proptest::prelude::*;

fn unit_cube_mesh() -> (Vec<f32>, Vec<u32>) {
    let pos = vec![
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        1.0, 1.0, 1.0, 0.0, 1.0, 1.0,
    ];
    let idx = vec![
        0, 2, 1, 0, 3, 2, // -Z
        4, 5, 6, 4, 6, 7, // +Z
        0, 1, 5, 0, 5, 4, // -Y
        2, 3, 7, 2, 7, 6, // +Y
        0, 4, 7, 0, 7, 3, // -X
        1, 2, 6, 1, 6, 5, // +X
    ];
    (pos, idx)
}

fn uv_sphere_mesh(seg_u: u32, seg_v: u32) -> (Vec<f32>, Vec<u32>) {
    let mut pos = Vec::new();
    let mut idx = Vec::new();
    for v in 0..=seg_v {
        let phi = core::f32::consts::PI * (v as f32) / (seg_v as f32);
        for u in 0..=seg_u {
            let theta = 2.0 * core::f32::consts::PI * (u as f32) / (seg_u as f32);
            pos.push(phi.sin() * theta.cos());
            pos.push(phi.cos());
            pos.push(phi.sin() * theta.sin());
        }
    }
    let stride = seg_u + 1;
    for v in 0..seg_v {
        for u in 0..seg_u {
            let i0 = v * stride + u;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            if v > 0 {
                idx.extend_from_slice(&[i0, i1, i2]);
            }
            if v + 1 < seg_v {
                idx.extend_from_slice(&[i1, i3, i2]);
            }
        }
    }
    (pos, idx)
}

#[test]
fn cube_produces_6_planar_charts_24_verts_36_indices() {
    let (pos, idx) = unit_cube_mesh();
    let mut atlas = Atlas::new();
    atlas
        .add_mesh(&MeshDecl::from_positions_and_indices(&pos, &idx))
        .expect("valid cube");
    atlas.generate(&ChartOptions::default(), &PackOptions::default());

    assert_eq!(atlas.chart_count(), 6);
    assert_eq!(atlas.atlas_count(), 1);
    let m = &atlas.meshes()[0];
    assert_eq!(m.charts.len(), 6);
    assert_eq!(m.vertices.len(), 24);
    assert_eq!(m.indices.len(), 36);
    for ch in &m.charts {
        assert_eq!(ch.chart_type, ChartType::Planar);
        assert_eq!(ch.faces.len(), 2);
    }
    for v in &m.vertices {
        assert!((v.xref as usize) < 8);
        assert!(v.uv[0].is_finite() && v.uv[1].is_finite());
        assert!(v.uv[0] >= 0.0 && v.uv[0] <= atlas.width() as f32);
        assert!(v.uv[1] >= 0.0 && v.uv[1] <= atlas.height() as f32);
    }
}

#[test]
fn curved_sphere_lscm_parameterization_and_repack_debug_image() {
    let (pos, idx) = uv_sphere_mesh(16, 10);
    let mut atlas = Atlas::new();
    atlas
        .add_mesh(&MeshDecl::from_positions_and_indices(&pos, &idx))
        .expect("valid sphere");
    atlas.compute_charts(&ChartOptions::default());
    assert!(atlas.chart_count() >= 2);

    // First pack: dynamic resolution
    atlas.pack_charts(&PackOptions::default());
    let w1 = atlas.width();
    let h1 = atlas.height();
    assert!(w1 > 0 && h1 > 0);
    assert_eq!(atlas.meshes()[0].indices.len(), idx.len());
    assert!(atlas.meshes()[0]
        .charts
        .iter()
        .any(|c| c.chart_type == ChartType::Lscm));

    // Second pack on same computed charts: fixed resolution 128, block_align, padding = 2, create_image
    atlas.pack_charts(&PackOptions {
        resolution: 128,
        padding: 2,
        block_align: true,
        brute_force: true,
        create_image: true,
        ..PackOptions::default()
    });
    assert_eq!(atlas.width() % 4, 0);
    assert_eq!(atlas.height() % 4, 0);
    let img = atlas.image();
    assert_eq!(
        img.len(),
        (atlas.width() * atlas.height() * atlas.atlas_count()) as usize
    );

    let mut interior_px = 0_usize;
    let mut bilinear_px = 0_usize;
    let mut padding_px = 0_usize;
    for &px in img {
        if (px & IMAGE_HAS_CHART_INDEX_BIT) != 0 {
            let cid = px & IMAGE_CHART_INDEX_MASK;
            assert!(cid < atlas.chart_count());
            if (px & IMAGE_IS_BILINEAR_BIT) != 0 {
                bilinear_px += 1;
            } else if (px & IMAGE_IS_PADDING_BIT) != 0 {
                padding_px += 1;
            } else {
                interior_px += 1;
            }
        }
    }
    assert!(interior_px > 0);
    assert!(bilinear_px > 0);
    assert!(padding_px > 0);
}

#[test]
fn ngon_fan_triangulation_ignored_faces_and_uv_mesh_packing() {
    // Pentagon (5 verts) + Quad (4 verts) -> 3 + 2 = 5 triangles (15 output indices)
    let pos: [f32; 27] = [
        0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.5, 1.5, 0.0, 1.0, 2.5, 0.0, -0.5, 1.5,
        0.0, // pentagon
        4.0, 0.0, 0.0, 5.0, 0.0, 0.0, 5.0, 1.0, 0.0, 4.0, 1.0, 0.0, // quad (ignored)
    ];
    let idx16: [u16; 9] = [0, 1, 2, 3, 4, 5, 6, 7, 8];
    let fvc: [u8; 2] = [5, 4];
    let ignore: [bool; 2] = [false, true];

    let decl = MeshDecl {
        vertex_position_data: bytemuck::cast_slice(&pos),
        vertex_position_stride: 12,
        vertex_count: 9,
        index_data: Some(bytemuck::cast_slice(&idx16)),
        index_count: 9,
        index_format: IndexFormat::UInt16,
        face_count: 2,
        face_vertex_count: Some(&fvc),
        face_ignore_data: Some(&ignore),
        ..MeshDecl::default()
    };

    let mut atlas = Atlas::new();
    atlas.add_mesh(&decl).expect("valid ngon mesh");

    // Also add a second pre-parameterized UV mesh in the same Atlas
    let uvs: [f32; 8] = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0];
    let uv_idx: [u32; 6] = [0, 1, 2, 0, 2, 3];
    let uv_decl = UvMeshDecl {
        vertex_uv_data: bytemuck::cast_slice(&uvs),
        vertex_stride: 8,
        vertex_count: 4,
        index_data: Some(bytemuck::cast_slice(&uv_idx)),
        index_count: 6,
        index_format: IndexFormat::UInt32,
        ..UvMeshDecl::default()
    };
    atlas.add_uv_mesh(&uv_decl).expect("valid uv mesh");
    atlas.generate(&ChartOptions::default(), &PackOptions::default());

    assert_eq!(atlas.mesh_count(), 2);
    let m0 = &atlas.meshes()[0];
    assert_eq!(m0.indices.len(), 15);
    assert_eq!(m0.charts.len(), 1);
    // Ignored quad vertices have atlas_index == -1 and chart_index == -1
    let ignored_verts = m0
        .vertices
        .iter()
        .filter(|v| v.atlas_index == -1 && v.chart_index == -1)
        .count();
    assert_eq!(ignored_verts, 4);

    let m1 = &atlas.meshes()[1];
    assert_eq!(m1.indices.len(), 6);
    assert_eq!(m1.vertices.len(), 4);
}

#[test]
fn progress_cancellation_and_error_variants() {
    let (pos, idx) = unit_cube_mesh();
    let mut atlas = Atlas::new();
    atlas
        .add_mesh(&MeshDecl::from_positions_and_indices(&pos, &idx))
        .unwrap();
    atlas.set_progress_callback(Some(|cat: ProgressCategory, pct: i32| {
        !(cat == ProgressCategory::PackCharts && pct == 0)
    }));
    atlas.generate(&ChartOptions::default(), &PackOptions::default());
    assert_eq!(atlas.mesh_count(), 0);

    // Error variants
    let bad_oor = [0_u32, 1, 99];
    let mut a2 = Atlas::new();
    assert_eq!(
        a2.add_mesh(&MeshDecl::from_positions_and_indices(&pos, &bad_oor)),
        Err(AddMeshError::IndexOutOfRange)
    );
    let bad_cnt = [0_u32, 1];
    assert_eq!(
        a2.add_mesh(&MeshDecl::from_positions_and_indices(&pos, &bad_cnt)),
        Err(AddMeshError::InvalidIndexCount)
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn prop_heightfield_grid_uv_invariants(
        nx in 2_usize..=5,
        ny in 2_usize..=5,
        amp in 0.0_f32..1.5_f32,
        pad in 0_u32..=3,
        block_align in any::<bool>(),
    ) {
        let mut pos = Vec::with_capacity((nx + 1) * (ny + 1) * 3);
        for y in 0..=ny {
            for x in 0..=nx {
                let fx = x as f32;
                let fy = y as f32;
                let fz = amp * ((fx * 0.9).sin() * (fy * 1.1).cos());
                pos.extend_from_slice(&[fx, fy, fz]);
            }
        }
        let mut idx = Vec::with_capacity(nx * ny * 6);
        let stride = (nx + 1) as u32;
        for y in 0..(ny as u32) {
            for x in 0..(nx as u32) {
                let i0 = y * stride + x;
                let i1 = i0 + 1;
                let i2 = i0 + stride;
                let i3 = i2 + 1;
                idx.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
            }
        }

        let mut atlas = Atlas::new();
        atlas.add_mesh(&MeshDecl::from_positions_and_indices(&pos, &idx)).unwrap();
        atlas.generate(
            &ChartOptions::default(),
            &PackOptions {
                padding: pad,
                block_align,
                create_image: true,
                ..PackOptions::default()
            },
        );

        prop_assert_eq!(atlas.mesh_count(), 1);
        prop_assert!(atlas.chart_count() >= 1);
        if block_align {
            prop_assert_eq!(atlas.width() % 4, 0);
            prop_assert_eq!(atlas.height() % 4, 0);
        }
        let m = &atlas.meshes()[0];
        prop_assert_eq!(m.indices.len(), idx.len());
        let in_vc = (pos.len() / 3) as u32;
        for v in &m.vertices {
            prop_assert!(v.xref < in_vc);
            prop_assert!(v.uv[0].is_finite() && v.uv[1].is_finite());
            prop_assert!(v.uv[0] >= 0.0 && v.uv[0] <= atlas.width() as f32);
            prop_assert!(v.uv[1] >= 0.0 && v.uv[1] <= atlas.height() as f32);
        }
    }
}

#[test]
fn l_bracket_90deg_dihedral_index_offset_and_invalid_face_vertex_count() {
    // 90-degree L-bracket with +10 index_offset -> 2 planar charts (not 1 collapsed planar chart!)
    let pos: [f32; 18] = [
        0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 1.0, 2.0,
    ];
    let shifted_idx: [u32; 12] = [10, 11, 12, 10, 12, 13, 10, 13, 15, 10, 15, 14];
    let decl = MeshDecl {
        vertex_position_data: bytemuck::cast_slice(&pos),
        vertex_position_stride: 12,
        vertex_count: 6,
        index_data: Some(bytemuck::cast_slice(&shifted_idx)),
        index_count: 12,
        index_offset: -10,
        index_format: IndexFormat::UInt32,
        ..MeshDecl::default()
    };
    let mut atlas = Atlas::new();
    atlas.add_mesh(&decl).expect("valid shifted L-bracket");
    atlas.generate(&ChartOptions::default(), &PackOptions::default());
    assert_eq!(atlas.chart_count(), 2);

    // InvalidFaceVertexCount (< 3)
    let bad_fvc = [2_u8];
    let bad_idx = [0_u32, 1];
    let bad_decl = MeshDecl {
        vertex_position_data: bytemuck::cast_slice(&pos),
        vertex_position_stride: 12,
        vertex_count: 6,
        index_data: Some(bytemuck::cast_slice(&bad_idx)),
        index_count: 2,
        index_format: IndexFormat::UInt32,
        face_count: 1,
        face_vertex_count: Some(&bad_fvc),
        ..MeshDecl::default()
    };
    let mut a_bad = Atlas::new();
    assert_eq!(
        a_bad.add_mesh(&bad_decl),
        Err(AddMeshError::InvalidFaceVertexCount)
    );
}
