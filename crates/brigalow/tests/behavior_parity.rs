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
        let sp = libm::sinf(phi);
        let cp = libm::cosf(phi);
        for u in 0..=seg_u {
            let theta = 2.0 * core::f32::consts::PI * (u as f32) / (seg_u as f32);
            pos.push(sp * libm::cosf(theta));
            pos.push(cp);
            pos.push(sp * libm::sinf(theta));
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
            // Upstream xatlas aligns padded atlas extents (`width + 2*padding`) to 4-texel blocks.
            prop_assert_eq!((atlas.width() + 2 * pad) % 4, 0);
            prop_assert_eq!((atlas.height() + 2 * pad) % 4, 0);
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

#[test]
#[allow(clippy::too_many_lines)]
fn curved_shapes_match_upstream_xatlas_chart_counts_and_low_stretch() {
    use core::f32::consts::PI;
    struct ShapeCase<'a> {
        name: &'a str,
        pos: &'a [f32],
        idx: &'a [u32],
        expected_charts: u32,
        expected_verts: usize,
    }

    let compute_l2_stretch = |pos: &[f32], atlas: &Atlas| -> (f64, usize) {
        let m = &atlas.meshes()[0];
        let mut num = 0.0_f64;
        let mut geom_sum = 0.0_f64;
        let mut param_sum = 0.0_f64;
        let mut degen = 0_usize;
        for tri in m.indices.chunks_exact(3) {
            let v = [
                &m.vertices[tri[0] as usize],
                &m.vertices[tri[1] as usize],
                &m.vertices[tri[2] as usize],
            ];
            let p = [0, 1, 2].map(|k| {
                let x = (v[k].xref as usize) * 3;
                [
                    f64::from(pos[x]),
                    f64::from(pos[x + 1]),
                    f64::from(pos[x + 2]),
                ]
            });
            let uv = [0, 1, 2].map(|k| [f64::from(v[k].uv[0]), f64::from(v[k].uv[1])]);
            let e1 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
            let e2 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
            let cr = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let area3d = 0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
            if area3d <= 1.0e-12 {
                continue;
            }
            let two_a = (uv[1][0] - uv[0][0]) * (uv[2][1] - uv[0][1])
                - (uv[2][0] - uv[0][0]) * (uv[1][1] - uv[0][1]);
            let area2d = 0.5 * two_a.abs();
            if area2d <= 1.0e-12 {
                degen += 1;
                continue;
            }
            let inv = 1.0 / two_a;
            let ds = [
                (p[0][0] * (uv[1][1] - uv[2][1])
                    + p[1][0] * (uv[2][1] - uv[0][1])
                    + p[2][0] * (uv[0][1] - uv[1][1]))
                    * inv,
                (p[0][1] * (uv[1][1] - uv[2][1])
                    + p[1][1] * (uv[2][1] - uv[0][1])
                    + p[2][1] * (uv[0][1] - uv[1][1]))
                    * inv,
                (p[0][2] * (uv[1][1] - uv[2][1])
                    + p[1][2] * (uv[2][1] - uv[0][1])
                    + p[2][2] * (uv[0][1] - uv[1][1]))
                    * inv,
            ];
            let dt = [
                (p[0][0] * (uv[2][0] - uv[1][0])
                    + p[1][0] * (uv[0][0] - uv[2][0])
                    + p[2][0] * (uv[1][0] - uv[0][0]))
                    * inv,
                (p[0][1] * (uv[2][0] - uv[1][0])
                    + p[1][1] * (uv[0][0] - uv[2][0])
                    + p[2][1] * (uv[1][0] - uv[0][0]))
                    * inv,
                (p[0][2] * (uv[2][0] - uv[1][0])
                    + p[1][2] * (uv[0][0] - uv[2][0])
                    + p[2][2] * (uv[1][0] - uv[0][0]))
                    * inv,
            ];
            let a = ds[0] * ds[0] + ds[1] * ds[1] + ds[2] * ds[2];
            let c = dt[0] * dt[0] + dt[1] * dt[1] + dt[2] * dt[2];
            num += f64::midpoint(a, c) * area3d;
            geom_sum += area3d;
            param_sum += area2d;
        }
        let l2 = (num / geom_sum).sqrt() * (param_sum / geom_sum).sqrt();
        (l2, degen)
    };

    // 1. Open cylinder (16 slices, height 2.0): exact 4 charts, 40 vertices matching upstream xatlas
    let mut cyl_pos = Vec::new();
    let mut cyl_idx = Vec::new();
    let slices = 16_u32;
    for ring in 0..2_u32 {
        let y = (ring as f32) * 2.0;
        for s in 0..slices {
            let a = 2.0 * PI * (s as f32) / (slices as f32);
            cyl_pos.extend_from_slice(&[libm::cosf(a), y, libm::sinf(a)]);
        }
    }
    for s in 0..slices {
        let n = (s + 1) % slices;
        cyl_idx.extend_from_slice(&[s, n, slices + n, s, slices + n, slices + s]);
    }

    // 2. Sphere (16x10): exact chart/vertex counts matching upstream xatlas
    let (sph_pos, sph_idx) = uv_sphere_mesh(16, 10);

    // 3. Hilly heightfield (10x10): exact 1 chart, 121 vertices matching upstream xatlas
    let mut hill_pos = Vec::new();
    let mut hill_idx = Vec::new();
    let (hnx, hnz) = (10_u32, 10_u32);
    for z in 0..=hnz {
        for x in 0..=hnx {
            let fx = ((x as f32) / (hnx as f32)) * 6.0 - 3.0;
            let fz = ((z as f32) / (hnz as f32)) * 6.0 - 3.0;
            let fy = 0.85 * libm::sinf(fx * 1.1) * libm::cosf(fz * 0.9)
                + 0.45 * libm::cosf(fx * 0.7 + fz * 1.2)
                + 0.25 * libm::sinf(fx * 2.0 - fz * 1.5);
            hill_pos.extend_from_slice(&[fx, fy, fz]);
        }
    }
    let hstride = hnx + 1;
    for z in 0..hnz {
        for x in 0..hnx {
            let i0 = z * hstride + x;
            let i1 = i0 + 1;
            let i2 = i0 + hstride;
            let i3 = i2 + 1;
            hill_idx.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }

    // 4. Torus (16x12, R=1.5, r=0.5): exact chart/vertex counts matching upstream xatlas
    let mut tor_pos = Vec::new();
    let mut tor_idx = Vec::new();
    let (seg_u, seg_v) = (16_u32, 12_u32);
    for v in 0..seg_v {
        let phi = 2.0 * PI * (v as f32) / (seg_v as f32);
        let (cp, sp) = (libm::cosf(phi), libm::sinf(phi));
        for u in 0..seg_u {
            let theta = 2.0 * PI * (u as f32) / (seg_u as f32);
            let rad = 1.5 + 0.5 * cp;
            tor_pos.extend_from_slice(&[
                rad * libm::cosf(theta),
                0.5 * sp,
                rad * libm::sinf(theta),
            ]);
        }
    }
    for v in 0..seg_v {
        let vn = (v + 1) % seg_v;
        for u in 0..seg_u {
            let un = (u + 1) % seg_u;
            let i0 = v * seg_u + u;
            let i1 = v * seg_u + un;
            let i2 = vn * seg_u + u;
            let i3 = vn * seg_u + un;
            tor_idx.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
        }
    }

    let cases = [
        ShapeCase {
            name: "Cylinder",
            pos: &cyl_pos,
            idx: &cyl_idx,
            expected_charts: 4,
            expected_verts: 40,
        },
        ShapeCase {
            name: "Sphere",
            pos: &sph_pos,
            idx: &sph_idx,
            expected_charts: 16,
            expected_verts: 263,
        },
        ShapeCase {
            name: "Hilly",
            pos: &hill_pos,
            idx: &hill_idx,
            expected_charts: 1,
            expected_verts: 121,
        },
        ShapeCase {
            name: "Torus",
            pos: &tor_pos,
            idx: &tor_idx,
            expected_charts: 8,
            expected_verts: 272,
        },
    ];

    let po = PackOptions {
        padding: 1,
        ..PackOptions::default()
    };
    for c in cases {
        let mut atlas = Atlas::new();
        atlas
            .add_mesh(&MeshDecl::from_positions_and_indices(c.pos, c.idx))
            .expect(c.name);
        atlas.generate(&ChartOptions::default(), &po);
        assert_eq!(
            atlas.chart_count(),
            c.expected_charts,
            "{} chart count",
            c.name
        );
        assert_eq!(
            atlas.meshes()[0].vertices.len(),
            c.expected_verts,
            "{} output vertex count",
            c.name
        );
        let (l2, degen) = compute_l2_stretch(c.pos, &atlas);
        assert_eq!(degen, 0, "{} degenerate UV triangles", c.name);
        assert!(l2 <= 1.05, "{} L2 stretch {l2} > 1.05", c.name);
    }
}
