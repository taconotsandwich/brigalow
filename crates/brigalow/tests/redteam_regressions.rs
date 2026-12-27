//! Adversarial Red-Team Regression Suite for `brigalow` (Stages 1–4).

use brigalow::{
    segments_properly_intersect_2d, AddMeshError, Atlas, ChartOptions, CsrMatrix, IndexFormat,
    MeshDecl, PackOptions, UvMeshDecl,
};

fn unit_quad_mesh_decl<'a>(positions: &'a [[f32; 3]], indices: &'a [u32]) -> MeshDecl<'a> {
    MeshDecl {
        vertex_position_data: bytemuck::cast_slice(positions),
        index_data: Some(bytemuck::cast_slice(indices)),
        vertex_count: u32::try_from(positions.len()).expect("len"),
        vertex_position_stride: 12,
        index_count: u32::try_from(indices.len()).expect("idx"),
        index_format: IndexFormat::UInt32,
        ..MeshDecl::default()
    }
}

#[test]
fn redteam_01_weld_positions_extreme_coords_and_nan_epsilon_do_not_overflow() {
    let positions: [[f32; 3]; 6] = [
        [1.0e18, -1.0e18, 1.0e18],
        [1.0e18 + 1.0e11, 1.0e18, -1.0e18],
        [-1.0e18, 1.0e18, 1.0e18],
        [1.0e30, 0.0, 0.0],
        [0.0, 1.0e30, 0.0],
        [0.0, 0.0, 1.0e30],
    ];
    let indices: [u32; 6] = [0, 1, 2, 3, 4, 5];
    for eps in [1.0e-5_f32, 0.0, -5.0, f32::NAN, f32::INFINITY] {
        let mut decl = unit_quad_mesh_decl(&positions, &indices);
        decl.epsilon = eps;
        let mut atlas = Atlas::new();
        atlas
            .add_mesh(&decl)
            .expect("extreme coords must not panic");
        atlas.generate(&ChartOptions::default(), &PackOptions::default());
        assert!(atlas.width() > 0 && atlas.height() > 0);
    }
}

#[test]
fn redteam_02_zero_vertex_mesh_validates_stride_faces_and_indices() {
    let mut atlas = Atlas::new();
    let bad_stride = MeshDecl {
        vertex_count: 0,
        vertex_position_stride: 4,
        ..MeshDecl::default()
    };
    assert_eq!(atlas.add_mesh(&bad_stride), Err(AddMeshError::Error));

    let bad_faces = MeshDecl {
        vertex_count: 0,
        face_count: 2,
        ..MeshDecl::default()
    };
    assert_eq!(
        atlas.add_mesh(&bad_faces),
        Err(AddMeshError::InvalidFaceVertexCount)
    );

    let bad_indices = MeshDecl {
        vertex_count: 0,
        index_count: 3,
        ..MeshDecl::default()
    };
    assert_eq!(
        atlas.add_mesh(&bad_indices),
        Err(AddMeshError::InvalidIndexCount)
    );

    let bad_uv_stride = UvMeshDecl {
        vertex_count: 0,
        vertex_stride: 4,
        ..UvMeshDecl::default()
    };
    assert_eq!(atlas.add_uv_mesh(&bad_uv_stride), Err(AddMeshError::Error));

    let bad_uv_idx = UvMeshDecl {
        vertex_count: 0,
        index_count: 3,
        ..UvMeshDecl::default()
    };
    assert_eq!(
        atlas.add_uv_mesh(&bad_uv_idx),
        Err(AddMeshError::InvalidIndexCount)
    );
}

#[test]
fn redteam_03_chart_options_nan_and_negative_weights_and_texture_seam_weight() {
    // 2x2 bent saddle so multi-triangle chart growth runs through evaluate_disk_candidate
    let positions: [[f32; 3]; 9] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.1],
        [2.0, 0.0, 0.0],
        [0.0, 1.0, 0.1],
        [1.0, 1.0, 0.4],
        [2.0, 1.0, 0.1],
        [0.0, 2.0, 0.0],
        [1.0, 2.0, 0.1],
        [2.0, 2.0, 0.0],
    ];
    let indices: [u32; 24] = [
        0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4, 3, 4, 7, 3, 7, 6, 4, 5, 8, 4, 8, 7,
    ];
    let decl = unit_quad_mesh_decl(&positions, &indices);

    let mut atlas_nan = Atlas::new();
    atlas_nan.add_mesh(&decl).expect("add");
    let co_nan = ChartOptions {
        normal_deviation_weight: f32::NAN,
        roundness_weight: -100.0,
        straightness_weight: f32::INFINITY,
        normal_seam_weight: f32::NEG_INFINITY,
        texture_seam_weight: f32::NAN,
        max_cost: f32::NAN,
        ..ChartOptions::default()
    };
    atlas_nan.generate(&co_nan, &PackOptions::default());
    // Sanitized NaN/negative weights must NOT shatter an 8-tri gentle patch into 8 separate 1-tri charts
    assert!(
        atlas_nan.chart_count() < 8,
        "NaN weights shattered patch into {} charts",
        atlas_nan.chart_count()
    );
}

#[test]
fn redteam_04_csr_matrix_nan_triplets_and_short_rhs_do_not_panic() {
    let csr = CsrMatrix::from_triplets(
        4,
        &[
            (0, 0, 4.0),
            (1, 1, 4.0),
            (2, 2, 4.0),
            (3, 3, 4.0),
            (0, 1, f64::NAN),
            (1, 2, f64::INFINITY),
            (99, 0, 1.0),
        ],
    );
    assert!(csr.values.iter().all(|v| v.is_finite()));

    // Short `b` and `x` slices must return safely without panicking
    let short_sol = csr.solve_jacobi_pcg(&[1.0, 2.0], 1.0e-6, 50);
    assert_eq!(short_sol, vec![0.0; 4]);
    let nan_sol = csr.solve_jacobi_pcg(&[1.0, f64::NAN, 2.0, 3.0], 1.0e-6, 50);
    assert_eq!(nan_sol, vec![0.0; 4]);

    let mut out = [9.0_f64; 4];
    csr.mul_vec(&[1.0], &mut out);
    assert_eq!(out.map(f64::to_bits), [0.0_f64.to_bits(); 4]);
}

#[test]
fn redteam_05_custom_param_rejects_bowtie_self_intersection_and_handles_huge_uvs() {
    let positions: [[f32; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
    let decl = unit_quad_mesh_decl(&positions, &indices);

    // 1. Self-intersecting / flipped bowtie callback must be rejected in favor of flip-free built-in UVs
    let mut bowtie_cb = |_pos: &[[f32; 3]], uvs: &mut [[f32; 2]], _idx: &[u32]| {
        if uvs.len() >= 4 {
            uvs[0] = [0.0, 0.0];
            uvs[1] = [1.0, 1.0];
            uvs[2] = [1.0, 0.0];
            uvs[3] = [0.0, 1.0];
        }
    };
    let mut atlas = Atlas::new();
    atlas.add_mesh(&decl).expect("add");
    atlas.compute_charts_with_custom_param(&ChartOptions::default(), Some(&mut bowtie_cb));
    atlas.pack_charts(&PackOptions::default());
    let m = &atlas.meshes()[0];
    let edges_a = [
        (
            m.vertices[m.indices[0] as usize].uv,
            m.vertices[m.indices[1] as usize].uv,
        ),
        (
            m.vertices[m.indices[1] as usize].uv,
            m.vertices[m.indices[2] as usize].uv,
        ),
        (
            m.vertices[m.indices[2] as usize].uv,
            m.vertices[m.indices[0] as usize].uv,
        ),
    ];
    let edges_b = [
        (
            m.vertices[m.indices[3] as usize].uv,
            m.vertices[m.indices[4] as usize].uv,
        ),
        (
            m.vertices[m.indices[4] as usize].uv,
            m.vertices[m.indices[5] as usize].uv,
        ),
        (
            m.vertices[m.indices[5] as usize].uv,
            m.vertices[m.indices[3] as usize].uv,
        ),
    ];
    for &(a0, a1) in &edges_a {
        for &(b0, b1) in &edges_b {
            assert!(
                !segments_properly_intersect_2d(a0.into(), a1.into(), b0.into(), b1.into()),
                "self-intersecting custom UVs must be rejected"
            );
        }
    }

    // 2. Valid +/- 1e20 scaled custom UVs must normalize cleanly in f64 without collapsing to (0,0)
    let mut huge_cb = |_pos: &[[f32; 3]], uvs: &mut [[f32; 2]], _idx: &[u32]| {
        for uv in uvs.iter_mut() {
            uv[0] *= 1.0e20;
            uv[1] *= 1.0e20;
        }
    };
    let mut atlas2 = Atlas::new();
    atlas2.add_mesh(&decl).expect("add");
    atlas2.compute_charts_with_custom_param(&ChartOptions::default(), Some(&mut huge_cb));
    atlas2.pack_charts(&PackOptions::default());
    let m2 = &atlas2.meshes()[0];
    let u_span = m2.vertices.iter().map(|v| v.uv[0]).fold(0.0_f32, f32::max)
        - m2.vertices
            .iter()
            .map(|v| v.uv[0])
            .fold(f32::INFINITY, f32::min);
    assert!(
        u_span > 1.0,
        "1e20 valid custom UVs must not collapse to zero span"
    );
}

#[test]
fn redteam_06_pack_padding_u32_max_and_extreme_texels_per_unit_do_not_oom_or_overflow() {
    let positions: [[f32; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [10.0, 10.0, 0.0],
        [0.0, 10.0, 0.0],
    ];
    let indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
    let decl = unit_quad_mesh_decl(&positions, &indices);

    for tpu in [
        0.0_f32,
        -10.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.0e6,
    ] {
        let mut atlas = Atlas::new();
        atlas.add_mesh(&decl).expect("add");
        let po = PackOptions {
            padding: u32::MAX,
            texels_per_unit: tpu,
            bilinear: true,
            block_align: true,
            create_image: true,
            ..PackOptions::default()
        };
        atlas.generate(&ChartOptions::default(), &po);
        assert!(atlas.width() > 0 && atlas.width() <= 16_384);
        assert!(atlas.height() > 0 && atlas.height() <= 16_384);
        for v in &atlas.meshes()[0].vertices {
            assert!(v.uv[0].is_finite() && v.uv[1].is_finite());
        }
    }
}
