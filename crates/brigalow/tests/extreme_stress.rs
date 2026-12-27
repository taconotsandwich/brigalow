//! Extreme adversarial stress-test suite for `brigalow` with an independent exact
//! 2D pixel-level triangle raster overlap verifier.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use brigalow::{
    AddMeshError, Atlas, ChartOptions, IndexFormat, MeshDecl, PackOptions, UvMeshDecl,
    IMAGE_CHART_INDEX_MASK, IMAGE_HAS_CHART_INDEX_BIT,
};
use std::collections::HashMap;
use std::f32::consts::PI;

/// Independent exact `f64` pixel-center triangle overlap verifier.
/// Returns `(total_charts, total_occupied_texels, max_atlas_index)`.
fn verify_atlas_no_pixel_overlap(atlas: &Atlas, check_image_len: bool) -> (u32, usize, u32) {
    let w = atlas.width();
    let h = atlas.height();
    let ac = atlas.atlas_count();
    if atlas.chart_count() == 0 {
        return (0, 0, 0);
    }
    assert!(w > 0 && h > 0 && ac > 0);
    if check_image_len {
        let expected = (w as usize) * (h as usize) * (ac as usize);
        assert_eq!(atlas.image().len(), expected, "atlas image size mismatch");
        for &px in atlas.image() {
            if (px & IMAGE_HAS_CHART_INDEX_BIT) != 0 {
                let ci = px & IMAGE_CHART_INDEX_MASK;
                assert!(
                    ci < atlas.chart_count(),
                    "image pixel references invalid chart index {ci} >= {}",
                    atlas.chart_count()
                );
            }
        }
    }

    // Map `(atlas_index, px, py) -> chart_index`
    let mut occupied: HashMap<(u32, u32, u32), i32> = HashMap::new();
    let mut max_ai = 0_u32;

    for mesh in atlas.meshes() {
        assert_eq!(mesh.indices.len() % 3, 0);
        for v in &mesh.vertices {
            assert!(
                v.uv[0].is_finite() && v.uv[1].is_finite(),
                "non-finite output UV: {:?}",
                v.uv
            );
            assert!(
                v.uv[0] >= -1.0e-3 && v.uv[0] <= w as f32 + 1.0e-3,
                "u out of bounds: {} (w={w})",
                v.uv[0]
            );
            assert!(
                v.uv[1] >= -1.0e-3 && v.uv[1] <= h as f32 + 1.0e-3,
                "v out of bounds: {} (h={h})",
                v.uv[1]
            );
        }

        for tri in mesh.indices.chunks_exact(3) {
            let v0 = &mesh.vertices[tri[0] as usize];
            let v1 = &mesh.vertices[tri[1] as usize];
            let v2 = &mesh.vertices[tri[2] as usize];
            if v0.chart_index < 0 || v0.atlas_index < 0 {
                continue;
            }
            let ci = v0.chart_index;
            let ai = v0.atlas_index as u32;
            max_ai = max_ai.max(ai);
            assert_eq!(v1.chart_index, ci);
            assert_eq!(v2.chart_index, ci);
            assert_eq!(v1.atlas_index, v0.atlas_index);
            assert_eq!(v2.atlas_index, v0.atlas_index);

            let (ax, ay) = (f64::from(v0.uv[0]), f64::from(v0.uv[1]));
            let (bx, by) = (f64::from(v1.uv[0]), f64::from(v1.uv[1]));
            let (cx, cy) = (f64::from(v2.uv[0]), f64::from(v2.uv[1]));
            let area2 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
            if area2.abs() <= 1.0e-12 {
                continue;
            }
            let sign = if area2 > 0.0 { 1.0 } else { -1.0 };

            let min_x = ax.min(bx).min(cx).floor().max(0.0) as u32;
            let min_y = ay.min(by).min(cy).floor().max(0.0) as u32;
            let max_x = ax
                .max(bx)
                .max(cx)
                .ceil()
                .min(f64::from(w.saturating_sub(1))) as u32;
            let max_y = ay
                .max(by)
                .max(cy)
                .ceil()
                .min(f64::from(h.saturating_sub(1))) as u32;

            for py in min_y..=max_y {
                for px in min_x..=max_x {
                    let sx = f64::from(px) + 0.5;
                    let sy = f64::from(py) + 0.5;
                    let e0 = ((bx - ax) * (sy - ay) - (by - ay) * (sx - ax)) * sign;
                    let e1 = ((cx - bx) * (sy - by) - (cy - by) * (sx - bx)) * sign;
                    let e2 = ((ax - cx) * (sy - cy) - (ay - cy) * (sx - cx)) * sign;
                    // Strictly inside triangle (avoid boundary edge rounding noise between neighbors)
                    if e0 > 1.0e-6 && e1 > 1.0e-6 && e2 > 1.0e-6 {
                        if let Some(&prev_ci) = occupied.get(&(ai, px, py)) {
                            assert_eq!(
                                prev_ci, ci,
                                "UV PIXEL OVERLAP on atlas {ai} at ({px}, {py}) between charts {prev_ci} and {ci}"
                            );
                        } else {
                            occupied.insert((ai, px, py), ci);
                        }
                    }
                }
            }
        }
    }
    (atlas.chart_count(), occupied.len(), max_ai)
}

fn build_uv_sphere(seg_u: u32, seg_v: u32, radius: f32) -> (Vec<[f32; 3]>, Vec<u32>) {
    let mut pos = Vec::new();
    let mut idx = Vec::new();
    for v in 0..=seg_v {
        let phi = PI * (v as f32) / (seg_v as f32);
        for u in 0..=seg_u {
            let theta = 2.0 * PI * (u as f32) / (seg_u as f32);
            pos.push([
                radius * phi.sin() * theta.cos(),
                radius * phi.cos(),
                radius * phi.sin() * theta.sin(),
            ]);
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

fn build_torus(
    major_seg: u32,
    minor_seg: u32,
    r_maj: f32,
    r_min: f32,
    cx: f32,
) -> (Vec<[f32; 3]>, Vec<u32>) {
    let mut pos = Vec::new();
    let mut idx = Vec::new();
    for i in 0..major_seg {
        let u = 2.0 * PI * (i as f32) / (major_seg as f32);
        for j in 0..minor_seg {
            let v = 2.0 * PI * (j as f32) / (minor_seg as f32);
            let x = cx + (r_maj + r_min * v.cos()) * u.cos();
            let y = r_min * v.sin();
            let z = (r_maj + r_min * v.cos()) * u.sin();
            pos.push([x, y, z]);
        }
    }
    for i in 0..major_seg {
        let i_next = (i + 1) % major_seg;
        for j in 0..minor_seg {
            let j_next = (j + 1) % minor_seg;
            let a = i * minor_seg + j;
            let b = i_next * minor_seg + j;
            let c = i_next * minor_seg + j_next;
            let d = i * minor_seg + j_next;
            idx.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    (pos, idx)
}

fn build_nonorientable_band(seg_u: u32) -> (Vec<[f32; 3]>, Vec<u32>) {
    let mut pos = Vec::new();
    let mut idx = Vec::new();
    for i in 0..=seg_u {
        let u = 2.0 * PI * (i as f32) / (seg_u as f32);
        let half_u = u * 0.5;
        for side in [-1.0_f32, 1.0_f32] {
            let w = 0.4 * side;
            let x = (1.0 + w * half_u.cos()) * u.cos();
            let y = (1.0 + w * half_u.cos()) * u.sin();
            let z = w * half_u.sin();
            pos.push([x, y, z]);
        }
    }
    for i in 0..seg_u {
        let a = i * 2;
        let b = a + 1;
        let c = (i + 1) * 2;
        let d = c + 1;
        idx.extend_from_slice(&[a, c, b, b, c, d]);
    }
    (pos, idx)
}

fn run_mesh_checked(pos: &[[f32; 3]], idx: &[u32], po: &PackOptions) -> (u32, usize, u32) {
    let mut atlas = Atlas::new();
    let decl = MeshDecl {
        vertex_position_data: bytemuck::cast_slice(pos),
        vertex_position_stride: 12,
        vertex_count: pos.len() as u32,
        index_data: Some(bytemuck::cast_slice(idx)),
        index_count: idx.len() as u32,
        index_format: IndexFormat::UInt32,
        ..MeshDecl::default()
    };
    assert_eq!(atlas.add_mesh(&decl), Ok(()));
    atlas.generate(&ChartOptions::default(), po);
    verify_atlas_no_pixel_overlap(&atlas, po.create_image)
}

#[test]
fn stress_input_validation_and_strides() {
    // 1. Empty mesh
    let mut atlas = Atlas::new();
    let empty = MeshDecl::default();
    assert_eq!(atlas.add_mesh(&empty), Ok(()));
    atlas.generate(&ChartOptions::default(), &PackOptions::default());
    assert_eq!(atlas.chart_count(), 0);

    // 2. Single triangle
    let tri_pos = [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let tri_idx = [0_u32, 1, 2];
    let (cc, _, _) = run_mesh_checked(&tri_pos, &tri_idx, &PackOptions::default());
    assert_eq!(cc, 1);

    // 3. Non-multiple-of-3 index count
    let mut a = Atlas::new();
    let bad_ic = MeshDecl {
        vertex_position_data: bytemuck::cast_slice(&tri_pos),
        vertex_position_stride: 12,
        vertex_count: 3,
        index_data: Some(bytemuck::cast_slice(&[0_u32, 1])),
        index_count: 2,
        index_format: IndexFormat::UInt32,
        ..MeshDecl::default()
    };
    assert_eq!(a.add_mesh(&bad_ic), Err(AddMeshError::InvalidIndexCount));

    // 4. Out-of-range index
    let mut a = Atlas::new();
    let bad_oor = MeshDecl {
        vertex_position_data: bytemuck::cast_slice(&tri_pos),
        vertex_position_stride: 12,
        vertex_count: 3,
        index_data: Some(bytemuck::cast_slice(&[0_u32, 1, 5])),
        index_count: 3,
        index_format: IndexFormat::UInt32,
        ..MeshDecl::default()
    };
    assert_eq!(a.add_mesh(&bad_oor), Err(AddMeshError::IndexOutOfRange));

    // 5. Positive & negative signed index_offset with UInt16 & UInt32
    let idx16_pos: [u16; 3] = [10, 11, 12];
    let d16_neg = MeshDecl {
        vertex_position_data: bytemuck::cast_slice(&tri_pos),
        vertex_position_stride: 12,
        vertex_count: 3,
        index_data: Some(bytemuck::cast_slice(&idx16_pos)),
        index_count: 3,
        index_offset: -10,
        index_format: IndexFormat::UInt16,
        ..MeshDecl::default()
    };
    let mut a16 = Atlas::new();
    assert_eq!(a16.add_mesh(&d16_neg), Ok(()));
    a16.generate(&ChartOptions::default(), &PackOptions::default());
    assert_eq!(a16.chart_count(), 1);

    let idx32_pos: [u32; 3] = [0, 1, 2];
    let d32_off = MeshDecl {
        vertex_position_data: bytemuck::cast_slice(&tri_pos),
        vertex_position_stride: 12,
        vertex_count: 3,
        index_data: Some(bytemuck::cast_slice(&idx32_pos)),
        index_count: 3,
        index_offset: 1,
        index_format: IndexFormat::UInt32,
        ..MeshDecl::default()
    };
    assert_eq!(
        Atlas::new().add_mesh(&d32_off),
        Err(AddMeshError::IndexOutOfRange)
    );

    // 6. Custom vertex stride (20 bytes per vertex with 8 padding bytes)
    let mut strided = Vec::new();
    for p in tri_pos {
        strided.extend_from_slice(bytemuck::bytes_of(&p));
        strided.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF, 0xCA, 0xFE, 0xBA, 0xBE]);
    }
    let ds = MeshDecl {
        vertex_position_data: &strided,
        vertex_position_stride: 20,
        vertex_count: 3,
        index_data: Some(bytemuck::cast_slice(&tri_idx)),
        index_count: 3,
        index_format: IndexFormat::UInt32,
        ..MeshDecl::default()
    };
    let mut astr = Atlas::new();
    assert_eq!(astr.add_mesh(&ds), Ok(()));
    astr.generate(&ChartOptions::default(), &PackOptions::default());
    assert_eq!(astr.chart_count(), 1);
}

#[test]
fn stress_pathological_topologies_and_floats() {
    let po = PackOptions {
        create_image: true,
        padding: 1,
        ..PackOptions::default()
    };

    // NaN / +-Inf rejected cleanly without panic
    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let pos = [[bad_val, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let idx = [0_u32, 1, 2];
        let decl = MeshDecl {
            vertex_position_data: bytemuck::cast_slice(&pos),
            vertex_position_stride: 12,
            vertex_count: 3,
            index_data: Some(bytemuck::cast_slice(&idx)),
            index_count: 3,
            index_format: IndexFormat::UInt32,
            ..MeshDecl::default()
        };
        assert_eq!(Atlas::new().add_mesh(&decl), Err(AddMeshError::Error));
    }

    // Extreme finite coordinates (1e30, 1e-30 subnormal, needle slivers 1:1e6)
    let extreme_pos = [
        [0.0, 0.0, 0.0],
        [1.0e-30, 0.0, 0.0],
        [0.0, 1.0e-30, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 1.0e-6, 0.0],
        [0.0, 0.0, 0.0],
        [1.0e12, 0.0, 0.0],
        [0.0, 1.0e12, 0.0],
    ];
    let extreme_idx = [0_u32, 1, 2, 3, 4, 5, 6, 7, 8];
    let _ = run_mesh_checked(&extreme_pos, &extreme_idx, &po);

    // Zero-area collinear triangles + duplicate vertices + duplicate faces + double-sided inverted
    let degen_pos = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let degen_idx = [0_u32, 1, 2, 3, 4, 5, 3, 5, 4, 6, 7, 8];
    let (cc, _, _) = run_mesh_checked(&degen_pos, &degen_idx, &po);
    assert!(cc >= 1);

    // Non-manifold edges: 3, 4, and 8 triangles sharing a single edge (0, 1)
    for k in [3_u32, 4, 8] {
        let mut pos = vec![[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let mut idx = Vec::new();
        for i in 0..k {
            let ang = 2.0 * PI * (i as f32) / (k as f32);
            pos.push([0.5, ang.cos(), ang.sin()]);
            idx.extend_from_slice(&[0, 1, 2 + i]);
        }
        let (cc, _, _) = run_mesh_checked(&pos, &idx, &po);
        assert!(cc >= 1);
    }

    // Bowtie vertex (2 fans sharing vertex 0 and 0 edges)
    let bt_pos = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ];
    let bt_idx = [0_u32, 1, 2, 0, 3, 4];
    let _ = run_mesh_checked(&bt_pos, &bt_idx, &po);

    // Mobius strip (non-orientable loop)
    let (mob_p, mob_i) = build_nonorientable_band(24);
    let (cc_mob, _, _) = run_mesh_checked(&mob_p, &mob_i, &po);
    assert!(cc_mob >= 1);

    // Closed genus-0 sphere
    let (sph_p, sph_i) = build_uv_sphere(16, 12, 1.0);
    let (cc_sph, _, _) = run_mesh_checked(&sph_p, &sph_i, &po);
    assert!(cc_sph >= 2);

    // Genus-1 torus
    let (tor_p, tor_i) = build_torus(20, 12, 1.5, 0.5, 0.0);
    let (cc_tor, _, _) = run_mesh_checked(&tor_p, &tor_i, &po);
    assert!(cc_tor >= 2);

    // Genus-2 double torus (two connected/adjacent tori)
    let (mut dt_p, mut dt_i) = build_torus(16, 10, 1.2, 0.4, -1.3);
    let (t2_p, t2_i) = build_torus(16, 10, 1.2, 0.4, 1.3);
    let base = dt_p.len() as u32;
    dt_p.extend(t2_p);
    dt_i.extend(t2_i.into_iter().map(|x| x + base));
    let (cc_dt, _, _) = run_mesh_checked(&dt_p, &dt_i, &po);
    assert!(cc_dt >= 4);

    // 3,000-triangle disconnected dust cloud
    let mut dust_p = Vec::with_capacity(9000);
    let mut dust_i = Vec::with_capacity(9000);
    for t in 0..3000_u32 {
        let fx = (t % 60) as f32 * 2.0;
        let fy = (t / 60) as f32 * 2.0;
        let b = t * 3;
        dust_p.push([fx, fy, 0.0]);
        dust_p.push([fx + 0.8, fy, 0.0]);
        dust_p.push([fx, fy + 0.8, 0.0]);
        dust_i.extend_from_slice(&[b, b + 1, b + 2]);
    }
    let (cc_dust, _, _) = run_mesh_checked(
        &dust_p,
        &dust_i,
        &PackOptions {
            create_image: false,
            padding: 1,
            ..PackOptions::default()
        },
    );
    assert_eq!(cc_dust, 3000);
}

#[test]
fn stress_pack_options_matrix_and_multi_word_padding() {
    let (pos, idx) = build_uv_sphere(8, 6, 1.0);

    // Test multi-word padding >= 64 (specifically 64, 65, 128) and all smaller values
    for pad in [0_u32, 1, 2, 3, 4, 8, 17, 64, 65, 128] {
        let po = PackOptions {
            padding: pad,
            bilinear: (pad & 1) == 1,
            block_align: (pad & 2) == 0,
            rotate_charts: true,
            create_image: pad <= 17,
            resolution: if pad >= 64 { 512 } else { 0 },
            ..PackOptions::default()
        };
        let (cc, _, _) = run_mesh_checked(&pos, &idx, &po);
        assert!(cc >= 2);
    }

    // Matrix of brute_force, block_align, bilinear, rotate_charts, max_chart_size, resolution, texels_per_unit
    for &bf in &[false, true] {
        for &ba in &[false, true] {
            for &bil in &[false, true] {
                let po = PackOptions {
                    brute_force: bf,
                    block_align: ba,
                    bilinear: bil,
                    padding: 1,
                    rotate_charts: true,
                    create_image: true,
                    max_chart_size: 128,
                    ..PackOptions::default()
                };
                let (cc, _, _) = run_mesh_checked(&pos, &idx, &po);
                assert!(cc >= 2);
            }
        }
    }

    for &tpu in &[0.0_f32, 0.001, 16.0, f32::NAN, -1.0] {
        for &res in &[0_u32, 8, 64, 256] {
            for &mcs in &[0_u32, 1, 4, 16] {
                let po = PackOptions {
                    resolution: res,
                    texels_per_unit: tpu,
                    max_chart_size: mcs,
                    padding: 1,
                    ..PackOptions::default()
                };
                let _ = run_mesh_checked(&pos, &idx, &po);
            }
        }
    }

    let _ = run_mesh_checked(
        &pos,
        &idx,
        &PackOptions {
            resolution: 64,
            texels_per_unit: 1.0e6,
            max_chart_size: 32,
            padding: 1,
            ..PackOptions::default()
        },
    );

    // Multi-atlas spillover (force multiple sheets with small fixed resolution)
    let mut atlas = Atlas::new();
    let (p_sp, i_sp) = build_uv_sphere(12, 8, 2.0);
    let decl = MeshDecl {
        vertex_position_data: bytemuck::cast_slice(&p_sp),
        vertex_position_stride: 12,
        vertex_count: p_sp.len() as u32,
        index_data: Some(bytemuck::cast_slice(&i_sp)),
        index_count: i_sp.len() as u32,
        index_format: IndexFormat::UInt32,
        ..MeshDecl::default()
    };
    assert_eq!(atlas.add_mesh(&decl), Ok(()));
    atlas.generate(
        &ChartOptions::default(),
        &PackOptions {
            resolution: 32,
            texels_per_unit: 16.0,
            padding: 1,
            create_image: true,
            ..PackOptions::default()
        },
    );
    let (cc, _, max_ai) = verify_atlas_no_pixel_overlap(&atlas, true);
    assert!(
        cc >= 2 && max_ai >= 1,
        "expected multi-atlas spillover, got max_ai={max_ai}"
    );
}

#[test]
fn stress_uv_mesh_decl_overlapping_and_negative() {
    // Two self-overlapping islands with negative and large out-of-[0,1] UV coords
    let uvs: [[f32; 2]; 8] = [
        [-5.0, -3.0],
        [-3.0, -3.0],
        [-3.0, -1.0],
        [-5.0, -1.0],
        [10.0, 10.0],
        [12.0, 10.0],
        [12.0, 12.0],
        [10.0, 12.0],
    ];
    let idx: [u32; 12] = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
    let mut atlas = Atlas::new();
    let decl = UvMeshDecl {
        vertex_uv_data: bytemuck::cast_slice(&uvs),
        vertex_stride: 8,
        vertex_count: 8,
        index_data: Some(bytemuck::cast_slice(&idx)),
        index_count: 12,
        index_format: IndexFormat::UInt32,
        ..UvMeshDecl::default()
    };
    assert_eq!(atlas.add_uv_mesh(&decl), Ok(()));
    atlas.generate(
        &ChartOptions::default(),
        &PackOptions {
            rotate_charts: true,
            padding: 2,
            block_align: true,
            create_image: true,
            ..PackOptions::default()
        },
    );
    let (cc, _, _) = verify_atlas_no_pixel_overlap(&atlas, true);
    assert_eq!(cc, 2);
}

#[test]
fn multipage_dense_city_and_station_packing_stays_subsecond_and_overlap_free() {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    for gx in 0..16_u32 {
        for gz in 0..16_u32 {
            let x0 = (gx as f32) * 3.0;
            let x1 = x0 + 1.8 + 0.3 * (((gx * 7 + gz * 3) % 3) as f32);
            let z0 = (gz as f32) * 3.0;
            let z1 = z0 + 1.8 + 0.3 * (((gx * 5 + gz * 11) % 3) as f32);
            let y1 = 1.5 + 0.8 * (((gx * 13 + gz * 17) % 5) as f32);
            #[allow(clippy::cast_possible_truncation)]
            let b = positions.len() as u32;
            positions.extend_from_slice(&[
                [x0, 0.0, z0],
                [x1, 0.0, z0],
                [x1, 0.0, z1],
                [x0, 0.0, z1],
                [x0, y1, z0],
                [x1, y1, z0],
                [x1, y1, z1],
                [x0, y1, z1],
            ]);
            for [a, c, d, e] in [
                [4, 5, 6, 7],
                [0, 1, 5, 4],
                [1, 2, 6, 5],
                [2, 3, 7, 6],
                [3, 0, 4, 7],
            ] {
                indices.extend_from_slice(&[b + a, b + c, b + d, b + a, b + d, b + e]);
            }
        }
    }

    for (res, tpu, min_pages) in [(512_u32, 8.5_f32, 3_u32), (2048_u32, 22.0_f32, 2_u32)] {
        let mut atlas = Atlas::new();
        let mut decl = MeshDecl::default();
        #[allow(clippy::cast_possible_truncation)]
        {
            decl.vertex_count = positions.len() as u32;
            decl.index_count = indices.len() as u32;
        }
        decl.vertex_position_data = bytemuck::cast_slice(&positions);
        decl.vertex_position_stride = 12;
        decl.index_data = Some(bytemuck::cast_slice(&indices));
        decl.index_format = IndexFormat::UInt32;
        atlas.add_mesh(&decl).expect("valid city mesh");

        let pack_opts = PackOptions {
            resolution: res,
            texels_per_unit: tpu,
            padding: 1,
            create_image: true,
            ..PackOptions::default()
        };
        let t0 = std::time::Instant::now();
        atlas.generate(&ChartOptions::default(), &pack_opts);
        let elapsed = t0.elapsed();
        assert!(
            atlas.atlas_count() >= min_pages,
            "expected multi-page split (>= {min_pages} pages), got {}",
            atlas.atlas_count()
        );
        // Must complete fast without O(W * H) full-sheet fallback scan (< 2s native release,
        // < 10s under QEMU user-mode emulation, < 30s in unoptimized debug builds).
        let max_secs = if cfg!(debug_assertions) {
            30.0
        } else if std::env::var_os("BRIGALOW_QEMU").is_some() {
            10.0
        } else {
            2.0
        };
        assert!(
            elapsed.as_secs_f64() < max_secs,
            "multi-page packing regressed ({res}px, tpu={tpu}): took {elapsed:?} (limit {max_secs}s)"
        );
        let _ = verify_atlas_no_pixel_overlap(&atlas, true);
        let out_mesh = &atlas.meshes()[0];
        for v in &out_mesh.vertices {
            assert!(v.atlas_index >= 0 && (v.atlas_index as u32) < atlas.atlas_count());
            assert!(v.uv[0].is_finite() && v.uv[1].is_finite());
            assert!(v.uv[0] >= 0.0 && v.uv[0] <= atlas.width() as f32);
            assert!(v.uv[1] >= 0.0 && v.uv[1] <= atlas.height() as f32);
        }
    }
}
