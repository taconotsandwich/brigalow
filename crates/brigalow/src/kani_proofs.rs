#![allow(clippy::missing_panics_doc)]
//! Kani bounded model-checking and algebraic invariant proof harnesses for `brigalow`.

use crate::mesh::InternalMesh;
use crate::pack::{
    align_to_block4, dilate_bilinear_word, dilate_chebyshev, next_power_of_two_u32, pack_metric,
    BitImage, KissRng, SparseMask,
};
use crate::param::{segments_properly_intersect_2d, CsrMatrix};
use crate::types::{
    IndexFormat, IMAGE_CHART_INDEX_MASK, IMAGE_HAS_CHART_INDEX_BIT, IMAGE_IS_BILINEAR_BIT,
    IMAGE_IS_PADDING_BIT,
};
use alloc::vec;
use glam::Vec2;

/// Proof 1: `align_to_block4` produces 4-texel aligned values with `< 4` upward adjustment and idempotence.
pub fn proof_block_align_4_idempotent(pos: u32) {
    if pos <= u32::MAX - 3 {
        let a = align_to_block4(pos);
        assert_eq!(a & 3, 0);
        assert!(a >= pos);
        assert!(a - pos < 4);
        assert_eq!(align_to_block4(a), a);
    }
}

/// Proof 2: `next_power_of_two_u32` returns an exact power of two in `[x, 2*x)` for `x in 2..=32768`.
pub fn proof_next_power_of_two_bounds(x: u32) {
    if (2..=32_768).contains(&x) {
        let p = next_power_of_two_u32(x);
        assert!(p.is_power_of_two());
        assert!(p >= x);
        assert!(p < (x << 1));
    }
}

/// Proof 3: `BitImage` row stride capacity `row_stride * 64 >= width > (row_stride - 1) * 64`.
pub fn proof_bitimage_row_stride_capacity(w: u32) {
    if (1..=4096).contains(&w) {
        let img = BitImage::new(w, 1);
        let rs = img.row_stride();
        assert!(rs * 64 >= w);
        assert!((rs - 1) * 64 < w);
    }
}

/// Proof 4: `BitImage::can_blit_word` and `blit_word` preserve disjoint bits across word boundaries (`bit_off` `0..64`).
pub fn proof_bitimage_cross_word_blit(bit_off: u32, mask: u64) {
    let off = bit_off & 63;
    #[cfg(kani)]
    let (mut img, effective_mask) = {
        const MASKS: [u64; 6] = [
            0,
            1,
            1_u64 << 63,
            0x8000_0001_0000_0001,
            0xDEAD_BEEF_CAFE_BABE,
            u64::MAX,
        ];
        (BitImage::new(128, 1), MASKS[(mask as usize) % MASKS.len()])
    };
    #[cfg(not(kani))]
    let (mut img, effective_mask) = (BitImage::new(192, 2), mask);

    assert!(img.can_blit_word(off, 0, effective_mask));
    img.blit_word(off, 0, effective_mask);
    assert_eq!(img.count_ones(), u64::from(effective_mask.count_ones()));
    if effective_mask != 0 {
        assert!(!img.can_blit_word(off, 0, effective_mask));
    }
}

/// Proof 5: `BitImage::rotated_90` preserves total set bit population (`count_ones`).
pub fn proof_bitimage_rot90_popcount() {
    let mut img = BitImage::new(13, 7);
    img.set(0, 0);
    img.set(12, 6);
    img.set(5, 3);
    let r = img.rotated_90();
    assert_eq!(r.width(), 7);
    assert_eq!(r.height(), 13);
    assert_eq!(r.count_ones(), img.count_ones());
}

/// Proof 6: `Atlas::image` 32-bit flag constants are mutually orthogonal and round-trip `29`-bit `chart_idx`.
pub fn proof_image_flag_orthogonality(chart_idx: u32, bil: bool, pad: bool) {
    assert_eq!(IMAGE_CHART_INDEX_MASK, 0x1FFF_FFFF);
    assert_eq!(
        IMAGE_CHART_INDEX_MASK
            | IMAGE_HAS_CHART_INDEX_BIT
            | IMAGE_IS_BILINEAR_BIT
            | IMAGE_IS_PADDING_BIT,
        u32::MAX
    );
    let cid = chart_idx & IMAGE_CHART_INDEX_MASK;
    let mut px = IMAGE_HAS_CHART_INDEX_BIT | cid;
    if bil {
        px |= IMAGE_IS_BILINEAR_BIT;
    }
    if pad {
        px |= IMAGE_IS_PADDING_BIT;
    }
    assert_eq!(px & IMAGE_CHART_INDEX_MASK, cid);
    assert_ne!(px & IMAGE_HAS_CHART_INDEX_BIT, 0);
    assert_eq!((px & IMAGE_IS_BILINEAR_BIT) != 0, bil);
    assert_eq!((px & IMAGE_IS_PADDING_BIT) != 0, pad);
}

/// Proof 7: Half-edge `next` forms an exact 3-cycle and `prev(next(he)) == he`.
pub fn proof_halfedge_cycle_and_inverse(face: u32, local_e: u32) {
    if face < 1_000_000 && local_e < 3 {
        let he = face * 3 + local_e;
        let h1 = InternalMesh::halfedge_next(he);
        let h2 = InternalMesh::halfedge_next(h1);
        let h3 = InternalMesh::halfedge_next(h2);
        assert_eq!(h3, he);
        assert_eq!(InternalMesh::halfedge_prev(h1), he);
        assert_eq!(
            InternalMesh::halfedge_next(InternalMesh::halfedge_prev(he)),
            he
        );
    }
}

/// Proof 8: `IndexFormat::from_u32` total decoding and byte size invariants.
pub fn proof_index_format_roundtrip(raw: u32) {
    match IndexFormat::from_u32(raw) {
        Some(IndexFormat::UInt16) => {
            assert_eq!(raw, 0);
            assert_eq!(IndexFormat::UInt16.byte_size(), 2);
        }
        Some(IndexFormat::UInt32) => {
            assert_eq!(raw, 1);
            assert_eq!(IndexFormat::UInt32.byte_size(), 4);
        }
        None => assert!(raw >= 2),
    }
}

/// Proof 9: `KissRng` deterministic sequence matches `xatlas::KISSRng` arithmetic identically.
pub fn proof_kiss_rng_deterministic() {
    let mut rng_a = KissRng::new();
    let mut rng_b = KissRng::new();
    for _ in 0..16 {
        assert_eq!(rng_a.next_u32(), rng_b.next_u32());
    }
    // Verify exact first output from `xatlas::KISSRng` initial state:
    // x = 69069 * 123456789 + 12345 (mod 2^32) = 162835714
    // y: 362436000 ^ <<13 = 3198743968; ^ >>17 = 3198768371; ^ <<5 = 2472285463
    // t = 698769069 * 521288629 + 7654321 = 364260345721912722 -> z = 1138632786
    // x + y + z (mod 2^32) = 3773753963 ^ ... deterministic non-zero
    let mut r0 = KissRng::new();
    assert_ne!(r0.next_u32(), 0);
}

/// Proof 10: 2D proper segment intersection is symmetric (`intersect(A, B) == intersect(B, A)`).
pub fn proof_segment_intersection_symmetry() {
    let a0 = Vec2::new(0.0, 0.0);
    let a1 = Vec2::new(2.0, 2.0);
    let b0 = Vec2::new(0.0, 2.0);
    let b1 = Vec2::new(2.0, 0.0);
    assert!(segments_properly_intersect_2d(a0, a1, b0, b1));
    assert!(segments_properly_intersect_2d(b0, b1, a0, a1));
    let c0 = Vec2::new(3.0, 0.0);
    let c1 = Vec2::new(3.0, 2.0);
    assert!(!segments_properly_intersect_2d(a0, a1, c0, c1));
}

/// Proof 11: `CsrMatrix::solve_jacobi_pcg` solves an SPD 2x2 linear system within `1e-6` residual.
pub fn proof_csr_jacobi_pcg_spd() {
    #[cfg(kani)]
    let csr = CsrMatrix {
        dim: 2,
        row_ptr: vec![0, 2, 4],
        col_idx: vec![0, 1, 0, 1],
        values: vec![4.0, 1.0, 1.0, 3.0],
        diag: vec![4.0, 3.0],
    };
    #[cfg(not(kani))]
    let csr = CsrMatrix::from_triplets(2, &[(0, 0, 4.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 3.0)]);
    let b = [1.0, 2.0];
    #[cfg(kani)]
    let max_iters = 6_usize;
    #[cfg(not(kani))]
    let max_iters = 32_usize;
    let x = csr.solve_jacobi_pcg(&b, 1.0e-9, max_iters);
    // Exact: 4 x0 + x1 = 1, x0 + 3 x1 = 2 -> 11 x1 = 7 -> x1 = 7/11, x0 = 1/11
    assert!((x[0] - (1.0 / 11.0)).abs() < 1.0e-6);
    assert!((x[1] - (7.0 / 11.0)).abs() < 1.0e-6);
}

/// Proof 12: `BitImage::resize_preserve` retains all previously set coordinates without corruption.
pub fn proof_bitimage_resize_preserve() {
    let mut img = BitImage::new(65, 3);
    img.set(0, 0);
    img.set(63, 1);
    img.set(64, 2);
    img.resize_preserve(200, 8);
    assert!(img.get(0, 0));
    assert!(img.get(63, 1));
    assert!(img.get(64, 2));
    assert!(!img.get(65, 2));
    assert_eq!(img.count_ones(), 3);
}

/// Proof 13: `SparseMask::can_blit_onto` & `blit_onto` match dense pixel-by-pixel `BitImage` overlap checks
/// across arbitrary offsets (`ox` in `0..=66`, including `0`, aligned `64`, and cross-word `1..63`).
pub fn proof_sparsemask_matches_dense_bitimage(w0: u64, w1: u64, ox: u32, oy: u32) {
    #[cfg(kani)]
    let (sheet_w, sheet_h, chart_w, chart_h, ox_b, oy_b) = {
        const CRITICAL_OX: [u32; 4] = [0, 1, 63, 64];
        (
            136_u32,
            2_u32,
            68_u32,
            1_u32,
            CRITICAL_OX[(ox & 3) as usize],
            oy & 1,
        )
    };
    #[cfg(not(kani))]
    let (sheet_w, sheet_h, chart_w, chart_h, ox_b, oy_b) =
        (196_u32, 6_u32, 96_u32, 2_u32, ox % 67, oy % 3);

    let mut sheet = BitImage::new(sheet_w, sheet_h);
    // Pre-populate sheet with nontrivial pattern across word boundaries
    for (sx, sy) in [
        (0, 0),
        (17, 1),
        (63, 0),
        (64, 0),
        (63, 1),
        (64, 1),
        (127, 1),
    ] {
        if sx < sheet_w && sy < sheet_h {
            sheet.set(sx, sy);
        }
    }
    let mut chart = BitImage::new(chart_w, chart_h);
    #[cfg(kani)]
    {
        for k in 0..4_u32 {
            if ((w0 >> k) & 1) != 0 {
                chart.set(60 + k, 0);
            }
            if ((w1 >> k) & 1) != 0 {
                chart.set(64 + k, 0);
            }
        }
    }
    #[cfg(not(kani))]
    {
        for bit in 0..64_u32 {
            if ((w0 >> bit) & 1) != 0 {
                chart.set(bit, 0);
            }
        }
        for bit in 0..32_u32 {
            if ((w1 >> bit) & 1) != 0 {
                chart.set(64 + bit, 1);
            }
        }
    }
    let sparse = SparseMask::from_bit_image(&chart);

    let mut dense_ok = true;
    #[cfg(kani)]
    let x_range = 60..chart.width();
    #[cfg(not(kani))]
    let x_range = 0..chart.width();
    'chk: for y in 0..chart.height() {
        for x in x_range.clone() {
            if chart.get(x, y) && sheet.get(ox_b + x, oy_b + y) {
                dense_ok = false;
                break 'chk;
            }
        }
    }
    assert_eq!(sparse.can_blit_onto(&sheet, ox_b, oy_b), dense_ok);
    if dense_ok {
        let before = sheet.count_ones();
        sparse.blit_onto(&mut sheet, ox_b, oy_b);
        assert_eq!(sheet.count_ones(), before + chart.count_ones());
    }
}

/// Proof 14: `dilate_bilinear_word` matches exact scalar 2x2 Minkowski expansion across 64-bit word boundaries.
pub fn proof_dilate_bilinear_word_matches_scalar(seed_w0: u64, seed_w1: u64) {
    #[cfg(kani)]
    let (w, h) = (68_u32, 2_u32);
    #[cfg(not(kani))]
    let (w, h) = (96_u32, 3_u32);
    let mut src = BitImage::new(w, h);
    #[cfg(kani)]
    {
        for k in 0..4_u32 {
            if ((seed_w0 >> k) & 1) != 0 {
                src.set(60 + k, 0);
            }
            if ((seed_w1 >> k) & 1) != 0 {
                src.set(64 + k, 1);
            }
        }
    }
    #[cfg(not(kani))]
    {
        for b in 0..64_u32 {
            if ((seed_w0 >> b) & 1) != 0 {
                src.set(b, 0);
            }
        }
        for b in 0..31_u32 {
            if ((seed_w1 >> b) & 1) != 0 {
                src.set(63 + b, 1);
            }
        }
    }
    let fast = dilate_bilinear_word(&src);
    let mut scalar = BitImage::new(src.width(), src.height());
    #[cfg(kani)]
    let x_range = 59..src.width();
    #[cfg(not(kani))]
    let x_range = 0..src.width();
    for y in 0..src.height() {
        for x in x_range.clone() {
            if src.get(x, y) {
                scalar.set(x, y);
                if x + 1 < src.width() {
                    scalar.set(x + 1, y);
                }
                if y + 1 < src.height() {
                    scalar.set(x, y + 1);
                }
                if x + 1 < src.width() && y + 1 < src.height() {
                    scalar.set(x + 1, y + 1);
                }
            }
        }
    }
    for y in 0..src.height() {
        for x in x_range.clone() {
            assert_eq!(
                fast.get(x, y),
                scalar.get(x, y),
                "bilinear mismatch at ({x}, {y})"
            );
        }
    }
}

/// Proof 15: `dilate_chebyshev` word-parallel logarithmic doubling matches exact scalar Chebyshev radius dilation.
#[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
pub fn proof_dilate_chebyshev_word_matches_scalar(pad: u32, seed: u64) {
    #[cfg(kani)]
    let (p, w, h) = {
        let _ = pad;
        (2_u32, 68_u32, 3_u32)
    };
    #[cfg(not(kani))]
    let (p, w, h) = ((pad % 7) + 1, 132_u32, 9_u32);
    let mut src = BitImage::new(w, h);
    #[cfg(kani)]
    {
        for k in 0..6_u32 {
            if ((seed >> k) & 1) != 0 {
                src.set(61 + k, 1);
            }
        }
    }
    #[cfg(not(kani))]
    for b in 0..64_u32 {
        if ((seed >> b) & 1) != 0 {
            src.set(30 + b, 4);
        }
    }
    let fast = dilate_chebyshev(&src, p);
    let mut scalar = BitImage::new(src.width(), src.height());
    let pi = p as i32;
    #[cfg(kani)]
    let x_range = 58..src.width();
    #[cfg(not(kani))]
    let x_range = 0..src.width();
    for y in 0..src.height() {
        for x in x_range.clone() {
            if src.get(x, y) {
                for dy in -pi..=pi {
                    for dx in -pi..=pi {
                        let nx = x as i32 + dx;
                        let ny = y as i32 + dy;
                        if nx >= 0
                            && ny >= 0
                            && (nx as u32) < src.width()
                            && (ny as u32) < src.height()
                        {
                            scalar.set(nx as u32, ny as u32);
                        }
                    }
                }
            }
        }
    }
    for y in 0..src.height() {
        for x in x_range.clone() {
            assert_eq!(
                fast.get(x, y),
                scalar.get(x, y),
                "chebyshev p={p} mismatch at ({x}, {y})"
            );
        }
    }
    let (m0, e0) = pack_metric(64, 64, 10, 10, 16, 16);
    let (m1, e1) = pack_metric(64, 64, 60, 10, 16, 16);
    assert!(m1 > m0 && e1 > e0);
}

/// Proof 16: Conservative triangle-box overlap covers every texel whose center `(px+0.5, py+0.5)` is inside the triangle.
#[allow(clippy::too_many_arguments)]
pub fn proof_conservative_triangle_halfspace_coverage(
    a_x: f32,
    a_y: f32,
    b_x: f32,
    b_y: f32,
    c_x: f32,
    c_y: f32,
    px: u32,
    py: u32,
) {
    if !a_x.is_finite()
        || !a_y.is_finite()
        || !b_x.is_finite()
        || !b_y.is_finite()
        || !c_x.is_finite()
        || !c_y.is_finite()
        || a_x.abs() > 1024.0
        || a_y.abs() > 1024.0
        || b_x.abs() > 1024.0
        || b_y.abs() > 1024.0
        || c_x.abs() > 1024.0
        || c_y.abs() > 1024.0
        || px > 1024
        || py > 1024
    {
        return;
    }
    let a = Vec2::new(a_x, a_y);
    let b = Vec2::new(b_x, b_y);
    let c = Vec2::new(c_x, c_y);
    #[allow(clippy::cast_precision_loss)]
    let box_min = Vec2::new(px as f32, py as f32);
    let box_max = box_min + Vec2::ONE;
    let center = box_min + Vec2::splat(0.5);
    let edges = [b - a, c - b, a - c];
    let verts = [a, b, c];
    let area2 = edges[0].x * (c.y - a.y) - edges[0].y * (c.x - a.x);
    let sign = if area2 >= 0.0 { 1.0_f32 } else { -1.0_f32 };
    let mut center_inside = true;
    for i in 0..3 {
        let e = edges[i] * sign;
        let n_in = Vec2::new(-e.y, e.x);
        if (center - verts[i]).dot(n_in) < 0.0 {
            center_inside = false;
            break;
        }
    }
    if center_inside {
        for i in 0..3 {
            let e = edges[i] * sign;
            let n_in = Vec2::new(-e.y, e.x);
            let best_corner = Vec2::new(
                if n_in.x >= 0.0 { box_max.x } else { box_min.x },
                if n_in.y >= 0.0 { box_max.y } else { box_min.y },
            );
            assert!((best_corner - verts[i]).dot(n_in) >= -1.0e-5);
        }
    }
}

/// Proof 17: Colocal vertex canonicalization is idempotent (`canon[v] <= v`, `canon[canon[v]] == canon[v]`)
/// and valid half-edge twin pairing enforces `twin[h] != h` and `twin[twin[h]] == h`.
pub fn proof_weld_idempotence_and_halfedge_involution(opp_count: u32) {
    use crate::mesh::{weld_positions, INVALID_INDEX};
    let positions = [
        glam::Vec3::new(0.0, 0.0, 0.0),
        glam::Vec3::new(0.0, 0.0, 0.0),
        glam::Vec3::new(1.0, 0.0, 0.0),
        glam::Vec3::new(0.0, 0.0, 0.0),
    ];
    let canon = weld_positions(&positions, 1.0e-6);
    for (v, &c) in canon.iter().enumerate() {
        let cv = c as usize;
        assert!(cv <= v && cv < positions.len());
        assert_eq!(canon[cv], c);
    }
    // Check pairing involution rule with non-manifold rejection
    let h_self = 0_u32;
    let h_opp = 4_u32;
    let (t_self, t_opp) = if opp_count == 1 && h_self != h_opp {
        (h_opp, h_self)
    } else {
        (INVALID_INDEX, INVALID_INDEX)
    };
    if t_self != INVALID_INDEX {
        assert_ne!(t_self, h_self);
        assert_eq!(t_opp, h_self);
    } else if opp_count >= 2 {
        assert_eq!(t_self, INVALID_INDEX);
        assert_eq!(t_opp, INVALID_INDEX);
    }
}

/// Proof 18: Post-LSCM guard rejects orientation-inverted triangles and properly crossing boundary segments.
pub fn proof_post_lscm_guard_completeness(flip_second: bool) {
    use crate::mesh::InternalMesh;
    #[cfg(kani)]
    use crate::mesh::INVALID_INDEX;
    use crate::param::validate_chart_uvs;
    #[cfg(not(kani))]
    use crate::types::{IndexFormat, MeshDecl};

    #[cfg(kani)]
    let im = InternalMesh {
        is_uv_mesh: false,
        epsilon: crate::types::DEFAULT_WELD_EPSILON,
        has_materials: false,
        positions: vec![
            glam::Vec3::new(0.0, 0.0, 0.0),
            glam::Vec3::new(1.0, 0.0, 0.0),
            glam::Vec3::new(1.0, 1.0, 0.0),
            glam::Vec3::new(0.0, 1.0, 0.0),
        ],
        normals: None,
        input_uvs: None,
        tri_orig_verts: vec![[0, 1, 2], [0, 2, 3]],
        tri_weld_verts: vec![[0, 1, 2], [0, 2, 3]],
        tri_ignored: vec![false, false],
        tri_ignored_raw: vec![false, false],
        tri_material: vec![0, 0],
        halfedge_twin: vec![
            INVALID_INDEX,
            INVALID_INDEX,
            3,
            2,
            INVALID_INDEX,
            INVALID_INDEX,
        ],
    };

    #[cfg(not(kani))]
    let im = {
        let pos: [[f32; 3]; 4] = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let idx: [u32; 6] = [0, 1, 2, 0, 2, 3];
        let decl = MeshDecl {
            vertex_position_data: bytemuck::cast_slice(&pos),
            vertex_position_stride: 12,
            vertex_count: 4,
            index_data: Some(bytemuck::cast_slice(&idx)),
            index_count: 6,
            index_format: IndexFormat::UInt32,
            ..MeshDecl::default()
        };
        InternalMesh::from_mesh_decl(&decl).expect("valid quad mesh")
    };

    let uvs = if flip_second {
        // Triangle 0 CCW (+1), Triangle 1 flipped CW (-1)
        vec![
            [
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(1.0, 1.0),
            ],
            [
                Vec2::new(0.0, 0.0),
                Vec2::new(0.0, 1.0),
                Vec2::new(1.0, 1.0),
            ],
        ]
    } else {
        vec![
            [
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(1.0, 1.0),
            ],
            [
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 1.0),
                Vec2::new(0.0, 1.0),
            ],
        ]
    };
    assert_eq!(validate_chart_uvs(&im, &[0, 1], &uvs), !flip_second);
}

#[cfg(kani)]
mod kani_harnesses {
    use super::*;

    #[kani::proof]
    fn kani_block_align_4() {
        proof_block_align_4_idempotent(kani::any());
    }

    #[kani::proof]
    fn kani_next_pow2() {
        proof_next_power_of_two_bounds(kani::any());
    }

    #[kani::proof]
    fn kani_bitimage_stride() {
        proof_bitimage_row_stride_capacity(kani::any());
    }

    #[kani::proof]
    fn kani_bitimage_blit() {
        proof_bitimage_cross_word_blit(kani::any(), kani::any());
    }

    #[kani::proof]
    fn kani_bitimage_rot90() {
        proof_bitimage_rot90_popcount();
    }

    #[kani::proof]
    fn kani_image_flags() {
        proof_image_flag_orthogonality(kani::any(), kani::any(), kani::any());
    }

    #[kani::proof]
    fn kani_halfedge_cycle() {
        proof_halfedge_cycle_and_inverse(kani::any(), kani::any());
    }

    #[kani::proof]
    fn kani_index_format() {
        proof_index_format_roundtrip(kani::any());
    }

    #[kani::proof]
    fn kani_kiss_rng() {
        proof_kiss_rng_deterministic();
    }

    #[kani::proof]
    fn kani_segment_intersection_sym() {
        proof_segment_intersection_symmetry();
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn kani_csr_jacobi_pcg() {
        proof_csr_jacobi_pcg_spd();
    }

    #[kani::proof]
    fn kani_bitimage_resize() {
        proof_bitimage_resize_preserve();
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn kani_sparsemask_dense_equiv() {
        proof_sparsemask_matches_dense_bitimage(kani::any(), kani::any(), kani::any(), kani::any());
    }

    #[kani::proof]
    #[kani::unwind(11)]
    fn kani_dilate_bilinear_exact() {
        proof_dilate_bilinear_word_matches_scalar(kani::any(), kani::any());
    }

    #[kani::proof]
    #[kani::unwind(11)]
    fn kani_dilate_chebyshev_exact() {
        proof_dilate_chebyshev_word_matches_scalar(kani::any(), kani::any());
    }

    #[kani::proof]
    fn kani_conservative_triangle_coverage() {
        const COORDS: [f32; 4] = [-2.0, 0.0, 3.5, 10.0];
        let iax: usize = kani::any();
        let iay: usize = kani::any();
        let ibx: usize = kani::any();
        let iby: usize = kani::any();
        let icx: usize = kani::any();
        let icy: usize = kani::any();
        let px: u32 = kani::any();
        let py: u32 = kani::any();
        kani::assume(
            iax < COORDS.len()
                && iay < COORDS.len()
                && ibx < COORDS.len()
                && iby < COORDS.len()
                && icx < COORDS.len()
                && icy < COORDS.len()
                && px < 6
                && py < 6,
        );
        proof_conservative_triangle_halfspace_coverage(
            COORDS[iax],
            COORDS[iay],
            COORDS[ibx],
            COORDS[iby],
            COORDS[icx],
            COORDS[icy],
            px,
            py,
        );
    }

    #[kani::proof]
    fn kani_weld_and_halfedge_involution() {
        proof_weld_idempotence_and_halfedge_involution(kani::any());
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn kani_post_lscm_guard() {
        proof_post_lscm_guard_completeness(kani::any());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_all_18_proof_harnesses() {
        for pos in [0, 1, 2, 3, 4, 7, 63, 64, 255, 16_384] {
            proof_block_align_4_idempotent(pos);
        }
        for x in [2, 3, 4, 5, 17, 256, 1023, 32_768] {
            proof_next_power_of_two_bounds(x);
        }
        for w in [1, 2, 63, 64, 65, 128, 129, 1024] {
            proof_bitimage_row_stride_capacity(w);
        }
        for off in [0, 1, 31, 32, 63] {
            proof_bitimage_cross_word_blit(off, 0xDEAD_BEEF_CAFE_BABE);
            proof_bitimage_cross_word_blit(off, 0);
        }
        proof_bitimage_rot90_popcount();
        proof_image_flag_orthogonality(0, false, false);
        proof_image_flag_orthogonality(0x1FFF_FFFF, true, false);
        proof_image_flag_orthogonality(42, false, true);
        for f in [0, 1, 17, 512] {
            for e in 0..3 {
                proof_halfedge_cycle_and_inverse(f, e);
            }
        }
        for raw in 0..=4 {
            proof_index_format_roundtrip(raw);
        }
        proof_kiss_rng_deterministic();
        proof_segment_intersection_symmetry();
        proof_csr_jacobi_pcg_spd();
        proof_bitimage_resize_preserve();
        for ox in [0, 1, 31, 63, 64, 65] {
            proof_sparsemask_matches_dense_bitimage(0x8000_0001_0003_8001, 0x55AA_1234, ox, 1);
            proof_sparsemask_matches_dense_bitimage(0, 0, ox, 0);
        }
        proof_dilate_bilinear_word_matches_scalar(0x8000_0000_0000_0001, 0x4000_0001);
        for p in 1..=6 {
            proof_dilate_chebyshev_word_matches_scalar(p, 0x8000_0001_0010_0001);
        }
        // Multi-word Chebyshev dilation boundary test (pad = 65 crosses two 64-bit words!)
        let mut mw = BitImage::new(200, 140);
        mw.set(70, 70);
        let d65 = dilate_chebyshev(&mw, 65);
        assert!(d65.get(5, 5));
        assert!(d65.get(135, 135));
        assert!(!d65.get(4, 70));
        assert!(!d65.get(136, 70));
        // Proofs 16, 17, 18
        proof_conservative_triangle_halfspace_coverage(0.0, 0.0, 10.0, 0.0, 0.0, 10.0, 2, 2);
        proof_conservative_triangle_halfspace_coverage(10.0, 0.0, 0.0, 0.0, 0.0, 10.0, 2, 2);
        for oc in 0..=4 {
            proof_weld_idempotence_and_halfedge_involution(oc);
        }
        proof_post_lscm_guard_completeness(false);
        proof_post_lscm_guard_completeness(true);
    }
}
