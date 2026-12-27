#!/usr/bin/env python3
"""
24-Mutant Semantic Fault-Injection Audit for `brigalow` (xatlas port).
"""
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent

MUTANTS = [
    ("M01_types_chart_mask", "crates/brigalow/src/types.rs", "IMAGE_CHART_INDEX_MASK: u32 = 0x1FFF_FFFF;", "IMAGE_CHART_INDEX_MASK: u32 = 0x0FFF_FFFF;"),
    ("M02_types_has_chart_bit", "crates/brigalow/src/types.rs", "IMAGE_HAS_CHART_INDEX_BIT: u32 = 0x8000_0000;", "IMAGE_HAS_CHART_INDEX_BIT: u32 = 0x4000_0000;"),
    ("M03_types_bilinear_bit", "crates/brigalow/src/types.rs", "IMAGE_IS_BILINEAR_BIT: u32 = 0x4000_0000;", "IMAGE_IS_BILINEAR_BIT: u32 = 0x2000_0000;"),
    ("M04_types_uint32_size", "crates/brigalow/src/types.rs", "Self::UInt32 => 4,", "Self::UInt32 => 2,"),
    ("M05_mesh_halfedge_next", "crates/brigalow/src/mesh.rs", "if e == 2 { 0 } else { e + 1 }", "if e == 2 { 1 } else { e + 1 }"),
    ("M06_mesh_halfedge_prev", "crates/brigalow/src/mesh.rs", "if e == 0 { 2 } else { e - 1 }", "if e == 0 { 1 } else { e - 1 }"),
    ("M07_mesh_index_offset_sub", "crates/brigalow/src/mesh.rs", "let shifted = raw + i64::from(index_offset);", "let shifted = raw - i64::from(index_offset);"),
    ("M08_mesh_oor_invert", "crates/brigalow/src/mesh.rs", "if shifted < 0 || shifted >= i64::from(vertex_count)", "if shifted < 0 && shifted >= i64::from(vertex_count)"),
    ("M09_mesh_ngon_min3", "crates/brigalow/src/mesh.rs", "if cnt < 3 {", "if cnt > 99 {"),
    ("M10_segment_coplanar_dot", "crates/brigalow/src/xatlas_segment.rs", "data.face_normals[face as usize].dot(data.face_normals[ofu]),\n                        1.0_f32,\n                        K_EPSILON,", "data.face_normals[face as usize].dot(data.face_normals[ofu]),\n                        1.0_f32,\n                        2.5_f32,"),
    ("M11_segment_euler_disk", "crates/brigalow/src/segment.rs", "(num_v + num_f) == (num_e + 1)", "(num_v + num_f) == (num_e + 5)"),
    ("M12_param_csr_alpha_sub", "crates/brigalow/src/param.rs", "x[i] += alpha * p[i];", "x[i] -= alpha * p[i];"),
    ("M13_param_csr_r_add", "crates/brigalow/src/param.rs", "r[i] -= alpha * ap[i];", "r[i] += alpha * ap[i];"),
    ("M14_param_seg_intersect", "crates/brigalow/src/param.rs", "(o1 * o2 < 0.0) && (o3 * o4 < 0.0)", "(o1 * o2 > 0.0) && (o3 * o4 > 0.0)"),
    ("M15_pack_block_align4", "crates/brigalow/src/pack.rs", "pos.saturating_add(3) & !3_u32", "pos.saturating_add(1) & !1_u32"),
    ("M16_pack_next_pow2", "crates/brigalow/src/pack.rs", "v |= v >> 16;", "v &= v >> 16;"),
    ("M17_pack_row_stride", "crates/brigalow/src/pack.rs", "let row_stride = width.saturating_add(63) >> 6;", "let row_stride = width >> 6;"),
    ("M18_pack_can_blit_invert", "crates/brigalow/src/pack.rs", "if (self.words[word_idx] & new_w0) != 0 {", "if (self.words[word_idx] & new_w0) == u64::MAX {"),
    ("M19_pack_blit_clear", "crates/brigalow/src/pack.rs", "self.words[word_idx] |= mask << bit_off;", "self.words[word_idx] &= !(mask << bit_off);"),
    ("M20_pack_rot90_drop", "crates/brigalow/src/pack.rs", "out.set(self.height - 1 - y, x);", "// mutated out"),
    ("M21_pack_ignored_atlas_idx", "crates/brigalow/src/xatlas_pack.rs", "for &src_v in &res.invalid_geometry.vertices {\n                    vertices.push(Vertex {\n                        atlas_index: -1,\n                        chart_index: -1,", "for &src_v in &res.invalid_geometry.vertices {\n                    vertices.push(Vertex {\n                        atlas_index: -1,\n                        chart_index: 7,"),
    ("M22_lib_cancel_ignore", "crates/brigalow/src/lib.rs", "if !self.report_progress(ProgressCategory::PackCharts, 0) {", "if false && !self.report_progress(ProgressCategory::PackCharts, 0) {"),
    ("M23_ffi_null_create_err", "crates/brigalow-ffi/src/lib.rs", "if atlas.is_null() || mesh_decl.is_null() {", "if false && atlas.is_null() {"),
    ("M24_ffi_vertex_count_zero", "crates/brigalow-ffi/src/lib.rs", "vertex_count: vtx_vec.len() as u32,", "vertex_count: 0,"),
]


def main() -> int:
    t0 = time.perf_counter()
    killed = 0
    survivors = []
    print(f"=== BRIGALOW 24-MUTANT SEMANTIC AUDIT ({len(MUTANTS)} mutants) ===", flush=True)
    for name, rel_path, needle, replacement in MUTANTS:
        fpath = ROOT / rel_path
        orig = fpath.read_text()
        if orig.count(needle) != 1:
            print(f"[ERROR] {name}: expected 1 occurrence of needle in {rel_path}, found {orig.count(needle)}")
            return 2
        try:
            fpath.write_text(orig.replace(needle, replacement, 1))
            res = subprocess.run(
                [
                    "cargo",
                    "test",
                    "--offline",
                    "--locked",
                    "-p",
                    "brigalow",
                    "-p",
                    "brigalow-ffi",
                    "--lib",
                    "--test",
                    "behavior_parity",
                    "--test",
                    "redteam_regressions",
                    "--quiet",
                ],
                cwd=str(ROOT),
                env={**__import__("os").environ, "PROPTEST_CASES": "4"},
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                killed += 1
                print(f"[KILLED] {name}", flush=True)
            else:
                survivors.append(name)
                print(f"[SURVIVED] {name}", flush=True)
        finally:
            fpath.write_text(orig)

    elapsed = time.perf_counter() - t0
    pct = (100.0 * killed) / len(MUTANTS)
    print(f"MUTATION SUMMARY: {killed}/{len(MUTANTS)} killed ({pct:.1f}%), {len(survivors)} survivors in {elapsed:.2f} s")
    return 0 if not survivors else 1


if __name__ == "__main__":
    sys.exit(main())
