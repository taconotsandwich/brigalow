//! 100% safe (`#![forbid(unsafe_code)]`) WebAssembly SIMD128 bindings for `brigalow` mesh
//! parameterization and UV atlas packing, featuring both ergonomic `Box<[T]>` APIs and
//! zero-allocation `*Into` caller-buffer APIs.

#![forbid(unsafe_code)]
#![warn(clippy::pedantic)]
#![allow(
    clippy::must_use_candidate,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use brigalow::{AddMeshError, Atlas, ChartOptions, IndexFormat, MeshDecl, PackOptions, UvMeshDecl};
use wasm_bindgen::prelude::*;

/// Returns crate version and architecture capability summary.
#[wasm_bindgen(js_name = brigalowVersionInfo)]
pub fn brigalow_version_info() -> String {
    format!(
        "brigalow {} (xatlas C99 parity, LSCM Jacobi-PCG, SIMD128)",
        env!("CARGO_PKG_VERSION")
    )
}

/// Structured output returned by [`parameterize_mesh_wasm`] and [`pack_uv_mesh_wasm`].
#[wasm_bindgen]
pub struct WasmAtlasResult {
    width: u32,
    height: u32,
    atlas_count: u32,
    chart_count: u32,
    vertex_count: u32,
    index_count: u32,
    texels_per_unit: f32,
    uvs: Box<[f32]>,
    indices: Box<[u32]>,
    xrefs: Box<[u32]>,
    chart_indices: Box<[i32]>,
    image: Box<[u32]>,
}

#[wasm_bindgen]
impl WasmAtlasResult {
    #[wasm_bindgen(getter)]
    pub fn width(&self) -> u32 {
        self.width
    }

    #[wasm_bindgen(getter)]
    pub fn height(&self) -> u32 {
        self.height
    }

    #[wasm_bindgen(getter, js_name = atlasCount)]
    pub fn atlas_count(&self) -> u32 {
        self.atlas_count
    }

    #[wasm_bindgen(getter, js_name = chartCount)]
    pub fn chart_count(&self) -> u32 {
        self.chart_count
    }

    #[wasm_bindgen(getter, js_name = vertexCount)]
    pub fn vertex_count(&self) -> u32 {
        self.vertex_count
    }

    #[wasm_bindgen(getter, js_name = indexCount)]
    pub fn index_count(&self) -> u32 {
        self.index_count
    }

    #[wasm_bindgen(getter, js_name = texelsPerUnit)]
    pub fn texels_per_unit(&self) -> f32 {
        self.texels_per_unit
    }

    #[wasm_bindgen]
    pub fn uvs(&self) -> Box<[f32]> {
        self.uvs.clone()
    }

    #[wasm_bindgen]
    pub fn indices(&self) -> Box<[u32]> {
        self.indices.clone()
    }

    #[wasm_bindgen]
    pub fn xrefs(&self) -> Box<[u32]> {
        self.xrefs.clone()
    }

    #[wasm_bindgen(js_name = chartIndices)]
    pub fn chart_indices(&self) -> Box<[i32]> {
        self.chart_indices.clone()
    }

    #[wasm_bindgen]
    pub fn image(&self) -> Box<[u32]> {
        self.image.clone()
    }
}

fn extract_wasm_result(atlas: &Atlas) -> WasmAtlasResult {
    if let Some(m) = atlas.meshes().first() {
        let mut uvs = Vec::with_capacity(m.vertices.len() * 2);
        let mut xrefs = Vec::with_capacity(m.vertices.len());
        let mut chart_indices = Vec::with_capacity(m.vertices.len());
        for v in &m.vertices {
            uvs.push(v.uv[0]);
            uvs.push(v.uv[1]);
            xrefs.push(v.xref);
            chart_indices.push(v.chart_index);
        }
        #[allow(clippy::cast_possible_truncation)]
        WasmAtlasResult {
            width: atlas.width(),
            height: atlas.height(),
            atlas_count: atlas.atlas_count(),
            chart_count: atlas.chart_count(),
            vertex_count: m.vertices.len() as u32,
            index_count: m.indices.len() as u32,
            texels_per_unit: atlas.texels_per_unit(),
            uvs: uvs.into_boxed_slice(),
            indices: m.indices.clone().into_boxed_slice(),
            xrefs: xrefs.into_boxed_slice(),
            chart_indices: chart_indices.into_boxed_slice(),
            image: atlas.image().to_vec().into_boxed_slice(),
        }
    } else {
        WasmAtlasResult {
            width: 0,
            height: 0,
            atlas_count: 0,
            chart_count: 0,
            vertex_count: 0,
            index_count: 0,
            texels_per_unit: 0.0,
            uvs: Box::new([]),
            indices: Box::new([]),
            xrefs: Box::new([]),
            chart_indices: Box::new([]),
            image: Box::new([]),
        }
    }
}

/// Parameterizes and packs a 3D triangle mesh (`positions_xyz`, `indices`), returning a [`WasmAtlasResult`].
///
/// # Errors
/// Returns a `JsError` if `positions_xyz.len()` is not a multiple of 3 or mesh validation fails.
#[allow(clippy::too_many_arguments)]
#[wasm_bindgen(js_name = parameterizeMeshWasm)]
pub fn parameterize_mesh_wasm(
    positions_xyz: &[f32],
    indices: &[u32],
    resolution: u32,
    padding: u32,
    block_align: bool,
    brute_force: bool,
    create_image: bool,
) -> Result<WasmAtlasResult, JsError> {
    if !positions_xyz.len().is_multiple_of(3) {
        return Err(JsError::new("positions_xyz length must be a multiple of 3"));
    }
    let mut atlas = Atlas::new();
    let decl = MeshDecl::from_positions_and_indices(positions_xyz, indices);
    atlas
        .add_mesh(&decl)
        .map_err(|e| JsError::new(e.as_str()))?;
    let co = ChartOptions::default();
    let po = PackOptions {
        resolution,
        padding,
        block_align,
        brute_force,
        create_image,
        ..PackOptions::default()
    };
    atlas.generate(&co, &po);
    Ok(extract_wasm_result(&atlas))
}

/// Zero-allocation caller-buffer mesh parameterization writing directly into pre-allocated typed arrays
/// (supports arbitrary non-16-byte-aligned `subarray(1)` views).
///
/// `out_stats_8u32` receives `[add_err, width, height, atlas_count, chart_count, out_vertex_count, out_index_count, texels_per_unit_bits]`.
/// Returns `0` on full success (or mesh error in `out_stats_8u32[0]`), `-1` if `out_stats_8u32.len() < 8`,
/// or `1` if caller vertex/index slices were smaller than output counts.
#[allow(clippy::too_many_arguments)]
#[wasm_bindgen(js_name = parameterizeMeshInto)]
pub fn parameterize_mesh_into(
    positions_xyz: &[f32],
    indices: &[u32],
    resolution: u32,
    padding: u32,
    block_align: bool,
    brute_force: bool,
    out_stats_8u32: &mut [u32],
    out_uvs: &mut [f32],
    out_indices: &mut [u32],
    out_xrefs: &mut [u32],
) -> i32 {
    if out_stats_8u32.len() < 8 {
        return -1;
    }
    out_stats_8u32[..8].fill(0);
    if !positions_xyz.len().is_multiple_of(3) {
        out_stats_8u32[0] = AddMeshError::Error as u32;
        return 0;
    }

    let mut atlas = Atlas::new();
    let decl = MeshDecl::from_positions_and_indices(positions_xyz, indices);
    if let Err(e) = atlas.add_mesh(&decl) {
        out_stats_8u32[0] = e as u32;
        return 0;
    }
    let co = ChartOptions::default();
    let po = PackOptions {
        resolution,
        padding,
        block_align,
        brute_force,
        ..PackOptions::default()
    };
    atlas.generate(&co, &po);

    out_stats_8u32[0] = AddMeshError::Success as u32;
    out_stats_8u32[1] = atlas.width();
    out_stats_8u32[2] = atlas.height();
    out_stats_8u32[3] = atlas.atlas_count();
    out_stats_8u32[4] = atlas.chart_count();
    out_stats_8u32[7] = atlas.texels_per_unit().to_bits();

    let Some(m) = atlas.meshes().first() else {
        return 0;
    };
    #[allow(clippy::cast_possible_truncation)]
    {
        out_stats_8u32[5] = m.vertices.len() as u32;
        out_stats_8u32[6] = m.indices.len() as u32;
    }

    if out_uvs.len() < m.vertices.len() * 2
        || out_xrefs.len() < m.vertices.len()
        || out_indices.len() < m.indices.len()
    {
        return 1;
    }

    for (vi, vx) in m.vertices.iter().enumerate() {
        out_uvs[vi * 2] = vx.uv[0];
        out_uvs[vi * 2 + 1] = vx.uv[1];
        out_xrefs[vi] = vx.xref;
    }
    out_indices[..m.indices.len()].copy_from_slice(&m.indices);
    0
}

/// Packs an existing 2D UV mesh (`uvs_2f`, `indices`) into a non-overlapping UV atlas.
///
/// # Errors
/// Returns a `JsError` if `uvs_2f.len()` is odd or indices are invalid.
#[wasm_bindgen(js_name = packUvMeshWasm)]
pub fn pack_uv_mesh_wasm(
    uvs_2f: &[f32],
    indices: &[u32],
    resolution: u32,
    padding: u32,
    block_align: bool,
    create_image: bool,
) -> Result<WasmAtlasResult, JsError> {
    if !uvs_2f.len().is_multiple_of(2) {
        return Err(JsError::new("uvs_2f length must be a multiple of 2"));
    }
    #[allow(clippy::cast_possible_truncation)]
    let vc = (uvs_2f.len() / 2) as u32;
    #[allow(clippy::cast_possible_truncation)]
    let ic = indices.len() as u32;
    let decl = UvMeshDecl {
        vertex_uv_data: bytemuck::cast_slice(uvs_2f),
        vertex_stride: 8,
        vertex_count: vc,
        index_data: Some(bytemuck::cast_slice(indices)),
        index_count: ic,
        index_format: IndexFormat::UInt32,
        ..UvMeshDecl::default()
    };
    let mut atlas = Atlas::new();
    atlas
        .add_uv_mesh(&decl)
        .map_err(|e| JsError::new(e.as_str()))?;
    atlas.generate(
        &ChartOptions::default(),
        &PackOptions {
            resolution,
            padding,
            block_align,
            create_image,
            ..PackOptions::default()
        },
    );
    Ok(extract_wasm_result(&atlas))
}

/// Runs a multi-mesh parameterization & packing stress benchmark inside WASM linear memory.
/// Returns `[mesh_count, total_charts, total_out_vertices, total_out_indices, max_atlas_dim]`.
#[cfg(feature = "stress-bench")]
#[wasm_bindgen(js_name = runXatlasStressBenchWasm)]
pub fn run_xatlas_stress_bench_wasm(mesh_count: u32) -> Box<[f64]> {
    let mut total_charts = 0_u64;
    let mut total_verts = 0_u64;
    let mut total_indices = 0_u64;
    let mut max_dim = 0_u32;

    for m in 0..mesh_count {
        let seg_u = 10 + (m % 5) * 2;
        let seg_v = 6 + (m % 4) * 2;
        #[allow(clippy::cast_precision_loss)]
        let radius = 1.0 + 0.1 * ((m % 4) as f32);
        let (pos, idx) = build_uv_sphere(seg_u, seg_v, radius);
        let mut atlas = Atlas::new();
        let decl = MeshDecl::from_positions_and_indices(&pos, &idx);
        if atlas.add_mesh(&decl).is_ok() {
            atlas.generate(
                &ChartOptions::default(),
                &PackOptions {
                    resolution: 256,
                    padding: 1,
                    block_align: (m & 1) == 0,
                    ..PackOptions::default()
                },
            );
            total_charts += u64::from(atlas.chart_count());
            max_dim = max_dim.max(atlas.width()).max(atlas.height());
            if let Some(om) = atlas.meshes().first() {
                total_verts += om.vertices.len() as u64;
                total_indices += om.indices.len() as u64;
            }
        }
    }

    #[allow(clippy::cast_precision_loss)]
    Box::new([
        f64::from(mesh_count),
        total_charts as f64,
        total_verts as f64,
        total_indices as f64,
        f64::from(max_dim),
    ])
}

#[cfg(any(test, feature = "stress-bench"))]
fn build_uv_sphere(seg_u: u32, seg_v: u32, radius: f32) -> (Vec<f32>, Vec<u32>) {
    let mut pos = Vec::with_capacity(((seg_u + 1) * (seg_v + 1) * 3) as usize);
    let mut idx = Vec::with_capacity((seg_u * seg_v * 6) as usize);
    for v in 0..=seg_v {
        #[allow(clippy::cast_precision_loss)]
        let phi = core::f32::consts::PI * (v as f32) / (seg_v as f32);
        for u in 0..=seg_u {
            #[allow(clippy::cast_precision_loss)]
            let theta = 2.0 * core::f32::consts::PI * (u as f32) / (seg_u as f32);
            pos.push(radius * phi.sin() * theta.cos());
            pos.push(radius * phi.cos());
            pos.push(radius * phi.sin() * theta.sin());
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_into_and_sphere_host_and_miri_test() {
        assert!(brigalow_version_info().contains("brigalow"));
        let (su, sv, res) = if cfg!(miri) { (4, 3, 16) } else { (8, 6, 128) };
        let (pos, idx) = build_uv_sphere(su, sv, 1.0);
        let mut stats = [0_u32; 9];
        let mut uvs = vec![0.0_f32; 512];
        let mut out_idx = vec![0_u32; 512];
        let mut out_xref = vec![0_u32; 256];
        // Odd subarray(1) offset simulation
        let rc = parameterize_mesh_into(
            &pos,
            &idx,
            res,
            1,
            true,
            false,
            &mut stats[1..],
            &mut uvs[1..],
            &mut out_idx[1..],
            &mut out_xref[1..],
        );
        assert_eq!(rc, 0);
        assert_eq!(stats[1], 0); // AddMeshError::Success
        assert!(stats[2] > 0 && stats[3] > 0);
        assert!(stats[5] >= 2); // Curved sphere segmented into >= 2 disk charts
        assert_eq!(stats[7] as usize, idx.len());
    }
}
