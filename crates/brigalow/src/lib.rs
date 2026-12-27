//! `brigalow` (*Acacia harpophylla*) — 100% safe (`#![forbid(unsafe_code)]`), `#![no_std]` + `alloc`
//! 3D mesh parameterization (`Planar` / `Ortho` / `LSCM` / `Piecewise`) and UV atlas packing crate
//! with 1:1 pipeline and C99 ABI parity with Jonathan Young's [`jpcy/xatlas`](https://github.com/jpcy/xatlas).
//!
//! ## Quick Start
//!
//! ```
//! # #[cfg(feature = "alloc")]
//! # {
//! use brigalow::{Atlas, ChartOptions, MeshDecl, PackOptions};
//!
//! let positions: [f32; 12] = [
//!     0.0, 0.0, 0.0,
//!     1.0, 0.0, 0.0,
//!     1.0, 1.0, 0.0,
//!     0.0, 1.0, 0.0,
//! ];
//! let indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
//!
//! let mut atlas = Atlas::new();
//! atlas
//!     .add_mesh(&MeshDecl::from_positions_and_indices(&positions, &indices))
//!     .unwrap();
//! atlas.generate(&ChartOptions::default(), &PackOptions::default());
//!
//! assert_eq!(atlas.chart_count(), 1);
//! assert!(atlas.width() > 0 && atlas.height() > 0);
//! # }
//! ```

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs, clippy::pedantic)]
#![allow(
    clippy::module_name_repetitions,
    clippy::many_single_char_names,
    clippy::similar_names
)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(any(feature = "std", test))]
extern crate std;

#[cfg(feature = "alloc")]
use alloc::boxed::Box;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(all(feature = "alloc", any(kani, test)))]
mod kani_proofs;
#[cfg(feature = "alloc")]
mod mesh;
#[cfg(feature = "alloc")]
pub mod pack;
#[cfg(feature = "alloc")]
pub mod param;
#[cfg(all(feature = "alloc", test))]
mod segment;
pub mod types;
#[cfg(feature = "alloc")]
mod xatlas_math;
#[cfg(feature = "alloc")]
mod xatlas_mesh;
#[cfg(feature = "alloc")]
mod xatlas_pack;
#[cfg(feature = "alloc")]
mod xatlas_param;
#[cfg(feature = "alloc")]
mod xatlas_segment;

#[cfg(feature = "alloc")]
pub use pack::{align_to_block4, next_power_of_two_u32, BitImage, KissRng};
#[cfg(feature = "alloc")]
pub use param::{segments_properly_intersect_2d, CsrMatrix, ParamCallback};
pub use types::{
    AddMeshError, ChartOptions, ChartType, CustomParamFn, IndexFormat, MeshDecl, PackOptions,
    ProgressCategory, ProgressFn, UvMeshDecl, Vertex, DEFAULT_WELD_EPSILON, IMAGE_CHART_INDEX_MASK,
    IMAGE_HAS_CHART_INDEX_BIT, IMAGE_IS_BILINEAR_BIT, IMAGE_IS_PADDING_BIT,
};
#[cfg(feature = "alloc")]
pub use types::{Chart, Mesh};

#[cfg(feature = "alloc")]
use mesh::InternalMesh;
#[cfg(feature = "alloc")]
use xatlas_mesh::XaMesh;
#[cfg(feature = "alloc")]
use xatlas_pack::{pack_and_build_xatlas_meshes, XaComputedMesh};
#[cfg(feature = "alloc")]
use xatlas_param::{XaParamMeshResult, XaUvMeshResult};

/// Stateful UV parameterization and atlas-packing context matching `xatlas::Atlas`.
///
/// Supports multi-mesh ingestion ([`Atlas::add_mesh`], [`Atlas::add_uv_mesh`]), chart segmentation
/// and parameterization ([`Atlas::compute_charts`]), re-callable atlas packing with distinct
/// [`PackOptions`] ([`Atlas::pack_charts`]), one-shot generation ([`Atlas::generate`]), and
/// cancellable progress reporting ([`Atlas::set_progress_callback`]).
#[cfg(feature = "alloc")]
pub struct Atlas {
    input_meshes: Vec<InternalMesh>,
    computed_meshes: Vec<XaComputedMesh>,
    charts_computed: bool,
    output_meshes: Vec<Mesh>,
    image: Vec<u32>,
    utilization: Vec<f32>,
    width: u32,
    height: u32,
    num_atlases: u32,
    chart_count: u32,
    texels_per_unit: f32,
    progress_cb: Option<Box<dyn FnMut(ProgressCategory, i32) -> bool + Send>>,
}

#[cfg(feature = "alloc")]
impl Default for Atlas {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "alloc")]
impl core::fmt::Debug for Atlas {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Atlas")
            .field("input_mesh_count", &self.input_meshes.len())
            .field("output_mesh_count", &self.output_meshes.len())
            .field("width", &self.width)
            .field("height", &self.height)
            .field("atlas_count", &self.num_atlases)
            .field("chart_count", &self.chart_count)
            .field("texels_per_unit", &self.texels_per_unit)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "alloc")]
impl Atlas {
    /// Creates an empty [`Atlas`] context (`xatlasCreate`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            input_meshes: Vec::new(),
            computed_meshes: Vec::new(),
            charts_computed: false,
            output_meshes: Vec::new(),
            image: Vec::new(),
            utilization: Vec::new(),
            width: 0,
            height: 0,
            num_atlases: 0,
            chart_count: 0,
            texels_per_unit: 0.0,
            progress_cb: None,
        }
    }

    /// Installs or clears a progress callback returning `true` to continue or `false` to cancel.
    pub fn set_progress_callback<F>(&mut self, callback: Option<F>)
    where
        F: FnMut(ProgressCategory, i32) -> bool + Send + 'static,
    {
        self.progress_cb = callback.map(|f| {
            let b: Box<dyn FnMut(ProgressCategory, i32) -> bool + Send> = Box::new(f);
            b
        });
    }

    /// Validates and adds a 3D mesh (`xatlasAddMesh`).
    ///
    /// # Errors
    /// Returns [`AddMeshError`] if buffer lengths, strides, polygon face counts, or shifted vertex
    /// indices are invalid.
    pub fn add_mesh(&mut self, decl: &MeshDecl<'_>) -> Result<(), AddMeshError> {
        let im = InternalMesh::from_mesh_decl(decl)?;
        self.input_meshes.push(im);
        self.charts_computed = false;
        Ok(())
    }

    /// Waits for any queued mesh ingestion jobs (`xatlasAddMeshJoin`; immediate no-op when synchronous).
    #[inline]
    pub fn add_mesh_join(&mut self) {}

    /// Validates and adds a pre-parameterized 2D UV mesh (`xatlasAddUvMesh`).
    ///
    /// # Errors
    /// Returns [`AddMeshError`] if UV buffer strides or indices are invalid.
    pub fn add_uv_mesh(&mut self, decl: &UvMeshDecl<'_>) -> Result<(), AddMeshError> {
        let im = InternalMesh::from_uv_mesh_decl(decl)?;
        self.input_meshes.push(im);
        self.charts_computed = false;
        Ok(())
    }

    /// Segments all added meshes into disk-like charts and solves UV parameterizations (`xatlasComputeCharts`).
    pub fn compute_charts(&mut self, options: &ChartOptions) {
        self.compute_charts_with_custom_param(options, None);
    }

    /// Segments and parameterizes all added meshes, optionally invoking a stateful custom parameterizer
    /// callback (used by `brigalow-ffi` to bridge C99 `xatlasParameterizeFunc`).
    pub fn compute_charts_with_custom_param(
        &mut self,
        options: &ChartOptions,
        mut external_param: Option<ParamCallback<'_>>,
    ) {
        self.clear_packed_outputs();
        self.computed_meshes = Vec::new();
        self.charts_computed = false;

        if !self.report_progress(ProgressCategory::AddMesh, 0) {
            return;
        }
        if !self.report_progress(ProgressCategory::AddMesh, 100) {
            return;
        }

        if !self.report_progress(ProgressCategory::ComputeCharts, 0) {
            return;
        }

        let total_meshes = self.input_meshes.len().max(1);
        let mut computed_meshes = Vec::with_capacity(self.input_meshes.len());
        let mut total_charts = 0_usize;

        for mi in 0..self.input_meshes.len() {
            let im = &self.input_meshes[mi];
            if im.is_uv_mesh {
                let uvs = im.input_uvs.as_deref().unwrap_or(&[]);
                let flat_indices: Vec<u32> = im
                    .tri_orig_verts
                    .iter()
                    .flat_map(|t| t.iter().copied())
                    .collect();
                let res = XaUvMeshResult::compute(
                    uvs,
                    &flat_indices,
                    &im.tri_ignored,
                    &im.tri_material,
                    im.has_materials,
                );
                total_charts += res.charts.len();
                computed_meshes.push(XaComputedMesh::UvMesh(res));
            } else {
                let xa_mesh = XaMesh::from_internal_mesh(im);
                let res = XaParamMeshResult::compute(&xa_mesh, options, &mut external_param);
                for grp in &res.chart_groups {
                    total_charts += grp.charts.len();
                }
                computed_meshes.push(XaComputedMesh::Mesh3D(res));
            }

            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let pct = (((mi + 1) * 100) / total_meshes) as i32;
            if !self.report_progress(ProgressCategory::ComputeCharts, pct) {
                return;
            }
        }

        #[allow(clippy::cast_possible_truncation)]
        {
            self.chart_count = total_charts as u32;
        }
        self.computed_meshes = computed_meshes;
        self.charts_computed = true;
    }

    /// Rasterizes and packs previously computed charts into 1 or more atlas pages and builds output
    /// meshes (`xatlasPackCharts`). Can be called repeatedly with different [`PackOptions`].
    pub fn pack_charts(&mut self, options: &PackOptions) {
        self.clear_packed_outputs();
        if !self.charts_computed {
            return;
        }
        if !self.report_progress(ProgressCategory::PackCharts, 0) {
            return;
        }
        let packed = pack_and_build_xatlas_meshes(&mut self.computed_meshes, options);
        if !self.report_progress(ProgressCategory::PackCharts, 100) {
            return;
        }
        if !self.report_progress(ProgressCategory::BuildOutputMeshes, 0) {
            return;
        }
        if !self.report_progress(ProgressCategory::BuildOutputMeshes, 100) {
            return;
        }

        self.output_meshes = packed.meshes;
        self.image = packed.image;
        self.utilization = packed.utilization;
        self.width = packed.width;
        self.height = packed.height;
        self.num_atlases = packed.atlas_count;
        self.chart_count = packed.chart_count;
        self.texels_per_unit = packed.texels_per_unit;
    }

    /// Runs [`Atlas::compute_charts`] followed by [`Atlas::pack_charts`] (`xatlasGenerate`).
    pub fn generate(&mut self, chart_options: &ChartOptions, pack_options: &PackOptions) {
        self.compute_charts(chart_options);
        if self.charts_computed {
            self.pack_charts(pack_options);
        }
    }

    /// Runs `compute_charts_with_custom_param` followed by [`Atlas::pack_charts`].
    pub fn generate_with_custom_param(
        &mut self,
        chart_options: &ChartOptions,
        pack_options: &PackOptions,
        external_param: Option<ParamCallback<'_>>,
    ) {
        self.compute_charts_with_custom_param(chart_options, external_param);
        if self.charts_computed {
            self.pack_charts(pack_options);
        }
    }

    /// Parameterized output meshes (`len == added_mesh_count` once `pack_charts` completes; `0` if cancelled).
    #[must_use = "returns the packed output meshes"]
    #[inline]
    pub fn meshes(&self) -> &[Mesh] {
        &self.output_meshes
    }

    /// Optional 32-bit occupancy/chart-index debug bitmap (`width * height * atlas_count` elements when `PackOptions::create_image` is `true`).
    #[must_use]
    #[inline]
    pub fn image(&self) -> &[u32] {
        &self.image
    }

    /// Per-atlas-page texel utilization ratios in `[0.0, 1.0]` (`len == atlas_count`).
    #[must_use]
    #[inline]
    pub fn utilization(&self) -> &[f32] {
        &self.utilization
    }

    /// Packed atlas page width in texels.
    #[must_use]
    #[inline]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Packed atlas page height in texels.
    #[must_use]
    #[inline]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Number of packed atlas pages (`0` if empty).
    #[must_use]
    #[inline]
    pub const fn atlas_count(&self) -> u32 {
        self.num_atlases
    }

    /// Total number of charts across all meshes in this atlas.
    #[must_use]
    #[inline]
    pub const fn chart_count(&self) -> u32 {
        self.chart_count
    }

    /// Number of completed output meshes.
    #[must_use]
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    pub fn mesh_count(&self) -> u32 {
        self.output_meshes.len() as u32
    }

    /// Solved or user-specified texels-per-world-unit scale factor.
    #[must_use]
    #[inline]
    pub const fn texels_per_unit(&self) -> f32 {
        self.texels_per_unit
    }

    fn clear_packed_outputs(&mut self) {
        self.output_meshes.clear();
        self.image.clear();
        self.utilization.clear();
        self.width = 0;
        self.height = 0;
        self.num_atlases = 0;
        self.texels_per_unit = 0.0;
    }

    fn report_progress(&mut self, cat: ProgressCategory, pct: i32) -> bool {
        if let Some(cb) = self.progress_cb.as_mut() {
            cb(cat, pct)
        } else {
            true
        }
    }
}
