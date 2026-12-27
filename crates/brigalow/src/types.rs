//! Core `xatlas`-compatible data types, bitflags, option structs, and output mesh structures.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::fmt;

/// Mask extracting the 29-bit chart index from an `Atlas::image` texel (`0x1FFF_FFFF`).
pub const IMAGE_CHART_INDEX_MASK: u32 = 0x1FFF_FFFF;
/// Bit set on `Atlas::image` texels covered by a chart (`0x8000_0000`).
pub const IMAGE_HAS_CHART_INDEX_BIT: u32 = 0x8000_0000;
/// Bit set on `Atlas::image` texels added by bilinear footprint expansion (`0x4000_0000`).
pub const IMAGE_IS_BILINEAR_BIT: u32 = 0x4000_0000;
/// Bit set on `Atlas::image` texels added by chart padding dilation (`0x2000_0000`).
pub const IMAGE_IS_PADDING_BIT: u32 = 0x2000_0000;

/// Default spatial welding epsilon (`FLT_EPSILON` = `1.192_092_9e-7_f32`) matching `xatlas::MeshDecl`.
pub const DEFAULT_WELD_EPSILON: f32 = 1.192_092_9e-7_f32;

/// Parameterization method applied to an output [`Chart`] (`xatlasChartType`).
#[must_use]
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ChartType {
    /// Coplanar connected component projected directly onto its plane (`0`).
    #[default]
    Planar = 0,
    /// Low-distortion chart projected onto its best-fit orthogonal proxy plane (`1`).
    Ortho = 1,
    /// Curved chart parameterized via Least-Squares Conformal Maps (`2`).
    Lscm = 2,
    /// Fallback chart split piecewise to eliminate triangle flips or boundary self-overlap (`3`).
    Piecewise = 3,
    /// Unassigned or degenerate chart (`4`).
    Invalid = 4,
}

/// Element type of an input index buffer (`xatlasIndexFormat`).
#[must_use]
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum IndexFormat {
    /// 16-bit unsigned indices (`u16`, `0`).
    #[default]
    UInt16 = 0,
    /// 32-bit unsigned indices (`u32`, `1`).
    UInt32 = 1,
}

impl IndexFormat {
    /// Parses a raw C enum value (`0` or `1`).
    #[must_use]
    #[inline]
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::UInt16),
            1 => Some(Self::UInt32),
            _ => None,
        }
    }

    /// Size in bytes of one index element (`2` or `4`).
    #[must_use]
    #[inline]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::UInt16 => 2,
            Self::UInt32 => 4,
        }
    }
}

/// Status / error code returned by `Atlas::add_mesh` and `Atlas::add_uv_mesh` (`xatlasAddMeshError`).
#[must_use]
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AddMeshError {
    /// Mesh validated and ingested (`0`).
    Success = 0,
    /// Unspecified or null-buffer error (`1`).
    Error = 1,
    /// At least one index (after applying `index_offset`) is `< 0` or `>= vertex_count` (`2`).
    IndexOutOfRange = 2,
    /// At least one entry in `face_vertex_count` is `< 3` (`3`).
    InvalidFaceVertexCount = 3,
    /// `index_count` is not a multiple of 3 (or does not match `sum(face_vertex_count)`) (`4`).
    InvalidIndexCount = 4,
}

impl AddMeshError {
    /// Human-readable static description matching `xatlasAddMeshErrorString`.
    #[must_use]
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Success => "Success",
            Self::Error => "Error",
            Self::IndexOutOfRange => "IndexOutOfRange",
            Self::InvalidFaceVertexCount => "InvalidFaceVertexCount",
            Self::InvalidIndexCount => "InvalidIndexCount",
        }
    }
}

impl fmt::Display for AddMeshError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(feature = "std")]
impl std::error::Error for AddMeshError {}

/// Pipeline phase reported to a [`ProgressFn`] (`xatlasProgressCategory`).
#[must_use]
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ProgressCategory {
    /// Mesh ingestion and half-edge topology construction (`0`).
    AddMesh = 0,
    /// Chart segmentation and UV parameterization (`1`).
    ComputeCharts = 1,
    /// Chart rasterization and UV atlas packing (`2`).
    PackCharts = 2,
    /// Output vertex/index buffer assembly (`3`).
    BuildOutputMeshes = 3,
}

impl ProgressCategory {
    /// Human-readable static description matching `xatlasProgressCategoryString`.
    #[must_use]
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AddMesh => "AddMesh",
            Self::ComputeCharts => "ComputeCharts",
            Self::PackCharts => "PackCharts",
            Self::BuildOutputMeshes => "BuildOutputMeshes",
        }
    }
}

/// Custom per-chart parameterization callback (`positions_3f`, `out_texcoords_2f`, `indices_3u32`).
pub type CustomParamFn = fn(&[[f32; 3]], &mut [[f32; 2]], &[u32]);

/// Progress callback returning `true` to continue or `false` to cancel pipeline execution.
pub type ProgressFn<'a> = &'a mut dyn FnMut(ProgressCategory, i32) -> bool;

/// Strided 3D mesh input declaration (`xatlasMeshDecl`).
#[must_use]
#[derive(Copy, Clone, Debug)]
pub struct MeshDecl<'a> {
    /// Raw byte buffer containing 3D vertex positions (`[f32; 3]` at `vertex_position_stride`).
    pub vertex_position_data: &'a [u8],
    /// Optional raw byte buffer containing vertex normals (`[f32; 3]` at `vertex_normal_stride`).
    pub vertex_normal_data: Option<&'a [u8]>,
    /// Optional raw byte buffer containing input vertex UVs (`[f32; 2]` at `vertex_uv_stride`).
    pub vertex_uv_data: Option<&'a [u8]>,
    /// Optional raw byte buffer containing indices (`u16` or `u32` per `index_format`).
    pub index_data: Option<&'a [u8]>,
    /// Optional per-face ignore flags (`len >= face_count`).
    pub face_ignore_data: Option<&'a [bool]>,
    /// Optional per-face material IDs (`len >= face_count`).
    pub face_material_data: Option<&'a [u32]>,
    /// Optional per-face vertex counts for N-gon fan triangulation (`len == face_count`, each `>= 3`).
    pub face_vertex_count: Option<&'a [u8]>,
    /// Number of input vertices.
    pub vertex_count: u32,
    /// Byte stride between consecutive vertex positions (`>= 12`, defaults to `12` if `0`).
    pub vertex_position_stride: u32,
    /// Byte stride between consecutive vertex normals (`>= 12`, defaults to `12` if `0`).
    pub vertex_normal_stride: u32,
    /// Byte stride between consecutive input UVs (`>= 8`, defaults to `8` if `0`).
    pub vertex_uv_stride: u32,
    /// Number of indices in `index_data` (`0` for unindexed triangle soup).
    pub index_count: u32,
    /// Signed offset added to every raw index before vertex lookup (`raw_idx + index_offset`).
    pub index_offset: i32,
    /// Number of polygonal faces when `face_vertex_count` is provided (`0` for pure triangles).
    pub face_count: u32,
    /// Format of `index_data`.
    pub index_format: IndexFormat,
    /// Spatial welding distance threshold (`1.1920929e-7` default).
    pub epsilon: f32,
}

impl Default for MeshDecl<'_> {
    #[inline]
    fn default() -> Self {
        Self {
            vertex_position_data: &[],
            vertex_normal_data: None,
            vertex_uv_data: None,
            index_data: None,
            face_ignore_data: None,
            face_material_data: None,
            face_vertex_count: None,
            vertex_count: 0,
            vertex_position_stride: 0,
            vertex_normal_stride: 0,
            vertex_uv_stride: 0,
            index_count: 0,
            index_offset: 0,
            face_count: 0,
            index_format: IndexFormat::UInt16,
            epsilon: DEFAULT_WELD_EPSILON,
        }
    }
}

impl<'a> MeshDecl<'a> {
    /// Convenience constructor from tightly packed `f32` positions (`[x, y, z, ...]`) and `u32` triangle indices.
    #[inline]
    pub fn from_positions_and_indices(positions_xyz: &'a [f32], indices: &'a [u32]) -> Self {
        #[allow(clippy::cast_possible_truncation)]
        let vertex_count = (positions_xyz.len() / 3) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let index_count = indices.len() as u32;
        Self {
            vertex_position_data: bytemuck::cast_slice(positions_xyz),
            vertex_position_stride: 12,
            vertex_count,
            index_data: Some(bytemuck::cast_slice(indices)),
            index_count,
            index_format: IndexFormat::UInt32,
            ..Self::default()
        }
    }
}

/// Pre-parameterized 2D UV mesh input declaration (`xatlasUvMeshDecl`).
#[must_use]
#[derive(Copy, Clone, Debug)]
pub struct UvMeshDecl<'a> {
    /// Raw byte buffer containing 2D UVs (`[f32; 2]` at `vertex_stride`).
    pub vertex_uv_data: &'a [u8],
    /// Optional raw index buffer (`u16` or `u32`).
    pub index_data: Option<&'a [u8]>,
    /// Optional per-triangle material IDs.
    pub face_material_data: Option<&'a [u32]>,
    /// Number of UV vertices.
    pub vertex_count: u32,
    /// Byte stride between UV vertices (`>= 8`, defaults to `8` if `0`).
    pub vertex_stride: u32,
    /// Number of indices (`0` for unindexed triangles).
    pub index_count: u32,
    /// Signed index offset added to every raw index.
    pub index_offset: i32,
    /// Element format of `index_data`.
    pub index_format: IndexFormat,
}

impl Default for UvMeshDecl<'_> {
    #[inline]
    fn default() -> Self {
        Self {
            vertex_uv_data: &[],
            index_data: None,
            face_material_data: None,
            vertex_count: 0,
            vertex_stride: 0,
            index_count: 0,
            index_offset: 0,
            index_format: IndexFormat::UInt16,
        }
    }
}

/// Chart segmentation and UV parameterization options (`xatlasChartOptions`).
#[must_use]
#[derive(Copy, Clone, Debug)]
pub struct ChartOptions {
    /// Optional custom parameterization callback overriding built-in LSCM.
    pub param_func: Option<CustomParamFn>,
    /// Maximum world-space chart area (`0.0` = unlimited).
    pub max_chart_area: f32,
    /// Maximum world-space chart perimeter (`0.0` = unlimited).
    pub max_boundary_length: f32,
    /// Proxy normal deviation penalty weight (`2.0` default).
    pub normal_deviation_weight: f32,
    /// Chart roundness penalty weight (`0.01` default).
    pub roundness_weight: f32,
    /// Boundary straightness penalty weight (`6.0` default).
    pub straightness_weight: f32,
    /// Normal-discontinuity seam weight (`4.0` default).
    pub normal_seam_weight: f32,
    /// UV-discontinuity seam weight (`0.5` default).
    pub texture_seam_weight: f32,
    /// Maximum total candidate face cost (`2.0` default).
    pub max_cost: f32,
    /// Number of Lloyd seed-recentering iterations (`1` default).
    pub max_iterations: u32,
    /// Use input mesh UVs to seed chart boundaries when available (`false` default).
    pub use_input_mesh_uvs: bool,
    /// Enforce consistent triangle winding inside charts (`false` default).
    pub fix_winding: bool,
}

impl Default for ChartOptions {
    #[inline]
    fn default() -> Self {
        Self {
            param_func: None,
            max_chart_area: 0.0,
            max_boundary_length: 0.0,
            normal_deviation_weight: 2.0,
            roundness_weight: 0.01,
            straightness_weight: 6.0,
            normal_seam_weight: 4.0,
            texture_seam_weight: 0.5,
            max_cost: 2.0,
            max_iterations: 1,
            use_input_mesh_uvs: false,
            fix_winding: false,
        }
    }
}

/// UV chart rasterization and atlas packing options (`xatlasPackOptions`).
#[must_use]
#[derive(Copy, Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[allow(clippy::struct_excessive_bools)]
pub struct PackOptions {
    /// Charts larger than this texel dimension are scaled down (`0` = no limit).
    pub max_chart_size: u32,
    /// Exterior texel padding around every chart (`0` default).
    pub padding: u32,
    /// World units -> texel scale (`0.0` = auto-fit to `resolution`).
    pub texels_per_unit: f32,
    /// Target atlas resolution (`0` = automatic sizing).
    pub resolution: u32,
    /// Reserve extra texels for 2x2 bilinear filtering (`true` default).
    pub bilinear: bool,
    /// Align every chart's upper-left corner to 4x4 block-compression boundaries (`false` default).
    pub block_align: bool,
    /// Slower exhaustive placement search for higher packing density (`false` default).
    pub brute_force: bool,
    /// Populate `Atlas::image` occupancy/chart-index debug bitmap (`false` default).
    pub create_image: bool,
    /// Pre-rotate each chart to its minimum-area bounding box (`true` default).
    pub rotate_charts_to_axis: bool,
    /// Allow 90-degree chart rotations during packing (`true` default).
    pub rotate_charts: bool,
}

impl Default for PackOptions {
    #[inline]
    fn default() -> Self {
        Self {
            max_chart_size: 0,
            padding: 0,
            texels_per_unit: 0.0,
            resolution: 0,
            bilinear: true,
            block_align: false,
            brute_force: false,
            create_image: false,
            rotate_charts_to_axis: true,
            rotate_charts: true,
        }
    }
}

/// Contiguous UV chart belonging to an output [`Mesh`] (`xatlasChart`).
#[cfg(feature = "alloc")]
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Chart {
    /// Original triangulated face indices belonging to this chart.
    pub faces: Vec<u32>,
    /// Destination atlas page index (`0..atlas_count`).
    pub atlas_index: u32,
    /// Parameterization method used for this chart.
    pub chart_type: ChartType,
    /// Material ID shared by faces in this chart.
    pub material: u32,
}

/// Output mesh vertex with packed texel-space UV coordinates and original vertex cross-reference (`xatlasVertex`).
#[must_use]
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Vertex {
    /// Atlas sheet index (`-1` for ignored/zero-area faces).
    pub atlas_index: i32,
    /// Chart index (`-1` for ignored/zero-area faces).
    pub chart_index: i32,
    /// Packed UV coordinates in `[0.0, width] x [0.0, height]` texel space.
    pub uv: [f32; 2],
    /// Index of the source vertex in the input mesh (`0..input_vertex_count`).
    pub xref: u32,
}

/// Parameterized output mesh corresponding 1:1 to an input mesh (`xatlasMesh`).
#[cfg(feature = "alloc")]
#[must_use]
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Mesh {
    /// Charts generated for this mesh.
    pub charts: Vec<Chart>,
    /// Re-indexed triangle index buffer (`len == triangulated_input_index_count`).
    pub indices: Vec<u32>,
    /// Split UV vertices (`xref` maps back to input vertex attributes).
    pub vertices: Vec<Vertex>,
}
