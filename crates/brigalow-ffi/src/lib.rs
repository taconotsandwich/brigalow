//! Zero-unwind `#![no_std]` + `alloc` C99 ABI bindings (`libbrigalow_ffi.a` / `libbrigalow_ffi.so`)
//! implementing a 1:1 drop-in binary replacement for `jpcy/xatlas`'s `xatlas_c.h` (`xatlas*` symbols)
//! plus flat `bg_*` convenience entrypoints.

#![no_std]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::pedantic)]
#![allow(
    clippy::must_use_candidate,
    clippy::many_single_char_names,
    clippy::similar_names
)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(any(feature = "std", test))]
extern crate std;

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::ffi::{c_char, c_int, c_void};
use core::mem::{align_of, offset_of, size_of};
use core::ptr;

use brigalow::{
    AddMeshError, Atlas, ChartOptions, IndexFormat, MeshDecl, PackOptions, ProgressCategory,
    UvMeshDecl, DEFAULT_WELD_EPSILON,
};

/// C99 `xatlasChart` (`24` bytes, alignment `8` on LP64).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct XatlasChart {
    pub face_array: *mut u32,
    pub atlas_index: u32,
    pub face_count: u32,
    pub chart_type: u32,
    pub material: u32,
}

/// C99 `xatlasVertex` (`20` bytes, alignment `4`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct XatlasVertex {
    pub atlas_index: i32,
    pub chart_index: i32,
    pub uv: [f32; 2],
    pub xref: u32,
}

/// C99 `xatlasMesh` (`40` bytes, alignment `8` on LP64).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct XatlasMesh {
    pub chart_array: *mut XatlasChart,
    pub index_array: *mut u32,
    pub vertex_array: *mut XatlasVertex,
    pub chart_count: u32,
    pub index_count: u32,
    pub vertex_count: u32,
}

/// C99 `xatlasAtlas` (`48` bytes, alignment `8` on LP64).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct XatlasAtlas {
    pub image: *mut u32,
    pub meshes: *mut XatlasMesh,
    pub utilization: *mut f32,
    pub width: u32,
    pub height: u32,
    pub atlas_count: u32,
    pub chart_count: u32,
    pub mesh_count: u32,
    pub texels_per_unit: f32,
}

impl Default for XatlasAtlas {
    #[inline]
    fn default() -> Self {
        Self {
            image: ptr::null_mut(),
            meshes: ptr::null_mut(),
            utilization: ptr::null_mut(),
            width: 0,
            height: 0,
            atlas_count: 0,
            chart_count: 0,
            mesh_count: 0,
            texels_per_unit: 0.0,
        }
    }
}

/// C99 `xatlasMeshDecl` (`96` bytes, alignment `8` on LP64).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct XatlasMeshDecl {
    pub vertex_position_data: *const c_void,
    pub vertex_normal_data: *const c_void,
    pub vertex_uv_data: *const c_void,
    pub index_data: *const c_void,
    pub face_ignore_data: *const u8,
    pub face_material_data: *const u32,
    pub face_vertex_count: *const u8,
    pub vertex_count: u32,
    pub vertex_position_stride: u32,
    pub vertex_normal_stride: u32,
    pub vertex_uv_stride: u32,
    pub index_count: u32,
    pub index_offset: i32,
    pub face_count: u32,
    pub index_format: u32,
    pub epsilon: f32,
}

impl Default for XatlasMeshDecl {
    #[inline]
    fn default() -> Self {
        Self {
            vertex_position_data: ptr::null(),
            vertex_normal_data: ptr::null(),
            vertex_uv_data: ptr::null(),
            index_data: ptr::null(),
            face_ignore_data: ptr::null(),
            face_material_data: ptr::null(),
            face_vertex_count: ptr::null(),
            vertex_count: 0,
            vertex_position_stride: 0,
            vertex_normal_stride: 0,
            vertex_uv_stride: 0,
            index_count: 0,
            index_offset: 0,
            face_count: 0,
            index_format: 0,
            epsilon: DEFAULT_WELD_EPSILON,
        }
    }
}

/// C99 `xatlasUvMeshDecl` (`48` bytes, alignment `8` on LP64).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct XatlasUvMeshDecl {
    pub vertex_uv_data: *const c_void,
    pub index_data: *const c_void,
    pub face_material_data: *const u32,
    pub vertex_count: u32,
    pub vertex_stride: u32,
    pub index_count: u32,
    pub index_offset: i32,
    pub index_format: u32,
}

impl Default for XatlasUvMeshDecl {
    #[inline]
    fn default() -> Self {
        Self {
            vertex_uv_data: ptr::null(),
            index_data: ptr::null(),
            face_material_data: ptr::null(),
            vertex_count: 0,
            vertex_stride: 0,
            index_count: 0,
            index_offset: 0,
            index_format: 0,
        }
    }
}

/// C99 `xatlasParameterizeFunc` callback signature.
pub type XatlasParameterizeFunc = Option<
    unsafe extern "C" fn(
        positions: *const f32,
        texcoords: *mut f32,
        vertex_count: u32,
        indices: *const u32,
        index_count: u32,
    ),
>;

/// C99 `xatlasProgressFunc` callback signature.
pub type XatlasProgressFunc =
    Option<unsafe extern "C" fn(category: u32, progress: c_int, user_data: *mut c_void) -> bool>;

/// C99 `xatlasReallocFunc` callback signature.
pub type XatlasReallocFunc = Option<unsafe extern "C" fn(*mut c_void, usize) -> *mut c_void>;

/// C99 `xatlasFreeFunc` callback signature.
pub type XatlasFreeFunc = Option<unsafe extern "C" fn(*mut c_void)>;

/// C99 `xatlasChartOptions` (`48` bytes, alignment `8` on LP64).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct XatlasChartOptions {
    pub param_func: XatlasParameterizeFunc,
    pub max_chart_area: f32,
    pub max_boundary_length: f32,
    pub normal_deviation_weight: f32,
    pub roundness_weight: f32,
    pub straightness_weight: f32,
    pub normal_seam_weight: f32,
    pub texture_seam_weight: f32,
    pub max_cost: f32,
    pub max_iterations: u32,
    pub use_input_mesh_uvs: bool,
    pub fix_winding: bool,
}

impl Default for XatlasChartOptions {
    #[inline]
    fn default() -> Self {
        let d = ChartOptions::default();
        Self {
            param_func: None,
            max_chart_area: d.max_chart_area,
            max_boundary_length: d.max_boundary_length,
            normal_deviation_weight: d.normal_deviation_weight,
            roundness_weight: d.roundness_weight,
            straightness_weight: d.straightness_weight,
            normal_seam_weight: d.normal_seam_weight,
            texture_seam_weight: d.texture_seam_weight,
            max_cost: d.max_cost,
            max_iterations: d.max_iterations,
            use_input_mesh_uvs: d.use_input_mesh_uvs,
            fix_winding: d.fix_winding,
        }
    }
}

/// C99 `xatlasPackOptions` (`24` bytes, alignment `4`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct XatlasPackOptions {
    pub max_chart_size: u32,
    pub padding: u32,
    pub texels_per_unit: f32,
    pub resolution: u32,
    pub bilinear: bool,
    pub block_align: bool,
    pub brute_force: bool,
    pub create_image: bool,
    pub rotate_charts_to_axis: bool,
    pub rotate_charts: bool,
}

impl Default for XatlasPackOptions {
    #[inline]
    fn default() -> Self {
        let d = PackOptions::default();
        Self {
            max_chart_size: d.max_chart_size,
            padding: d.padding,
            texels_per_unit: d.texels_per_unit,
            resolution: d.resolution,
            bilinear: d.bilinear,
            block_align: d.block_align,
            brute_force: d.brute_force,
            create_image: d.create_image,
            rotate_charts_to_axis: d.rotate_charts_to_axis,
            rotate_charts: d.rotate_charts,
        }
    }
}

// Compile-time 32-bit ILP32 struct layout parity checks (`wasm32`, 32-bit Android/ARMv7)
#[cfg(target_pointer_width = "32")]
const _: () = {
    assert!(size_of::<XatlasChart>() == 20);
    assert!(align_of::<XatlasChart>() == 4);
    assert!(offset_of!(XatlasChart, face_array) == 0);
    assert!(offset_of!(XatlasChart, atlas_index) == 4);
    assert!(offset_of!(XatlasChart, face_count) == 8);
    assert!(offset_of!(XatlasChart, chart_type) == 12);
    assert!(offset_of!(XatlasChart, material) == 16);

    assert!(size_of::<XatlasVertex>() == 20);
    assert!(align_of::<XatlasVertex>() == 4);
    assert!(offset_of!(XatlasVertex, atlas_index) == 0);
    assert!(offset_of!(XatlasVertex, chart_index) == 4);
    assert!(offset_of!(XatlasVertex, uv) == 8);
    assert!(offset_of!(XatlasVertex, xref) == 16);

    assert!(size_of::<XatlasMesh>() == 24);
    assert!(align_of::<XatlasMesh>() == 4);
    assert!(offset_of!(XatlasMesh, chart_array) == 0);
    assert!(offset_of!(XatlasMesh, index_array) == 4);
    assert!(offset_of!(XatlasMesh, vertex_array) == 8);
    assert!(offset_of!(XatlasMesh, chart_count) == 12);
    assert!(offset_of!(XatlasMesh, index_count) == 16);
    assert!(offset_of!(XatlasMesh, vertex_count) == 20);

    assert!(size_of::<XatlasAtlas>() == 36);
    assert!(align_of::<XatlasAtlas>() == 4);
    assert!(offset_of!(XatlasAtlas, image) == 0);
    assert!(offset_of!(XatlasAtlas, meshes) == 4);
    assert!(offset_of!(XatlasAtlas, utilization) == 8);
    assert!(offset_of!(XatlasAtlas, width) == 12);
    assert!(offset_of!(XatlasAtlas, height) == 16);
    assert!(offset_of!(XatlasAtlas, atlas_count) == 20);
    assert!(offset_of!(XatlasAtlas, chart_count) == 24);
    assert!(offset_of!(XatlasAtlas, mesh_count) == 28);
    assert!(offset_of!(XatlasAtlas, texels_per_unit) == 32);

    assert!(size_of::<XatlasPackOptions>() == 24);
    assert!(align_of::<XatlasPackOptions>() == 4);
};

// Compile-time 64-bit LP64/LLP64 struct layout parity checks against `xatlas_c.h`
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<XatlasChart>() == 24);
    assert!(align_of::<XatlasChart>() == 8);
    assert!(offset_of!(XatlasChart, face_array) == 0);
    assert!(offset_of!(XatlasChart, atlas_index) == 8);
    assert!(offset_of!(XatlasChart, face_count) == 12);
    assert!(offset_of!(XatlasChart, chart_type) == 16);
    assert!(offset_of!(XatlasChart, material) == 20);

    assert!(size_of::<XatlasVertex>() == 20);
    assert!(align_of::<XatlasVertex>() == 4);
    assert!(offset_of!(XatlasVertex, atlas_index) == 0);
    assert!(offset_of!(XatlasVertex, chart_index) == 4);
    assert!(offset_of!(XatlasVertex, uv) == 8);
    assert!(offset_of!(XatlasVertex, xref) == 16);

    assert!(size_of::<XatlasMesh>() == 40);
    assert!(align_of::<XatlasMesh>() == 8);
    assert!(offset_of!(XatlasMesh, chart_array) == 0);
    assert!(offset_of!(XatlasMesh, index_array) == 8);
    assert!(offset_of!(XatlasMesh, vertex_array) == 16);
    assert!(offset_of!(XatlasMesh, chart_count) == 24);
    assert!(offset_of!(XatlasMesh, index_count) == 28);
    assert!(offset_of!(XatlasMesh, vertex_count) == 32);

    assert!(size_of::<XatlasAtlas>() == 48);
    assert!(align_of::<XatlasAtlas>() == 8);
    assert!(offset_of!(XatlasAtlas, image) == 0);
    assert!(offset_of!(XatlasAtlas, meshes) == 8);
    assert!(offset_of!(XatlasAtlas, utilization) == 16);
    assert!(offset_of!(XatlasAtlas, width) == 24);
    assert!(offset_of!(XatlasAtlas, height) == 28);
    assert!(offset_of!(XatlasAtlas, atlas_count) == 32);
    assert!(offset_of!(XatlasAtlas, chart_count) == 36);
    assert!(offset_of!(XatlasAtlas, mesh_count) == 40);
    assert!(offset_of!(XatlasAtlas, texels_per_unit) == 44);

    assert!(size_of::<XatlasMeshDecl>() == 96);
    assert!(align_of::<XatlasMeshDecl>() == 8);
    assert!(offset_of!(XatlasMeshDecl, vertex_position_data) == 0);
    assert!(offset_of!(XatlasMeshDecl, vertex_normal_data) == 8);
    assert!(offset_of!(XatlasMeshDecl, vertex_uv_data) == 16);
    assert!(offset_of!(XatlasMeshDecl, index_data) == 24);
    assert!(offset_of!(XatlasMeshDecl, face_ignore_data) == 32);
    assert!(offset_of!(XatlasMeshDecl, face_material_data) == 40);
    assert!(offset_of!(XatlasMeshDecl, face_vertex_count) == 48);
    assert!(offset_of!(XatlasMeshDecl, vertex_count) == 56);
    assert!(offset_of!(XatlasMeshDecl, vertex_position_stride) == 60);
    assert!(offset_of!(XatlasMeshDecl, vertex_normal_stride) == 64);
    assert!(offset_of!(XatlasMeshDecl, vertex_uv_stride) == 68);
    assert!(offset_of!(XatlasMeshDecl, index_count) == 72);
    assert!(offset_of!(XatlasMeshDecl, index_offset) == 76);
    assert!(offset_of!(XatlasMeshDecl, face_count) == 80);
    assert!(offset_of!(XatlasMeshDecl, index_format) == 84);
    assert!(offset_of!(XatlasMeshDecl, epsilon) == 88);

    assert!(size_of::<XatlasUvMeshDecl>() == 48);
    assert!(align_of::<XatlasUvMeshDecl>() == 8);
    assert!(offset_of!(XatlasUvMeshDecl, vertex_uv_data) == 0);
    assert!(offset_of!(XatlasUvMeshDecl, index_data) == 8);
    assert!(offset_of!(XatlasUvMeshDecl, face_material_data) == 16);
    assert!(offset_of!(XatlasUvMeshDecl, vertex_count) == 24);
    assert!(offset_of!(XatlasUvMeshDecl, vertex_stride) == 28);
    assert!(offset_of!(XatlasUvMeshDecl, index_count) == 32);
    assert!(offset_of!(XatlasUvMeshDecl, index_offset) == 36);
    assert!(offset_of!(XatlasUvMeshDecl, index_format) == 40);

    assert!(size_of::<XatlasChartOptions>() == 48);
    assert!(align_of::<XatlasChartOptions>() == 8);
    assert!(offset_of!(XatlasChartOptions, param_func) == 0);
    assert!(offset_of!(XatlasChartOptions, max_chart_area) == 8);
    assert!(offset_of!(XatlasChartOptions, max_boundary_length) == 12);
    assert!(offset_of!(XatlasChartOptions, normal_deviation_weight) == 16);
    assert!(offset_of!(XatlasChartOptions, roundness_weight) == 20);
    assert!(offset_of!(XatlasChartOptions, straightness_weight) == 24);
    assert!(offset_of!(XatlasChartOptions, normal_seam_weight) == 28);
    assert!(offset_of!(XatlasChartOptions, texture_seam_weight) == 32);
    assert!(offset_of!(XatlasChartOptions, max_cost) == 36);
    assert!(offset_of!(XatlasChartOptions, max_iterations) == 40);
    assert!(offset_of!(XatlasChartOptions, use_input_mesh_uvs) == 44);
    assert!(offset_of!(XatlasChartOptions, fix_winding) == 45);

    assert!(size_of::<XatlasPackOptions>() == 24);
    assert!(align_of::<XatlasPackOptions>() == 4);
    assert!(offset_of!(XatlasPackOptions, max_chart_size) == 0);
    assert!(offset_of!(XatlasPackOptions, padding) == 4);
    assert!(offset_of!(XatlasPackOptions, texels_per_unit) == 8);
    assert!(offset_of!(XatlasPackOptions, resolution) == 12);
    assert!(offset_of!(XatlasPackOptions, bilinear) == 16);
    assert!(offset_of!(XatlasPackOptions, block_align) == 17);
    assert!(offset_of!(XatlasPackOptions, brute_force) == 18);
    assert!(offset_of!(XatlasPackOptions, create_image) == 19);
    assert!(offset_of!(XatlasPackOptions, rotate_charts_to_axis) == 20);
    assert!(offset_of!(XatlasPackOptions, rotate_charts) == 21);
};

/// Backing C context whose first field at offset `0` is `XatlasAtlas`.
#[repr(C)]
struct XatlasContext {
    c_atlas: XatlasAtlas,
    inner: Atlas,
    c_image: Vec<u32>,
    c_util: Vec<f32>,
    c_meshes: Vec<XatlasMesh>,
    c_mesh_charts: Vec<Vec<XatlasChart>>,
    c_mesh_chart_faces: Vec<Vec<Vec<u32>>>,
    c_mesh_indices: Vec<Vec<u32>>,
    c_mesh_vertices: Vec<Vec<XatlasVertex>>,
}

const _: () = {
    assert!(offset_of!(XatlasContext, c_atlas) == 0);
};

#[derive(Copy, Clone)]
struct SendVoidPtr(*mut c_void);
// SAFETY: `userData` pointer is opaque caller data forwarded synchronously on the calling thread.
unsafe impl Send for SendVoidPtr {}

impl SendVoidPtr {
    #[inline]
    const fn get(self) -> *mut c_void {
        self.0
    }
}

#[inline(never)]
fn impl_create() -> *mut XatlasAtlas {
    let ctx = Box::new(XatlasContext {
        c_atlas: XatlasAtlas::default(),
        inner: Atlas::new(),
        c_image: Vec::new(),
        c_util: Vec::new(),
        c_meshes: Vec::new(),
        c_mesh_charts: Vec::new(),
        c_mesh_chart_faces: Vec::new(),
        c_mesh_indices: Vec::new(),
        c_mesh_vertices: Vec::new(),
    });
    Box::into_raw(ctx).cast::<XatlasAtlas>()
}

#[inline(never)]
unsafe fn impl_destroy(atlas: *mut XatlasAtlas) {
    if !atlas.is_null() {
        // SAFETY: `atlas` was allocated by `impl_create` via `Box::into_raw` on `XatlasContext`.
        unsafe {
            drop(Box::from_raw(atlas.cast::<XatlasContext>()));
        }
    }
}

#[inline(never)]
fn sync_c_mirrors(ctx: &mut XatlasContext) {
    ctx.c_image.clear();
    ctx.c_util.clear();
    ctx.c_meshes.clear();
    ctx.c_mesh_charts.clear();
    ctx.c_mesh_chart_faces.clear();
    ctx.c_mesh_indices.clear();
    ctx.c_mesh_vertices.clear();

    let src_meshes = ctx.inner.meshes();
    ctx.c_image.extend_from_slice(ctx.inner.image());
    ctx.c_util.extend_from_slice(ctx.inner.utilization());

    ctx.c_mesh_chart_faces.reserve(src_meshes.len());
    ctx.c_mesh_charts.reserve(src_meshes.len());
    ctx.c_mesh_indices.reserve(src_meshes.len());
    ctx.c_mesh_vertices.reserve(src_meshes.len());
    ctx.c_meshes.reserve(src_meshes.len());

    for m in src_meshes {
        let mut chart_faces_vec: Vec<Vec<u32>> = Vec::with_capacity(m.charts.len());
        for ch in &m.charts {
            chart_faces_vec.push(ch.faces.clone());
        }

        let mut c_charts: Vec<XatlasChart> = Vec::with_capacity(m.charts.len());
        for (ci, ch) in m.charts.iter().enumerate() {
            let faces_buf = &mut chart_faces_vec[ci];
            #[allow(clippy::cast_possible_truncation)]
            c_charts.push(XatlasChart {
                face_array: if faces_buf.is_empty() {
                    ptr::null_mut()
                } else {
                    faces_buf.as_mut_ptr()
                },
                atlas_index: ch.atlas_index,
                face_count: faces_buf.len() as u32,
                chart_type: ch.chart_type as u32,
                material: ch.material,
            });
        }

        let mut idx_vec = m.indices.clone();
        let mut vtx_vec: Vec<XatlasVertex> = m
            .vertices
            .iter()
            .map(|v| XatlasVertex {
                atlas_index: v.atlas_index,
                chart_index: v.chart_index,
                uv: v.uv,
                xref: v.xref,
            })
            .collect();

        #[allow(clippy::cast_possible_truncation)]
        let c_mesh = XatlasMesh {
            chart_array: if c_charts.is_empty() {
                ptr::null_mut()
            } else {
                c_charts.as_mut_ptr()
            },
            index_array: if idx_vec.is_empty() {
                ptr::null_mut()
            } else {
                idx_vec.as_mut_ptr()
            },
            vertex_array: if vtx_vec.is_empty() {
                ptr::null_mut()
            } else {
                vtx_vec.as_mut_ptr()
            },
            chart_count: c_charts.len() as u32,
            index_count: idx_vec.len() as u32,
            vertex_count: vtx_vec.len() as u32,
        };

        ctx.c_mesh_chart_faces.push(chart_faces_vec);
        ctx.c_mesh_charts.push(c_charts);
        ctx.c_mesh_indices.push(idx_vec);
        ctx.c_mesh_vertices.push(vtx_vec);
        ctx.c_meshes.push(c_mesh);
    }

    ctx.c_atlas = XatlasAtlas {
        image: if ctx.c_image.is_empty() {
            ptr::null_mut()
        } else {
            ctx.c_image.as_mut_ptr()
        },
        meshes: if ctx.c_meshes.is_empty() {
            ptr::null_mut()
        } else {
            ctx.c_meshes.as_mut_ptr()
        },
        utilization: if ctx.c_util.is_empty() {
            ptr::null_mut()
        } else {
            ctx.c_util.as_mut_ptr()
        },
        width: ctx.inner.width(),
        height: ctx.inner.height(),
        atlas_count: ctx.inner.atlas_count(),
        chart_count: ctx.inner.chart_count(),
        mesh_count: ctx.inner.mesh_count(),
        texels_per_unit: ctx.inner.texels_per_unit(),
    };
}

#[inline(never)]
#[allow(clippy::too_many_lines)]
unsafe fn impl_add_mesh(atlas: *mut XatlasAtlas, mesh_decl: *const XatlasMeshDecl) -> u32 {
    if atlas.is_null() || mesh_decl.is_null() {
        return AddMeshError::Error as u32;
    }
    // SAFETY: Caller provides valid `atlas` and readable `mesh_decl` (`read_unaligned` handles arbitrary alignment).
    let ctx = unsafe { &mut *atlas.cast::<XatlasContext>() };
    // SAFETY: `mesh_decl` is non-null.
    let d = unsafe { ptr::read_unaligned(mesh_decl) };

    let Some(idx_fmt) = IndexFormat::from_u32(d.index_format) else {
        return AddMeshError::Error as u32;
    };

    let vcount = d.vertex_count as usize;
    if vcount == 0 {
        if d.vertex_position_stride != 0 && d.vertex_position_stride < 12 {
            return AddMeshError::Error as u32;
        }
        if !d.vertex_normal_data.is_null()
            && d.vertex_normal_stride != 0
            && d.vertex_normal_stride < 12
        {
            return AddMeshError::Error as u32;
        }
        if !d.vertex_uv_data.is_null() && d.vertex_uv_stride != 0 && d.vertex_uv_stride < 8 {
            return AddMeshError::Error as u32;
        }
        if d.face_count != 0 {
            return AddMeshError::InvalidFaceVertexCount as u32;
        }
        if d.index_count != 0 {
            return AddMeshError::InvalidIndexCount as u32;
        }
    }

    let pos_slice: &[u8] = if vcount == 0 {
        &[]
    } else {
        if d.vertex_position_data.is_null() {
            return AddMeshError::Error as u32;
        }
        let pstride = if d.vertex_position_stride == 0 {
            12_usize
        } else {
            d.vertex_position_stride as usize
        };
        if pstride < 12 {
            return AddMeshError::Error as u32;
        }
        let Some(pbytes) = (vcount - 1)
            .checked_mul(pstride)
            .and_then(|o| o.checked_add(12))
            .filter(|&b| isize::try_from(b).is_ok())
        else {
            return AddMeshError::Error as u32;
        };
        // SAFETY: Validated non-null `vertex_position_data` spanning `pbytes <= isize::MAX` bytes.
        unsafe { core::slice::from_raw_parts(d.vertex_position_data.cast::<u8>(), pbytes) }
    };

    let norm_slice: Option<&[u8]> = if vcount > 0 && !d.vertex_normal_data.is_null() {
        let nstride = if d.vertex_normal_stride == 0 {
            12_usize
        } else {
            d.vertex_normal_stride as usize
        };
        if nstride < 12 {
            return AddMeshError::Error as u32;
        }
        let Some(nbytes) = (vcount - 1)
            .checked_mul(nstride)
            .and_then(|o| o.checked_add(12))
            .filter(|&b| isize::try_from(b).is_ok())
        else {
            return AddMeshError::Error as u32;
        };
        // SAFETY: Validated non-null `vertex_normal_data` with `nbytes <= isize::MAX`.
        Some(unsafe { core::slice::from_raw_parts(d.vertex_normal_data.cast::<u8>(), nbytes) })
    } else {
        None
    };

    let uv_slice: Option<&[u8]> = if vcount > 0 && !d.vertex_uv_data.is_null() {
        let ustride = if d.vertex_uv_stride == 0 {
            8_usize
        } else {
            d.vertex_uv_stride as usize
        };
        if ustride < 8 {
            return AddMeshError::Error as u32;
        }
        let Some(ubytes) = (vcount - 1)
            .checked_mul(ustride)
            .and_then(|o| o.checked_add(8))
            .filter(|&b| isize::try_from(b).is_ok())
        else {
            return AddMeshError::Error as u32;
        };
        // SAFETY: Validated non-null `vertex_uv_data` with `ubytes <= isize::MAX`.
        Some(unsafe { core::slice::from_raw_parts(d.vertex_uv_data.cast::<u8>(), ubytes) })
    } else {
        None
    };

    let idx_slice: Option<&[u8]> = if !d.index_data.is_null() {
        let Some(ibytes) = (d.index_count as usize)
            .checked_mul(idx_fmt.byte_size())
            .filter(|&b| isize::try_from(b).is_ok())
        else {
            return AddMeshError::InvalidIndexCount as u32;
        };
        // SAFETY: Validated non-null `index_data` with `ibytes <= isize::MAX`.
        Some(unsafe { core::slice::from_raw_parts(d.index_data.cast::<u8>(), ibytes) })
    } else if d.index_count > 0 {
        return AddMeshError::Error as u32;
    } else {
        None
    };

    let fvc_slice: Option<&[u8]> = if !d.face_vertex_count.is_null() && d.face_count > 0 {
        if isize::try_from(d.face_count as usize).is_err() {
            return AddMeshError::InvalidFaceVertexCount as u32;
        }
        // SAFETY: Non-null `face_vertex_count` of length `face_count <= isize::MAX`.
        Some(unsafe { core::slice::from_raw_parts(d.face_vertex_count, d.face_count as usize) })
    } else {
        None
    };

    let face_len = if fvc_slice.is_some() {
        d.face_count as usize
    } else if idx_slice.is_some() {
        (d.index_count as usize) / 3
    } else {
        vcount / 3
    };

    let ignore_vec: Option<Vec<bool>> = if !d.face_ignore_data.is_null() && face_len > 0 {
        if isize::try_from(face_len).is_err() {
            return AddMeshError::Error as u32;
        }
        // SAFETY: Read as `u8` bytes so any non-canonical C `_Bool` byte never causes Rust UB.
        let raw = unsafe { core::slice::from_raw_parts(d.face_ignore_data, face_len) };
        Some(raw.iter().map(|&b| b != 0).collect())
    } else {
        None
    };

    let mat_vec: Option<Vec<u32>> = if !d.face_material_data.is_null() && face_len > 0 {
        if face_len
            .checked_mul(4)
            .is_none_or(|b| isize::try_from(b).is_err())
        {
            return AddMeshError::Error as u32;
        }
        let mut mv = Vec::with_capacity(face_len);
        for i in 0..face_len {
            // SAFETY: Unaligned-safe `u32` read across `face_len` entries (`<= isize::MAX`).
            mv.push(unsafe { ptr::read_unaligned(d.face_material_data.add(i)) });
        }
        Some(mv)
    } else {
        None
    };

    let rust_decl = MeshDecl {
        vertex_position_data: pos_slice,
        vertex_normal_data: norm_slice,
        vertex_uv_data: uv_slice,
        index_data: idx_slice,
        face_ignore_data: ignore_vec.as_deref(),
        face_material_data: mat_vec.as_deref(),
        face_vertex_count: fvc_slice,
        vertex_count: d.vertex_count,
        vertex_position_stride: d.vertex_position_stride,
        vertex_normal_stride: d.vertex_normal_stride,
        vertex_uv_stride: d.vertex_uv_stride,
        index_count: d.index_count,
        index_offset: d.index_offset,
        face_count: d.face_count,
        index_format: idx_fmt,
        epsilon: d.epsilon,
    };

    match ctx.inner.add_mesh(&rust_decl) {
        Ok(()) => AddMeshError::Success as u32,
        Err(e) => e as u32,
    }
}

#[inline(never)]
unsafe fn impl_add_uv_mesh(atlas: *mut XatlasAtlas, decl: *const XatlasUvMeshDecl) -> u32 {
    if atlas.is_null() || decl.is_null() {
        return AddMeshError::Error as u32;
    }
    // SAFETY: Caller provides valid `atlas` and readable `decl`.
    let ctx = unsafe { &mut *atlas.cast::<XatlasContext>() };
    // SAFETY: `decl` is non-null.
    let d = unsafe { ptr::read_unaligned(decl) };
    let Some(idx_fmt) = IndexFormat::from_u32(d.index_format) else {
        return AddMeshError::Error as u32;
    };

    let vcount = d.vertex_count as usize;
    if vcount == 0 {
        if d.vertex_stride != 0 && d.vertex_stride < 8 {
            return AddMeshError::Error as u32;
        }
        if d.index_count != 0 {
            return AddMeshError::InvalidIndexCount as u32;
        }
    }

    let uv_slice: &[u8] = if vcount == 0 {
        &[]
    } else {
        if d.vertex_uv_data.is_null() {
            return AddMeshError::Error as u32;
        }
        let stride = if d.vertex_stride == 0 {
            8_usize
        } else {
            d.vertex_stride as usize
        };
        if stride < 8 {
            return AddMeshError::Error as u32;
        }
        let Some(ubytes) = (vcount - 1)
            .checked_mul(stride)
            .and_then(|o| o.checked_add(8))
            .filter(|&b| isize::try_from(b).is_ok())
        else {
            return AddMeshError::Error as u32;
        };
        // SAFETY: Validated non-null `vertex_uv_data` with `ubytes <= isize::MAX`.
        unsafe { core::slice::from_raw_parts(d.vertex_uv_data.cast::<u8>(), ubytes) }
    };

    let idx_slice: Option<&[u8]> = if !d.index_data.is_null() {
        let Some(ibytes) = (d.index_count as usize)
            .checked_mul(idx_fmt.byte_size())
            .filter(|&b| isize::try_from(b).is_ok())
        else {
            return AddMeshError::InvalidIndexCount as u32;
        };
        // SAFETY: Validated non-null `index_data` with `ibytes <= isize::MAX`.
        Some(unsafe { core::slice::from_raw_parts(d.index_data.cast::<u8>(), ibytes) })
    } else if d.index_count > 0 {
        return AddMeshError::Error as u32;
    } else {
        None
    };

    let tri_len = if idx_slice.is_some() {
        (d.index_count as usize) / 3
    } else {
        vcount / 3
    };
    let mat_vec: Option<Vec<u32>> = if !d.face_material_data.is_null() && tri_len > 0 {
        if tri_len
            .checked_mul(4)
            .is_none_or(|b| isize::try_from(b).is_err())
        {
            return AddMeshError::Error as u32;
        }
        let mut mv = Vec::with_capacity(tri_len);
        for i in 0..tri_len {
            // SAFETY: Unaligned-safe `u32` read across `tri_len` entries (`<= isize::MAX`).
            mv.push(unsafe { ptr::read_unaligned(d.face_material_data.add(i)) });
        }
        Some(mv)
    } else {
        None
    };

    let rust_decl = UvMeshDecl {
        vertex_uv_data: uv_slice,
        index_data: idx_slice,
        face_material_data: mat_vec.as_deref(),
        vertex_count: d.vertex_count,
        vertex_stride: d.vertex_stride,
        index_count: d.index_count,
        index_offset: d.index_offset,
        index_format: idx_fmt,
    };

    match ctx.inner.add_uv_mesh(&rust_decl) {
        Ok(()) => AddMeshError::Success as u32,
        Err(e) => e as u32,
    }
}

fn convert_chart_options(co: &XatlasChartOptions) -> ChartOptions {
    ChartOptions {
        param_func: None,
        max_chart_area: co.max_chart_area,
        max_boundary_length: co.max_boundary_length,
        normal_deviation_weight: co.normal_deviation_weight,
        roundness_weight: co.roundness_weight,
        straightness_weight: co.straightness_weight,
        normal_seam_weight: co.normal_seam_weight,
        texture_seam_weight: co.texture_seam_weight,
        max_cost: co.max_cost,
        max_iterations: co.max_iterations,
        use_input_mesh_uvs: co.use_input_mesh_uvs,
        fix_winding: co.fix_winding,
    }
}

fn convert_pack_options(po: &XatlasPackOptions) -> PackOptions {
    PackOptions {
        max_chart_size: po.max_chart_size,
        padding: po.padding,
        texels_per_unit: po.texels_per_unit,
        resolution: po.resolution,
        bilinear: po.bilinear,
        block_align: po.block_align,
        brute_force: po.brute_force,
        create_image: po.create_image,
        rotate_charts_to_axis: po.rotate_charts_to_axis,
        rotate_charts: po.rotate_charts,
    }
}

#[inline(never)]
unsafe fn impl_compute_charts(atlas: *mut XatlasAtlas, chart_options: *const XatlasChartOptions) {
    if atlas.is_null() {
        return;
    }
    // SAFETY: Caller provides valid `atlas`.
    let ctx = unsafe { &mut *atlas.cast::<XatlasContext>() };
    let co = if chart_options.is_null() {
        XatlasChartOptions::default()
    } else {
        // SAFETY: `chart_options` is non-null.
        unsafe { ptr::read_unaligned(chart_options) }
    };
    let rust_co = convert_chart_options(&co);

    if let Some(c_param) = co.param_func {
        let mut bridge = |positions: &[[f32; 3]], texcoords: &mut [[f32; 2]], indices: &[u32]| {
            let pos_flat: &[f32] = bytemuck::cast_slice(positions);
            let uv_flat: &mut [f32] = bytemuck::cast_slice_mut(texcoords);
            #[allow(clippy::cast_possible_truncation)]
            let vc = positions.len() as u32;
            #[allow(clippy::cast_possible_truncation)]
            let ic = indices.len() as u32;
            // SAFETY: Pointers are valid, contiguous, and sized to `vc` / `ic`.
            unsafe {
                c_param(
                    pos_flat.as_ptr(),
                    uv_flat.as_mut_ptr(),
                    vc,
                    indices.as_ptr(),
                    ic,
                );
            }
        };
        ctx.inner
            .compute_charts_with_custom_param(&rust_co, Some(&mut bridge));
    } else {
        ctx.inner.compute_charts(&rust_co);
    }
    sync_c_mirrors(ctx);
}

#[inline(never)]
unsafe fn impl_pack_charts(atlas: *mut XatlasAtlas, pack_options: *const XatlasPackOptions) {
    if atlas.is_null() {
        return;
    }
    // SAFETY: Caller provides valid `atlas`.
    let ctx = unsafe { &mut *atlas.cast::<XatlasContext>() };
    let po = if pack_options.is_null() {
        XatlasPackOptions::default()
    } else {
        // SAFETY: `pack_options` is non-null.
        unsafe { ptr::read_unaligned(pack_options) }
    };
    let rust_po = convert_pack_options(&po);
    ctx.inner.pack_charts(&rust_po);
    sync_c_mirrors(ctx);
}

#[inline(never)]
unsafe fn impl_generate(
    atlas: *mut XatlasAtlas,
    chart_options: *const XatlasChartOptions,
    pack_options: *const XatlasPackOptions,
) {
    if atlas.is_null() {
        return;
    }
    // SAFETY: Caller provides valid `atlas`.
    let ctx = unsafe { &mut *atlas.cast::<XatlasContext>() };
    let co = if chart_options.is_null() {
        XatlasChartOptions::default()
    } else {
        // SAFETY: `chart_options` is non-null.
        unsafe { ptr::read_unaligned(chart_options) }
    };
    let po = if pack_options.is_null() {
        XatlasPackOptions::default()
    } else {
        // SAFETY: `pack_options` is non-null.
        unsafe { ptr::read_unaligned(pack_options) }
    };
    let rust_co = convert_chart_options(&co);
    let rust_po = convert_pack_options(&po);

    if let Some(c_param) = co.param_func {
        let mut bridge = |positions: &[[f32; 3]], texcoords: &mut [[f32; 2]], indices: &[u32]| {
            let pos_flat: &[f32] = bytemuck::cast_slice(positions);
            let uv_flat: &mut [f32] = bytemuck::cast_slice_mut(texcoords);
            #[allow(clippy::cast_possible_truncation)]
            let vc = positions.len() as u32;
            #[allow(clippy::cast_possible_truncation)]
            let ic = indices.len() as u32;
            // SAFETY: Valid contiguous float/index buffers.
            unsafe {
                c_param(
                    pos_flat.as_ptr(),
                    uv_flat.as_mut_ptr(),
                    vc,
                    indices.as_ptr(),
                    ic,
                );
            }
        };
        ctx.inner
            .generate_with_custom_param(&rust_co, &rust_po, Some(&mut bridge));
    } else {
        ctx.inner.generate(&rust_co, &rust_po);
    }
    sync_c_mirrors(ctx);
}

#[inline(never)]
unsafe fn impl_set_progress(
    atlas: *mut XatlasAtlas,
    progress_func: XatlasProgressFunc,
    progress_user_data: *mut c_void,
) {
    if atlas.is_null() {
        return;
    }
    // SAFETY: Caller provides valid `atlas`.
    let ctx = unsafe { &mut *atlas.cast::<XatlasContext>() };
    if let Some(cb) = progress_func {
        let ud = SendVoidPtr(progress_user_data);
        ctx.inner
            .set_progress_callback(Some(move |cat: ProgressCategory, pct: i32| {
                // SAFETY: Invoking C callback on the caller's thread with caller's `user_data`.
                unsafe { cb(cat as u32, pct as c_int, ud.get()) }
            }));
    } else {
        ctx.inner
            .set_progress_callback(None::<fn(ProgressCategory, i32) -> bool>);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
#[allow(clippy::too_many_lines)]
unsafe fn impl_bg_run_mesh(
    positions: *const f32,
    vertex_count: u32,
    indices: *const u32,
    index_count: u32,
    resolution: u32,
    padding: u32,
    block_align: c_int,
    brute_force: c_int,
    out_stats_8u32: *mut u32,
    out_uvs_cap: *mut f32,
    max_out_verts: u32,
    out_indices_cap: *mut u32,
    out_xref_cap: *mut u32,
) -> c_int {
    if out_stats_8u32.is_null() {
        return -1;
    }
    for i in 0..8 {
        // SAFETY: `out_stats_8u32` points to 8 writable `u32`s.
        unsafe {
            ptr::write_unaligned(out_stats_8u32.add(i), 0);
        }
    }
    if (positions.is_null() && vertex_count > 0) || (indices.is_null() && index_count > 0) {
        // SAFETY: `out_stats_8u32` is non-null.
        unsafe {
            ptr::write_unaligned(out_stats_8u32, AddMeshError::Error as u32);
        }
        return -1;
    }

    let pos_bytes = if vertex_count > 0 {
        let Some(b) = (vertex_count as usize).checked_mul(12) else {
            return -1;
        };
        // SAFETY: Non-null `positions` read as `u8` byte slice (unaligned-safe).
        unsafe { core::slice::from_raw_parts(positions.cast::<u8>(), b) }
    } else {
        &[]
    };
    let idx_bytes: Option<&[u8]> = if index_count > 0 {
        let Some(b) = (index_count as usize).checked_mul(4) else {
            return -1;
        };
        // SAFETY: Non-null `indices` read as `u8` byte slice (unaligned-safe).
        Some(unsafe { core::slice::from_raw_parts(indices.cast::<u8>(), b) })
    } else {
        None
    };

    let mut atlas = Atlas::new();
    let decl = MeshDecl {
        vertex_position_data: pos_bytes,
        vertex_position_stride: 12,
        vertex_count,
        index_data: idx_bytes,
        index_count,
        index_format: IndexFormat::UInt32,
        ..MeshDecl::default()
    };
    if let Err(e) = atlas.add_mesh(&decl) {
        // SAFETY: `out_stats_8u32` is non-null.
        unsafe {
            ptr::write_unaligned(out_stats_8u32, e as u32);
        }
        return 0;
    }

    let co = ChartOptions::default();
    let po = PackOptions {
        resolution,
        padding,
        block_align: block_align != 0,
        brute_force: brute_force != 0,
        ..PackOptions::default()
    };
    atlas.generate(&co, &po);

    let stats = [
        AddMeshError::Success as u32,
        atlas.width(),
        atlas.height(),
        atlas.atlas_count(),
        atlas.chart_count(),
        atlas.meshes().first().map_or(0, |m| {
            #[allow(clippy::cast_possible_truncation)]
            {
                m.vertices.len() as u32
            }
        }),
        atlas.meshes().first().map_or(0, |m| {
            #[allow(clippy::cast_possible_truncation)]
            {
                m.indices.len() as u32
            }
        }),
        atlas.texels_per_unit().to_bits(),
    ];
    for (i, &val) in stats.iter().enumerate() {
        // SAFETY: `out_stats_8u32` points to 8 writable `u32`s.
        unsafe {
            ptr::write_unaligned(out_stats_8u32.add(i), val);
        }
    }

    let mut rc = 0;
    if let Some(m) = atlas.meshes().first() {
        #[allow(clippy::cast_possible_truncation)]
        let mut copy_v = m.vertices.len() as u32;
        if copy_v > max_out_verts {
            copy_v = max_out_verts;
            rc = 1;
        }
        if !out_uvs_cap.is_null() {
            for (v, vx) in m.vertices.iter().take(copy_v as usize).enumerate() {
                // SAFETY: Within `max_out_verts * 2` floats.
                unsafe {
                    ptr::write_unaligned(out_uvs_cap.add(v * 2), vx.uv[0]);
                    ptr::write_unaligned(out_uvs_cap.add(v * 2 + 1), vx.uv[1]);
                }
            }
        }
        if !out_xref_cap.is_null() {
            for (v, vx) in m.vertices.iter().take(copy_v as usize).enumerate() {
                // SAFETY: Within `max_out_verts` `u32`s.
                unsafe {
                    ptr::write_unaligned(out_xref_cap.add(v), vx.xref);
                }
            }
        }
        if !out_indices_cap.is_null() && rc == 0 {
            for (i, &idx) in m.indices.iter().enumerate() {
                // SAFETY: Caller supplies `index_count` writable `u32`s.
                unsafe {
                    ptr::write_unaligned(out_indices_cap.add(i), idx);
                }
            }
        }
    }
    rc
}

// ============================================================================
// Exported C99 `xatlas_c.h` Symbols (17 functions) + `bg_run_mesh`
// Every exported body is thin and zero-unwind (`0` panic/bounds-check branches).
// ============================================================================

/// Allocates a new `xatlasAtlas` handle (`xatlasCreate`).
#[no_mangle]
pub extern "C" fn xatlasCreate() -> *mut XatlasAtlas {
    impl_create()
}

/// Destroys an `xatlasAtlas` handle and all owned output buffers (`xatlasDestroy`).
///
/// # Safety
/// `atlas` must be null or a pointer returned by [`xatlasCreate`] not yet destroyed.
#[no_mangle]
pub unsafe extern "C" fn xatlasDestroy(atlas: *mut XatlasAtlas) {
    // SAFETY: Forwarded to `impl_destroy`.
    unsafe {
        impl_destroy(atlas);
    }
}

/// Validates and adds a 3D mesh to `atlas` (`xatlasAddMesh`).
///
/// # Safety
/// `atlas` and `mesh_decl` must be valid pointers (or null, returning `XATLAS_ADD_MESH_ERROR_ERROR`).
#[no_mangle]
pub unsafe extern "C" fn xatlasAddMesh(
    atlas: *mut XatlasAtlas,
    mesh_decl: *const XatlasMeshDecl,
    _mesh_count_hint: u32,
) -> u32 {
    // SAFETY: Forwarded to `impl_add_mesh`.
    unsafe { impl_add_mesh(atlas, mesh_decl) }
}

/// Waits for queued mesh tasks (`xatlasAddMeshJoin`).
///
/// # Safety
/// `atlas` may be null or a valid `xatlasAtlas` pointer.
#[no_mangle]
pub unsafe extern "C" fn xatlasAddMeshJoin(_atlas: *mut XatlasAtlas) {}

/// Validates and adds a pre-parameterized 2D UV mesh to `atlas` (`xatlasAddUvMesh`).
///
/// # Safety
/// `atlas` and `decl` must be valid pointers (or null, returning `XATLAS_ADD_MESH_ERROR_ERROR`).
#[no_mangle]
pub unsafe extern "C" fn xatlasAddUvMesh(
    atlas: *mut XatlasAtlas,
    decl: *const XatlasUvMeshDecl,
) -> u32 {
    // SAFETY: Forwarded to `impl_add_uv_mesh`.
    unsafe { impl_add_uv_mesh(atlas, decl) }
}

/// Segments and parameterizes all added meshes (`xatlasComputeCharts`).
///
/// # Safety
/// `atlas` must be null or valid; `chart_options` may be null (for defaults) or readable.
#[no_mangle]
pub unsafe extern "C" fn xatlasComputeCharts(
    atlas: *mut XatlasAtlas,
    chart_options: *const XatlasChartOptions,
) {
    // SAFETY: Forwarded to `impl_compute_charts`.
    unsafe {
        impl_compute_charts(atlas, chart_options);
    }
}

/// Packs computed charts into atlas sheets and populates output meshes (`xatlasPackCharts`).
///
/// # Safety
/// `atlas` must be null or valid; `pack_options` may be null (for defaults) or readable.
#[no_mangle]
pub unsafe extern "C" fn xatlasPackCharts(
    atlas: *mut XatlasAtlas,
    pack_options: *const XatlasPackOptions,
) {
    // SAFETY: Forwarded to `impl_pack_charts`.
    unsafe {
        impl_pack_charts(atlas, pack_options);
    }
}

/// Runs `xatlasComputeCharts` followed by `xatlasPackCharts` (`xatlasGenerate`).
///
/// # Safety
/// `atlas` must be null or valid; option pointers may be null (for defaults) or readable.
#[no_mangle]
pub unsafe extern "C" fn xatlasGenerate(
    atlas: *mut XatlasAtlas,
    chart_options: *const XatlasChartOptions,
    pack_options: *const XatlasPackOptions,
) {
    // SAFETY: Forwarded to `impl_generate`.
    unsafe {
        impl_generate(atlas, chart_options, pack_options);
    }
}

/// Registers or clears a progress callback on `atlas` (`xatlasSetProgressCallback`).
///
/// # Safety
/// `atlas` must be null or valid; `progress_func` if non-null must be callable with `progress_user_data`.
#[no_mangle]
pub unsafe extern "C" fn xatlasSetProgressCallback(
    atlas: *mut XatlasAtlas,
    progress_func: XatlasProgressFunc,
    progress_user_data: *mut c_void,
) {
    // SAFETY: Forwarded to `impl_set_progress`.
    unsafe {
        impl_set_progress(atlas, progress_func, progress_user_data);
    }
}

/// Optional custom allocator hook (`xatlasSetAlloc`; safe no-op using Rust global allocator).
#[no_mangle]
pub extern "C" fn xatlasSetAlloc(_realloc_func: XatlasReallocFunc, _free_func: XatlasFreeFunc) {}

/// Optional logging callback hook (`xatlasSetPrint`; quiet safe no-op).
#[no_mangle]
pub extern "C" fn xatlasSetPrint(_print: *const c_void, _verbose: bool) {}

/// Returns static NUL-terminated error string (`xatlasAddMeshErrorString`).
#[no_mangle]
pub extern "C" fn xatlasAddMeshErrorString(error: u32) -> *const c_char {
    match error {
        0 => c"Success".as_ptr(),
        1 => c"Error".as_ptr(),
        2 => c"IndexOutOfRange".as_ptr(),
        3 => c"InvalidFaceVertexCount".as_ptr(),
        4 => c"InvalidIndexCount".as_ptr(),
        _ => c"Unknown".as_ptr(),
    }
}

/// Returns static NUL-terminated progress category string (`xatlasProgressCategoryString`).
#[no_mangle]
pub extern "C" fn xatlasProgressCategoryString(category: u32) -> *const c_char {
    match category {
        0 => c"AddMesh".as_ptr(),
        1 => c"ComputeCharts".as_ptr(),
        2 => c"PackCharts".as_ptr(),
        3 => c"BuildOutputMeshes".as_ptr(),
        _ => c"Unknown".as_ptr(),
    }
}

/// Initializes an `xatlasMeshDecl` with default values (`xatlasMeshDeclInit`).
///
/// # Safety
/// If `mesh_decl` is non-null, it must point to `sizeof(XatlasMeshDecl)` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn xatlasMeshDeclInit(mesh_decl: *mut XatlasMeshDecl) {
    if !mesh_decl.is_null() {
        // SAFETY: Unaligned-safe write to non-null `mesh_decl`.
        unsafe {
            ptr::write_unaligned(mesh_decl, XatlasMeshDecl::default());
        }
    }
}

/// Initializes an `xatlasUvMeshDecl` with default values (`xatlasUvMeshDeclInit`).
///
/// # Safety
/// If `uv_mesh_decl` is non-null, it must point to `sizeof(XatlasUvMeshDecl)` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn xatlasUvMeshDeclInit(uv_mesh_decl: *mut XatlasUvMeshDecl) {
    if !uv_mesh_decl.is_null() {
        // SAFETY: Unaligned-safe write to non-null `uv_mesh_decl`.
        unsafe {
            ptr::write_unaligned(uv_mesh_decl, XatlasUvMeshDecl::default());
        }
    }
}

/// Initializes an `xatlasChartOptions` with default values (`xatlasChartOptionsInit`).
///
/// # Safety
/// If `chart_options` is non-null, it must point to `sizeof(XatlasChartOptions)` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn xatlasChartOptionsInit(chart_options: *mut XatlasChartOptions) {
    if !chart_options.is_null() {
        // SAFETY: Unaligned-safe write to non-null `chart_options`.
        unsafe {
            ptr::write_unaligned(chart_options, XatlasChartOptions::default());
        }
    }
}

/// Initializes an `xatlasPackOptions` with default values (`xatlasPackOptionsInit`).
///
/// # Safety
/// If `pack_options` is non-null, it must point to `sizeof(XatlasPackOptions)` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn xatlasPackOptionsInit(pack_options: *mut XatlasPackOptions) {
    if !pack_options.is_null() {
        // SAFETY: Unaligned-safe write to non-null `pack_options`.
        unsafe {
            ptr::write_unaligned(pack_options, XatlasPackOptions::default());
        }
    }
}

/// Flat allocation-safe one-shot parameterization & packing C helper (`bg_run_mesh`) matching
/// `xa_oracle_run_mesh` for differential & WASI testing.
///
/// # Safety
/// Input and output pointers must be valid for their declared element capacities.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn bg_run_mesh(
    positions: *const f32,
    vertex_count: u32,
    indices: *const u32,
    index_count: u32,
    resolution: u32,
    padding: u32,
    block_align: c_int,
    brute_force: c_int,
    out_stats_8u32: *mut u32,
    out_uvs_cap: *mut f32,
    max_out_verts: u32,
    out_indices_cap: *mut u32,
    out_xref_cap: *mut u32,
) -> c_int {
    // SAFETY: Forwarded to `impl_bg_run_mesh`.
    unsafe {
        impl_bg_run_mesh(
            positions,
            vertex_count,
            indices,
            index_count,
            resolution,
            padding,
            block_align,
            brute_force,
            out_stats_8u32,
            out_uvs_cap,
            max_out_verts,
            out_indices_cap,
            out_xref_cap,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    #[allow(clippy::cast_ptr_alignment)]
    fn ffi_c99_lifecycle_unaligned_and_miri_provenance() {
        unsafe {
            // Null safety checks
            xatlasDestroy(ptr::null_mut());
            xatlasMeshDeclInit(ptr::null_mut());
            xatlasUvMeshDeclInit(ptr::null_mut());
            xatlasChartOptionsInit(ptr::null_mut());
            xatlasPackOptionsInit(ptr::null_mut());
            assert_eq!(
                xatlasAddMesh(ptr::null_mut(), ptr::null(), 0),
                AddMeshError::Error as u32
            );

            // Full quad + re-pack lifecycle under Miri Stacked & Tree Borrows
            let atlas = xatlasCreate();
            assert!(!atlas.is_null());

            // Odd-byte unaligned MeshDecl buffer test
            let mut raw_decl_bytes = vec![0_u8; size_of::<XatlasMeshDecl>() + 7];
            let unaligned_decl = raw_decl_bytes.as_mut_ptr().add(1).cast::<XatlasMeshDecl>();
            xatlasMeshDeclInit(unaligned_decl);

            let pos: [f32; 12] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0];
            let idx: [u32; 6] = [0, 1, 2, 0, 2, 3];
            let mut d = ptr::read_unaligned(unaligned_decl);
            d.vertex_position_data = pos.as_ptr().cast::<c_void>();
            d.vertex_position_stride = 12;
            d.vertex_count = 4;
            d.index_data = idx.as_ptr().cast::<c_void>();
            d.index_count = 6;
            d.index_format = 1;
            ptr::write_unaligned(unaligned_decl, d);

            assert_eq!(
                xatlasAddMesh(atlas, unaligned_decl, 1),
                AddMeshError::Success as u32
            );
            let fast_po = XatlasPackOptions {
                resolution: if cfg!(miri) { 16 } else { 0 },
                ..XatlasPackOptions::default()
            };
            xatlasGenerate(
                atlas,
                ptr::null(),
                if cfg!(miri) {
                    &raw const fast_po
                } else {
                    ptr::null()
                },
            );

            let pub_a = &*atlas;
            assert_eq!(pub_a.mesh_count, 1);
            assert_eq!(pub_a.chart_count, 1);
            assert!(pub_a.width > 0 && pub_a.height > 0);
            let m0 = &*pub_a.meshes;
            assert_eq!(m0.vertex_count, 4);
            assert_eq!(m0.index_count, 6);

            // Second `xatlasPackCharts` call with `create_image = true, block_align = true, padding = 2`
            let po = XatlasPackOptions {
                resolution: if cfg!(miri) { 16 } else { 64 },
                padding: if cfg!(miri) { 1 } else { 2 },
                block_align: true,
                create_image: true,
                ..XatlasPackOptions::default()
            };
            xatlasPackCharts(atlas, &raw const po);
            assert!(!(*atlas).image.is_null());

            xatlasDestroy(atlas);

            // Unaligned `bg_run_mesh` check
            let mut stats_raw = vec![0_u8; 8 * 4 + 3];
            let mut uvs_raw = vec![0_u8; 8 * 8 + 3];
            let stats_p = stats_raw.as_mut_ptr().add(1).cast::<u32>();
            let uvs_p = uvs_raw.as_mut_ptr().add(1).cast::<f32>();
            let rc = bg_run_mesh(
                pos.as_ptr(),
                4,
                idx.as_ptr(),
                6,
                if cfg!(miri) { 16 } else { 64 },
                1,
                1,
                0,
                stats_p,
                uvs_p,
                8,
                ptr::null_mut(),
                ptr::null_mut(),
            );
            assert_eq!(rc, 0);
            assert_eq!(ptr::read_unaligned(stats_p.add(5)), 4);
        }
    }
}
