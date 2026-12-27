# brigalow

[![Crates.io](https://img.shields.io/crates/v/brigalow.svg)](https://crates.io/crates/brigalow)
[![Docs.rs](https://docs.rs/brigalow/badge.svg)](https://docs.rs/brigalow)
[![CI](https://github.com/taconotsandwich/brigalow/actions/workflows/ci.yml/badge.svg)](https://github.com/taconotsandwich/brigalow/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

`brigalow` (*Acacia harpophylla*) is a 100% safe (`#![forbid(unsafe_code)]`), `#![no_std]` + `alloc` 3D mesh UV parameterization (`LSCM`) and atlas packing library with 1:1 pipeline and C99 `xatlas_c.h` ABI parity with Jonathan Young's [`jpcy/xatlas`](https://github.com/jpcy/xatlas).

## Installation

```toml
[dependencies]
brigalow = "0.1"
```

Optional parallel chart packing (`rayon`) or `serde`:

```toml
[dependencies]
brigalow = { version = "0.1", features = ["parallel", "serde"] }
```

## Quick Start

```rust
use brigalow::{Atlas, ChartOptions, MeshDecl, PackOptions};

let positions: [f32; 12] = [
    0.0, 0.0, 0.0,
    1.0, 0.0, 0.0,
    1.0, 1.0, 0.0,
    0.0, 1.0, 0.0,
];
let indices: [u32; 6] = [0, 1, 2, 0, 2, 3];

let mut atlas = Atlas::new();
atlas
    .add_mesh(&MeshDecl::from_positions_and_indices(&positions, &indices))
    .unwrap();
atlas.generate(&ChartOptions::default(), &PackOptions::default());

assert_eq!(atlas.chart_count(), 1);
assert!(atlas.width() > 0 && atlas.height() > 0);
```

## Pipeline Architecture

- **Stage 1 (`mesh`)**: Strided vertex/normal/UV ingestion, `UInt16`/`UInt32` + signed `index_offset` decoding, N-gon fan triangulation, deterministic spatial vertex welding, and half-edge twin manifold construction.
- **Stage 2 (`segment`)**: Coplanar connected-component fast-path and Euler-characteristic (`V - E + F = 1`) disk-preserving Lloyd-Dijkstra proxy chart growth.
- **Stage 3 (`param`)**: `Planar` and `Ortho` projections, Least-Squares Conformal Maps (`LSCM`) solved via `#![no_std]` CSR Jacobi-preconditioned Conjugate Gradient (`tol = 1e-6`), `UniformGrid2` boundary self-intersection verification, and recursive `Piecewise` splitting fallback.
- **Stage 4 (`pack`)**: 2D monotone-chain convex hull + rotating-calipers minimum-area bounding box alignment, 64-bit word-packed `BitImage` triangle rasterizer, bilinear + padding dilation, 4x4 `block_align` / 90-degree rotation / `brute_force` / multi-atlas packing, 75%-utilization `texels_per_unit` solver, and 32-bit occupancy `image` generation.

## Cargo Features

| Feature | Default | Description |
| :--- | :---: | :--- |
| `alloc` | Yes | Core `#![no_std]` + `alloc` parameterization and packing pipeline (`Atlas`) |
| `std` | No | Enables `std` forwarding to `glam` and `bytemuck` |
| `parallel` | No | Enables `std` + `rayon` parallel processing |
| `serde` | No | Enables `#![no_std]` `Serialize` / `Deserialize` on option and output types |

## Workspace Crates

- **`crates/brigalow`**: Publishable core Rust crate (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`).
- **`crates/brigalow-ffi`**: Zero-unwind `#![no_std]` C99 static/shared library (`libbrigalow_ffi.a` / `.so`) exporting all 17 `xatlas*` functions matching unmodified `include/xatlas_c.h` (`publish = false`).
- **`crates/brigalow-wasm`** & **`ts/`**: `#![forbid(unsafe_code)]` WebAssembly SIMD128 bindings (`parameterizeMeshWasm`, `parameterizeMeshInto`, `packUvMeshWasm`) (`publish = false`).

## Benchmarks

See **[`BENCHMARKS.md`](BENCHMARKS.md)** for the full head-to-head speed, peak heap memory, and multi-ISA determinism report against C++17 `jpcy/xatlas`:
- **9 / 9 (`100%`)** 3D LSCM parameterization and 2D UV lightmap packing workloads strictly faster than C++ `xatlas` (geomean **`0.376x` / `2.66x` faster**; up to **`18.33x` faster** on 4096px diagonal slivers and **`4.23x` faster** on 16-sphere 3D LSCM).
- **Strictly lower peak heap (`0.248x`–`0.926x`)** and up to **16.3x fewer heap allocations** across 3D and multi-page 2D packing workloads, with bit-identical output across `x86_64`, `aarch64`, and `wasm32-simd128`.

## Verification

- **`formal_proofs/`**: Z3 SMT bit-vector & real-algebraic theorems (`verify_z3.py`), zero-unwind `objdump` & WASM `v128` verification (`verify_codegen_ir.py`), 18 Kani harnesses, Nightly Miri, and 24/24 killed semantic mutants (`run_mutation_audit.py`).
- **`c_xatlas_tests/`**: Pure C11 `-Wall -Wextra -Werror` `xatlas_c.h` ABI suite + upstream C++ `xatlas` differential checks across `x86-64-v3`, `SSE2`, Clang `ASan+UBSan`, and `aarch64`.
- **`ts/`**: Node.js WASM SIMD128 `<->` WASI C++ `xatlas` oracle lockstep & stress suite.

## Credits & License

Clean-room Rust port compatible with [`jpcy/xatlas`](https://github.com/jpcy/xatlas) (Jonathan Young, MIT) and [`thekla_atlas`](https://github.com/Thekla/thekla_atlas) (Thekla, Inc. / Ignacio Castano, MIT). For C/C++ projects, use upstream [`jpcy/xatlas`](https://github.com/jpcy/xatlas) directly.

Licensed under the [MIT License](LICENSE).
