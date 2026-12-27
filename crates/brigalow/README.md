# brigalow

[![Crates.io](https://img.shields.io/crates/v/brigalow.svg)](https://crates.io/crates/brigalow)
[![Docs.rs](https://docs.rs/brigalow/badge.svg)](https://docs.rs/brigalow)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/taconotsandwich/brigalow/blob/main/LICENSE)

`brigalow` (*Acacia harpophylla*) is a **100% safe (`#![forbid(unsafe_code)]`)**, **`#![no_std]` + `alloc`** 3D mesh UV parameterization (`LSCM`) and atlas packing crate with 1:1 pipeline parity with Jonathan Young's [`jpcy/xatlas`](https://github.com/jpcy/xatlas).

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

## Pipeline Stages

- **Mesh Ingestion (`mesh`)**: Strided vertex/normal/UV buffers, `UInt16`/`UInt32` + signed `index_offset`, N-gon fan triangulation, deterministic spatial vertex welding, and half-edge twin manifold construction.
- **Chart Segmentation (`segment`)**: Coplanar connected-component fast-path and Euler-characteristic (`V - E + F = 1`) disk-preserving Lloyd-Dijkstra proxy chart growth.
- **Parameterization (`param`)**: `Planar` / `Ortho` projections, Least-Squares Conformal Maps (`LSCM`) via `#![no_std]` CSR Jacobi-preconditioned Conjugate Gradient, `UniformGrid2` self-intersection checks, custom `ParamCallback`, and recursive `Piecewise` splitting.
- **Atlas Packing (`pack`)**: Monotone-chain convex hull + rotating-calipers alignment, 64-bit word-packed `BitImage` rasterization, bilinear + padding dilation, `block_align` / 90-degree rotation / `brute_force` / multi-atlas packing, and 32-bit occupancy `image` output.

## Cargo Features

| Feature | Default | Description |
| :--- | :---: | :--- |
| `alloc` | Yes | Core `#![no_std]` + `alloc` parameterization and packing pipeline (`Atlas`) |
| `std` | No | Forwards `std` to `glam` and `bytemuck` |
| `parallel` | No | Enables `std` + `rayon` parallel processing |
| `serde` | No | Enables `#![no_std]` `Serialize` / `Deserialize` |

C99 `xatlas_c.h` FFI (`brigalow-ffi`), WebAssembly SIMD128 (`brigalow-wasm`), formal proofs, and [benchmarks](https://github.com/taconotsandwich/brigalow/blob/main/BENCHMARKS.md) live in the [GitHub repository](https://github.com/taconotsandwich/brigalow).

## Credits & License

Clean-room Rust port compatible with [`jpcy/xatlas`](https://github.com/jpcy/xatlas) (Jonathan Young, MIT) and [`thekla_atlas`](https://github.com/Thekla/thekla_atlas) (Thekla, Inc. / Ignacio Castano, MIT). Licensed under the [MIT License](https://github.com/taconotsandwich/brigalow/blob/main/LICENSE).
