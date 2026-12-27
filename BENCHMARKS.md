# `brigalow` Performance, Peak Heap & Multi-ISA Benchmarks

Comprehensive head-to-head profile of **`brigalow`** (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, 1:1 `xatlas_c.h` C99 ABI parity) against upstream C++17 **[`jpcy/xatlas`](https://github.com/jpcy/xatlas)** across all **9** 3D mesh parameterization (`LSCM` + planar/ortho charting) and 2D lightmap/decal UV packing workloads, peak heap & allocation footprints, and multi-architecture (`x86_64`, `aarch64`, `wasm32-simd128`) bit-exact parity gates.

## 1. Test Environment & Benchmark Methodology

### 1.1 Hardware, OS & Toolchain Environment

| Component | Specification |
|:---|:---|
| **CPU** | Intel Xeon Platinum 8481C (Sapphire Rapids, Family 6, Model 143, Stepping 8), `x86_64`, 2 cores (`1` thread/core, single-threaded execution) |
| **CPU Cache Hierarchy** | `48 KiB` L1d, `32 KiB` L1i, `2 MiB` L2, `105 MiB` L3 (1 NUMA node) |
| **Target ISA Level** | `x86-64-v3` (AVX2 + FMA + F16C + BMI1/BMI2; AVX-512 explicitly excluded via `-march=x86-64-v3` / `-C target-cpu=x86-64-v3` for fair desktop/console parity) |
| **Memory & System Allocator** | `7.8 GiB` RAM (`0 B` swap), GNU `glibc 2.36` (`Debian GLIBC 2.36-9+deb12u14`) system allocator |
| **OS & Kernel** | Debian GNU/Linux 12 (Bookworm), Linux `6.12.105+` (`x86_64`, KVM) |
| **Rust Toolchain** | `rustc 1.100.1 (20ddd0171 2026-11-25)`, **LLVM `23.1.5`** (`-C opt-level=3 -C target-cpu=x86-64-v3`) |
| **C / C++17 Baseline Toolchain** | `gcc` / `g++ 12.2.0` (`Debian 12.2.0-14+deb12u1`, `-std=c++17 -O3 -march=x86-64-v3 -DNDEBUG`) |
| **ARM64 Cross-Verification** | `aarch64-unknown-linux-gnu` NEON (`aarch64-linux-gnu-g++ 12.2.0` + `qemu-aarch64 7.2.22`) |
| **WebAssembly SIMD128 Runtime** | `wasm32-unknown-unknown` (`-C target-feature=+simd128`), `wasm-bindgen 0.2.130`, Node.js `v18.20.4` (V8 SIMD128 + WASI C++17 oracle) |
| **Formal Verification Solver** | Z3 SMT Solver `4.8.12` (`z3-solver` Python bindings) + Nightly Miri |

### 1.2 Measurement Protocol

- **Compilers & Target ISA**:
  - **Upstream C++17**: `g++ -std=c++17 -O3 -march=x86-64-v3 -DNDEBUG` (`jpcy/xatlas` single-threaded deterministic reference configuration).
  - **Rust**: `rustc 1.100.1 -C opt-level=3 -C target-cpu=x86-64-v3` (`#![forbid(unsafe_code)]` in `crates/brigalow` and `crates/brigalow-wasm`).
- **Timing & Memory Protocol**:
  - Interleaved A/B warm-cache harness (`5` interleaved C++/Rust outer rounds per workload across `3` full-suite trials; median ratio reported).
  - Exact byte-level peak heap and allocation counts captured via a custom atomic high-water-mark `GlobalAlloc` (`Rust`) and an instrumented `xatlasSetAlloc` realloc hook (`C++ xatlas`) on identical input meshes and `PackOptions`.
  - All packed atlases verified for zero texel overlap, valid UV bounds `[0, 1]`, matching page counts, and positive chart areas.

## 2. Trilogy Ecosystem Summary (68 / 68 Workloads `< 1.00x`)

| Crate | Upstream C++ Baseline | Workloads `< 1.00x` | Geomean Ratio (Rust/C++) | Geomean Speedup | Best Speedup |
|:---|:---|---:|---:|---:|---:|
| **`mulga`** | `nfrechette/rtm` v2.4.99 | **22 / 22 (100%)** | **`0.655x`** | **`1.53x`** | `25.11x` (`0.04x`, `#18`) |
| **`gidgee`** | `nfrechette/acl` v2.2.0 | **37 / 37 (100%)** | **`0.703x`** | **`1.42x`** | `10.48x` (`0.10x`, `#58`) |
| **`brigalow`** | `jpcy/xatlas` | **9 / 9 (100%)** | **`0.376x`** | **`2.66x`** | `18.33x` (`0.05x`, `#66`) |
| **Total Suite** | **All 3 Upstream C++ Libraries** | **68 / 68 (100%)** | **`0.633x`** | **`1.58x`** | `25.11x` (`0.04x`) |

## 3. `brigalow` vs Upstream C++ `jpcy/xatlas` Speed Profile (9 / 9 `< 1.00x`)

| # | Workload | Upstream C++ | Rust | Ratio (Rust/C++) | Speedup |
|---:|:---|---:|---:|---:|---:|
| `#60` | 3D CAD/Arch Atlas::generate (no UVs) | `30.054 ms` | `11.166 ms` | **`0.37x`** | `2.69x` |
| `#61` | 3D 16-Spheres LSCM Atlas::generate | `102.175 ms` | `24.136 ms` | **`0.24x`** | `4.23x` |
| `#62` | Station multi-page 512px (1,280 charts) | `99.482 ms` | `74.466 ms` | **`0.75x`** | `1.34x` |
| `#63` | City BC7 Lightmap (pad=4, block_align) | `75.428 ms` | `53.873 ms` | **`0.71x`** | `1.40x` |
| `#64` | City near-full multi-page (tpu=21.0) | `77.321 ms` | `51.128 ms` | **`0.66x`** | `1.51x` |
| `#65` | 2,400-chart modular kitbash batch | `99.629 ms` | `83.318 ms` | **`0.84x`** | `1.20x` |
| `#66` | Skinny 4096px diagonal slivers | `196.594 ms` | `10.728 ms` | **`0.05x`** | `18.33x` |
| `#67` | 2D UI/Decal auto-fit UV pack (512) | `77.565 ms` | `25.492 ms` | **`0.33x`** | `3.04x` |
| `#68` | BruteForce=true arch lightmap (96) | `1.591 ms` | `0.515 ms` | **`0.32x`** | `3.09x` |

### Key Architectural Wins

1. **64-Bit Word-Level Horizon-Skip `BitImage` Packer (`#62`–`#68`)**: Scanning 64 horizontal texels per `u64` bitwise `&` with per-row bounding-span limits, trailing-zero shifts, and monotone horizon-skip tables accelerates dense lightmap packing by **1.20x–3.09x** (`0.32x`–`0.84x`) and 4096px diagonal sliver packing by **`18.33x` (`10.728 ms` vs `196.594 ms`, `0.05x`)**.
2. **Flat CSR Jacobi-Preconditioned Conjugate Gradient LSCM (`#61`)**: Solving Least-Squares Conformal Maps directly over a flat compressed-sparse-row matrix without per-row heap vectors parameterizes and packs 16 UV-less 3D spheres in **`24.136 ms` vs C++ `102.175 ms` (`0.24x`, `4.23x` faster)**.
3. **Coplanar Connected-Component Fast Path (`#60`)**: CAD and architectural meshes with crisp face normals bypass iterative Lloyd-Dijkstra proxy chart seeding when coplanar patches already form topological disks (`V - E + F = 1`), running in **`11.166 ms` vs `30.054 ms` (`0.37x`, `2.69x` faster)**.

## 4. Peak Heap Memory & Allocation Count Audit (`< 1.00x` Across All Workloads)

Compact single-slab `ChartBitArena` bitmasks, exact-capacity output `Mesh` vectors, and dropped transient UV-ingestion weld buffers keep `brigalow` strictly below C++ `xatlas` peak heap on every 3D and 2D workload while cutting allocator traffic by **7x–16x**:

| Workload | C++ `xatlas` Peak Heap | `brigalow` Peak Heap | Heap Ratio | `brigalow` Allocs |
|:---|---:|---:|---:|---:|
| `3D_CAD_Arch` (`1024px`, `pad=2`, `block_align`) | `994,608 B` | **`246,976 B`** | **`0.248x`** | `1,941` |
| `3D_16_Spheres_LSCM` (`1024px`, `pad=1`, `bilinear`) | `4,228,668 B` | **`1,458,960 B`** | **`0.345x`** | `6,855` |
| `Kitbash_2400ch_2048px` (`pad=2`, `block_align`) | `1,796,520 B` | **`1,355,952 B`** | **`0.755x`** | `2,461` |
| `City_900ch_2048px_BC7_pad4` (`pad=4`, `block_align`) | `1,015,572 B` | **`768,544 B`** | **`0.757x`** | `959` |
| `Station_1280ch_512px_multipage` (`2` pages, `bilinear`) | `742,920 B` (`21,881` allocs) | **`687,600 B`** | **`0.926x`** | **`1,345` (`16.3x` fewer)** |

## 5. Multi-ISA Binary Footprint, SIMD Lowering & Bit-Exact Determinism

| Target / Gate | Artifact / Scope | Measured Result |
|:---|:---|:---|
| `x86_64-unknown-linux-gnu` (`x86-64-v3`) | Stripped `libbrigalow_ffi.so` (`18` `xatlas*` C symbols) | **`552,760 B` (`539.8 KiB`)**, `0` panic/unwind violations |
| `aarch64-unknown-linux-gnu` (NEON) | `libbrigalow_ffi.a` (`18` `xatlas*` C symbols) | `0` panic/unwind violations, C11 & C++17 `xatlas` parity passed under `qemu-aarch64` |
| `wasm32-unknown-unknown` (`+simd128`) | Stripped `brigalow_wasm_bg.wasm` | **`207,003 B` (`202.2 KiB`)**, **`2,672` `v128` SIMD instructions**, **`0` software `fmaf` calls** |
| Cross-ISA UV-Pack Determinism | `host-x86_64 == aarch64-neon == wasm32-simd128` | **100% bit-identical** (`0x4E745AB2D701D1E8`, `0` differing bits) |
| Cross-ISA 3D-LSCM Determinism | `host-x86_64 == aarch64-neon == wasm32-simd128` | **100% bit-identical** (`0x45C02BFDF48ED47F`, `0` differing bits) |

## 6. Reproducing Codegen, Parity & Formal Gates

```bash
# Multi-ISA disassembly, zero-fmaf WASM & x86_64 == ARM64 == WASM bit-exact parity
python3 formal_proofs/verify_codegen_ir.py

# 18 Z3 SMT theorems (QF_BV BitImage algebra & QF_NRA LSCM/Euler geometry)
python3 formal_proofs/verify_z3.py

# Pure C11 xatlas_c.h ABI + C++17 upstream xatlas differential suite
./c_xatlas_tests/run_c_tests.sh
```
