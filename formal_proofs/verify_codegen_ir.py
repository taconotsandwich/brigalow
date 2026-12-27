#!/usr/bin/env python3
"""
Codegen IR / Disassembly (ELF / Mach-O / COFF), Zero-`fmaf` WASM SIMD Gate,
& Multi-Architecture (`x86_64 == ARM64 == WASM simd128`) Bit-Exact Parity Gate for `brigalow`.
"""
import argparse
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tempfile

PANIC_PATTERNS = re.compile(
    r"(rust_begin_unwind|panic_bounds_check|slice_index_len_fail|"
    r"unwrap_failed|_Unwind_Resume|core::panicking)"
)
FMA_SW_RE = re.compile(r"(?:call\s+\$|\(func\s+\$)[^\s)]*(?:fmaf|3fma\b|_fma\b|\bfmaf?\b)")


def cargo_base_args() -> list[str]:
    return ["cargo"] + (["--offline"] if os.environ.get("CARGO_NET_OFFLINE") == "true" else [])


def run_cmd(cmd: list[str], env: dict[str, str] | None = None, cwd: pathlib.Path | None = None) -> str:
    merged = os.environ.copy()
    if env:
        merged.update(env)
    p = subprocess.run([str(c) for c in cmd], cwd=str(cwd) if cwd else None, env=merged, capture_output=True, text=True)
    if p.returncode != 0:
        print(f"[FAIL] Command failed: {' '.join(str(c) for c in cmd)}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
        sys.exit(1)
    return p.stdout


def has_rust_target(triple: str) -> bool:
    p = subprocess.run(["rustc", "--print", "sysroot"], text=True, capture_output=True)
    if p.returncode == 0:
        tlib = pathlib.Path(p.stdout.strip()) / "lib" / "rustlib" / triple / "lib"
        if tlib.is_dir() and any(tlib.iterdir()):
            return True
    if shutil.which("rustup"):
        pr = subprocess.run(["rustup", "target", "list", "--installed"], text=True, capture_output=True)
        if pr.returncode == 0:
            return triple in pr.stdout.splitlines()
    return False


def find_objdump(for_triple: str | None = None) -> list[str] | None:
    if for_triple and for_triple.startswith("aarch64") and "linux" in for_triple:
        if shutil.which("aarch64-linux-gnu-objdump"):
            return ["aarch64-linux-gnu-objdump"]
    for cand in ("llvm-objdump", "llvm-objdump-18", "llvm-objdump-17", "llvm-objdump-16", "objdump"):
        if shutil.which(cand):
            return [cand]
    if sys.platform == "darwin" and shutil.which("xcrun"):
        p = subprocess.run(["xcrun", "-f", "llvm-objdump"], text=True, capture_output=True)
        if p.returncode == 0 and p.stdout.strip():
            return [p.stdout.strip()]
    return None


def extract_symbol_bodies(disasm: str, prefixes: tuple[str, ...]) -> dict[str, str]:
    # Strip optional leading `_` so Mach-O (`_xatlasCreate`, `_bg_*`) and COFF symbols match cleanly
    header_re = re.compile(r"^[0-9a-fA-F]+\s+<_?([^>]+)>:\s*$")
    symbols: dict[str, list[str]] = {}
    current = None
    for line in disasm.splitlines():
        m = header_re.match(line)
        if m:
            sym = m.group(1)
            current = sym if sym.startswith(prefixes) else None
            if current is not None:
                symbols[current] = []
        elif current is not None:
            symbols[current].append(line)
    return {k: "\n".join(v) for k, v in symbols.items()}


def locate_ffi_lib(target_dir: pathlib.Path, triple: str | None) -> pathlib.Path | None:
    lib_dir = (target_dir / triple / "release") if triple else (target_dir / "release")
    for nm in ("libbrigalow_ffi.a", "brigalow_ffi.lib", "libbrigalow_ffi.dylib", "libbrigalow_ffi.so", "brigalow_ffi.dll"):
        cand = lib_dir / nm
        if cand.exists():
            return cand
    return None


def check_native_artifact(
    label: str, objdump_cmd: list[str], lib_path: pathlib.Path, prefixes: tuple[str, ...]
) -> int:
    if not lib_path.exists():
        print(f"[FAIL] {label}: missing artifact {lib_path}")
        return 1
    disasm = run_cmd(objdump_cmd + ["-d", str(lib_path)])
    bodies = extract_symbol_bodies(disasm, prefixes)
    if not bodies:
        print(f"[FAIL] {label}: no exported symbols matching {prefixes} in {lib_path}")
        return 1
    failures = 0
    for sym, body in sorted(bodies.items()):
        hits = PANIC_PATTERNS.findall(body)
        if hits:
            print(f"[FAIL] {label}::{sym}: panic/unwind hits={sorted(set(hits))}")
            failures += 1
    print(f"[{'PASS' if failures == 0 else 'FAIL'}] {label}: checked {len(bodies)} symbols, {failures} violations")
    return failures


def check_wasm_simd(wasm_path: pathlib.Path, min_v128: int, ws_root: pathlib.Path, target_dir: pathlib.Path, strict_ci: bool) -> int:
    if not shutil.which("wasm2wat"):
        if strict_ci:
            print("[FAIL] --strict-ci requires wasm2wat")
            return 1
        print("[SKIP] wasm2wat not installed; skipping WASM disassembly check.")
        return 0
    if not wasm_path.exists() and has_rust_target("wasm32-unknown-unknown"):
        run_cmd(
            cargo_base_args() + ["build", "--locked", "--release", "-p", "brigalow-wasm", "--target", "wasm32-unknown-unknown"],
            env={"CARGO_TARGET_DIR": str(target_dir), "RUSTFLAGS": "-C target-feature=+simd128"},
            cwd=ws_root,
        )
    if not wasm_path.exists():
        print(f"[FAIL] wasm32: missing artifact {wasm_path}")
        return 1
    wat = run_cmd(["wasm2wat", str(wasm_path)])
    v128_hits = len(re.findall(r"\b(?:f32x4|f64x2|i32x4|i8x16|v128)\.[a-z0-9_]+", wat))
    fma_hits = FMA_SW_RE.findall(wat)
    if fma_hits:
        print(f"[FAIL] wasm32 ({wasm_path.name}): found {len(fma_hits)} software fmaf/fma hits: {fma_hits[:5]}")
        return 1
    ok = v128_hits >= min_v128
    print(f"[{'PASS' if ok else 'FAIL'}] wasm32 ({wasm_path.name}): v128_ops={v128_hits} (min={min_v128}), software_fmaf=0")
    return 0 if ok else 1


def check_cross_arch_bit_parity(ws_root: pathlib.Path, strict_ci: bool) -> int:
    """Executes 200-chart UV packing and 3D mesh LSCM unwrapping across host, ARM64, and WASM simd128,
    asserting 100% bit-exact output (UVs, vertex cross-refs, indices, and atlas dimensions)."""
    brigalow_path = (ws_root / "crates/brigalow").resolve()
    probe_lib = r"""
use brigalow::{Atlas, ChartOptions, IndexFormat, MeshDecl, PackOptions, UvMeshDecl};

fn fnv1a(mut h: u64, bits: u32) -> u64 {
    h ^= u64::from(bits);
    h.wrapping_mul(0x1000_0000_01B3)
}

pub fn compute_uv_pack_hash() -> u64 {
    let mut uvs = Vec::with_capacity(200 * 5);
    let mut idx = Vec::with_capacity(200 * 9);
    let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
    let mut next_f = || -> f32 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        ((rng >> 40) as f32) / ((1_u32 << 24) as f32)
    };
    for c in 0..200_u32 {
        let bx = (c % 25) as f32 * 0.05;
        let by = (c / 25) as f32 * 0.05;
        let w = 0.008 + next_f() * 0.032;
        let h = 0.006 + next_f() * 0.028;
        let sk = next_f() * 0.006;
        let v0 = uvs.len() as u32;
        uvs.push([bx, by]);
        uvs.push([bx + w, by]);
        uvs.push([bx + w * 0.55 + sk, by + h * 0.55]);
        uvs.push([bx + sk, by + h]);
        uvs.push([bx, by + h * 0.6]);
        idx.extend_from_slice(&[v0, v0 + 1, v0 + 2, v0, v0 + 2, v0 + 4, v0 + 4, v0 + 2, v0 + 3]);
    }
    let mut atlas = Atlas::new();
    atlas.add_uv_mesh(&UvMeshDecl {
        vertex_uv_data: bytemuck::cast_slice(&uvs),
        vertex_stride: 8,
        vertex_count: uvs.len() as u32,
        index_data: Some(bytemuck::cast_slice(&idx)),
        index_count: idx.len() as u32,
        index_format: IndexFormat::UInt32,
        ..UvMeshDecl::default()
    }).unwrap();
    atlas.generate(&ChartOptions::default(), &PackOptions { bilinear: true, block_align: true, padding: 2, ..PackOptions::default() });
    let mut h = 0xCBF2_9CE4_8422_2325_u64;
    h = fnv1a(h, atlas.width());
    h = fnv1a(h, atlas.height());
    h = fnv1a(h, atlas.atlas_count());
    h = fnv1a(h, atlas.chart_count());
    for m in atlas.meshes() {
        for v in &m.vertices {
            h = fnv1a(h, v.uv[0].to_bits());
            h = fnv1a(h, v.uv[1].to_bits());
            h = fnv1a(h, v.xref);
        }
        for &ix in &m.indices { h = fnv1a(h, ix); }
    }
    h
}

pub fn compute_3d_unwrap_hash() -> u64 {
    let pos: &[[f32; 3]] = &[
        [-1.0, -1.0, -1.0], [ 1.0, -1.0, -1.0], [ 1.0,  1.0, -1.0], [-1.0,  1.0, -1.0],
        [-1.0, -1.0,  1.0], [ 1.0, -1.0,  1.0], [ 1.0,  1.0,  1.0], [-1.0,  1.0,  1.0],
        [ 3.0,  0.0,  0.0], [ 4.0,  1.5,  0.5], [ 3.5,  0.2,  1.75], [ 4.25, -0.8, 0.75],
    ];
    let idx: &[u32] = &[
        0,2,1, 0,3,2, 4,5,6, 4,6,7, 0,1,5, 0,5,4,
        2,3,7, 2,7,6, 1,2,6, 1,6,5, 3,0,4, 3,4,7,
        8,9,10, 8,10,11, 8,11,9, 9,11,10,
    ];
    let mut atlas = Atlas::new();
    atlas.add_mesh(&MeshDecl {
        vertex_position_data: bytemuck::cast_slice(pos),
        vertex_position_stride: 12,
        vertex_count: pos.len() as u32,
        index_data: Some(bytemuck::cast_slice(idx)),
        index_count: idx.len() as u32,
        index_format: IndexFormat::UInt32,
        ..MeshDecl::default()
    }).unwrap();
    atlas.generate(&ChartOptions::default(), &PackOptions { padding: 2, bilinear: true, block_align: true, ..PackOptions::default() });
    let mut h = 0xCBF2_9CE4_8422_2325_u64;
    h = fnv1a(h, atlas.width());
    h = fnv1a(h, atlas.height());
    h = fnv1a(h, atlas.atlas_count());
    h = fnv1a(h, atlas.chart_count());
    for m in atlas.meshes() {
        for v in &m.vertices {
            h = fnv1a(h, v.uv[0].to_bits());
            h = fnv1a(h, v.uv[1].to_bits());
            h = fnv1a(h, v.xref);
        }
        for &ix in &m.indices { h = fnv1a(h, ix); }
    }
    h
}

#[no_mangle] pub extern "C" fn wasm_uv_hash() -> u64 { compute_uv_pack_hash() }
#[no_mangle] pub extern "C" fn wasm_3d_hash() -> u64 { compute_3d_unwrap_hash() }
"""
    probe_main = """
fn main() {
    println!("0x{:016X} 0x{:016X}", bg_eq::compute_uv_pack_hash(), bg_eq::compute_3d_unwrap_hash());
}
"""
    mach = platform.machine().lower()
    is_x86 = mach in ("x86_64", "amd64")

    with tempfile.TemporaryDirectory(prefix="brigalow_arch_eq_") as tmp_s:
        tmp = pathlib.Path(tmp_s)
        shutil.copy(ws_root / "Cargo.lock", tmp / "Cargo.lock")
        (tmp / "Cargo.toml").write_text(
            f'[package]\nname = "bg_eq"\nversion = "0.1.0"\nedition = "2021"\n'
            f'[lib]\ncrate-type = ["rlib", "cdylib"]\n'
            f'[dependencies]\n'
            f'brigalow = {{ path = "{brigalow_path.as_posix()}", features = ["std"] }}\n'
            f'bytemuck = "1.25"\n'
        )
        (tmp / "src").mkdir()
        (tmp / "src/lib.rs").write_text(probe_lib)
        (tmp / "src/main.rs").write_text(probe_main)

        tdir = tmp / "target"
        hashes: dict[str, tuple[str, str]] = {}

        host_flag = "-C target-cpu=x86-64-v3" if is_x86 else ""
        hout = run_cmd(
            cargo_base_args() + ["run", "--quiet", "--release"],
            env={"CARGO_TARGET_DIR": str(tdir), "RUSTFLAGS": host_flag},
            cwd=tmp,
        ).strip().split()
        hashes[f"host-{mach}"] = (hout[0], hout[1])
        shutil.rmtree(tdir, ignore_errors=True)

        if sys.platform.startswith("linux") and is_x86:
            if has_rust_target("aarch64-unknown-linux-gnu") and shutil.which("qemu-aarch64") and shutil.which("aarch64-linux-gnu-gcc"):
                run_cmd(
                    cargo_base_args() + ["build", "--quiet", "--release", "--bin", "bg_eq", "--target", "aarch64-unknown-linux-gnu"],
                    env={
                        "CARGO_TARGET_DIR": str(tdir),
                        "CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER": "aarch64-linux-gnu-gcc",
                        "RUSTFLAGS": "",
                    },
                    cwd=tmp,
                )
                arm_out = run_cmd(
                    ["qemu-aarch64", "-L", "/usr/aarch64-linux-gnu", str(tdir / "aarch64-unknown-linux-gnu/release/bg_eq")],
                    cwd=tmp,
                ).strip().split()
                hashes["aarch64-neon"] = (arm_out[0], arm_out[1])
                shutil.rmtree(tdir, ignore_errors=True)
            elif strict_ci:
                print("[FAIL] --strict-ci on Linux x86_64 requires qemu-aarch64 and aarch64-unknown-linux-gnu")
                return 1

        if has_rust_target("wasm32-unknown-unknown") and shutil.which("node"):
            run_cmd(
                cargo_base_args() + ["build", "--quiet", "--release", "--lib", "--target", "wasm32-unknown-unknown"],
                env={"CARGO_TARGET_DIR": str(tdir), "RUSTFLAGS": "-C target-feature=+simd128"},
                cwd=tmp,
            )
            wasm_bin = (tdir / "wasm32-unknown-unknown/release/bg_eq.wasm").as_posix()
            js = (
                "const fs=require('fs');"
                f"const buf=fs.readFileSync({wasm_bin!r});"
                "WebAssembly.instantiate(buf).then(({instance})=>{"
                "const u=BigInt.asUintN(64,instance.exports.wasm_uv_hash());"
                "const m=BigInt.asUintN(64,instance.exports.wasm_3d_hash());"
                "const hex=x=>'0x'+x.toString(16).toUpperCase().padStart(16,'0');"
                "console.log(hex(u)+' '+hex(m));"
                "});"
            )
            wout = run_cmd(["node", "-e", js], cwd=tmp).strip().split()
            hashes["wasm32-simd128"] = (wout[0], wout[1])
            shutil.rmtree(tdir, ignore_errors=True)
        elif strict_ci:
            print("[FAIL] --strict-ci requires node and wasm32-unknown-unknown target")
            return 1

        if len(set(hashes.values())) != 1:
            print(f"[FAIL] brigalow cross-arch bit mismatch: {hashes}")
            return 1
        uv_h, m3d_h = next(iter(hashes.values()))
        print(f"[PASS] cross-arch bit parity ({' == '.join(hashes.keys())}): UV-pack={uv_h}, 3D-LSCM={m3d_h} (0 differing bits)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default="brigalow")
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path("."))
    ap.add_argument("--target-dir", type=pathlib.Path, default=None)
    ap.add_argument("--min-v128", type=int, default=200)
    ap.add_argument("--skip-aarch64", action="store_true")
    ap.add_argument("--skip-wasm", action="store_true")
    ap.add_argument("--skip-bit-parity", action="store_true")
    ap.add_argument("--extra-ffi", action="append", default=[])
    ap.add_argument("--only-extra-ffi", action="store_true")
    ap.add_argument("--only-bit-parity", action="store_true")
    ap.add_argument("--strict-ci", action="store_true")
    args = ap.parse_args()

    ws_root = args.root.resolve()
    tdir = args.target_dir if args.target_dir is not None else pathlib.Path(os.environ.get("CARGO_TARGET_DIR", str(ws_root / "target")))
    prefixes = ("xatlas", "bg_")
    errs = 0

    if args.only_bit_parity:
        return 0 if check_cross_arch_bit_parity(ws_root, args.strict_ci) == 0 else 1

    if args.extra_ffi:
        objdump_cmd = find_objdump(None)
        if not objdump_cmd:
            print("[FAIL] No objdump/llvm-objdump found for --extra-ffi")
            return 1
        for spec in args.extra_ffi:
            lbl, p_str = spec.split("=", 1)
            errs += check_native_artifact(lbl, objdump_cmd, pathlib.Path(p_str), prefixes)
        if args.only_extra_ffi:
            return 0 if errs == 0 else 1

    mach = platform.machine().lower()
    host_objdump = find_objdump(None)
    host_lib = locate_ffi_lib(tdir, None)
    if host_lib is None:
        run_cmd(cargo_base_args() + ["build", "--locked", "--release", "-p", "brigalow-ffi"], env={"CARGO_TARGET_DIR": str(tdir)}, cwd=ws_root)
        host_lib = locate_ffi_lib(tdir, None)
    if host_objdump and host_lib:
        errs += check_native_artifact(f"host-{mach}", host_objdump, host_lib, prefixes)
    elif args.strict_ci:
        print("[FAIL] --strict-ci: missing host objdump or libbrigalow_ffi")
        return 1

    if not args.skip_aarch64 and sys.platform.startswith("linux") and mach in ("x86_64", "amd64"):
        arm_lib = locate_ffi_lib(tdir, "aarch64-unknown-linux-gnu")
        arm_objdump = find_objdump("aarch64-unknown-linux-gnu")
        if arm_lib and arm_objdump:
            errs += check_native_artifact("aarch64-linux-gnu", arm_objdump, arm_lib, prefixes)
        elif args.strict_ci:
            print("[FAIL] --strict-ci: missing aarch64-unknown-linux-gnu libbrigalow_ffi.a or objdump")
            return 1

    if not args.skip_wasm:
        errs += check_wasm_simd(
            tdir / "wasm32-unknown-unknown/release/brigalow_wasm.wasm",
            args.min_v128,
            ws_root,
            tdir,
            args.strict_ci,
        )
    if not args.skip_bit_parity:
        errs += check_cross_arch_bit_parity(ws_root, args.strict_ci)
    return 0 if errs == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
