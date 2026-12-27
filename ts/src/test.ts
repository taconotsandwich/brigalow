import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

// eslint-disable-next-line @typescript-eslint/no-require-imports
const bg = require("../pkg/brigalow_wasm.js");

interface OracleExports {
  memory: WebAssembly.Memory;
  malloc(size: number): number;
  free(ptr: number): void;
  xa_oracle_run_mesh(
    posPtr: number,
    vc: number,
    idxPtr: number,
    ic: number,
    res: number,
    pad: number,
    blockAlign: number,
    bruteForce: number,
    statsPtr: number,
    uvsPtr: number,
    maxVerts: number,
    outIdxPtr: number,
    outXrefPtr: number
  ): number;
}

async function loadCppOracle(): Promise<OracleExports | null> {
  const wasmPath = path.join(__dirname, "../pkg/cpp_xatlas_oracle.wasm");
  if (!fs.existsSync(wasmPath)) {
    return null;
  }
  const wasiImports: WebAssembly.Imports = {
    wasi_snapshot_preview1: {
      proc_exit: (code: number) => { throw new Error(`wasi exit ${code}`); },
      fd_close: () => 0,
      fd_seek: () => 0,
      fd_write: () => 0,
      fd_read: () => 0,
      fd_fdstat_get: () => 0,
      fd_prestat_get: () => 8,
      fd_prestat_dir_name: () => 8,
      environ_sizes_get: () => 0,
      environ_get: () => 0,
      args_sizes_get: () => 0,
      args_get: () => 0,
      clock_time_get: () => 0,
      random_get: () => 0,
    },
  };
  const { instance } = await WebAssembly.instantiate(fs.readFileSync(wasmPath), wasiImports);
  const exp = instance.exports as unknown as OracleExports & { _initialize?: () => void };
  if (typeof exp._initialize === "function") exp._initialize();
  return exp;
}

function makeCube(): { pos: Float32Array; idx: Uint32Array } {
  const pos = new Float32Array([
    0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0,
    0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1,
  ]);
  const idx = new Uint32Array([
    0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7,
    0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6,
    0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5,
  ]);
  return { pos, idx };
}

function makeSphere(segU: number, segV: number): { pos: Float32Array; idx: Uint32Array } {
  const posArr: number[] = [];
  const idxArr: number[] = [];
  for (let v = 0; v <= segV; v++) {
    const phi = (Math.PI * v) / segV;
    for (let u = 0; u <= segU; u++) {
      const theta = (2.0 * Math.PI * u) / segU;
      posArr.push(Math.sin(phi) * Math.cos(theta), Math.cos(phi), Math.sin(phi) * Math.sin(theta));
    }
  }
  const stride = segU + 1;
  for (let v = 0; v < segV; v++) {
    for (let u = 0; u < segU; u++) {
      const i0 = v * stride + u;
      const i1 = i0 + 1;
      const i2 = i0 + stride;
      const i3 = i2 + 1;
      if (v > 0) idxArr.push(i0, i1, i2);
      if (v + 1 < segV) idxArr.push(i1, i3, i2);
    }
  }
  return { pos: new Float32Array(posArr), idx: new Uint32Array(idxArr) };
}

async function main(): Promise<void> {
  const ver: string = bg.brigalowVersionInfo();
  assert.ok(ver.includes("brigalow"));

  const oracle = await loadCppOracle();
  let checks = 0;

  // 1. Box<[T]> ergonomic API + debug image flags on Cube & Sphere
  const cube = makeCube();
  const resCube = bg.parameterizeMeshWasm(cube.pos, cube.idx, 128, 2, true, false, true);
  assert.equal(resCube.chartCount, 6);
  assert.equal(resCube.vertexCount, 24);
  assert.equal(resCube.indexCount, 36);
  assert.equal(resCube.width % 4, 0);
  assert.equal(resCube.height % 4, 0);
  assert.equal(resCube.image().length, resCube.width * resCube.height * resCube.atlasCount);
  checks++;

  // 2. Odd-offset `subarray(1)` zero-allocation `parameterizeMeshInto` + WASI C++ lockstep
  const meshes = [
    { name: "Quad", pos: new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0]), idx: new Uint32Array([0, 1, 2, 0, 2, 3]), exactPlanar: true },
    { name: "Cube", pos: cube.pos, idx: cube.idx, exactPlanar: true },
    { name: "Sphere", ...makeSphere(14, 8), exactPlanar: false },
  ];

  for (const m of meshes) {
    for (const res of [0, 128]) {
      for (const blockAlign of [false, true]) {
        const vc = m.pos.length / 3;
        const ic = m.idx.length;
        // Odd subarray(1) views to verify non-16-byte-aligned SIMD128 safety
        const posPad = new Float32Array(m.pos.length + 1);
        posPad.set(m.pos, 1);
        const idxPad = new Uint32Array(m.idx.length + 1);
        idxPad.set(m.idx, 1);
        const statsPad = new Uint32Array(9);
        const uvsPad = new Float32Array(vc * 12 + 1);
        const outIdxPad = new Uint32Array(ic + 1);
        const outXrefPad = new Uint32Array(vc * 6 + 1);

        const rc = bg.parameterizeMeshInto(
          posPad.subarray(1),
          idxPad.subarray(1),
          res,
          1,
          blockAlign,
          false,
          statsPad.subarray(1),
          uvsPad.subarray(1),
          outIdxPad.subarray(1),
          outXrefPad.subarray(1)
        );
        assert.equal(rc, 0);
        const stats = statsPad.subarray(1);
        assert.equal(stats[0], 0);
        assert.equal(stats[6], ic);

        if (oracle) {
          const pPos = oracle.malloc(m.pos.byteLength);
          const pIdx = oracle.malloc(m.idx.byteLength);
          const pStats = oracle.malloc(32);
          const pUvs = oracle.malloc(vc * 6 * 8);
          const pOutIdx = oracle.malloc(ic * 4);
          const pOutXref = oracle.malloc(vc * 6 * 4);

          new Float32Array(oracle.memory.buffer, pPos, m.pos.length).set(m.pos);
          new Uint32Array(oracle.memory.buffer, pIdx, m.idx.length).set(m.idx);

          const orc = oracle.xa_oracle_run_mesh(
            pPos, vc, pIdx, ic, res, 1, blockAlign ? 1 : 0, 0,
            pStats, pUvs, vc * 6, pOutIdx, pOutXref
          );
          assert.equal(orc, 0);
          const oStats = new Uint32Array(oracle.memory.buffer, pStats, 8).slice();
          assert.equal(stats[0], oStats[0]);
          assert.equal(stats[6], oStats[6]);
          if (m.exactPlanar) {
            assert.equal(stats[4], oStats[4]);
            assert.equal(stats[5], oStats[5]);
          }

          oracle.free(pPos);
          oracle.free(pIdx);
          oracle.free(pStats);
          oracle.free(pUvs);
          oracle.free(pOutIdx);
          oracle.free(pOutXref);
        }
        checks++;
      }
    }
  }

  // 3. `packUvMeshWasm` check
  const uvRes = bg.packUvMeshWasm(
    new Float32Array([0, 0, 1, 0, 1, 1, 0, 1, 2, 0, 3, 0, 3, 1, 2, 1]),
    new Uint32Array([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]),
    64, 2, true, true
  );
  assert.equal(uvRes.chartCount, 2);
  assert.equal(uvRes.indexCount, 12);
  checks++;

  console.log(`WASM SIMD128 <-> WASI C++ XATLAS LOCKSTEP PASSED (${checks} checks, oracle=${oracle !== null})!`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
