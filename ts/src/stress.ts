import assert from "node:assert/strict";
import { performance } from "node:perf_hooks";

// eslint-disable-next-line @typescript-eslint/no-require-imports
const bg = require("../pkg/brigalow_wasm.js");

function main(): void {
  const t0 = performance.now();
  const res: Float64Array = bg.runXatlasStressBenchWasm(24);
  const elapsed = performance.now() - t0;
  assert.equal(res[0], 24);
  assert.ok(res[1] >= 48);
  assert.ok(res[2] > 1000);
  assert.ok(res[3] > 3000);
  console.log(
    `WASM SIMD128 STRESS PASSED: meshes=${res[0]}, charts=${res[1]}, out_verts=${res[2]}, out_indices=${res[3]}, max_dim=${res[4]} in ${elapsed.toFixed(1)} ms`
  );
}

main();
