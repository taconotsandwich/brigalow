#include <stdint.h>
#include <string.h>
#include "xatlas_c.h"

extern "C" {

__attribute__((export_name("malloc"))) void *wasi_malloc(size_t n);
__attribute__((export_name("free"))) void wasi_free(void *p);

}

#include <stdlib.h>
extern "C" {
void *wasi_malloc(size_t n) { return malloc(n); }
void wasi_free(void *p) { free(p); }

__attribute__((export_name("xa_oracle_run_mesh")))
int xa_oracle_run_mesh(
    const float *positions,
    uint32_t vertex_count,
    const uint32_t *indices,
    uint32_t index_count,
    uint32_t resolution,
    uint32_t padding,
    int block_align,
    int brute_force,
    uint32_t *out_stats_8u32,
    float *out_uvs_cap,
    uint32_t max_out_verts,
    uint32_t *out_indices_cap,
    uint32_t *out_xref_cap
) {
    if (!out_stats_8u32) return -1;
    memset(out_stats_8u32, 0, sizeof(uint32_t) * 8);
    if ((!positions && vertex_count > 0) || (!indices && index_count > 0)) {
        out_stats_8u32[0] = (uint32_t)XATLAS_ADD_MESH_ERROR_ERROR;
        return -1;
    }
    xatlasSetPrint(nullptr, false);
    xatlasAtlas *atlas = xatlasCreate();
    if (!atlas) return -1;

    xatlasMeshDecl decl;
    xatlasMeshDeclInit(&decl);
    decl.vertexPositionData = positions;
    decl.vertexPositionStride = 12;
    decl.vertexCount = vertex_count;
    decl.indexData = indices;
    decl.indexCount = index_count;
    decl.indexFormat = XATLAS_INDEX_FORMAT_UINT32;

    xatlasAddMeshError err = xatlasAddMesh(atlas, &decl, 1);
    out_stats_8u32[0] = (uint32_t)err;
    if (err != XATLAS_ADD_MESH_ERROR_SUCCESS) {
        xatlasDestroy(atlas);
        return 0;
    }

    xatlasChartOptions co;
    xatlasChartOptionsInit(&co);
    xatlasPackOptions po;
    xatlasPackOptionsInit(&po);
    po.resolution = resolution;
    po.padding = padding;
    po.blockAlign = (block_align != 0);
    po.bruteForce = (brute_force != 0);

    xatlasGenerate(atlas, &co, &po);

    uint32_t tpu_bits = 0;
    float tpu = atlas->texelsPerUnit;
    memcpy(&tpu_bits, &tpu, sizeof(uint32_t));
    out_stats_8u32[1] = atlas->width;
    out_stats_8u32[2] = atlas->height;
    out_stats_8u32[3] = atlas->atlasCount;
    out_stats_8u32[4] = atlas->chartCount;
    out_stats_8u32[7] = tpu_bits;

    int rc = 0;
    if (atlas->meshCount > 0 && atlas->meshes) {
        const xatlasMesh *mesh = &atlas->meshes[0];
        out_stats_8u32[5] = mesh->vertexCount;
        out_stats_8u32[6] = mesh->indexCount;
        uint32_t copy_verts = mesh->vertexCount;
        if (copy_verts > max_out_verts) {
            copy_verts = max_out_verts;
            rc = 1;
        }
        if (out_uvs_cap) {
            for (uint32_t v = 0; v < copy_verts; v++) {
                out_uvs_cap[v * 2 + 0] = mesh->vertexArray[v].uv[0];
                out_uvs_cap[v * 2 + 1] = mesh->vertexArray[v].uv[1];
            }
        }
        if (out_xref_cap) {
            for (uint32_t v = 0; v < copy_verts; v++) {
                out_xref_cap[v] = mesh->vertexArray[v].xref;
            }
        }
        if (out_indices_cap && rc == 0) {
            memcpy(out_indices_cap, mesh->indexArray, sizeof(uint32_t) * mesh->indexCount);
        }
    }
    xatlasDestroy(atlas);
    return rc;
}
}
