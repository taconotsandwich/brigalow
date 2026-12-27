#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "xatlas_c.h"

_Static_assert(sizeof(xatlasChartType) == 4, "xatlasChartType size");
_Static_assert(sizeof(xatlasIndexFormat) == 4, "xatlasIndexFormat size");
_Static_assert(sizeof(xatlasAddMeshError) == 4, "xatlasAddMeshError size");
_Static_assert(sizeof(xatlasProgressCategory) == 4, "xatlasProgressCategory size");

_Static_assert(sizeof(xatlasChart) == 24, "xatlasChart size");
_Static_assert(_Alignof(xatlasChart) == 8, "xatlasChart align");
_Static_assert(offsetof(xatlasChart, faceArray) == 0, "Chart.faceArray");
_Static_assert(offsetof(xatlasChart, atlasIndex) == 8, "Chart.atlasIndex");
_Static_assert(offsetof(xatlasChart, faceCount) == 12, "Chart.faceCount");
_Static_assert(offsetof(xatlasChart, type) == 16, "Chart.type");
_Static_assert(offsetof(xatlasChart, material) == 20, "Chart.material");

_Static_assert(sizeof(xatlasVertex) == 20, "xatlasVertex size");
_Static_assert(_Alignof(xatlasVertex) == 4, "xatlasVertex align");
_Static_assert(offsetof(xatlasVertex, atlasIndex) == 0, "Vertex.atlasIndex");
_Static_assert(offsetof(xatlasVertex, chartIndex) == 4, "Vertex.chartIndex");
_Static_assert(offsetof(xatlasVertex, uv) == 8, "Vertex.uv");
_Static_assert(offsetof(xatlasVertex, xref) == 16, "Vertex.xref");

_Static_assert(sizeof(xatlasMesh) == 40, "xatlasMesh size");
_Static_assert(_Alignof(xatlasMesh) == 8, "xatlasMesh align");
_Static_assert(offsetof(xatlasMesh, chartArray) == 0, "Mesh.chartArray");
_Static_assert(offsetof(xatlasMesh, indexArray) == 8, "Mesh.indexArray");
_Static_assert(offsetof(xatlasMesh, vertexArray) == 16, "Mesh.vertexArray");
_Static_assert(offsetof(xatlasMesh, chartCount) == 24, "Mesh.chartCount");
_Static_assert(offsetof(xatlasMesh, indexCount) == 28, "Mesh.indexCount");
_Static_assert(offsetof(xatlasMesh, vertexCount) == 32, "Mesh.vertexCount");

_Static_assert(sizeof(xatlasAtlas) == 48, "xatlasAtlas size");
_Static_assert(_Alignof(xatlasAtlas) == 8, "xatlasAtlas align");
_Static_assert(offsetof(xatlasAtlas, image) == 0, "Atlas.image");
_Static_assert(offsetof(xatlasAtlas, meshes) == 8, "Atlas.meshes");
_Static_assert(offsetof(xatlasAtlas, utilization) == 16, "Atlas.utilization");
_Static_assert(offsetof(xatlasAtlas, width) == 24, "Atlas.width");
_Static_assert(offsetof(xatlasAtlas, height) == 28, "Atlas.height");
_Static_assert(offsetof(xatlasAtlas, atlasCount) == 32, "Atlas.atlasCount");
_Static_assert(offsetof(xatlasAtlas, chartCount) == 36, "Atlas.chartCount");
_Static_assert(offsetof(xatlasAtlas, meshCount) == 40, "Atlas.meshCount");
_Static_assert(offsetof(xatlasAtlas, texelsPerUnit) == 44, "Atlas.texelsPerUnit");

_Static_assert(sizeof(xatlasMeshDecl) == 96, "xatlasMeshDecl size");
_Static_assert(_Alignof(xatlasMeshDecl) == 8, "xatlasMeshDecl align");
_Static_assert(offsetof(xatlasMeshDecl, vertexPositionData) == 0, "MeshDecl.vertexPositionData");
_Static_assert(offsetof(xatlasMeshDecl, vertexNormalData) == 8, "MeshDecl.vertexNormalData");
_Static_assert(offsetof(xatlasMeshDecl, vertexUvData) == 16, "MeshDecl.vertexUvData");
_Static_assert(offsetof(xatlasMeshDecl, indexData) == 24, "MeshDecl.indexData");
_Static_assert(offsetof(xatlasMeshDecl, faceIgnoreData) == 32, "MeshDecl.faceIgnoreData");
_Static_assert(offsetof(xatlasMeshDecl, faceMaterialData) == 40, "MeshDecl.faceMaterialData");
_Static_assert(offsetof(xatlasMeshDecl, faceVertexCount) == 48, "MeshDecl.faceVertexCount");
_Static_assert(offsetof(xatlasMeshDecl, vertexCount) == 56, "MeshDecl.vertexCount");
_Static_assert(offsetof(xatlasMeshDecl, vertexPositionStride) == 60, "MeshDecl.vertexPositionStride");
_Static_assert(offsetof(xatlasMeshDecl, vertexNormalStride) == 64, "MeshDecl.vertexNormalStride");
_Static_assert(offsetof(xatlasMeshDecl, vertexUvStride) == 68, "MeshDecl.vertexUvStride");
_Static_assert(offsetof(xatlasMeshDecl, indexCount) == 72, "MeshDecl.indexCount");
_Static_assert(offsetof(xatlasMeshDecl, indexOffset) == 76, "MeshDecl.indexOffset");
_Static_assert(offsetof(xatlasMeshDecl, faceCount) == 80, "MeshDecl.faceCount");
_Static_assert(offsetof(xatlasMeshDecl, indexFormat) == 84, "MeshDecl.indexFormat");
_Static_assert(offsetof(xatlasMeshDecl, epsilon) == 88, "MeshDecl.epsilon");

_Static_assert(sizeof(xatlasUvMeshDecl) == 48, "xatlasUvMeshDecl size");
_Static_assert(_Alignof(xatlasUvMeshDecl) == 8, "xatlasUvMeshDecl align");
_Static_assert(offsetof(xatlasUvMeshDecl, vertexUvData) == 0, "UvMeshDecl.vertexUvData");
_Static_assert(offsetof(xatlasUvMeshDecl, indexData) == 8, "UvMeshDecl.indexData");
_Static_assert(offsetof(xatlasUvMeshDecl, faceMaterialData) == 16, "UvMeshDecl.faceMaterialData");
_Static_assert(offsetof(xatlasUvMeshDecl, vertexCount) == 24, "UvMeshDecl.vertexCount");
_Static_assert(offsetof(xatlasUvMeshDecl, vertexStride) == 28, "UvMeshDecl.vertexStride");
_Static_assert(offsetof(xatlasUvMeshDecl, indexCount) == 32, "UvMeshDecl.indexCount");
_Static_assert(offsetof(xatlasUvMeshDecl, indexOffset) == 36, "UvMeshDecl.indexOffset");
_Static_assert(offsetof(xatlasUvMeshDecl, indexFormat) == 40, "UvMeshDecl.indexFormat");

_Static_assert(sizeof(xatlasChartOptions) == 48, "xatlasChartOptions size");
_Static_assert(_Alignof(xatlasChartOptions) == 8, "xatlasChartOptions align");
_Static_assert(offsetof(xatlasChartOptions, paramFunc) == 0, "ChartOptions.paramFunc");
_Static_assert(offsetof(xatlasChartOptions, maxChartArea) == 8, "ChartOptions.maxChartArea");
_Static_assert(offsetof(xatlasChartOptions, maxBoundaryLength) == 12, "ChartOptions.maxBoundaryLength");
_Static_assert(offsetof(xatlasChartOptions, normalDeviationWeight) == 16, "ChartOptions.normalDeviationWeight");
_Static_assert(offsetof(xatlasChartOptions, roundnessWeight) == 20, "ChartOptions.roundnessWeight");
_Static_assert(offsetof(xatlasChartOptions, straightnessWeight) == 24, "ChartOptions.straightnessWeight");
_Static_assert(offsetof(xatlasChartOptions, normalSeamWeight) == 28, "ChartOptions.normalSeamWeight");
_Static_assert(offsetof(xatlasChartOptions, textureSeamWeight) == 32, "ChartOptions.textureSeamWeight");
_Static_assert(offsetof(xatlasChartOptions, maxCost) == 36, "ChartOptions.maxCost");
_Static_assert(offsetof(xatlasChartOptions, maxIterations) == 40, "ChartOptions.maxIterations");
_Static_assert(offsetof(xatlasChartOptions, useInputMeshUvs) == 44, "ChartOptions.useInputMeshUvs");
_Static_assert(offsetof(xatlasChartOptions, fixWinding) == 45, "ChartOptions.fixWinding");

_Static_assert(sizeof(xatlasPackOptions) == 24, "xatlasPackOptions size");
_Static_assert(_Alignof(xatlasPackOptions) == 4, "xatlasPackOptions align");
_Static_assert(offsetof(xatlasPackOptions, maxChartSize) == 0, "PackOptions.maxChartSize");
_Static_assert(offsetof(xatlasPackOptions, padding) == 4, "PackOptions.padding");
_Static_assert(offsetof(xatlasPackOptions, texelsPerUnit) == 8, "PackOptions.texelsPerUnit");
_Static_assert(offsetof(xatlasPackOptions, resolution) == 12, "PackOptions.resolution");
_Static_assert(offsetof(xatlasPackOptions, bilinear) == 16, "PackOptions.bilinear");
_Static_assert(offsetof(xatlasPackOptions, blockAlign) == 17, "PackOptions.blockAlign");
_Static_assert(offsetof(xatlasPackOptions, bruteForce) == 18, "PackOptions.bruteForce");
_Static_assert(offsetof(xatlasPackOptions, createImage) == 19, "PackOptions.createImage");
_Static_assert(offsetof(xatlasPackOptions, rotateChartsToAxis) == 20, "PackOptions.rotateChartsToAxis");
_Static_assert(offsetof(xatlasPackOptions, rotateCharts) == 21, "PackOptions.rotateCharts");

static int g_progress_calls = 0;
static bool g_progress_cancel = false;
static int g_param_calls = 0;

static bool test_progress_cb(xatlasProgressCategory category, int progress, void *userData) {
    (void)category;
    (void)progress;
    int *counter = (int *)userData;
    (*counter)++;
    g_progress_calls++;
    return !g_progress_cancel;
}

static void test_param_cb(
    const float *positions,
    float *texcoords,
    uint32_t vertexCount,
    const uint32_t *indices,
    uint32_t indexCount
) {
    (void)positions;
    (void)texcoords;
    (void)vertexCount;
    (void)indices;
    (void)indexCount;
    g_param_calls++;
}

static void verify_mesh_invariants(const xatlasAtlas *atlas, uint32_t meshIdx, uint32_t inVertCount, uint32_t inIndexCount) {
    assert(meshIdx < atlas->meshCount);
    const xatlasMesh *m = &atlas->meshes[meshIdx];
    assert(m->indexCount == inIndexCount);
    for (uint32_t v = 0; v < m->vertexCount; v++) {
        const xatlasVertex *vx = &m->vertexArray[v];
        assert(vx->xref < inVertCount);
        assert(!isnan(vx->uv[0]) && !isnan(vx->uv[1]));
        if (vx->atlasIndex >= 0) {
            assert(vx->uv[0] >= 0.0f && vx->uv[0] <= (float)atlas->width + 1e-3f);
            assert(vx->uv[1] >= 0.0f && vx->uv[1] <= (float)atlas->height + 1e-3f);
        } else {
            assert(vx->chartIndex == -1);
            assert(vx->uv[0] == 0.0f && vx->uv[1] == 0.0f);
        }
    }
    for (uint32_t i = 0; i < m->indexCount; i++) {
        assert(m->indexArray[i] < m->vertexCount);
    }
}

typedef struct {
    float pos[3];
    float pad[3];
} StridedVert;

int main(void) {
    xatlasSetPrint(NULL, false);
    assert(xatlasImageChartIndexMask == 0x1FFFFFFFu);
    assert(xatlasImageHasChartIndexBit == 0x80000000u);
    assert(xatlasImageIsBilinearBit == 0x40000000u);
    assert(xatlasImageIsPaddingBit == 0x20000000u);

    xatlasMeshDecl md;
    xatlasMeshDeclInit(&md);
    assert(md.vertexPositionData == NULL && md.indexFormat == XATLAS_INDEX_FORMAT_UINT16);
    assert(fabsf(md.epsilon - 1.192092896e-07F) < 1e-12F);

    xatlasUvMeshDecl umd;
    xatlasUvMeshDeclInit(&umd);
    assert(umd.vertexUvData == NULL && umd.indexFormat == XATLAS_INDEX_FORMAT_UINT16);

    xatlasChartOptions co;
    xatlasChartOptionsInit(&co);
    assert(co.paramFunc == NULL);
    assert(co.normalDeviationWeight == 2.0f && co.roundnessWeight == 0.01f);
    assert(co.straightnessWeight == 6.0f && co.normalSeamWeight == 4.0f);
    assert(co.textureSeamWeight == 0.5f && co.maxCost == 2.0f && co.maxIterations == 1);
    assert(!co.useInputMeshUvs && !co.fixWinding);

    xatlasPackOptions po;
    xatlasPackOptionsInit(&po);
    assert(po.maxChartSize == 0 && po.padding == 0 && po.texelsPerUnit == 0.0f && po.resolution == 0);
    assert(po.bilinear && !po.blockAlign && !po.bruteForce && !po.createImage);
    assert(po.rotateChartsToAxis && po.rotateCharts);

    /* Test 1: Quad + strided vertex buffer + indexOffset = -10 + UInt16 + faceIgnoreData + re-pack */
    {
        StridedVert verts[4] = {
            { { 0, 0, 0 }, { 1, 2, 3 } },
            { { 1, 0, 0 }, { 4, 5, 6 } },
            { { 1, 1, 0 }, { 7, 8, 9 } },
            { { 0, 1, 0 }, { 10, 11, 12 } }
        };
        uint16_t idx16[6] = { 10, 11, 12, 10, 12, 13 };
        bool ignoreFaces[2] = { false, true };

        xatlasAtlas *a = xatlasCreate();
        int user_counter = 0;
        g_progress_calls = 0;
        g_progress_cancel = false;
        xatlasSetProgressCallback(a, test_progress_cb, &user_counter);

        xatlasMeshDeclInit(&md);
        md.vertexCount = 4;
        md.vertexPositionData = verts;
        md.vertexPositionStride = (uint32_t)sizeof(StridedVert);
        md.indexCount = 6;
        md.indexData = idx16;
        md.indexFormat = XATLAS_INDEX_FORMAT_UINT16;
        md.indexOffset = -10;
        md.faceIgnoreData = ignoreFaces;

        assert(xatlasAddMesh(a, &md, 1) == XATLAS_ADD_MESH_ERROR_SUCCESS);
        xatlasComputeCharts(a, NULL);
        xatlasPackCharts(a, NULL);
        verify_mesh_invariants(a, 0, 4, 6);
        assert(g_progress_calls > 0 && user_counter == g_progress_calls);

        xatlasPackOptionsInit(&po);
        po.resolution = 256;
        po.blockAlign = true;
        po.padding = 2;
        po.createImage = true;
        xatlasPackCharts(a, &po);
        verify_mesh_invariants(a, 0, 4, 6);
        assert(a->image != NULL && a->width > 0 && a->height > 0);
        uint32_t has_chart_px = 0;
        for (uint32_t i = 0; i < a->width * a->height * a->atlasCount; i++) {
            if (a->image[i] & xatlasImageHasChartIndexBit) has_chart_px++;
        }
        assert(has_chart_px > 0);
        xatlasDestroy(a);
    }

    /* Test 2: Cube + indexOffset = +1 -> 6 charts, 24 vertices, 36 indices */
    {
        float cube_pos[9 * 3] = {
            9,9,9,
            0,0,0, 1,0,0, 1,1,0, 0,1,0,
            0,0,1, 1,0,1, 1,1,1, 0,1,1
        };
        uint32_t cube_idx[36] = {
            0,2,1, 0,3,2,  4,5,6, 4,6,7,
            0,1,5, 0,5,4,  2,3,7, 2,7,6,
            0,4,7, 0,7,3,  1,2,6, 1,6,5
        };
        xatlasAtlas *a = xatlasCreate();
        xatlasMeshDeclInit(&md);
        md.vertexCount = 9;
        md.vertexPositionData = cube_pos;
        md.vertexPositionStride = 12;
        md.indexCount = 36;
        md.indexData = cube_idx;
        md.indexFormat = XATLAS_INDEX_FORMAT_UINT32;
        md.indexOffset = 1;
        assert(xatlasAddMesh(a, &md, 1) == XATLAS_ADD_MESH_ERROR_SUCCESS);
        xatlasGenerate(a, NULL, NULL);
        verify_mesh_invariants(a, 0, 9, 36);
        assert(a->chartCount == 6);
        assert(a->meshes[0].vertexCount == 24);
        xatlasDestroy(a);
    }

    /* Test 3: Sphere with custom paramFunc */
    {
        const uint32_t segU = 16, segV = 8;
        float pos[(16 + 1) * (8 + 1) * 3];
        uint32_t idx[16 * 8 * 6];
        uint32_t vc = 0, ic = 0;
        for (uint32_t v = 0; v <= segV; v++) {
            float phi = 3.14159265359f * (float)v / (float)segV;
            for (uint32_t u = 0; u <= segU; u++) {
                float theta = 2.0f * 3.14159265359f * (float)u / (float)segU;
                pos[vc * 3 + 0] = sinf(phi) * cosf(theta);
                pos[vc * 3 + 1] = cosf(phi);
                pos[vc * 3 + 2] = sinf(phi) * sinf(theta);
                vc++;
            }
        }
        uint32_t stride = segU + 1;
        for (uint32_t v = 0; v < segV; v++) {
            for (uint32_t u = 0; u < segU; u++) {
                uint32_t i0 = v * stride + u;
                uint32_t i1 = i0 + 1;
                uint32_t i2 = i0 + stride;
                uint32_t i3 = i2 + 1;
                if (v > 0) { idx[ic++] = i0; idx[ic++] = i1; idx[ic++] = i2; }
                if (v < segV - 1) { idx[ic++] = i1; idx[ic++] = i3; idx[ic++] = i2; }
            }
        }
        xatlasAtlas *a = xatlasCreate();
        xatlasMeshDeclInit(&md);
        md.vertexCount = vc;
        md.vertexPositionData = pos;
        md.vertexPositionStride = 12;
        md.indexCount = ic;
        md.indexData = idx;
        md.indexFormat = XATLAS_INDEX_FORMAT_UINT32;
        assert(xatlasAddMesh(a, &md, 1) == XATLAS_ADD_MESH_ERROR_SUCCESS);
        xatlasChartOptionsInit(&co);
        co.paramFunc = test_param_cb;
        g_param_calls = 0;
        xatlasGenerate(a, &co, NULL);
        verify_mesh_invariants(a, 0, vc, ic);
        assert(g_param_calls > 0);
        xatlasDestroy(a);
    }

    /* Test 4: Progress cancellation */
    {
        float pos[] = { 0,0,0, 1,0,0, 1,1,0, 0,1,0 };
        uint32_t idx[] = { 0,1,2, 0,2,3 };
        xatlasAtlas *a = xatlasCreate();
        int user_counter = 0;
        g_progress_calls = 0;
        g_progress_cancel = true;
        xatlasSetProgressCallback(a, test_progress_cb, &user_counter);
        xatlasMeshDeclInit(&md);
        md.vertexCount = 4; md.vertexPositionData = pos; md.vertexPositionStride = 12;
        md.indexCount = 6; md.indexData = idx; md.indexFormat = XATLAS_INDEX_FORMAT_UINT32;
        assert(xatlasAddMesh(a, &md, 1) == XATLAS_ADD_MESH_ERROR_SUCCESS);
        xatlasGenerate(a, NULL, NULL);
        assert(g_progress_calls > 0);
        assert(a->meshCount == 0);
        xatlasDestroy(a);
        g_progress_cancel = false;
    }

    /* Test 5: xatlasAddUvMesh */
    {
        float uvs[] = {
            0,0, 1,0, 1,1, 0,1,
            2,0, 3,0, 3,1, 2,1
        };
        uint32_t idx[] = { 0,1,2, 0,2,3,  4,5,6, 4,6,7 };
        uint32_t mats[] = { 0,0, 1,1 };
        xatlasAtlas *a = xatlasCreate();
        xatlasUvMeshDeclInit(&umd);
        umd.vertexCount = 8; umd.vertexUvData = uvs; umd.vertexStride = 8;
        umd.indexCount = 12; umd.indexData = idx; umd.indexFormat = XATLAS_INDEX_FORMAT_UINT32;
        umd.faceMaterialData = mats;
        assert(xatlasAddUvMesh(a, &umd) == XATLAS_ADD_MESH_ERROR_SUCCESS);
        xatlasComputeCharts(a, NULL);
        xatlasPackOptionsInit(&po);
        po.createImage = true; po.blockAlign = true; po.padding = 2; po.resolution = 64;
        xatlasPackCharts(a, &po);
        verify_mesh_invariants(a, 0, 8, 12);
        assert(a->chartCount == 2 && a->image != NULL);
        xatlasDestroy(a);
    }

    /* Test 6: Error codes */
    {
        float pos[] = { 0,0,0, 1,0,0, 0,1,0 };
        uint32_t idx_oor[] = { 0, 1, 99 };
        uint32_t idx_bad[] = { 0, 1 };
        uint8_t bad_fvc[] = { 2 };

        xatlasAtlas *a1 = xatlasCreate();
        xatlasMeshDeclInit(&md);
        md.vertexCount = 3; md.vertexPositionData = pos; md.vertexPositionStride = 12;
        md.indexCount = 3; md.indexData = idx_oor; md.indexFormat = XATLAS_INDEX_FORMAT_UINT32;
        assert(xatlasAddMesh(a1, &md, 1) == XATLAS_ADD_MESH_ERROR_INDEXOUTOFRANGE);
        xatlasDestroy(a1);

        xatlasAtlas *a2 = xatlasCreate();
        xatlasMeshDeclInit(&md);
        md.vertexCount = 3; md.vertexPositionData = pos; md.vertexPositionStride = 12;
        md.indexCount = 2; md.indexData = idx_bad; md.indexFormat = XATLAS_INDEX_FORMAT_UINT32;
        assert(xatlasAddMesh(a2, &md, 1) == XATLAS_ADD_MESH_ERROR_INVALIDINDEXCOUNT);
        xatlasDestroy(a2);

        xatlasAtlas *a3 = xatlasCreate();
        xatlasMeshDeclInit(&md);
        md.vertexCount = 3; md.vertexPositionData = pos; md.vertexPositionStride = 12;
        md.indexCount = 2; md.indexData = idx_bad; md.indexFormat = XATLAS_INDEX_FORMAT_UINT32;
        md.faceCount = 1; md.faceVertexCount = bad_fvc;
        assert(xatlasAddMesh(a3, &md, 1) == XATLAS_ADD_MESH_ERROR_INVALIDFACEVERTEXCOUNT);
        xatlasDestroy(a3);
    }

    printf("ALL PURE C11 ABI & PIPELINE TESTS PASSED!\n");
    return 0;
}
