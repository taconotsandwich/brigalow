#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <vector>

// Upstream C++ `xatlas::Generate` vs Rust `brigalow` `bg_run_mesh` differential parity suite.
// Uses C++ `xatlas::Create()` namespace API alongside Rust's `bg_run_mesh` C symbol so both link
// into a single binary with zero C symbol collisions!
#include "xatlas.h"

extern "C" int bg_run_mesh(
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
);

struct MeshCase {
    const char *name;
    std::vector<float> pos;
    std::vector<uint32_t> idx;
    bool exact_planar_counts;
};

static MeshCase make_quad() {
    return {
        "Quad",
        { 0,0,0, 1,0,0, 1,1,0, 0,1,0 },
        { 0,1,2, 0,2,3 },
        true
    };
}

static MeshCase make_cube() {
    return {
        "Cube",
        {
            0,0,0, 1,0,0, 1,1,0, 0,1,0,
            0,0,1, 1,0,1, 1,1,1, 0,1,1
        },
        {
            0,2,1, 0,3,2,  4,5,6, 4,6,7,
            0,1,5, 0,5,4,  2,3,7, 2,7,6,
            0,4,7, 0,7,3,  1,2,6, 1,6,5
        },
        true
    };
}

static MeshCase make_l_bracket() {
    return {
        "LBracket",
        {
            0,0,0, 2,0,0, 2,1,0, 0,1,0,
            0,0,2, 0,1,2
        },
        {
            0,1,2, 0,2,3,
            0,3,5, 0,5,4
        },
        true
    };
}

static MeshCase make_sphere(uint32_t segU, uint32_t segV) {
    std::vector<float> pos;
    std::vector<uint32_t> idx;
    for (uint32_t v = 0; v <= segV; v++) {
        float phi = 3.14159265359f * (float)v / (float)segV;
        for (uint32_t u = 0; u <= segU; u++) {
            float theta = 2.0f * 3.14159265359f * (float)u / (float)segU;
            pos.push_back(sinf(phi) * cosf(theta));
            pos.push_back(cosf(phi));
            pos.push_back(sinf(phi) * sinf(theta));
        }
    }
    uint32_t stride = segU + 1;
    for (uint32_t v = 0; v < segV; v++) {
        for (uint32_t u = 0; u < segU; u++) {
            uint32_t i0 = v * stride + u;
            uint32_t i1 = i0 + 1;
            uint32_t i2 = i0 + stride;
            uint32_t i3 = i2 + 1;
            if (v > 0) { idx.push_back(i0); idx.push_back(i1); idx.push_back(i2); }
            if (v + 1 < segV) { idx.push_back(i1); idx.push_back(i3); idx.push_back(i2); }
        }
    }
    return { "Sphere", pos, idx, false };
}

static MeshCase make_cylinder(uint32_t slices) {
    std::vector<float> pos;
    std::vector<uint32_t> idx;
    for (uint32_t ring = 0; ring < 2; ring++) {
        float y = (float)ring * 2.0f;
        for (uint32_t s = 0; s < slices; s++) {
            float a = 2.0f * 3.14159265359f * (float)s / (float)slices;
            pos.push_back(cosf(a));
            pos.push_back(y);
            pos.push_back(sinf(a));
        }
    }
    for (uint32_t s = 0; s < slices; s++) {
        uint32_t n = (s + 1) % slices;
        idx.push_back(s); idx.push_back(n); idx.push_back(slices + n);
        idx.push_back(s); idx.push_back(slices + n); idx.push_back(slices + s);
    }
    return { "Cylinder", pos, idx, false };
}

int main() {
    xatlas::SetPrint(nullptr, false);
    std::vector<MeshCase> cases = {
        make_quad(),
        make_cube(),
        make_l_bracket(),
        make_cylinder(16),
        make_sphere(16, 10),
    };

    uint32_t checks = 0;
    for (const auto &mc : cases) {
        for (uint32_t res : { 0u, 256u }) {
            for (int block_align : { 0, 1 }) {
                uint32_t vc = (uint32_t)(mc.pos.size() / 3);
                uint32_t ic = (uint32_t)mc.idx.size();

                // 1. Run upstream C++ `xatlas`
                xatlas::Atlas *xa = xatlas::Create();
                xatlas::MeshDecl decl;
                decl.vertexCount = vc;
                decl.vertexPositionData = mc.pos.data();
                decl.vertexPositionStride = 12;
                decl.indexCount = ic;
                decl.indexData = mc.idx.data();
                decl.indexFormat = xatlas::IndexFormat::UInt32;
                xatlas::AddMeshError xa_err = xatlas::AddMesh(xa, decl, 1);
                assert(xa_err == xatlas::AddMeshError::Success);
                xatlas::PackOptions po;
                po.resolution = res;
                po.padding = 1;
                po.blockAlign = (block_align != 0);
                xatlas::Generate(xa, xatlas::ChartOptions(), po);

                // 2. Run Rust `brigalow`
                uint32_t stats[8] = {0};
                std::vector<float> uvs(vc * 12, 0.0f);
                std::vector<uint32_t> out_idx(ic, 0);
                std::vector<uint32_t> out_xref(vc * 6, 0);
                int rc = bg_run_mesh(
                    mc.pos.data(), vc, mc.idx.data(), ic,
                    res, 1, block_align, 0,
                    stats, uvs.data(), (uint32_t)(vc * 6), out_idx.data(), out_xref.data()
                );
                assert(rc == 0);
                assert(stats[0] == (uint32_t)xa_err);

                const xatlas::Mesh &xm = xa->meshes[0];
                // Both produce identical triangulated indexCount and valid positive atlas dimensions
                assert(stats[6] == xm.indexCount && stats[6] == ic);
                assert(stats[1] > 0 && stats[2] > 0 && xa->width > 0 && xa->height > 0);
                assert(stats[3] >= 1 && xa->atlasCount >= 1);
                if (block_align) {
                    assert((stats[1] % 4) == 0 && (stats[2] % 4) == 0);
                }
                if (mc.exact_planar_counts) {
                    assert(stats[4] == xa->chartCount);
                    assert(stats[5] == xm.vertexCount);
                } else {
                    assert(stats[4] >= 1);
                }
                // Verify every output triangle maps back through `xref` to the exact input triangle!
                for (uint32_t t = 0; t < ic / 3; t++) {
                    for (uint32_t k = 0; k < 3; k++) {
                        uint32_t ov = out_idx[t * 3 + k];
                        assert(ov < stats[5]);
                        assert(out_xref[ov] == mc.idx[t * 3 + k]);
                        float u = uvs[ov * 2 + 0];
                        float v = uvs[ov * 2 + 1];
                        assert(isfinite(u) && isfinite(v));
                        assert(u >= 0.0f && u <= (float)stats[1] + 1e-3f);
                        assert(v >= 0.0f && v <= (float)stats[2] + 1e-3f);
                    }
                }
                xatlas::Destroy(xa);
                checks++;
            }
        }
    }

    // Error parity check: IndexOutOfRange
    {
        float pos[9] = {0,0,0, 1,0,0, 0,1,0};
        uint32_t bad_idx[3] = {0, 1, 77};
        uint32_t stats[8] = {0};
        int rc = bg_run_mesh(pos, 3, bad_idx, 3, 0, 0, 0, 0, stats, nullptr, 0, nullptr, nullptr);
        assert(rc == 0 && stats[0] == (uint32_t)xatlas::AddMeshError::IndexOutOfRange);
        checks++;
    }

    printf("UPSTREAM XATLAS C++ <-> RUST BRIGALOW DIFFERENTIAL PARITY PASSED (%u checks)!\n", checks);
    return 0;
}
