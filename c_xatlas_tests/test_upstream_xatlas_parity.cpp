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
    return { "Sphere", pos, idx, true };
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
    return { "Cylinder", pos, idx, true };
}

static MeshCase make_hilly_grid(uint32_t nx, uint32_t nz) {
    std::vector<float> pos;
    std::vector<uint32_t> idx;
    for (uint32_t z = 0; z <= nz; z++) {
        for (uint32_t x = 0; x <= nx; x++) {
            float fx = ((float)x / (float)nx) * 6.0f - 3.0f;
            float fz = ((float)z / (float)nz) * 6.0f - 3.0f;
            float fy = 0.85f * sinf(fx * 1.1f) * cosf(fz * 0.9f)
                     + 0.45f * cosf(fx * 0.7f + fz * 1.2f)
                     + 0.25f * sinf(fx * 2.0f - fz * 1.5f);
            pos.push_back(fx);
            pos.push_back(fy);
            pos.push_back(fz);
        }
    }
    uint32_t stride = nx + 1;
    for (uint32_t z = 0; z < nz; z++) {
        for (uint32_t x = 0; x < nx; x++) {
            uint32_t i0 = z * stride + x;
            uint32_t i1 = i0 + 1;
            uint32_t i2 = i0 + stride;
            uint32_t i3 = i2 + 1;
            idx.push_back(i0); idx.push_back(i2); idx.push_back(i1);
            idx.push_back(i1); idx.push_back(i2); idx.push_back(i3);
        }
    }
    return { "Hilly", pos, idx, true };
}

static MeshCase make_torus(uint32_t segU, uint32_t segV, float R, float r) {
    std::vector<float> pos;
    std::vector<uint32_t> idx;
    for (uint32_t v = 0; v < segV; v++) {
        float phi = 2.0f * 3.14159265359f * (float)v / (float)segV;
        float cp = cosf(phi), sp = sinf(phi);
        for (uint32_t u = 0; u < segU; u++) {
            float theta = 2.0f * 3.14159265359f * (float)u / (float)segU;
            float ct = cosf(theta), st = sinf(theta);
            float rad = R + r * cp;
            pos.push_back(rad * ct);
            pos.push_back(r * sp);
            pos.push_back(rad * st);
        }
    }
    for (uint32_t v = 0; v < segV; v++) {
        uint32_t vn = (v + 1) % segV;
        for (uint32_t u = 0; u < segU; u++) {
            uint32_t un = (u + 1) % segU;
            uint32_t i0 = v * segU + u;
            uint32_t i1 = v * segU + un;
            uint32_t i2 = vn * segU + u;
            uint32_t i3 = vn * segU + un;
            idx.push_back(i0); idx.push_back(i1); idx.push_back(i2);
            idx.push_back(i1); idx.push_back(i3); idx.push_back(i2);
        }
    }
    return { "Torus", pos, idx, true };
}

struct StretchStats {
    double l2_stretch;
    double mean_aniso;
    double max_aniso;
    uint32_t deg_tris;
};

static StretchStats compute_stretch_stats(
    const std::vector<float> &pos,
    const std::vector<uint32_t> &in_idx,
    uint32_t tri_count,
    const float *uv_ptr,
    uint32_t uv_stride_floats,
    const uint32_t *out_idx
) {
    double sum_a3 = 0.0;
    double sum_a2 = 0.0;
    double sum_l2_num = 0.0;
    double sum_aniso_a3 = 0.0;
    double max_aniso = 1.0;
    uint32_t deg = 0;

    for (uint32_t t = 0; t < tri_count; t++) {
        uint32_t iv0 = in_idx[t * 3 + 0];
        uint32_t iv1 = in_idx[t * 3 + 1];
        uint32_t iv2 = in_idx[t * 3 + 2];
        double p0[3] = { pos[iv0*3+0], pos[iv0*3+1], pos[iv0*3+2] };
        double p1[3] = { pos[iv1*3+0], pos[iv1*3+1], pos[iv1*3+2] };
        double p2[3] = { pos[iv2*3+0], pos[iv2*3+1], pos[iv2*3+2] };
        double e1[3] = { p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2] };
        double e2[3] = { p2[0]-p0[0], p2[1]-p0[1], p2[2]-p0[2] };
        double cx = e1[1]*e2[2] - e1[2]*e2[1];
        double cy = e1[2]*e2[0] - e1[0]*e2[2];
        double cz = e1[0]*e2[1] - e1[1]*e2[0];
        double a3 = 0.5 * sqrt(cx*cx + cy*cy + cz*cz);
        if (a3 <= 1e-12) continue;

        uint32_t ov0 = out_idx[t * 3 + 0];
        uint32_t ov1 = out_idx[t * 3 + 1];
        uint32_t ov2 = out_idx[t * 3 + 2];
        double u0 = uv_ptr[ov0 * uv_stride_floats + 0], v0 = uv_ptr[ov0 * uv_stride_floats + 1];
        double u1 = uv_ptr[ov1 * uv_stride_floats + 0], v1 = uv_ptr[ov1 * uv_stride_floats + 1];
        double u2 = uv_ptr[ov2 * uv_stride_floats + 0], v2 = uv_ptr[ov2 * uv_stride_floats + 1];

        double du1 = u1 - u0, dv1 = v1 - v0;
        double du2 = u2 - u0, dv2 = v2 - v0;
        double twice_a2 = du1 * dv2 - du2 * dv1;
        double abs_a2 = 0.5 * fabs(twice_a2);
        sum_a3 += a3;
        sum_a2 += abs_a2;
        if (abs_a2 <= 1e-12) {
            deg++;
            continue;
        }
        double inv = 1.0 / twice_a2;
        double ss[3], st[3];
        for (int k = 0; k < 3; k++) {
            ss[k] = (e1[k] * dv2 - e2[k] * dv1) * inv;
            st[k] = (e2[k] * du1 - e1[k] * du2) * inv;
        }
        double a = ss[0]*ss[0] + ss[1]*ss[1] + ss[2]*ss[2];
        double b = ss[0]*st[0] + ss[1]*st[1] + ss[2]*st[2];
        double c = st[0]*st[0] + st[1]*st[1] + st[2]*st[2];
        double disc = sqrt(fmax(0.0, (a - c)*(a - c) + 4.0*b*b));
        double gmax = sqrt(fmax(1e-24, 0.5 * ((a + c) + disc)));
        double gmin = sqrt(fmax(1e-24, 0.5 * ((a + c) - disc)));
        double aniso = gmax / gmin;
        sum_l2_num += a3 * 0.5 * (a + c);
        sum_aniso_a3 += a3 * aniso;
        if (aniso > max_aniso) max_aniso = aniso;
    }

    double l2 = (sum_a3 > 0.0) ? sqrt(sum_l2_num / sum_a3) * sqrt(sum_a2 / sum_a3) : 1.0;
    double mean_aniso = (sum_a3 > 0.0) ? (sum_aniso_a3 / sum_a3) : 1.0;
    return { l2, mean_aniso, max_aniso, deg };
}

int main() {
    xatlas::SetPrint(nullptr, false);
    std::vector<MeshCase> cases = {
        make_quad(),
        make_cube(),
        make_l_bracket(),
        make_cylinder(16),
        make_sphere(16, 10),
        make_hilly_grid(10, 10),
        make_torus(16, 12, 1.5f, 0.5f),
    };

    uint32_t checks = 0;
    uint32_t failures = 0;
    for (const auto &mc : cases) {
        for (uint32_t res : { 0u, 256u }) {
            for (int block_align : { 0, 1 }) {
                uint32_t vc = (uint32_t)(mc.pos.size() / 3);
                uint32_t ic = (uint32_t)mc.idx.size();
                uint32_t tc = ic / 3;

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
                uint32_t cap_verts = ic + vc * 4;
                std::vector<float> uvs(cap_verts * 2, 0.0f);
                std::vector<uint32_t> out_idx(ic, 0);
                std::vector<uint32_t> out_xref(cap_verts, 0);
                int rc = bg_run_mesh(
                    mc.pos.data(), vc, mc.idx.data(), ic,
                    res, 1, block_align, 0,
                    stats, uvs.data(), cap_verts, out_idx.data(), out_xref.data()
                );
                assert(rc == 0);
                assert(stats[0] == (uint32_t)xa_err);

                const xatlas::Mesh &xm = xa->meshes[0];
                assert(stats[6] == xm.indexCount && stats[6] == ic);
                assert(stats[1] > 0 && stats[2] > 0 && xa->width > 0 && xa->height > 0);
                assert(stats[3] >= 1 && xa->atlasCount >= 1);
                if (block_align) {
                    assert(((stats[1] + 2 * po.padding) % 4) == 0 && ((stats[2] + 2 * po.padding) % 4) == 0);
                    assert(((xa->width + 2 * po.padding) % 4) == 0 && ((xa->height + 2 * po.padding) % 4) == 0);
                }

                // Verify every output triangle maps back through `xref` to the exact input triangle!
                for (uint32_t t = 0; t < tc; t++) {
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

                // Extract flat xatlas UVs for direct UV position & stretch comparison
                std::vector<float> xa_uvs(xm.vertexCount * 2, 0.0f);
                for (uint32_t v = 0; v < xm.vertexCount; v++) {
                    xa_uvs[v * 2 + 0] = xm.vertexArray[v].uv[0];
                    xa_uvs[v * 2 + 1] = xm.vertexArray[v].uv[1];
                }

                double max_uv_diff = 0.0;
                double max_norm_uv_diff = 0.0;
                for (uint32_t t = 0; t < tc; t++) {
                    for (uint32_t k = 0; k < 3; k++) {
                        uint32_t xa_v = xm.indexArray[t * 3 + k];
                        uint32_t bg_v = out_idx[t * 3 + k];
                        double xu = xa_uvs[xa_v * 2 + 0], xv = xa_uvs[xa_v * 2 + 1];
                        double bu = uvs[bg_v * 2 + 0], bv = uvs[bg_v * 2 + 1];
                        double d = hypot(xu - bu, xv - bv);
                        if (d > max_uv_diff) max_uv_diff = d;
                        double nd = hypot(xu / (double)xa->width - bu / (double)stats[1],
                                          xv / (double)xa->height - bv / (double)stats[2]);
                        if (nd > max_norm_uv_diff) max_norm_uv_diff = nd;
                    }
                }

                StretchStats xa_st = compute_stretch_stats(mc.pos, mc.idx, tc, xa_uvs.data(), 2, xm.indexArray);
                StretchStats bg_st = compute_stretch_stats(mc.pos, mc.idx, tc, uvs.data(), 2, out_idx.data());

                bool charts_ok = (stats[4] == xa->chartCount);
                bool verts_ok = (stats[5] == xm.vertexCount);
                bool dims_ok = (stats[1] == xa->width && stats[2] == xa->height && stats[3] == xa->atlasCount);
                bool uv_ok = (max_uv_diff <= 1e-2 && max_norm_uv_diff <= 1e-4);
                bool stretch_ok = (fabs(xa_st.l2_stretch - bg_st.l2_stretch) <= 1e-3)
                               && (fabs(xa_st.mean_aniso - bg_st.mean_aniso) <= 1e-3)
                               && (fabs(xa_st.max_aniso - bg_st.max_aniso) <= 1e-2)
                               && (bg_st.deg_tris == xa_st.deg_tris);

                if (!charts_ok || !verts_ok || !dims_ok || !uv_ok || !stretch_ok) {
                    failures++;
                    if (res == 0 && block_align == 0) {
                        fprintf(stderr,
                            "MISMATCH %-8s (res=%u ba=%d): charts xa=%u bg=%u | verts xa=%u bg=%u | dims xa=%ux%u bg=%ux%u | max_uv_diff=%.3f (norm=%.4f) | L2 xa=%.4f bg=%.4f | aniso mean xa=%.4f bg=%.4f max xa=%.4f bg=%.4f | deg xa=%u bg=%u\n",
                            mc.name, res, block_align,
                            xa->chartCount, stats[4],
                            xm.vertexCount, stats[5],
                            xa->width, xa->height, stats[1], stats[2],
                            max_uv_diff, max_norm_uv_diff,
                            xa_st.l2_stretch, bg_st.l2_stretch,
                            xa_st.mean_aniso, bg_st.mean_aniso,
                            xa_st.max_aniso, bg_st.max_aniso,
                            xa_st.deg_tris, bg_st.deg_tris
                        );
                    }
                } else {
                    checks++;
                }
                xatlas::Destroy(xa);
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

    if (failures > 0) {
        fprintf(stderr, "TOTAL XATLAS PARITY FAILURES: %u (passed: %u)\n", failures, checks);
        return 1;
    }

    printf("UPSTREAM XATLAS C++ <-> RUST BRIGALOW DIFFERENTIAL PARITY PASSED (%u checks)!\n", checks);
    return 0;
}
