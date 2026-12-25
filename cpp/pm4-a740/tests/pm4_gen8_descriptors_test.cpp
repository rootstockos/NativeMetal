// SPDX-License-Identifier: BSD-2-Clause-Patent
// gen8 (Adreno 810) only, build with -DNM_PM4_CHIP=A8XX: every descriptor packer must write gen8's layout, not A7XX's. The words are read back
// with gen8's masks. In gen8 word 0 is the address, so a descriptor left in the A7XX layout points anywhere and has format 0.
#include "pm4_a740/descriptors_a740.h"
#include "pm4_a740/mesa_a740_regs.hpp"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

static_assert(NM_PM4_CHIP >= A8XX, "build with -DNM_PM4_CHIP=A8XX");

#define GET(w, field) ((d[w] & A8XX_TEX_MEMOBJ_##w##_##field##__MASK) >> A8XX_TEX_MEMOBJ_##w##_##field##__SHIFT)
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s: %s (words %08x %08x %08x %08x %08x)\n", what, #c, d[0], d[1], d[2], d[3], d[4]); bad = true; } } while (0)

static bool bad = false;

static uint64_t address(const uint32_t *d) { return (uint64_t(GET(1, BASE_HI)) << 32u) | d[0]; }

int main() {
    {
        const char *what = "null texture";
        uint32_t d[16];
        for (uint32_t &w : d) w = 0xffffffffu;
        CHECK(nm_a740_pack_null_texture_descriptor(d) == NM_EMIT_OK);
        CHECK(address(d) == 0u);
        CHECK(GET(1, TYPE) == A6XX_TEX_BUFFER);
        CHECK(GET(2, WIDTH) == 0u && GET(2, HEIGHT) == 0u && GET(2, SAMPLES) == MSAA_ONE);
        CHECK(GET(3, FMT) == FMT6_8_8_8_8_UNORM);
        CHECK(GET(3, SWIZ_X) == A8XX_SWIZ_ZERO && GET(3, SWIZ_Y) == A8XX_SWIZ_ZERO);
        CHECK(GET(3, SWIZ_Z) == A8XX_SWIZ_ZERO && GET(3, SWIZ_W) == A8XX_SWIZ_ZERO);
        for (int i = 4; i < 16; ++i) CHECK(d[i] == 0u);
    }
    for (const uint64_t va : {UINT64_C(0x123456780), UINT64_C(0x1234567ad)}) {   // gen8 takes any first byte, without a texel offset
        const char *what = "byte buffer";
        uint32_t d[16];
        const uint64_t bytes = (UINT64_C(5) << 15u) + 77u;
        CHECK(nm_a740_pack_buffer_u8_descriptor(va, bytes, d) == NM_EMIT_OK);
        CHECK(address(d) == va);
        CHECK(GET(1, TYPE) == A6XX_TEX_BUFFER && GET(1, STRUCTSIZETEXELS) == 1u);
        CHECK(GET(2, WIDTH) == 77u && GET(2, HEIGHT) == 5u && GET(2, SAMPLES) == MSAA_ONE);
        CHECK(GET(3, FMT) == FMT6_8_UINT && GET(3, SWIZ_X) == A8XX_SWIZ_X);
    }
    {
        const char *what = "buffer";
        uint32_t d[16];
        CHECK(nm_a740_pack_buffer_descriptor(UINT64_C(0x123456782), 4096u, d) == NM_EMIT_OK);
        CHECK(address(d) == UINT64_C(0x123456782));
        CHECK(GET(1, TYPE) == A6XX_TEX_BUFFER && GET(2, WIDTH) == 2048u && GET(3, FMT) == FMT6_16_UINT);
    }
    {
        const char *what = "texture";
        uint32_t d[16];
        NmA740TextureDescParams p{};
        p.gpu_va = UINT64_C(0x123456000);
        p.width = 64u; p.height = 32u; p.depth_or_layers = 1u; p.stride_bytes = 256u; p.mip_levels = 1u; p.sample_count = 1u;
        p.pixel_format = NM_FMT_RGBA8_UNORM; p.layout = NM_LAYOUT_LINEAR; p.tex_type = NM_A740_TEX_2D;
        CHECK(nm_a740_pack_texture_descriptor(&p, d) == NM_EMIT_OK);
        CHECK(address(d) == p.gpu_va);
        CHECK(GET(1, TYPE) == A6XX_TEX_2D && GET(2, WIDTH) == 64u && GET(2, HEIGHT) == 32u && GET(3, FMT) == FMT6_8_8_8_8_UNORM);
    }
    if (!bad) std::printf("PASS: null texture, byte buffer, buffer and texture descriptors are in gen8's layout\n");
    // Smaller levels in rows, for every width: halved in bytes or in whole texels, from the first level or from a later one, the pitch is the same. Blocks: rounded up.
    // And no longer than that takes: every shorter first row fails.
    const auto up = [](uint32_t v) { return ((v ? v : 1u) + 63u) & ~63u; };
    const struct { uint16_t format; uint32_t bytes, block; } formats[] = {
        {NM_FMT_R8_UNORM, 1u, 1u}, {NM_FMT_RG8_UNORM, 2u, 1u}, {NM_FMT_RGBA8_UNORM, 4u, 1u}, {NM_FMT_RGBA16_FLOAT, 8u, 1u}, {NM_FMT_RGBA32_FLOAT, 16u, 1u},
        {NM_FMT_BC1_RGBA, 8u, 4u}, {NM_FMT_BC7_RGBA_UNORM, 16u, 4u}};
    uint32_t wrong = 0u, longer[2] = {0u, 0u};
    for (const auto &f : formats) for (uint32_t w = 1u; w <= 16384u; ++w) {
        uint32_t levels = 1u;
        while (w >> levels) ++levels;
        const auto fits = [&](uint32_t pitch) {
            for (uint32_t from = 0u; from < levels; ++from) for (uint32_t l = from + 1u; l < levels; ++l) {
                const uint32_t start = up(pitch >> from), laid = up(pitch >> l);
                if (up(start >> (l - from)) != laid || up(((start / f.bytes + (f.block > 1u ? (1u << (l - from)) - 1u : 0u)) >> (l - from)) * f.bytes) != laid) return false;
            }
            return true;
        };
        const uint32_t shortest = up((w + f.block - 1u) / f.block * f.bytes), got = nm_a740_linear_mip_pitch0(w, f.format, levels), pitch = got ? got : shortest;
        bool ok = pitch % 64u == 0u && pitch >= shortest && pitch - shortest <= shortest / 4u + 63u && got != shortest && fits(pitch);
        for (uint32_t p = shortest; ok && p < pitch; p += 64u) ok = !fits(p);
        NmA740LinearMipLayout layout{};
        ok = ok && nm_a740_compute_linear_mip_layout_ex(w, 9u, f.format, levels, 2u, got, &layout) == NM_EMIT_OK && layout.level_pitch[0] == pitch;
        ok = ok && nm_a740_linear_mip_pitch0(w, f.format, 1u) == 0u;
        if (!ok && wrong++ < 5u) std::printf("FAIL rows of %u pixels, %u bytes for %u: %u, the shortest are %u\n", w, f.bytes, f.block, got, shortest);
        longer[f.block > 1u] += got != 0u;
    }
    std::printf("%s: smaller levels in rows, 7 formats, 16384 widths: %u wrong, %u longer than the shortest, of blocks %u\n", wrong ? "FAIL" : "PASS", wrong, longer[0], longer[1]);
    bad = bad || wrong;
    return bad;
}
