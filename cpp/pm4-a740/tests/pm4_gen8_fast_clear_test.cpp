// SPDX-License-Identifier: BSD-2-Clause-Patent
// gen8 (Adreno 810) only, build with -DNM_PM4_CHIP=A8XX: how a direct pass clears its targets. The test plays the commands: every
// CP_BLIT and every clear of the resolve engine is laid on a map of the picture. Whatever NATIVE_METAL_A810_FAST_CLEAR says, each pixel of
// the pass gets the clear color once, no pixel outside does, the two ways of clearing agree on the color, and caches and waits are in order.

#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "native_metal/command_batch.h"
#include "native_metal/fence_contract.h"
#include "pm4_a740/ib_writer.hpp"
#include "pm4_a740/pm4_a740_cabi.h"
#include "pm4_a740/ubwc_a740.h"

static_assert(nm::pm4::IbWriter::kGen8, "build with -DNM_PM4_CHIP=A8XX");

namespace {

NmResourceDescriptor make_res(uint64_t id, uint16_t kind, uint64_t va, uint64_t size,
                              uint64_t as_gen, uint16_t fmt = NM_FMT_NONE,
                              uint32_t w = 0, uint32_t h = 0, uint32_t stride = 0,
                              uint16_t layout = NM_LAYOUT_LINEAR) {
    NmResourceDescriptor d{};
    d.token.id = id;
    d.token.generation = 1;
    d.token.kind = kind;
    d.gpu_addr.va = va;
    d.gpu_addr.address_space_generation = as_gen;
    d.gpu_addr.size_bytes = size;
    d.gpu_addr.align_bytes = 4096;
    d.visibility.coherency_mode = NM_COHERENCY_OWNED_COHERENT;
    d.visibility.cpu_access_mask = 3;
    d.visibility.gpu_access_mask = 3;
    d.layout = layout;
    d.pixel_format = fmt;
    d.width = w;
    d.height = h;
    d.stride_bytes = stride;
    return d;
}

std::vector<uint8_t> build_batch(uint64_t as_gen,
                                 const std::vector<NmCommandRecord> &cmds,
                                 const std::vector<NmResourceDescriptor> &ress,
                                 const std::vector<NmRelocEntry> &rels,
                                 const std::vector<NmFenceDependency> &fences,
                                 const std::vector<uint8_t> &payload) {
    NmCommandBatchHeader hdr{};
    hdr.magic = NM_COMMAND_BATCH_MAGIC;
    hdr.abi_major = NM_COMMAND_BATCH_ABI_MAJOR;
    hdr.abi_minor = NM_COMMAND_BATCH_ABI_MINOR;
    hdr.header_bytes = sizeof(NmCommandBatchHeader);
    hdr.feature_bits = 1;
    hdr.backend_kind = NM_BACKEND_LINUX_MSM;
    hdr.flags = NM_BATCH_FLAG_RELEASE_NO_SAMPLING;
    hdr.address_space_generation = as_gen;
    hdr.batch_id = 100;
    hdr.command_count = static_cast<uint32_t>(cmds.size());
    hdr.resource_count = static_cast<uint32_t>(ress.size());
    hdr.reloc_count = static_cast<uint32_t>(rels.size());
    hdr.fence_count = static_cast<uint32_t>(fences.size());

    uint32_t off = sizeof(NmCommandBatchHeader);
    hdr.commands_offset = off;
    hdr.commands_bytes = hdr.command_count * static_cast<uint32_t>(sizeof(NmCommandRecord));
    off += hdr.commands_bytes;

    hdr.resources_offset = off;
    hdr.resources_bytes = hdr.resource_count * static_cast<uint32_t>(sizeof(NmResourceDescriptor));
    off += hdr.resources_bytes;

    hdr.relocs_offset = off;
    hdr.relocs_bytes = hdr.reloc_count * static_cast<uint32_t>(sizeof(NmRelocEntry));
    off += hdr.relocs_bytes;

    hdr.fences_offset = off;
    hdr.fences_bytes = hdr.fence_count * static_cast<uint32_t>(sizeof(NmFenceDependency));
    off += hdr.fences_bytes;

    hdr.payload_offset = off;
    hdr.payload_bytes = static_cast<uint32_t>(payload.size());
    off += hdr.payload_bytes;
    hdr.total_bytes = off;

    std::vector<uint8_t> out(off, 0);
    std::memcpy(out.data(), &hdr, sizeof(hdr));
    if (!cmds.empty()) std::memcpy(out.data() + hdr.commands_offset, cmds.data(), hdr.commands_bytes);
    if (!ress.empty()) std::memcpy(out.data() + hdr.resources_offset, ress.data(), hdr.resources_bytes);
    if (!rels.empty()) std::memcpy(out.data() + hdr.relocs_offset, rels.data(), hdr.relocs_bytes);
    if (!fences.empty()) std::memcpy(out.data() + hdr.fences_offset, fences.data(), hdr.fences_bytes);
    if (!payload.empty()) std::memcpy(out.data() + hdr.payload_offset, payload.data(), hdr.payload_bytes);

    uint32_t crc = nm_command_batch_compute_checksum(out.data(), out.size());
    std::memcpy(out.data() + offsetof(NmCommandBatchHeader, checksum), &crc, sizeof(crc));
    return out;
}

struct Shot {
    uint32_t w, h;          // the pass
    uint32_t tw, th;        // its picture
    uint16_t format;
    uint16_t layout;
    float color[4];
    uint32_t draws;         // 0: only the clear
    uint32_t load = NM_LOAD_ACTION_CLEAR;
    bool before = false;    // a pass before it has drawn to the same picture
    uint32_t second = 0;    // a second color target, cleared too, to another color: 1 compressed, 2 linear
    uint32_t depth = 0;     // a depth target, cleared: 1 as every app's, 2 compressed and of 16 bits, as the wallpaper's (NATIVE_METAL_A810_DEPTH_UBWC)
    bool shown = false;     // the display reads the first color target
    float far = 1;          // the depth it is cleared to
};

constexpr uint64_t kPicture = 0x1C0000000ull, kOther = 0x1C8000000ull, kSecond = 0x1D0000000ull, kDepth = 0x1E0000000ull;
constexpr float kSecondColor[4] = {0.5f, 0.25f, 0.75f, 1.0f};

// The pass, a barrier as before a texture read, and a pass that draws to another picture.
std::vector<uint32_t> emit(const Shot &s) {
    constexpr uint64_t gen = 7;
    NmA740Ubwc4Layout ubwc{};
    const uint32_t bpp = s.format == NM_FMT_RGBA16_FLOAT ? 8u : s.format == NM_FMT_RG8_UNORM ? 2u : 4u;
    uint32_t stride = (s.tw * bpp + 255u) & ~255u;
    uint64_t bytes = static_cast<uint64_t>(stride) * s.th;
    if (s.layout == NM_LAYOUT_UBWC_4) {
        assert(nm_a740_compute_ubwc4_layout(s.tw, s.th, s.format, 1u, 1u, 1u, &ubwc) == NM_EMIT_OK);
        stride = ubwc.pixel_pitch;
        bytes = ubwc.total_bo_bytes;
    }
    std::vector<NmResourceDescriptor> ress = {make_res(1, NM_RES_TEXTURE_2D, kPicture, bytes, gen, s.format, s.tw, s.th, stride, s.layout)};
    if (s.second) {
        const uint16_t layout = s.second == 1u ? NM_LAYOUT_UBWC_4 : NM_LAYOUT_LINEAR;
        NmA740Ubwc4Layout u{};
        assert(nm_a740_compute_ubwc4_layout(s.tw, s.th, NM_FMT_BGRA8_UNORM, 1u, 1u, 1u, &u) == NM_EMIT_OK);
        const uint32_t row = s.second == 1u ? u.pixel_pitch : (s.tw * 4u + 255u) & ~255u;
        ress.push_back(make_res(2, NM_RES_TEXTURE_2D, kSecond, s.second == 1u ? u.total_bo_bytes : static_cast<uint64_t>(row) * s.th, gen, NM_FMT_BGRA8_UNORM, s.tw, s.th, row, layout));
    }
    if (s.depth) {
        NmA740Tiled63Layout d{};
        NmA740Ubwc4Layout z{};
        assert(nm_a740_compute_tiled63_layout(s.tw, s.th, NM_FMT_DEPTH32_FLOAT, 1u, 1u, &d) == NM_EMIT_OK);
        assert(nm_a740_compute_ubwc4_layout(s.tw, s.th, NM_FMT_DEPTH16_UNORM, 1u, 1u, 1u, &z) == NM_EMIT_OK);
        ress.push_back(s.depth == 2u ? make_res(3, NM_RES_TEXTURE_2D, kDepth, z.total_bo_bytes, gen, NM_FMT_DEPTH16_UNORM, s.tw, s.th, z.pixel_pitch, NM_LAYOUT_UBWC_4)
                                     : make_res(3, NM_RES_TEXTURE_2D, kDepth, d.total_bo_bytes, gen, NM_FMT_DEPTH32_FLOAT, s.tw, s.th, d.pixel_pitch, NM_LAYOUT_TILED_6_3));
    }
    const uint32_t other = static_cast<uint32_t>(ress.size()), shaders = other + 1u;
    ress.push_back(make_res(4, NM_RES_TEXTURE_2D, kOther, bytes, gen, s.format, s.tw, s.th, stride, s.layout));
    ress.push_back(make_res(5, NM_RES_SHADER_BINARY, 0x1D8000000ull, 4096, gen));
    ress.push_back(make_res(6, NM_RES_SHADER_BINARY, 0x1D8010000ull, 4096, gen));
    NmRenderPipelinePayload pso{};
    pso.vs_va = ress[shaders].gpu_addr.va;
    pso.fs_va = ress[shaders + 1u].gpu_addr.va;
    pso.vs_constlen_vec4s = pso.fs_constlen_vec4s = 4;
    pso.vs_instrlen = pso.fs_instrlen = 2;
    pso.vs_full_regs = pso.fs_full_regs = 2;
    pso.vpc_stride = 4;
    pso.psize_loc = 255;
    pso.vs_out_count = 1;
    pso.ps_ij_persp_pixel_regid = 0xFC;
    pso.sample_count = 1;
    pso.mrt0_format = s.format;
    pso.color_write_mask = 0xFu;

    std::vector<uint8_t> pay;
    std::vector<NmCommandRecord> cmds;
    uint32_t pass_id = 0u;
    auto cmd = [&](uint16_t op) -> NmCommandRecord & {
        NmCommandRecord r{};
        r.opcode = op;
        r.flags = op == NM_CMD_END_PASS || op == NM_CMD_BARRIER ? NM_CMD_FLAG_SAFE_SPLIT_POINT : NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        r.pass_id = pass_id;
        cmds.push_back(r);
        return cmds.back();
    };
    auto with = [&](NmCommandRecord &r, const auto &v) {
        while (pay.size() % 8u) pay.push_back(0u);
        r.payload_offset = static_cast<uint32_t>(pay.size());
        r.payload_bytes = sizeof(v);
        pay.resize(pay.size() + sizeof(v));
        std::memcpy(pay.data() + r.payload_offset, &v, sizeof(v));
    };
    auto pass = [&](uint32_t target, uint32_t load, uint32_t draws) {
        ++pass_id;
        NmRenderPassBeginPayload rp{};
        rp.render_width = s.w;
        rp.render_height = s.h;
        rp.sample_count = rp.reserved = 1;
        rp.render_mode = NM_RENDER_MODE_SYSMEM;
        rp.color_count = 1;
        auto &a = rp.colors[0];
        a.va = ress[target].gpu_addr.va;
        a.width = s.tw;
        a.height = s.th;
        a.pixel_format = s.format;
        a.layout = s.layout;
        a.stride_bytes = stride;
        a.size_bytes = bytes;
        a.load_action = load;
        a.store_action = NM_STORE_ACTION_STORE;
        a.flags = s.shown && target == 0u ? NM_ATT_FLAG_DISPLAY_READS : 0u;
        std::memcpy(a.clear_value, s.color, sizeof(a.clear_value));
        uint32_t targets = 1u;
        auto also = [&](NmRenderPassAttachmentDesc &t, const float *color) {
            const NmResourceDescriptor &d = ress[targets++];
            t.va = d.gpu_addr.va;
            t.width = d.width;
            t.height = d.height;
            t.pixel_format = d.pixel_format;
            t.layout = d.layout;
            t.stride_bytes = d.stride_bytes;
            t.size_bytes = d.gpu_addr.size_bytes;
            t.load_action = NM_LOAD_ACTION_CLEAR;
            t.store_action = NM_STORE_ACTION_STORE;
            std::memcpy(t.clear_value, color, sizeof(t.clear_value));
        };
        if (target == 0u && load == s.load) {  // the pass itself, not the one before it
            if (s.second) { rp.color_count = 2; also(rp.colors[1], kSecondColor); }
            const float far[4] = {s.far, 0, 0, 0};
            if (s.depth) { rp.has_depth_stencil = 1; also(rp.depth_stencil, far); }
        } else if (target == 0u && s.depth == 2u) {  // the pass before has drawn to the same depth buffer
            const float far[4] = {0, 0, 0, 0};
            rp.has_depth_stencil = 1;
            also(rp.depth_stencil, far);
            rp.depth_stencil.load_action = NM_LOAD_ACTION_LOAD;
        }
        auto &bp = cmd(NM_CMD_BEGIN_PASS);
        bp.resource_start = target;
        bp.resource_count = static_cast<uint16_t>(targets);
        bp.inline_args[0] = pass_id;
        bp.inline_args[1] = 1;
        with(bp, rp);
        for (uint32_t i = 0; i < draws; ++i) {
            auto &bind = cmd(NM_CMD_BIND_RENDER_PIPELINE);
            bind.resource_start = shaders;
            bind.resource_count = 2;
            with(bind, pso);
            NmViewportScissorPayload vp{};
            vp.width = s.w;
            vp.height = s.h;
            vp.zfar = 1.0f;
            vp.scissor_w = s.w;
            vp.scissor_h = s.h;
            vp.viewport_count = 1;
            with(cmd(NM_CMD_SET_VIEWPORT_SCISSOR), vp);
            auto &d = cmd(NM_CMD_DRAW_PRIMITIVES);
            d.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
            d.inline_args[1] = 6ull << 32u;
            d.inline_args[2] = 1;
        }
        cmd(NM_CMD_END_PASS).inline_args[0] = pass_id;
    };
    if (s.before) pass(0, NM_LOAD_ACTION_LOAD, 1u);
    pass(0, s.load, s.draws);
    auto &b = cmd(NM_CMD_BARRIER);
    b.flags |= NM_CMD_FLAG_REQUIRES_CACHE_FLUSH | NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE;
    b.inline_args[0] = NM_STAGE_COLOR_OUTPUT;
    b.inline_args[1] = NM_STAGE_FRAGMENT;
    b.inline_args[2] = 1u | (s.layout == NM_LAYOUT_UBWC_4 ? 2u : 0u);
    pass(other, NM_LOAD_ACTION_LOAD, 1u);

    nm::pm4::IbLimits lim{};
    lim.emit_ib1_preamble = false;
    lim.max_dwords_per_ib = 1000000u;
    lim.enable_gmem_ib2 = true;
    const auto batch = build_batch(gen, cmds, ress, {}, {}, pay);
    nm::pm4::SegmentedBatch sb{};
    const auto st = nm::pm4::emit_command_batch(batch.data(), batch.size(), gen, lim, sb);
    if (st != NM_EMIT_OK) { std::printf("emit status %d\n", static_cast<int>(st)); return {}; }
    return sb.words;
}

struct Seen {
    std::vector<uint8_t> times;    // how often each pixel of the picture was cleared
    std::vector<uint64_t> colors;  // of each clear, as the picture stores it
    uint64_t engine = 0, pixels = 0;  // pixels cleared by the resolve engine, and one by one
    uint32_t events = 0, blits = 0;
    bool order = true, target = true, read = false;
};

uint32_t packed8(const uint32_t c[4]) { return c[0] | c[1] << 8u | c[2] << 16u | c[3] << 24u; }

// `aim`: the target whose pixels are counted.
Seen play(const Shot &s, const std::vector<uint32_t> &words, uint64_t aim) {
    Seen r;
    const bool half = aim == kPicture && s.format == NM_FMT_RGBA16_FLOAT;
    r.times.assign(static_cast<size_t>(s.tw) * s.th, 0u);
    std::map<uint32_t, uint32_t> reg;
    // open: the resolve engine has work out. ccu: the color cache may hold lines of this picture. stale: what was read before may be cached.
    bool open = false, open_clean = false, ended = true, dirty = s.before, cleaned = false, valid = s.before, done = false;
    uint32_t draws = 0;
    const uint32_t first = s.before ? 1u : 0u;  // draws before the pass
    bool barrier_clean = false, forgot = false;
    bool deep = s.before && s.depth == 2u, deep_cleaned = false, deep_valid = deep;  // the same for lines of the depth buffer in the depth cache
    auto wide = [&](uint32_t at) { return reg[at] | static_cast<uint64_t>(reg[at + 1u]) << 32u; };
    NmA740Ubwc4Layout u{}, u2{};
    if (s.layout == NM_LAYOUT_UBWC_4) assert(nm_a740_compute_ubwc4_layout(s.tw, s.th, s.format, 1u, 1u, 1u, &u) == NM_EMIT_OK);
    assert(nm_a740_compute_ubwc4_layout(s.tw, s.th, NM_FMT_BGRA8_UNORM, 1u, 1u, 1u, &u2) == NM_EMIT_OK);
    NmA740Ubwc4Layout z{};
    if (s.depth == 2u) assert(nm_a740_compute_ubwc4_layout(s.tw, s.th, NM_FMT_DEPTH16_UNORM, 1u, 1u, 1u, &z) == NM_EMIT_OK);
    auto place = [&](uint64_t at) {  // is this clear for the target we look at? It must be for one of them.
        const bool first = at == kPicture + (s.layout == NM_LAYOUT_UBWC_4 ? u.pixel_offset : 0u);
        const bool second = s.second && at == kSecond + (s.second == 1u ? u2.pixel_offset : 0u);
        const bool third = s.depth && at == kDepth + z.pixel_offset;
        if (!first && !second && !third) r.target = false;
        return aim == kPicture ? first : aim == kSecond ? second : third;
    };
    auto clear = [&](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint64_t &count) {
        for (uint32_t y = y0; y <= y1 && y < s.th; ++y)
            for (uint32_t x = x0; x <= x1 && x < s.tw; ++x) { ++r.times[static_cast<size_t>(y) * s.tw + x]; ++count; }
    };
    uint64_t flags[2] = {0, 0};
    for (size_t i = 0; i < words.size();) {
        const uint32_t w = words[i], type = w >> 28u;
        assert(type == 4u || type == 7u);
        const uint32_t cnt = type == 4u ? (w & 0x7Fu) : (w & 0x7FFFu), op = type == 7u ? (w >> 16u) & 0x7Fu : 0u;
        if (type == 4u) for (uint32_t k = 0; k < cnt; ++k) reg[((w >> 8u) & 0x3FFFFu) + k] = words[i + 1u + k];
        if (op == CP_CONTEXT_REG_BUNCH) for (uint32_t k = 0; k + 1u < cnt; k += 2u) reg[words[i + 1u + k]] = words[i + 2u + k];
        if (op == CP_DRAW_INDX_OFFSET) {
            ++draws;
            if (draws > first && (open || !ended)) r.order = false;  // drawn over a clear that is not finished
            if (draws == first + s.draws + 1u) { r.read = forgot; done = true; }
            dirty = true;
        }
        if (op == CP_WAIT_FOR_IDLE) { if (open_clean) open = open_clean = false; if (cleaned) { cleaned = false; dirty = false; } if (deep_cleaned) deep_cleaned = deep = false; }
        if (op == CP_BLIT) dirty = valid = true;
        if (op == CP_BLIT && place(wide(REG_A6XX_RB_A2D_DEST_BUFFER_INFO + 1u))) {
            ++r.blits;
            const uint32_t tl = reg[0x8505u], br = reg[0x8506u];
            clear(tl & 0x3FFFu, tl >> 16u & 0x3FFFu, br & 0x3FFFu, br >> 16u & 0x3FFFu, r.pixels);
            const uint32_t *c = nullptr;
            uint32_t v[4];
            for (uint32_t k = 0; k < 4u; ++k) v[k] = reg[REG_A6XX_RB_A2D_CLEAR_COLOR_DW0 + k];
            c = v;
            if (aim == kDepth) { float f; std::memcpy(&f, c, 4); r.colors.push_back(static_cast<uint64_t>(std::lround(f * 65535.0f))); }
            else r.colors.push_back(half ? (c[0] | c[1] << 16u) | static_cast<uint64_t>(c[2] | c[3] << 16u) << 32u : packed8(c));
            flags[0] = wide(REG_A6XX_RB_A2D_DEST_FLAG_BUFFER_BASE);
        }
        if (op == CP_EVENT_WRITE7) {
            const uint32_t ev = words[i + 1u] & 0xFFu;
            if (ev == CCU_RESOLVE) {
                open = true;
                ended = false;
                if ((reg[REG_A6XX_RB_RESOLVE_OPERATION] & 3u) != BLIT_EVENT_CLEAR || reg[REG_A7XX_RB_CLEAR_TARGET] != CLEAR_MODE_SYSMEM) r.order = false;
                const bool z_now = (reg[REG_A6XX_RB_RESOLVE_OPERATION] & A6XX_RB_RESOLVE_OPERATION_DEPTH) != 0u;
                if (z_now ? deep || deep_valid : dirty || valid) r.order = false;  // the cache could later write old lines over it
            }
            if (ev == CCU_RESOLVE && place(wide(REG_A6XX_RB_RESOLVE_SYSTEM_BUFFER_INFO + 1u))) {
                ++r.events;
                const uint32_t tl = reg[REG_A6XX_RB_RESOLVE_CNTL_1], br = reg[REG_A6XX_RB_RESOLVE_CNTL_1 + 1u];
                clear(tl & 0x3FFFu, tl >> 16u & 0x3FFFu, br & 0x3FFFu, br >> 16u & 0x3FFFu, r.engine);
                const uint32_t c0 = reg[REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0], c1 = reg[REG_A6XX_RB_RESOLVE_CLEAR_COLOR_DW0 + 1u];
                r.colors.push_back(half ? c0 | static_cast<uint64_t>(c1) << 32u : c0);
                flags[1] = wide(REG_A6XX_RB_RESOLVE_SYSTEM_FLAG_BUFFER_BASE);
            }
            if (ev == CCU_END_RESOLVE_GROUP) ended = true;
            if (ev == CCU_RESOLVE_CLEAN && ended) open_clean = open;
            if (ev == CCU_CLEAN_COLOR || ev == CCU_FLUSH_COLOR) { cleaned = true; barrier_clean = true; }
            if (ev == CCU_INVALIDATE_COLOR && (cleaned || !dirty)) valid = false;
            if (ev == CCU_CLEAN_DEPTH || ev == CCU_FLUSH_DEPTH) deep_cleaned = true;
            if (ev == CCU_INVALIDATE_DEPTH && (deep_cleaned || !deep)) deep_valid = false;
            if (!done && draws == first + s.draws && !open && ev == CACHE_INVALIDATE7 && (barrier_clean || !s.draws)) forgot = true;
        }
        i += 1u + cnt;
    }
    const bool compressed = aim == kPicture ? s.layout == NM_LAYOUT_UBWC_4 : aim == kDepth ? s.depth == 2u : s.second == 1u;
    for (int k = 0; k < 2; ++k) if ((k ? r.events : r.blits) != 0u && compressed && flags[k] != aim) r.target = false;
    return r;
}

uint32_t mode() { const char *e = std::getenv("NATIVE_METAL_A810_FAST_CLEAR"); return e && (e[0] == '0' || e[0] == '2') && !e[1] ? static_cast<uint32_t>(e[0] - '0') : 1u; }

// may: whether the resolve engine may clear it, 1 or 0 for the first target; the second one follows from its layout.
bool look(const char *name, const Shot &s, bool may, bool quiet = false, uint64_t aim = kPicture) {
    const Seen r = play(s, emit(s), aim);
    bool once = true;
    const bool clears = s.load == NM_LOAD_ACTION_CLEAR;
    for (uint32_t y = 0; y < s.th; ++y) for (uint32_t x = 0; x < s.tw; ++x) once = once && r.times[static_cast<size_t>(y) * s.tw + x] == (clears && x < s.w && y < s.h);
    bool same = true;
    for (uint64_t c : r.colors) same = same && c == r.colors[0] && (aim != kSecond || c == 0xFFBF4080u || c == 0xFF8040BFu) &&
                                       (aim != kDepth || c == static_cast<uint64_t>(std::lround(s.far * 65535.0f)));
    const bool fast = may && mode() != 0u;
    const bool edge = aim != kDepth && ((s.w < s.tw && s.w % 16u) || (s.h < s.th && s.h % 4u));  // of a depth buffer the engine clears all or nothing
    const bool way = r.events == (fast ? 1u : 0u) && (r.blits == 0u) == (!clears || (fast && (mode() == 2u || !edge))) &&
                     (!fast || r.pixels < 16ull * s.h + 4ull * s.w);
    const bool pass = once && same && way && r.order && r.target && r.read;
    if (!pass || !quiet)
        std::printf("%s %s: %u events %llu pixels, %u blits %llu pixels; once %d color %d order %d target %d read after %d\n", pass ? "PASS" : "FAIL", name, r.events,
                    (unsigned long long)r.engine, r.blits, (unsigned long long)r.pixels, once, same, r.order, r.target, r.read);
    if (s.second && aim == kPicture) return look((std::string(name) + ", the second target").c_str(), s, s.second == 1u, quiet, kSecond) && pass;
    if (s.depth == 2u && aim == kPicture)
        return look((std::string(name) + ", its depth").c_str(), s, s.w >= s.tw && s.h >= s.th && static_cast<uint64_t>(s.tw) * s.th >= 65536u, quiet, kDepth) && pass;
    return pass;
}

}  // namespace

int main() {
    constexpr uint16_t B = NM_FMT_BGRA8_UNORM, U = NM_LAYOUT_UBWC_4;
    bool ok = true;
    ok = look("side picture, odd both ways", {633, 1071, 1216, 2624, B, U, {0, 0, 0, 0}, 1}, true) && ok;
    ok = look("the wallpaper's side picture", {1173, 2595, 1216, 2624, B, U, {0, 0, 0, 0}, 2}, true) && ok;
    ok = look("the whole picture", {1170, 2592, 1170, 2592, B, U, {0, 0, 0, 1}, 1}, true) && ok;
    ok = look("whole blocks of a larger one", {640, 1024, 1216, 2624, B, U, {0.1f, 0.2f, 0.3f, 0.4f}, 1}, true) && ok;
    ok = look("RGBA16F, half its rows", {946, 384, 1216, 1024, NM_FMT_RGBA16_FLOAT, U, {0.1f, 0.2f, 0.3f, 0.4f}, 1}, true) && ok;
    ok = look("sRGB", {633, 1071, 1216, 2624, NM_FMT_BGRA8_UNORM_SRGB, U, {0.1f, 0.2f, 0.3f, 0.4f}, 1}, true) && ok;
    ok = look("no draw at all, then read", {633, 1071, 1216, 2624, B, U, {1, 0.5f, 0.25f, 1}, 0}, true) && ok;
    ok = look("over what a pass before has drawn", {633, 1071, 1216, 2624, B, U, {0, 0, 0, 0}, 1, NM_LOAD_ACTION_CLEAR, true}, true) && ok;
    ok = look("no draw, over what a pass before has drawn", {633, 1071, 1216, 2624, B, U, {0, 0, 0, 0}, 0, NM_LOAD_ACTION_CLEAR, true}, true) && ok;
    ok = look("whole blocks, over what a pass before has drawn", {640, 1024, 1216, 2624, B, U, {0, 0, 0, 0}, 1, NM_LOAD_ACTION_CLEAR, true}, true) && ok;
    ok = look("small: as before", {200, 200, 1216, 2624, B, U, {0, 0, 0, 0}, 1}, false) && ok;
    ok = look("linear, as every IOSurface is: as before", {633, 1071, 1216, 2624, B, NM_LAYOUT_LINEAR, {0, 0, 0, 0}, 1}, false) && ok;
    ok = look("RG8: as before", {633, 1071, 1216, 2624, NM_FMT_RG8_UNORM, U, {0, 0, 0, 0}, 1}, false) && ok;
    ok = look("loaded: no clear", {633, 1071, 1216, 2624, B, U, {0, 0, 0, 0}, 1, NM_LOAD_ACTION_LOAD}, false) && ok;
    ok = look("with depth, as an app draws", {1170, 2592, 1170, 2592, B, U, {0, 0, 0, 1}, 3, NM_LOAD_ACTION_CLEAR, false, 0, true}, true) && ok;
    ok = look("two compressed targets", {633, 1071, 1216, 2624, B, U, {0, 0, 0, 1}, 1, NM_LOAD_ACTION_CLEAR, false, 1}, true) && ok;
    ok = look("a second one that is linear", {633, 1071, 1216, 2624, B, U, {0, 0, 0, 1}, 1, NM_LOAD_ACTION_CLEAR, false, 2}, true) && ok;
    ok = look("the first one linear", {633, 1071, 1216, 2624, B, NM_LAYOUT_LINEAR, {0, 0, 0, 1}, 1, NM_LOAD_ACTION_CLEAR, false, 1}, false) && ok;
    ok = look("RGBA16F, a second one, depth, over what was drawn", {1000, 1001, 1216, 2624, NM_FMT_RGBA16_FLOAT, U, {0.1f, 0.2f, 0.3f, 0.4f}, 2, NM_LOAD_ACTION_CLEAR, true, 1, true}, true) && ok;
    ok = look("whole blocks, two targets and depth, no draw", {640, 1024, 1216, 2624, B, U, {0, 0, 0, 0}, 0, NM_LOAD_ACTION_CLEAR, false, 1, true}, true) && ok;
    ok = look("the display reads it: as before", {1170, 2592, 1170, 2592, B, U, {0, 0, 0, 1}, 3, NM_LOAD_ACTION_CLEAR, false, 0, false, true}, false) && ok;
    ok = look("the display reads it, no draw, over what was drawn", {1170, 2592, 1170, 2592, NM_FMT_BGRA8_UNORM_SRGB, U, {0, 0, 0, 1}, 0, NM_LOAD_ACTION_CLEAR, true, 0, false, true}, false) && ok;
    ok = look("the display reads the first of two", {1170, 2592, 1170, 2592, B, U, {0, 0, 0, 1}, 1, NM_LOAD_ACTION_CLEAR, false, 1, true, true}, false) && ok;
    const uint32_t C = NM_LOAD_ACTION_CLEAR;
    ok = look("the wallpaper: a surface, a compressed depth buffer", {1170, 2592, 1170, 2592, B, NM_LAYOUT_LINEAR, {0, 0, 0, 0}, 6, C, false, 0, 2, false, 0}, false) && ok;
    ok = look("again, over what the picture before has drawn", {1170, 2592, 1170, 2592, B, NM_LAYOUT_LINEAR, {0, 0, 0, 0}, 6, C, true, 0, 2, false, 0}, false) && ok;
    ok = look("both compressed, cleared to 1", {1170, 2592, 1170, 2592, B, U, {0, 0, 0, 0}, 2, C, true, 0, 2, false, 1}, true) && ok;
    ok = look("two targets and a depth of 0.3", {633, 1071, 633, 1071, B, U, {0, 0, 0, 1}, 1, C, false, 1, 2, false, 0.3f}, true) && ok;
    ok = look("a part of a compressed depth buffer: as before", {640, 1024, 1216, 2624, B, U, {0, 0, 0, 0}, 1, C, true, 0, 2, false, 0}, true) && ok;
    ok = look("only narrower than its depth buffer", {640, 2624, 1216, 2624, B, U, {0, 0, 0, 0}, 1, C, false, 0, 2, false, 0}, true) && ok;
    ok = look("only lower than its depth buffer", {1216, 1024, 1216, 2624, B, U, {0, 0, 0, 0}, 1, C, false, 0, 2, false, 0}, true) && ok;
    ok = look("a small one: as before", {200, 200, 200, 200, B, NM_LAYOUT_LINEAR, {0, 0, 0, 0}, 1, C, false, 0, 2, false, 0}, false) && ok;
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> f(-0.1f, 1.1f);
    uint32_t good = 0;
    constexpr uint32_t n = 40;
    for (uint32_t i = 0; i < n; ++i) {
        const uint16_t formats[] = {B, NM_FMT_BGRA8_UNORM_SRGB, NM_FMT_RGBA16_FLOAT, NM_FMT_RGBA8_UNORM};
        good += look("a random color", {270, 260, 280, 270, formats[i % 4u], U, {f(rng), f(rng), f(rng), f(rng)}, 1}, true, true);
    }
    std::printf("%s random colors: %u of %u\n", good == n ? "PASS" : "FAIL", good, n);
    return ok && good == n ? 0 : 1;
}
