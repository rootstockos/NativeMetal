// SPDX-License-Identifier: BSD-2-Clause-Patent
// gen8 (Adreno 810) only, build with -DNM_PM4_CHIP=A8XX: which passes stay in tiles. There is no binning, so a tile repeats every draw.
// A pass that drops a color target, whatever else it keeps, runs direct from four draws on when it has more than four tiles; every draw is
// then there once. NATIVE_METAL_A810_REPLAY=1 keeps it in tiles; the test expects what its environment asks for. Passes with only a depth
// target (a shadow map) run direct with and without that rule, and with a scissor rectangle too.

#undef NDEBUG
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "native_metal/command_batch.h"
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

struct Pass { const char *name; uint32_t w, h, dropped, draws; bool depth, load, keep, keep_depth = false, no_color = false, scissor = false; };

// Draws in the lists as the GPU runs them (an inner list counts once per call), and how the pass ran.
struct Seen { uint64_t draws; uint32_t calls; uint64_t tiled, direct; size_t words; };

Seen emit(const Pass &p) {
    constexpr uint64_t gen = 7;
    std::vector<NmResourceDescriptor> ress;
    std::vector<uint8_t> pay;
    std::vector<NmCommandRecord> cmds;
    NmRenderPassBeginPayload rp{};
    rp.render_width = p.w;
    rp.render_height = p.h;
    rp.sample_count = rp.reserved = 1;
    rp.render_mode = NM_RENDER_MODE_GMEM;
    rp.color_count = p.no_color ? 0u : 1u + p.dropped;
    auto fill = [&](auto &a, uint16_t format, uint64_t size, uint32_t stride, uint16_t layout, uint32_t load, uint32_t store) {
        const uint64_t id = ress.size() + 1u;
        ress.push_back(make_res(id, NM_RES_TEXTURE_2D, 0x1C0000000ull + id * 0x8000000ull, size, gen, format, p.w, p.h, stride, layout));
        a.va = ress.back().gpu_addr.va;
        a.width = p.w;
        a.height = p.h;
        a.pixel_format = format;
        a.layout = layout;
        a.stride_bytes = stride;
        a.size_bytes = size;
        a.load_action = load;
        a.store_action = store;
    };
    NmA740Ubwc4Layout u{};
    assert(nm_a740_compute_ubwc4_layout(p.w, p.h, NM_FMT_BGRA8_UNORM, 1u, 1u, 1u, &u) == NM_EMIT_OK);
    const uint32_t first = p.load && p.keep ? NM_LOAD_ACTION_LOAD : NM_LOAD_ACTION_CLEAR, store = p.keep ? NM_STORE_ACTION_STORE : NM_STORE_ACTION_DONT_CARE;
    if (!p.no_color) fill(rp.colors[0], NM_FMT_BGRA8_UNORM, u.total_bo_bytes, u.pixel_pitch, NM_LAYOUT_UBWC_4, first, store);
    for (uint32_t i = 1; i <= p.dropped; ++i)
        fill(rp.colors[i], NM_FMT_BGRA8_UNORM, u.total_bo_bytes, u.pixel_pitch, NM_LAYOUT_UBWC_4, NM_LOAD_ACTION_CLEAR, NM_STORE_ACTION_DONT_CARE);
    if (p.depth) {
        NmA740Tiled63Layout d{};
        assert(nm_a740_compute_tiled63_layout(p.w, p.h, NM_FMT_DEPTH32_FLOAT, 1u, 1u, &d) == NM_EMIT_OK);
        rp.has_depth_stencil = 1u;
        fill(rp.depth_stencil, NM_FMT_DEPTH32_FLOAT, d.total_bo_bytes, d.pixel_pitch, NM_LAYOUT_TILED_6_3,
             p.keep_depth && p.load ? NM_LOAD_ACTION_LOAD : NM_LOAD_ACTION_CLEAR, p.keep_depth ? NM_STORE_ACTION_STORE : NM_STORE_ACTION_DONT_CARE);
    }
    const uint32_t shaders = static_cast<uint32_t>(ress.size());
    ress.push_back(make_res(100, NM_RES_SHADER_BINARY, 0x1D2000000ull, 4096, gen));
    ress.push_back(make_res(101, NM_RES_SHADER_BINARY, 0x1D2010000ull, 4096, gen));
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
    if (!p.no_color) {
        pso.mrt0_format = NM_FMT_BGRA8_UNORM;
        pso.color_write_mask = 0xFu;
    }

    auto cmd = [&](uint16_t op) -> NmCommandRecord & {
        NmCommandRecord r{};
        r.opcode = op;
        r.flags = op == NM_CMD_END_PASS ? NM_CMD_FLAG_SAFE_SPLIT_POINT : NM_CMD_FLAG_IN_UNSPLITTABLE_PASS;
        r.pass_id = 1;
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
    auto &bp = cmd(NM_CMD_BEGIN_PASS);
    bp.resource_count = static_cast<uint16_t>(shaders);
    bp.inline_args[0] = bp.inline_args[1] = 1;
    with(bp, rp);
    auto &bind = cmd(NM_CMD_BIND_RENDER_PIPELINE);
    bind.resource_start = shaders;
    bind.resource_count = 2;
    with(bind, pso);
    if (p.scissor) {
        NmViewportScissorPayload v{};
        v.width = static_cast<float>(p.w);
        v.height = static_cast<float>(p.h);
        v.zfar = 1.0f;
        v.scissor_w = p.w;
        v.scissor_h = p.h;
        v.viewport_count = 1u;
        with(cmd(NM_CMD_SET_VIEWPORT_SCISSOR), v);
    }
    for (uint32_t i = 0; i < p.draws; ++i) {
        auto &d = cmd(NM_CMD_DRAW_PRIMITIVES);
        d.inline_args[0] = NM_PRIM_TRIANGLE_LIST;
        d.inline_args[1] = 96ull << 32u;
        d.inline_args[2] = 1;
    }
    cmd(NM_CMD_END_PASS).inline_args[0] = 1;

    nm::pm4::IbLimits lim{};
    lim.emit_ib1_preamble = false;
    lim.enable_gmem_ib2 = true;
    lim.max_dwords_per_ib = 1u << 20;
    nm_pm4_a740_reset_pass_emit_stats();
    const auto batch = build_batch(gen, cmds, ress, {}, {}, pay);
    nm::pm4::SegmentedBatch sb{};
    assert(nm::pm4::emit_command_batch(batch.data(), batch.size(), gen, lim, sb) == NM_EMIT_OK);
    NmPm4PassEmitStats stats{};
    nm_pm4_a740_get_pass_emit_stats(&stats);
    auto count = [](const uint32_t *w, size_t n, uint32_t want) {
        uint64_t found = 0;
        for (size_t i = 0; i < n;) {
            const uint32_t type = w[i] >> 28u, cnt = type == 4u ? (w[i] & 0x7Fu) : (w[i] & 0x7FFFu);
            assert(type == 4u || type == 7u);
            found += type == 7u && ((w[i] >> 16u) & 0x7Fu) == want;
            i += 1u + cnt;
        }
        return found;
    };
    uint64_t draws = count(sb.words.data(), sb.words.size(), CP_DRAW_INDX_OFFSET);
    for (const auto &c : sb.ib2_patches) draws += count(sb.ib2_words.data() + c.ib2_word_offset, c.ib2_word_count, CP_DRAW_INDX_OFFSET);
    return {draws, static_cast<uint32_t>(sb.ib2_patches.size()), stats.gmem_emitted, stats.sysmem_emitted, sb.words.size()};
}

}  // namespace

int main() {
    const char *e = std::getenv("NATIVE_METAL_A810_REPLAY");
    const bool kept = e && e[0] && e[0] != '0';
    // `tiles`: stays in tiles. `rule`: only because of this rule it does not.
    const struct { Pass p; bool tiles, rule; } t[] = {
        {{"screen, one dropped", 1170, 2592, 1, 300, false, false, true}, false, true},
        {{"screen, one dropped, depth", 1170, 2592, 1, 300, true, false, true}, false, true},
        {{"screen, one dropped, depth, loaded", 1170, 2592, 1, 300, true, true, true}, false, true},
        {{"screen, two dropped", 1170, 2592, 2, 40, false, false, true}, false, true},
        {{"screen, one dropped, four draws", 1170, 2592, 1, 4, true, false, true}, false, true},
        {{"screen, one dropped, three draws", 1170, 2592, 1, 3, true, false, true}, true, false},
        {{"small, one dropped", 128, 128, 1, 300, true, false, true}, true, false},
        {{"screen, nothing kept", 1170, 2592, 0, 300, true, false, false}, false, true},
        {{"screen, only depth kept", 1170, 2592, 0, 300, true, false, false, true}, false, true},
        {{"screen, only depth kept, two dropped", 1170, 2592, 1, 300, true, true, false, true, false, true}, false, true},
        {{"no color, depth kept", 1170, 2592, 0, 300, true, false, false, true, true}, false, false},
        {{"no color, depth kept, scissor", 1170, 2592, 0, 300, true, false, false, true, true, true}, false, false},
        {{"no color, depth loaded, scissor", 1170, 2592, 0, 300, true, true, false, true, true, true}, false, false},
        {{"no color, depth kept, one draw", 1170, 2592, 0, 1, true, false, false, true, true, true}, false, false},
        {{"no color, shadow map 2048", 2048, 2048, 0, 300, true, false, false, true, true}, false, false},
        {{"screen, nothing dropped", 1170, 2592, 0, 300, true, true, true}, false, false},
    };
    bool ok = true;
    for (const auto &x : t) {
        const auto got = emit(x.p);
        const bool tiles = x.tiles || (x.rule && kept);
        const bool pass = got.tiled == (tiles ? 1u : 0u) && got.direct == (tiles ? 0u : 1u) && (tiles ? got.draws >= x.p.draws : got.draws == x.p.draws && !got.calls);
        std::printf("%s %-36s %s: %u draws in the pass, %llu run, %zu words\n", pass ? "PASS" : "FAIL", x.p.name, got.tiled ? "tiles " : "direct", x.p.draws,
                    (unsigned long long)got.draws, got.words);
        ok = ok && pass;
    }
    return ok ? 0 : 1;
}
