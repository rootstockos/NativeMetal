// SPDX-License-Identifier: BSD-2-Clause-Patent
// A kernel that only fills its imageblock and stores it, compiled to write the texture directly (direct_write.hpp). The kernels of direct_write_fixture.hpp
// are lowered in both ways and run in a small NIR interpreter, all threads of a group from barrier to barrier. Both have to store the same bits into the
// same pixels. A kernel that is nearly of this kind (no_...) has to be refused, and stays with the usual way.
//
//   clang++ -std=c++20 <the flags air-to-nir is built with> test_direct_write.cpp <the other objects and Mesa libraries> && ./test_direct_write
#include "../src/ir3_pipeline.cpp"

#include "air_to_nir/bitcode_reader.hpp"
#include "direct_write_fixture.hpp"
#include "nir_constant_expressions.h"

#pragma clang diagnostic ignored "-Wunused-function"

#include <array>
#include <map>

namespace nm::air {
namespace {

int failed = 0;
void check(const std::string &what, bool ok) { std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str()); failed += !ok; }
#define NEED(x) do { if (!(x)) { std::fprintf(stderr, "test_direct_write.cpp:%d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

using Value = std::array<nir_const_value, NIR_MAX_VEC_COMPONENTS>;
using Three = std::array<uint32_t, 3>;
using Pixel = std::array<uint32_t, 4>;
using Texture = std::map<std::pair<uint32_t, uint32_t>, Pixel>;
constexpr uint32_t kBase = 64;                                    // where the driver puts the imageblock in local memory
struct Slots { uint32_t to = ~0u, from = ~0u, where = ~0u, other = ~0u; };   // of the textures and of the buffers
struct Group {
    Three size{}, at{}, all{};
    uint32_t stride = 0;                                          // of a pixel
    Slots slot;
    std::vector<uint8_t> shared = std::vector<uint8_t>(kBase + 32768, 0xee);
    Texture *to = nullptr;
    uint32_t stores = 0, waits = 0;                               // how many pixels were stored, some perhaps twice; threads that waited
    bool torn = false;                                            // a pixel was stored twice, and not the same
};
struct Where { uint16_t to[2]; float gain; uint32_t keep; };
Where kWhere = {{3, 1}, 0.7f, 0};

float texel(uint32_t x, uint32_t y, unsigned c) {  // no half float, and some far out of 0 to 1
    const uint32_t n = (x * 73856093u) ^ (y * 19349663u) ^ (c * 2654435761u);
    return ((float)(n % 100003u) / 100003.0f - 0.25f) * (n % 11 == 0 ? 40.0f : 1.3f);
}

struct Thread {
    Group *g;
    Three local{};
    std::unordered_map<nir_def *, Value> values, registers;
    nir_block *block = nullptr, *before = nullptr;
    nir_instr *next = nullptr;
    bool done = false;

    Value &val(nir_def *d) { NEED(values.count(d)); return values[d]; }
    uint32_t u(const nir_src &s, unsigned c = 0) { return (uint32_t)nir_const_value_as_uint(val(s.ssa)[c], s.ssa->bit_size); }
    static void put(nir_const_value &v, unsigned bits, const uint8_t *from) { v = {}; memcpy(&v, from, bits / 8); }
    // Bytes of a bound buffer: the kernel's own, and the driver's table behind the addresses.
    uint8_t byte(uint32_t slot, uint32_t at) {
        if ((slot == g->slot.where || slot == g->slot.other) && at < sizeof kWhere) return ((const uint8_t *)&kWhere)[at];
        const uint32_t block_words[4] = {g->size[0], g->size[1], kBase, g->stride};
        if (slot == 31 && at >= 384 && at < 400) return ((const uint8_t *)block_words)[at - 384];
        std::fprintf(stderr, "byte %u of slot %u\n", at, slot);
        NEED(!"bytes that nobody has");
        return 0;
    }
    bool run(nir_intrinsic_instr *i) {   // false: wait
        Value v{};
        const auto three = [&](const Three &t) { for (unsigned c = 0; c < 3; ++c) v[c].u32 = t[c]; };
        const unsigned bits = nir_intrinsic_infos[i->intrinsic].has_dest ? i->def.bit_size : 0;
        switch (i->intrinsic) {
            case nir_intrinsic_load_local_invocation_id: three(local); break;
            case nir_intrinsic_load_local_invocation_index: v[0].u32 = local[1] * g->size[0] + local[0]; break;
            case nir_intrinsic_load_workgroup_id: three(g->at); break;
            case nir_intrinsic_load_workgroup_size: three(g->size); break;
            case nir_intrinsic_load_num_workgroups: three(g->all); break;
            case nir_intrinsic_load_base_workgroup_id: break;
            case nir_intrinsic_bindless_resource_ir3: v[0].u32 = u(i->src[0]); break;
            case nir_intrinsic_load_ubo: case nir_intrinsic_load_ssbo:
                for (unsigned c = 0; c < i->num_components; ++c) {
                    uint8_t b[8];
                    for (unsigned k = 0; k < bits / 8; ++k) b[k] = byte(u(i->src[0]), u(i->src[1]) + c * bits / 8 + k);
                    put(v[c], bits, b);
                }
                break;
            case nir_intrinsic_load_shared:
                for (unsigned c = 0; c < i->num_components; ++c) {
                    const uint32_t at = u(i->src[0]) + (uint32_t)nir_intrinsic_base(i) + c * bits / 8;
                    NEED(at + bits / 8 <= g->shared.size());
                    put(v[c], bits, &g->shared[at]);
                }
                break;
            case nir_intrinsic_store_shared:
                for (unsigned c = 0; c < i->num_components; ++c) if (nir_intrinsic_write_mask(i) >> c & 1) {
                    const unsigned size = i->src[0].ssa->bit_size / 8;
                    const uint32_t at = u(i->src[1]) + (uint32_t)nir_intrinsic_base(i) + c * size;
                    NEED(at >= kBase && at + size <= g->shared.size());
                    memcpy(&g->shared[at], &val(i->src[0].ssa)[c], size);
                }
                return true;
            case nir_intrinsic_decl_reg: break;
            case nir_intrinsic_store_reg: registers[i->src[1].ssa] = val(i->src[0].ssa); return true;
            case nir_intrinsic_load_reg: NEED(registers.count(i->src[0].ssa)); v = registers[i->src[0].ssa]; break;
            case nir_intrinsic_barrier: ++g->waits; return false;
            case nir_intrinsic_bindless_image_store: {
                NEED(u(i->src[0]) == g->slot.to);
                Pixel p{};
                for (unsigned c = 0; c < 4; ++c) p[c] = u(i->src[3], c);
                const auto [was, first] = g->to->emplace(std::make_pair(u(i->src[1], 0), u(i->src[1], 1)), p);
                g->torn |= !first && was->second != p;
                ++g->stores;
                return true;
            }
            default: std::fprintf(stderr, "no rule for %s\n", nir_intrinsic_infos[i->intrinsic].name); std::exit(1);
        }
        values[&i->def] = v;
        return true;
    }
    void run(nir_tex_instr *t) {
        const int handle = nir_tex_instr_src_index(t, nir_tex_src_texture_handle), coord = nir_tex_instr_src_index(t, nir_tex_src_coord);
        NEED(t->op == nir_texop_txf && handle >= 0 && coord >= 0);
        const uint32_t slot = u(t->src[handle].src), x = u(t->src[coord].src, 0), y = u(t->src[coord].src, 1);
        NEED(slot == g->slot.from || slot == g->slot.to);
        const auto stored = g->to->find({x, y});           // the target as it is now
        Value v{};
        for (unsigned c = 0; c < t->def.num_components; ++c) {
            float f = slot == g->slot.to ? texel(x + 1000, y, c) : texel(x, y, c);
            if (slot == g->slot.to && stored != g->to->end()) memcpy(&f, &stored->second[c], 4);
            if (t->def.bit_size == 32) v[c].f32 = f; else v[c].u16 = _mesa_float_to_half(f);
        }
        values[&t->def] = v;
    }
    void run(nir_alu_instr *a) {
        const nir_op_info &info = nir_op_infos[a->op];
        Value in[NIR_MAX_VEC_COMPONENTS]{}, out{};
        nir_const_value *src[NIR_MAX_VEC_COMPONENTS];
        unsigned bits = nir_alu_type_get_type_size(info.output_type) ? 0 : a->def.bit_size;
        uint16_t poison = 0;
        for (unsigned s = 0; s < info.num_inputs; ++s) {
            for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(a, s); ++c) in[s][c] = val(a->src[s].src.ssa)[a->src[s].swizzle[c]];
            if (!bits && !nir_alu_type_get_type_size(info.input_types[s])) bits = a->src[s].src.ssa->bit_size;
            src[s] = in[s].data();
        }
        nir_eval_const_opcode(a->op, out.data(), &poison, a->def.num_components, bits ? bits : 32, src, 0);
        values[&a->def] = out;
    }
    void go(nir_block *to) {
        before = block; block = to; next = nir_block_first_instr(to);
        std::vector<std::pair<nir_def *, Value>> all;      // they change together
        nir_foreach_phi (phi, to) nir_foreach_phi_src (s, phi) if (s->pred == before) all.emplace_back(&phi->def, val(s->src.ssa));
        for (auto &[d, v] : all) values[d] = v;
    }
    void on(nir_function_impl *impl) {   // to the next barrier, or to the end
        if (!block) go(nir_start_block(impl));
        for (;;) {
            nir_block *to = nullptr;
            while (next && !to) {
                nir_instr *i = next;
                next = nir_instr_next(i);
                switch (i->type) {
                    case nir_instr_type_alu: run(nir_instr_as_alu(i)); break;
                    case nir_instr_type_tex: run(nir_instr_as_tex(i)); break;
                    case nir_instr_type_phi: break;
                    case nir_instr_type_undef: values[&nir_instr_as_undef(i)->def] = {}; break;
                    case nir_instr_type_load_const: {
                        nir_load_const_instr *c = nir_instr_as_load_const(i);
                        Value v{};
                        for (unsigned k = 0; k < c->def.num_components; ++k) v[k] = c->value[k];
                        values[&c->def] = v;
                        break;
                    }
                    case nir_instr_type_intrinsic: if (!run(nir_instr_as_intrinsic(i))) return; break;
                    case nir_instr_type_jump: to = block->successors[0]; break;
                    default: NEED(!"instruction");
                }
            }
            nir_if *branch = to ? nullptr : nir_block_get_following_if(block);
            if (!to) to = branch && !val(branch->condition.ssa)[0].b ? block->successors[1] : block->successors[0];
            if (to == impl->end_block) { done = true; return; }
            go(to);
        }
    }
};

struct Kernel {
    MtlbArchive archive;
    AirModule module;
    const AirEntryPointMeta *entry = nullptr;
    std::string name;
    explicit Kernel(const std::string &n) : name(n) {
        std::string err;
        NEED(parse_mtlb((const uint8_t *)kDirectWrite, kDirectWriteSize, false, archive, err));
        const MtlbFunctionEntry *f = archive.find_function(n);
        NEED(f && f->has_bitcode && parse_air_bitcode(f->bitcode_ptr, f->bitcode_size, module, err) && parse_air_metadata(module, err));
        for (const auto &e : module.entries) if (e.func_name == n) entry = &e;
        NEED(entry);
    }
    LoweringOptions options(const Three *size, bool direct, bool also) const {
        LoweringOptions o;
        o.direct_write = direct;
        if (size) for (unsigned c = 0; c < 3; ++c) o.local_size_override[c] = (*size)[c];
        FuncConstBinding c;
        c.type = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_BOOL, 1); c.size = 1; c.data[0] = also;
        o.func_constants[0] = c;
        return o;
    }
    // Null, and `why`: refused.
    nir_shader *lower(struct ir3_compiler *ir3, const Three *size, bool direct, bool also, std::string &why, Slots *slots = nullptr) const {
        const LoweringOptions o = options(size, direct, also);
        NirBuildOutput b = lower_air_to_nir(ir3, module, *entry, o);
        if (b.status != NM_AIR_OK || !b.nir) { why = b.error_detail; if (b.nir) ralloc_free(b.nir); return nullptr; }
        if (direct && !b.meta.direct_write_stride) { why = "no imageblock"; ralloc_free(b.nir); return nullptr; }
        if (!run_frontend_nir_passes(b.nir, why, b.meta.has_imageblock_write, 0x44010000u, nullptr, false, b.meta.direct_write_stride)) { ralloc_free(b.nir); return nullptr; }
        nir_validate_shader(b.nir, "direct write");
        if (slots) for (const NmAirBinding &x : b.meta.bindings) {
            if (std::getenv("SHOW")) std::printf("  binding kind %u index %u slot %u access %u\n", x.kind, x.metal_index, x.desc_slot, x.access);
            if (x.kind == NM_AIR_BIND_TEXTURE) (x.metal_index ? slots->from : slots->to) = x.desc_slot;
            else if (x.metal_index < 2) (x.metal_index ? slots->other : slots->where) = x.desc_slot;
        }
        return b.nir;
    }
};
struct Run { Texture to; uint32_t stores = 0, waits = 0; bool torn = false; };
Run run(nir_shader *s, const Three &size, uint32_t stride, const Slots &slots) {
    Run r;
    nir_function_impl *impl = nir_shader_get_entrypoint(s);
    nir_metadata_require(impl, nir_metadata_block_index);
    for (uint32_t y = 0; y < 2; ++y) for (uint32_t x = 0; x < 3; ++x) {
        Group g;
        g.size = size; g.at = {x, y, 0}; g.all = {3, 2, 1}; g.stride = stride; g.slot = slots; g.to = &r.to;
        std::vector<Thread> threads(size[0] * size[1]);
        for (uint32_t i = 0; i < threads.size(); ++i) { threads[i].g = &g; threads[i].local = {i % size[0], i / size[0], 0}; }
        for (bool more = true; more;) {
            more = false;
            // Not in the order of the threads: nothing may depend on it.
            for (size_t i = threads.size(); i--;) if (!threads[i].done) { threads[i].on(impl); more |= !threads[i].done; }
        }
        r.stores += g.stores; r.waits += g.waits; r.torn |= g.torn;
    }
    return r;
}
bool uses(nir_shader *s, std::initializer_list<nir_intrinsic_op> ops) {
    nir_foreach_function_impl (impl, s) nir_foreach_block (block, impl) nir_foreach_instr (i, block)
        if (i->type == nir_instr_type_intrinsic) for (nir_intrinsic_op op : ops) if (nir_instr_as_intrinsic(i)->intrinsic == op) return true;
    return false;
}

constexpr Three kSizes[] = {{32, 32, 1}, {16, 8, 1}, {8, 16, 1}, {5, 3, 1}, {1, 1, 1}, {64, 1, 1}};

// `waits`: whether a group still has to, because it may read the texture that it writes.
void both(struct ir3_compiler *ir3, const char *name, uint32_t stride, bool also = false, bool waits = false) {
    const Kernel k(name);
    for (const Three &size : kSizes) {
        const std::string what = std::string(name) + ", groups of " + std::to_string(size[0]) + "x" + std::to_string(size[1]) + (also ? ", with the constant: " : waits ? ", and all wait: " : ": ");
        std::string why;
        Slots slots[2];
        nir_shader *usual = k.lower(ir3, &size, false, also, why, &slots[0]), *direct = usual ? k.lower(ir3, &size, true, also, why, &slots[1]) : nullptr;
        if (!direct) { check(what + "refused, " + why, false); if (usual) ralloc_free(usual); continue; }
        const Run a = run(usual, size, stride, slots[0]), b = run(direct, size, stride, slots[1]);
        size_t other = 0;
        for (const auto &[at, p] : a.to) { const auto it = b.to.find(at); other += it == b.to.end() || it->second != p; }
        check(what + std::to_string(a.to.size()) + " pixels, " + std::to_string(other) + " differ, " + std::to_string(b.stores) + " stores",
              !a.to.empty() && a.to.size() == b.to.size() && !other && !a.torn && !b.torn && b.stores == b.to.size() && b.waits == (waits ? 6 * size[0] * size[1] : 0) &&
              !uses(direct, {nir_intrinsic_load_shared, nir_intrinsic_store_shared}));
        ralloc_free(usual); ralloc_free(direct);
    }
}

void refused(struct ir3_compiler *ir3, const char *name, const char *reason, const Three *size = &kSizes[0], bool also = false, const char *more = "") {
    const Kernel k(name);
    std::string why;
    nir_shader *s = k.lower(ir3, size, true, also, why);
    check(std::string(name) + more + ": " + (s ? "taken" : "refused, " + why), !s && why.find(reason) != std::string::npos);
    if (s) ralloc_free(s);
    nir_shader *usual = k.lower(ir3, size, false, also, why);
    if (!usual) check(std::string(name) + more + ", the usual way: " + why, false);
    else ralloc_free(usual);
}

// The whole way to machine code: no local memory, nothing waits without need, and what is read from the target is read before the wait.
void machine(struct ir3_compiler *ir3, const char *name, bool also = false, bool waits = false) {
    const Kernel k(name);
    for (const bool direct : {false, true}) {
        LoweringOptions o = k.options(&kSizes[0], direct, also);
        o.capture_disasm = true;
        const LoweringResult r = compile_air_entry_to_ir3(ir3, 0x44010000u, k.module, *k.entry, o, nullptr);
        const auto has = [&](const char *t) { return r.disasm_text.find(t) != std::string::npos; };
        const std::string what = std::string(name) + (direct ? ", direct" : ", usual") + ", machine code";
        if (r.status != NM_AIR_OK) { check(what + ": " + r.error_detail, false); continue; }
        if (std::getenv("SHOW")) std::printf("%s\n", r.disasm_text.c_str());
        const char *no = direct_write_machine_code(r.disasm_text);
        check(what + ": " + (has("bar.") ? "waits" : "does not wait") + ", " + (no ? no : "no local memory"), has("bar.") == (!direct || waits) && !no == direct && has("stib."));
    }
}
void looked_at() {
    const auto no = [](const char *t) { const char *n = direct_write_machine_code(t); return std::string(n ? n : ""); };
    check("machine code: read, wait, store", no("; last-baryf ldl.\n(sy)isam.base0 r0.x\n(sy)(ss)bar.g\nstib.b r0.x\n; isam.\n").empty());
    check("machine code: a read behind the wait", !no("isam.base0 r0.x\n(sy)(ss)bar.g\nisam.base0 r0.x\nstib.b r0.x\n").empty() && !no("bar.g\nsam.base0 r0.x\nstib.b r0.x").empty());
    check("machine code: local memory, or nothing at all", !no("ldl.u32 r0.x\nstib.b r0.x\n").empty() && !no("").empty());
}

}  // namespace
}  // namespace nm::air

int main() {
    using namespace nm::air;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    struct fd_dev_id id{};
    id.chip_id = 0x44010000u;
    const struct fd_dev_info *info = fd_dev_info_raw(&id);
    if (!info) return 1;
    struct ir3_compiler_options o{};
    o.disable_cache = true;
    o.push_ubo_with_preamble = true;
    o.bindless_fb_read_descriptor = -1;
    o.bindless_fb_read_slot = -1;
    o.storage_16bit = info->props.storage_16bit;
    o.uche_trap_base = 0x0001fffffffff000ull;
    struct ir3_compiler *ir3 = ir3_compiler_create(nullptr, &id, info, &o);
    if (!ir3) return 1;
    glsl_type_singleton_init_or_ref();
    both(ir3, "plain", 8); both(ir3, "whole", 8); both(ir3, "part", 8); both(ir3, "last", 8); both(ir3, "second", 16); both(ir3, "wide", 16); both(ir3, "sometimes", 8);
    both(ir3, "sometimes", 8, true, true); both(ir3, "reads", 8, false, true); both(ir3, "reads_some", 8, false, true); both(ir3, "reads_other", 8, false, true);
    both(ir3, "reads_if", 8, false, true); both(ir3, "reads_inside", 8, false, true);
    kWhere.keep = 1;
    both(ir3, "reads_if", 8); both(ir3, "reads_inside", 8); both(ir3, "reads_other", 8, false, true); both(ir3, "sometimes", 8);
    refused(ir3, "plain", "a group of any size", nullptr, false, " for a group of unknown size");
    const char *const kNot[][2] = {
        {"no_pixel", "not every thread writes its pixel before it waits"}, {"no_turned", "another place than its own"}, {"no_shifted", "another place than its own"},
        {"no_place", "not known where a thread writes"}, {"no_read_back", "another barrier"}, {"no_wait", "not a block that is filled and stored"},
        {"no_two", "read twice"}, {"no_other_write", "something else as well"}, {"no_count", "something else as well"}, {"no_late", "read after all have waited"},
        {"no_row", "not the same for the whole group"}, {"no_nobody", "no thread stores the block"}, {"no_maybe", "not known which thread stores"},
        {"no_origin", "from its first pixel on"}, {"no_half_of_it", "was not written, or as another type"}, {"no_shared", "read twice"}, {"no_return", "not every thread waits"}};
    for (const auto &[name, reason] : kNot) refused(ir3, name, reason);
    machine(ir3, "plain"); machine(ir3, "wide"); machine(ir3, "sometimes"); machine(ir3, "sometimes", true, true);
    machine(ir3, "reads", false, true); machine(ir3, "reads_if", false, true); machine(ir3, "reads_inside", false, true); machine(ir3, "reads_some", false, true);
    looked_at();
    std::printf(failed ? "DIRECT WRITE TEST FAILED: %d\n" : "DIRECT WRITE TEST PASSED\n", failed);
    return failed != 0;
}
