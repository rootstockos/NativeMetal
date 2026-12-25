// SPDX-License-Identifier: BSD-2-Clause-Patent
// What a kernel is told about its group in dispatchThreads:threadsPerThreadgroup: when the last groups are only partly full (exact_groups.hpp). The
// kernels of group_values_fixture.hpp are lowered and run in a small NIR interpreter for every thread of a grid. The reference is what an Apple GPU
// answers (nm-gpubench partial_groups): size, index, SIMD groups and quad groups follow the threads that are there, dispatch_* the size asked for.
//
//   clang++ -std=c++20 <the flags air-to-nir is built with> test_exact_groups.cpp <the other objects and Mesa libraries> && ./test_exact_groups
#include "../src/ir3_pipeline.cpp"

#include "air_to_nir/air_cache_cabi.h"
#include "air_to_nir/bitcode_reader.hpp"
#include "group_values_fixture.hpp"
#include "nir_constant_expressions.h"

#pragma clang diagnostic ignored "-Wunused-function"

#include <array>
#include <map>

namespace nm::air {
namespace {

int failed = 0;
void check(const char *what, bool ok) { std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what); failed += !ok; }
#define NEED(x) do { if (!(x)) { std::fprintf(stderr, "test_exact_groups.cpp:%d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

using Value = std::array<nir_const_value, NIR_MAX_VEC_COMPONENTS>;
using Three = std::array<uint32_t, 3>;

// One thread, with what the GPU and the driver give it.
struct Thread {
    Three local{}, group{}, size{}, base{}, groups{};
    uint32_t wide = 64;
    std::map<nir_def *, Value> values;
    std::map<uint32_t, uint32_t> stored;

    uint32_t full_index() const { return (local[2] * size[1] + local[1]) * size[0] + local[0]; }
    uint32_t u(const nir_src &s, unsigned c = 0) { NEED(values.count(s.ssa)); return values[s.ssa][c].u32; }
    void run(nir_intrinsic_instr *i) {
        Value v{};
        const auto three = [&](const Three &t) { for (unsigned c = 0; c < 3; ++c) v[c].u32 = t[c]; };
        switch (i->intrinsic) {
            case nir_intrinsic_load_local_invocation_id: three(local); break;
            case nir_intrinsic_load_workgroup_id: three(group); break;
            case nir_intrinsic_load_workgroup_size: three(size); break;
            case nir_intrinsic_load_base_workgroup_id: three(base); break;
            case nir_intrinsic_load_num_workgroups: three(groups); break;
            case nir_intrinsic_load_subgroup_size: v[0].u32 = wide; break;
            case nir_intrinsic_load_subgroup_id_shift_ir3: v[0].u32 = (uint32_t)__builtin_ctz(wide); break;
            // As ir3_nir.c lowers what is left of these: from the full size.
            case nir_intrinsic_load_local_invocation_index: v[0].u32 = full_index(); break;
            case nir_intrinsic_load_subgroup_id: v[0].u32 = full_index() / wide; break;
            case nir_intrinsic_load_subgroup_invocation: v[0].u32 = full_index() % wide; break;
            case nir_intrinsic_load_num_subgroups: v[0].u32 = (size[0] * size[1] * size[2] + wide - 1) / wide; break;
            case nir_intrinsic_store_ssbo: case nir_intrinsic_store_ssbo_ir3:
                if (u(i->src[1])) return;   // not the kernel's first buffer
                for (unsigned c = 0; c < i->num_components; ++c) stored[u(i->src[2]) / 4 + c] = u(i->src[0], c);
                return;
            case nir_intrinsic_barrier: return;
            case nir_intrinsic_bindless_resource_ir3: v[0].u32 = u(i->src[0]); break;
            default: if (!nir_intrinsic_infos[i->intrinsic].has_dest) { std::fprintf(stderr, "no rule for %s\n", nir_intrinsic_infos[i->intrinsic].name); std::exit(1); }
        }
        values[&i->def] = v;
    }
    void run(nir_alu_instr *a) {
        const nir_op_info &info = nir_op_infos[a->op];
        Value in[NIR_MAX_VEC_COMPONENTS]{}, out{};
        nir_const_value *src[NIR_MAX_VEC_COMPONENTS];
        unsigned bits = nir_alu_type_get_type_size(info.output_type) ? 0 : a->def.bit_size;
        uint16_t poison = 0;
        for (unsigned s = 0; s < info.num_inputs; ++s) {
            NEED(values.count(a->src[s].src.ssa));
            for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(a, s); ++c) in[s][c] = values[a->src[s].src.ssa][a->src[s].swizzle[c]];
            if (!bits && !nir_alu_type_get_type_size(info.input_types[s])) bits = a->src[s].src.ssa->bit_size;
            src[s] = in[s].data();
        }
        nir_eval_const_opcode(a->op, out.data(), &poison, a->def.num_components, bits ? bits : 32, src, 0);
        values[&a->def] = out;
    }
    void run(nir_shader *s) {
        nir_function_impl *impl = nir_shader_get_entrypoint(s);
        NEED(exec_list_length(&impl->body) == 1);   // straight code
        nir_foreach_block (block, impl) nir_foreach_instr (instr, block) switch (instr->type) {
            case nir_instr_type_alu: run(nir_instr_as_alu(instr)); break;
            case nir_instr_type_intrinsic: run(nir_instr_as_intrinsic(instr)); break;
            case nir_instr_type_load_const: {
                nir_load_const_instr *c = nir_instr_as_load_const(instr); Value v{};
                for (unsigned k = 0; k < c->def.num_components; ++k) v[k] = c->value[k];
                values[&c->def] = v;
                break;
            }
            case nir_instr_type_undef: values[&nir_instr_as_undef(instr)->def] = {}; break;
            default: NEED(!"instruction");
        }
    }
};

struct Kernels {
    MtlbArchive archive;
    AirModule module;
    const AirEntryPointMeta *entry = nullptr;
    explicit Kernels(const char *name) {
        std::string err;
        NEED(parse_mtlb((const uint8_t *)kGroupValues, kGroupValuesSize, false, archive, err));
        const MtlbFunctionEntry *f = archive.find_function(name);
        NEED(f && f->has_bitcode && parse_air_bitcode(f->bitcode_ptr, f->bitcode_size, module, err) && parse_air_metadata(module, err));
        for (const auto &e : module.entries) if (e.func_name == name) entry = &e;
        NEED(entry);
    }
    nir_shader *lower(struct ir3_compiler *ir3, bool exact, const Three *own) const {
        LoweringOptions o;
        o.exact_groups = exact;
        if (own) for (unsigned c = 0; c < 3; ++c) o.local_size_override[c] = (*own)[c];
        NirBuildOutput b = lower_air_to_nir(ir3, module, *entry, o);
        if (b.status != NM_AIR_OK) std::fprintf(stderr, "%s\n", b.error_detail.c_str());
        NEED(b.status == NM_AIR_OK && b.nir);
        std::string err;
        NEED(run_frontend_nir_passes(b.nir, err, b.meta.has_imageblock_write, 0x44010000u, nullptr, exact));
        nir_validate_shader(b.nir, "exact groups");
        return b.nir;
    }
};

struct Case { Three grid, size; };
constexpr Case kCases[] = {
    {{21, 13, 1}, {16, 8, 1}}, {{21, 13, 1}, {8, 8, 1}}, {{40, 37, 1}, {32, 32, 1}}, {{100, 3, 1}, {64, 1, 1}}, {{90, 70, 1}, {32, 16, 1}}, {{64, 64, 1}, {32, 32, 1}},
    {{7, 5, 9}, {4, 4, 4}}, {{3, 2, 1}, {8, 8, 2}}, {{1, 1, 1}, {64, 1, 1}}, {{129, 1, 1}, {128, 1, 1}},
};
const char *const kNames[] = {"size x", "size y", "size z", "asked x", "asked y", "asked z", "index", "simdgroups", "quadgroups", "simdgroup", "quadgroup", "lane", "corner",
                              "grid x", "grid y", "grid z", "asked simdgroups", "asked quadgroups", "at x", "at y", "at z"};

// What is wrong for the threads of one grid; `there`: told by the threads that are there, as an Apple GPU does, otherwise by the full group.
std::string wrong(nir_shader *s, const Case &c, uint32_t wide, bool there, bool pass_grid, bool matrix) {
    Thread t;
    t.size = c.size; t.wide = wide;
    if (matrix) wide = 32;   // whatever the GPU's own SIMD groups are
    for (unsigned k = 0; k < 3; ++k) { t.groups[k] = (c.grid[k] + c.size[k] - 1) / c.size[k]; t.base[k] = pass_grid ? c.grid[k] : 0; }
    for (uint32_t z = 0; z < c.grid[2]; ++z) for (uint32_t y = 0; y < c.grid[1]; ++y) for (uint32_t x = 0; x < c.grid[0]; ++x) {
        const Three at{x, y, z};
        Three now{};
        for (unsigned k = 0; k < 3; ++k) {
            t.group[k] = at[k] / c.size[k]; t.local[k] = at[k] % c.size[k];
            now[k] = there ? std::min(c.size[k], c.grid[k] - t.group[k] * c.size[k]) : c.size[k];
        }
        t.values.clear(); t.stored.clear();
        t.run(s);
        const uint32_t n = now[0] * now[1] * now[2], all = c.size[0] * c.size[1] * c.size[2], i = (t.local[2] * now[1] + t.local[1]) * now[0] + t.local[0];
        const Three grid = pass_grid ? c.grid : Three{t.groups[0] * c.size[0], t.groups[1] * c.size[1], t.groups[2] * c.size[2]};
        const uint32_t want[] = {now[0], now[1], now[2], c.size[0], c.size[1], c.size[2], i, (n + wide - 1) / wide, (n + 3) / 4, i / wide, i / 4, i % wide, i % wide % 4,
                                 grid[0], grid[1], grid[2], (all + wide - 1) / wide, (all + 3) / 4, x, y, z};
        for (uint32_t k = 0; k < std::size(want); ++k) {
            if (matrix && !t.stored.count(k) && ((1u << k) & 0x1ef538u)) continue;   // it does not ask for these
            if (t.stored.count(k) && t.stored[k] == want[k]) continue;
            char row[200];
            std::snprintf(row, sizeof row, "%ux%ux%u in %ux%ux%u, thread %u %u %u, %s: %u instead of %u", c.grid[0], c.grid[1], c.grid[2], c.size[0], c.size[1], c.size[2], x, y, z,
                          kNames[k], t.stored.count(k) ? t.stored[k] : ~0u, want[k]);
            return row;
        }
    }
    return "";
}
bool uneven(const Case &c) { return c.grid[0] % c.size[0] || c.grid[1] % c.size[1] || c.grid[2] % c.size[2]; }

void values(struct ir3_compiler *ir3, const char *what, bool own_size, const char *name = "tell") {
    const Kernels k(name);
    const bool matrix = !std::strcmp(name, "matrix");
    std::string exact, plain, full;
    unsigned told_full = 0, edges = 0;
    for (const Case &c : kCases) for (uint32_t wide : {64u, 128u}) {
        nir_shader *e = k.lower(ir3, true, own_size ? &c.size : nullptr), *p = k.lower(ir3, false, own_size ? &c.size : nullptr);
        if (exact.empty()) exact = wrong(e, c, wide, true, true, matrix);
        if (full.empty()) full = wrong(e, c, wide, false, false, matrix);
        if (plain.empty()) plain = wrong(p, c, wide, false, true, matrix);
        edges += uneven(c);
        told_full += uneven(c) && !wrong(p, c, wide, true, true, matrix).empty();
        ralloc_free(e); ralloc_free(p);
    }
    for (const std::string &s : {exact, full, plain}) if (!s.empty()) std::printf("  %s\n", s.c_str());
    std::printf("%s\n", what);
    check("  every thread is told what an Apple GPU tells it", exact.empty());
    check("  the same shader without a grid: whole groups", full.empty());
    check("  the usual shader tells the full group, and that is wrong at every edge", plain.empty() && told_full == edges && edges);
}

// Each argument on its own: the two versions may differ exactly for those that asks_for_group() names, or a program would stay with the wrong one.
void arguments(struct ir3_compiler *ir3) {
    Kernels k("tell");
    AirEntryPointMeta one = *k.entry;
    k.entry = &one;
    const Case &c = kCases[0];
    unsigned asking = 0;
    bool ok = true;
    for (size_t n = 1; n < one.inputs.size(); ++n) {
        for (size_t m = 1; m < one.inputs.size(); ++m) one.inputs[m].unused = m != n;
        bool other = false;
        nir_shader *s[2] = {k.lower(ir3, false, nullptr), k.lower(ir3, true, nullptr)};
        for (uint32_t y = 0; y < c.grid[1]; ++y) for (uint32_t x = 0; x < c.grid[0]; ++x) {
            Thread t[2];
            for (int v = 0; v < 2; ++v) {
                t[v].size = c.size; t[v].wide = 8; t[v].base = c.grid; t[v].groups = {2, 2, 1};
                t[v].group = {x / c.size[0], y / c.size[1], 0}; t[v].local = {x % c.size[0], y % c.size[1], 0};
                t[v].run(s[v]);
            }
            other |= t[0].stored != t[1].stored;
        }
        for (nir_shader *v : s) ralloc_free(v);
        asking += other;
        if (other == asks_for_group(one.inputs[n].kind)) continue;
        ok = false;
        std::printf("  %s: the versions %s\n", one.inputs[n].arg_name.c_str(), other ? "differ" : "are the same");
    }
    check("exactly the arguments that differ are taken for a question about the group", ok && asking == 8);
}

void question() {
    const auto reads = [](const char *name) { uint32_t r = 7; const NmAirStatus s = nm_air_metallib_reads_group_layout((const uint8_t *)kGroupValues, kGroupValuesSize, name, &r); return s == NM_AIR_OK ? (int)r : -1; };
    check("a kernel that reads the size of its group needs its own version", reads("tell") == 1 && reads("only_size") == 1);
    check("places and the size asked for do not", reads("place") == 0 && reads("asked") == 0);
    check("an unknown name is an error", reads("nobody") == -1);
}

void compiled() {
    NmAirCompiler *c = nullptr;
    NEED(nm_air_compiler_create(0x44010000u, &c) == NM_AIR_OK);
    const auto make = [&](const char *name, uint32_t flags, NmAirCompiledShader &out, NmAirCacheKey &key) {
        NmAirCompileRequest r{};
        r.metallib_bytes = (const uint8_t *)kGroupValues; r.metallib_size = kGroupValuesSize; r.function_name = name;
        r.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | flags;
        NEED(nm_air_cache_compute_key(0x44010000u, &r, &key) == NM_AIR_OK);
        return nm_air_compile(c, &r, &out);
    };
    for (const char *name : {"tell", "only_size", "asked"}) {
        NmAirCompiledShader plain{}, exact{};
        NmAirCacheKey a{}, b{};
        const bool ok = make(name, 0, plain, a) == NM_AIR_OK && make(name, NM_AIR_FLAG_EXACT_GROUPS, exact, b) == NM_AIR_OK;
        const bool same = ok && plain.ir3_byte_count == exact.ir3_byte_count && !std::memcmp(plain.ir3_bytes, exact.ir3_bytes, plain.ir3_byte_count);
        std::printf("%s\n", name);
        check("  both versions compile and are kept apart in the cache", ok && std::memcmp(a.bytes, b.bytes, sizeof a.bytes));
        check("  they differ when the kernel reads its group, only then", same == !std::strcmp(name, "asked"));
        check("  the grid reaches the shader", ok && (same || (exact.reflection.cs_num_workgroups_constid != 0xFCu && exact.reflection.constlen_vec4s * 4u >= exact.reflection.cs_num_workgroups_constid + 7u)));
        nm_air_shader_free(&plain); nm_air_shader_free(&exact);
    }
    nm_air_compiler_destroy(c);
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
    values(ir3, "a group size that comes with the dispatch", false);
    values(ir3, "a group size the shader is compiled for", true);
    values(ir3, "SIMD groups of 32 threads, for simdgroup_matrix", false, "matrix");
    arguments(ir3);
    question();
    compiled();
    printf(failed ? "%d FAILED\n" : "all passed\n", failed);
    return failed != 0;
}
