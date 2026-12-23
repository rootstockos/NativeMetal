// SPDX-License-Identifier: BSD-2-Clause-Patent
// guard_null_raw_access(): random programs with raw loads, stores and atomics through real and nil pointers run in a small NIR interpreter, before and
// after the pass. Metal's rule is the reference: a nil access reads 0 and writes nothing. After the pass no access may fault any more, except loads
// that may be speculated at a uniform address, which the pass leaves to the preamble.
//
// condition_has_uniform_part(), used by mark_speculatable_global_const_loads() and hoist_uniform_if_const_loads(): programs that check a pointer before they
// read through it, in many ways and always together with something that differs per thread. No load may move above its check.
//
//   clang++ -std=c++20 <the flags air-to-nir is built with> test_raw_guard.cpp <the other objects and Mesa libraries> && ./test_raw_guard [ROUNDS [SEED]]
#include "../src/ir3_pipeline.cpp"

#include "nir_constant_expressions.h"

#pragma clang diagnostic ignored "-Wc99-designator"   // the optional arguments of nir_builder
#pragma clang diagnostic ignored "-Wunused-function"

#include <array>
#include <map>
#include <random>

namespace nm::air {
namespace {

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "test_raw_guard.cpp:%d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

constexpr uint64_t kBase = 0x200000000ull - 4 * 16;   // above 4 GiB, like every buffer of a program; the lower half of the first pointer is 0
constexpr unsigned kWords = 64, kRegions = 4;   // regions 0 and 1 are written, 2 is only read, 3 holds pointers
constexpr uint64_t region(unsigned r) { return kBase + r * 0x1000ull; }
constexpr uint64_t inside(unsigned r) { return region(r) + 4 * 16; }   // where a program's pointer points: there are words before it, too

using Value = std::array<nir_const_value, NIR_MAX_VEC_COMPONENTS>;

struct Machine {
    std::array<std::array<uint32_t, kWords>, kRegions> memory{};
    std::vector<uint64_t> inputs;
    uint32_t invocation = 0;
    std::map<unsigned, uint32_t> output;
    unsigned faults = 0, allowed = 0;

    std::map<nir_def *, Value> values;

    uint32_t *word(uint64_t address) {
        for (unsigned r = 0; r < kRegions; ++r) {
            if (address >= region(r) && address < region(r) + 4 * kWords) return &memory[r][(address - region(r)) / 4];
        }
        return nullptr;
    }
    uint64_t u(const nir_src &src, unsigned c = 0) {
        CHECK(values.count(src.ssa));
        const nir_const_value v = values[src.ssa][c];
        switch (src.ssa->bit_size) { case 1: return v.b; case 32: return v.u32; case 64: return v.u64; default: CHECK(!"bit size"); return 0; }
    }
    void raw(nir_intrinsic_instr *i, uint64_t address, unsigned words) {
        for (unsigned w = 0; w < words; ++w) if (!word(address + 4 * w)) {
            const bool load = i->intrinsic == nir_intrinsic_load_global;
            if (load && (nir_intrinsic_access(i) & ACCESS_CAN_SPECULATE) && !i->src[0].ssa->divergent) ++allowed; else ++faults;
            return;
        }
    }
    void run(nir_intrinsic_instr *i) {
        Value v{};
        switch (i->intrinsic) {
            case nir_intrinsic_load_ubo: v[0].u64 = inputs.at(u(i->src[1]) / 8); break;
            case nir_intrinsic_load_local_invocation_index: v[0].u32 = invocation; break;
            case nir_intrinsic_load_ssbo: v[0].u32 = memory[0].at(u(i->src[1]) / 4); break;   // the same memory as region 0
            case nir_intrinsic_store_ssbo: output[(unsigned)u(i->src[2])] = (uint32_t)u(i->src[0]); return;
            case nir_intrinsic_load_global: {
                const uint64_t a = u(i->src[0]); const unsigned n = i->def.num_components, wide = i->def.bit_size / 32;
                raw(i, a, n * wide);
                for (unsigned c = 0; c < n; ++c) {
                    uint32_t *lo = word(a + 4 * wide * c), *hi = wide == 2 ? word(a + 8 * c + 4) : nullptr;
                    if (wide == 2) v[c].u64 = (lo ? *lo : 0u) | (uint64_t)(hi ? *hi : 0u) << 32; else v[c].u32 = lo ? *lo : 0u;
                }
                break;
            }
            case nir_intrinsic_store_global: {
                const uint64_t a = u(i->src[1]); raw(i, a, i->num_components);
                for (unsigned c = 0; c < i->num_components; ++c) if (uint32_t *w = word(a + 4 * c)) *w = (uint32_t)u(i->src[0], c);
                return;
            }
            case nir_intrinsic_global_atomic:
            case nir_intrinsic_global_atomic_swap: {
                const uint64_t a = u(i->src[0]); raw(i, a, 1);
                if (uint32_t *w = word(a)) {
                    v[0].u32 = *w;
                    if (i->intrinsic == nir_intrinsic_global_atomic) *w += (uint32_t)u(i->src[1]);
                    else if (*w == (uint32_t)u(i->src[1])) *w = (uint32_t)u(i->src[2]);
                }
                break;
            }
            default: std::fprintf(stderr, "no rule for %s\n", nir_intrinsic_infos[i->intrinsic].name); std::exit(1);
        }
        values[&i->def] = v;
    }
    void run(nir_block *block, nir_block *from) {
        std::vector<std::pair<nir_def *, Value>> phis;
        nir_foreach_phi (phi, block) nir_foreach_phi_src (src, phi) if (src->pred == from) phis.push_back({&phi->def, values.at(src->src.ssa)});
        for (auto &p : phis) values[p.first] = p.second;
        nir_foreach_instr (instr, block) run(instr);
    }
    // What the preamble does with a load it takes: the address is worked out wherever the load stands. False if that needs a phi.
    bool work_out(nir_def *d) {
        if (values.count(d)) return true;
        nir_instr *instr = nir_def_instr(d);
        if (instr->type == nir_instr_type_phi) return false;
        const bool all = nir_foreach_src(instr, [](nir_src *src, void *me) { return ((Machine *)me)->work_out(src->ssa); }, this);
        if (all) run(instr);
        return all;
    }
    void run(nir_instr *instr) {
        switch (instr->type) {
            case nir_instr_type_phi: break;
            case nir_instr_type_load_const: {
                nir_load_const_instr *c = nir_instr_as_load_const(instr); Value v{};
                for (unsigned k = 0; k < c->def.num_components; ++k) v[k] = c->value[k];
                values[&c->def] = v; break;
            }
            case nir_instr_type_undef: {   // never 0, so that a result that should be 0 and is undefined shows
                nir_undef_instr *n = nir_instr_as_undef(instr); Value v{};
                for (unsigned k = 0; k < n->def.num_components; ++k) v[k].u64 = 0xdeadbeefdeadbeefull;
                values[&n->def] = v; break;
            }
            case nir_instr_type_intrinsic: run(nir_instr_as_intrinsic(instr)); break;
            case nir_instr_type_alu: {
                nir_alu_instr *a = nir_instr_as_alu(instr); const nir_op_info &info = nir_op_infos[a->op];
                Value in[NIR_MAX_VEC_COMPONENTS]{}, out{}; nir_const_value *src[NIR_MAX_VEC_COMPONENTS]; unsigned bits = 0; uint16_t poison = 0;
                if (!nir_alu_type_get_type_size(info.output_type)) bits = a->def.bit_size;
                for (unsigned s = 0; s < info.num_inputs; ++s) {
                    CHECK(values.count(a->src[s].src.ssa));
                    for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(a, s); ++c) in[s][c] = values[a->src[s].src.ssa][a->src[s].swizzle[c]];
                    if (!bits && !nir_alu_type_get_type_size(info.input_types[s])) bits = a->src[s].src.ssa->bit_size;
                    src[s] = in[s].data();
                }
                nir_eval_const_opcode(a->op, out.data(), &poison, a->def.num_components, bits ? bits : 32, src, 0);
                values[&a->def] = out; break;
            }
            default: CHECK(!"instruction");
        }
    }
    nir_block *run(struct exec_list *list, nir_block *from) {
        foreach_list_typed (nir_cf_node, node, node, list) {
            if (node->type == nir_cf_node_block) { run(nir_cf_node_as_block(node), from); from = nir_cf_node_as_block(node); }
            else { CHECK(node->type == nir_cf_node_if); nir_if *n = nir_cf_node_as_if(node); from = run(u(n->condition) ? &n->then_list : &n->else_list, from); }
        }
        return from;
    }
    void run(nir_shader *s) { values.clear(); run(&nir_shader_get_entrypoint(s)->body, nullptr); }
};

struct Program {
    std::mt19937 rng;
    nir_builder b{};
    std::vector<nir_def *> words;
    struct Pointer { nir_def *def; unsigned region; };   // the region it points into when it is not nil
    std::vector<Pointer> pointers;
    std::vector<uint64_t> inputs;
    unsigned accesses = 0;

    unsigned pick(unsigned n) { return rng() % n; }
    nir_def *word() { return words[pick((unsigned)words.size())]; }
    // Up to 15 words before the pointer or 40 behind it, written in one of the ways shaders write it.
    nir_def *address(const Pointer &p, unsigned align = 1) {
        nir_def *index = nir_iand_imm(&b, word(), 15 & ~(align - 1)), *a = p.def;
        switch (pick(5)) {
            case 0: return nir_iadd_imm(&b, a, 4 * (pick(40) & ~(align - 1)));
            case 1: return nir_iadd(&b, a, nir_u2u64(&b, nir_imul_imm(&b, index, 4)));
            case 2: return nir_iadd_imm(&b, nir_iadd(&b, nir_ishl_imm(&b, nir_i2i64(&b, index), 2), a), 4 * (pick(16) & ~(align - 1)));
            case 3: return nir_iadd(&b, a, nir_i2i64(&b, nir_ineg(&b, nir_imul_imm(&b, index, 4))));   // a negative index: below 0 for nil
            default: return a;
        }
    }
    void access() {
        const Pointer p = pointers[pick((unsigned)pointers.size())];
        ++accesses;
        if (p.region >= 2 || pick(3) == 0) {
            const unsigned acc = p.region < 2 ? 0u : pick(3) == 0 ? 0u : (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | (pick(2) ? ACCESS_CAN_SPECULATE : 0u));
            if (p.region == 3) {
                nir_def *q = nir_load_global(&b, 1, 64, address(p, 2), .access = (gl_access_qualifier)acc, .align_mul = 8);
                pointers.push_back({q, 2});
            } else {
                const unsigned n = 1 + pick(4);
                nir_def *v = nir_load_global(&b, n, 32, address(p), .access = (gl_access_qualifier)acc, .align_mul = 4);
                words.push_back(nir_channel(&b, v, pick(n)));
            }
        } else if (pick(3)) {
            nir_def *v = pick(2) ? word() : nir_vec2(&b, word(), word());
            nir_store_global(&b, v, address(p), .align_mul = 4);
        } else if (pick(2)) {
            nir_def *r = nir_global_atomic(&b, 32, address(p), word(), .atomic_op = nir_atomic_op_iadd);
            if (pick(2)) words.push_back(r);
        } else {
            words.push_back(nir_global_atomic_swap(&b, 32, address(p), word(), word(), .atomic_op = nir_atomic_op_cmpxchg));
        }
    }
    void body(unsigned steps, int depth) {
        for (unsigned i = 0; i < steps; ++i) switch (pick(10)) {
            case 0: words.push_back(pick(2) ? nir_iadd(&b, word(), word()) : nir_ixor(&b, word(), word())); break;
            case 1: words.push_back(nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 4 * pick(kWords)), .align_mul = 4)); break;
            case 2: if (depth < 2) {
                const size_t w = words.size(), p = pointers.size();
                nir_if *n = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, word(), 1), 0));
                body(1 + pick(6), depth + 1); nir_def *in = words.back(); const bool grew = words.size() > w;
                words.resize(w); pointers.resize(p);
                nir_def *other = word();
                nir_pop_if(&b, n);
                if (grew) words.push_back(nir_if_phi(&b, in, other));
                break;
            } [[fallthrough]];
            default: access(); break;
        }
    }
    explicit Program(unsigned seed) : rng(seed) {
        static const nir_shader_compiler_options options{};
        b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, "random");
        for (unsigned k = 0; k < 5; ++k) {
            const unsigned r = k < 4 ? k : pick(kRegions);
            inputs.push_back(pick(3) ? inside(r) : 0u);
            pointers.push_back({nir_load_ubo(&b, 1, 64, nir_imm_int(&b, 1), nir_imm_int(&b, 8 * k), .align_mul = 8, .range = ~0u), r});
        }
        words = {nir_load_local_invocation_index(&b), nir_imm_int(&b, 7), nir_imm_int(&b, 0x12345678)};
        if (pick(2)) pointers.push_back({nir_bcsel(&b, nir_ieq_imm(&b, words[0], 1), pointers[0].def, nir_imm_int64(&b, 0)), 0});   // nil for some threads
        body(6 + pick(30), 0);
        for (unsigned k = 0; k < words.size(); ++k) nir_store_ssbo(&b, words[k], nir_imm_int(&b, 2), nir_imm_int(&b, 4 * k), .align_mul = 4);
        nir_validate_shader(b.shader, "random program");
    }
    Machine start(uint32_t invocation) {
        Machine m; m.inputs = inputs; m.invocation = invocation; std::mt19937 r(invocation + 1);
        for (auto &reg : m.memory) for (auto &w : reg) w = r();
        for (unsigned k = 0; k < kWords; k += 2) { const uint64_t p = r() % 3 ? inside(2) : 0u; m.memory[3][k] = (uint32_t)p; m.memory[3][k + 1] = (uint32_t)(p >> 32); }
        return m;
    }
};

unsigned ifs(nir_shader *s) {
    unsigned n = 0;
    nir_foreach_function_impl (impl, s) nir_foreach_block (block, impl) if (nir_block_get_following_if(block)) ++n;
    return n;
}

// Four words of a structure, then a store to it: one `if`, and nothing is left outside it.
void one_if_for_one_pointer() {
    static const nir_shader_compiler_options options{};
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, "structure");
    nir_def *p = nir_load_ubo(&b, 1, 64, nir_imm_int(&b, 1), nir_imm_int(&b, 0), .align_mul = 8, .range = ~0u);
    nir_def *id = nir_load_local_invocation_index(&b);
    nir_def *own = nir_iadd(&b, p, nir_u2u64(&b, nir_imul_imm(&b, id, 32)));
    std::vector<nir_def *> v;
    for (unsigned k = 0; k < 4; ++k) v.push_back(nir_load_global(&b, 1, 32, nir_iadd_imm(&b, own, 4 * k), .align_mul = 4));
    nir_store_global(&b, id, nir_iadd_imm(&b, own, 16), .align_mul = 4);
    for (unsigned k = 0; k < 4; ++k) nir_store_ssbo(&b, v[k], nir_imm_int(&b, 2), nir_imm_int(&b, 4 * k), .align_mul = 4);
    guard_null_raw_access(b.shader);
    nir_validate_shader(b.shader, "structure");
    CHECK(ifs(b.shader) == 1);
    ralloc_free(b.shader);
}

// A load that may be speculated at a uniform address stays in its place; the same load at an address of the thread's own does not.
void preamble_loads_stay() {
    static const nir_shader_compiler_options options{};
    const auto spec = (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);
    for (int own = 0; own < 2; ++own) {
        nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, "preamble");
        nir_def *p = nir_load_ubo(&b, 1, 64, nir_imm_int(&b, 1), nir_imm_int(&b, 0), .align_mul = 8, .range = ~0u);
        if (own) p = nir_iadd(&b, p, nir_u2u64(&b, nir_load_local_invocation_index(&b)));
        nir_store_ssbo(&b, nir_load_global(&b, 1, 32, p, .access = spec, .align_mul = 4), nir_imm_int(&b, 2), nir_imm_int(&b, 0), .align_mul = 4);
        guard_null_raw_access(b.shader);
        CHECK(ifs(b.shader) == (unsigned)own);
        ralloc_free(b.shader);
    }
}

constexpr auto kConstant = (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

// Pointer 0 is never nil. The others can be, and every read through them stands below a check.
struct Checked {
    std::mt19937 rng;
    nir_builder b{};
    std::vector<uint64_t> inputs;
    std::vector<nir_def *> pointers;
    std::vector<nir_intrinsic_instr *> free;   // below a condition that says nothing about a pointer: these have to move
    nir_def *id = nullptr, *flag = nullptr, *index = nullptr;
    unsigned results = 0;

    unsigned pick(unsigned n) { return rng() % n; }
    nir_def *own() {   // differs per thread; now and then against a limit that does not
        nir_def *v = nir_ixor(&b, id, nir_imm_int(&b, pick(4)));
        return pick(2) ? nir_ult(&b, v, pick(2) ? index : nir_imm_int(&b, 1 + pick(3))) : nir_ine_imm(&b, nir_iand_imm(&b, v, 1 + pick(2)), 0);
    }
    nir_def *phi(nir_def *c, nir_def *yes) {   // c && yes
        nir_if *n = nir_push_if(&b, c);
        nir_def *in = pick(2) ? nir_iand(&b, yes, nir_ine_imm(&b, id, 9)) : yes;
        nir_push_else(&b, n);
        nir_def *no = nir_imm_false(&b);
        nir_pop_if(&b, n);
        return nir_if_phi(&b, in, no);
    }
    nir_def *both(nir_def *u, nir_def *x) {
        switch (pick(11)) {
            case 0: return nir_iand(&b, u, x);
            case 1: return nir_inot(&b, nir_ior(&b, nir_inot(&b, u), nir_inot(&b, x)));
            case 2: return nir_bcsel(&b, u, x, nir_imm_false(&b));
            case 3: return nir_bcsel(&b, x, u, nir_imm_false(&b));
            case 4: return phi(u, x);
            case 5: return phi(x, u);
            case 6: return nir_ine_imm(&b, nir_iand(&b, nir_b2i32(&b, u), nir_b2i32(&b, x)), 0);
            case 7: return nir_iand(&b, own(), nir_iand(&b, x, u));
            case 8: return nir_ine_imm(&b, nir_b2i32(&b, nir_iand(&b, u, x)), 0);
            case 9: return nir_ieq(&b, nir_iand(&b, u, x), nir_ult_imm(&b, id, 100));   // the second one is true for every thread
            default: return nir_ieq(&b, nir_ior(&b, nir_inot(&b, u), nir_inot(&b, x)), nir_imm_false(&b));
        }
    }
    void load(nir_def *p, bool moves) {
        nir_def *a = pick(3) ? nir_iadd_imm(&b, p, 4 * pick(16)) : nir_iadd_imm(&b, nir_iadd(&b, p, nir_u2u64(&b, nir_ishl_imm(&b, index, 2))), 4 * pick(8));
        nir_def *v = nir_load_global(&b, 1 + pick(4), 32, a, .access = kConstant, .align_mul = 4);
        if (moves) free.push_back(nir_def_as_intrinsic(v));
        nir_store_ssbo(&b, nir_channel(&b, v, 0), nir_imm_int(&b, 2), nir_imm_int(&b, 4 * results++), .align_mul = 4);
    }
    void below(nir_def *p, bool moves, int depth) {   // more conditions, of both kinds, between the check and the read
        for (unsigned n = 1 + pick(2); n--;) load(p, moves);
        if (depth == 2 || !pick(3)) return;
        const bool same = pick(2);
        nir_if *n = nir_push_if(&b, same ? flag : own());
        below(p, moves && !same, depth + 1);
        nir_pop_if(&b, n);
    }
    explicit Checked(unsigned seed) : rng(seed) {
        static const nir_shader_compiler_options options{};
        b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, "checked");
        for (unsigned k = 0; k < 4; ++k) inputs.push_back(k == 0 || pick(2) ? inside(2) : 0u);
        inputs.push_back(pick(2)); inputs.push_back(pick(4));
        auto input = [&](unsigned k) { return nir_load_ubo(&b, 1, 64, nir_imm_int(&b, 1), nir_imm_int(&b, 8 * k), .align_mul = 8, .range = ~0u); };
        for (unsigned k = 0; k < 4; ++k) pointers.push_back(input(k));
        flag = nir_ine_imm(&b, input(4), 0); index = nir_u2u32(&b, input(5)); id = nir_load_local_invocation_index(&b);
        for (unsigned k = 0, n = 2 + pick(4); k < n; ++k) {
            const unsigned which = pick(4); nir_def *p = pointers[which];
            if (!which) { nir_if *i = nir_push_if(&b, own()); below(p, true, 0); nir_pop_if(&b, i); continue; }
            nir_def *u = pick(2) ? nir_ine_imm(&b, p, 0) : nir_ine_imm(&b, nir_unpack_64_2x32_split_y(&b, p), 0);
            nir_if *outer = pick(4) ? nullptr : nir_push_if(&b, own());
            nir_def *c = both(u, own());
            const bool turned = pick(3) == 0;
            nir_if *i = nir_push_if(&b, turned ? nir_inot(&b, c) : c);
            if (turned) nir_push_else(&b, i);
            below(p, false, 0);
            nir_pop_if(&b, i);
            if (outer) nir_pop_if(&b, outer);
        }
        nir_validate_shader(b.shader, "checked program");
    }
    Machine start(uint32_t invocation) {
        Machine m; m.inputs = inputs; m.invocation = invocation; std::mt19937 r(7);
        for (auto &reg : m.memory) for (auto &w : reg) w = r();
        return m;
    }
};

// Returns how many loads the preamble may take from below a condition.
unsigned checked_program(unsigned seed) {
    Checked p(seed);
    nir_shader *s = p.b.shader;
    std::array<Machine, 4> before;
    nir_divergence_analysis(s);
    for (unsigned t = 0; t < 4; ++t) { before[t] = p.start(t); before[t].run(s); CHECK(!before[t].faults && !before[t].allowed); }
    mark_speculatable_global_const_loads(s);
    for (nir_intrinsic_instr *i : p.free) if (!(nir_intrinsic_access(i) & ACCESS_CAN_SPECULATE)) { std::fprintf(stderr, "seed %u: a load stays that could move\n", seed); std::exit(1); }
    hoist_uniform_if_const_loads(s, seed % 4 != 0);
    nir_validate_shader(s, "after hoisting");
    mark_speculatable_global_const_loads(s);
    nir_divergence_analysis(s);
    unsigned moved = 0;
    for (unsigned t = 0; t < 4; ++t) {
        Machine m = p.start(t); m.run(s);
        const bool same = m.output == before[t].output; bool nil = m.faults || m.allowed;
        nir_foreach_function_impl (impl, s) nir_foreach_block (block, impl) nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic) continue;
            nir_intrinsic_instr *i = nir_instr_as_intrinsic(instr);
            if (i->intrinsic != nir_intrinsic_load_global || !(nir_intrinsic_access(i) & ACCESS_CAN_SPECULATE) || i->src[0].ssa->divergent) continue;
            if (!m.work_out(i->src[0].ssa)) continue;
            if (!m.word(m.u(i->src[0]))) nil = true;
            if (block->cf_node.parent->type != nir_cf_node_function) ++moved;
        }
        if (nil || !same) {
            std::fprintf(stderr, "seed %u thread %u: %s, results %s\n", seed, t, nil ? "a load through nil above its check" : "no load through nil", same ? "same" : "DIFFERENT");
            std::exit(1);
        }
    }
    ralloc_free(s);
    return moved / 4;
}

}  // namespace
}  // namespace nm::air

int main(int argc, char **argv) {
    using namespace nm::air;
    glsl_type_singleton_init_or_ref();
    const unsigned rounds = argc > 1 ? (unsigned)std::atoi(argv[1]) : 20000u, first = argc > 2 ? (unsigned)std::atoi(argv[2]) : 1u;
    one_if_for_one_pointer();
    preamble_loads_stay();
    unsigned long long moved = 0;
    for (unsigned n = 0; n < rounds; ++n) moved += checked_program(first + n);
    std::printf("PASS: %u programs with null checks, %llu loads moved, none above its check\n", rounds, moved);
    unsigned long long accesses = 0, groups = 0, faults = 0, allowed = 0;
    for (unsigned n = 0; n < rounds; ++n) {
        Program p(first + n);
        accesses += p.accesses;
        std::array<Machine, 3> before, after;
        nir_divergence_analysis(p.b.shader);
        for (unsigned t = 0; t < 3; ++t) { before[t] = p.start(t); before[t].run(p.b.shader); faults += before[t].faults; }
        const unsigned had = ifs(p.b.shader);
        guard_null_raw_access(p.b.shader);
        nir_validate_shader(p.b.shader, "guarded");
        groups += ifs(p.b.shader) - had;
        nir_divergence_analysis(p.b.shader);
        for (unsigned t = 0; t < 3; ++t) {
            after[t] = p.start(t); after[t].run(p.b.shader); allowed += after[t].allowed;
            if (after[t].faults || after[t].memory != before[t].memory || after[t].output != before[t].output) {
                std::fprintf(stderr, "seed %u thread %u: %u faults left, memory %s, results %s\n", first + n, t, after[t].faults,
                             after[t].memory == before[t].memory ? "same" : "DIFFERENT", after[t].output == before[t].output ? "same" : "DIFFERENT");
                return 1;
            }
        }
        ralloc_free(p.b.shader);
    }
    CHECK(faults > rounds / 10 && groups < accesses);
    std::printf("PASS: %u random programs, %llu raw accesses in %llu ifs; %llu faults before, none after but %llu speculated uniform loads\n", rounds, accesses, groups,
                faults, allowed);
    glsl_type_singleton_decref();
}
