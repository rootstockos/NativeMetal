// SPDX-License-Identifier: BSD-2-Clause-Patent
// One draw for a picture drawn opaque and then blended over itself (drawn_once.hpp). The shaders of drawn_once_fixture.hpp are lowered and run in a small
// NIR interpreter. The reference is written down from what an Adreno 810 does with the two draws (nm-gpubench one_for_two): every color is rounded to 8
// bits, then blended and rounded again.
//
//   clang++ -std=c++20 <the flags air-to-nir is built with> test_drawn_once.cpp <the other objects and Mesa libraries> && ./test_drawn_once
#include "../src/ir3_pipeline.cpp"

#include "air_to_nir/air_cache_cabi.h"
#include "air_to_nir/bitcode_reader.hpp"
#include "drawn_once_fixture.hpp"
#include "nir_constant_expressions.h"
#include "util/half_float.h"

#pragma clang diagnostic ignored "-Wunused-function"

#include <array>
#include <random>
#include <unordered_map>

namespace nm::air {
namespace {

int failed = 0;
void check(const char *what, bool ok) { std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what); failed += !ok; }
#define NEED(x) do { if (!(x)) { std::fprintf(stderr, "test_drawn_once.cpp:%d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

using Value = std::array<nir_const_value, NIR_MAX_VEC_COMPONENTS>;
using Halves = std::array<uint16_t, 4>;

struct Pixel {
    Halves texel{}, color{0x3c00, 0x3c00, 0x3c00, 0x3c00};
    uint32_t flags = 0;
    std::unordered_map<nir_def *, Value> values;
    std::array<float, 4> out{};
    bool stored = false;

    static void put(nir_const_value &v, unsigned bits, uint16_t half) { if (bits == 16) v.u16 = half; else v.f32 = _mesa_half_to_float(half); }
    void run(nir_intrinsic_instr *i, const std::unordered_map<uint32_t, std::string> &names) {
        Value v{};
        switch (i->intrinsic) {
            case nir_intrinsic_load_interpolated_input: {
                const auto n = names.find(nir_intrinsic_io_semantics(i).location);
                NEED(n != names.end());
                const bool color_in = n->second.find("9color_") != std::string::npos;
                for (unsigned c = 0; c < i->num_components; ++c) put(v[c], i->def.bit_size, color_in ? color[nir_intrinsic_component(i) + c] : 0x3800);
                break;
            }
            case nir_intrinsic_load_ubo: case nir_intrinsic_load_ssbo_ir3: case nir_intrinsic_load_ssbo: v[0].u32 = flags; break;
            case nir_intrinsic_store_output: {
                NEED(!stored && nir_src_bit_size(i->src[0]) == 32 && nir_intrinsic_write_mask(i) == 0xf && i->num_components == 4);
                for (unsigned c = 0; c < 4; ++c) out[c] = values.at(i->src[0].ssa)[c].f32;
                stored = true;
                return;
            }
            default: if (!nir_intrinsic_infos[i->intrinsic].has_dest) { std::fprintf(stderr, "no rule for %s\n", nir_intrinsic_infos[i->intrinsic].name); std::exit(1); }
        }
        values[&i->def] = v;
    }
    void run(nir_alu_instr *a) {
        const nir_op_info &info = nir_op_infos[a->op];
        Value in[NIR_MAX_VEC_COMPONENTS]{}, to{};
        nir_const_value *src[NIR_MAX_VEC_COMPONENTS];
        unsigned bits = nir_alu_type_get_type_size(info.output_type) ? 0 : a->def.bit_size;
        uint16_t poison = 0;
        for (unsigned s = 0; s < info.num_inputs; ++s) {
            const Value &from = values.at(a->src[s].src.ssa);
            for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(a, s); ++c) in[s][c] = from[a->src[s].swizzle[c]];
            if (!bits && !nir_alu_type_get_type_size(info.input_types[s])) bits = a->src[s].src.ssa->bit_size;
            src[s] = in[s].data();
        }
        nir_eval_const_opcode(a->op, to.data(), &poison, a->def.num_components, bits ? bits : 32, src, 0);
        values[&a->def] = to;
    }
    void run(nir_shader *s, const std::unordered_map<uint32_t, std::string> &names) {
        values.clear(); stored = false;
        nir_function_impl *impl = nir_shader_get_entrypoint(s);
        NEED(exec_list_length(&impl->body) == 1);
        nir_foreach_block (block, impl) nir_foreach_instr (instr, block) switch (instr->type) {
            case nir_instr_type_alu: run(nir_instr_as_alu(instr)); break;
            case nir_instr_type_intrinsic: run(nir_instr_as_intrinsic(instr), names); break;
            case nir_instr_type_tex: {
                nir_tex_instr *t = nir_instr_as_tex(instr); Value v{};
                for (unsigned c = 0; c < t->def.num_components && c < 4; ++c) put(v[c], t->def.bit_size, texel[c]);
                values[&t->def] = v;
                break;
            }
            case nir_instr_type_load_const: {
                nir_load_const_instr *c = nir_instr_as_load_const(instr); Value v{};
                for (unsigned k = 0; k < c->def.num_components; ++k) v[k] = c->value[k];
                values[&c->def] = v;
                break;
            }
            case nir_instr_type_undef: values[&nir_instr_as_undef(instr)->def] = {}; break;
            default: NEED(!"instruction");
        }
        NEED(stored);
    }
};

struct Shader {
    MtlbArchive archive;
    AirModule module;
    nir_shader *nir = nullptr;
    std::unordered_map<uint32_t, std::string> names;
    DrawnOnce once;
    bool made = false;
    size_t listed = 0;  // samplers written in the shader, used or not
    Shader(struct ir3_compiler *ir3, const char *name, uint32_t way = 0) {
        std::string err;
        NEED(parse_mtlb((const uint8_t *)kDrawnOnce, kDrawnOnceSize, false, archive, err));
        const MtlbFunctionEntry *f = archive.find_function(name);
        NEED(f && f->has_bitcode && parse_air_bitcode(f->bitcode_ptr, f->bitcode_size, module, err) && parse_air_metadata(module, err));
        const AirEntryPointMeta *entry = nullptr;
        for (const auto &e : module.entries) if (e.func_name == name) entry = &e;
        NEED(entry);
        LoweringOptions o;
        FuncConstBinding &k = o.func_constants[0];
        k.type = NM_AIR_FC_UINT32; k.size = 4; std::memcpy(k.data, &way, 4);
        NirBuildOutput b = lower_air_to_nir(ir3, module, *entry, o);
        if (b.status != NM_AIR_OK) std::fprintf(stderr, "%s\n", b.error_detail.c_str());
        NEED(b.status == NM_AIR_OK && b.nir);
        nir = b.nir;
        for (const auto &[slot, n] : b.meta.input_name_by_slot) names[slot] = n;
        NEED(run_frontend_nir_passes(nir, err, b.meta.has_imageblock_write, 0x44010000u, nullptr, false));
        struct ir3_shader_nir_options options{};
        ir3_finalize_nir(ir3, &options, nir);
        listed = b.meta.inline_samplers.size();
        made = lower_drawn_once(nir, names, b.meta.inline_samplers, once);
        nir_validate_shader(nir, "drawn once");
    }
    ~Shader() { ralloc_free(nir); }
};

// The two draws. `multiplied`: the second one's color is multiplied by its alpha.
uint32_t steps(double v) { return v >= 1.0 ? 255u : v > 0.0 ? (uint32_t)std::nearbyint(v * 255.0) : 0u; }
std::array<uint32_t, 4> two_draws(const Halves &texel, const Halves &color, bool multiplied) {
    std::array<uint32_t, 4> to{};
    double c[4];
    const auto half = [](double v) { return (double)_mesa_half_to_float(_mesa_float_to_half((float)v)); };  // the product of two halves is exact in float
    for (int k = 0; k < 4; ++k) c[k] = half((double)_mesa_half_to_float(texel[k]) * _mesa_half_to_float(color[k]));
    const uint32_t a = steps(c[3]);
    for (int k = 0; k < 3; ++k) {
        const uint32_t below = steps(c[k]), over = steps(multiplied ? half(c[k] * c[3]) : c[k]);
        to[k] = std::min(255u, (2u * (255u * over + below * (255u - a)) + 255u) / 510u);
    }
    to[3] = 255;
    return to;
}
bool same(const Pixel &p, const std::array<uint32_t, 4> &want) {
    for (int k = 0; k < 4; ++k) if (steps(p.out[k]) != want[k]) return false;
    return true;
}

void formula(struct ir3_compiler *ir3) {
    Shader plain(ir3, "second"), multiplied(ir3, "multiplied");
    check("a picture and one that a constant multiplies by its alpha can be drawn once", plain.made && multiplied.made);
    if (!plain.made || !multiplied.made) return;
    const auto unit = [](uint32_t v) { return _mesa_float_to_half((float)v / 255.0f); };
    unsigned wrong[3] = {};
    float nearest = 1.0f;
    for (uint32_t s = 0; s < 256; ++s) for (uint32_t a = 0; a < 256; ++a) for (unsigned way = 0; way < 3; ++way) {
        Pixel p;
        p.texel = {unit(s), unit(255 - s), unit(s * 7 % 256), unit(a)};
        p.flags = way == 2 ? 4 : 0;
        const Shader &shader = way ? multiplied : plain;
        p.run(shader.nir, shader.names);
        wrong[way] += !same(p, two_draws(p.texel, p.color, way == 2));
        for (int k = 0; k < 3; ++k) if (p.out[k] < 1.0f) { const float at = p.out[k] * 255.0f; nearest = std::min(nearest, std::fabs(at - std::floor(at) - 0.5f)); }
    }
    std::printf("  of 65536 colors and alphas wrong: %u, %u with the constant off, %u with it on; the closest to the middle between two steps: %.5f\n", wrong[0], wrong[1], wrong[2], nearest);
    check("every color with every alpha gives what the two draws give", !wrong[0] && !wrong[1] && !wrong[2]);
    check("no result is close to the middle between two steps", nearest > 0.0015f);

    // What the driver lets through: texels from 0 to 1, and any color that is a number, most of them from 0 to a little over 1.
    std::mt19937 rnd(5);
    unsigned bad = 0, off = 0;
    for (int n = 0; n < 200000; ++n) {
        Pixel p;
        for (uint16_t &v : p.texel) v = (uint16_t)(rnd() % 0x3c01);
        for (uint16_t &v : p.color) do v = (uint16_t)(rnd() % 8 ? rnd() % 0x3e00 : rnd()); while ((v & 0x7c00) == 0x7c00);
        if (n % 3) p.color = {0x3c00, 0x3c00, 0x3c00, 0x3c00};
        p.flags = n & 1 ? 4 : 0;
        p.run(multiplied.nir, multiplied.names);
        const auto want = two_draws(p.texel, p.color, n & 1);
        bad += !same(p, want);
        off += want[0] != 0 && want[0] != 255;
    }
    std::printf("  of 200000 others wrong: %u, neither black nor full: %u\n", bad, off);
    check("other values as well, also below 0 and above 1", !bad && off > 30000);
}

void numbers(struct ir3_compiler *ir3) {
    const Shader first(ir3, "first"), second(ir3, "second");
    check("the first draw's shader and the second's have the same number", first.made && second.made && first.once.color && first.once.color == second.once.color);
    check("only the first is opaque", first.once.opaque && !second.once.opaque);
    for (const char *name : {"multiplied", "multiplied_unless", "biased", "first_multiplied"}) {  // the last: by its alpha of 1, which is nothing
        const Shader s(ir3, name);
        std::printf("%s\n", name);
        check("  the same number", s.made && s.once.color == first.once.color && s.once.opaque == (std::strncmp(name, "first", 5) == 0));
    }
    const Shader glass(ir3, "glass");
    check("an alpha that is always one half is not opaque", glass.made && !glass.once.opaque);
    for (const char *name : {"darker", "swapped", "other_texture"}) {
        const Shader s(ir3, name);
        std::printf("%s\n", name);
        check("  a number of its own", s.made && s.once.color && s.once.color != first.once.color);
    }
    for (const char *name : {"other_place", "pixel_place", "with_sum", "with_constant", "drops", "reads_target", "two", "deep", "writes", "wide", "half_multiplied"}) {
        const Shader s(ir3, name);
        std::printf("%s\n", name);
        check("  refused", !s.made);
    }
}

// Two samplers are written in these shaders, as in QuartzCore's, and a constant says which one reads the picture: 0 the bound one, 1 and 2 those.
void samplers(struct ir3_compiler *ir3) {
    const Shader first(ir3, "first"), a(ir3, "first_picked"), b(ir3, "second_picked");
    std::printf("  written in the shaders: %zu and %zu\n", a.listed, b.listed);
    check("samplers written in the shader but not used are listed", a.listed == 2 && b.listed == 2 && !first.listed);
    check("they do not matter as long as the picture is read with the bound one", a.made && b.made && a.once.opaque && !b.once.opaque &&
          a.once.color == first.once.color && b.once.color == first.once.color);
    for (uint32_t way : {1u, 2u}) for (const char *name : {"first_picked", "second_picked"}) {
        const Shader s(ir3, name, way);
        std::printf("%s, sampler %u of the shader\n", name, way);
        check("  refused, what is bound says nothing about it", s.listed && !s.made);
    }
    const Shader alpha(ir3, "only_alpha_picked", 2);  // this alpha is no part of what both draws have to have the same
    check("only the alpha read with one of the shader's own", alpha.listed && alpha.made && alpha.once.color == first.once.color && !alpha.once.opaque);
}

void compiled() {
    NmAirCompiler *c = nullptr;
    NEED(nm_air_compiler_create(0x44010000u, &c) == NM_AIR_OK);
    const auto make = [&](const char *name, uint32_t flags, NmAirCompiledShader &out, NmAirCacheKey &key) {
        NmAirCompileRequest r{};
        r.metallib_bytes = (const uint8_t *)kDrawnOnce; r.metallib_size = kDrawnOnceSize; r.function_name = name;
        r.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | flags;
        NEED(nm_air_cache_compute_key(0x44010000u, &r, &key) == NM_AIR_OK);
        return nm_air_compile(c, &r, &out);
    };
    uint64_t number[2] = {};
    for (int k = 0; k < 2; ++k) {
        NmAirCompiledShader plain{}, once{};
        NmAirCacheKey a{}, b{};
        const char *name = k ? "second" : "first";
        const bool ok = make(name, 0, plain, a) == NM_AIR_OK && make(name, NM_AIR_FLAG_DRAWN_ONCE, once, b) == NM_AIR_OK;
        std::printf("%s\n", name);
        check("  both versions compile and are kept apart in the cache", ok && std::memcmp(a.bytes, b.bytes, sizeof a.bytes));
        number[k] = once.reflection.local_size[0] | (uint64_t)once.reflection.local_size[1] << 32;
        check("  the reflection says which draw it is, and the usual version says nothing", ((once.reflection.flags & NM_AIR_REFL_ONCE_OPAQUE) != 0) == !k &&
              !(plain.reflection.flags & NM_AIR_REFL_ONCE_OPAQUE) && !plain.reflection.local_size[0]);
        nm_air_shader_free(&plain); nm_air_shader_free(&once);
    }
    check("the number comes with the reflection", number[0] && number[0] == number[1]);
    NmAirCompiledShader none{};
    NmAirCacheKey key{};
    check("another kind of shader is an error, not a wrong picture", make("drops", NM_AIR_FLAG_DRAWN_ONCE, none, key) == NM_AIR_ERR_UNSUPPORTED_STAGE && !none.ir3_bytes);
    nm_air_shader_free(&none);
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
    numbers(ir3);
    samplers(ir3);
    formula(ir3);
    compiled();
    printf(failed ? "%d FAILED\n" : "all passed\n", failed);
    return failed != 0;
}
