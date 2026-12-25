// SPDX-License-Identifier: BSD-2-Clause-Patent
// A picture that is drawn opaque and then blended over itself: one draw that gives what the two give (NM_AIR_FLAG_DRAWN_ONCE). The first shader puts out
// (L, 1), the second (S, a), blended ONE / ONE_MINUS_SRC_ALPHA. S is L, or L times a where a constant says that the picture is not premultiplied. In a
// target with 8 bits per channel the first draw leaves l = round(255 L), and the second makes round(s + l (255 - A) / 255) of it, with s = round(255 S) and
// A = round(255 a). So the one shader puts out (255 s + l (255 - A)) / 65025 and alpha 1. No such value is halfway between two steps of the target: the
// nearest one is 1/510 of a step away.
// That the second draw's color is rounded to 8 bits before it is blended is how the Adreno 810 behaves (nm-gpubench one_for_two), not a rule of Metal.
//
// The one shader is made of the second one, which has L in it as well. To know that it is the L of the first shader, each gets a number made from
// everything that L depends on. The rest is a matter of what is bound. So L has to be read with a bound sampler, not with one written in the shader: the
// driver looks at the bound one. That it is so is seen here, at the texture instruction; the reflection's list of inline samplers does not say it, because
// it has those of the ways not taken as well. QuartzCore's shader has two in every variant and reads the picture with the bound one.
#pragma once

#include "air_to_nir_internal.hpp"

#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace nm::air {

struct DrawnOnce {
    uint64_t color = 0;   // two shaders with the same number have the same L, if they read the same texture with the same sampler at the same place
    bool opaque = false;  // alpha is always 1: this is the first one
};

class DrawnOnceColor {
public:
    DrawnOnceColor(const std::unordered_map<uint32_t, std::string> &names, const std::vector<NmAirInlineSamplerInfo> &inlines) : names_(names), inlines_(inlines) {}
    uint64_t of(nir_scalar s) {
        s = nir_scalar_chase_movs(s);
        const auto key = std::make_pair((const nir_def *)s.def, s.comp);
        const auto known = seen_.find(key);
        return known != seen_.end() ? known->second : seen_[key] = look(s);
    }
    bool ok() const { return ok_; }

private:
    const std::unordered_map<uint32_t, std::string> &names_;
    const std::vector<NmAirInlineSamplerInfo> &inlines_;
    std::map<std::pair<const nir_def *, unsigned>, uint64_t> seen_;
    bool ok_ = true;

    static uint64_t mix(uint64_t h, uint64_t v) {
        h = (h ^ v) * 0x9e3779b97f4a7c15ull;
        h = (h ^ (h >> 32)) * 0xd6e8feb86659fd93ull;
        return h ^ (h >> 32);
    }
    uint64_t no() { ok_ = false; return 0; }
    uint64_t all(uint64_t h, nir_def *d) {
        for (unsigned c = 0; c < d->num_components; ++c) h = mix(h, of(nir_get_scalar(d, c)));
        return h;
    }
    uint64_t look(nir_scalar s) {
        nir_instr *from = nir_def_instr(s.def);
        uint64_t h = mix(mix(from->type + 1u, s.def->bit_size), s.comp);
        switch (from->type) {
            case nir_instr_type_load_const: return mix(mix(1u, s.def->bit_size), nir_scalar_as_uint(s));
            case nir_instr_type_alu: return alu(s);
            case nir_instr_type_tex: return texture(h, nir_instr_as_tex(from));
            case nir_instr_type_intrinsic: return intrinsic(h, nir_instr_as_intrinsic(from));
            default: return no();
        }
    }
    uint64_t alu(nir_scalar s) {
        nir_alu_instr *a = nir_instr_as_alu(nir_def_instr(s.def));
        const nir_op_info &info = nir_op_infos[a->op];
        // A sum may become one instruction with the product before it, or not, in each of the two shaders for itself; then the last bit differs.
        if (info.output_size || a->op == nir_op_fadd || a->op == nir_op_fsub || std::strstr(info.name, "fma")) return no();
        for (unsigned i = 0; i < info.num_inputs; ++i) if (info.input_sizes[i]) return no();
        uint64_t in[NIR_ALU_MAX_INPUTS] = {}, h = mix(mix(2u, a->op), s.def->bit_size);
        if (info.num_inputs > NIR_ALU_MAX_INPUTS) return no();
        for (unsigned i = 0; i < info.num_inputs; ++i) in[i] = of(nir_scalar_chase_alu_src(s, i));
        if ((info.algebraic_properties & NIR_OP_IS_2SRC_COMMUTATIVE) && in[0] > in[1]) std::swap(in[0], in[1]);
        for (unsigned i = 0; i < info.num_inputs; ++i) h = mix(h, in[i]);
        return h;
    }
    bool bound_sampler(nir_tex_instr *t) const {
        const int at = nir_tex_instr_src_index(t, nir_tex_src_sampler_handle);
        nir_instr *from = at < 0 ? nullptr : nir_def_instr(t->src[at].src.ssa);
        if (!from || from->type != nir_instr_type_intrinsic) return false;
        nir_intrinsic_instr *handle = nir_instr_as_intrinsic(from);
        if (handle->intrinsic != nir_intrinsic_bindless_resource_ir3 || !nir_src_is_const(handle->src[0])) return false;
        for (const NmAirInlineSamplerInfo &s : inlines_) if (s.desc_slot == nir_src_as_uint(handle->src[0])) return false;
        return true;
    }
    uint64_t texture(uint64_t h, nir_tex_instr *t) {
        if ((t->op != nir_texop_tex && t->op != nir_texop_txb) || t->is_sparse || t->is_shadow || !bound_sampler(t)) return no();
        // The level's bias is left out: it changes nothing where there is one level and one filter for both ways, and the driver asks for that.
        h = mix(mix(mix(h, t->sampler_dim), t->dest_type), t->is_array);
        h = mix(mix(h, t->texture_index), t->sampler_index);
        for (unsigned i = 0; i < t->num_srcs; ++i) {
            if (t->src[i].src_type == nir_tex_src_bias) continue;
            h = all(mix(h, t->src[i].src_type), t->src[i].src.ssa);
        }
        return h;
    }
    uint64_t intrinsic(uint64_t h, nir_intrinsic_instr *i) {
        h = mix(h, i->intrinsic);
        switch (i->intrinsic) {
            case nir_intrinsic_load_barycentric_pixel: return mix(h, nir_intrinsic_interp_mode(i));
            case nir_intrinsic_load_interpolated_input: {
                // The names are those of QuartzCore's vertex outputs; they are a part of the linkage. The driver compares these two of the vertices.
                const auto n = names_.find(nir_intrinsic_io_semantics(i).location);
                if (n == names_.end() || n->second.compare(0, 10, "generated(") != 0 ||
                    (n->second.find("texcoord0A_") == std::string::npos && n->second.find("9color_") == std::string::npos)) return no();
                for (char c : n->second) h = mix(h, (uint8_t)c);
                h = mix(h, nir_intrinsic_component(i));
                break;
            }
            case nir_intrinsic_bindless_resource_ir3: h = mix(h, nir_intrinsic_desc_set(i)); break;
            default: return no();
        }
        for (unsigned s = 0; s < nir_intrinsic_infos[i->intrinsic].num_srcs; ++s) h = all(mix(h, s), i->src[s].ssa);
        return h;
    }
};

inline bool is_product(nir_scalar s, nir_scalar x, nir_scalar y) {
    if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_fmul) return false;
    const nir_scalar in[2] = {nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0)), nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1))};
    return (nir_scalar_equal(in[0], x) && nir_scalar_equal(in[1], y)) || (nir_scalar_equal(in[0], y) && nir_scalar_equal(in[1], x));
}

// Makes the one shader of the second, or of the first, and says which it was. Runs on the finished NIR of a fragment shader. False: it is another kind
// of shader, and `nir` is as it was.
inline bool lower_drawn_once(nir_shader *nir, const std::unordered_map<uint32_t, std::string> &names, const std::vector<NmAirInlineSamplerInfo> &inlines, DrawnOnce &out) {
    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    if (nir->info.stage != MESA_SHADER_FRAGMENT || !impl || nir_start_block(impl) != nir_impl_last_block(impl)) return false;  // everything is always done
    nir_scalar to[4] = {};
    nir_intrinsic_instr *store = nullptr;
    std::vector<nir_instr *> old;
    nir_foreach_instr (instr, nir_start_block(impl)) {
        if (instr->type != nir_instr_type_intrinsic) continue;
        nir_intrinsic_instr *i = nir_instr_as_intrinsic(instr);
        if (i->intrinsic != nir_intrinsic_store_output) {
            if (!(nir_intrinsic_infos[i->intrinsic].flags & NIR_INTRINSIC_CAN_ELIMINATE)) return false;  // it does something else as well
            continue;
        }
        const nir_io_semantics io = nir_intrinsic_io_semantics(i);
        if ((io.location != FRAG_RESULT_DATA0 && io.location != FRAG_RESULT_COLOR) || io.dual_source_blend_index || nir_src_bit_size(i->src[0]) != 16u ||
            nir_alu_type_get_base_type(nir_intrinsic_src_type(i)) != nir_type_float || (store && nir_intrinsic_base(store) != nir_intrinsic_base(i))) return false;
        for (unsigned c = 0; c < i->num_components; ++c) {
            if (!(nir_intrinsic_write_mask(i) >> c & 1u)) continue;
            const unsigned k = nir_intrinsic_component(i) + c;
            if (k > 3u || to[k].def) return false;
            to[k] = nir_get_scalar(i->src[0].ssa, c);
        }
        store = i;
        old.push_back(instr);
    }
    if (!store || !to[0].def || !to[1].def || !to[2].def || !to[3].def) return false;
    DrawnOnce found;
    const nir_scalar alpha = nir_scalar_chase_movs(to[3]);
    found.opaque = nir_scalar_is_const(alpha) && nir_scalar_as_float(alpha) == 1.0;
    DrawnOnceColor color(names, inlines);
    nir_scalar below[3];
    for (unsigned c = 0; c < 3u; ++c) {
        below[c] = nir_scalar_chase_movs(to[c]);
        if (!found.opaque && nir_scalar_is_alu(below[c]) && nir_scalar_alu_op(below[c]) == nir_op_bcsel) {
            const nir_scalar way[2] = {nir_scalar_chase_movs(nir_scalar_chase_alu_src(below[c], 1)), nir_scalar_chase_movs(nir_scalar_chase_alu_src(below[c], 2))};
            if (is_product(way[0], way[1], alpha)) below[c] = way[1];
            else if (is_product(way[1], way[0], alpha)) below[c] = way[0];
        }
        found.color = (found.color << 21 | found.color >> 43) ^ color.of(below[c]);
    }
    if (!color.ok()) return false;

    nir_builder b = nir_builder_at(nir_after_instr(&store->instr));
    // The half floats that the two draws would have given to the target, not wider ones: min keeps the compiler from working them out in 32 bits.
    const auto steps = [&b](nir_scalar *of, unsigned n) {
        nir_def *half = nir_fmin(&b, nir_vec_scalars(&b, of, n), nir_imm_float16(&b, 1.0f));
        return nir_fround_even(&b, nir_fmul_imm(&b, nir_fsat(&b, nir_f2f32(&b, half)), 255.0));
    };
    nir_def *over = steps(to, 4), *under = steps(below, 3);
    nir_def *rest = nir_fsub_imm(&b, 255.0, nir_channel(&b, over, 3));
    nir_def *sum = nir_fadd(&b, nir_fmul_imm(&b, nir_trim_vector(&b, over, 3), 255.0), nir_fmul(&b, under, rest));
    nir_def *rgb = nir_fmul_imm(&b, sum, 1.0 / 65025.0);
    nir_def *vec = nir_vec4(&b, nir_channel(&b, rgb, 0), nir_channel(&b, rgb, 1), nir_channel(&b, rgb, 2), nir_imm_float(&b, 1.0f));
    nir_io_semantics io = nir_intrinsic_io_semantics(store);
    io.medium_precision = 0;
    nir_intrinsic_instr *put = nir_intrinsic_instr_create(nir, nir_intrinsic_store_output);
    put->num_components = 4;
    put->src[0] = nir_src_for_ssa(vec);
    put->src[1] = nir_src_for_ssa(store->src[1].ssa);
    nir_intrinsic_set_base(put, nir_intrinsic_base(store));
    nir_intrinsic_set_write_mask(put, 0xf);
    nir_intrinsic_set_component(put, 0);
    nir_intrinsic_set_src_type(put, nir_type_float32);
    nir_intrinsic_set_io_semantics(put, io);
    nir_builder_instr_insert(&b, &put->instr);
    for (nir_instr *i : old) nir_instr_remove(i);
    nir_progress(true, impl, nir_metadata_control_flow);
    nir_opt_dce(nir);
    out = found;
    return true;
}

}  // namespace nm::air
