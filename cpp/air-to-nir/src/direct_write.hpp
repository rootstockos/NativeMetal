// SPDX-License-Identifier: BSD-2-Clause-Patent
// A kernel that only fills its imageblock and stores it (NM_AIR_FLAG_DIRECT_WRITE): every thread writes its own pixel of the block, all wait, and one thread
// stores the block into a texture. An Apple GPU has the block in tile memory. On an Adreno it is local memory, and the way through it takes most of the time.
// Here every thread stores its pixel into the texture by itself: no block, no waiting.
//
// It is the same picture only if all of this holds, and what is not proven here is refused; the caller then takes the usual shader:
//   - each thread always writes the one pixel of the block that has its own place in the group, and writes all of it that is stored;
//   - then all wait once, and one thread alone, whichever it is, does the storing, once, to a place and with a size that are the same for the whole group;
//   - nothing else reads or writes the block or other threadgroup memory, nothing else writes or waits at all;
//   - where the texture that is written may also be read, by its slot, all still wait after that, so that a group has read everything before it writes anything,
//     as today. That no other slot has the same memory is the caller's part, and so is that the groups are whole and that the block is as large as the group.
// Places and conditions are not matched by their form, they are worked out for every thread of the group, whose size has to be known.
#pragma once

#include "air_to_nir_internal.hpp"
#include "nir_constant_expressions.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace nm::air {

// The mark that the frontend leaves for the store: an image store whose coordinate holds the place of the block's first pixel, then the size to store.
class DirectWrite {
public:
    DirectWrite(nir_shader *nir, uint32_t stride) : nir_(nir), stride_(stride) {}

    // Null: done. Otherwise why not, and the shader is of no use any more.
    const char *lower() {
        if (nir_->info.stage != MESA_SHADER_COMPUTE || nir_->info.workgroup_size_variable || !stride_) return "no imageblock, or a group of any size";
        w_ = nir_->info.workgroup_size[0]; h_ = nir_->info.workgroup_size[1];
        if (!w_ || !h_ || nir_->info.workgroup_size[2] != 1 || w_ * h_ > 2048u) return "the group is not flat";
        unsigned functions = 0;
        nir_foreach_function_impl (impl, nir_) { impl_ = impl; ++functions; }
        if (functions != 1) return "more than one function";
        nir_index_instrs(impl_);
        if (const char *no = look()) return no;
        if (const char *no = order()) return no;
        if (const char *no = places()) return no;
        rewrite();
        return nullptr;
    }

private:
    using Value = std::array<nir_const_value, NIR_MAX_VEC_COMPONENTS>;
    struct Thread {
        uint32_t x = 0, y = 0;
        std::unordered_map<nir_def *, Value> known;
    };
    struct Store { nir_intrinsic_instr *i; uint32_t first; };   // first: its byte in the pixel

    nir_shader *nir_;
    nir_function_impl *impl_ = nullptr;
    const uint32_t stride_;
    uint32_t w_ = 0, h_ = 0;
    std::vector<Store> stores_;
    nir_intrinsic_instr *load_ = nullptr, *write_ = nullptr, *wait_ = nullptr;
    struct Read { nir_instr *i; nir_def *handle; };
    std::vector<Read> read_;                                    // the textures that are read
    std::vector<nir_instr *> before_;                           // the reads that may be of the texture that is written
    std::vector<uint64_t> loaded_;                              // the buffers that every thread loads from before it waits
    nir_if *one_ = nullptr;                                     // where only one thread goes
    std::vector<nir_def *> pixel_;                              // what load_ gets, by component
    std::unordered_map<nir_def *, bool> uniform_;

    static bool top(nir_instr *i) { return i->block->cf_node.parent->type == nir_cf_node_function; }

    // Every instruction is either known to be harmless, or one of the four of the pattern.
    const char *look() {
        nir_foreach_block (block, impl_) nir_foreach_instr (instr, block) switch (instr->type) {
            case nir_instr_type_jump:
                if (const auto t = nir_instr_as_jump(instr)->type; t != nir_jump_break && t != nir_jump_continue) return "a thread can leave early";
                break;
            case nir_instr_type_tex: {
                nir_tex_instr *tex = nir_instr_as_tex(instr);
                const int handle = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
                if (handle < 0) return "a texture without a handle is read";
                read_.push_back({instr, tex->src[handle].src.ssa});
                break;
            }
            case nir_instr_type_intrinsic: if (const char *no = look(nir_instr_as_intrinsic(instr))) return no; break;
            case nir_instr_type_alu: case nir_instr_type_load_const: case nir_instr_type_undef: case nir_instr_type_phi: break;
            case nir_instr_type_deref: if (!nir_deref_mode_is(nir_instr_as_deref(instr), nir_var_function_temp)) return "a kind of memory that is not looked at"; break;
            default: return "an instruction of another kind";
        }
        return stores_.empty() || !load_ || !write_ || !wait_ ? "not a block that is filled and stored" : nullptr;
    }
    const char *look(nir_intrinsic_instr *i) {
        const auto once = [&](nir_intrinsic_instr *&to) { const bool first = !to; to = i; return first; };
        switch (i->intrinsic) {
            case nir_intrinsic_store_shared: stores_.push_back({i, 0}); return nullptr;
            case nir_intrinsic_load_shared: return once(load_) ? nullptr : "threadgroup memory is read twice";
            case nir_intrinsic_bindless_image_store: return once(write_) ? nullptr : "more than one store into a texture";
            case nir_intrinsic_barrier: return once(wait_) && nir_intrinsic_execution_scope(i) == SCOPE_WORKGROUP ? nullptr : "another barrier";
            case nir_intrinsic_bindless_image_load: read_.push_back({&i->instr, i->src[0].ssa}); return nullptr;
            case nir_intrinsic_load_deref: case nir_intrinsic_store_deref: case nir_intrinsic_copy_deref: return nullptr;   // a thread's own, see above
            case nir_intrinsic_bindless_image_size: case nir_intrinsic_bindless_image_levels: case nir_intrinsic_bindless_image_samples: return nullptr;
            default: break;
        }
        const nir_intrinsic_info &info = nir_intrinsic_infos[i->intrinsic];
        if (!(info.flags & NIR_INTRINSIC_CAN_ELIMINATE)) return "it does something else as well";
        if (std::strstr(info.name, "image") || std::strstr(info.name, "shared") || std::strstr(info.name, "deref")) return "a kind of memory that is not looked at";
        return nullptr;
    }

    // Filled by every thread, then all wait, then one stores.
    const char *order() {
        if (!top(&wait_->instr)) return "not every thread waits";
        for (const Store &s : stores_) if (!top(&s.i->instr) || s.i->instr.index > wait_->instr.index) return "not every thread writes its pixel before it waits";
        nir_cf_node *parent = write_->instr.block->cf_node.parent;
        if (parent->type != nir_cf_node_if || parent->parent->type != nir_cf_node_function || load_->instr.block != write_->instr.block || load_->instr.index > write_->instr.index)
            return "the block is not stored by one thread";
        one_ = nir_cf_node_as_if(parent);
        if (!exec_list_is_singular(&one_->then_list) || !exec_list_is_singular(&one_->else_list)) return "the block is stored in a loop or under a condition";
        if (write_->instr.index < wait_->instr.index) return "the block is stored before all have waited";
        nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&one_->cf_node));
        nir_foreach_phi (phi, after) { (void)phi; return "something else comes out of storing"; }
        return nullptr;
    }

    // What a value is for one thread, if it follows from the thread's place alone.
    const Value *of(Thread &t, nir_def *d) {
        if (const auto it = t.known.find(d); it != t.known.end()) return &it->second;
        Value v{};
        nir_instr *from = nir_def_instr(d);
        if (from->type == nir_instr_type_load_const) {
            for (unsigned c = 0; c < d->num_components; ++c) v[c] = nir_instr_as_load_const(from)->value[c];
        } else if (from->type == nir_instr_type_intrinsic) {
            switch (nir_instr_as_intrinsic(from)->intrinsic) {
                case nir_intrinsic_load_local_invocation_id: v[0].u32 = t.x; v[1].u32 = t.y; break;
                case nir_intrinsic_load_local_invocation_index: v[0].u32 = t.y * w_ + t.x; break;
                case nir_intrinsic_load_workgroup_size: v[0].u32 = w_; v[1].u32 = h_; v[2].u32 = 1; break;
                default: return nullptr;
            }
            if (d->bit_size != 32) return nullptr;
        } else if (from->type == nir_instr_type_alu) {
            nir_alu_instr *a = nir_instr_as_alu(from);
            const nir_op_info &info = nir_op_infos[a->op];
            Value in[NIR_ALU_MAX_INPUTS]{};
            nir_const_value *src[NIR_ALU_MAX_INPUTS];
            unsigned bits = nir_alu_type_get_type_size(info.output_type) ? 0 : d->bit_size;
            if (info.num_inputs > NIR_ALU_MAX_INPUTS) return nullptr;
            for (unsigned s = 0; s < info.num_inputs; ++s) {
                const Value *got = of(t, a->src[s].src.ssa);
                if (!got) return nullptr;
                for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(a, s); ++c) in[s][c] = (*got)[a->src[s].swizzle[c]];
                if (!bits && !nir_alu_type_get_type_size(info.input_types[s])) bits = a->src[s].src.ssa->bit_size;
                src[s] = in[s].data();
            }
            uint16_t poison = 0;
            nir_eval_const_opcode(a->op, v.data(), &poison, d->num_components, bits ? bits : 32, src, 0);
            if (poison) return nullptr;
        } else return nullptr;
        return &(t.known[d] = v);
    }
    bool number(Thread &t, nir_def *d, uint64_t &out) {
        const Value *v = d->num_components == 1 ? of(t, d) : nullptr;
        if (v) out = nir_const_value_as_uint((*v)[0], d->bit_size);
        return v != nullptr;
    }

    // The same for all threads of the group.
    bool same(nir_def *d) {
        if (const auto it = uniform_.find(d); it != uniform_.end()) return it->second;
        bool ok = false;
        nir_instr *from = nir_def_instr(d);
        if (from->type == nir_instr_type_load_const) ok = true;
        else if (from->type == nir_instr_type_alu) {
            nir_alu_instr *a = nir_instr_as_alu(from);
            ok = true;
            for (unsigned s = 0; ok && s < nir_op_infos[a->op].num_inputs; ++s) ok = same(a->src[s].src.ssa);
        } else if (from->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *i = nir_instr_as_intrinsic(from);
            switch (i->intrinsic) {
                case nir_intrinsic_load_workgroup_id: case nir_intrinsic_load_num_workgroups: case nir_intrinsic_load_workgroup_size: case nir_intrinsic_load_base_workgroup_id:
                case nir_intrinsic_load_ubo: case nir_intrinsic_load_ssbo: case nir_intrinsic_load_global_constant: case nir_intrinsic_bindless_resource_ir3:
                    ok = true;
                    for (unsigned s = 0; ok && s < nir_intrinsic_infos[i->intrinsic].num_srcs; ++s) ok = same(i->src[s].ssa);
                    break;
                default: break;
            }
        }
        return uniform_[d] = ok;
    }

    // The slot of a texture, if it is one and always the same.
    static bool slot(nir_def *handle, uint64_t &out) {
        nir_instr *from = nir_def_instr(handle);
        if (from->type != nir_instr_type_intrinsic || nir_instr_as_intrinsic(from)->intrinsic != nir_intrinsic_bindless_resource_ir3) return false;
        nir_intrinsic_instr *i = nir_instr_as_intrinsic(from);
        if (!nir_src_is_const(i->src[0])) return false;
        out = (uint64_t)nir_intrinsic_desc_set(i) << 32 | nir_src_as_uint(i->src[0]);
        return true;
    }

    const char *places() {
        uint64_t to = 0, from = 0;
        if (!slot(write_->src[0].ssa, to)) return "it is not known which texture is written";
        for (const Read &r : read_) if (!slot(r.handle, from) || from == to) {
            if (r.i->index > wait_->instr.index) return "the texture that is written may be read after all have waited";
            before_.push_back(r.i);
        }
        nir_foreach_block (block, impl_) nir_foreach_instr (instr, block) if (top(instr) && instr->index < wait_->instr.index && instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *i = nir_instr_as_intrinsic(instr);
            if ((i->intrinsic == nir_intrinsic_load_ubo || i->intrinsic == nir_intrinsic_load_ssbo) && slot(i->src[0].ssa, from)) loaded_.push_back(from);
        }
        if (!same(write_->src[1].ssa)) return "the place or the size of the block is not the same for the whole group";

        const bool inside = write_->instr.block == nir_if_first_then_block(one_);
        uint32_t enter = 0;
        uint64_t first = 0;   // the byte of the block that is stored first, for the thread that stores
        for (uint32_t y = 0; y < h_; ++y) for (uint32_t x = 0; x < w_; ++x) {
            Thread t;
            t.x = x; t.y = y;
            uint64_t yes = 0;
            if (!number(t, one_->condition.ssa, yes)) return "it is not known which thread stores the block";
            if ((yes != 0) == inside && (enter++ || !number(t, load_->src[0].ssa, first))) return "the block is not stored by exactly one thread, or not known from where on";
            for (Store &s : stores_) {
                uint64_t at = 0;
                if (!number(t, s.i->src[1].ssa, at)) return "it is not known where a thread writes";
                at += (uint32_t)nir_intrinsic_base(s.i);
                if (!x && !y) s.first = (uint32_t)std::min<uint64_t>(at, stride_);
                const uint32_t size = s.i->src[0].ssa->bit_size / 8 * s.i->src[0].ssa->num_components;
                if (s.first + size > stride_ || at != s.first + (uint64_t)(y * w_ + x) * stride_) return "a thread writes to another place than its own";
            }
        }
        const uint32_t part = load_->def.bit_size / 8, bytes = part * load_->def.num_components;
        if (enter != 1) return "no thread stores the block";
        first += (uint32_t)nir_intrinsic_base(load_);
        if (first + bytes > stride_) return "the block is not stored from its first pixel on";

        // Which value each component comes from. Two stores to one byte would need their order.
        std::vector<bool> taken(stride_);
        std::map<uint32_t, std::pair<const Store *, unsigned>> at;
        for (const Store &s : stores_) {
            const nir_def *v = s.i->src[0].ssa;
            for (unsigned c = 0; c < v->num_components; ++c) if (nir_intrinsic_write_mask(s.i) >> c & 1) {
                const uint32_t byte = s.first + c * v->bit_size / 8;
                for (uint32_t b = byte; b < byte + v->bit_size / 8; ++b) { if (taken[b]) return "a part of the pixel is written twice"; taken[b] = true; }
                at[byte] = {&s, c};
            }
        }
        nir_builder b = nir_builder_at(nir_before_instr(&wait_->instr));
        for (unsigned c = 0; c < load_->def.num_components; ++c) {
            const auto it = at.find((uint32_t)first + c * part);
            if (it == at.end() || it->second.first->i->src[0].ssa->bit_size != load_->def.bit_size) return "a part of the pixel is stored that was not written, or as another type";
            pixel_.push_back(nir_channel(&b, it->second.first->i->src[0].ssa, it->second.second));
        }
        return nullptr;
    }

    // Whether a condition can be asked by every thread: it is the same for the whole group, and what it loads comes from buffers that every thread loads from anyway.
    bool anyone(nir_def *d) {
        if (!same(d)) return false;
        nir_instr *from = nir_def_instr(d);
        if (from->type == nir_instr_type_alu) {
            nir_alu_instr *a = nir_instr_as_alu(from);
            for (unsigned s = 0; s < nir_op_infos[a->op].num_inputs; ++s) if (!anyone(a->src[s].src.ssa)) return false;
        } else if (from->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *i = nir_instr_as_intrinsic(from);
            if (i->intrinsic == nir_intrinsic_load_ubo || i->intrinsic == nir_intrinsic_load_ssbo) {
                uint64_t buffer = 0;
                return slot(i->src[0].ssa, buffer) && std::count(loaded_.begin(), loaded_.end(), buffer) && anyone(i->src[1].ssa);
            }
            return i->intrinsic != nir_intrinsic_load_global_constant;
        }
        return true;
    }
    // Such a value, worked out again at another place.
    nir_def *again(nir_builder &b, nir_def *d) {
        nir_instr *copy = nir_instr_clone(nir_, nir_def_instr(d));
        if (copy->type == nir_instr_type_alu) {
            nir_alu_instr *a = nir_instr_as_alu(copy);
            for (unsigned s = 0; s < nir_op_infos[a->op].num_inputs; ++s) a->src[s].src = nir_src_for_ssa(again(b, a->src[s].src.ssa));
        } else if (copy->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *i = nir_instr_as_intrinsic(copy);
            for (unsigned s = 0; s < nir_intrinsic_infos[i->intrinsic].num_srcs; ++s) i->src[s] = nir_src_for_ssa(again(b, i->src[s].ssa));
        }
        nir_builder_instr_insert(&b, copy);
        return nir_instr_def(copy);
    }

    // All threads wait if one of them may have read the texture. Conditions around the read that are the same for the whole group say when that cannot be, and
    // because they are the same, all threads go the same way, which waiting needs.
    void wait(nir_builder &b, nir_def *&any) {
        for (nir_instr *read : before_) {
            nir_def *may = nir_imm_true(&b);
            nir_cf_node *inner = &read->block->cf_node;
            for (nir_cf_node *n = inner->parent; n; inner = n, n = n->parent) if (n->type == nir_cf_node_if) {
                nir_if *f = nir_cf_node_as_if(n);
                if (!anyone(f->condition.ssa)) continue;
                bool then = false;
                foreach_list_typed (nir_cf_node, c, node, &f->then_list) then |= c == inner;
                nir_def *c = again(b, f->condition.ssa);
                may = nir_iand(&b, may, then ? c : nir_inot(&b, c));
            }
            any = any ? nir_ior(&b, any, may) : may;
        }
    }

    void rewrite() {
        nir_builder b = nir_builder_at(nir_before_instr(&wait_->instr));
        nir_def *any = nullptr, *pixel = nir_vec(&b, pixel_.data(), (unsigned)pixel_.size());
        wait(b, any);
        if (any) {
            // A texture may be read later than its place in the shader says, also behind a wait. A register is written before the wait, so what it holds is read by then.
            nir_def *held = nir_decl_reg(&b, pixel->num_components, pixel->bit_size, 0);
            nir_store_reg(&b, pixel, held);
            nir_if *read = nir_push_if(&b, any);
            nir_instr_remove(&wait_->instr);
            nir_builder_instr_insert(&b, &wait_->instr);
            nir_pop_if(&b, read);
            b.cursor = nir_before_instr(&load_->instr);
            pixel = nir_load_reg(&b, held);
        } else nir_instr_remove(&wait_->instr);
        // Rounding to half floats is part of the picture: nothing may take it away now that the two conversions meet.
        nir_foreach_use (use, &load_->def) if (nir_instr *user = nir_src_use_instr(use); user->type == nir_instr_type_alu) nir_instr_as_alu(user)->fp_math_ctrl = nir_fp_exact;
        nir_def_rewrite_uses(&load_->def, pixel);
        nir_instr_remove(&load_->instr);

        b.cursor = nir_before_instr(&write_->instr);
        nir_def *place = write_->src[1].ssa, *own = nir_load_local_invocation_id(&b), *x = nir_channel(&b, own, 0), *y = nir_channel(&b, own, 1);
        nir_def *stored = nir_iand(&b, nir_ult(&b, x, nir_channel(&b, place, 2)), nir_ult(&b, y, nir_channel(&b, place, 3)));
        nir_def *px = nir_iadd(&b, nir_channel(&b, place, 0), x), *py = nir_iadd(&b, nir_channel(&b, place, 1), y);
        nir_src_rewrite(&write_->src[1], nir_vec4(&b, px, py, nir_imm_int(&b, 0), nir_imm_int(&b, 0)));
        b.cursor = nir_before_cf_node(&one_->cf_node);
        nir_src_rewrite(&one_->condition, nir_imm_bool(&b, write_->instr.block == nir_if_first_then_block(one_)));
        b.cursor = nir_before_instr(&write_->instr);
        nir_if *part = nir_push_if(&b, stored);
        nir_instr_remove(&write_->instr);
        nir_builder_instr_insert(&b, &write_->instr);
        nir_pop_if(&b, part);
        for (const Store &s : stores_) nir_instr_remove(&s.i->instr);
        nir_->info.shared_size = 0;
        nir_progress(true, impl_, nir_metadata_none);
        nir_shader_gather_info(nir_, impl_);
    }
};

// The last word has the machine code: no local memory, and nothing is read from a texture behind a wait. Null: so it is.
inline const char *direct_write_machine_code(const std::string &text) {
    bool stores = false, waited = false;
    for (size_t at = 0, end; at < text.size(); at = end + 1) {
        end = std::min(text.find('\n', at), text.size());
        const std::string line = text.substr(at, end - at);
        const auto has = [&](const char *t) { return line.find(t) != std::string::npos; };
        if (line[0] == ';') continue;
        if (has("ldl.") || has("stl.")) return "the machine code uses local memory";
        if (waited && (has("sam.") || has("samb.") || has("saml.") || has("gather") || has("ldib."))) return "the machine code reads a texture behind the wait";
        waited |= has("bar.g");
        stores |= has("stib.");
    }
    return stores ? nullptr : "the machine code stores nothing";
}

}  // namespace nm::air
