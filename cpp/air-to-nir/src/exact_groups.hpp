// SPDX-License-Identifier: BSD-2-Clause-Patent
// Groups at the edge of dispatchThreads:threadsPerThreadgroup: that are only partly full. Metal counts the threads that are there: the size of the
// group, the index of a thread in it, and the number and the indices of its SIMD groups and quad groups. The GPU knows only the full size. A shader
// that needs these values is compiled a second time for such dispatches (NM_AIR_FLAG_EXACT_GROUPS); all others stay as they are.
#pragma once

#include "air_to_nir_internal.hpp"

namespace nm::air {

// The threads that are there in this group. The driver passes the grid of dispatchThreads in base_group; it is 0 for whole groups.
inline nir_def *exact_group_size(nir_builder *b) {
    nir_def *full = nir_load_workgroup_size(b);
    nir_def *grid = nir_load_base_workgroup_id(b, 32);
    nir_def *left = nir_isub(b, grid, nir_imul(b, nir_load_workgroup_id(b), full));
    return nir_bcsel(b, nir_ieq_imm(b, grid, 0), full, nir_umin(b, full, left));
}

inline nir_def *group_threads(nir_builder *b, nir_def *size) {
    return nir_imul(b, nir_imul(b, nir_channel(b, size, 0), nir_channel(b, size, 1)), nir_channel(b, size, 2));
}

// How many SIMD groups that many threads fill.
inline nir_def *simdgroups_for(nir_builder *b, nir_def *threads) {
    return nir_iadd_imm(b, nir_ushr(b, nir_iadd_imm(b, threads, -1), nir_load_subgroup_id_shift_ir3(b)), 1);
}

// Everything that Mesa works out from the index of a thread in the full group follows the threads that are there. Mesa takes the lane in a SIMD
// group from that index as well (lower_subgroup_id in ir3_nir.c). Runs before nir_lower_system_values.
inline bool lower_exact_groups(nir_shader *nir) {
    return nir_shader_intrinsics_pass(nir, [](nir_builder *b, nir_intrinsic_instr *intr, void *) {
        b->cursor = nir_before_instr(&intr->instr);
        nir_def *value = nullptr;
        if (intr->intrinsic == nir_intrinsic_load_num_subgroups) {
            value = simdgroups_for(b, group_threads(b, exact_group_size(b)));
        } else if (intr->intrinsic == nir_intrinsic_load_local_invocation_index || intr->intrinsic == nir_intrinsic_load_subgroup_id ||
                   intr->intrinsic == nir_intrinsic_load_subgroup_invocation) {
            nir_def *size = exact_group_size(b), *at = nir_load_local_invocation_id(b);
            value = nir_iadd(b, nir_imul(b, nir_iadd(b, nir_imul(b, nir_channel(b, at, 2), nir_channel(b, size, 1)), nir_channel(b, at, 1)),
                                         nir_channel(b, size, 0)), nir_channel(b, at, 0));
            if (intr->intrinsic == nir_intrinsic_load_subgroup_id) value = nir_ushr(b, value, nir_load_subgroup_id_shift_ir3(b));
            if (intr->intrinsic == nir_intrinsic_load_subgroup_invocation) value = nir_iand(b, value, nir_iadd_imm(b, nir_load_subgroup_size(b), -1));
        }
        if (!value) return false;
        nir_def_replace(&intr->def, value);
        return true;
    }, nir_metadata_control_flow, nullptr);
}

}  // namespace nm::air
