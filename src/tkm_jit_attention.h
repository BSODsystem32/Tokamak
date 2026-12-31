// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
#pragma once

// One pair of warps owns 32 rows. Keep the emitted launch bounds, tile
// ownership, shared loads and the driver's block dimensions in sync.
static inline int tkm_jit_query_groups(int hd) {
    return hd <= 128 ? 1 : 2;
}

static inline int tkm_jit_dkv_groups(int hd) {
    return hd <= 80 ? 1 : hd <= 192 ? 2 : 4;
}
