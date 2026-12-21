// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The data tables of the runtime probes: legs, checks and injection cases.

/// Forged-record legs: every one must exit 70. The last four have no check of
/// their own (len == INT64_MAX, a negative cap): another check refuses them.
#[rustfmt::skip]
pub(super) const FORGED: &[&str] = &[
    "vp_cap_huge", "vp_len_neg", "vp_len_gt_cap", "vp_null_base", "mi_cap_huge",
    "mi_len_neg", "mi_len_gt_cap", "mi_null_keys", "mi_null_vals", "sb_len_neg",
    "sb_null_buf", "ps_clamp", "ps_dst_len_neg", "ps_dst_cap_neg", "ps_src_len_neg",
    "ps_len_gt_cap", "ps_sum_wrap", "ps_null_buf", "split_len", "region_cap0",
    "region_cap_huge", "vp_len_max", "vp_cap_neg", "mi_len_max", "mi_cap_neg",
];

/// (leg, file, check text, replacement): the runtime without the check
/// must NOT give 70 on its leg.
#[rustfmt::skip]
pub(super) const CHECKS: &[(&[&str], &str, &str, &str)] = &[
    (&["vec_zeroed", "2305843009213693953"], "mind_intrinsics.c", "if (n > INT64_MAX / 8) __mind_alloc_trap();", ""),
    (&["vp_len_neg"], "mind_alloc_guard.h", "len < 0 || ", ""),
    (&["vp_len_gt_cap"], "mind_alloc_guard.h", " || len > cap", ""),
    (&["vp_cap_huge"], "mind_alloc_guard.h", "if (cap > INT64_MAX / 16) __mind_alloc_trap();", ""),
    (&["mi_cap_huge"], "mind_alloc_guard.h", "if (cap > INT64_MAX / 16) __mind_alloc_trap();", ""),
    (&["vp_null_base"], "mind_intrinsics.c", "} else if (base == 0) {\n        __mind_alloc_trap();\n    }", "}"),
    (&["mi_null_keys"], "mind_intrinsics.c", "keys_addr == 0 || ", ""),
    (&["mi_null_vals"], "mind_intrinsics.c", " || vals_addr == 0", ""),
    (&["sb_len_neg"], "mind_string_push.h", "if (new_cap <= 0 && n > 0) __mind_alloc_trap();", ""),
    (&["sb_null_buf"], "mind_string_push.h", "} else if (new_base == 0 && (len > 0 || n > 0)) {\n        __mind_alloc_trap();\n    }", "}"),
    (&["ps_dst_len_neg"], "mind_intrinsics.c", "dst_len < 0 || ", ""),
    (&["ps_dst_cap_neg"], "mind_intrinsics.c", "dst_cap < 0 || ", ""),
    (&["ps_src_len_neg"], "mind_intrinsics.c", "src_len < 0 || ", ""),
    (&["ps_len_gt_cap"], "mind_intrinsics.c", " || (dst_cap > 0 && dst_len > dst_cap)", ""),
    (&["ps_sum_wrap"], "mind_intrinsics.c", "if (src_len > INT64_MAX - 7 - dst_len) __mind_alloc_trap();", ""),
    (&["ps_clamp"], "mind_intrinsics.c", "new_cap = (new_cap > (INT64_MAX - 7) / 2) ? needed : new_cap * 2;", "new_cap *= 2;"),
    (&["ps_null_buf"], "mind_intrinsics.c", "if (new_addr == 0) __mind_alloc_trap();", ""),
    (&["region_cap0"], "mind_growth.h", "f->cap <= 0 || ", ""),
    (&["region_cap_huge"], "mind_growth.h", " || f->cap > INT64_MAX / (2 * (int64_t)sizeof(int64_t))", ""),
];

/// Checks that a second guard also covers: the leg still gives 70 without
/// them. string_from_range sums n + 7, and the wrapped sum is not positive,
/// which mind_alloc_checked already refuses; the explicit check spares the
/// signed overflow.
#[rustfmt::skip]
pub(super) const REDUNDANT: &[(&str, &str, &str)] = &[("split_len", "mind_intrinsics.c", "if (n > INT64_MAX - 7) __mind_alloc_trap();")];

/// NULL-injection cases: (case, allocator calls it makes after ARM()).
/// k < calls must trap with 70; k == calls must finish with 0 (read_to_string
/// handles a NULL file buffer without a trap, so its second call is 0).
#[rustfmt::skip]
pub(super) const INJECT: &[(&str, usize)] = &[
    ("vec_new", 1), ("vec_push_first", 1), ("vec_push_grow", 1), ("vec_zeroed_n", 1),
    ("vec_zeroed_rec", 2), ("vec_clone_rec", 2),
    ("map_new", 1), ("map_insert_first", 3), ("string_new", 1), ("string_push_byte_first", 2),
    ("string_push_str_grow", 2), ("string_slice", 1), ("string_slice_from", 1),
    ("string_trim", 2), ("string_from_utf8_bytes", 2), ("read_to_string", 1),
    ("region_enter", 1), ("region_track_grow", 1),
    ("string_append_grow", 2),
    ("string_append_inplace", 1),
    ("string_from_utf8_bytes_big", 2),
];

/// Checks that no `mind_alloc_checked` call site covers, as (file, text).
/// The two region frame allocations and the `__mind_realloc` guard.
#[rustfmt::skip]
pub(super) const NULL_CHECKS: &[(&str, &str)] = &[
    ("mind_growth.h", "if (!f->ptrs) __mind_alloc_trap();"),
    ("mind_growth.h", "if (!new_ptrs) __mind_alloc_trap();"),
    ("mind_intrinsics.c", "    if (new_bytes <= 0) {\n        if (addr == 0 && new_bytes == 0) return __mind_alloc(24);\n        if (addr != 0 && new_bytes == 0) free((void *)(uintptr_t)addr);\n        return 0;\n    }\n"),
];
