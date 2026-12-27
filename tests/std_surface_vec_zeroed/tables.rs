// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The data tables of the runtime probes: legs, checks and injection cases.

/// Legs with an index outside its container, a record that cannot be real or a
/// size with no i64 value: every one must exit 77, the bounds trap. The last four
/// have no check of their own (len == INT64_MAX, a negative cap): another check
/// refuses them.
#[rustfmt::skip]
pub(super) const FORGED: &[&str] = &[
    "vp_cap_huge", "vp_len_neg", "vp_len_gt_cap", "vp_null_base", "mi_cap_huge",
    "mi_len_neg", "mi_len_gt_cap", "mi_null_keys", "mi_null_vals", "sb_len_neg",
    "sb_null_buf", "sb_null_view", "ps_dst_len_neg", "ps_dst_cap_neg", "ps_src_len_neg",
    "ps_len_gt_cap", "ps_sum_wrap", "ps_null_buf", "ps_null_src", "vg_below", "vg_end",
    "vg_len_neg", "vs_end", "mk_end", "mv_end", "sg_end", "mg_scan", "mc_scan", "mgs_scan",
    "mcs_scan", "mks_scan", "vpop_cap", "vrem_cap", "split_cap", "split_sep_cap", "trim_cap",
    "trim_neg", "trim_cap_neg", "trim_null", "from_cap", "to_cap",
    "vp_len_max", "vp_cap_neg", "mi_len_max", "mi_cap_neg",
];

/// Legs that need memory that no machine has, and a broken region frame: exit 70.
pub(super) const NO_MEMORY: &[&str] = &[
    "ps_clamp",
    "ps_pad",
    "split_len",
    "region_cap0",
    "region_cap_huge",
];

/// (leg, file, check text, replacement): the runtime without the check
/// must NOT give the status of its leg.
#[rustfmt::skip]
pub(super) const CHECKS: &[(&[&str], &str, &str, &str)] = &[
    (&["vec_zeroed", "2305843009213693953"], "mind_intrinsics.c", "if (n > INT64_MAX / 8) __mind_alloc_trap();", ""),
    (&["vp_len_neg"], "mind_alloc_guard.h", "len < 0 || ", ""),
    (&["vp_len_gt_cap"], "mind_alloc_guard.h", " || len > cap", ""),
    (&["vp_cap_huge"], "mind_alloc_guard.h", "if (cap > INT64_MAX / 16) __mind_oob_trap();", ""),
    (&["mi_cap_huge"], "mind_alloc_guard.h", "if (cap > INT64_MAX / 16) __mind_oob_trap();", ""),
    (&["vp_null_base"], "mind_alloc_guard.h", "if (addr == 0 && cap > 0) __mind_oob_trap();", ""),
    (&["mi_null_keys"], "mind_alloc_guard.h", "mind_check_record(f[0], f[2], f[3]);", ""),
    (&["mi_null_vals"], "mind_alloc_guard.h", "mind_check_record(f[1], f[2], f[3]);", ""),
    (&["sb_len_neg"], "mind_string_push.h", "if (new_cap <= 0 && n > 0) __mind_oob_trap();", ""),
    (&["sb_null_buf"], "mind_string_push.h", "if (base == 0 && (len > 0 || cap > 0)) __mind_oob_trap();", ""),
    (&["sb_null_view"], "mind_string_push.h", "len > 0 || cap > 0", "cap > 0"),
    (&["ps_dst_len_neg"], "mind_intrinsics.c", "dst_len < 0 || ", ""),
    (&["ps_dst_cap_neg"], "mind_intrinsics.c", "dst_cap < 0 || ", ""),
    (&["ps_src_len_neg"], "mind_intrinsics.c", "src_len < 0 || ", ""),
    (&["ps_len_gt_cap"], "mind_intrinsics.c", " || (dst_cap > 0 && dst_len > dst_cap)", ""),
    (&["ps_sum_wrap"], "mind_intrinsics.c", "if (src_len > INT64_MAX - dst_len) __mind_oob_trap();", ""),
    (&["ps_clamp"], "mind_intrinsics.c", "new_cap = (new_cap > (INT64_MAX - 7) / 2) ? needed : new_cap * 2;", "new_cap *= 2;"),
    (&["ps_null_buf"], "mind_intrinsics.c", "if (dst_addr == 0 && (dst_len > 0 || dst_cap > 0)) __mind_oob_trap();", ""),
    (&["ps_null_src"], "mind_intrinsics.c", "if (src_addr == 0 && src_len > 0) __mind_oob_trap();", ""),
    (&["vg_below"], "mind_alloc_guard.h", "i < 0 || ", ""),
    (&["vg_end"], "mind_alloc_guard.h", " || i >= len", ""),
    (&["vg_len_neg"], "mind_alloc_guard.h", "i < 0 || i >= len", "(uint64_t)i >= (uint64_t)len"),
    (&["vg_end"], "mind_intrinsics.c", "vec_get(int64_t v, int64_t i) {\n    mind_check_index(i, __mind_load_i64(v + 8));", "vec_get(int64_t v, int64_t i) {"),
    (&["vs_end"], "mind_intrinsics.c", "int64_t value) {\n    mind_check_index(i, __mind_load_i64(v + 8));", "int64_t value) {"),
    (&["mk_end"], "mind_intrinsics.c", "map_key_at(int64_t m, int64_t i) {\n    mind_check_index(i, __mind_load_i64(m + 16));", "map_key_at(int64_t m, int64_t i) {"),
    (&["mv_end"], "mind_intrinsics.c", "map_value_at(int64_t m, int64_t i) {\n    mind_check_index(i, __mind_load_i64(m + 16));", "map_value_at(int64_t m, int64_t i) {"),
    (&["sg_end"], "mind_intrinsics.c", "mind_check_index(i, __mind_load_i64(s + 8));", ""),
    (&["mg_scan"], "mind_intrinsics.c", "map_get(int64_t m, int64_t key) {\n    mind_check_map(m);", "map_get(int64_t m, int64_t key) {"),
    (&["mc_scan"], "mind_intrinsics.c", "map_contains_key(int64_t m, int64_t key) {\n    mind_check_map(m);", "map_contains_key(int64_t m, int64_t key) {"),
    (&["mgs_scan"], "mind_intrinsics.c", "map_get_str(int64_t m, int64_t key) {\n    mind_check_map(m);", "map_get_str(int64_t m, int64_t key) {"),
    (&["mcs_scan"], "mind_intrinsics.c", "map_contains_key_str(int64_t m, int64_t key) {\n    mind_check_map(m);", "map_contains_key_str(int64_t m, int64_t key) {"),
    (&["mks_scan"], "mind_intrinsics.c", "map_keys_vec(int64_t m) {\n    mind_check_map(m);", "map_keys_vec(int64_t m) {"),
    (&["vpop_cap"], "mind_intrinsics.c", "vec_pop(int64_t v) {\n    mind_check_view(v);", "vec_pop(int64_t v) {"),
    (&["vrem_cap"], "mind_intrinsics.c", "vec_remove(int64_t v, int64_t i) {\n    mind_check_view(v);", "vec_remove(int64_t v, int64_t i) {"),
    (&["split_cap"], "mind_intrinsics.c", "    mind_check_view(s);\n    mind_check_view(sep);", "    mind_check_view(sep);"),
    (&["split_sep_cap"], "mind_intrinsics.c", "mind_check_view(sep);", ""),
    (&["trim_cap"], "mind_intrinsics.c", "string_trim(int64_t s) {\n    mind_check_view(s);", "string_trim(int64_t s) {"),
    (&["trim_neg"], "mind_alloc_guard.h", "f[1] < 0 || ", ""),
    (&["trim_cap_neg"], "mind_alloc_guard.h", "f[2] < 0 || ", ""),
    (&["trim_cap"], "mind_alloc_guard.h", " || (f[2] > 0 && f[1] > f[2])", ""),
    (&["trim_null"], "mind_alloc_guard.h", "if (f[0] == 0 && (f[1] > 0 || f[2] > 0)) __mind_oob_trap();", ""),
    (&["from_cap"], "mind_intrinsics.c", "    mind_check_view(v);\n    // One buffer", "    // One buffer"),
    (&["to_cap"], "mind_intrinsics.c", "    int64_t n = __mind_load_i64(s + 8);\n    mind_check_view(s);", "    int64_t n = __mind_load_i64(s + 8);"),
    (&["region_cap0"], "mind_growth.h", "f->cap <= 0 || ", ""),
    (&["region_cap_huge"], "mind_growth.h", " || f->cap > INT64_MAX / (2 * (int64_t)sizeof(int64_t))", ""),
];

/// Checks that a second guard also covers: the leg still gives 70 without
/// them. string_from_range sums n + 7 and string_push_str sums new_cap + 7, and
/// the wrapped sum is not positive, which mind_alloc_checked already refuses; the
/// explicit check spares the signed overflow.
#[rustfmt::skip]
pub(super) const REDUNDANT: &[(&str, &str, &str)] = &[
    ("split_len", "mind_intrinsics.c", "if (n > INT64_MAX - 7) __mind_alloc_trap();"),
    ("ps_pad", "mind_intrinsics.c", "if (new_cap > INT64_MAX - 7) __mind_alloc_trap();"),
];

/// NULL-injection cases: (case, allocator calls it makes after ARM()).
/// k < calls must trap with 70; k == calls must finish with 0 (read_to_string
/// handles a NULL file buffer without a trap, so its second call is 0).
#[rustfmt::skip]
pub(super) const INJECT: &[(&str, usize)] = &[
    ("vec_new", 1), ("vec_push_first", 1), ("vec_push_grow", 1), ("vec_zeroed_n", 1),
    ("map_new", 1), ("map_insert_first", 2), ("string_new", 1), ("string_push_byte_first", 1),
    ("string_push_str_grow", 1), ("string_slice", 2), ("string_slice_from", 2),
    ("string_trim", 2), ("string_from_utf8_bytes", 2), ("read_to_string", 1),
    ("region_enter", 1), ("region_track_grow", 1), ("gen_alloc_first", 2), ("gen_alloc_grow", 2),
    ("string_append_grow", 1),
    ("string_record", 1),
    ("string_append_inplace", 0),
    ("string_from_utf8_bytes_big", 2),
];

/// Checks that no `mind_alloc_checked` call site covers, as (file, text).
/// The two region frame allocations, the two of the handle table and the
/// `__mind_realloc` guard.
#[rustfmt::skip]
pub(super) const NULL_CHECKS: &[(&str, &str)] = &[
    ("mind_growth.h", "if (!f->ptrs) __mind_alloc_trap();"),
    ("mind_growth.h", "if (!new_ptrs) __mind_alloc_trap();"),
    ("mind_genref.h", "if (!genref_table) __mind_alloc_trap();"),
    ("mind_genref.h", "if (!t) __mind_alloc_trap();"),
    ("mind_alloc_guard.h", "    if (new_bytes <= 0) {\n        if (addr == 0 && new_bytes == 0) return __mind_alloc(24);\n        if (addr != 0 && new_bytes == 0) __mind_free(addr);\n        return 0;\n    }\n"),
];

/// (leg, file, the clearing code, the code of the mutant that does not clear).
#[rustfmt::skip]
pub(super) const ZERO_LEGS: &[(&str, &str, &str, &str)] = &[
    ("gen_alloc_is_zero", "mind_genref.h", "(void *)(uintptr_t)mind_alloc_checked(bytes); /* zeroed */", "malloc((size_t)bytes);"),
    ("large_rest_is_zero", "mind_alloc_guard.h", "mind_clear_rest(calloc(1, (size_t)bytes), (size_t)bytes)", "(int64_t)(uintptr_t)calloc(1, (size_t)bytes)"),
];
