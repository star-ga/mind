// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The C harness of the runtime probes: the one program that `#include`s the
//! runtime, so each forged-record leg and each NULL-injection leg is a mode of it.

/// One harness for the runtime C: it `#include`s the runtime, so the static
/// record helpers are in reach. A forged-record leg exits 77 only while its
/// check is in the runtime. Built with `-DNULLINJ` and the `--wrap` flags
/// (Linux), the k-th allocator call after `ARM()` returns NULL.
pub(super) const HARNESS_C: &str = r#"
#include MIND_RT_C
#include <sys/resource.h>
static int64_t r3(int64_t a, int64_t l, int64_t c) {
    int64_t r = __mind_alloc(24);
    __mind_store_i64(r, a); __mind_store_i64(r + 8, l); __mind_store_i64(r + 16, c);
    return r;
}
static int64_t r4(int64_t a, int64_t b, int64_t l, int64_t c) {
    int64_t r = __mind_alloc(32);
    __mind_store_i64(r, a); __mind_store_i64(r + 8, b); __mind_store_i64(r + 16, l); __mind_store_i64(r + 24, c);
    return r;
}
static int64_t B(void) { return __mind_calloc(64); }
static int64_t S(const char *t) {
    int64_t s = string_new();
    for (; *t; t++) s = string_push_byte(s, *t);
    return s;
}
static void cap_as(rlim_t mb) { struct rlimit rl = { mb << 20, mb << 20 }; setrlimit(RLIMIT_AS, &rl); }
#ifdef NULLINJ
void *__real_malloc(size_t); void *__real_realloc(void *, size_t); void *__real_calloc(size_t, size_t);
static long fail_at = -1, seen = 0, reallocs = 0;
static int armed = 0;
static int hit(void) { return armed && seen++ == fail_at; }
void *__wrap_malloc(size_t n) { return hit() ? NULL : __real_malloc(n); }
static int dirty = 0; // a C library may clear only the bytes that were asked for
void *__wrap_calloc(size_t a, size_t b) {
    void *p = hit() ? NULL : __real_calloc(a, b);
    if (p && dirty) memset((char *)p + a * b, 90, malloc_usable_size(p) - a * b);
    return p;
}
void *__wrap_realloc(void *p, size_t n) { if (armed) reallocs++; return hit() ? NULL : __real_realloc(p, n); }
#define ARM() (armed = 1, fail_at = k)
#else
#define ARM() ((void)k)
#endif
#define IS(n) (!strcmp(m, n))
#define U(x) (r = __mind_load_i64((x) + 8))
int main(int argc, char **argv) {
    struct rlimit nocore = { 0, 0 };
    setrlimit(RLIMIT_CORE, &nocore);
    if (argc < 2) return 2;
    const char *m = argv[1];
    long k = argc > 2 ? atol(argv[2]) : 0;
    int64_t h = ((int64_t)1 << 60) + 1, big = ((int64_t)1 << 62) + 1;
    volatile int64_t r = 0;
    if (IS("edges")) {
        if (__mind_vec_zeroed(0) != 0 || __mind_vec_zeroed(-1) != 0) return 10;
        if (__mind_alloc(0) != 0 || __mind_alloc(-1) != 0) return 12;
        if (__mind_calloc(0) != 0 || __mind_calloc(-1) != 0) return 13;
        int64_t z = __mind_realloc(0, 0), p = __mind_alloc(8);
        if (z == 0 || p == 0 || __mind_realloc(0, -5) != 0) return 14;
        int64_t v = vec_push(vec_push(vec_new(), 7), 9), mp = map_insert(map_insert(map_new(), 3, 30), 4, 40);
        if (vec_get(v, 1) != 9 || vec_set(v, 1, 5) != 0 || vec_get(v, 1) != 5 || vec_pop(v) != 5) return 15;
        if (map_key_at(mp, 1) != 4 || map_value_at(mp, 1) != 40 || string_get_byte(S("ab"), 1) != 'b') return 16;
        if (map_get(map_new(), 3) != 0 || vec_len(string_split(S("a,b"), S(","))) != 2) return 18;
        if (string_len(string_push_str(string_new(), string_new())) != 0 || string_len(string_trim(string_new())) != 0) return 19;
        if (string_contains(S("abc"), S("bc")) != 1 || string_contains(S("abc"), S("cb")) != 0) return 21;
        if (map_contains_key_str(map_insert(map_new(), r3(B(), -1, 0), 5), r3(B(), -1, 0)) != 1) return 22;
        __mind_store_i64(p, 42);
        if (__mind_realloc(p, -3) != 0 || __mind_load_i64(p) != 42 || __mind_realloc(p, 0) != 0) return 17;
#ifdef __linux__
        cap_as(256);
        if (__mind_alloc((int64_t)1 << 40) != 0 || __mind_calloc((int64_t)1 << 40) != 0) return 20;
#endif
        return 0;
    }
    if (IS("vec_zeroed")) { cap_as(256); r = __mind_vec_zeroed(strtoll(argv[2], NULL, 0)); return r == 0 ? 99 : 0; }
    if (IS("vp_cap_huge")) vec_push(r3(B(), h, h), 7);
    else if (IS("vp_len_neg")) vec_push(r3(B(), -1, 4), 7);
    else if (IS("vp_len_gt_cap")) vec_push(r3(B(), 5, 4), 7);
    else if (IS("vp_null_base")) vec_push(r3(0, 0, 4), 7);
    else if (IS("vp_len_max")) vec_push(r3(B(), INT64_MAX, INT64_MAX), 7);
    else if (IS("vp_cap_neg")) vec_push(r3(B(), 0, -1), 7);
    else if (IS("mi_cap_huge")) map_insert(r4(B(), B(), h, h), 1, 2);
    else if (IS("mi_len_neg")) map_insert(r4(B(), B(), -1, 4), 1, 2);
    else if (IS("mi_len_gt_cap")) map_insert(r4(B(), B(), 5, 4), 1, 2);
    else if (IS("mi_null_keys")) map_insert(r4(0, B(), 0, 4), 1, 2);
    else if (IS("mi_null_vals")) map_insert(r4(B(), 0, 0, 4), 1, 2);
    else if (IS("mi_len_max")) map_insert(r4(B(), B(), INT64_MAX, INT64_MAX), 1, 2);
    else if (IS("mi_cap_neg")) map_insert(r4(B(), B(), 0, -1), 1, 2);
    else if (IS("sb_len_neg")) string_push_byte(r3(B(), -1, 16), 'x');
    else if (IS("sb_null_buf")) string_push_byte(r3(0, 0, 16), 'x');
    else if (IS("sb_null_view")) string_push_byte(r3(0, 3, 0), 'x');
    else if (IS("ps_clamp")) string_push_str(r3(B(), big, big), r3(B(), 16, 16));
    else if (IS("ps_pad")) string_push_str(r3(B(), INT64_MAX - 3, 0), r3(B(), 3, 3));
    else if (IS("ps_dst_len_neg")) string_push_str(r3(B() + 8, -1, 0), r3(B(), 1, 1));
    else if (IS("ps_dst_cap_neg")) string_push_str(r3(B(), 0, -1), r3(B(), 1, 1));
    else if (IS("ps_src_len_neg")) string_push_str(r3(B(), 0, 16), r3(B(), -1, -1));
    else if (IS("ps_len_gt_cap")) string_push_str(r3(B(), 100, 16), r3(B(), 0, 0));
    else if (IS("ps_sum_wrap")) string_push_str(r3(B(), (int64_t)1 << 62, 0), r3(B(), big + 7, big + 7));
    else if (IS("ps_null_buf")) string_push_str(r3(0, 0, 16), r3(B(), 3, 3));
    else if (IS("ps_null_src")) string_push_str(r3(B(), 0, 16), r3(0, 3, 0));
    else if (IS("vg_below")) r = vec_get(r3(B() + 8, 1, 1), -1);
    else if (IS("vg_end")) r = vec_get(r3(B(), 1, 8), 1);
    else if (IS("vg_len_neg")) r = vec_get(r3(B(), -1, 0), 0);
    else if (IS("vs_end")) r = vec_set(r3(B(), 1, 8), 1, 7);
    else if (IS("mk_end")) r = map_key_at(r4(B(), B(), 1, 8), 1);
    else if (IS("mv_end")) r = map_value_at(r4(B(), B(), 1, 8), 1);
    else if (IS("sg_end")) r = string_get_byte(r3(B(), 1, 8), 1);
    else if (IS("mg_scan")) r = map_get(r4(B(), B(), 5, 4), 1);
    else if (IS("mc_scan")) r = map_contains_key(r4(B(), B(), 5, 4), 1);
    else if (IS("mgs_scan")) r = map_get_str(r4(0, B(), 0, 4), S("a"));
    else if (IS("mcs_scan")) r = map_contains_key_str(r4(0, B(), 0, 4), S("a"));
    else if (IS("mks_scan")) r = map_keys(r4(B(), B(), 5, 4));
    else if (IS("vpop_cap")) r = vec_pop(r3(B(), 5, 4));
    else if (IS("vrem_cap")) r = vec_remove(r3(B(), 5, 4), 0);
    else if (IS("split_cap")) r = string_split(r3(B(), 5, 4), S(","));
    else if (IS("split_sep_cap")) r = string_split(S("a,b"), r3(B(), 5, 4));
    else if (IS("trim_cap")) r = string_trim(r3(B(), 5, 4));
    else if (IS("trim_neg")) r = string_trim(r3(B(), -1, 0));
    else if (IS("trim_cap_neg")) r = string_trim(r3(B(), 1, -1));
    else if (IS("trim_null")) r = string_trim(r3(0, 0, 4));
    else if (IS("from_cap")) r = string_from_utf8_bytes(r3(B(), 5, 4));
    else if (IS("to_cap")) r = string_to_utf8_bytes(r3(B(), 5, 4));
    else if (IS("split_len")) string_split(r3(B(), INT64_MAX, 0), r3(0, 0, 0));
    else if (IS("region_cap0")) { mind_region_depth = 1; __mind_region_track(1234); }
    else if (IS("region_cap_huge")) { mind_region_depth = 1; mind_region_stack[0].len = mind_region_stack[0].cap = h; __mind_region_track(1234); }
#ifdef NULLINJ
    else if (IS("vec_new")) { ARM(); U(vec_new()); }
    else if (IS("vec_push_first")) { int64_t v = vec_new(); ARM(); U(vec_push(v, 5)); }
    else if (IS("vec_push_grow")) { int64_t v = vec_new(); for (int i = 0; i < 4; i++) vec_push(v, i); ARM(); U(vec_push(v, 5)); }
    else if (IS("vec_zeroed_n")) { ARM(); r = __mind_load_i64(__mind_vec_zeroed(4)); }
    else if (IS("map_new")) { ARM(); U(map_new()); }
    else if (IS("map_insert_first")) { int64_t mp = map_new(); ARM(); U(map_insert(mp, 1, 2)); }
    else if (IS("string_new")) { ARM(); U(string_new()); }
    else if (IS("string_push_byte_first")) { int64_t s = string_new(); ARM(); U(string_push_byte(s, 'x')); }
    else if (IS("string_record")) { int64_t s = S("abc"); ARM(); U(__mind_string_record(s)); }
    else if (IS("string_push_str_grow")) { int64_t a = S("0123456789abcdef"), b = S("xyz"); ARM(); U(string_push_str(a, b)); }
    else if (IS("string_slice")) { int64_t s = S("abc"); ARM(); U(string_slice(s, 0, 2)); }
    else if (IS("string_slice_from")) { int64_t s = S("abc"); ARM(); U(string_slice_from(s, 1)); }
    else if (IS("string_trim")) { int64_t s = S(" a "); ARM(); U(string_trim(s)); }
    else if (IS("string_from_utf8_bytes")) { int64_t v = vec_new(); vec_push(v, 65); vec_push(v, 66); ARM(); U(string_from_utf8_bytes(v)); }
    else if (IS("string_append_grow")) { int64_t s = S("0123456789abcdef"); ARM(); U(mind_string_append(s, (const unsigned char *)"hello", 5)); }
    else if (IS("string_append_inplace")) { int64_t s = S("abc"); ARM(); U(mind_string_append(s, (const unsigned char *)"hello", 5)); }
    else if (IS("string_from_utf8_bytes_big")) { int64_t v = vec_new(); for (int i = 0; i < 40; i++) vec_push(v, 65 + i); ARM(); U(string_from_utf8_bytes(v)); }
    else if (IS("read_to_string")) { ARM(); U(read_to_string((int64_t)(uintptr_t)argv[3])); }
    else if (IS("region_enter")) { ARM(); __mind_region_enter(); r = __mind_region_track((int64_t)(uintptr_t)&r); }
    else if (IS("gen_alloc_first")) { ARM(); r = __mind_gen_alloc(8); }
    else if (IS("gen_alloc_grow")) {
        for (int i = 0; i < MIND_GENREF_INIT_CAP; i++) __mind_gen_alloc(8);
        ARM(); r = __mind_gen_alloc(8);
    }
    else if (IS("region_track_grow")) {
        __mind_region_enter();
        for (int i = 0; i < MIND_REGION_FRAME_INIT_CAP; i++) __mind_region_track(1000 + i);
        ARM(); r = __mind_region_track(2000);
    }
    else if (IS("large_rest_is_zero")) {
        dirty = 1;
        int64_t p = __mind_alloc(2001);
        size_t room = malloc_usable_size((void *)(uintptr_t)p);
        if (room <= 2001) return 4;
        for (size_t i = 0; i < room; i++) if (__mind_load_i8(p + (int64_t)i) != 0) return 1;
    }
    else if (IS("gen_alloc_is_zero")) {
        int64_t q[6];
        for (int i = 0; i < 6; i++) { q[i] = __mind_alloc(64); memset((void *)(uintptr_t)q[i], 90, 64); }
        for (int i = 0; i < 6; i++) __mind_free(q[i]);
        int64_t p = __mind_gen_deref(__mind_gen_alloc(64));
        for (int i = 0; i < 64; i++) if (__mind_load_i8(p + i) != 0) return 1;
    }
    else if (IS("realloc_contract")) {
        int64_t p = __mind_alloc(8);
        armed = 1;
        if (__mind_realloc(p, 0) != 0 || __mind_realloc(0, 0) == 0 || __mind_realloc(0, -5) != 0) return 1;
        return __mind_realloc(__mind_alloc(8), -3) != 0 || reallocs != 0;
    }
#endif
    else return 3;
    return 0;
}
"#;
