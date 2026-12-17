// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

// mind_string_push.h — the std.string capacity policy shim and the one-byte
// string push (string_push_capacity, mind_string_cap_for, mind_string_append,
// string_push_byte).
// A part of mind_intrinsics.c, not a standalone header: that file includes it
// once, after the heap helpers and the allocation guard this code calls, and
// mindc splices it into the same single source.
#ifndef MIND_STRING_PUSH_H
#define MIND_STRING_PUSH_H

// Reference shim for the checked std.string capacity policy. This is not
// compiler/theorem authority; explicitly embedded MIND tests exercise the
// actual standard-library body independently of these weak compatibility names.
MIND_EXPORT_WEAK int64_t string_push_capacity(int64_t len, int64_t cap) {
    if (len < 0 || cap < 0 || len == INT64_MAX) return 0;
    if (cap > 0) {
        if (len > cap) return 0;
        if (len < cap) return cap;
    }
    int64_t needed = len + 1;
    int64_t next = cap == 0 ? 16 : cap;
    while (next < needed) {
        next = next > INT64_MAX / 2 ? needed : next * 2;
    }
    return next;
}

// mind_bit_length_u64(q) — the number of bits of q (0 for 0): six fixed
// compare-and-shift steps, no loop. The portable form: a compiler builtin is
// not on every compiler that builds this file.
MIND_HOT_INLINE int mind_bit_length_u64(uint64_t q) {
    int k = 0;
    if (q >> 32) { k += 32; q >>= 32; }
    if (q >> 16) { k += 16; q >>= 16; }
    if (q >> 8) { k += 8; q >>= 8; }
    if (q >> 4) { k += 4; q >>= 4; }
    if (q >> 2) { k += 2; q >>= 2; }
    if (q >> 1) { k += 1; q >>= 1; }
    return k + (int)q;
}

// mind_string_cap_for(len, cap, n) — the capacity that n appends of one byte
// each give under string_push_capacity (0 when the record is not valid), in
// closed form: the cost does not depend on n. Each step grows only at
// len + k == cap, so the result is the first capacity of the doubling chain
// (16 or cap, then x2, or `need` past INT64_MAX / 2) that holds len + n bytes.
// With c the first chain member, k = bit length of (len + n - 1) / c is the
// count of doublings that the loop made, and the loop stopped doubling at the
// first member above INT64_MAX / 2: that member is then `need` itself.
// The loop it replaced, for n = 0 to 65536, is the oracle of
// tests/string_runtime_shim_run.rs. n <= 0 is no step: the capacity is as given.
MIND_HOT_INLINE int64_t mind_string_cap_for(int64_t len, int64_t cap, int64_t n) {
    if (n <= 0) return cap;
    // The last step is at length len + n - 1, and string_push_capacity refuses INT64_MAX.
    if (len < 0 || cap < 0 || len > INT64_MAX - n || (cap > 0 && len > cap)) return 0;
    int64_t need = len + n;
    int64_t c = (cap == 0) ? 16 : cap;
    if (need <= c) return c;
    int k = mind_bit_length_u64((uint64_t)((need - 1) / c));
    return (c <= ((INT64_MAX / 2) >> (k - 1))) ? (c << k) : need;
}

// mind_string_append(s, src, n) — the header form of every string push: a
// NEW header that holds the bytes of `s` and then the n bytes at `src`. Spare
// capacity of an owned `s` is used in place. A growth takes a new buffer and
// copies; it never frees or reallocs the buffer of `s`, because an older
// header, or a region frame, can still reach it. That old buffer stays
// allocated (a known limit until the container model changes). cap 0 is a
// borrowed buffer: it is never written, an append always copies it.
MIND_HOT_INLINE int64_t mind_string_append(int64_t s, const unsigned char *src, int64_t n) {
    int64_t base = __mind_load_i64(s);
    int64_t len = __mind_load_i64(s + 8);
    int64_t cap = __mind_load_i64(s + 16);
    int64_t new_cap = mind_string_cap_for(len, cap, n);
    if (new_cap <= 0 && n > 0) __mind_alloc_trap();
    int64_t new_base = base;
    if (cap == 0 || new_cap != cap) {
        new_base = (new_cap > 0) ? mind_alloc_checked(new_cap) : 0;
        if (len > 0) {
            memcpy((void *)(uintptr_t)new_base,
                   (const void *)(uintptr_t)base, (size_t)len);
        }
    } else if (new_base == 0 && (len > 0 || n > 0)) {
        __mind_alloc_trap();
    }
    if (n > 0) {
        memcpy((void *)(uintptr_t)(new_base + len), src, (size_t)n);
    }
    int64_t rec = mind_alloc_checked(24);
    __mind_store_i64(rec, new_base);
    __mind_store_i64(rec + 8, len + n);
    __mind_store_i64(rec + 16, new_cap);
    return rec;
}

// Same valid-live-String/representable-append/allocation preconditions as the
// MIND body. Returns a new header (mind_string_append): the old header keeps
// reading its own bytes after a growth.
MIND_EXPORT_WEAK int64_t string_push_byte(int64_t s, int64_t b) {
    unsigned char byte = (unsigned char)b;
    return mind_string_append(s, &byte, 1);
}

#endif  /* MIND_STRING_PUSH_H */
