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

// mind_string_grow(s, new_cap, pad) — the buffer of the record `s`, moved to a
// new one of new_cap + pad bytes when the capacity changes.
// cap 0 is a borrowed buffer: it is never written, a growth always copies it.
// shortcut: a growth does not free the old buffer, because a record made by
// hand from string_addr can still read it; free it once no such record is left.
MIND_HOT_INLINE int64_t mind_string_grow(int64_t s, int64_t new_cap, int64_t pad) {
    int64_t base = __mind_load_i64(s);
    int64_t len = __mind_load_i64(s + 8);
    int64_t cap = __mind_load_i64(s + 16);
    if (new_cap == cap) return base;
    int64_t new_base = (new_cap > 0) ? mind_alloc_checked(new_cap + pad) : 0;
    if (len > 0) {
        memcpy((void *)(uintptr_t)new_base,
               (const void *)(uintptr_t)base, (size_t)len);
    }
    return new_base;
}

// mind_string_set(s, base, len, cap) — the fields of the record `s`; returns `s`.
MIND_HOT_INLINE int64_t mind_string_set(int64_t s, int64_t base, int64_t len, int64_t cap) {
    __mind_store_i64(s, base);
    __mind_store_i64(s + 8, len);
    __mind_store_i64(s + 16, cap);
    return s;
}

// __mind_string_record(lit) — a new record with the fields of the read-only
// record of a String literal. The compiler calls it where a change can reach
// the literal; the bytes stay shared until the first push copies them (cap 0).
MIND_EXPORT MIND_LINK_ONLY int64_t __mind_string_record(int64_t lit) {
    return mind_string_set(mind_alloc_checked(24), __mind_load_i64(lit),
                           __mind_load_i64(lit + 8), __mind_load_i64(lit + 16));
}

// mind_string_append(s, src, n) — every string push: the n bytes at `src` go
// behind the bytes of the record `s`, and `s` itself comes back, so every name
// of the record sees them. Spare capacity of an owned buffer is used in place.
// A record that cannot be real, or a length with no i64 value, is the bounds
// trap.
MIND_HOT_INLINE int64_t mind_string_append(int64_t s, const unsigned char *src, int64_t n) {
    int64_t base = __mind_load_i64(s);
    int64_t len = __mind_load_i64(s + 8);
    int64_t cap = __mind_load_i64(s + 16);
    int64_t new_cap = mind_string_cap_for(len, cap, n);
    if (new_cap <= 0 && n > 0) __mind_oob_trap();
    if (base == 0 && (len > 0 || cap > 0)) __mind_oob_trap();
    base = mind_string_grow(s, new_cap, 0);
    if (n > 0) {
        memcpy((void *)(uintptr_t)(base + len), src, (size_t)n);
    }
    return mind_string_set(s, base, len + n, new_cap);
}

// Same valid-live-String/representable-append/allocation preconditions as the
// MIND body. Changes the record `s` and returns it (mind_string_append).
MIND_EXPORT_WEAK int64_t string_push_byte(int64_t s, int64_t b) {
    unsigned char byte = (unsigned char)b;
    return mind_string_append(s, &byte, 1);
}

// string_validate_utf8 — RFC 3629. 0 when the bytes are well-formed, else
// -(index + 1) of the first bad sequence. Noncharacters are well-formed.
// The pure-MIND body in std/string.mind is the same rule.
static int mind_utf8_span(int b0) {
    if (b0 < 128) return 1;
    if (b0 < 194) return 0;
    if (b0 < 224) return 2;
    if (b0 < 240) return 3;
    if (b0 < 245) return 4;
    return 0;
}

MIND_EXPORT_WEAK int64_t string_validate_utf8(int64_t s) {
    int64_t n = __mind_load_i64(s + 8);
    int64_t base = __mind_load_i64(s);
    int64_t i = 0;
    if (n < 0) return -1;
    while (i < n) {
        int b0 = (int)(__mind_load_i8(base + i) & 255);
        int w = mind_utf8_span(b0);
        if (w == 0 || i > n - (int64_t)w) return -(i + 1);
        if (w > 1) {
            int b1 = (int)(__mind_load_i8(base + i + 1) & 255);
            int lo = 128;
            int hi = 191;
            int k;
            if (b0 == 224) lo = 160;
            if (b0 == 237) hi = 159;
            if (b0 == 240) lo = 144;
            if (b0 == 244) hi = 143;
            if (b1 < lo || b1 > hi) return -(i + 1);
            for (k = 2; k < w; k++) {
                int bk = (int)(__mind_load_i8(base + i + k) & 255);
                if (bk < 128 || bk > 191) return -(i + 1);
            }
        }
        i += w;
    }
    return 0;
}

#endif  /* MIND_STRING_PUSH_H */
