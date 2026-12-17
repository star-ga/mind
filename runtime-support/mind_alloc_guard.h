// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

// mind_alloc_guard.h — the allocation trap and the record checks of the
// runtime callers of __mind_alloc (vec, map, string, region, file reader).
// A caller that gets 0 from the allocator, or reads a record whose length and
// capacity cannot be real, ends the process with exit code 70 after ONE fixed
// line on stderr, "error: runtime allocation trap" and a newline (31 bytes):
// a store through address 0 or through a wrapped size would corrupt memory
// instead. The line is one write call on a static buffer (no stdio, no heap),
// the same bytes on every run, and the trap writes nothing to stdout. The
// direct contract of __mind_alloc and __mind_calloc is unchanged: 0 for
// bytes <= 0 and for an allocator NULL, with no output. On Windows the trap
// first sets fd 2 to binary mode, so the line stays 31 bytes (text mode would
// write a CR before the newline).
// A part of mind_intrinsics.c, not a standalone header: that file includes it
// once, after __mind_alloc, and mindc splices it into the same single source.
#ifndef MIND_ALLOC_GUARD_H
#define MIND_ALLOC_GUARD_H

#define MIND_ALLOC_EXIT_CODE 70

// The one line of the trap. MIND_WRITE is _write on MSVC and write elsewhere.
static const char mind_alloc_trap_line[] = "error: runtime allocation trap\n";

#if defined(_MSC_VER) && !defined(__clang__)
__declspec(noreturn) static void __mind_alloc_trap(void)
#else
__attribute__((noreturn, cold)) static void __mind_alloc_trap(void)
#endif
{
#if defined(_WIN32)
    (void)_setmode(2, _O_BINARY);  // text mode would write 32 bytes
#endif
    long long w = MIND_WRITE(2, mind_alloc_trap_line, sizeof mind_alloc_trap_line - 1);
    (void)w;  // a closed stderr loses the line, never the exit
    _Exit(MIND_ALLOC_EXIT_CODE);
}

// MIND_HOT_INLINE — the hot string push keeps its allocations in the body of
// string_push_byte, as before the trap checks went in.
#if defined(_MSC_VER) && !defined(__clang__)
#define MIND_HOT_INLINE static __forceinline
#else
#define MIND_HOT_INLINE static inline __attribute__((always_inline))
#endif

// mind_alloc_checked(bytes) — __mind_alloc that traps on a 0 result.
MIND_HOT_INLINE int64_t mind_alloc_checked(int64_t bytes) {
    int64_t p = __mind_alloc(bytes);
    if (p == 0) __mind_alloc_trap();
    return p;
}

// __mind_alloc_checked(bytes) — the allocator of the record sites that the
// compiler makes (struct, tuple and enum constructor literals): 0 for bytes <=
// 0 with no allocator call (an empty record is 0), and the exit-70 trap on a 0
// result for a positive size. A call written in user code stays __mind_alloc.
// The body does not call mind_alloc_checked: the NULL-injection probe of
// tests/std_surface_vec_zeroed.rs cannot reach this export, so a call there
// would be a site that no probe turns red (tests/alloc_checked_sites.rs does).
MIND_EXPORT int64_t __mind_alloc_checked(int64_t bytes) {
    if (bytes <= 0) return 0;
    int64_t p = __mind_alloc(bytes);
    if (p == 0) __mind_alloc_trap();
    return p;
}

// mind_check_len_cap(len, cap) — traps on a vec or map record that cannot be
// real: a negative len, or a len above its cap (a negative cap is a len above
// its cap for every len >= 0).
static void mind_check_len_cap(int64_t len, int64_t cap) {
    if (len < 0 || len > cap) __mind_alloc_trap();
}

// mind_grow_cap(cap) — the capacity after one growth (0 -> 4, then doubled).
// Traps when the doubling, or the 2 x 8 bytes per slot of a map, would wrap.
static int64_t mind_grow_cap(int64_t cap) {
    if (cap > INT64_MAX / 16) __mind_alloc_trap();
    return (cap == 0) ? 4 : cap * 2;
}

#endif  /* MIND_ALLOC_GUARD_H */
