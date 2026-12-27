// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

// mind_alloc_guard.h — the allocators (__mind_alloc, __mind_calloc,
// __mind_realloc, __mind_free), the allocation trap of the runtime callers of
// __mind_alloc (vec, map, string, region, file reader), and the range checks of
// vec, map and string.
// A caller that gets 0 from the allocator ends the process with exit code 70
// after ONE fixed line on stderr, "error: runtime allocation trap" and a
// newline (31 bytes): a store through address 0 would corrupt memory instead.
// An index outside its container, a record that cannot be real and a size with
// no i64 value are the bounds trap: exit code 77, no output, before any load or
// store of an element. std.vec, std.map and std.string have the same rules.
// The line of exit code 70 is one write call on a static buffer (no stdio, no heap),
// the same bytes on every run, and the trap writes nothing to stdout. The
// direct contract of __mind_alloc and __mind_calloc is unchanged: 0 for
// bytes <= 0 and for an allocator NULL, with no output. On Windows the trap
// first sets fd 2 to binary mode, so the line stays 31 bytes (text mode would
// write a CR before the newline).
// A part of mind_intrinsics.c, not a standalone header: that file includes it
// once, before the first caller, and mindc splices it into the same single source.
#ifndef MIND_ALLOC_GUARD_H
#define MIND_ALLOC_GUARD_H

#include <string.h>

// MIND_OUT_OF_LINE — one body that its users call. A copy in each of them is what
// clang spends a cold compile on, and a call is nothing beside a growth, a check of a
// view or a write.
#if defined(_MSC_VER) && !defined(__clang__)
#define MIND_OUT_OF_LINE __declspec(noinline)
#else
#define MIND_OUT_OF_LINE __attribute__((noinline))
#endif

// New memory is zero. mind_room is the size that the C library gives a block, at
// least the size asked for. mind_clear_rest clears from byte `at` to that size, so
// a later __mind_realloc, which knows only the room, finds no old byte there. A
// C library copies the whole room when it moves a block.
#if defined(_WIN32)
#  include <malloc.h>
#  define mind_room(p) _msize(p)
#elif defined(__APPLE__)
#  include <malloc/malloc.h>
#  define mind_room(p) malloc_size(p)
#else
#  include <malloc.h>
#  define mind_room(p) malloc_usable_size(p)
#endif
static inline int64_t mind_clear_rest(void *p, size_t at) {
#if defined(__GNUC__)
    // The compiler must not hold p for a block of the size asked for: the room is larger.
    __asm__("" : "+r"(p));
#endif
    size_t room = p ? mind_room(p) : 0;
    if (room > at) memset((char *)p + at, 0, room - at);
    return (int64_t)(uintptr_t)p;
}

// A small block is cleared here: calloc of glibc passes by the list of free
// blocks of the thread. A large one comes from calloc: new pages are zero already.
MIND_EXPORT int64_t __mind_alloc(int64_t bytes) {
    if (bytes <= 0) return 0;
    if (bytes <= 1024) return mind_clear_rest(malloc((size_t)bytes), 0);
    return mind_clear_rest(calloc(1, (size_t)bytes), (size_t)bytes);
}

// __mind_calloc: the `bytes[N].zero()` surface, the same as __mind_alloc.
MIND_EXPORT int64_t __mind_calloc(int64_t bytes) { return __mind_alloc(bytes); }

// Defined with the region frames: a free and a move of a block tell each open
// frame, so a region exit frees a live block one time and no other block.
static void mind_region_retarget(int64_t old_ptr, int64_t new_ptr);

MIND_EXPORT int64_t __mind_free(int64_t addr) {
    mind_region_retarget(addr, 0);
    free((void *)(uintptr_t)addr);
    return 0;
}

MIND_EXPORT int64_t __mind_realloc(int64_t addr, int64_t new_bytes) {
    if (new_bytes <= 0) {
        if (addr == 0 && new_bytes == 0) return __mind_alloc(24);
        if (addr != 0 && new_bytes == 0) __mind_free(addr);
        return 0;
    }
    if (addr == 0) return __mind_alloc(new_bytes);
    size_t at = mind_room((void *)(uintptr_t)addr);
    if (at > (size_t)new_bytes) at = (size_t)new_bytes;
    void *p = realloc((void *)(uintptr_t)addr, (size_t)new_bytes);
    if (p != NULL) mind_region_retarget(addr, (int64_t)(uintptr_t)p);
    return mind_clear_rest(p, at);
}

#define MIND_ALLOC_EXIT_CODE 70

// The one line of the trap. MIND_WRITE is _write on MSVC and write elsewhere.
static const char mind_alloc_trap_line[] = "error: runtime allocation trap\n";

// The bands of one kernel can all stop at the same moment: the first thread writes the
// line and ends the process, each other one waits for that end. On Windows every band
// runs on one thread.
#if !defined(_WIN32)
static int mind_alloc_stopped;
#endif

#if defined(_MSC_VER) && !defined(__clang__)
__declspec(noreturn) static void __mind_alloc_trap(void)
#else
__attribute__((noreturn, cold)) static void __mind_alloc_trap(void)
#endif
{
#if defined(_WIN32)
    (void)_setmode(2, _O_BINARY);  // text mode would write 32 bytes
#endif
#if !defined(_WIN32)
    while (__atomic_exchange_n(&mind_alloc_stopped, 1, __ATOMIC_ACQ_REL) != 0) pause();
#endif
    long long w = MIND_WRITE(2, mind_alloc_trap_line, sizeof mind_alloc_trap_line - 1);
    (void)w;  // a closed stderr loses the line, never the exit
    _Exit(MIND_ALLOC_EXIT_CODE);
}

// MIND_HOT_INLINE — the check of an index and the steps of a string push stay in the
// body of their users.
#if defined(_MSC_VER) && !defined(__clang__)
#define MIND_HOT_INLINE static __forceinline
#else
#define MIND_HOT_INLINE static inline __attribute__((always_inline))
#endif

// mind_alloc_checked(bytes) — __mind_alloc that traps on a 0 result, for a container
// that is made or grows.
static MIND_OUT_OF_LINE int64_t mind_alloc_checked(int64_t bytes) {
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
MIND_EXPORT MIND_LINK_ONLY int64_t __mind_alloc_checked(int64_t bytes) {
    if (bytes <= 0) return 0;
    int64_t p = __mind_alloc(bytes);
    if (p == 0) __mind_alloc_trap();
    return p;
}

// mind_index_trap() — the bounds trap with its line: the language text asks for a
// diagnostic at the stop, and an index is a fault that the program can repair.
static const char mind_index_trap_line[] = "error[E6001]: index out of bounds\n";

#if defined(_MSC_VER) && !defined(__clang__)
__declspec(noreturn) static void mind_index_trap(void)
#else
__attribute__((noreturn, cold)) static void mind_index_trap(void)
#endif
{
#if defined(_WIN32)
    (void)_setmode(2, _O_BINARY);  // text mode would write a CR
#endif
    long long w = MIND_WRITE(2, mind_index_trap_line, sizeof mind_index_trap_line - 1);
    (void)w;  // a closed stderr loses the line, never the exit
    __mind_oob_trap();
}

// mind_check_index(i, len) — the bounds trap unless 0 <= i < len. The compare is
// signed: a record with a length below 0 has no right index.
MIND_HOT_INLINE void mind_check_index(int64_t i, int64_t len) {
    if (i < 0 || i >= len) mind_index_trap();
}

// mind_check_record(addr, len, cap) — the bounds trap for a vec or map record
// that cannot be real: a length below 0 or above the capacity (a negative cap is
// below every length), or a capacity with no buffer.
static void mind_check_record(int64_t addr, int64_t len, int64_t cap) {
    if (len < 0 || len > cap) __mind_oob_trap();
    if (addr == 0 && cap > 0) __mind_oob_trap();
}

// mind_check_view(rec) — the same for a record that may borrow its buffer: with
// capacity 0 the length is what the owner of the buffer gave.
static MIND_OUT_OF_LINE void mind_check_view(int64_t rec) {
    int64_t f[3];  // address, length, capacity
    memcpy(f, (const void *)(uintptr_t)rec, sizeof f);
    if (f[1] < 0 || f[2] < 0 || (f[2] > 0 && f[1] > f[2])) __mind_oob_trap();
    if (f[0] == 0 && (f[1] > 0 || f[2] > 0)) __mind_oob_trap();
}

// mind_check_slots(cap) — the bounds trap for a capacity whose doubled buffer of
// 8 bytes per slot has no i64 size.
static void mind_check_slots(int64_t cap) {
    if (cap > INT64_MAX / 16) __mind_oob_trap();
}

// mind_grow_cap(cap) — the capacity after one growth (0 -> 4, then doubled), for
// a cap that mind_check_slots took.
static int64_t mind_grow_cap(int64_t cap) {
    return (cap == 0) ? 4 : cap * 2;
}

#endif  /* MIND_ALLOC_GUARD_H */
