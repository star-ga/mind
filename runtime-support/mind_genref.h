// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

// mind_genref.h — RFC 0010 Phase J-B: GenRef generation-checked references
// (Tier 3). A part of mind_intrinsics.c, not a standalone header: that file
// includes it once, after the region frames, and mindc splices it into the
// same single source.
//
// A GenRef<T> is a 64-bit opaque handle that packs a slot index and a
// generation counter, giving safe access to long-lived heap allocations
// that can outlive the scope that created them.
//
// Handle encoding: bits [63:32] slot index, bits [31:0] generation. A valid
// live handle is never 0 (generations start at 1).
//
// Table: a growable array of GenRefSlot (initial capacity 16, doubled in
// size_t arithmetic, at most 2^32 slots). The table uses malloc/realloc
// directly: it is not a region allocation. Free slots form a LIFO list, so an
// allocation takes O(1) work whatever the count of live handles.
//
// Spent generation (RFC 0010 §7): a slot whose generation reaches 2^32 - 1 is
// retired at its last free. It never goes back on the free list, so no handle
// of an old generation can match it again, and the process goes on.
//
// Threads: one spin lock guards the table. The allocation and the free of the
// block itself run outside the lock.
//
// Processes: a fork takes the lock first and both processes release it, so a
// child gets a whole table and a free lock. fork() does it by a handler,
// __mind_sys_fork by its own two calls. The first lock sets the handler.
#ifndef MIND_GENREF_H
#define MIND_GENREF_H

#if !defined(_WIN32)
#  include <pthread.h>
#endif

#define MIND_GENREF_INIT_CAP 16
#define MIND_GENREF_NO_SLOT 0xFFFFFFFFu
#define MIND_GENREF_GEN_LAST 0xFFFFFFFFu

typedef struct {
    void    *ptr;        /* live allocation, or NULL when the slot is free */
    uint32_t generation; /* bumped on every gen_free of this slot          */
    uint32_t next_free;  /* next slot of the free list, or NO_SLOT          */
    int      in_use;     /* 1 if the slot holds a live allocation          */
} GenRefSlot;

static GenRefSlot *genref_table     = NULL;
static uint32_t    genref_cap       = 0;
static uint32_t    genref_len       = 0;
static uint32_t    genref_free_head = MIND_GENREF_NO_SLOT;

#if defined(_MSC_VER) && !defined(__clang__)
static volatile long genref_lock_word = 0;
#  define MIND_GENREF_SPIN()   while (_InterlockedExchange(&genref_lock_word, 1)) { }
#  define MIND_GENREF_UNLOCK() _InterlockedExchange(&genref_lock_word, 0)
#else
static int genref_lock_word = 0;
#  define MIND_GENREF_SPIN()   while (__atomic_exchange_n(&genref_lock_word, 1, __ATOMIC_ACQUIRE)) { }
#  define MIND_GENREF_UNLOCK() __atomic_store_n(&genref_lock_word, 0, __ATOMIC_RELEASE)
#endif

static inline void mind_genref_hold(void) { MIND_GENREF_SPIN(); }
static inline void mind_genref_let(void) { MIND_GENREF_UNLOCK(); }

#if defined(_WIN32)
#  define MIND_GENREF_LOCK() MIND_GENREF_SPIN()
#else
static pthread_once_t genref_fork_once = PTHREAD_ONCE_INIT;
static void genref_fork_rule(void) {
    if (pthread_atfork(mind_genref_hold, mind_genref_let, mind_genref_let) != 0) __mind_alloc_trap();
}
#  define MIND_GENREF_LOCK() do { pthread_once(&genref_fork_once, genref_fork_rule); MIND_GENREF_SPIN(); } while (0)
#endif

// Initialise slots [from, to) as never-used: generation 1 (so pack != 0).
static void genref_init_slots(GenRefSlot *t, uint32_t from, uint32_t to) {
    for (uint32_t k = from; k < to; ++k) {
        t[k].ptr        = NULL;
        t[k].generation = 1;
        t[k].next_free  = MIND_GENREF_NO_SLOT;
        t[k].in_use     = 0;
    }
}

// Lazy initialise the table on first use. Caller holds the lock.
static void genref_ensure_init(void) {
    if (genref_table != NULL) return;
    genref_table = (GenRefSlot *)malloc((size_t)MIND_GENREF_INIT_CAP * sizeof(GenRefSlot));
    if (!genref_table) __mind_alloc_trap();
    genref_init_slots(genref_table, 0, MIND_GENREF_INIT_CAP);
    genref_cap = MIND_GENREF_INIT_CAP;
    genref_len = 0;
    genref_free_head = MIND_GENREF_NO_SLOT;
}

static inline int64_t genref_pack(uint32_t slot, uint32_t gen) {
    return (int64_t)(((uint64_t)slot << 32) | (uint64_t)gen);
}

static inline uint32_t genref_slot(int64_t handle) {
    return (uint32_t)((uint64_t)handle >> 32);
}

static inline uint32_t genref_gen(int64_t handle) {
    return (uint32_t)((uint64_t)handle & 0xFFFFFFFFu);
}

// A slot for a new allocation: the head of the free list, else a new slot
// (the table grows when full). Caller holds the lock. Traps when the table
// cannot grow (no memory, or 2^32 slots in use).
static uint32_t genref_take_slot(void) {
    if (genref_free_head != MIND_GENREF_NO_SLOT) {
        uint32_t slot = genref_free_head;
        genref_free_head = genref_table[slot].next_free;
        genref_table[slot].next_free = MIND_GENREF_NO_SLOT;
        return slot;
    }
    if (genref_len == MIND_GENREF_NO_SLOT) __mind_alloc_trap();
    if (genref_len >= genref_cap) {
        size_t new_cap = (size_t)genref_cap * 2;
        if (new_cap > (size_t)MIND_GENREF_NO_SLOT) new_cap = (size_t)MIND_GENREF_NO_SLOT;
        if (new_cap > SIZE_MAX / sizeof(GenRefSlot)) __mind_alloc_trap();
        GenRefSlot *t = (GenRefSlot *)realloc(genref_table, new_cap * sizeof(GenRefSlot));
        if (!t) __mind_alloc_trap();
        genref_init_slots(t, genref_cap, (uint32_t)new_cap);
        genref_table = t;
        genref_cap   = (uint32_t)new_cap;
    }
    return genref_len++;
}

// __mind_gen_alloc(bytes) — allocate `bytes` bytes and return a packed
// (slot, generation) handle. 0 for bytes <= 0. An allocator NULL ends the
// process with the allocation trap (exit 70, one fixed stderr line).
MIND_EXPORT int64_t __mind_gen_alloc(int64_t bytes) {
    if (bytes <= 0) return 0;
    void *p = (void *)(uintptr_t)mind_alloc_checked(bytes); /* zeroed */
    MIND_GENREF_LOCK();
    genref_ensure_init();
    uint32_t slot = genref_take_slot();
    /* The generation is kept on reuse, so a stale handle never matches. */
    genref_table[slot].ptr    = p;
    genref_table[slot].in_use = 1;
    int64_t handle = genref_pack(slot, genref_table[slot].generation);
    MIND_GENREF_UNLOCK();
    return handle;
}

// __mind_gen_deref(handle) — the live pointer when the handle's generation
// matches a live slot, else 0 (freed, stale or invalid). The caller's guard
// branches on 0 (`safety::genref_unchecked_deref` checks that at compile time).
MIND_EXPORT int64_t __mind_gen_deref(int64_t handle) {
    if (handle == 0) return 0;
    uint32_t slot = genref_slot(handle);
    uint32_t gen  = genref_gen(handle);
    int64_t out = 0;
    MIND_GENREF_LOCK();
    if (genref_table != NULL && slot < genref_len &&
        genref_table[slot].generation == gen && genref_table[slot].in_use) {
        out = (int64_t)(uintptr_t)genref_table[slot].ptr;
    }
    MIND_GENREF_UNLOCK();
    return out;
}

// __mind_gen_free(handle) — free the block and bump the slot's generation, so
// surviving handles of the old generation deref to 0. A stale or double free
// is a no-op. A slot at the last generation is retired (see the file head).
MIND_EXPORT int64_t __mind_gen_free(int64_t handle) {
    if (handle == 0) return 0;
    uint32_t slot = genref_slot(handle);
    uint32_t gen  = genref_gen(handle);
    void *p = NULL;
    MIND_GENREF_LOCK();
    if (genref_table != NULL && slot < genref_len &&
        genref_table[slot].generation == gen && genref_table[slot].in_use) {
        p = genref_table[slot].ptr;
        genref_table[slot].ptr    = NULL;
        genref_table[slot].in_use = 0;
        if (genref_table[slot].generation != MIND_GENREF_GEN_LAST) {
            genref_table[slot].generation++;
            genref_table[slot].next_free = genref_free_head;
            genref_free_head = slot;
        }
    }
    MIND_GENREF_UNLOCK();
    free(p);
    return 0;
}

#endif  /* MIND_GENREF_H */
