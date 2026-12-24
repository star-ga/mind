// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

// mind_blas_f32_sum.h — the f32 sums of the BLAS kernels (dot, L1, and dot for
// each row of a matrix), in the order that the language gives ("Order of a sum"):
//   1. the elements are cut into blocks of 4096;
//   2. in a block, 8 lanes start with +0.0 and lane k adds the elements k, k+8, ...;
//   3. the block sum is lane 0, plus the lanes 1 to 7, plus the rest of the block;
//   4. b blocks are joined as (the first p) + (the others), where p is the
//      largest power of two below b, and both sides follow the same rule.
// The scalar and the AVX2 path share the fold and the join. A product is a multiply
// and then an add, never an FMA (`-ffp-contract=off` for the scalar path). So the
// bits are the same on every target and at every length, and they are those of the
// `_v` intrinsics (src/mlir/f32_sum.rs).
// A part of mind_intrinsics.c, not a standalone header: that file includes it once.

#define MIND_BLAS_SUM_BLOCK 4096

#if defined(_MSC_VER) && !defined(__clang__)
#  define MIND_BLAS_NOINLINE __declspec(noinline)
#else
#  define MIND_BLAS_NOINLINE __attribute__((noinline))
#endif

// Step 3, the fold of the lanes: from lane 0 to lane 7, never a pairwise tree.
static inline float mind_blas_hfold8(const float lanes[8]) {
    float s = lanes[0];
    for (int j = 1; j < 8; ++j) {
        s += lanes[j];
    }
    return s;
}

// Bit-exact |x| via clearing the IEEE-754 sign bit — the scalar twin of the
// AVX2 `_mm256_and_ps(d, 0x7fffffff)` mask. Using the identical bit operation
// (not a `d < 0 ? -d : d` branch) keeps the two paths byte-identical even for
// -0.0.
static inline float mind_blas_fabs_bits(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    bits &= 0x7fffffffu;
    float r;
    memcpy(&r, &bits, sizeof(r));
    return r;
}

// ── One block (steps 2 and 3), at most MIND_BLAS_SUM_BLOCK elements ─────────

static float mind_blas_dot_f32_scalar(const float *a, const float *b, int64_t len) {
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int64_t i = 0;
    for (; i + 8 <= len; i += 8) {
        for (int j = 0; j < 8; ++j) {
            acc[j] += a[i + j] * b[i + j];
        }
    }
    float s = mind_blas_hfold8(acc);
    for (; i < len; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

static float mind_blas_dot_l1_f32_scalar(const float *a, const float *b, int64_t len) {
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int64_t i = 0;
    for (; i + 8 <= len; i += 8) {
        for (int j = 0; j < 8; ++j) {
            acc[j] += mind_blas_fabs_bits(a[i + j] - b[i + j]);
        }
    }
    float s = mind_blas_hfold8(acc);
    for (; i < len; ++i) {
        s += mind_blas_fabs_bits(a[i] - b[i]);
    }
    return s;
}

#if MIND_BLAS_X86_64
MIND_TARGET_AVX2
static float mind_blas_dot_f32_avx2(const float *a, const float *b, int64_t len) {
    __m256 acc = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= len; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
    }
    float lanes[8];
    _mm256_storeu_ps(lanes, acc);
    float s = mind_blas_hfold8(lanes);
    for (; i < len; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

MIND_TARGET_AVX2
static float mind_blas_dot_l1_f32_avx2(const float *a, const float *b, int64_t len) {
    // Sign mask: all bits set except the IEEE-754 sign bit -> bitwise AND
    // clears the sign and produces |x| in a single instruction (matches the
    // scalar mind_blas_fabs_bits exactly).
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 acc = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= len; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 d  = _mm256_sub_ps(va, vb);
        d = _mm256_and_ps(d, abs_mask);
        acc = _mm256_add_ps(acc, d);
    }
    float lanes[8];
    _mm256_storeu_ps(lanes, acc);
    float s = mind_blas_hfold8(lanes);
    for (; i < len; ++i) {
        s += mind_blas_fabs_bits(a[i] - b[i]);
    }
    return s;
}
#endif

// ── The join of the blocks (steps 1 and 4) ──────────────────────────────────

typedef float (*mind_blas_block_fn)(const float *a, const float *b, int64_t len);

// The tree of step 4 from left to right, as a binary counter: after block m
// (from 1) the open sums hold 2^i blocks each, one for each bit of m, so block m
// closes as many pairs as m has trailing zero bits. 64 open sums are enough for
// every length. The left part is always the left operand.
// Not inlined, and `block` is the last argument, so that a short vector pays neither
// for the stack of open sums nor for moving `a`, `b` and `len` to other registers.
static MIND_BLAS_NOINLINE float mind_blas_join_blocks(const float *a, const float *b, int64_t len,
                                                      mind_blas_block_fn block) {
    float open[64];
    int top = 0;
    int64_t m = 0;
    for (int64_t i = 0; i < len; i += MIND_BLAS_SUM_BLOCK) {
        int64_t left = len - i;
        float s = block(a + i, b + i, left < MIND_BLAS_SUM_BLOCK ? left : MIND_BLAS_SUM_BLOCK);
        for (int64_t c = ++m; (c & 1) == 0; c >>= 1) {
            s = open[--top] + s;
        }
        open[top++] = s;
    }
    float s = open[--top];
    while (top > 0) {
        s = open[--top] + s;
    }
    return s;
}

// The sum of `len` elements. One block is a direct call: a short vector pays
// nothing for the join.
static inline float mind_blas_sum_blocks(const float *a, const float *b, int64_t len,
                                         mind_blas_block_fn block) {
    if (len <= MIND_BLAS_SUM_BLOCK) return block(a, b, len);
    return mind_blas_join_blocks(a, b, len, block);
}
