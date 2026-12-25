// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

// mind_x86_intrin.h — the x86 SIMD intrinsics of the BLAS kernels: SSE, SSE2,
// AVX and AVX2, and nothing else.
// clang spends a tenth of a cold compile on the headers behind <immintrin.h>, of
// which the kernels use 27 functions. So clang gets just these, each as the plain
// vector operation that the header of clang 20.1.8 or its code generator makes of it.
// The emitted object is byte-identical to the one from <immintrin.h> (a test compares
// them). Any other compiler, a clang without one of the four builtins, or
// -DMIND_X86_INTRIN_FULL takes <immintrin.h>.
// A part of mind_intrinsics.c, not a standalone header: that file includes it
// once, inside its x86-64 branch, and mindc splices it into the same single
// source.
#ifndef MIND_X86_INTRIN_H
#define MIND_X86_INTRIN_H

#if defined(__clang__) && !defined(_MSC_VER) && !defined(MIND_X86_INTRIN_FULL)
#  if __has_builtin(__builtin_elementwise_max) && __has_builtin(__builtin_elementwise_min) && \
      __has_builtin(__builtin_convertvector) && __has_builtin(__builtin_shufflevector)
#    define MIND_X86_INTRIN_SLIM 1
#  endif
#endif

#ifdef MIND_X86_INTRIN_SLIM
typedef float __m256 __attribute__((__vector_size__(32), __aligned__(32)));
typedef float __m256_u __attribute__((__vector_size__(32), __aligned__(1)));
typedef long long __m256i __attribute__((__vector_size__(32), __aligned__(32)));
typedef long long __m256i_u __attribute__((__vector_size__(32), __aligned__(1)));
typedef long long __m128i __attribute__((__vector_size__(16), __aligned__(16)));
typedef unsigned int mind_v4su __attribute__((__vector_size__(16)));
typedef int mind_v8si __attribute__((__vector_size__(32)));
typedef unsigned int mind_v8su __attribute__((__vector_size__(32)));
typedef long long mind_v4di __attribute__((__vector_size__(32)));
typedef unsigned long long mind_v4du __attribute__((__vector_size__(32)));
#  define MIND_VEC(type) static __inline__ type \
    __attribute__((__always_inline__, __nodebug__, __target__("avx2"), __min_vector_width__(256)))
MIND_VEC(__m256) _mm256_setzero_ps(void) { return (__m256){0, 0, 0, 0, 0, 0, 0, 0}; }
MIND_VEC(__m256) _mm256_add_ps(__m256 a, __m256 b) { return a + b; }
MIND_VEC(__m256) _mm256_sub_ps(__m256 a, __m256 b) { return a - b; }
MIND_VEC(__m256) _mm256_mul_ps(__m256 a, __m256 b) { return a * b; }
MIND_VEC(__m256) _mm256_and_ps(__m256 a, __m256 b) { return (__m256)((mind_v8su)a & (mind_v8su)b); }
MIND_VEC(__m256) _mm256_castsi256_ps(__m256i a) { return (__m256)a; }
MIND_VEC(__m256i) _mm256_castps_si256(__m256 a) { return (__m256i)a; }
MIND_VEC(__m256) _mm256_loadu_ps(const float *p) {
    struct load { __m256_u v; } __attribute__((__packed__, __may_alias__));
    return ((const struct load *)p)->v;
}
MIND_VEC(void) _mm256_storeu_ps(float *p, __m256 a) {
    struct store { __m256_u v; } __attribute__((__packed__, __may_alias__));
    ((struct store *)p)->v = a;
}
MIND_VEC(__m256i) _mm256_loadu_si256(const __m256i_u *p) {
    struct load { __m256i_u v; } __attribute__((__packed__, __may_alias__));
    return ((const struct load *)p)->v;
}
MIND_VEC(void) _mm256_storeu_si256(__m256i_u *p, __m256i a) {
    struct store { __m256i_u v; } __attribute__((__packed__, __may_alias__));
    ((struct store *)p)->v = a;
}
MIND_VEC(void) _mm256_store_si256(__m256i *p, __m256i a) { *p = a; }
MIND_VEC(__m256i) _mm256_setzero_si256(void) { return (__m256i){0, 0, 0, 0}; }
MIND_VEC(__m256i) _mm256_set1_epi32(int i) { return (__m256i)(mind_v8si){i, i, i, i, i, i, i, i}; }
MIND_VEC(__m256i) _mm256_and_si256(__m256i a, __m256i b) { return (__m256i)((mind_v4du)a & (mind_v4du)b); }
MIND_VEC(__m256i) _mm256_or_si256(__m256i a, __m256i b) { return (__m256i)((mind_v4du)a | (mind_v4du)b); }
MIND_VEC(__m256i) _mm256_add_epi64(__m256i a, __m256i b) { return (__m256i)((mind_v4du)a + (mind_v4du)b); }
MIND_VEC(__m256i) _mm256_sub_epi32(__m256i a, __m256i b) { return (__m256i)((mind_v8su)a - (mind_v8su)b); }
MIND_VEC(__m256i) _mm256_cmpgt_epi64(__m256i a, __m256i b) { return (__m256i)((mind_v4di)a > (mind_v4di)b); }
MIND_VEC(__m256i) _mm256_max_epi32(__m256i a, __m256i b) {
    return (__m256i)__builtin_elementwise_max((mind_v8si)a, (mind_v8si)b);
}
MIND_VEC(__m256i) _mm256_min_epi32(__m256i a, __m256i b) {
    return (__m256i)__builtin_elementwise_min((mind_v8si)a, (mind_v8si)b);
}
MIND_VEC(__m256i) _mm256_mul_epi32(__m256i a, __m256i b) {
    return (__m256i)(((mind_v4di)a << 32 >> 32) * ((mind_v4di)b << 32 >> 32));
}
MIND_VEC(__m256i) _mm256_slli_epi64(__m256i a, int n) { return (__m256i)((mind_v4du)a << n); }
MIND_VEC(__m256i) _mm256_srli_epi64(__m256i a, int n) { return (__m256i)((mind_v4du)a >> n); }
MIND_VEC(__m256i) _mm256_cvtepu32_epi64(__m128i a) {
    return (__m256i)__builtin_convertvector((mind_v4su)a, mind_v4di);
}
MIND_VEC(__m128i) _mm256_castsi256_si128(__m256i a) { return __builtin_shufflevector(a, a, 0, 1); }
#  define _mm256_extracti128_si256(a, n) __builtin_shufflevector(a, a, 2 * (n), 2 * (n) + 1)
#else
#  include <immintrin.h>
#endif

#endif  /* MIND_X86_INTRIN_H */
