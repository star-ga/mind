// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

// mind_x86_intrin.h — the x86 SIMD intrinsics of the BLAS kernels: SSE, SSE2,
// AVX and AVX2, and nothing else.
// clang parses every ISA header in <immintrin.h>, among them the AVX-512 and
// AMX headers that no kernel uses (39 of them in clang 20.1.8). Here clang
// takes only the four family headers that the kernels use. On clang 20.1.8
// the clang -O2 step of a cold compile goes from 2 266 M to 1 412 M
// instructions. The AVX and AVX2 headers refuse to be included except through
// <immintrin.h>: they test the guard __IMMINTRIN_H, so this file defines it
// first. The emitted object is byte-identical to the one that <immintrin.h>
// gives (a test compares them). Any other compiler, a clang with a header
// missing, or -DMIND_X86_INTRIN_FULL takes <immintrin.h> as before.
// A part of mind_intrinsics.c, not a standalone header: that file includes it
// once, inside its x86-64 branch, and mindc splices it into the same single
// source.
#ifndef MIND_X86_INTRIN_H
#define MIND_X86_INTRIN_H

#if defined(__clang__) && !defined(_MSC_VER) && !defined(MIND_X86_INTRIN_FULL) && \
    defined(__has_include)
#  if __has_include(<xmmintrin.h>) && __has_include(<emmintrin.h>) && \
      __has_include(<avxintrin.h>) && __has_include(<avx2intrin.h>)
#    define MIND_X86_INTRIN_SLIM 1
#  endif
#endif

#ifdef MIND_X86_INTRIN_SLIM
#  define __IMMINTRIN_H
#  include <xmmintrin.h>
#  include <emmintrin.h>
#  include <avxintrin.h>
#  include <avx2intrin.h>
#else
#  include <immintrin.h>
#endif

#endif  /* MIND_X86_INTRIN_H */
