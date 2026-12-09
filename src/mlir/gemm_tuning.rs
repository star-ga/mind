// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Part of the MIND project (Machine Intelligence Native Design).

//! Cache-blocking knobs for the fused Q16.16 GEMM macro-kernel.
//!
//! These constants drive the BLIS-style loop nest
//! `jc → ic → pc → jr → ir → microkernel` emitted by
//! `emit_vec_matmul_mm_q16` (single-thread) and `emit_mm_q16_row_band` (the
//! per-thread band kernel the multithreaded wrapper composes). They are the
//! ONLY thing an autotuner needs to sweep — the kernel logic is invariant to
//! the values; only locality (and therefore throughput) changes.
//!
//! ## Why blocking and why these numbers (Haswell: L1d 32 KiB, L2 256 KiB/core)
//!
//! Without K-blocking the inner reduction streams a `K`-deep B column panel for
//! every output tile, so the working set scales with `K`; at `K = 512` the
//! K×N B panel is 512 KiB and falls out of L2, collapsing throughput
//! (measured 4.5 → 2.56 GMAC/s, 64³ → 512³). Splitting the K reduction into
//! `KC`-deep panels and accumulating panel-partials in an i64 C-scratch tile
//! bounds the resident set independently of `K`.
//!
//! Bit-identity holds because each product is shifted `>> 16` to a fixed i64
//! BEFORE summing, and i64 add is associative + commutative: the panel-partial
//! sums add to exactly the full-K sum, truncated once at the end. Packing the
//! A/B panels into contiguous scratch is pure data movement, so it does not
//! perturb a single output byte either.
//!
//! Working-set budget at the chosen point (`MC=64, KC=256, NC=128`):
//!   * i64 C-scratch tile  `MC*NC*8 = 64 KiB`  → resides across the pc loop
//!   * packed B panel       `KC*NC*4 = 128 KiB` → reused across the ic loop
//!   * packed A panel       `MC*KC*4 = 64 KiB`  → reused across the jr loop
//! The packed B panel (128 KiB) is the largest reused tile and the A panel +
//! C-scratch (128 KiB together) fit alongside it inside the 256 KiB L2; the
//! `MR×NR` microkernel inputs stream from L1. Total per-call scratch is
//! `64 + 128 + 64 = 256 KiB`, allocated once per kernel invocation on the
//! stack (`llvm.alloca`, compile-time-constant extent — statically reserved,
//! no pointer bits leak into the artifact). In the multithreaded path each
//! worker is a distinct function activation, so its scratch is private by
//! construction (no shared accumulator, no data race).
//!
//! An autotuner may sweep `Q16_MC / Q16_KC / Q16_NC` freely; the emitter
//! handles every `M%MC / N%NC / K%KC / N%NR / M%MR` remainder. `Q16_MR` and
//! `Q16_NR` are the register-tile dimensions (4 rows × an 8-wide i64 column
//! vector) and are wired into the microkernel's accumulator shape; changing
//! them requires the matching accumulator-vector edits, so they are pinned.

/// Row block — rows of C (and of the packed A panel) held resident per `ic`
/// step. `MC * NC * 8` (the i64 C-scratch) and `MC * KC * 4` (packed A) must
/// fit L2 alongside the packed B panel.
pub const Q16_MC: usize = 64;

/// K panel depth — the reduction is split into `KC`-deep panels so the resident
/// B/A working set is independent of the full `K`. THE knob that was missing.
pub const Q16_KC: usize = 256;

/// Column block — columns of C (and of the packed B panel) held resident per
/// `jc` step. `KC * NC * 4` (packed B) is the largest reused tile.
pub const Q16_NC: usize = 128;

/// Size-threshold for the BLIS-vs-simple GEMM dispatch (Q16 and int8 tiers).
///
/// The BLIS macro-kernel (`emit_mm_q16_blocked` / `emit_mm_i8_blocked`) pays a
/// fixed packing + C-scratch-init cost per call that only amortises once the
/// problem is large enough that the K-deep B panel would otherwise spill cache.
/// For small shapes — where the whole problem already fits L1/L2 — that
/// overhead dominates and the simpler fused outer-product kernel
/// (`emit_mm_q16_row_band` over the full `[0, M)` row range, the pre-BLIS form)
/// is faster. The emitted GEMM therefore branches at runtime on
/// `max(M, N, K) < Q16_BLIS_MIN_DIM`: below the threshold it runs the simple
/// kernel, at or above it runs the BLIS-blocked kernel.
///
/// CRITICAL: the two paths are BYTE-IDENTICAL by construction — same per-term
/// `arith.shrsi >> 16` (int8: none), same associative i64 reduction, single
/// i64→i32 truncation at the store. The dispatch only changes tiling, never the
/// math, so the cross-substrate canary hashes (`92e2cb75` Q16, `917d353b` int8)
/// are independent of which path a given shape takes. An autotuner may sweep
/// this value freely without perturbing a single output byte.
pub const Q16_BLIS_MIN_DIM: usize = 256;

/// Register-tile rows: independent `MR` accumulator chains in the microkernel.
/// Pinned — the accumulator shape in the emitter depends on it.
pub const Q16_MR: usize = 4;

/// Register-tile columns: width of the `vector<NRxi64>` column accumulator.
/// Pinned — the accumulator vector type in the emitter depends on it.
pub const Q16_NR: usize = 8;

// ── int8 "det.igemm" tier ────────────────────────────────────────────────────
//
// The fused int8 GEMM (`__mind_blas_matmul_mm_i8_v`) reuses the EXACT BLIS loop
// nest as the Q16 kernel, with two differences that do not change the working-set
// budget: (1) A/B source elements are 1-byte i8 (sign-extended once during the
// pack into the i32 packed panels — the panels stay i32, identical extent to the
// Q16 panels), and (2) the microkernel performs a pure integer multiply-add with
// NO `>> 16` shift (int8 is integer, not fixed-point). The C-scratch accumulates
// i64 and is truncated to i32 once at the store. Because the packed panels and
// C-scratch keep the Q16 element sizes (i32 / i64), the L2 budget reasoned about
// for Q16_MC/KC/NC holds unchanged, so the int8 tier reuses the same numbers.
//
// Byte-identity / overflow: each product is `(i32)a*(i32)b` with |a|,|b| ≤ 128,
// so |product| ≤ 16384 (well under 2^15). The running per-element sum is carried
// in i64 throughout (the C-scratch is i64), so the full-K reduction is exact for
// any K up to the i64 range; the single i64→i32 truncation at the store yields
// the exact int32 sum (it fits i32 for K ≤ ~2^31/2^14 ≈ 131072 with worst-case
// saturated inputs, far beyond realistic K). i64 add is associative + commutative
// ⇒ any tiling / lane order gives the identical int32 result, and the SAME MLIR
// lowers to `vpmaddwd` (x86 AVX2) or `SDOT`/`SMMLA` (aarch64) producing the same
// exact int32 sum — cross-substrate bit-identity by construction (CPU measured; GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026)).

/// int8 tier row block. Tuned to 1024: a rigorous pinned-core c3 sweep at KC=512/NC=768
/// found MC is the DOMINANT blocking knob — the old MC=64 re-streamed the packed-B panel
/// 16× (badly memory-bound). MC sweep (int8 VNNI GMAC/s): 64→56, 256→109, 512→123,
/// **1024→135 ≈ 2.0× single-core OpenBLAS f32** (c3-confirmed 134.8 = 2.02× WITH the
/// heap-scratch; byte-exact at every step: the c3 VNNI gate
/// PASSED all 14 K-straddling shapes; the int8 canary 917d353b is unchanged — MC only
/// regroups the associative reduction). MC=1024 is safe only because the C-scratch + packed
/// panels are now HEAP-allocated (@malloc, see emit_mm_i8_blocked) — ~6 MiB at MC=1024/NC=768
/// would overflow constrained caller stacks as an `alloca`. Robust for any blocking + caller.
pub const I8_MC: usize = 1024;

/// int8 tier K-panel depth. Tuned to 512 (was 256, the `Q16_KC` mirror): a rigorous
/// pinned-core c3 sweep measured KC=512 at **+6% int8 VNNI GMAC/s** (52.2 vs 49.2) by
/// amortizing the per-jr-tile i64 C-scratch epilogue over a deeper K panel; KC=1024
/// regresses (panels exceed L2). Byte-identity-safe: a deeper K panel only regroups the
/// associative int32 reduction — the exact sum (and every canary) is unchanged, and the
/// c3 byte-identity gate PASSED at KC=512 for all 14 K-straddling/tail shapes.
pub const I8_KC: usize = 512;

/// int8 tier column block — mirrors `Q16_NC`.
pub const I8_NC: usize = 128;

/// int8 tier register-tile rows — mirrors `Q16_MR`. Pinned (accumulator shape).
pub const I8_MR: usize = 4;

/// int8 tier AVX2 register-tile columns (logical NR = `COL_REGS`·8). Tuned to
/// 16 (was 8): the AVX2 `vpmaddwd` microkernel is LOAD-PORT bound — at NR=8 each
/// 2-K `vpmaddwd` needed its own memory-source A-broadcast (`vpbroadcastd ymm,
/// m32`), and those broadcasts saturated Haswell's 2-load/cycle budget (objdump:
/// per K-pair 1 B-load + 4 A-broadcasts + 4 vpmaddwd + 4 vpaddd → load-bound).
/// NR=16 = COL_REGS=2 YMM column groups per row reuses ONE A-broadcast across two
/// `vpmaddwd`, halving the A-load fraction and shifting the kernel toward
/// vpmaddwd-bound. Register budget at MR=4: 8 sub-accumulators + 2 B tiles + 1
/// broadcast ≈ 11 YMM ≤ 16 (no spill). NC (128) must stay a multiple of NR
/// (128 = 8·16 ✓). BYTE-IDENTITY-SAFE: widening NR only groups more output
/// columns under a shared broadcast — integer add is associative + commutative,
/// so the exact int32 sum is unchanged and the pinned `917d353b` int8 canary
/// holds (verified). The VNNI path keeps its own I8_VNNI_NR=32.
pub const I8_NR: usize = 16;

// ── int8 VNNI register-tile (mode-dependent, AVX-512 `vpdpbusd.512`) ─────────
//
// The VNNI rung uses a WIDER register tile than the AVX2 YMM path: 3 ZMM
// B-columns (NR=48) × 8 A-rows (MR=8) = 24 `vector<16xi32>` accumulators
// (8×3 grid). This amortizes each memory-source A-broadcast over 3 vpdpbusd
// (a 1:3 broadcast:vpdpbusd ratio, off port 5) and keeps ≥ Nvfma·Lvfma = 12
// independent accumulator chains for latency hiding (24 = 2× margin). The
// register budget is 24 acc + 3 B + 1 bcast = 28 ZMM ≤ 30. Widening the column
// tile only regroups lanes / adds independent accumulator chains — integer add
// is associative + commutative, so the exact int32 sum (canary `917d353b`) is
// unchanged. NC MUST be a multiple of NR=48, so the VNNI tier uses its own
// NC=384 (= 8·48) rather than the AVX2 NC=128. KC stays 256 (overflow-safe:
// i32 in-loop accumulator, see the IntDotMode doc). These are VNNI-only; the
// AVX2 path keeps I8_NR=8 / I8_MR=4 / I8_NC=128 byte-for-byte unchanged.

/// int8 VNNI register-tile rows (A-rows / broadcast amortization depth).
pub const I8_VNNI_MR: usize = 8;

/// int8 VNNI register-tile columns (2 ZMM B-columns). `colRegs = NR/16 = 2`.
/// MR=8 × colRegs=2 = 16 accumulator ZMMs (≥12 latency-hiding floor) + 2 B
/// tiles + 1 broadcast + bias ≈ 21 ZMM ≤ 30 → no register spills (NR=48/24-acc
/// spilled the file). The memory-source broadcast — not the tile width — is the
/// load-bearing port-5 win. (int8 VNNI is ~0.83× single-core OpenBLAS f32 today,
/// NOT yet beating it; the win is determinism + byte-identity — see bench RESULTS.)
pub const I8_VNNI_NR: usize = 32;

/// int8 VNNI column block — must be a multiple of `I8_VNNI_NR=32`. 768 = 24·32.
/// Tuned to 768 (was 384): a rigorous pinned-core c3 sweep at KC=512 measured a
/// **monotonic NC win** — 192→44.9, 384→53.3, 576→55.3, **768→56.2 GMAC/s** — the wider
/// column block improves packed-B reuse across the MR row band; 768 sits just under the
/// per-core L2 (KC·NC·4 = 1.5 MiB B-panel + MC·KC·4 = 128 KiB A-panel). VNNI-only (the
/// AVX2 path keeps I8_NC=128), byte-identity-safe (NC only changes the column-tile extent,
/// never the exact int32 sum) — the c3 VNNI gate PASSED all 14 shapes at NC=768.
pub const I8_VNNI_NC: usize = 768;

/// int8 GEMM int-dot rung selector. Selects the vector instruction the int8
/// macro-kernel uses to contract the K dimension. **Every rung produces the
/// byte-identical exact int32 sum** — they differ only in how many K-steps one
/// instruction fuses, never in the value:
///
/// * `Avx2` (default, this box + CI) — `vpmaddwd` (`_mm256_madd_epi16`), 2 K-steps
///   per instruction over NR=8 i32 partials. Lowers to `vpmaddwd` on AVX2 and to
///   `SDOT`/`SMMLA` on aarch64. This is the committed, hash-pinned path.
/// * `Vnni` — AVX-512-VNNI `vpdpbusd` (256-bit form, `@llvm.x86.avx512.vpdpbusd.256`),
///   4 K-steps per instruction over the same NR=8 i32 partials. VPDPBUSD is
///   `u8 × s8 → i32`; our inputs are SIGNED int8, so the kernel applies the exact
///   integer bias identity `Σ aₛ·bₛ = Σ (aₛ+128)·bₛ − 128·Σ bₛ` (the `+128` is the
///   `xor 0x80` byte reinterpretation, `−128·Σ bₛ` is one `vpsubd` of a per-column
///   `Σ bₛ` computed with a `vpdpbusd` against an all-ones u8 vector and shifted
///   `<< 7`). All terms are exact i32 ⇒ the result equals the `Avx2` rung's exact
///   sum bit-for-bit. Requires VNNI hardware (Ice Lake / Sapphire Rapids+) to RUN;
///   the explicit intrinsic still *emits* and disassembles to `vpdpbusd` anywhere.
///
/// Selected at emit time by the `MIND_INTDOT` environment variable (`vnni` ⇒
/// `Vnni`, anything else / unset ⇒ `Avx2`). The default is `Avx2` so this box and
/// CI — and the pinned `917d353b` int8 / `92e2cb75` Q16 cross-substrate hashes —
/// are unchanged. `mlir_build.rs` reads the same selector to add the VNNI target
/// features to the clang invocation when the VNNI rung is active.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IntDotMode {
    /// `vpmaddwd` (AVX2) — the default, hash-pinned path.
    Avx2,
    /// `vpdpbusd` (AVX-512-VNNI) with the signed-input bias correction.
    Vnni,
}

impl IntDotMode {
    /// Resolve the int-dot rung from the `MIND_INTDOT` environment variable.
    /// `vnni` (case-insensitive) selects the VPDPBUSD rung; everything else
    /// (including unset) keeps the committed AVX2 `vpmaddwd` default.
    pub fn from_env() -> Self {
        match std::env::var("MIND_INTDOT") {
            Ok(v) if v.trim().eq_ignore_ascii_case("vnni") => IntDotMode::Vnni,
            _ => IntDotMode::Avx2,
        }
    }
}

/// Whether `llvm.x86.avx512.vpdpbusd.512` types its two byte operands as
/// `vector<64xi8>`. LLVM 20 declares all three operands `vector<16xi32>`.
/// LLVM 21 and newer declare `(vector<16xi32>, vector<64xi8>, vector<64xi8>)`.
/// An unknown toolchain keeps the LLVM 20 declaration.
///
/// The emitter always writes the LLVM 20 declaration. The build driver calls
/// this with the major of the *resolved* `mlir-translate` (the tool that
/// checks the signature) and rewrites the declaration when this is true.
pub fn vpdpbusd_512_byte_operands(llvm_major: Option<u32>) -> bool {
    matches!(llvm_major, Some(major) if major >= 21)
}

/// One `vpdpbusd.512` call, plus the bitcasts the newer declaration needs.
///
/// `dst`, `acc`, `a` and `b` are SSA names that already include `%`. The
/// accumulator stays `vector<16xi32>` on every toolchain. When `byte_operands`
/// is set, `a` and `b` (still `vector<16xi32>` values, the register view) are
/// bitcast to `vector<64xi8>`. The bit width does not change, so the bytes the
/// kernel computed are the same; only the declared operand type moves.
pub fn vpdpbusd_512_lines(
    dst: &str,
    acc: &str,
    a: &str,
    b: &str,
    byte_operands: bool,
) -> Vec<String> {
    if byte_operands {
        vec![
            format!("{dst}_a8 = llvm.bitcast {a} : vector<16xi32> to vector<64xi8>"),
            format!("{dst}_b8 = llvm.bitcast {b} : vector<16xi32> to vector<64xi8>"),
            format!(
                "{dst} = llvm.call_intrinsic \"llvm.x86.avx512.vpdpbusd.512\"\
                 ({acc}, {dst}_a8, {dst}_b8) : \
                 (vector<16xi32>, vector<64xi8>, vector<64xi8>) -> vector<16xi32>"
            ),
        ]
    } else {
        vec![format!(
            "{dst} = llvm.call_intrinsic \"llvm.x86.avx512.vpdpbusd.512\"\
             ({acc}, {a}, {b}) : \
             (vector<16xi32>, vector<16xi32>, vector<16xi32>) -> vector<16xi32>"
        )]
    }
}

/// Major version reported by the tool at `path` (`<tool> --version`).
///
/// `path` is the binary the build driver resolved: `MLIR_TRANSLATE` when that
/// override is set, otherwise `mlir-translate` on `PATH`. This is not a second
/// search of `PATH`. A missing binary or a version line the parser cannot
/// read is `None`, which keeps the LLVM 20 operand declaration.
pub fn llvm_major_of_tool(path: &str) -> Option<u32> {
    let out = std::process::Command::new(path)
        .arg("--version")
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    crate::diagnostics::toolchain::parse_llvm_major(&String::from_utf8_lossy(&out.stdout))
}

/// Rewrite `vpdpbusd.512` in `mlir` for the translator at `translate_path`.
///
/// `translate_path` is the binary the build driver resolved (`MLIR_TRANSLATE`
/// when that override is set, otherwise `mlir-translate` on `PATH`). The major
/// is read from that binary. This is not a second search of `PATH`. A module
/// that does not emit the intrinsic is returned unchanged and does not spawn
/// the probe, so the default (`MIND_INTDOT` unset) path does not change a byte.
pub fn for_translator(mlir: String, translate_path: &str) -> String {
    if mlir.contains(VPDPBUSD_512) {
        let major = llvm_major_of_tool(translate_path);
        apply_vpdpbusd_512_declaration(&mlir, major)
    } else {
        mlir
    }
}

/// Rewrite `vpdpbusd.512` calls in `mlir` for `llvm_major`.
///
/// The emitter writes the LLVM 20 declaration on every host. When the
/// resolved translator wants byte operands, each call gains the two bitcasts
/// [`vpdpbusd_512_lines`] emits for that declaration. Any other major,
/// including `None`, returns `mlir` unchanged, so a module that never emits
/// the intrinsic is byte-identical. Idempotent: a call that is already in the
/// byte form is left as it is.
pub fn apply_vpdpbusd_512_declaration(mlir: &str, llvm_major: Option<u32>) -> String {
    if !vpdpbusd_512_byte_operands(llvm_major) || !mlir.contains(VPDPBUSD_512) {
        return mlir.to_owned();
    }
    let mut out = String::with_capacity(mlir.len() + 64);
    for line in mlir.split_inclusive('\n') {
        let (body, eol) = match line.strip_suffix('\n') {
            Some(body) => (body, "\n"),
            None => (line, ""),
        };
        match rewrite_vpdpbusd_512_line(body) {
            Some(rewritten) => {
                out.push_str(&rewritten);
                out.push_str(eol);
            }
            None => out.push_str(line),
        }
    }
    out
}

const VPDPBUSD_512: &str = "llvm.x86.avx512.vpdpbusd.512";
const VPDPBUSD_I32_SIG: &str = "(vector<16xi32>, vector<16xi32>, vector<16xi32>) -> vector<16xi32>";

/// One emitter line of the LLVM 20 declaration, or `None` when `body` is not
/// that call. The replacement matches [`vpdpbusd_512_lines`] with byte operands.
fn rewrite_vpdpbusd_512_line(body: &str) -> Option<String> {
    let indent_len = body.len() - body.trim_start().len();
    let indent = &body[..indent_len];
    let rest = body[indent_len..].trim_end();
    let (dst, after) =
        rest.split_once(" = llvm.call_intrinsic \"llvm.x86.avx512.vpdpbusd.512\"")?;
    let after = after.trim_start().strip_prefix('(')?;
    let (args, sig) = after.split_once(") : ")?;
    if sig != VPDPBUSD_I32_SIG {
        return None;
    }
    let mut parts = args.split(',');
    let acc = parts.next()?.trim();
    let a = parts.next()?.trim();
    let b = parts.next()?.trim();
    if parts.next().is_some() || !is_ssa(dst) || !is_ssa(acc) || !is_ssa(a) || !is_ssa(b) {
        return None;
    }
    Some(format!(
        "{indent}{dst}_a8 = llvm.bitcast {a} : vector<16xi32> to vector<64xi8>\n\
         {indent}{dst}_b8 = llvm.bitcast {b} : vector<16xi32> to vector<64xi8>\n\
         {indent}{dst} = llvm.call_intrinsic \"llvm.x86.avx512.vpdpbusd.512\"\
         ({acc}, {dst}_a8, {dst}_b8) : \
         (vector<16xi32>, vector<64xi8>, vector<64xi8>) -> vector<16xi32>"
    ))
}

fn is_ssa(name: &str) -> bool {
    let mut chars = name.chars();
    chars.next() == Some('%')
        && name.len() > 1
        && chars.all(|c| !c.is_whitespace() && c != ',' && c != '(' && c != ')')
}

#[cfg(test)]
mod vpdpbusd_type_tests {
    use super::*;

    #[test]
    fn older_toolchain_keeps_the_i32_declaration() {
        assert!(!vpdpbusd_512_byte_operands(None));
        assert!(!vpdpbusd_512_byte_operands(Some(18)));
        assert!(!vpdpbusd_512_byte_operands(Some(20)));
        let lines = vpdpbusd_512_lines("%d", "%acc", "%a", "%b", false);
        assert_eq!(
            lines,
            vec![
                "%d = llvm.call_intrinsic \"llvm.x86.avx512.vpdpbusd.512\"\
                 (%acc, %a, %b) : \
                 (vector<16xi32>, vector<16xi32>, vector<16xi32>) -> vector<16xi32>"
                    .to_string()
            ]
        );
    }

    #[test]
    fn newer_toolchain_bitcasts_the_byte_operands() {
        assert!(vpdpbusd_512_byte_operands(Some(21)));
        assert!(vpdpbusd_512_byte_operands(Some(23)));
        let lines = vpdpbusd_512_lines("%d", "%acc", "%a", "%b", true);
        assert_eq!(
            lines,
            vec![
                "%d_a8 = llvm.bitcast %a : vector<16xi32> to vector<64xi8>".to_string(),
                "%d_b8 = llvm.bitcast %b : vector<16xi32> to vector<64xi8>".to_string(),
                "%d = llvm.call_intrinsic \"llvm.x86.avx512.vpdpbusd.512\"\
                 (%acc, %d_a8, %d_b8) : \
                 (vector<16xi32>, vector<64xi8>, vector<64xi8>) -> vector<16xi32>"
                    .to_string(),
            ]
        );
    }

    #[test]
    fn declaration_follows_the_major_and_is_idempotent() {
        let src = "  %d = llvm.call_intrinsic \"llvm.x86.avx512.vpdpbusd.512\"(%acc, %a, %b) : (vector<16xi32>, vector<16xi32>, vector<16xi32>) -> vector<16xi32>\n  %other = arith.constant 1 : i64\n";
        assert_eq!(apply_vpdpbusd_512_declaration(src, None), src);
        assert_eq!(apply_vpdpbusd_512_declaration(src, Some(20)), src);
        let once = apply_vpdpbusd_512_declaration(src, Some(23));
        let want = vpdpbusd_512_lines("%d", "%acc", "%a", "%b", true);
        assert_eq!(
            once,
            format!(
                "  {}\n  {}\n  {}\n  %other = arith.constant 1 : i64\n",
                want[0], want[1], want[2]
            )
        );
        assert_eq!(apply_vpdpbusd_512_declaration(&once, Some(23)), once);
        assert_eq!(
            apply_vpdpbusd_512_declaration("module {\n}\n", Some(23)),
            "module {\n}\n"
        );
    }

    #[cfg(unix)]
    #[test]
    fn derives_the_major_from_an_explicit_tool_path() {
        let dir = std::env::temp_dir().join(format!(
            "mind-vnni-major-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let tool = dir.join("mlir-translate");
        let write = |text: &str| {
            std::fs::write(&tool, format!("#!/bin/sh\nprintf '%s\\n' '{text}'\n"))
                .expect("write tool");
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tool, std::fs::Permissions::from_mode(0o755)).expect("chmod");
        };
        write("LLVM version 23.1.4");
        assert_eq!(
            llvm_major_of_tool(tool.to_str().expect("utf8 path")),
            Some(23)
        );
        write("Ubuntu LLVM version 20.1.2");
        assert_eq!(
            llvm_major_of_tool(tool.to_str().expect("utf8 path")),
            Some(20)
        );
        write("no version here");
        assert_eq!(llvm_major_of_tool(tool.to_str().expect("utf8 path")), None);
        let missing = dir.join("absent-translate");
        assert_eq!(
            llvm_major_of_tool(missing.to_str().expect("utf8 path")),
            None
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
