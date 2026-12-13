//! MLIR block-argument pass-list formatting for `cf.br` / `cf.cond_br` (std-surface). Moved
//! verbatim out of `lowering.rs`: a pure move, no change of behavior.

/// Format a MLIR block-argument pass list for `cf.br` / `cf.cond_br`.
///
/// MLIR 18 (and later) requires a combined type annotation for the
/// complete value list, NOT per-value annotations:
///   n=0 → ``  (no parens)
///   n=1 → `(%v0 : i64)`
///   n>1 → `(%v0, %v1, ... : i64, i64, ...)`
///
/// The `values` slice is a list of `%name` strings (already percent-prefixed).
#[cfg(feature = "std-surface")]
pub(super) fn fmt_block_args(values: &[String]) -> String {
    match values.len() {
        0 => String::new(),
        1 => format!("({} : i64)", values[0]),
        _ => {
            let vals = values.join(", ");
            let types = vec!["i64"; values.len()].join(", ");
            format!("({vals} : {types})")
        }
    }
}

/// Typed variant of [`fmt_block_args`]: formats a `cf.br` / `cf.cond_br`
/// block-argument pass list where each operand carries its own MLIR type.
///
/// NARROW-INT control flow: value-if and while-loop merges carry the REAL
/// branch type (`i32`/`i1`/`i64`) instead of a hardcoded `i64`, so the join /
/// header / body block-arg declarations match the operand types and mlir-opt
/// accepts the edge.
///
/// BYTE-IDENTITY INVARIANT: for an all-`i64` list this is byte-for-byte
/// identical to [`fmt_block_args`] — len 1 → `(%x : i64)`, len > 1 →
/// `(%a, %b : i64, i64)`. An i64-only program therefore lowers unchanged.
/// Gated on `std-surface`: only the narrow-int value-`if` merge path emits
/// typed (non-i64) block args; the base lowering uses [`fmt_block_args`].
#[cfg(feature = "std-surface")]
pub(super) fn fmt_block_args_typed(items: &[(String, String)]) -> String {
    match items.len() {
        0 => String::new(),
        1 => format!("({} : {})", items[0].0, items[0].1),
        _ => {
            let vals = items
                .iter()
                .map(|(v, _)| v.clone())
                .collect::<Vec<_>>()
                .join(", ");
            let types = items
                .iter()
                .map(|(_, t)| t.clone())
                .collect::<Vec<_>>()
                .join(", ");
            format!("({vals} : {types})")
        }
    }
}
