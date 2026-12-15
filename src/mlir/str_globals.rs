//! STRLIT-RODATA: read-only globals for String literals (`__mind_strlit_*`): the symbol rule and the
//! `llvm.mlir.global private constant` emission. Split out of `const_globals.rs` so that file does not
//! grow and the 12k-line `lowering.rs` does not either.

#[cfg(feature = "std-surface")]
use std::fmt::Write as _;

/// STRLIT-RODATA — global symbol of a String literal: `__mind_strlit_` + the first
/// 16 hex digits of the SHA-256 of its bytes (content-derived, so two literals of
/// equal content share one global; that dedup is NOT contract).
#[cfg(feature = "std-surface")]
pub(super) fn str_literal_symbol(bytes: &[u8]) -> String {
    let h = crate::deps::mini_sha256(bytes);
    let mut s = String::from("__mind_strlit_");
    for b in &h[..8] {
        write!(&mut s, "{b:02x}").unwrap();
    }
    s
}

#[cfg(feature = "std-surface")]
fn collect_str_literals(
    instrs: &[crate::ir::Instr],
    out: &mut std::collections::BTreeMap<String, Vec<u8>>,
) -> Result<(), super::MlirLowerError> {
    for i in instrs {
        if let crate::ir::Instr::ConstStr { value, .. } = i {
            let sym = str_literal_symbol(value.as_bytes());
            match out.get(&sym) {
                Some(prev) if prev.as_slice() != value.as_bytes() => {
                    return Err(super::MlirLowerError::ShapeError(format!(
                        "String literal symbol collision on `{sym}`"
                    )));
                }
                _ => {
                    out.insert(sym, value.as_bytes().to_vec());
                }
            }
        }
        for body in crate::ir::instr_bodies(i) {
            collect_str_literals(body, out)?;
        }
    }
    Ok(())
}

/// Emit, per distinct literal, a `constant` byte array and a `constant`
/// `{addr, len, cap = 0}` header whose initializer takes the array's address. Both
/// are `private constant` globals, so they sit in read-only memory: a store
/// through a literal faults. A zero-length literal gets a 1-byte pad (the address
/// is not contract; the header still says `len = 0`). BTreeMap order keeps the
/// text deterministic.
#[cfg(feature = "std-surface")]
pub(super) fn emit_str_globals(
    module: &crate::ir::IRModule,
    out: &mut String,
) -> Result<(), super::MlirLowerError> {
    let mut lits = std::collections::BTreeMap::new();
    collect_str_literals(&module.instrs, &mut lits)?;
    for (sym, bytes) in &lits {
        let n = bytes.len();
        let (stored, arr_n): (&[u8], usize) = if n == 0 { (&[0u8], 1) } else { (bytes, n) };
        let mut esc = String::with_capacity(stored.len() * 3);
        for b in stored {
            write!(&mut esc, "\\{b:02X}").unwrap();
        }
        writeln!(
            out,
            "  llvm.mlir.global private constant @{sym}_b(\"{esc}\") : !llvm.array<{arr_n} x i8>"
        )
        .unwrap();
        writeln!(
            out,
            "  llvm.mlir.global private constant @{sym}() : !llvm.struct<(i64, i64, i64)> {{"
        )
        .unwrap();
        writeln!(out, "    %p = llvm.mlir.addressof @{sym}_b : !llvm.ptr").unwrap();
        writeln!(out, "    %a = llvm.ptrtoint %p : !llvm.ptr to i64").unwrap();
        writeln!(out, "    %l = llvm.mlir.constant({n} : i64) : i64").unwrap();
        writeln!(out, "    %c = llvm.mlir.constant(0 : i64) : i64").unwrap();
        writeln!(
            out,
            "    %u = llvm.mlir.undef : !llvm.struct<(i64, i64, i64)>"
        )
        .unwrap();
        writeln!(
            out,
            "    %s0 = llvm.insertvalue %a, %u[0] : !llvm.struct<(i64, i64, i64)>"
        )
        .unwrap();
        writeln!(
            out,
            "    %s1 = llvm.insertvalue %l, %s0[1] : !llvm.struct<(i64, i64, i64)>"
        )
        .unwrap();
        writeln!(
            out,
            "    %s2 = llvm.insertvalue %c, %s1[2] : !llvm.struct<(i64, i64, i64)>"
        )
        .unwrap();
        writeln!(out, "    llvm.return %s2 : !llvm.struct<(i64, i64, i64)>").unwrap();
        writeln!(out, "  }}").unwrap();
    }
    Ok(())
}
