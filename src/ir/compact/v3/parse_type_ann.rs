//! TypeAnn and `value_types` table decode of the mic@3 parser. Moved verbatim out of `parse.rs`: a pure move, no change of behavior.

use super::*;

/// Step D (v0x03) — read one structurally-scoped aggregate `value_types` table
/// (module-level or a `FnDef`'s). The exact inverse of `emit_value_types_table`.
///
/// The table is available only in `std-surface` builds. A bare build refuses a
/// v0x03 artifact before decoding its body, because it cannot retain the
/// aggregate metadata without silently changing the artifact on re-emit.
///
/// Hostile controls (every one a HARD error, never last-wins / never silent):
///   * `read_count` bounds the entry count against the remaining input length
///     (the #116 alloc-amplification pattern) BEFORE any allocation.
///   * STRICT-ASCENDING `ValueId` order: each key must be `> ` the previous.
///     This single check rejects BOTH a duplicate key (`vid == prev`, which a
///     naive `insert` would silently last-wins) AND an unordered key
///     (`vid < prev`, a non-canonical stream), forcing the one canonical order
///     `emit` produces from its `BTreeMap`.
///   * unknown dtype tag / unknown `size_kind` byte → hard error.
///   * a truncated entry → hard error (the `read_*` primitives fail on EOF, so
///     an EOF mid-table is never silently accepted as "table ends here").
///
/// No recursion happens here (a table has no nested tables), so the
/// `MAX_MIC3_DEPTH` guard is neither needed nor touched.
pub(super) fn read_value_types_table<R: Read>(
    r: &mut R,
    limit: usize,
) -> Result<std::collections::BTreeMap<ValueId, crate::ir::ArrayType>, Mic3Error> {
    use crate::ir::{ArraySize, ArrayType};
    let n = read_count(r, limit)?;
    let mut table = std::collections::BTreeMap::new();
    let mut prev: Option<ValueId> = None;
    for _ in 0..n {
        let vid = read_vid(r)?;
        if let Some(p) = prev {
            if vid <= p {
                return Err(err!(
                    "value_types table keys must be strictly ascending (got %{} after %{})",
                    vid.0,
                    p.0
                ));
            }
        }
        prev = Some(vid);
        let dtag = read_u8(r)?;
        let elem_dtype = byte_to_dtype(dtag)
            .ok_or_else(|| err!("value_types entry: unknown dtype tag 0x{:02x}", dtag))?;
        let size = match read_u8(r)? {
            0x00 => ArraySize::Fixed(read_uleb(r)?),
            0x01 => ArraySize::Dynamic,
            other => return Err(err!("value_types entry: unknown size_kind 0x{:02x}", other)),
        };
        table.insert(vid, ArrayType { elem_dtype, size });
    }
    Ok(table)
}

#[cfg(feature = "std-surface")]
pub(super) fn read_type_ann<R: Read>(
    r: &mut R,
    strings: &[String],
    depth: usize,
    limit: usize,
) -> Result<crate::ast::TypeAnn, Mic3Error> {
    use super::super::emit::byte_to_sparse_layout;
    use crate::ast::TypeAnn;

    if depth >= MAX_MIC3_DEPTH {
        return Err(err!(
            "type-annotation nesting depth exceeds limit {}",
            MAX_MIC3_DEPTH
        ));
    }
    let depth = depth + 1;

    let tag = read_u8(r)?;
    match tag {
        0x01 => Ok(TypeAnn::ScalarI32),
        0x02 => Ok(TypeAnn::ScalarI64),
        0x03 => Ok(TypeAnn::ScalarF32),
        0x04 => Ok(TypeAnn::ScalarF64),
        0x05 => Ok(TypeAnn::ScalarBool),
        0x06 => Ok(TypeAnn::ScalarU32),
        0x07 | 0x08 => {
            let dtype = read_string(r, strings)?;
            let nd = read_count(r, limit)?;
            let mut dims = Vec::with_capacity(bounded_cap(nd, limit));
            for _ in 0..nd {
                dims.push(read_string(r, strings)?);
            }
            if tag == 0x07 {
                // mic@3 binary IR does not carry the source surface-spelling
                // distinction (RFC 0012 §3.5 canonical `Tensor<...>` vs. the
                // pre-existing `tensor<...>` form) — it is cosmetic-only and
                // irrelevant to the semantic wire format. Decoding always
                // yields the pre-existing spelling; a value that round-trips
                // through mic@3 and is later reformatted prints in that form
                // regardless of how it was originally written.
                Ok(TypeAnn::Tensor {
                    dtype,
                    dims,
                    angle_bracket_form: false,
                })
            } else {
                Ok(TypeAnn::DiffTensor { dtype, dims })
            }
        }
        0x09 => {
            let name = read_string(r, strings)?;
            Ok(TypeAnn::Named(name))
        }
        0x0A => {
            let mutable = read_bool(r)?;
            let element = read_type_ann(r, strings, depth, limit)?;
            Ok(TypeAnn::Slice {
                mutable,
                element: Box::new(element),
            })
        }
        0x0B => {
            let length = read_uleb(r)? as u32;
            let element = read_type_ann(r, strings, depth, limit)?;
            Ok(TypeAnn::Array {
                element: Box::new(element),
                length,
            })
        }
        0x0C => {
            let mutable = read_bool(r)?;
            let target = read_type_ann(r, strings, depth, limit)?;
            Ok(TypeAnn::Ref {
                mutable,
                target: Box::new(target),
            })
        }
        0x0D => {
            let name = read_string(r, strings)?;
            let na = read_count(r, limit)?;
            let mut args = Vec::with_capacity(bounded_cap(na, limit));
            for _ in 0..na {
                args.push(read_type_ann(r, strings, depth, limit)?);
            }
            Ok(TypeAnn::Generic { name, args })
        }
        0x0E => {
            let ne = read_count(r, limit)?;
            let mut elements = Vec::with_capacity(bounded_cap(ne, limit));
            for _ in 0..ne {
                elements.push(read_type_ann(r, strings, depth, limit)?);
            }
            Ok(TypeAnn::Tuple { elements })
        }
        0x0F => {
            let layout_byte = read_u8(r)?;
            let layout = byte_to_sparse_layout(layout_byte)
                .ok_or_else(|| err!("unknown sparse layout byte: {}", layout_byte))?;
            let element = read_type_ann(r, strings, depth, limit)?;
            let ns = read_count(r, limit)?;
            let mut shape = Vec::with_capacity(bounded_cap(ns, limit));
            for _ in 0..ns {
                shape.push(read_shape_dim(r, strings)?);
            }
            Ok(TypeAnn::SparseTensor {
                layout,
                element: Box::new(element),
                shape,
            })
        }
        0x10 => {
            let mutable = read_bool(r)?;
            let pointee = read_type_ann(r, strings, depth, limit)?;
            Ok(TypeAnn::RawPtr {
                mutable,
                pointee: Box::new(pointee),
            })
        }
        0x11 => {
            let np = read_count(r, limit)?;
            let mut params = Vec::with_capacity(bounded_cap(np, limit));
            for _ in 0..np {
                params.push(read_type_ann(r, strings, depth, limit)?);
            }
            let has_ret = read_u8(r)? != 0;
            let ret = if has_ret {
                Some(Box::new(read_type_ann(r, strings, depth, limit)?))
            } else {
                None
            };
            Ok(TypeAnn::FnPtr { params, ret })
        }
        _ => Err(err!("unknown TypeAnn tag: {}", tag)),
    }
}
