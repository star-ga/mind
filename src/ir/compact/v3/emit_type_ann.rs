//! TypeAnn serialization and string collection of the mic@3 emitter (std-surface). Moved verbatim out of `emit.rs`: a pure move, no change of behavior.

use super::*;

#[cfg(feature = "std-surface")]
pub(super) fn encode_type_ann<W: Write>(
    w: &mut W,
    ann: &crate::ast::TypeAnn,
    st: &StringTable,
) -> std::io::Result<()> {
    use crate::ast::TypeAnn;
    let tag: u8 = match ann {
        TypeAnn::ScalarI32 => 0x01,
        TypeAnn::ScalarI64 => 0x02,
        TypeAnn::ScalarF32 => 0x03,
        TypeAnn::ScalarF64 => 0x04,
        TypeAnn::ScalarBool => 0x05,
        TypeAnn::ScalarU32 => 0x06,
        TypeAnn::Tensor { .. } => 0x07,
        TypeAnn::DiffTensor { .. } => 0x08,
        TypeAnn::Named(_) => 0x09,
        TypeAnn::Slice { .. } => 0x0A,
        TypeAnn::Array { .. } => 0x0B,
        TypeAnn::Ref { .. } => 0x0C,
        TypeAnn::Generic { .. } => 0x0D,
        TypeAnn::Tuple { .. } => 0x0E,
        TypeAnn::SparseTensor { .. } => 0x0F,
        TypeAnn::RawPtr { .. } => 0x10,
        TypeAnn::FnPtr { .. } => 0x11,
    };
    w.write_all(&[tag])?;
    match ann {
        TypeAnn::ScalarI32
        | TypeAnn::ScalarI64
        | TypeAnn::ScalarF32
        | TypeAnn::ScalarF64
        | TypeAnn::ScalarBool
        | TypeAnn::ScalarU32 => {}
        TypeAnn::Tensor { dtype, dims, .. } | TypeAnn::DiffTensor { dtype, dims } => {
            uleb128_write(w, st.get(dtype) as u64)?;
            uleb128_write(w, dims.len() as u64)?;
            for d in dims {
                uleb128_write(w, st.get(d) as u64)?;
            }
        }
        TypeAnn::Named(name) => {
            uleb128_write(w, st.get(name) as u64)?;
        }
        TypeAnn::Slice { mutable, element } => {
            w.write_all(&[*mutable as u8])?;
            encode_type_ann(w, element, st)?;
        }
        TypeAnn::Array { element, length } => {
            uleb128_write(w, *length as u64)?;
            encode_type_ann(w, element, st)?;
        }
        TypeAnn::Ref { mutable, target } => {
            w.write_all(&[*mutable as u8])?;
            encode_type_ann(w, target, st)?;
        }
        TypeAnn::Generic { name, args } => {
            uleb128_write(w, st.get(name) as u64)?;
            uleb128_write(w, args.len() as u64)?;
            for a in args {
                encode_type_ann(w, a, st)?;
            }
        }
        TypeAnn::Tuple { elements } => {
            uleb128_write(w, elements.len() as u64)?;
            for e in elements {
                encode_type_ann(w, e, st)?;
            }
        }
        TypeAnn::SparseTensor {
            layout,
            element,
            shape,
        } => {
            w.write_all(&[sparse_layout_to_byte(*layout)])?;
            encode_type_ann(w, element, st)?;
            uleb128_write(w, shape.len() as u64)?;
            for dim in shape {
                encode_shape_dim(w, dim, st)?;
            }
        }
        TypeAnn::RawPtr { mutable, pointee } => {
            w.write_all(&[*mutable as u8])?;
            encode_type_ann(w, pointee, st)?;
        }
        TypeAnn::FnPtr { params, ret } => {
            uleb128_write(w, params.len() as u64)?;
            for p in params {
                encode_type_ann(w, p, st)?;
            }
            if let Some(r) = ret {
                w.write_all(&[1u8])?;
                encode_type_ann(w, r, st)?;
            } else {
                w.write_all(&[0u8])?;
            }
        }
    }
    Ok(())
}

#[cfg(feature = "std-surface")]
pub(super) fn collect_type_ann_strings(ann: &crate::ast::TypeAnn, st: &mut StringTable) {
    use crate::ast::TypeAnn;
    match ann {
        TypeAnn::Tensor { dtype, dims, .. } | TypeAnn::DiffTensor { dtype, dims } => {
            st.intern(dtype);
            for d in dims {
                st.intern(d);
            }
        }
        TypeAnn::Named(name) => {
            st.intern(name);
        }
        TypeAnn::Generic { name, args } => {
            st.intern(name);
            for a in args {
                collect_type_ann_strings(a, st);
            }
        }
        TypeAnn::Slice { element, .. }
        | TypeAnn::Array { element, .. }
        | TypeAnn::Ref {
            target: element, ..
        }
        | TypeAnn::RawPtr {
            pointee: element, ..
        } => {
            collect_type_ann_strings(element, st);
        }
        TypeAnn::Tuple { elements } => {
            for e in elements {
                collect_type_ann_strings(e, st);
            }
        }
        TypeAnn::SparseTensor { element, shape, .. } => {
            collect_type_ann_strings(element, st);
            for dim in shape {
                if let ShapeDim::Sym(s) = dim {
                    st.intern(s);
                }
            }
        }
        TypeAnn::FnPtr { params, ret } => {
            for p in params {
                collect_type_ann_strings(p, st);
            }
            if let Some(r) = ret {
                collect_type_ann_strings(r, st);
            }
        }
        _ => {}
    }
}
