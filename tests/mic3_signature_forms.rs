// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Each type that the writer of the type records can write is read back as the same type,
//! and a file that the compiler wrote is a file that `mindc verify` takes.

#![cfg(feature = "std-surface")]

use libmind::ast::{SparseLayout, TypeAnn};
use libmind::ir::compact::{emit_mic3, parse_mic3};
use libmind::ir::{IRModule, Instr, ValueId};
use libmind::types::ShapeDim;

/// A fixed sequence of numbers: the same types on each machine and in each run.
struct Numbers(u64);

impl Numbers {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005) + 1;
        (self.0 >> 33) % n
    }

    fn one<T: Clone>(&mut self, of: &[T]) -> T {
        of[self.below(of.len() as u64) as usize].clone()
    }

    fn list<T>(&mut self, most: u64, mut item: impl FnMut(&mut Self) -> T) -> Vec<T> {
        (0..self.below(most + 1)).map(|_| item(self)).collect()
    }

    fn flag(&mut self) -> bool {
        self.below(2) == 1
    }
}

/// A shape as the source parser gives it: it reads `name[4]` as one name.
fn shape(n: &mut Numbers) -> Vec<ShapeDim> {
    let dims = [ShapeDim::Known(0), ShapeDim::Known(17), ShapeDim::Sym("N")];
    let mut shape: Vec<ShapeDim> = n.list(3, |n| n.one(&dims));
    if matches!(shape[..], [ShapeDim::Known(_)]) {
        shape.push(ShapeDim::Sym("M"));
    }
    shape
}

fn a_type(n: &mut Numbers, depth: u64) -> TypeAnn {
    let names = [
        "u8",
        "i16",
        "u64",
        "f16",
        "q16",
        "S",
        "a.W",
        "bytes[32]",
        "isize",
    ];
    let inner = |n: &mut Numbers| Box::new(a_type(n, depth + 1));
    let kinds = if depth < 4 { 18 } else { 9 };
    match n.below(kinds) {
        0 => TypeAnn::ScalarI32,
        1 => TypeAnn::ScalarI64,
        2 => TypeAnn::ScalarF32,
        3 => TypeAnn::ScalarF64,
        4 => TypeAnn::ScalarBool,
        5 => TypeAnn::ScalarU32,
        6..=8 => TypeAnn::Named(n.one(&names).into()),
        9 => TypeAnn::Slice {
            mutable: n.flag(),
            element: inner(n),
        },
        10 => TypeAnn::Array {
            element: inner(n),
            length: n.below(u64::from(u32::MAX)) as u32,
        },
        11 => TypeAnn::Ref {
            mutable: n.flag(),
            target: inner(n),
        },
        12 => TypeAnn::RawPtr {
            mutable: n.flag(),
            pointee: inner(n),
        },
        13 => TypeAnn::Generic {
            name: n.one(&["Vec", "a.Map"]).into(),
            args: n.list(3, |n| a_type(n, depth + 1)),
        },
        14 => TypeAnn::Tuple {
            elements: n.list(3, |n| a_type(n, depth + 1)),
        },
        15 => TypeAnn::FnPtr {
            params: n.list(3, |n| a_type(n, depth + 1)),
            ret: n.flag().then(|| inner(n)),
        },
        16 => TypeAnn::SparseTensor {
            layout: n.one(&[SparseLayout::Csr, SparseLayout::Coo, SparseLayout::Bsr]),
            element: inner(n),
            shape: shape(n),
        },
        _ => tensor(n),
    }
}

fn tensor(n: &mut Numbers) -> TypeAnn {
    let dtype = n.one(&["f32", "q16", "a.W"]).to_string();
    let dims = n.list(3, |n| n.one(&["2", "007", "N", "_x"]).to_string());
    if n.flag() {
        return TypeAnn::DiffTensor { dtype, dims };
    }
    TypeAnn::Tensor {
        dtype,
        dims,
        angle_bracket_form: false,
    }
}

#[test]
fn each_type_that_is_written_is_read_as_the_same_type() {
    let mut n = Numbers(0x0025);
    let mut sparse = 0;
    for round in 0..4_000 {
        let types = (vec![a_type(&mut n, 0)], n.flag().then(|| tensor(&mut n)));
        sparse += usize::from(matches!(types.0[0], TypeAnn::SparseTensor { .. }));
        let mut module = IRModule::new();
        module.next_id = 1;
        module.instrs = vec![Instr::FnDef {
            name: "f".into(),
            params: vec![("a".to_string(), ValueId(0))],
            ret_id: None,
            body: vec![],
            reap_threshold: None,
            value_types: Default::default(),
            semantic_types: None,
        }];
        module.fn_signatures.insert("f".into(), types.clone());
        let bytes = emit_mic3(&module);
        let read = parse_mic3(&bytes).unwrap_or_else(|e| panic!("{round}: {types:?}: {e:?}"));
        let plain = matches!(types, (ref p, None) if p[0] == TypeAnn::ScalarI64);
        let want = (!plain).then_some(&types);
        assert_eq!(read.fn_signatures.get("f"), want, "{round}");
        assert_eq!(emit_mic3(&read), bytes, "{round}: {types:?}");
    }
    assert!(sparse > 100, "only {sparse} sparse tensors");
}

/// The element of a sparse tensor is a name, and its shape opens with the same bracket as
/// the size of `bytes[32]`.
#[cfg(feature = "mlir-build")]
#[test]
fn verify_takes_a_file_with_a_sparse_tensor_of_each_element() {
    let dir = std::env::temp_dir().join(format!("mic3_forms_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch");
    let mindc = |args: &[&std::ffi::OsStr]| {
        let mut run = std::process::Command::new(env!("CARGO_BIN_EXE_mindc"));
        let out = run.args(args).output().expect("run mindc");
        (
            out.status.code(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    };
    let elements = [
        "f16[2, 3]",
        "u8[N]",
        "u64",
        "f32[N, 4]",
        "u8[2]",
        "[u8; 4][N, 3]",
    ];
    for ty in elements {
        let (file, art) = (dir.join("m.mind"), dir.join("m.mic3"));
        let text = format!(
            "pub fn f(x: tensor<sparse[csr], {ty}>) -> i64 {{ 1 }}\nfn main() -> i64 {{ 0 }}\n"
        );
        std::fs::write(&file, text).expect("write");
        let out = mindc(&[file.as_ref(), "--emit-mic3".as_ref(), art.as_ref()]);
        assert_eq!(out.0, Some(0), "{ty}: {}", out.1);
        let out = mindc(&["verify".as_ref(), art.as_ref()]);
        assert_eq!(out.0, Some(0), "{ty}: {}", out.1);
    }
    std::fs::remove_dir_all(&dir).expect("remove scratch");
}
