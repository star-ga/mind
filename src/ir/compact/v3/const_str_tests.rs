//! STRLIT-RODATA `ConstStr` tests (mic@3 version 0x05, string table, v0x04 refusal, every pass).
//! Moved out of `boundary_tests.rs` (module `const_str`); the MLIR leg of the every-pass test is
//! gated on the features that build `crate::mlir`.

use super::*;
use crate::ir::compact::v3::{MIC3_VERSION, MIC3_VERSION_BASE, MIC3_VERSION_CONST_STR};

fn lit_module(lits: &[&str]) -> IRModule {
    let mut m = IRModule::new();
    for (i, s) in lits.iter().enumerate() {
        m.instrs.push(Instr::ConstStr {
            dst: ValueId(i),
            value: (*s).to_string(),
        });
    }
    m.next_id = lits.len();
    m
}

fn nested_in_fn(lit: &str) -> IRModule {
    let mut m = IRModule::new();
    m.instrs.push(Instr::FnDef {
        name: "f".into(),
        params: vec![],
        ret_id: None,
        body: vec![Instr::ConstStr {
            dst: ValueId(0),
            value: lit.to_string(),
        }],
        reap_threshold: None,
        semantic_types: None,
        value_types: Default::default(),
    });
    m
}

#[test]
fn const_str_is_version_05_and_a_byte_fixed_point() {
    let m = lit_module(&["hello", "", "a\nb", "héllo €"]);
    let b = emit_mic3(&m);
    // Control: the artifact exists and is a MIC3 stream before any assertion.
    assert!(b.len() > 8 && &b[..4] == b"MIC3");
    assert_eq!(b[4], MIC3_VERSION_CONST_STR);
    let p = parse_mic3(&b).expect("0x05 parses");
    assert_eq!(emit_mic3(&p), b, "emit(parse(emit(m))) == emit(m)");
    let got: Vec<String> = p
        .instrs
        .iter()
        .map(|i| match i {
            Instr::ConstStr { value, .. } => value.clone(),
            other => panic!("not a ConstStr: {other:?}"),
        })
        .collect();
    assert_eq!(got, ["hello", "", "a\nb", "héllo €"]);
}

#[test]
fn const_str_inside_a_body_also_selects_05() {
    let b = emit_mic3(&nested_in_fn("deep"));
    assert_eq!(b[4], MIC3_VERSION_CONST_STR);
    assert_eq!(emit_mic3(&parse_mic3(&b).unwrap()), b);
}

#[test]
fn a_module_without_const_str_keeps_the_old_version() {
    let mut m = IRModule::new();
    m.instrs.push(Instr::ConstI64(ValueId(0), 7));
    m.next_id = 1;
    let b = emit_mic3(&m);
    assert!(b.len() > 8);
    assert_eq!(b[4], MIC3_VERSION_BASE);
}

#[test]
fn empty_module_record_header_is_version_02() {
    let b = emit_mic3(&IRModule::new());
    assert_eq!(
        b,
        [0x4D, 0x49, 0x43, 0x33, 0x02, 0, 0, 0, 0, 0, 0, 0],
        "an empty module has no ConstStr and keeps the 0x02 header"
    );
}

#[test]
fn const_str_opcode_in_an_older_stream_is_refused() {
    let good = emit_mic3(&lit_module(&["x"]));
    assert_eq!(good[4], MIC3_VERSION_CONST_STR);
    for old in [0x02u8, 0x03] {
        let mut bad = good.clone();
        bad[4] = old;
        let err = parse_mic3(&bad).expect_err("0x2D in an old stream is refused");
        assert!(
            err.message.contains("needs MIC3 version 0x05"),
            "{}",
            err.message
        );
    }
}

#[test]
fn a_0x05_stream_with_no_const_str_normalizes_and_a_bad_index_is_refused() {
    let mut plain = emit_mic3(&IRModule::new());
    plain[4] = MIC3_VERSION_CONST_STR;
    // 0x05 uses the 0x03 layout: the module value_types table follows.
    plain.push(0);
    let m = parse_mic3(&plain).expect("0x05 without ConstStr is read");
    let re = emit_mic3(&m);
    assert_eq!(
        re[4], MIC3_VERSION_BASE,
        "re-emitted at the derived version"
    );
    assert_ne!(MIC3_VERSION, MIC3_VERSION_CONST_STR);
    let mut bad = emit_mic3(&lit_module(&["x"]));
    let n = bad.len();
    // The ConstStr record is `2D dst idx`; point idx past the string table.
    let at = bad
        .windows(3)
        .position(|w| w == [0x2D, 0, 0])
        .expect("record");
    bad[at + 2] = 9;
    let err = parse_mic3(&bad).expect_err("index out of range is refused");
    assert!(
        err.message.contains("string index"),
        "{} (len {n})",
        err.message
    );
}

#[test]
fn the_string_table_is_first_seen_and_deduplicated() {
    let b = emit_mic3(&lit_module(&["b", "a", "b"]));
    // Header 5 bytes, then table: count 2, `b`, `a`.
    assert_eq!(&b[5..10], [2, 1, b'b', 1, b'a']);
}

#[test]
fn const_str_has_no_v04_row() {
    let mut m = lit_module(&["x"]);
    let registry = crate::types::SchemaRegistryBuilder::default()
        .finish()
        .unwrap();
    let mut canonical = CanonicalModuleTypes::new(registry);
    canonical
        .set_module_value_type(ValueId(0), SemanticType::Scalar(ScalarType::I64))
        .unwrap();
    m.canonical_types = Some(Box::new(canonical));
    let err = emit_mic3_checked(&m).expect_err("typed refusal, not a silent drop");
    assert!(err.to_string().contains("String literal"), "{err}");
}

#[test]
fn const_str_goes_through_every_pass() {
    let mut m = lit_module(&["pass"]);
    m.instrs.push(Instr::Output(ValueId(0)));
    // verify
    crate::ir::verify_module(&m).expect("verify");
    // mic@1 text: a literal must not panic the text emitter
    let _ = crate::ir::compact::emit_mic(&m);
    // print
    assert!(format!("{m}").contains("const.str"));
    // canonicalize + mic@3 round trip
    let mut c = parse_mic3(&emit_mic3(&m)).unwrap();
    crate::opt::ir_canonical::canonicalize_module(&mut c);
    // MLIR: a read-only global, no allocator call. `crate::mlir` exists only with
    // `mlir-lowering` or `mlir-build`; a std-surface-only build has no MLIR leg.
    #[cfg(any(feature = "mlir-lowering", feature = "mlir-build"))]
    {
        let text = crate::mlir::lower_ir_to_mlir(&m).expect("mlir").text;
        assert!(
            text.contains("llvm.mlir.global private constant @__mind_strlit_"),
            "{text}"
        );
        assert!(!text.contains("__mind_alloc"), "{text}");
    }
    // interpreter (constant-fill preview): a ConstStr module returns, no panic
    let _ = crate::eval::ir_interp::eval_ir(&m);
    // lane profile, interpreter and native_opt on the LOWERED form of a source
    // that holds a literal (the real producer of ConstStr).
    let src = "fn main() -> i64 {\n    let s: String = \"pass\";\n    return 0;\n}\n";
    let ast = crate::parser::parse(src).expect("parse");
    let mut ir = crate::eval::lower_to_ir(&ast).expect("lower");
    assert!(
        format!("{:?}", ir.instrs).contains("ConstStr"),
        "control: the lowered module holds a ConstStr"
    );
    assert_eq!(
        crate::ir::native_lane_profile::profile_lane_admits(&ast, &ir, true),
        Ok(()),
        "lane profile admits the literal as the i64 word"
    );
    let _ = crate::eval::ir_interp::eval_ir(&ir);
    for level in [
        crate::opt::native_opt::OptLevel::Off,
        crate::opt::native_opt::OptLevel::Basic,
    ] {
        crate::opt::native_opt::optimize_mic3(&mut ir, level);
        let b = emit_mic3(&ir);
        assert_eq!(b[4], MIC3_VERSION_CONST_STR, "native_opt kept the literal");
        assert_eq!(emit_mic3(&parse_mic3(&b).unwrap()), b);
    }
}
