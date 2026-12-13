//! Unit tests of the IR text printer. Moved verbatim out of `print.rs`: a pure move.

use super::*;
use crate::ir::IRModule;

// Phase 17.8: an `f64` constant at the IR layer renders as `const.f64 <v>`,
// never dropped by the catch-all (previously elided) nor mistaken for an int.
#[test]
fn const_f64_renders_as_float() {
    let module = IRModule {
        canonical_types: None,
        instrs: vec![
            Instr::ConstF64(ValueId(0), 3.5),
            Instr::ConstF64(ValueId(1), 1.0),
            Instr::ConstI64(ValueId(2), 7),
        ],
        next_id: 3,
        ..Default::default()
    };
    let text = format_ir_module(&module);
    assert!(text.contains("%0 = const.f64 3.5"), "got:\n{text}");
    // Integer-valued f64 keeps a decimal point so it never reads as an int.
    assert!(text.contains("%1 = const.f64 1.0"), "got:\n{text}");
    // i64 constants are unaffected.
    assert!(text.contains("%2 = const.i64 7"), "got:\n{text}");
}

// Golden: the full form prints an extern declaration with its narrow
// parameter spellings in wire order; the `--emit-ir` text form leaves it out.
#[cfg(feature = "std-surface")]
#[test]
fn extern_decl_with_narrow_params_prints_in_the_full_form_only() {
    let module = IRModule {
        canonical_types: None,
        instrs: vec![Instr::ExternFnDecl {
            name: "open".to_string(),
            param_types: ["!llvm.ptr", "i32", "u16", "i8", "bool"]
                .map(str::to_string)
                .to_vec(),
            ret_type: Some("i32".to_string()),
            is_varargs: false,
            vararg_hints: Vec::new(),
            callconv: crate::ast::CallConv::SysV,
            binding: crate::ast::ExternBinding::Base,
        }],
        next_id: 0,
        ..Default::default()
    };
    assert_eq!(
        format_ir_module_full(&module),
        "module {\n  extern fn open(!llvm.ptr, i32, u16, i8, bool) -> i32 varargs=false \
         vararg_hints=[] callconv=sysv\n}  // next_id = 0\n"
    );
    assert_eq!(format_ir_module(&module), "module {\n}  // next_id = 0\n");
}

#[test]
fn f64_literal_formatting() {
    assert_eq!(format_f64_literal(1.0), "1.0");
    assert_eq!(format_f64_literal(3.5), "3.5");
    assert_eq!(format_f64_literal(-2.0), "-2.0");
    assert_eq!(format_f64_literal(f64::INFINITY), "inf");
    assert_eq!(format_f64_literal(f64::NEG_INFINITY), "-inf");
    assert_eq!(format_f64_literal(f64::NAN), "nan");
}
