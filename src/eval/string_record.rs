// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Interpreter model of native string records, kept in step with lowering.
//!
//! Compiled code passes every string as a pointer to a `[addr | len | cap]`
//! record. The interpreter holds a string in three forms: a Rust-side
//! [`Value::Str`] literal, a tagged arena record (`interp_mem::materialize_str`,
//! made at a `string` parameter), and a std `String` struct value. This module
//! gives the interpreter the compiled meaning of the operations that cross
//! those forms:
//!
//! * the module is normalized by the same `string_equality` pass lowering runs,
//!   so `==`/`!=` on two strings becomes `__mind_string_eq` (byte-wise) here
//!   too, as the runtime C function does; a refused one has the same `E2038` text;
//! * a string bound to a `String` parameter becomes the std `String` struct
//!   value read from its record, so std.string functions (`string_len`,
//!   `string_slice`, `string_eq`, ...) execute on it as compiled code does.

use std::collections::HashMap;

use super::autodiff::TensorEnvEntry;
use super::{EvalError, ExecMode, Value, eval_value_expr_mode, interp_mem};
use crate::ast::{Literal, Module, Node, TypeAnn};

#[cfg(feature = "std-surface")]
mod own_literals;
pub(super) mod std_method;

/// Apply the shared string-equality normalization to a module about to be
/// interpreted. A refused comparison is an evaluation error carrying the
/// check-time code, so `mindc test` and `mindc build` refuse the same source.
#[cfg(feature = "std-surface")]
pub(crate) fn normalize_module(module: &Module) -> Result<Option<Module>, EvalError> {
    let owner = |function: &str| super::symbol_owner(function).map(str::to_string);
    let (written, refused) = super::struct_patterns::rewrite(module, &owner, false);
    if let Some(refused) = refused.first() {
        let text = format!("[{}] {}", refused.code, refused.message);
        return Err(EvalError::UnsupportedMsg(text));
    }
    let module = written.as_ref().unwrap_or(module);
    // An io call becomes the `print` node, which this engine echoes to stderr with a line end:
    // the output of a test is a report, not the stream of a program.
    let marked = super::string_equality::io_calls::mark(module);
    let shown = marked.as_ref().map_or(module, |m| &m.module);
    let analysis = super::string_equality::analyze_interpreted(shown);
    if let Some(refused) = analysis.refused.iter().find(|r| !r.warns()) {
        return Err(EvalError::UnsupportedMsg(format!(
            "[{}] {}. {}",
            super::string_equality::refusal_code(refused),
            super::string_equality::refusal_message(refused),
            super::string_equality::refusal_help(refused)
        )));
    }
    // Every rewrite stays: the literals take their own record in the module with the io calls marked.
    let rewritten = analysis
        .rewritten
        .or_else(|| marked.as_ref().map(|m| m.module.clone()));
    let own = own_literals::own_literals(rewritten.as_ref().unwrap_or(module));
    let mut out = own.or(rewritten).or(written);
    if let (Some(marked), Some(out)) = (&marked, out.as_mut()) {
        marked.line_ends(out);
    }
    Ok(out)
}

/// Without the std surface no string comparison is rewritten by lowering
/// either, so the interpreter evaluates the module as written.
#[cfg(not(feature = "std-surface"))]
pub(crate) fn normalize_module(_module: &Module) -> Result<Option<Module>, EvalError> {
    Ok(None)
}

fn load_i64(addr: i64) -> Result<i64, EvalError> {
    interp_mem::eval_intrinsic("__mind_load_i64", &[addr]).map_err(EvalError::UnsupportedMsg)
}

/// The `[addr, len, cap]` fields of a tagged string record.
#[cfg(feature = "std-surface")]
fn record_fields(rec: i64) -> Result<[i64; 3], EvalError> {
    Ok([load_i64(rec)?, load_i64(rec + 8)?, load_i64(rec + 16)?])
}

/// The std `String` struct value with the given record fields.
#[cfg(feature = "std-surface")]
fn string_struct([addr, len, cap]: [i64; 3]) -> Value {
    Value::Struct {
        name: "String".to_string(),
        fields: super::value::Record::new(vec![
            ("addr".to_string(), Value::Int(addr)),
            ("len".to_string(), Value::Int(len)),
            ("cap".to_string(), Value::Int(cap)),
        ]),
    }
}

/// The strings that a call reads in another form than the caller holds: a
/// native record as a std `String` value, or the other way round. A callee that
/// changes its parameter changes the record of the caller: the fields go back
/// when the call ends.
#[derive(Default)]
#[cfg_attr(not(feature = "std-surface"), allow(dead_code))]
pub(crate) struct Lent {
    as_value: Vec<(i64, Value)>,
    as_record: Vec<(i64, Value)>,
}

impl Lent {
    /// [`bind_param`], and remember an argument that changed its form.
    pub(crate) fn bind(&mut self, ty: &TypeAnn, value: Value) -> Result<Value, EvalError> {
        let given = match value {
            Value::Int(_) | Value::Struct { .. } => value.clone(),
            _ => return bind_param(ty, value),
        };
        let bound = bind_param(ty, value)?;
        match (&given, &bound) {
            (Value::Int(rec), Value::Struct { .. }) => self.as_value.push((*rec, bound.clone())),
            (Value::Struct { .. }, Value::Int(rec)) => self.as_record.push((*rec, given)),
            _ => {}
        }
        Ok(bound)
    }

    pub(crate) fn give_back(self) -> Result<(), EvalError> {
        #[cfg(feature = "std-surface")]
        for (rec, value) in self.as_value {
            for (at, field) in (rec..)
                .step_by(8)
                .zip(struct_fields(&value).into_iter().flatten())
            {
                interp_mem::eval_intrinsic("__mind_store_i64", &[at, field])
                    .map_err(EvalError::UnsupportedMsg)?;
            }
        }
        #[cfg(feature = "std-surface")]
        for (rec, value) in self.as_record {
            if let Value::Struct { fields, .. } = value {
                for (name, field) in ["addr", "len", "cap"].into_iter().zip(record_fields(rec)?) {
                    fields.set(name, Value::Int(field));
                }
            }
        }
        Ok(())
    }
}

/// The `[addr, len, cap]` fields of a std `String` value.
#[cfg(feature = "std-surface")]
fn struct_fields(value: &Value) -> Option<[i64; 3]> {
    let Value::Struct { name, fields } = value else {
        return None;
    };
    let field = |wanted: &str| match fields.get(wanted) {
        Some(Value::Int(n)) => Some(n),
        _ => None,
    };
    let known = name == "String" && fields.fields().len() == 3;
    known.then_some([field("addr")?, field("len")?, field("cap")?])
}

/// The length of a std `String` value, the form of a text that was held as an `i64`.
#[cfg(feature = "std-surface")]
pub(super) fn length(value: &Value) -> Option<i64> {
    struct_fields(value).map(|[_, len, _]| len)
}

#[cfg(not(feature = "std-surface"))]
pub(super) fn length(_value: &Value) -> Option<i64> {
    None
}

/// `__mind_string_record(literal)`: a new std `String` value over the bytes of
/// the literal (`own_literals`). Any other value passes unchanged.
#[cfg(feature = "std-surface")]
pub(crate) fn eval_string_record(
    arg: &Node,
    env: &HashMap<String, Value>,
    tensor_env: &HashMap<String, TensorEnvEntry>,
    mode: ExecMode,
) -> Result<Value, EvalError> {
    let value = eval_value_expr_mode(arg, env, tensor_env, mode)?;
    bind_param(&TypeAnn::Named("String".to_string()), value)
}

/// What `print` shows for a value: the text of a std `String`, as the build
/// prints it; every other value (and bytes that are no UTF-8) as it is.
#[cfg(feature = "std-surface")]
pub(crate) fn printed(value: Value) -> Value {
    let text = |value: &Value| {
        struct_fields(value)?;
        String::from_utf8(operand_bytes(value).ok()?).ok()
    };
    match text(&value) {
        Some(text) => Value::Str(text),
        None => value,
    }
}

/// Convert an argument at a parameter declared `string` or `String`.
///
/// A `string` parameter receives a native record, as before. A `String`
/// parameter receives the std struct value that compiled code reads through
/// the same record, so its `.addr`/`.len`/`.cap` fields resolve. Values that
/// are not known strings pass unchanged.
pub(crate) fn bind_param(ty: &TypeAnn, value: Value) -> Result<Value, EvalError> {
    let TypeAnn::Named(name) = ty else {
        return Ok(value);
    };
    match (name.as_str(), value) {
        ("string", Value::Str(text)) => interp_mem::materialize_str(&text)
            .map(Value::Int)
            .map_err(EvalError::UnsupportedMsg),
        // A `string` slot is a native record: a std `String` value gets one with
        // its fields.
        #[cfg(feature = "std-surface")]
        ("string", value @ Value::Struct { .. }) => match struct_fields(&value) {
            Some(fields) => interp_mem::string_record(fields)
                .map(Value::Int)
                .map_err(EvalError::UnsupportedMsg),
            None => Ok(value),
        },
        #[cfg(feature = "std-surface")]
        ("String", Value::Str(text)) => {
            let rec = interp_mem::materialize_str(&text).map_err(EvalError::UnsupportedMsg)?;
            Ok(string_struct(record_fields(rec)?))
        }
        #[cfg(feature = "std-surface")]
        ("String", Value::Int(rec)) if interp_mem::is_str_record(rec) => {
            Ok(string_struct(record_fields(rec)?))
        }
        (_, value) => Ok(value),
    }
}

/// The bytes of one string operand of `__mind_string_eq`.
fn operand_bytes(value: &Value) -> Result<Vec<u8>, EvalError> {
    let (addr, len) = match value {
        Value::Str(text) => return Ok(text.as_bytes().to_vec()),
        Value::Int(rec) => (load_i64(*rec)?, load_i64(rec + 8)?),
        Value::Struct { name, fields } if name == "String" => {
            let field = |wanted: &str| match fields.get(wanted) {
                Some(Value::Int(n)) => Ok(n),
                _ => Err(EvalError::UnsupportedMsg(format!(
                    "__mind_string_eq: `String` value has no integer field `{wanted}`"
                ))),
            };
            (field("addr")?, field("len")?)
        }
        other => {
            return Err(EvalError::UnsupportedMsg(format!(
                "__mind_string_eq: operand is not a string: {other:?}"
            )));
        }
    };
    if len <= 0 {
        return Ok(Vec::new());
    }
    (0..len)
        .map(|i| {
            interp_mem::eval_intrinsic("__mind_load_i8", &[addr + i])
                .map(|b| b as u8)
                .map_err(EvalError::UnsupportedMsg)
        })
        .collect()
}

/// `__mind_string_eq(a, b)`: 1 when both strings hold the same bytes, else 0
/// (the runtime `mind_string_eq_impl`: the null handle `0` equals only
/// itself; otherwise lengths first, then every byte).
pub(crate) fn eval_string_eq(
    args: &[Node],
    env: &HashMap<String, Value>,
    tensor_env: &HashMap<String, TensorEnvEntry>,
    mode: ExecMode,
) -> Result<Value, EvalError> {
    let [left, right] = args else {
        return Err(EvalError::UnsupportedMsg(format!(
            "__mind_string_eq: expected 2 arguments, got {}",
            args.len()
        )));
    };
    let left = eval_value_expr_mode(left, env, tensor_env, mode.clone())?;
    let right = eval_value_expr_mode(right, env, tensor_env, mode)?;
    Ok(Value::Int(i64::from(string_values_equal(&left, &right)?)))
}

/// `string_trim(s)`: the runtime support library's string with its leading
/// and trailing ASCII whitespace (space, tab, LF, CR) removed, in a fresh
/// record (`string_from_range`: no data for an empty result, otherwise a
/// buffer padded by 7 bytes, capacity = length). The MLIR build links that
/// function for `s.trim()`, which std.string does not define; the interpreter
/// computes the same bytes, as a std `String` value.
#[cfg(feature = "std-surface")]
pub(crate) fn eval_string_trim(
    arg: &Node,
    env: &HashMap<String, Value>,
    tensor_env: &HashMap<String, TensorEnvEntry>,
    mode: ExecMode,
) -> Result<Value, EvalError> {
    let value = eval_value_expr_mode(arg, env, tensor_env, mode)?;
    let bytes = operand_bytes(&value)?;
    let space = |b: &u8| matches!(b, b' ' | b'\t' | b'\n' | b'\r');
    let start = bytes.iter().position(|b| !space(b)).unwrap_or(bytes.len());
    let end = bytes
        .iter()
        .rposition(|b| !space(b))
        .map_or(start, |i| i + 1);
    let kept = &bytes[start..end];
    if kept.is_empty() {
        return Ok(string_struct([0, 0, 0]));
    }
    let n = kept.len() as i64;
    let intrinsic = |name: &str, args: &[i64]| {
        interp_mem::eval_intrinsic(name, args).map_err(EvalError::UnsupportedMsg)
    };
    let buf = intrinsic("__mind_alloc", &[n + 7])?;
    for (i, byte) in kept.iter().enumerate() {
        intrinsic("__mind_store_i8", &[buf + i as i64, i64::from(*byte)])?;
    }
    Ok(string_struct([buf, n, n]))
}

/// Whether a literal `match` pattern `lit` matches `value`. An integer or
/// float literal compares the number. A string literal compares bytes, as
/// the lowered pattern test (`__mind_string_eq`) does, in every form the
/// interpreter holds a string in; the null handle matches no literal, and a
/// value of another kind matches none (the string-equality pass refuses such
/// a `match` at check time).
pub(crate) fn literal_matches(lit: &Literal, value: &Value) -> Result<bool, EvalError> {
    match (lit, value) {
        (Literal::Int(m), Value::Int(n)) => Ok(n == m),
        (Literal::Float(a), Value::Float(b)) => Ok(a == b),
        // As `x == 2`: the 2 of a float place is held as 2.0.
        (Literal::Int(m), Value::Float(x)) => Ok(*x == *m as f64),
        (Literal::Str(text), Value::Str(_) | Value::Int(_)) => {
            string_values_equal(value, &Value::Str(text.clone()))
        }
        (Literal::Str(text), Value::Struct { name, .. }) if name == "String" => {
            string_values_equal(value, &Value::Str(text.clone()))
        }
        _ => Ok(false),
    }
}

/// Whether two `__mind_string_eq` operands hold the same bytes. The null
/// handle `0` is no string record: like the runtime `mind_string_eq_impl`,
/// it equals only itself and nothing is read through it.
fn string_values_equal(left: &Value, right: &Value) -> Result<bool, EvalError> {
    let null = |value: &Value| matches!(value, Value::Int(0));
    if null(left) || null(right) {
        return Ok(null(left) && null(right));
    }
    Ok(operand_bytes(left)? == operand_bytes(right)?)
}

#[cfg(all(test, feature = "std-surface"))]
mod tests {
    use super::*;

    fn eq(left: Value, right: Value) -> i64 {
        i64::from(operand_bytes(&left).unwrap() == operand_bytes(&right).unwrap())
    }

    #[test]
    fn every_string_form_compares_by_bytes() {
        interp_mem::reset();
        let rec_a = interp_mem::materialize_str("abc").unwrap();
        let rec_b = interp_mem::materialize_str("abc").unwrap();
        assert_ne!(
            rec_a, rec_b,
            "two records, so a handle compare would differ"
        );
        assert_eq!(eq(Value::Int(rec_a), Value::Int(rec_b)), 1);
        assert_eq!(eq(Value::Int(rec_a), Value::Str("abc".into())), 1);
        assert_eq!(eq(Value::Int(rec_a), Value::Str("abd".into())), 0);
        assert_eq!(eq(Value::Int(rec_a), Value::Str("ab".into())), 0);
        let view = string_struct(record_fields(rec_b).unwrap());
        assert_eq!(eq(view, Value::Str("abc".into())), 1);
        assert_eq!(eq(Value::Str(String::new()), string_struct([0, 0, 0])), 1);
        assert!(operand_bytes(&Value::Float(1.0)).is_err());
    }

    /// The null handle `0` (what a `string` slot given `0` holds) is no
    /// string record: `__mind_string_eq` read a record at address 8 through
    /// it ("memory access out of bounds"). It equals only itself, and no
    /// record is read through it, as the runtime `mind_string_eq_impl`
    /// compares it.
    #[test]
    fn the_null_handle_equals_only_itself() {
        interp_mem::reset();
        let span = crate::ast::Span::new(0, 0);
        let int = |n: i64| Node::Lit(crate::ast::Literal::Int(n), span);
        let text = |s: &str| Node::Lit(crate::ast::Literal::Str(s.to_string()), span);
        let run = |a: Node, b: Node| {
            eval_string_eq(&[a, b], &HashMap::new(), &HashMap::new(), ExecMode::Preview)
                .expect("the null handle compares without reading a record")
        };
        assert_eq!(run(int(0), int(0)), Value::Int(1));
        assert_eq!(run(int(0), text("abc")), Value::Int(0));
        assert_eq!(run(text(""), int(0)), Value::Int(0));
        // Positive control: equal texts still compare by bytes.
        assert_eq!(run(text("abc"), text("abc")), Value::Int(1));
        assert_eq!(run(text("abc"), text("abd")), Value::Int(0));
    }

    /// A string literal `match` arm compares bytes in every form a string
    /// takes in the interpreter (a `string` parameter is a record), as the
    /// lowered `__mind_string_eq` test does; the null handle matches none.
    #[test]
    fn string_literal_patterns_compare_bytes() {
        interp_mem::reset();
        let lit = |s: &str| Literal::Str(s.to_string());
        let rec = interp_mem::materialize_str("abc").unwrap();
        assert!(literal_matches(&lit("abc"), &Value::Int(rec)).unwrap());
        assert!(!literal_matches(&lit("abd"), &Value::Int(rec)).unwrap());
        let view = string_struct(record_fields(rec).unwrap());
        assert!(literal_matches(&lit("abc"), &view).unwrap());
        assert!(literal_matches(&lit("abc"), &Value::Str("abc".into())).unwrap());
        assert!(!literal_matches(&lit("abc"), &Value::Int(0)).unwrap());
        assert!(!literal_matches(&lit(""), &Value::Int(0)).unwrap());
        // Positive control: number literals compare the number.
        assert!(literal_matches(&Literal::Int(5), &Value::Int(5)).unwrap());
        assert!(!literal_matches(&Literal::Int(5), &Value::Int(6)).unwrap());
    }

    /// `string_trim` drops leading and trailing ASCII whitespace, as the
    /// runtime support library's function the MLIR build links does.
    #[test]
    fn string_trim_matches_the_runtime_function() {
        interp_mem::reset();
        let span = crate::ast::Span::new(0, 0);
        let trim = |s: &str| {
            let arg = Node::Lit(Literal::Str(s.to_string()), span);
            let value = eval_string_trim(&arg, &HashMap::new(), &HashMap::new(), ExecMode::Preview)
                .expect("trim a string");
            operand_bytes(&value).expect("a string")
        };
        assert_eq!(trim(" \t ab c\r\n"), b"ab c".to_vec());
        assert_eq!(trim("abc"), b"abc".to_vec());
        assert_eq!(trim("  "), Vec::<u8>::new());
        assert_eq!(trim(""), Vec::<u8>::new());
    }

    #[test]
    fn string_parameters_bind_records_and_string_structs() {
        interp_mem::reset();
        let string_ty = TypeAnn::Named("string".into());
        let Value::Int(rec) = bind_param(&string_ty, Value::Str("hey".into())).unwrap() else {
            panic!("a `string` parameter binds a native record");
        };
        assert!(interp_mem::is_str_record(rec));
        {
            let struct_ty = TypeAnn::Named("String".into());
            let expected = string_struct(record_fields(rec).unwrap());
            assert_eq!(bind_param(&struct_ty, Value::Int(rec)).unwrap(), expected);
            let Value::Struct { fields, .. } =
                bind_param(&struct_ty, Value::Str("hey".into())).unwrap()
            else {
                panic!("a `String` parameter binds the std struct value");
            };
            assert_eq!(fields.fields()[1], ("len".to_string(), Value::Int(3)));
        }
        let untouched = bind_param(&TypeAnn::ScalarI64, Value::Str("x".into())).unwrap();
        assert_eq!(untouched, Value::Str("x".into()));
    }
}
