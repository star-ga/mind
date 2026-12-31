// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The reading side of the signature type records: a damaged type text is refused with
//! the name of its function, and a small file cannot make the reader allocate much.

#![cfg(feature = "std-surface")]

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

use libmind::ast::{CallConv, ExternBinding, TypeAnn};
use libmind::ir::compact::{emit_mic3, parse_mic3};
use libmind::ir::{IRModule, Instr, ValueId};

/// The bytes that are allocated now, and the most since the last reset.
struct Counting;
static NOW: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call goes to `System` with the same arguments; only counters are added.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let now = NOW.fetch_add(layout.size(), SeqCst) + layout.size();
        PEAK.fetch_max(now, SeqCst);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        NOW.fetch_sub(layout.size(), SeqCst);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// One test at a time, so the peak is the peak of that test.
static ONE: Mutex<()> = Mutex::new(());

fn alone() -> std::sync::MutexGuard<'static, ()> {
    ONE.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The bytes that `f` allocates at most, on top of what is held before it.
fn peak_of<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = NOW.load(SeqCst);
    PEAK.store(before, SeqCst);
    let value = f();
    (value, PEAK.load(SeqCst).saturating_sub(before))
}

fn function(name: &str, arity: usize, body: Vec<Instr>) -> Instr {
    Instr::FnDef {
        name: name.into(),
        params: (0..arity).map(|i| ("a".to_string(), ValueId(i))).collect(),
        ret_id: None,
        body,
        reap_threshold: None,
        value_types: Default::default(),
        semantic_types: None,
    }
}

fn record(function: &str, params: Vec<String>, ret: Option<&str>) -> Instr {
    Instr::ExternFnDecl {
        name: format!("fn {function}"),
        param_types: params,
        ret_type: ret.map(str::to_string),
        is_varargs: false,
        vararg_hints: vec![],
        callconv: CallConv::C,
        binding: ExternBinding::Base,
    }
}

/// The bytes of a module that holds `instrs` as they stand: it has no signature table,
/// so the emitter adds nothing.
fn file(instrs: Vec<Instr>) -> Vec<u8> {
    let mut module = IRModule::new();
    module.instrs = instrs;
    module.next_id = 1;
    emit_mic3(&module)
}

fn one_parameter(text: &str) -> Vec<u8> {
    file(vec![
        function("f", 1, vec![]),
        record("f", vec![text.to_string()], None),
    ])
}

/// Forms that the writers give.
const WRITTEN: [&str; 40] = [
    "i32",
    "f32",
    "f64",
    "bool",
    "u32",
    "u64",
    "u8",
    "i8",
    "u16",
    "i16",
    "isize",
    "usize",
    "String",
    "str",
    "bytes",
    "bytes[32]",
    "color",
    "a.W",
    "Vec<zzz>",
    "Option<S>",
    "Vec<>",
    "Map<String, Vec<(i64, u8)>>",
    "tensor<f32[]>",
    "tensor<F[2]>",
    "tensor<f32[2, N]>",
    "diff tensor<f32[N]>",
    "tensor<sparse[csr], f32[2, 3]>",
    "&[u64]",
    "&mut [i64]",
    "&S",
    "&mut S",
    "&[i64; 4]",
    "&mut [i64; 4]",
    "[[u8; 2]; 4]",
    "()",
    "(i64,)",
    "(i64, a.W)",
    "*const u8",
    "*mut i64",
    "extern \"C\" fn(i64, u8) -> extern \"C\" fn()",
];

#[test]
fn each_written_form_is_read_and_written_again() {
    let _alone = alone();
    for text in WRITTEN {
        let bytes = one_parameter(text);
        let module = parse_mic3(&bytes).unwrap_or_else(|e| panic!("{text}: {e:?}"));
        assert!(module.fn_signatures.contains_key("f"), "{text}: no types");
        assert_eq!(emit_mic3(&module), bytes, "{text}: other bytes");
    }
}

#[test]
fn a_form_that_no_source_parser_reads_back_keeps_its_structure() {
    let _alone = alone();
    let module = parse_mic3(&one_parameter("&[i64; 4]")).expect("decode");
    let (params, _) = &module.fn_signatures["f"];
    let TypeAnn::Ref { target, .. } = &params[0] else {
        panic!("not a reference: {:?}", params[0]);
    };
    assert!(matches!(**target, TypeAnn::Array { length: 4, .. }));
}

/// Texts that no writer gives. Each one is refused by the name of the function.
const DAMAGED: [&str; 31] = [
    "",
    "u64 ",
    "i64 ",
    " u64",
    "Vec<u64",
    "))((\u{7}",
    "u64\u{7}",
    "tensor<f32[]>x",
    "Vec<i64,>",
    "Vec<i64,u8>",
    "[i64]",
    "[u8; 007]",
    "[u8;7]",
    "[u8; 4294967296]",
    "Tensor<f32, [2, 3]>",
    "tensor<f32>",
    "tensor<f32[2,3]>",
    "tensor<sparse[abc], f32[2]>",
    "tensor<sparse[csr], f32[02]>",
    "(u64)",
    "(u64, u8,)",
    "&mut  u64",
    "*u8",
    "a.",
    ".a",
    "a::W",
    "u64 u64",
    "i64<u8>",
    "extern \"C\" fn(i64) ->",
    "&",
    "((((((((",
];

#[test]
fn a_damaged_type_text_is_refused_with_the_function() {
    let _alone = alone();
    for text in DAMAGED {
        let said = format!("the types of `f` are no types: `{text}`");
        for bytes in [
            one_parameter(text),
            file(vec![
                function("f", 0, vec![]),
                record("f", vec![], Some(text)),
            ]),
        ] {
            let error = parse_mic3(&bytes).expect_err(&format!("`{text}` is accepted"));
            assert!(error.message.contains(&said), "{}", error.message);
        }
    }
}

#[test]
fn a_name_with_the_letters_of_a_scalar_is_a_name() {
    let _alone = alone();
    for name in [
        "q1", "q64", "u7", "u24", "i1", "f1", "f128", "Vec<q1>", "&q1",
    ] {
        let bytes = one_parameter(name);
        let module = parse_mic3(&bytes).expect(name);
        assert_eq!(emit_mic3(&module), bytes, "{name}: other bytes");
    }
}

#[test]
fn a_type_that_nests_past_the_limit_is_refused() {
    let _alone = alone();
    let deep = |levels: usize| format!("{}u8{}", "Vec<".repeat(levels), ">".repeat(levels));
    parse_mic3(&one_parameter(&deep(200))).expect("200 levels");
    let error = parse_mic3(&one_parameter(&deep(100_000))).expect_err("100000 levels");
    assert!(error.message.contains("`f`"), "{}", error.message);
}

const UNFOLDS: &str = "unfold to more than the file can mean";

/// Functions nested in each other, each with the name `name`; `typed` adds a record to
/// the outermost one.
fn nest(name: &str, depth: usize, typed: bool) -> Vec<u8> {
    let mut inner = function(name, 0, vec![]);
    for _ in 1..depth {
        inner = function(name, 0, vec![inner]);
    }
    let mut instrs = vec![inner];
    if typed {
        instrs.push(record(name, vec![], Some("u64")));
    }
    file(instrs)
}

/// The reader and the emitter take a frame for each level. In a debug build 60 levels can need more
/// than the 2 MiB of a test thread, so `run` has the stack that `mic3_parser_dos.rs` takes.
fn on_a_deep_stack(run: fn()) {
    let thread = std::thread::Builder::new().stack_size(64 << 20).spawn(run);
    let end = thread.expect("a thread").join();
    end.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
}

/// One name of 256 KiB, 60 functions nested in each other: the scoped names are 470 MB.
#[test]
fn nested_functions_without_a_record_build_no_scoped_name() {
    on_a_deep_stack(no_scoped_name_without_a_record);
}

fn no_scoped_name_without_a_record() {
    let _alone = alone();
    let bytes = nest(&"n".repeat(1 << 18), 60, false);
    let (count, peak) = peak_of(|| {
        let module = parse_mic3(&bytes).expect("decode");
        module.signatures_without_types()
    });
    assert_eq!(count, 0);
    assert!(
        peak < 40 << 20,
        "{peak} bytes for a file of {}",
        bytes.len()
    );
}

#[test]
fn scoped_names_that_unfold_past_the_file_are_refused() {
    on_a_deep_stack(unfolded_scoped_names_are_refused);
}

fn unfolded_scoped_names_are_refused() {
    let _alone = alone();
    let name = "n".repeat(1 << 18);
    let bytes = nest(&name, 60, true);
    let (result, peak) = peak_of(|| parse_mic3(&bytes).map(|m| emit_mic3(&m)));
    let error = result.expect_err("470 MB of scoped names");
    assert!(error.message.contains(UNFOLDS), "{}", error.message);
    assert!(error.message.len() < 400, "{}", error.message.len());
    assert!(
        peak < 100 << 20,
        "{peak} bytes for a file of {}",
        bytes.len()
    );
}

/// The emitter writes the record behind each function of the name, so each one holds it.
#[test]
fn a_record_is_on_each_function_of_its_name() {
    let _alone = alone();
    let long = "T".repeat(1 << 16);
    let one = || function("f", 1, vec![]);
    let typed = || record("f", vec![long.clone()], None);
    let both = file(vec![one(), typed(), one(), typed()]);
    let module = parse_mic3(&both).expect("the same record twice");
    assert_eq!(emit_mic3(&module), both);
    for order in [true, false] {
        let mut instrs: Vec<Instr> = (0..200).map(|_| one()).collect();
        instrs.insert(if order { 0 } else { 200 }, one());
        instrs.insert(if order { 1 } else { 201 }, typed());
        let bytes = file(instrs);
        let error = parse_mic3(&bytes).expect_err("200 functions without the record");
        let said = "type record `fn f` is not on each function of that name";
        assert!(error.message.contains(said), "{}", error.message);
    }
}

#[test]
fn a_record_on_a_name_that_no_source_gives_is_refused() {
    let _alone = alone();
    for name in ["", "f ", "a b"] {
        let bytes = file(vec![
            function(name, 1, vec![]),
            record(name, vec!["u64".to_string()], None),
        ]);
        let error = parse_mic3(&bytes).expect_err(name);
        assert!(
            error.message.contains("no source gives"),
            "{}",
            error.message
        );
    }
}

/// One record of 16,000 parameters, each the tuple text of 4 KiB.
#[test]
fn a_record_that_unfolds_past_the_file_is_refused() {
    let _alone = alone();
    let tuple = format!("({})", vec!["a"; (4096 - 2) / 3].join(", "));
    let bytes = file(vec![
        function("f", 16_000, vec![]),
        record("f", vec![tuple; 16_000], None),
    ]);
    let (result, peak) = peak_of(|| parse_mic3(&bytes).map(|_| ()));
    let error = result.expect_err("1 GB of types");
    let said = format!("the types of `f` {UNFOLDS}");
    assert!(error.message.contains(&said), "{}", error.message);
    // The parameter list of the file alone is 63 MB of text, as before the records.
    assert!(
        peak < 96 << 20,
        "{peak} bytes for a file of {}",
        bytes.len()
    );
}

#[cfg(feature = "mlir-build")]
#[test]
fn verify_names_the_function_of_a_refused_record() {
    let _alone = alone();
    let dir = common::scratch_dir("mic3_signature_reader");
    let path = dir.join("damaged.mic3");
    std::fs::write(&path, one_parameter("Vec<u64")).expect("write");
    let said = "the types of `f` are no types: `Vec<u64`";
    for json in [false, true] {
        let mut run = std::process::Command::new(env!("CARGO_BIN_EXE_mindc"));
        run.arg("verify").arg(&path);
        if json {
            run.arg("--json");
        }
        let out = run.output().expect("run mindc");
        assert_eq!(out.status.code(), Some(1), "json {json}");
        let shown = String::from_utf8_lossy(&out.stdout);
        assert!(shown.contains(said), "json {json}: {shown}");
    }
    std::fs::remove_dir_all(&dir).expect("remove scratch");
}

#[test]
fn a_record_holds_types_only_and_one_list_of_them() {
    let _alone = alone();
    let mut varargs = record("f", vec!["u64".to_string()], None);
    if let Instr::ExternFnDecl { is_varargs, .. } = &mut varargs {
        *is_varargs = true;
    }
    let typed = |ty: &str| record("f", vec![ty.to_string()], None);
    let one = || function("f", 1, vec![]);
    for (instrs, said) in [
        (vec![one(), varargs], "holds more than types"),
        (
            vec![one(), typed("u64"), one(), typed("f64")],
            "has two different type lists",
        ),
    ] {
        let error = parse_mic3(&file(instrs)).expect_err(said);
        assert!(error.message.contains(said), "{}", error.message);
    }
}
