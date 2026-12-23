// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! A host sees one NaN in every float that a function gives it: a value, an
//! element of an array, a value of the module entry, memory that a vector
//! instruction wrote. The kind of the output decides, not a `main` in the module.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "support/nan_vector.rs"]
mod nan_vector;

use common::{gate, mindc_bin, scratch_dir};
use libloading::Library;
use libmind::eval::mlir_build;
use std::path::{Path, PathBuf};
use std::process::Command;

const TARGET: &str = "canonical_nan_host";
const NAN64: u64 = 0x7FF8_0000_0000_0000;
const NAN32: u32 = 0x7FC0_0000;
const PAYLOAD: u64 = 0xFFFA_0000_0000_0123;

/// `(f32 bits, right bits)`: both sides of the infinity, a payload, a sign, numbers.
const SINGLE: [(u32, u32); 8] = [
    (0x7F80_0001, NAN32),
    (0xFF80_0001, NAN32),
    (0x7FFF_FFFF, NAN32),
    (0xFFC1_2345, NAN32),
    (0x7F80_0000, 0x7F80_0000),
    (0xFF80_0000, 0xFF80_0000),
    (0x7F7F_FFFF, 0x7F7F_FFFF),
    (0x8000_0000, 0x8000_0000),
];

const FUNCTIONS: &str = "
pub fn quotient(a: f64, b: f64) -> f64 { a / b }
pub fn root(a: f64) -> f64 { if a > 1.0 { return a; } sqrt(a) }
pub fn from_bits(n: i64) -> f64 { __mind_bits_to_f64(n) }
pub fn same(a: f64) -> f64 { a }
pub fn half(a: f64) -> f32 { return a as f32; }
pub fn quotient32(a: f32, b: f32) -> f32 { a / b }
pub fn same32(a: f32) -> f32 { a }
";

/// The build may remove these operations, so the bits that are seen are the ones of
/// the argument: a signalling NaN of the host. `kept` only stores and loads it.
const SEEN: &[(&str, &str)] = &[
    ("times_one", "__mind_f64_to_bits(a * 1.0)"),
    ("over_one", "__mind_f64_to_bits(a / 1.0)"),
    ("less_zero", "__mind_f64_to_bits(a - 0.0)"),
    ("times_two", "__mind_f64_to_bits(a * 2.0)"),
    (
        "kept",
        "let mut c: [f64; 2] = [1.0, 2.0]; c[1] = a; __mind_f64_to_bits(c[1])",
    ),
    ("cell", "let h: Held = Held::F(a); __mind_load_i64(h + 8)"),
];
const MAIN: &str = "fn main() -> i64 { 0 }\n";

/// The shared library of `text`, by one of the three ways that give a host a
/// function; `None` is a missing tool.
fn library(name: &str, text: &str, way: &str) -> Option<Library> {
    let dir = scratch_dir(TARGET);
    let source = format!("{name}.mind");
    std::fs::write(dir.join(&source), text).expect("write library");
    let out = dir.join(format!("lib{name}.so"));
    let object = dir.join(format!("{name}.o"));
    let path = |p: &PathBuf| p.to_str().expect("name").to_string();
    let mut mindc = Command::new(mindc_bin());
    match way {
        "shared" => mindc.args([source, "--emit-shared".into(), path(&out)]),
        "object" => mindc.args([source, "--emit-obj".into(), path(&object)]),
        _ => mindc
            .args(["build", "--backend=mlir", "--emit=object", "--no-cache"])
            .args([format!("--out={}", path(&object)), source]),
    };
    let build = mindc.current_dir(&dir).output().expect("spawn mindc");
    if !gate::compiled(TARGET, &build) {
        return None;
    }
    if way != "shared" {
        let tools = mlir_build::resolve_tools().expect("the tools that built the object");
        let link = Command::new(&tools.clang)
            .args(["-shared", "-o", &path(&out), &path(&object), "-lm"])
            .output()
            .expect("spawn clang");
        assert!(link.status.success(), "{link:?}");
    }
    Some(load(&out))
}

fn load(path: &Path) -> Library {
    // SAFETY: the library was built by this test; it has no code that runs at load.
    unsafe { Library::new(path) }.expect("load library")
}

#[test]
fn a_result_is_canonical_in_each_kind_of_output_with_and_without_main() {
    let mut ran = 0;
    for way in ["shared", "object", "build"] {
        for (part, main) in [("bare", ""), ("main", MAIN)] {
            let name = format!("{way}_{part}");
            let Some(lib) = library(&name, &format!("{FUNCTIONS}{main}"), way) else {
                return;
            };
            type F2 = extern "C" fn(f64, f64) -> f64;
            type F1 = extern "C" fn(f64) -> f64;
            let payload = f64::from_bits(PAYLOAD);
            // SAFETY: each symbol has the type that the source above writes.
            unsafe {
                let quotient = lib.get::<F2>(b"quotient").unwrap();
                let root = lib.get::<F1>(b"root").unwrap();
                let same = lib.get::<F1>(b"same").unwrap();
                let from_bits = lib.get::<extern "C" fn(u64) -> f64>(b"from_bits").unwrap();
                let half = lib.get::<extern "C" fn(f64) -> f32>(b"half").unwrap();
                type G2 = extern "C" fn(f32, f32) -> f32;
                let quotient32 = lib.get::<G2>(b"quotient32").unwrap();
                let same32 = lib.get::<extern "C" fn(f32) -> f32>(b"same32").unwrap();
                let nans = [
                    quotient(0.0, 0.0),
                    root(-1.0),
                    same(payload),
                    from_bits(PAYLOAD),
                ];
                assert_eq!(nans.map(f64::to_bits), [NAN64; 4], "{name}");
                let nans = [half(payload), quotient32(0.0, 0.0)];
                assert_eq!(nans.map(f32::to_bits), [NAN32; 2], "{name}");
                for (bits, right) in SINGLE {
                    let got = same32(f32::from_bits(bits)).to_bits();
                    assert_eq!(got, right, "{name}: {bits:08X} gives {got:08X}");
                }
                let numbers = (quotient(1.0, -4.0), root(9.0), half(0.5));
                assert_eq!(numbers, (-0.25, 9.0, 0.5), "{name}");
            }
            ran += 1;
        }
    }
    assert_eq!(ran, 6, "each output, with and without main");
}

#[test]
fn a_signalling_nan_of_a_host_is_canonical_when_its_bits_are_seen() {
    let mut text = "enum Held { F(f64), G(i64), }\n".to_string();
    for (name, body) in SEEN {
        text.push_str(&format!("pub fn {name}(a: f64) -> i64 {{ {body} }}\n"));
    }
    let Some(lib) = library("seen", &text, "shared") else {
        return;
    };
    for (name, _) in SEEN {
        // SAFETY: each symbol has the type that the source above writes.
        let f = unsafe { lib.get::<extern "C" fn(f64) -> u64>(name.as_bytes()) }.unwrap();
        for bits in [0x7FF0_0000_0000_0001, 0xFFF0_0000_0000_0001, PAYLOAD] {
            let got = f(f64::from_bits(bits));
            assert_eq!(got, NAN64, "{name}: {bits:016X} gives {got:016X}");
        }
        let two = if *name == "times_two" { 4.0f64 } else { 2.0 };
        assert_eq!(f(2.0), two.to_bits(), "{name}");
    }
}

/// An array of one dimension as a function gets and gives it.
#[repr(C)]
struct Array<T> {
    base: *mut T,
    data: *mut T,
    offset: i64,
    size: i64,
    stride: i64,
}

impl<T: Copy, const N: usize> From<Array<T>> for [T; N] {
    fn from(a: Array<T>) -> Self {
        assert_eq!((a.size, a.stride), (N as i64, 1));
        // SAFETY: the function gave `size` elements that follow each other.
        std::array::from_fn(|i| unsafe { *a.data.offset(a.offset as isize + i as isize) })
    }
}

type Get<T> = extern "C" fn(*mut T, *mut T, i64, i64, i64) -> Array<T>;
type Less<T> =
    extern "C" fn(*mut T, *mut T, i64, i64, i64, *mut T, *mut T, i64, i64, i64) -> Array<T>;

const ARRAYS: &str = "
pub fn less(a: [f64; 2], b: [f64; 1]) -> [f64; 2] { a - b }
pub fn less32(a: [f32; 2], b: [f32; 1]) -> [f32; 2] { a - b }
pub fn itself(a: [f64; 2]) -> [f64; 2] { a }
pub fn numbers() -> [f64; 2] { let a: [f64; 2] = [1.0, 2.5]; a }
pub fn integers(a: [i64; 2]) -> [i64; 2] { a }
";

#[test]
fn each_element_of_an_array_is_canonical() {
    let Some(lib) = library("arrays", &format!("{ARRAYS}{MAIN}"), "shared") else {
        return;
    };
    let get = |p: *mut u64, f: Get<u64>| -> [u64; 2] { f(p, p, 0, 2, 1).into() };
    // SAFETY: each symbol has the type that the source above writes; an element
    // of a float array is read as its bits.
    unsafe {
        let less = lib.get::<Less<f64>>(b"less").unwrap();
        let (mut a, mut b) = ([f64::INFINITY, 5.0], [f64::INFINITY]);
        let (p, q) = (a.as_mut_ptr(), b.as_mut_ptr());
        let got: [f64; 2] = less(p, p, 0, 2, 1, q, q, 0, 1, 1).into();
        assert_eq!(got.map(f64::to_bits), [NAN64, 0xFFF0 << 48]);
        let less32 = lib.get::<Less<f32>>(b"less32").unwrap();
        let (mut a, mut b) = ([f32::INFINITY, 5.0], [f32::INFINITY]);
        let (p, q) = (a.as_mut_ptr(), b.as_mut_ptr());
        let got: [f32; 2] = less32(p, p, 0, 2, 1, q, q, 0, 1, 1).into();
        assert_eq!(got.map(f32::to_bits), [NAN32, 0xFF80_0000]);

        let mut own = [PAYLOAD, 0x4000_0000_0000_0000];
        let got = get(own.as_mut_ptr(), *lib.get(b"itself").unwrap());
        assert_eq!(got, [NAN64, 0x4000_0000_0000_0000]);
        assert_eq!(own[0], PAYLOAD, "the memory of the host is not written");
        let got = get(own.as_mut_ptr(), *lib.get(b"integers").unwrap());
        assert_eq!(got, own, "an integer is no NaN");
        let numbers = lib
            .get::<extern "C" fn() -> Array<f64>>(b"numbers")
            .unwrap();
        let got: [f64; 2] = numbers().into();
        assert_eq!(got, [1.0, 2.5]);
    }
}

/// Each way by which the result can be the memory of a parameter: `(name, declaration
/// before it, body)`. Each gives `b` when `c` is 1.
const WAYS: &[(&str, &str, &str)] = &[
    ("by_if", "", "let r: Two = if c > 0 { b } else { a }; r"),
    (
        "by_match",
        "",
        "let r: Two = match c { 0 => a, _ => b, }; r",
    ),
    (
        "by_while",
        "",
        "let mut r: Two = a; let mut i: i64 = 0; while i < c { r = b; i = i + 1; } r",
    ),
    (
        "by_for",
        "",
        "let mut r: Two = a; for i in 0..c { r = b; } r",
    ),
    ("by_names", "", "let x: Two = b; let y: Two = x; y"),
    ("by_call", "fn give(b: Two) -> Two { b }", "give(b)"),
    (
        "by_field",
        "struct Pair { xs: Two, }",
        "let p: Pair = Pair { xs: b }; p.xs",
    ),
    (
        "by_calls",
        "fn pick(a: Two, b: Two, c: i64) -> Two { if c > 0 { return b; } a }",
        "pick(a, b, c)",
    ),
];

/// Not `mut`, so these stand in memory that nothing can write: a write stops the test.
static ONE: [u64; 2] = [0x3FF0_0000_0000_0000, 0x4000_0000_0000_0000];
static NUMBERS: [u64; 2] = [0x4008_0000_0000_0000, 0xFFF0_0000_0000_0000];
static SIGNED: [u64; 2] = [0x4008_0000_0000_0000, PAYLOAD];
static ONE32: [u32; 2] = [0x3F80_0000, 0x4000_0000];
static SIGNED32: [u32; 2] = [0xFF80_0001, 0x4000_0000];

type Choose<T> = extern "C" fn(
    *const T,
    *const T,
    i64,
    i64,
    i64,
    *const T,
    *const T,
    i64,
    i64,
    i64,
    i64,
) -> Array<T>;

fn choose<T: Copy>(f: Choose<T>, a: &[T; 2], b: &[T; 2]) -> [T; 2] {
    let (a, b) = (a.as_ptr(), b.as_ptr());
    f(a, a, 0, 2, 1, b, b, 0, 2, 1, 1).into()
}

/// A field of a record has no array of f32.
fn ways_of(
    elem: &str,
) -> impl Iterator<Item = &'static (&'static str, &'static str, &'static str)> {
    let single = elem == "f32";
    WAYS.iter()
        .filter(move |(name, _, _)| !single || *name != "by_field")
}

/// The library of all ways for arrays of two `elem`.
fn ways(elem: &str) -> Option<Library> {
    let mut text = String::new();
    for (name, before, body) in ways_of(elem) {
        text.push_str(&format!(
            "{before}\npub fn {name}(a: Two, b: Two, c: i64) -> Two {{ {body} }}\n"
        ));
    }
    let text = text.replace("Two", &format!("[{elem}; 2]"));
    library(&format!("ways_{elem}"), &text, "shared")
}

#[test]
fn the_memory_of_a_host_is_only_read() {
    let (Some(wide), Some(single)) = (ways("f64"), ways("f32")) else {
        return;
    };
    // SAFETY: each symbol has the type that `ways` writes; an element is read as its bits.
    for (name, _, _) in ways_of("f64") {
        let f = unsafe { *wide.get::<Choose<u64>>(name.as_bytes()).unwrap() };
        assert_eq!(choose(f, &ONE, &NUMBERS), NUMBERS, "{name}");
        assert_eq!(choose(f, &ONE, &SIGNED), [SIGNED[0], NAN64], "{name}");
    }
    for (name, _, _) in ways_of("f32") {
        let f = unsafe { *single.get::<Choose<u32>>(name.as_bytes()).unwrap() };
        assert_eq!(choose(f, &ONE32, &SIGNED32), [NAN32, SIGNED32[1]], "{name}");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn an_array_without_a_changed_element_takes_no_memory() {
    let text = "pub fn steady(a: [f64; 2], b: [f64; 2], c: i64) -> [f64; 2] { let r: [f64; 2] = if c > 0 { b } else { a }; r }\n";
    let Some(lib) = library("steady", text, "shared") else {
        return;
    };
    // SAFETY: the symbol has the type that the source above writes.
    let f = unsafe { *lib.get::<Choose<u64>>(b"steady").unwrap() };
    let resident = || {
        let text = std::fs::read_to_string("/proc/self/statm").expect("statm");
        text.split(' ').nth(1).unwrap().parse::<usize>().unwrap() * 4096
    };
    let mut sum = choose(f, &ONE, &NUMBERS)[0];
    let before = resident();
    for _ in 0..3_000_000 {
        sum ^= choose(f, &ONE, &NUMBERS)[0];
    }
    let grown = resident().saturating_sub(before);
    assert_eq!(sum, NUMBERS[0]);
    // One array for each call is 96 MB; the other tests of this file run beside this one.
    assert!(grown < 16 << 20, "{grown} bytes");
}

#[test]
fn a_value_of_the_module_entry_is_canonical() {
    let Some(lib) = library("entry", "let a: f64 = 0.0;\na / a\n", "shared") else {
        return;
    };
    #[repr(C)]
    struct Values(f64, f64);
    // SAFETY: the entry gives the value of each statement.
    let got = unsafe { lib.get::<extern "C" fn() -> Values>(b"main").unwrap()() };
    assert_eq!([got.0, got.1].map(f64::to_bits), [0, NAN64]);
}

/// Eight f32 at the alignment of a vector.
#[repr(align(32))]
struct Lanes([u32; 8]);

#[test]
fn a_vector_instruction_writes_canonical_bits() {
    let text = libmind::mlir::lower_ir_to_mlir(&nan_vector::module()).expect("lower");
    let tools = match mlir_build::resolve_tools() {
        Ok(tools) => tools,
        Err(e) => return gate::skipped(TARGET, &format!("{e}")),
    };
    let out = scratch_dir(TARGET).join("libvector.so");
    let options = mlir_build::BuildOptions {
        preset: mlir_build::preset_for_mlir(&text.text),
        emit_mlir_file: None,
        emit_llvm_file: None,
        emit_obj_file: None,
        emit_shared: Some(&out),
        opt_pipeline: None,
        target_triple: None,
    };
    mlir_build::build_all(&text.text, &tools, &options).expect("build");
    let lib = load(&out);
    let from = Lanes(SINGLE.map(|s| s.0));
    let mut to = Lanes([0; 8]);
    // SAFETY: both addresses hold eight f32 at the alignment of the vector.
    let sum = unsafe {
        let moved = lib.get::<extern "C" fn(*const u32, *mut u32) -> i64>(b"moved");
        moved.unwrap()(from.0.as_ptr(), to.0.as_mut_ptr())
    };
    assert_eq!(to.0, SINGLE.map(|s| s.1), "{:08X?}", to.0);
    assert_eq!(sum, i64::from(NAN32), "{sum:016X}");
}
