// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A type of the program with the name of a collection is not the collection.
//!
//! A `struct vec`, `set`, `map` or `slice` of the program keeps its own methods
//! and fields, and the real `array`, `set`, `map` and slice beside it keep
//! theirs. Each program is built and run; the native back end gives the same
//! answer or refuses.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::legs::{self, Native};

const TARGET: &str = "own_collection_name_run";

const TRAIT_PUSH_BESIDE_ARRAY: &str = r#"
struct vec { n: i64 }
trait P { fn push(self, x: i64) -> i64; }
impl P for vec {
    fn push(self, x: i64) -> i64 {
        return self.n + x
    }
}
pub fn main() -> i64 {
    let mut a: array<i64> = [1, 2]
    a.push(5)
    return a[2] * 10 + a.length
}
"#;

const PLAIN_VEC_PUSH_BESIDE_ARRAY: &str = r#"
struct vec { n: i64 }
fn vec_push(v: vec, x: i64) -> i64 {
    return v.n + x
}
pub fn main() -> i64 {
    let v: vec = vec { n: 40 }
    let mut a: array<i64> = [1, 2]
    a.push(5)
    return a[2] * 10 + vec_push(v, 2)
}
"#;

const OWN_METHODS: &str = r#"
struct NAME { n: i64 }
trait P {
    fn push(self, x: i64) -> i64;
    fn len(self) -> i64;
    fn get(self, i: i64) -> i64;
    fn add(self, x: i64) -> i64;
    fn insert(self, x: i64) -> i64;
    fn contains(self, x: i64) -> i64;
    fn set(self, x: i64) -> i64;
}
impl P for NAME {
    fn push(self, x: i64) -> i64 { return self.n + x }
    fn len(self) -> i64 { return self.n + 50 }
    fn get(self, i: i64) -> i64 { return self.n * 2 + i }
    fn add(self, x: i64) -> i64 { return self.n + x + 1 }
    fn insert(self, x: i64) -> i64 { return self.n + x + 2 }
    fn contains(self, x: i64) -> i64 { return self.n + x + 3 }
    fn set(self, x: i64) -> i64 { return self.n + x + 4 }
}
fn total(xs: &[i64]) -> i64 {
    return xs.len() * 10 + xs.get(0)
}
pub fn main() -> i64 {
    let v: NAME = NAME { n: 40 }
    let mut a: array<i64> = [1, 2]
    a.push(5)
    a[0] = 7
    let mut m: map<i64, i64> = {}
    m.insert(1, 2)
    let mut s: set<i64> = {}
    s.add(9)
    let own = v.push(2) + v.len() - v.get(0) + v.add(1) + v.insert(1) + v.contains(1) + v.set(1)
    let real = a.len + a.get(2) + a[0] + m.get(1) + m.length + s.len + s.contains(9) + total(a)
    return own - 200 + real
}
"#;

const OWN_FIELDS: &str = r#"
struct NAME { len: i64, length: i64 }
pub fn main() -> i64 {
    let v: NAME = NAME { len: 1, length: 2 }
    let a: array<i64> = [1, 2, 3]
    return v.len * 100 + v.length * 10 + a.length
}
"#;

const OWN_ENUM: &str = r#"
enum set { A, B }
trait P { fn add(self, x: i64) -> i64; }
impl P for set {
    fn add(self, x: i64) -> i64 { return x + 7 }
}
fn f(e: set) -> i64 {
    return e.add(1)
}
pub fn main() -> i64 {
    let mut s: set<i64> = {}
    s.add(3)
    return f(set.A) * 10 + s.len
}
"#;

// Without a type of that name, the bare name is the collection.
const BARE_NAMES: &str = r#"
fn of_vec(v: vec) -> i64 {
    return v.length * 10 + v[1] + v.len()
}
fn of_map(m: map) -> i64 {
    m.insert(3, 4)
    return m.get(3) * 10 + m.length
}
fn of_set(s: set) -> i64 {
    s.add(3)
    return s.contains(3) * 10 + s.len
}
fn of_slice(x: slice) -> i64 {
    return x.len() * 10 + x.get(1)
}
pub fn main() -> i64 {
    let a: array<i64> = [1, 2]
    let m: map<i64, i64> = {}
    let s: set<i64> = {}
    return of_vec(a) + of_map(m) + of_set(s) + of_slice(a)
}
"#;

const NAMES: [&str; 8] = [
    "vec",
    "set",
    "setstr",
    "map",
    "mapstr",
    "slice",
    "slice_mut",
    "bytesfixed",
];

fn check(stem: &str, src: &str, want: i32) {
    let Some(got) = legs::mlir_exit(TARGET, stem, src) else {
        return;
    };
    assert_eq!(got, want, "{stem}: MLIR");
    match legs::native(TARGET, stem, src) {
        Native::Ran(native) => assert_eq!(native, want, "{stem}: native"),
        Native::Refused(_) => {}
        Native::Failed(why) => panic!("{stem}: native neither ran nor refused: {why}"),
    }
}

#[test]
fn a_push_of_the_program_leaves_the_array_alone() {
    check("trait_push", TRAIT_PUSH_BESIDE_ARRAY, 53);
    check("plain_vec_push", PLAIN_VEC_PUSH_BESIDE_ARRAY, 92);
}

#[test]
fn a_type_of_the_program_keeps_its_methods() {
    for name in NAMES {
        let src = OWN_METHODS.replace("NAME", name);
        check(&format!("methods_{name}"), &src, 83);
    }
    check("enum_set", OWN_ENUM, 81);
}

/// `fn len(k: i64)` of an `impl` for the `vec` of the program has no value of its type: the list
/// took it for its own method, and read an address as the number.
#[test]
fn a_function_without_a_value_of_its_type_leaves_the_array_alone() {
    let list = "let mut a: array<i64> = [1, 2]; a.push(5);";
    for (stem, method, body, want) in [
        ("len", "len(k: i64) -> i64", "return k * 1000;", 3),
        ("get", "get(at: i64, v: vec) -> i64", "return v.n + at;", 5),
        ("pop", "pop() -> i64", "return 9;", 25),
        ("new", "new() -> vec", "return vec { n: 50 };", 71),
    ] {
        let read = match stem {
            "len" => format!("{list} return a.len();"),
            "get" => format!("{list} return a.get(2);"),
            "pop" => format!("{list} return a.pop() + a.len() * 10;"),
            _ => "let mut a: array<i64> = array<i64>.new(); a.push(7); return a.len() + a[0] * 10;"
                .to_string(),
        };
        let src = format!(
            "struct vec {{ n: i64 }}\ntrait P {{ fn {method} }}\n\
             impl P for vec {{ fn {method} {{ {body} }} }}\n\
             pub fn main() -> i64 {{ {read} }}\n"
        );
        check(&format!("no_value_{stem}"), &src, want);
    }
}

#[test]
fn a_type_of_the_program_keeps_its_fields() {
    for name in NAMES {
        let src = OWN_FIELDS.replace("NAME", name);
        check(&format!("fields_{name}"), &src, 123);
    }
}

#[test]
fn a_bare_name_without_such_a_type_is_the_collection() {
    check("bare_names", BARE_NAMES, 98);
}
