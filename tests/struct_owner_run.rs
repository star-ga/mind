// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Structs and private functions of one name in several modules: each value is read with the
//! layout of the module that declares it, and each module calls its own private function.

#![cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]

mod common;

use common::project_parity::{Modules, assert_both};

/// A struct of the program with the name of a private struct of std, in another field order.
#[test]
fn a_std_value_is_read_with_the_std_layout() {
    let main = "import std.tui;
struct Box { width: i64, height: i64, row: i64, col: i64, }
fn score() -> i64 {
    let b = tui.tui_box_new(2, 3, 40, 10);
    let c = Box { width: 7, height: 8, row: 1, col: 1 };
    if tui.tui_box_width(b) != 40 {
        return 0;
    }
    return b.width + b.row * 100 + c.width;
}";
    assert_both("owner_std", main, &[], 247);
}

/// `Row` is written the same in both modules, the `Item` that it holds is not.
#[test]
fn a_struct_field_has_the_layout_of_its_own_module() {
    let main = "import lib_a;
import lib_b;
fn score() -> i64 {
    let p = lib_a.mka();
    let q = lib_b.mkb();
    return p.it.y * 10 + q.it.y;
}";
    let a = "pub struct Item { x: i64, y: i64 }
pub struct Row { n: i64, it: Item }
pub fn mka() -> Row {
    return Row { n: 1, it: Item { x: 1, y: 5 } };
}
";
    let b = "pub struct Item { y: i64, x: i64 }
pub struct Row { n: i64, it: Item }
pub fn mkb() -> Row {
    return Row { n: 2, it: Item { y: 7, x: 9 } };
}
";
    let modules: Modules = &[("lib_a", a), ("lib_b", b)];
    assert_both("owner_nested", main, modules, 57);
}

/// A type written with its module is the struct of that module, not the local one.
#[test]
fn a_qualified_struct_type_is_the_struct_of_that_module() {
    let main = "import geo.shapes;
struct Point { x: i64, y: i64 }
fn gety(p: shapes.Point) -> i64 {
    return p.y;
}
fn score() -> i64 {
    let o = Point { x: 1, y: 2 };
    return gety(shapes.mk()) * 10 + o.y;
}";
    let shapes = "pub struct Point { y: i64, x: i64 }
pub fn mk() -> Point {
    return Point { y: 7, x: 9 };
}
";
    assert_both("owner_qualified", main, &[("geo/shapes", shapes)], 72);
}

/// A struct that a module keeps out of its export list is not what a bare name means elsewhere.
#[test]
fn a_bare_name_means_the_exported_struct() {
    let main = "import lib_a;
import lib_b;
fn gety(p: Point) -> i64 {
    return p.y;
}
fn score() -> i64 {
    let p = gety(lib_a.mka());
    let q = lib_a.geta(Point { x: 1, y: 5 });
    return p + q * 10 + lib_b.area(4) * 10;
}";
    let a = "pub struct Point { x: i64, y: i64 }
pub fn mka() -> Point {
    return Point { x: 1, y: 5 };
}
pub fn geta(p: Point) -> i64 {
    return p.y;
}
";
    let b = "export { area }
struct Point { y: i64, x: i64 }
fn area(w: i64) -> i64 {
    let p = Point { y: w, x: 3 };
    return p.y * p.x;
}
";
    let modules: Modules = &[("lib_a", a), ("lib_b", b)];
    assert_both("owner_exported", main, modules, 175);
}

/// The one struct of a name is still found when its module does not export it.
#[test]
fn a_struct_that_only_one_import_declares_is_found() {
    let main = "import kept;
fn gety(p: P) -> i64 {
    return p.y;
}
fn score() -> i64 {
    return gety(kept.make());
}";
    let kept = "export { make }
struct P { x: i64, y: i64 }
fn make() -> P {
    return P { x: 1, y: 5 };
}
";
    let far = "struct P { y: i64, x: i64 }
pub fn unused() -> i64 {
    let p = P { y: 2, x: 3 };
    return p.x;
}
";
    let modules: Modules = &[("kept", kept), ("far", far)];
    assert_both("owner_unexported", main, modules, 5);
}

const CALLS: &str = "import a;
import b;
fn score() -> i64 {
    return a.fa(1) + b.fb(2);
}";

/// `helper` of two modules, each with an attribute that exports nothing.
#[test]
fn private_functions_with_an_annotation_do_not_collide() {
    let a = "#[deterministic]
fn helper(x: i64) -> i64 {
    return x + 1;
}
pub fn fa(x: i64) -> i64 {
    return helper(x);
}
";
    let b = "#[deterministic]
fn helper(x: i64) -> i64 {
    return x * 10;
}
pub fn fb(x: i64) -> i64 {
    return helper(x);
}
";
    assert_both("owner_annotated_fn", CALLS, &[("a", a), ("b", b)], 22);
}

/// The instances of a private generic function of two modules are private too.
#[test]
fn private_generic_functions_do_not_collide() {
    let a = "fn id<T>(x: T) -> T {
    return x;
}
pub fn fa(x: i64) -> i64 {
    return id(x) + 1;
}
";
    let b = "fn id<T>(x: T) -> T {
    return x;
}
pub fn fb(x: i64) -> i64 {
    return id(x) * 10;
}
";
    assert_both("owner_generic_fn", CALLS, &[("a", a), ("b", b)], 22);
}
