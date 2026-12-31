// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `std/fs_dir.mind`, the part of std.fs that reads and removes a folder. std.fs gives its names on.

use libmind::eval::lower::lower_to_ir;
use libmind::parser;

#[cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]
use super::mlir_functional::{compile_to_so, out_dir, py};

const FS_DIR_SRC: &str = include_str!("../../std/fs_dir.mind");

const FUNCTIONS: [&str; 8] = [
    "read_dir",
    "remove_recursive",
    "direntry_name_addr",
    "direntry_name_len",
    "direntry_is_dir",
    "direntry_is_file",
    "dir_vec_len",
    "dir_vec_get",
];

#[test]
fn fs_dir_mind_parses_and_lowers() {
    let part = lower_to_ir(&parser::parse(FS_DIR_SRC).expect("std/fs_dir.mind must parse"));
    let part = part.expect("lowering");
    for want in FUNCTIONS {
        assert!(
            super::has_fn(&part, want),
            "std/fs_dir.mind: missing FnDef `{want}`"
        );
    }
}

#[cfg(feature = "cross-module-imports")]
#[test]
fn fs_dir_auto_exports() {
    use libmind::project::module_table::collect_module_exports;

    let part = parser::parse(FS_DIR_SRC).expect("std/fs_dir.mind must parse");
    let part = collect_module_exports("std.fs_dir", &part);
    for want in FUNCTIONS {
        assert!(
            part.exported.iter().any(|s| s == want),
            "std.fs_dir must auto-export `{want}`; got {:?}",
            part.exported
        );
    }
}

#[cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]
#[test]
fn fs_read_dir() {
    // A program of a user: std.fs gives read_dir on from its part.
    let src = "import std.fs;\n\n\
        pub fn list(path: i64) -> i64 {\n    return read_dir(path);\n}\n\
        pub fn count(v: i64) -> i64 {\n    return dir_vec_len(v);\n}\n\
        pub fn entry(v: i64, i: i64) -> i64 {\n    return dir_vec_get(v, i);\n}\n\
        pub fn name_len(e: i64) -> i64 {\n    return direntry_name_len(e);\n}\n\
        pub fn name_addr(e: i64) -> i64 {\n    return direntry_name_addr(e);\n}\n";
    let Some(so) = compile_to_so(src, "fs_read_dir") else {
        return;
    };
    let so_str = so.to_string_lossy().into_owned();
    let out_dir = out_dir().to_string_lossy().into_owned();
    let script = format!(
        r#"
import ctypes, os, sys
lib = ctypes.CDLL('{so}')
lib.list.restype = ctypes.c_int64; lib.list.argtypes = [ctypes.c_int64]
lib.count.restype = ctypes.c_int64; lib.count.argtypes = [ctypes.c_int64]
lib.entry.restype = ctypes.c_int64; lib.entry.argtypes = [ctypes.c_int64, ctypes.c_int64]
lib.name_len.restype = ctypes.c_int64; lib.name_len.argtypes = [ctypes.c_int64]
lib.name_addr.restype = ctypes.c_int64; lib.name_addr.argtypes = [ctypes.c_int64]

dirpath = '{out_dir}'
path_buf = dirpath.encode() + b'\x00'
cbuf = (ctypes.c_uint8 * len(path_buf))(*path_buf)
vec = lib.list(ctypes.addressof(cbuf))
n = lib.count(vec)
assert n > 0, f'read_dir returned 0 entries for {{dirpath!r}}'
# Collect names
names = []
for i in range(n):
    e = lib.entry(vec, i)
    nlen = lib.name_len(e)
    naddr = lib.name_addr(e)
    raw = (ctypes.c_uint8 * nlen).from_address(naddr)
    names.append(bytes(raw).decode())
print('ok', len(names))
"#,
        so = so_str,
        out_dir = out_dir,
    );
    let result = py(&script);
    assert!(result.starts_with("ok"), "fs_read_dir: {result}");
}
