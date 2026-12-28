// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Every place in the sources that can store or show float bits is known by
//! name: the list of `src/mlir/canonical_nan.rs`, or a row below with the reason
//! why no NaN step stands there. The scan reads the operation, not the type: a
//! store whose type is a variable of the emitter counts as a store of floats.
//! What the emitters write is judged in tests/canonical_nan_places.rs.

use std::collections::BTreeMap;
use std::path::Path;

const STEP: &str = "src/mlir/canonical_nan.rs";
const RESULTS: &str = "src/mlir/host_results.rs";
const LOWER: &str = "src/mlir/lowering.rs";
const RETURN: &str = "src/mlir/region_return.rs";
const SUMS: &str = "src/mlir/f32_sum.rs";
const PREVIEW: &str = "src/eval/mlir_export.rs";
const REGISTER: &str = "a change of width gives a register: the next place takes the step";
const TENSOR: &str = "a tensor is shown only by an element, which is a register, or as a result of a function, Place::HostResult";
const SHOW: &str = "the text of the preview tool `mind`; no output of mindc comes from it";

/// `(file, operation, how many, why it is right)`.
const EMITTERS: &[(&str, &str, usize, &str)] = &[
    (
        STEP,
        "arith.bitcast",
        5,
        "the step, and a cast of a value that took it",
    ),
    (STEP, "extf", 1, REGISTER),
    (STEP, "truncf", 1, REGISTER),
    (STEP, "linalg.yield", 1, "Place::TensorStore"),
    (
        RESULTS,
        "tensor.generate",
        1,
        "Place::HostResult, each element of an array",
    ),
    (
        LOWER,
        "arith.bitcast",
        5,
        "one integer to itself; four are the absolute value inside a kernel, whose result takes the step",
    ),
    (
        SUMS,
        "arith.bitcast",
        2,
        "the absolute value inside a sum, whose result takes the step in the caller",
    ),
    (
        SUMS,
        "llvm.store",
        1,
        "an open sum on the stack of the join: no program sees it",
    ),
    (LOWER, "extf", 1, REGISTER),
    (LOWER, "truncf", 1, REGISTER),
    (RETURN, "truncf", 1, REGISTER),
    (
        LOWER,
        "llvm.store",
        5,
        "one is Place::KernelStore; the source stores integers only; three are integer kernels",
    ),
    (LOWER, "tensor.insert", 1, "Place::ArrayStore"),
    (LOWER, "tensor.from_elements", 1, TENSOR),
    (LOWER, "linalg.fill", 1, "a constant, written canonical"),
    (
        LOWER,
        "linalg.generic",
        3,
        "its yield is Place::TensorStore",
    ),
    (LOWER, "linalg.matmul", 1, TENSOR),
    (LOWER, "linalg.conv_2d_nhwc_hwcf", 1, TENSOR),
    ("src/mlir/mod.rs", "linalg.fill", 1, "the constant 0"),
    (
        "src/mlir/negative_zeros.rs",
        "tensor.generate",
        2,
        "each element is the constant -0.0; the other one is the text of its unit test",
    ),
    (
        "src/mlir/narrow_array.rs",
        "linalg.generic",
        1,
        "an i32 is widened or an i64 is cut: integers only",
    ),
    (
        "src/mlir/narrow_array.rs",
        "linalg.yield",
        1,
        "the integer of the same conversion",
    ),
    (PREVIEW, "linalg.dot", 1, SHOW),
    (PREVIEW, "linalg.fill", 3, SHOW),
    (PREVIEW, "linalg.generic", 2, SHOW),
    (PREVIEW, "linalg.matmul", 1, SHOW),
    (PREVIEW, "linalg.transpose", 1, SHOW),
    (PREVIEW, "linalg.yield", 2, SHOW),
    (PREVIEW, "tensor.from_elements", 2, SHOW),
    (PREVIEW, "tensor.insert_slice", 1, SHOW),
    (
        "src/eval/mlir_build.rs",
        "linalg.",
        1,
        "reads a text, writes none",
    ),
    (COPIES, "bufferization.access", 1, "a mark on a parameter"),
    (COPIES, "bufferization.alloc_tensor", 2, WHOLE),
    (COPIES, "linalg.copy", 1, WHOLE),
    (COPIES, "tensor.insert", 2, "reads a text, writes none"),
    (COPY_TESTS, "bufferization.access", 1, TEXTS),
    (COPY_TESTS, "bufferization.alloc_tensor", 3, TEXTS),
    (COPY_TESTS, "linalg.copy", 3, TEXTS),
    (COPY_TESTS, "tensor.insert", 14, TEXTS),
];

const COPIES: &str = "src/mlir/value_copies.rs";
const COPY_TESTS: &str = "src/mlir/value_copies_tests.rs";
const WHOLE: &str =
    "a copy of a whole array: each element keeps its bits, written by a named place";
const TEXTS: &str = "the texts of the unit tests of the copies; no output of mindc comes from them";

const INSIDE: &str = "a part of a kernel: its float stays in a register";
const VECTOR: &str = "one vector operation inside a kernel: its float stays in a register";

/// Functions of the C runtime that hold a float, with the reason.
const C_FUNCTIONS: &[(&str, &str)] = &[
    ("mind_blas_hfold8", INSIDE),
    ("mind_blas_fabs_bits", INSIDE),
    ("mind_blas_dot_f32_scalar", INSIDE),
    ("mind_blas_dot_l1_f32_scalar", INSIDE),
    ("mind_blas_dot_f32_avx2", INSIDE),
    ("mind_blas_dot_l1_f32_avx2", INSIDE),
    ("mind_blas_join_blocks", INSIDE),
    ("mind_blas_sum_blocks", INSIDE),
    ("mind_blas_result_bits", "the step"),
    ("mind_blas_pack_f32", "gives the bits of the step"),
    (
        "__mind_blas_dot_f32",
        "the result goes through mind_blas_pack_f32",
    ),
    (
        "__mind_blas_dot_l1_f32",
        "the result goes through mind_blas_pack_f32",
    ),
    ("mind_blas_linf_tail", INSIDE),
    ("mind_blas_dot_linf_f32_scalar", INSIDE),
    ("mind_blas_dot_linf_f32_avx2", INSIDE),
    (
        "__mind_blas_dot_linf_f32",
        "the result goes through mind_blas_pack_f32",
    ),
    (
        "__mind_blas_matmul_rmajor_f32",
        "stores the bits of the step",
    ),
    ("_mm256_setzero_ps", VECTOR),
    ("_mm256_add_ps", VECTOR),
    ("_mm256_sub_ps", VECTOR),
    ("_mm256_mul_ps", VECTOR),
    ("_mm256_and_ps", VECTOR),
    ("_mm256_castsi256_ps", VECTOR),
    ("_mm256_castps_si256", VECTOR),
    ("_mm256_loadu_ps", VECTOR),
    (
        "_mm256_storeu_ps",
        "the target is the array `lanes` on the stack of a kernel",
    ),
];

/// Operations that change, show or store the bits of a value.
const OPERATIONS: &[&str] = &[
    "arith.bitcast",
    "llvm.bitcast",
    "truncf",
    "extf",
    "fptrunc",
    "fpext",
    "llvm.store",
    "tensor.insert",
    "tensor.from_elements",
    "tensor.splat",
    "tensor.generate",
    "affine.store",
    "memref.store",
    "memref.copy",
    "vector.store",
    "vector.scatter",
    "vector.maskedstore",
    "vector.compressstore",
    "transfer_write",
    "atomicrmw",
    "atomic_rmw",
    "cmpxchg",
    "intr.mem",
    "intr.masked",
    "linalg.",
    "bufferization.",
    "math.copysign",
];

type Counts = BTreeMap<(String, String), usize>;

/// The element of a stored type is an integer of a written or a computed width.
fn integer(ty: &str) -> bool {
    let elem = ty.trim_end_matches('>').rsplit(['x', '<']).next().unwrap();
    let width = elem.strip_prefix('i').unwrap_or("");
    width.starts_with(|c: char| c.is_ascii_digit() || c == '{')
}

/// A store or a cast that is written with integer types.
fn integers_only(op: &str, text: &str) -> bool {
    let types = |end: &str| text.split(end).next().unwrap().rsplit(" : ").next();
    match op {
        "llvm.store" => types(", !llvm.ptr").is_some_and(integer),
        "arith.bitcast" | "llvm.bitcast" => {
            let to = text
                .split(" to ")
                .nth(1)
                .and_then(|t| t.split(['"', '\\']).next());
            types(" to ").is_some_and(integer) && to.is_some_and(integer)
        }
        _ => false,
    }
}

/// Count the operations of one Rust source. A text that goes on behind a `\` is one line.
fn count(file: &str, source: &str, found: &mut Counts) {
    let code: String = source
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .map(|l| match l.strip_suffix('\\') {
            Some(open) => open.trim_start().to_string(),
            None => format!("{}\n", l.trim_start()),
        })
        .collect();
    for line in code.lines() {
        for op in OPERATIONS {
            for (at, _) in line.match_indices(op) {
                let part = |c: char| c.is_alphanumeric() || c == '_';
                let word = |c: char| c.is_alphanumeric() || c == '_' || c == '.';
                let name = line[at..].split(|c| !word(c)).next().unwrap();
                if line[..at].ends_with(part) || integers_only(op, &line[at..]) {
                    continue;
                }
                *found
                    .entry((file.to_string(), name.to_string()))
                    .or_default() += 1;
            }
        }
    }
}

fn walk(dir: &Path, out: &mut Vec<String>) {
    let entries = std::fs::read_dir(dir)
        .expect("folder")
        .map(|e| e.expect("entry").path());
    let mut entries: Vec<_> = entries.collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            walk(&path, out);
        } else {
            out.push(path.to_str().expect("name").to_string());
        }
    }
}

/// `(path below the root of the repository, text)` of each file of `dir` with one of the endings.
fn sources(dir: &str, endings: &[&str]) -> Vec<(String, String)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    walk(&root.join(dir), &mut files);
    files.retain(|f| endings.iter().any(|e| f.ends_with(e)));
    assert!(!files.is_empty(), "no source in {dir}");
    let read = |f: String| {
        let text = std::fs::read_to_string(&f).expect(&f);
        let name = Path::new(&f).strip_prefix(root).expect("below the root");
        (name.to_str().expect("name").replace('\\', "/"), text)
    };
    files.into_iter().map(read).collect()
}

#[test]
fn an_emitter_of_float_bits_is_on_the_list() {
    let mut found = Counts::new();
    for (file, text) in sources("src", &[".rs"]) {
        count(&file, &text, &mut found);
    }
    let mut listed = Counts::new();
    for (file, op, n, why) in EMITTERS {
        assert!(!why.is_empty());
        listed.insert((file.to_string(), op.to_string()), *n);
    }
    let new: Vec<_> = found
        .iter()
        .filter(|(k, n)| listed.get(k) != Some(n))
        .collect();
    let gone: Vec<_> = listed
        .iter()
        .filter(|(k, n)| found.get(k) != Some(n))
        .collect();
    assert!(
        new.is_empty() && gone.is_empty(),
        "an emitter of float bits without a named place\nin the sources: {new:#?}\nin the list: {gone:#?}"
    );
}

#[test]
fn a_new_emitter_is_seen_with_any_form_of_its_type() {
    for (line, counted) in [
        ("out.push_str(\"llvm.store %x, %p : f32, !llvm.ptr\");", 1),
        ("format!(\"llvm.store %x, %p : {ty}, !llvm.ptr\")", 1),
        (
            "\"llvm.store %x, %p {{alignment = 4 : i64}} : \\\n   vector<8xf32>, !llvm.ptr\"",
            1,
        ),
        ("\"linalg.fill ins(%x : f64) outs(%m : memref<2xf64>)\"", 1),
        ("\"arith.bitcast %x : f64 to i64\"", 1),
        (
            "\"llvm.store %x, %p {{alignment = 4 : i64}} : \\\n   vector<8xi32>, !llvm.ptr\"",
            0,
        ),
        ("\"llvm.store %x, %p : i64, !llvm.ptr\"", 0),
        ("\"llvm.bitcast %x : vector<16xi32> to vector<64xi8>\"", 0),
        ("// llvm.store %x, %p : f32, !llvm.ptr", 0),
    ] {
        let mut found = Counts::new();
        count("one.rs", line, &mut found);
        assert_eq!(found.values().sum::<usize>(), counted, "{line}");
    }
}

/// The names of the functions of a C source whose text holds a float, and the
/// pointers through which one can be written.
fn c_floats(source: &str) -> (Vec<String>, usize) {
    let code: Vec<&str> = source
        .lines()
        .map(|l| l.split("//").next().unwrap())
        .collect();
    let word = |text: &str| {
        let mut words = text.split(|c: char| !c.is_alphanumeric() && c != '_');
        let register = [
            "__m128", "__m256", "__m512", "__m128d", "__m256d", "__m512d",
        ];
        let vector = |w: &str| register.contains(&w) || w.ends_with("_ps") || w.ends_with("_pd");
        words.any(|w| w == "float" || w == "double" || w.starts_with("vst1") || vector(w))
    };
    let (mut names, mut open, mut pointers) = (Vec::new(), String::new(), 0);
    for line in code {
        let spaced = line.replace(' ', "");
        for ty in ["float*", "double*"] {
            pointers += spaced.matches(ty).count() - spaced.matches(&format!("const{ty}")).count();
        }
        open.push_str(line);
        open.push('\n');
        if line.starts_with('}')
            || (line.contains('{') && line.contains('}') && !line.starts_with(' '))
        {
            // A typedef in front of a function names a type of functions, no function.
            let head = open.lines().find(|l| {
                l.contains('(') && !l.starts_with([' ', '#']) && !l.starts_with("typedef ")
            });
            if let (true, Some(head)) = (word(&open), head) {
                // `MIND_VEC(type) name(..)` gives the attributes and the type of a vector function.
                let typed = head.strip_prefix("MIND_VEC(");
                let head = typed.map_or(head, |h| h.split_once(") ").expect("a name").1);
                let name = head.split('(').next().unwrap();
                names.push(name.rsplit([' ', '*']).next().unwrap().to_string());
            }
            open.clear();
        }
    }
    (names, pointers)
}

#[test]
fn a_function_of_the_c_runtime_with_a_float_is_on_the_list() {
    let (mut names, mut pointers, mut steps) = (Vec::new(), 0, 0);
    // On integers: a C compiler may remove `v != v ? nan : v`, and one that keeps it
    // gives the right values, so no result can show the wrong form.
    let step = "return (bits & 0x7fffffffu) > 0x7f800000u ? 0x7fc00000u : bits;";
    for (_, text) in sources("runtime-support", &[".c", ".h"]) {
        steps += text.matches(step).count();
        let (more, n) = c_floats(&text);
        names.extend(more);
        pointers += n;
    }
    assert_eq!(
        steps, 1,
        "the one step of the C runtime, on the integer bits"
    );
    assert!(C_FUNCTIONS.iter().all(|(_, why)| !why.is_empty()));
    let listed: Vec<&str> = C_FUNCTIONS.iter().map(|f| f.0).collect();
    assert_eq!(
        names, listed,
        "a float in a function of the C runtime without a reason"
    );
    assert_eq!(
        pointers, 3,
        "the target of the matmul, its cast and `_mm256_storeu_ps`: no other float memory is written"
    );
    let kernel =
        "MIND_EXPORT int64_t scale(int64_t y, int64_t n) {\n    ((float *)y)[0] = 2.0f;\n}\n";
    assert_eq!(
        c_floats(kernel),
        (vec!["scale".to_string()], 1),
        "the scan sees a new kernel"
    );
    let vector = "MIND_VEC(__m256) _mm256_neg_ps(__m256 a) { return -a; }\n";
    assert_eq!(
        c_floats(vector),
        (vec!["_mm256_neg_ps".to_string()], 0),
        "the scan sees a new vector function by its name"
    );
}
