//! The types of a signature are in the hashed bytes: two programs that differ in one
//! of them have two `trace_hash` values.

use super::*;
use libmind::ir::compact::parse_mic3;

/// Each pair is one program with `T` replaced by the left and the right type.
const PAIRS: [(&str, &str, &str, &str); 8] = [
    ("pass", "pub fn f(x: T) -> T { x }\n", "i64", "f64"),
    (
        "add32",
        "pub fn f(a: T, b: T) -> T { a + b }\n",
        "i64",
        "i32",
    ),
    (
        "addf",
        "pub fn f(a: T, b: T) -> T { a + b }\n",
        "i64",
        "f64",
    ),
    ("div", "pub fn f(a: T, b: T) -> T { a / b }\n", "i64", "u64"),
    ("rem", "pub fn f(a: T, b: T) -> T { a % b }\n", "i64", "u64"),
    (
        "shr",
        "pub fn f(a: T, b: T) -> T { a >> b }\n",
        "i64",
        "u64",
    ),
    ("lt", LT, "i64", "u64"),
    ("mul", "pub fn f(a: T, b: T) -> T { a * b }\n", "f32", "f64"),
];

const LT: &str = "pub fn f(a: T, b: T) -> i64 { if a < b { return 1; } return 2; }\n";

fn program(template: &str, ty: &str) -> String {
    let body = template.replace("T", ty);
    format!("{body}\nfn main() -> i64 {{ 0 }}\n")
}

fn bytes_of(dir: &Path, tag: &str, source: &str) -> Vec<u8> {
    std::fs::read(unattested(dir, tag, source)).expect("read the artifact")
}

fn trace_hash(dir: &Path, tag: &str, source: &str) -> String {
    let report = verify_json(&attested(dir, tag, source));
    assert_eq!(report.code, Some(0), "{tag}: {}", report.stderr);
    let hash = report.json["trace_hash"].as_str().expect("a trace_hash");
    assert_eq!(hash.len(), 64, "{tag}: {hash}");
    hash.to_string()
}

#[test]
fn two_types_of_a_signature_give_two_trace_hashes() {
    let dir = common::scratch_dir("verify_scope");
    for (tag, template, left, right) in PAIRS {
        let a = trace_hash(&dir, &format!("{tag}_l"), &program(template, left));
        let b = trace_hash(&dir, &format!("{tag}_r"), &program(template, right));
        assert_ne!(a, b, "{tag}: {left} and {right} have one trace_hash");
    }
    let a = trace_hash(
        &dir,
        "u8_l",
        &program("pub fn f(x: T) -> i64 { 1 }\n", "i64"),
    );
    let b = trace_hash(
        &dir,
        "u8_r",
        &program("pub fn f(x: T) -> i64 { 1 }\n", "u8"),
    );
    assert_ne!(a, b, "a narrow type stays distinct");
}

/// A type in brackets is that type, so it makes no record and no other bytes.
#[test]
fn a_type_in_brackets_is_that_type() {
    let dir = common::scratch_dir("verify_scope");
    for (tag, ty) in [("plain", "i64"), ("narrow", "u32")] {
        let t = "pub fn h(x: T) -> T { x }\n";
        let bare = trace_hash(&dir, &format!("bare_{tag}"), &program(t, ty));
        let held = trace_hash(
            &dir,
            &format!("held_{tag}"),
            &program(t, &format!("({ty})")),
        );
        assert_eq!(
            bare, held,
            "{tag}: ({ty}) and {ty} have two trace_hash values"
        );
    }
}

/// A function inside of a function and an instance of a generic have records too.
#[test]
fn the_record_reaches_inner_functions_and_instances() {
    let dir = common::scratch_dir("verify_scope");
    let inner = "pub fn f() -> i64 {\n    fn h(x: T) -> i64 { 1 }\n    2\n}\n";
    let a = bytes_of(&dir, "inner_l", &program(inner, "u64"));
    let b = bytes_of(&dir, "inner_r", &program(inner, "f64"));
    assert_ne!(a, b);
    let generic = "fn id<T>(x: T) -> T { x }\nfn main() -> i64 { id(2.5) as i64 }\n";
    let module = parse_mic3(&bytes_of(&dir, "generic", generic)).expect("decode");
    assert_eq!(module.signatures_without_types(), 1, "`main` only");
}

/// `emit(parse(bytes)) == bytes`, no record in the decoded stream, and the alias of a
/// type is written as its target.
#[test]
fn the_record_is_wire_content_only_and_round_trips() {
    let dir = common::scratch_dir("verify_scope");
    let source = "type Word = u64;\npub fn f(a: Word, b: [f32; 2], c: &[u64]) -> f64 { 1.0 }\n\
                  fn main() -> i64 { 0 }\n";
    let bytes = bytes_of(&dir, "forms", source);
    let plain = source.replace("a: Word", "a: u64");
    assert_eq!(bytes, bytes_of(&dir, "forms_plain", &plain));
    let module = parse_mic3(&bytes).expect("decode");
    assert_eq!(emit_mic3(&module), bytes);
    let declared = |i: &Instr| matches!(i, Instr::ExternFnDecl { .. });
    assert!(!module.instrs.iter().any(declared), "a record stayed");
    assert_eq!(module.signatures_without_types(), 1, "`main` only");
}

/// A module of only i64 has the bytes that it had before the records.
#[test]
fn a_module_of_only_i64_has_no_record() {
    let dir = common::scratch_dir("verify_scope");
    let bytes = bytes_of(&dir, "only_i64", SELF_CONTAINED);
    let module = parse_mic3(&bytes).expect("decode");
    assert_eq!(module.signatures_without_types(), 2);
    let records = bytes.windows(3).filter(|w| w == b"fn ").count();
    assert_eq!(records, 0, "a record in a module of only i64");
}

/// A record from outside that does not fit its function is refused by name.
#[test]
fn a_record_that_does_not_fit_is_refused() {
    let record = |name: &str, types: &[&str]| Instr::ExternFnDecl {
        name: name.into(),
        param_types: types.iter().map(|t| (*t).to_string()).collect(),
        ret_type: None,
        is_varargs: false,
        vararg_hints: vec![],
        callconv: libmind::ast::CallConv::C,
        binding: libmind::ast::ExternBinding::Base,
    };
    let dir = common::scratch_dir("verify_scope");
    let base = parse_mic3(&bytes_of(&dir, "bad_base", SELF_CONTAINED)).expect("decode");
    let at = |m: &IRModule| {
        m.instrs
            .iter()
            .position(|i| matches!(i, Instr::FnDef { name, .. } if name == "double"))
            .expect("double")
    };
    for (bad, offset, said) in [
        (record("fn f", &["u64"]), 1, "names no function"),
        (record("fn double", &["u64"]), 0, "names no function"),
        (record("fn double", &["u64", "u64"]), 1, "parameter types"),
        (record("fn double", &["i64"]), 1, "no type other than i64"),
    ] {
        let mut module = base.clone();
        let place = at(&module) + offset;
        module.instrs.insert(place, bad);
        let error = parse_mic3(&emit_mic3(&module)).expect_err(said);
        assert!(error.message.contains(said), "{}", error.message);
    }
}

/// The decoded bytes of a typed signature lower to the MLIR text of the source.
#[cfg(feature = "mlir-build")]
#[test]
fn the_decoded_module_lowers_like_the_source() {
    let dir = common::scratch_dir("verify_scope");
    for (tag, template, _, right) in PAIRS {
        let source = program(template, right);
        let src = common::scratch_src_in(&dir, &format!("{tag}_m.mind"), &source);
        let live = mindc(&[path_str(&src), "--emit-mlir"]);
        assert!(live.status.success(), "{tag}: {}", output_text(&live));
        let live = String::from_utf8_lossy(&live.stdout);
        let bytes = bytes_of(&dir, &format!("{tag}_b"), &source);
        let mut module = parse_mic3(&bytes).expect("decode");
        let text = libmind::mlir::compile_ir_to_mlir_text(&mut module).expect("lower");
        assert_eq!(live.trim(), text.trim(), "{tag}");
    }
}

/// Each pair differs in a type that stands behind a name, so its bytes differ too.
#[test]
fn a_type_behind_a_name_is_written_as_its_target() {
    let dir = common::scratch_dir("verify_scope");
    let element = "type F = T;\npub fn f(x: tensor<F[2]>) -> i64 { 1 }\n";
    let body = "pub fn f() -> i64 { type W = T; fn h(x: W) -> i64 { 1 } 2 }\n";
    for (tag, template) in [("element", element), ("body", body)] {
        let a = bytes_of(&dir, &format!("{tag}_l"), &program(template, "f32"));
        let b = bytes_of(&dir, &format!("{tag}_r"), &program(template, "f64"));
        assert_ne!(a, b, "{tag}");
        parse_mic3(&a).expect("the writer's record is read");
    }
    let odd = "type F = [u8; 2];\npub fn f(x: tensor<F[2]>) -> i64 { 1 }\nfn main() -> i64 { 0 }\n";
    parse_mic3(&bytes_of(&dir, "odd_element", odd)).expect("the writer's record is read");
}

/// A chain of aliases is followed by a loop, so its length takes no stack.
#[test]
fn a_chain_of_4096_alias_names_ends_at_its_target() {
    let dir = common::scratch_dir("verify_scope");
    let mut chain = String::from("type C0 = u64;\n");
    for n in 1..4096 {
        chain.push_str(&format!("type C{n} = C{};\n", n - 1));
    }
    let source = format!("{chain}pub fn f(x: C4095) -> i64 {{ 1 }}\nfn main() -> i64 {{ 0 }}\n");
    let bytes = bytes_of(&dir, "chain", &source);
    let held = |text: &[u8]| bytes.windows(text.len()).any(|w| w == text);
    assert!(held(b"fn f") && held(b"u64"), "the record holds the target");
    assert!(!held(b"C4095"), "the record holds the alias name");
}

/// Two functions of one name have no record: the build refuses them, whatever their types are.
#[test]
fn two_types_under_one_name_are_refused() {
    let dir = common::scratch_dir("verify_scope");
    for second in ["f64", "u64"] {
        let source = format!(
            "module a {{ pub fn g(x: u64) -> i64 {{ 1 }} }}\n\
             module b {{ pub fn g(x: {second}) -> i64 {{ 1 }} }}\n\
             fn main() -> i64 {{ 0 }}\n"
        );
        let path = common::scratch_src_in(&dir, "twins.mind", &source);
        let made = dir.join("twins.mic3");
        let out = Command::new(common::mindc_bin())
            .arg(&path)
            .arg("--emit-mic3")
            .arg(&made)
            .output()
            .expect("spawn mindc");
        assert!(!out.status.success(), "{second}: {}", output_text(&out));
        assert!(output_text(&out).contains("E2035"), "{second}");
        assert!(!made.exists(), "{second}: an artifact");
    }
}

/// In a project an imported type is written with its target or with its module.
#[test]
fn an_imported_type_is_written_with_its_target_or_its_module() {
    let project = |tag: &str, a: &str, main: &str| {
        let dir = common::scratch_dir("verify_scope_project");
        let main = format!("{main}\nfn main() -> i64 {{ 0 }}\n");
        let files = [("a.mind", a), ("b.mind", "pub struct P { w: i64 }\n")];
        let files = [files[0], files[1], ("main.mind", main.as_str())];
        let out = emit_project(&dir.join(tag), &files, &[]);
        let report = verify_json(&out);
        assert_eq!(report.code, Some(0), "{tag}: {}", report.stderr);
        std::fs::read(out).expect("read the artifact")
    };
    let nested = "import a;\nfn f(x: &[a.W]) -> i64 { 1 }";
    let one = project("u64", "pub type W = u64;\n", nested);
    assert_ne!(one, project("f64", "pub type W = f64;\n", nested));
    let held = "pub struct P { v: i64 }\n";
    let from_a = project("a", held, "import a;\nfn f(x: P) -> i64 { 1 }");
    let from_b = project("b", held, "import b;\nfn f(x: P) -> i64 { 1 }");
    assert_ne!(from_a, from_b, "`P` of `a` and `P` of `b`");
}
