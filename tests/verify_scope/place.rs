//! The label of a program that reads or writes raw memory (docs/determinism.md, "Raw memory").

use libmind::ir::compact::{emit_mic3, parse_mic3, parse_mic3_envelope};
use libmind::ir::origin::{LINKED, bare_origins, read_origins};
use libmind::ir::reach::place::first_open_place;
use libmind::ir::{IRModule, Instr, ValueId};
use libmind::pipeline::{CompileOptions, compile_source_with_name};
use libmind::project::single_file_scope::world_reach::follow;

use super::*;

/// Bodies made for each sentence of the rule for raw memory: the name, the number of the first
/// record whose place is not decided (`-` for none), the body in hex.
#[test]
fn a_body_names_its_first_place_that_is_not_decided() {
    let (mut open, mut decided, mut wrong) = (0, 0, Vec::new());
    for line in include_str!("../fixtures/evidence_place_bodies.tsv").lines() {
        let [name, first, hex] = line.split('\t').collect::<Vec<_>>()[..] else {
            panic!("three columns: {line}");
        };
        let bytes: Vec<u8> = (0..hex.len() / 2)
            .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("hex"))
            .collect();
        let module = parse_mic3(&bytes).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let got = first_open_place(&module);
        if got != first.parse().ok() {
            wrong.push(format!("{name}: {got:?}, want {first}"));
        }
        *(if first == "-" {
            &mut decided
        } else {
            &mut open
        }) += 1;
    }
    assert!(wrong.is_empty(), "{} wrong: {wrong:#?}", wrong.len());
    assert_eq!((open, decided), (103, 30), "the bodies of the fixture");
}

const PLACE: &str = common::OPEN_PLACE;

/// The body of `program`, completed with the std functions that it calls.
fn completed(program: &str) -> IRModule {
    let options = CompileOptions::default();
    let products = compile_source_with_name(program, Some("main"), &options);
    let entry = products.unwrap_or_else(|e| panic!("{program}: {e:?}")).ir;
    follow(&entry, None, None, true, &Default::default()).module
}

/// The body of `std.string/string_len` in `module`.
fn length_body(module: &mut IRModule) -> &mut Vec<Instr> {
    let body = module.instrs.iter_mut().find_map(|instr| match instr {
        Instr::FnDef { name, body, .. } if name == "std.string/string_len" => Some(body),
        _ => None,
    });
    body.expect("string_len was followed")
}

/// A function of std that only reads one word of its record is judged at each call as that
/// read. Its name alone gives nothing: a body of another form is judged like any body.
#[test]
fn a_field_read_of_std_is_judged_at_its_call() {
    let text = "fn main() -> i64 { return string_len(\"hello\"); }\n";
    let mut other_offset = completed(text);
    for record in length_body(&mut other_offset) {
        if let Instr::ConstI64(_, offset) = record {
            *offset = 24;
        }
    }
    let mut more = completed(text);
    let body = length_body(&mut more);
    body.insert(0, Instr::ConstI64(ValueId(900), 1));
    let free = Instr::Call {
        dst: ValueId(901),
        name: "__mind_free".into(),
        args: vec![ValueId(900)],
        resolved_callee: None,
    };
    body.insert(1, free);
    let cases = [
        ("len of a text", completed(text), true),
        (
            "len of two texts",
            completed(
                "fn main() -> i64 { let a = \"x\"; return string_len(a) + string_len(\"yz\"); }\n",
            ),
            true,
        ),
        (
            "len of a record that comes from outside",
            completed("pub fn f(s: String) -> i64 { return string_len(s); }\n"),
            false,
        ),
        (
            "len of a result",
            completed(
                "fn f() -> String { return \"a\"; }\nfn main() -> i64 { return string_len(f()); }\n",
            ),
            false,
        ),
        ("a read behind the record", other_offset, false),
        ("a body with one record more", more, false),
    ];
    let mut wrong = Vec::new();
    for (tag, module, decided) in cases {
        let bytes = emit_mic3(&module);
        let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        let first = first_open_place(&module);
        println!("VECTOR\t{tag}\t{first:?}\t{hex}");
        if first.is_none() != decided {
            wrong.push(format!("{tag}: {first:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Hand-made bodies that `mindc` does not emit: a place that is not decided stays so.
const HAND_MADE: &[(&str, &str)] = &[
    (
        "then and else define one id",
        "4d4943330206046d61696e0b5f5f6d696e645f617267630c5f5f6d696e645f616c6c6f630f5f5f6d696e645f6c6f61645f693634087072696e744936340c7072696e744e65776c696e65000001150000000008160601000100101c0600020101804001070007021601020100010800080a00001602030101160d040102160e05000113001701130000004d071a65766964656e63655f636861696e2e64657465726d696e69736d000d64657465726d696e69737469631665766964656e63655f636861696e2e6f726967696e7300257072696e744936342072756e74696d652c7072696e744e65776c696e652072756e74696d651565766964656e63655f636861696e2e736368656d6101021865766964656e63655f636861696e2e73756273747261746500036370751865766964656e63655f636861696e2e746f6f6c636861696e0006302e31302e361965766964656e63655f636861696e2e74726163655f6861736802201b46b1d5ab8b59ae997b3ade9343c9c28ae0bc270ad687894027a7de22c4b4411e65766964656e63655f636861696e2e74726163655f686173685f6b696e64000a6d6963332d6279746573",
    ),
    (
        "a field read with an early return",
        "4d4943330506157374642e737472696e672f737472696e675f6c656e01730f5f5f6d696e645f6c6f61645f693634046d61696e0568656c6c6f0b7072696e745f627974657300000215000101000000061800010001011004020000011603020102170101170103001503000000062d01041602000101160302010116040502030201090017010900000000004d071a65766964656e63655f636861696e2e64657465726d696e69736d000d64657465726d696e69737469631665766964656e63655f636861696e2e6f726967696e7300137072696e745f62797465732072756e74696d651565766964656e63655f636861696e2e736368656d6101021865766964656e63655f636861696e2e73756273747261746500036370751865766964656e63655f636861696e2e746f6f6c636861696e0006302e31302e361965766964656e63655f636861696e2e74726163655f686173680220c82747acceedee7a395fef03437433bc1e285c95e5bc5c55315d61acaa266db41e65766964656e63655f636861696e2e74726163655f686173685f6b696e64000a6d6963332d6279746573",
    ),
    (
        "an element access at a number",
        "4d4943330203046d61696e087072696e744936340c7072696e744e65776c696e65000001150000000007010180400100001a0201001603010102160402000109001701090000004d071a65766964656e63655f636861696e2e64657465726d696e69736d000d64657465726d696e69737469631665766964656e63655f636861696e2e6f726967696e7300257072696e744936342072756e74696d652c7072696e744e65776c696e652072756e74696d651565766964656e63655f636861696e2e736368656d6101021865766964656e63655f636861696e2e73756273747261746500036370751865766964656e63655f636861696e2e746f6f6c636861696e0006302e31302e361965766964656e63655f636861696e2e74726163655f686173680220a2cca19bde545f56b8c55523fbeeee2dc03ed6c43395691397eab529409985f11e65766964656e63655f636861696e2e74726163655f686173685f6b696e64000a6d6963332d6279746573",
    ),
];

#[test]
fn a_hand_made_body_does_not_borrow_a_decided_place() {
    for (tag, hex) in HAND_MADE {
        let bytes: Vec<u8> = (0..hex.len() / 2)
            .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("hex"))
            .collect();
        let module = parse_mic3_envelope(&bytes).unwrap_or_else(|e| panic!("{tag}: {e:?}"));
        let first = first_open_place(&module);
        let body: String = emit_mic3(&module)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        println!("VECTOR\t{tag}\t{first:?}\t{body}");
        assert!(first.is_some(), "{tag}");
    }
}

/// A body with the name of a field read of std, nested in another function, is judged by
/// itself: the name alone does not make its parameter a text.
#[test]
fn a_nested_body_with_the_name_of_a_field_read_is_judged_by_itself() {
    let mut module = completed("fn main() -> i64 { return string_len(\"hello\"); }\n");
    let mut nested = module
        .instrs
        .iter()
        .find(|i| matches!(i, Instr::FnDef { name, .. } if name == "std.string/string_len"))
        .expect("string_len was followed")
        .clone();
    if let Instr::FnDef { body, .. } = &mut nested {
        body.insert(0, Instr::ConstI64(ValueId(900), 1));
    }
    let mut outer = nested.clone();
    if let Instr::FnDef { name, body, .. } = &mut outer {
        *name = "g".into();
        *body = vec![nested];
    }
    module.instrs.push(outer);
    let first = first_open_place(&module);
    let body: String = emit_mic3(&module)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    println!("VECTOR\tnested field read\t{first:?}\t{body}");
    assert!(first.is_some());
}

/// A library that the body binds is code outside of the file, with the origins or without.
#[test]
fn a_bound_library_needs_its_entry() {
    let program = "extern \"C\" bind(\"libz.so.1\") {\n    fn zlibVersion() -> i64;\n}\n\
                   fn main() -> i64 { return 3; }\n";
    let module = completed(program);
    let origins = bare_origins(&module);
    assert_eq!(origins.get(LINKED).map(String::as_str), Some("linked:1"));
    let without = read_origins("zlibVersion unknown", &module);
    assert!(without.is_err(), "{without:?}");
}

/// Whether each place of the program is decided, and the program.
const PROGRAMS: &[(&str, bool, &str)] = &[
    (
        "print",
        true,
        "fn main() -> i64 { print(\"abc\"); print(7); 0 }\n",
    ),
    (
        "struct",
        true,
        "struct P { a: u8, b: i64, c: i32, }\nfn main() -> i64 { let p = P { a: 3, b: 4, c: 5 }; print(p.a); print(p.b); print(p.c); 0 }\n",
    ),
    (
        "enum",
        true,
        "enum E { A(i64), B, }\nfn main() -> i64 { let e = E::A(5); return match e { E::A(v) => v, E::B => 0, }; }\n",
    ),
    (
        "product",
        true,
        "fn main() -> i64 { let p: i64 = __mind_alloc(4 * 8); let s: i64 = __mind_store_i64(p + 3 * 8, 9); return __mind_load_i64(p + 24); }\n",
    ),
    (
        "behind",
        false,
        "fn main() -> i64 { let p: i64 = __mind_alloc(32); return __mind_load_i64(p + 32); }\n",
    ),
    (
        "free",
        false,
        "fn main() -> i64 { let p: i64 = __mind_alloc(32); __mind_free(p); print(1); 0 }\n",
    ),
    (
        "branch",
        false,
        "fn f(c: i64) -> i64 { let p: i64 = __mind_alloc(16); let q: i64 = __mind_alloc(32); let r: i64 = if c > 3 { p } else { q }; return __mind_load_i64(r + 8); }\nfn main() -> i64 { return f(2); }\n",
    ),
    (
        "text_length",
        true,
        "fn main() -> i64 { return string_len(\"hello\"); }\n",
    ),
    (
        "text_length_import",
        true,
        "import std.string;\nfn main() -> i64 { return string_len(\"hello\"); }\n",
    ),
    (
        "text_length_let",
        true,
        "fn main() -> i64 { let s = \"hello\"; return string_len(s); }\n",
    ),
    (
        "text_length_method",
        true,
        "fn main() -> i64 { let s = \"hello\"; return s.len(); }\n",
    ),
    (
        "array",
        true,
        "fn main() -> i64 { let a = [1, 2, 3]; return a[1]; }\n",
    ),
    (
        "call",
        true,
        "fn d(x: i64) -> i64 { return x * 2; }\nfn main() -> i64 { return d(21); }\n",
    ),
    (
        "text_length_of_outside",
        false,
        "pub fn f(s: String) -> i64 { return string_len(s); }\n",
    ),
    (
        "parameter",
        false,
        "struct P { x: i64, y: i64, }\nfn area(p: P) -> i64 { return p.x * p.y; }\nfn main() -> i64 { let p = P { x: 3, y: 4 }; return area(p); }\n",
    ),
];

/// The producer writes the weaker label, and `verify` proves the word `deterministic` for no
/// other label either. The program and its status without a flag stay as they are.
#[test]
fn only_a_program_whose_places_are_decided_is_deterministic() {
    let dir = common::scratch_dir("verify_place_label");
    let require = |art: &Path| {
        let out = mindc(&["verify", "--require-deterministic", path_str(art)]);
        (out.status.code(), output_text(&out))
    };
    for (tag, decided, program) in PROGRAMS {
        let art = emit(&dir, tag, program, "--emit-evidence", "ev", &[]);
        let v = verify_json(&art);
        assert_eq!(v.code, Some(0), "{tag}: {}", v.stderr);
        let (status, refusal) = require(&art);
        if *decided {
            assert_eq!(v.json["determinism"], "deterministic", "{tag}");
            assert_eq!(status, Some(0), "{tag}: {refusal}");
            continue;
        }
        assert_eq!(v.json["determinism"], "nondeterministic", "{tag}");
        assert_eq!(status, Some(1), "{tag}: {refusal}");
        let text = output_text(&mindc(&["verify", path_str(&art)]));
        let note = format!("nondeterministic (labelled so because it {PLACE})");
        assert!(text.contains(&note), "{tag}: {text}");

        let bytes = std::fs::read(&art).expect("read artifact");
        let stated = dir.join(format!("{tag}_stated.ev"));
        let bytes = replace_string(&bytes, "nondeterministic", "deterministic");
        std::fs::write(&stated, bytes).expect("write artifact");
        let v = verify_json(&stated);
        assert_eq!(v.code, Some(0), "{tag}: {}", v.stderr);
        assert_eq!(v.json["determinism"], "not_proven", "{tag}: {}", v.json);
        assert_eq!(v.json["determinism_stated"], "deterministic", "{tag}");
        assert!(v.json.get("outside").is_none(), "{tag}: {}", v.json);
        let text = output_text(&mindc(&["verify", path_str(&stated)]));
        let word =
            format!("determinism:      not proven, {PLACE}; the producer states: deterministic\n");
        assert!(text.contains(&word), "{tag}: {text}");
        assert!(!text.contains("hashed body: determinism"), "{tag}: {text}");
        let (status, refusal) = require(&stated);
        assert_eq!(status, Some(1), "{tag}: {refusal}");
        let want = format!("determinism is not proven: the body, or code that it calls, {PLACE}");
        assert!(refusal.contains(&want), "{tag}: {refusal}");
    }
}

/// `__mind_string_record` gives a new record with the fields of a text record. Its handle and
/// the word at 0 are an address, the length is not, and no place behind it is decided.
#[test]
fn the_copy_of_a_text_record_has_the_role_of_its_fields() {
    for (offset, shows) in [(None, true), (Some(0), true), (Some(8), false)] {
        let call = |dst, name: &str, arg| Instr::Call {
            dst: ValueId(dst),
            name: name.into(),
            args: vec![ValueId(arg)],
            resolved_callee: None,
        };
        let (dst, value) = (ValueId(0), "a".to_string());
        let mut body = vec![
            Instr::ConstStr { dst, value },
            call(1, "__mind_string_record", 0),
        ];
        if let Some(offset) = offset {
            let (dst, lhs, rhs) = (ValueId(3), ValueId(1), ValueId(2));
            let op = libmind::ir::BinOp::Add;
            body.push(Instr::ConstI64(rhs, offset));
            body.push(Instr::BinOp { dst, op, lhs, rhs });
            body.push(call(4, "__mind_load_i64", 3));
        }
        let mut module = IRModule::new();
        module.instrs = vec![Instr::FnDef {
            name: "main".into(),
            params: Vec::new(),
            ret_id: Some(ValueId(offset.map_or(1, |_| 4))),
            body,
            reap_threshold: None,
            semantic_types: None,
            value_types: Default::default(),
        }];
        let shown = libmind::ir::reach::address::first_shown_address(&module);
        assert_eq!(shown.is_some(), shows, "{offset:?}");
        assert!(bare_origins(&module).is_empty(), "the runtime supplies it");
        assert!(first_open_place(&module).is_some(), "{offset:?}");
    }
}
