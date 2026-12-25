//! The label of a program that can show a memory address (docs/determinism.md, "Memory addresses").

use libmind::ir::compact::parse_mic3;
use libmind::ir::origin::outside_names;
use libmind::ir::reach::address::first_shown_address;
use libmind::ir::{ir_declares_deterministic, ir_first_nondeterministic_call};

use super::*;

/// Bodies made by hand, one or more for each sentence of the rule for memory addresses: the name,
/// the number of the first record that can show an address (`-` for none), the body in hex.
#[test]
fn a_body_that_can_show_an_address_names_its_first_record() {
    let (mut shown, mut quiet, mut wrong) = (0, 0, Vec::new());
    for line in include_str!("../fixtures/evidence_address_bodies.tsv").lines() {
        let [name, first, hex] = line.split('\t').collect::<Vec<_>>()[..] else {
            panic!("three columns: {line}");
        };
        let bytes: Vec<u8> = (0..hex.len() / 2)
            .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("hex"))
            .collect();
        let module = parse_mic3(&bytes).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let got = first_shown_address(&module).map(|(number, _)| number);
        let clean = got.is_none() && ir_first_nondeterministic_call(&module).is_none();
        if got != first.parse().ok() || ir_declares_deterministic(&module) != clean {
            wrong.push(format!("{name}: {got:?}, want {first}"));
        }
        *(if got.is_some() {
            &mut shown
        } else {
            &mut quiet
        }) += 1;
    }
    assert!(wrong.is_empty(), "{} wrong: {wrong:#?}", wrong.len());
    assert_eq!((shown, quiet), (93, 63), "the bodies of the fixture");
}

fn call(dst: usize, name: &str, args: &[usize]) -> Instr {
    Instr::Call {
        dst: ValueId(dst),
        name: name.into(),
        args: args.iter().map(|a| ValueId(*a)).collect(),
        resolved_callee: None,
    }
}

fn function(name: &str, params: &[usize], ret: Option<usize>, body: Vec<Instr>) -> Instr {
    Instr::FnDef {
        name: name.into(),
        params: params
            .iter()
            .map(|p| (format!("p{p}"), ValueId(*p)))
            .collect(),
        ret_id: ret.map(ValueId),
        body,
        reap_threshold: None,
        semantic_types: None,
        value_types: Default::default(),
    }
}

fn module(instrs: Vec<Instr>) -> IRModule {
    let mut module = IRModule::new();
    module.instrs = instrs;
    module
}

/// One body for each edge that no program of the fixtures needs: with the edge gone, the body
/// shows nothing (`printI64` and a file name stand for a value from outside).
#[test]
fn each_edge_of_the_address_rule_is_needed_by_a_body() {
    let int = |dst, value| Instr::ConstI64(ValueId(dst), value);
    let add = |dst, lhs, rhs| Instr::BinOp {
        dst: ValueId(dst),
        op: BinOp::Add,
        lhs: ValueId(lhs),
        rhs: ValueId(rhs),
    };
    let back = |value| Instr::Return {
        value: Some(ValueId(value)),
    };
    let outside = || vec![int(0, 5), call(1, "printI64", &[0])];
    let then = |mut head: Vec<Instr>, tail: Vec<Instr>| {
        head.extend(tail);
        vec![function("main", &[], None, head)]
    };
    let relu = Instr::Relu {
        dst: ValueId(2),
        src: ValueId(1),
    };
    let text = Instr::ConstStr {
        dst: ValueId(0),
        value: "abc".into(),
    };
    let put = Instr::ArrayStore {
        dst: ValueId(2),
        base: ValueId(1),
        index: ValueId(0),
        value: ValueId(0),
    };
    let inner = function("g", &[0], None, vec![call(1, "printI64", &[0]), back(1)]);
    let copy = vec![
        text,
        int(1, 32),
        call(2, "__mind_alloc", &[1]),
        call(3, "__mind_vmovdqu_i32x8", &[2, 0]),
        call(4, "__mind_load_i64", &[2]),
        back(4),
    ];
    let inside = vec![
        inner,
        int(1, 8),
        call(2, "__mind_alloc", &[1]),
        call(3, "g", &[2]),
        int(4, 0),
        back(4),
    ];
    let moved = vec![
        int(1, 8),
        call(2, "__mind_alloc", &[1]),
        int(3, 3),
        add(4, 2, 3),
        call(5, "__mind_string_eq", &[4, 4]),
        int(6, 0),
        back(6),
    ];
    let second = vec![function("main", &[0, 1], None, vec![back(1)])];
    for (tag, body) in [
        ("arithmetic", then(outside(), vec![add(3, 1, 0), back(3)])),
        (
            "load of outside",
            then(outside(), vec![call(2, "__mind_load_i64", &[1]), back(2)]),
        ),
        ("result of a record", then(outside(), vec![relu, back(2)])),
        (
            "array store to outside",
            then(outside(), vec![put, back(0)]),
        ),
        (
            "store to outside",
            then(
                outside(),
                vec![call(2, "__mind_store_i64", &[1, 0]), back(0)],
            ),
        ),
        (
            "too few arguments",
            then(vec![call(0, "__mind_load_i64", &[])], vec![back(0)]),
        ),
        (
            "too few to store",
            then(
                vec![int(0, 1), call(1, "__mind_store_i64", &[0])],
                vec![back(1)],
            ),
        ),
        ("copy of a text", then(copy, vec![])),
        ("moved address compared", then(moved, vec![])),
        ("function in a function", then(inside, vec![])),
        ("second parameter of main", second),
        (
            "library",
            vec![function(
                "get",
                &[],
                None,
                vec![int(0, 8), call(1, "__mind_alloc", &[0]), back(1)],
            )],
        ),
    ] {
        assert!(first_shown_address(&module(body)).is_some(), "{tag}");
    }
}

/// The result of a write varies: as the condition of a loop, and as the result of a function
/// that has no record for it.
#[test]
fn the_result_of_a_write_is_read_by_a_loop_and_by_a_result() {
    let write = || call(1, "__mind_write", &[0, 0, 0, 0]);
    let zero = || Instr::ConstI64(ValueId(0), 0);
    let repeat = Instr::While {
        cond_id: ValueId(1),
        cond_instrs: vec![write()],
        body: vec![],
        live_vars: vec![],
        init_ids: vec![],
        exit_ids: vec![],
    };
    for (tag, ret, body, read) in [
        ("loop", None, vec![zero(), repeat], true),
        ("result", Some(1), vec![zero(), write()], true),
        ("unread", None, vec![zero(), write()], false),
    ] {
        let found = ir_first_nondeterministic_call(&module(vec![function("main", &[], ret, body)]));
        assert_eq!(found.is_some(), read, "{tag}: {found:?}");
    }
}

/// A name is ours by its row, not by its first letters, and a conversion has one value.
#[test]
fn only_the_conversions_of_the_compiler_are_ours() {
    for (name, args, ours) in [
        ("__mind_conv_u8", &[0][..], true),
        ("__mind_conv_u8", &[0, 0], false),
        ("__mind_conv_u8", &[], false),
        ("__mind_conv_i128", &[0], false),
        ("__mind_conv_", &[0], false),
        ("printI64", &[0], true),
        ("printI64x", &[0], false),
    ] {
        let body = vec![Instr::ConstI64(ValueId(0), 1), call(1, name, args)];
        let names = outside_names(&module(vec![function("main", &[], None, body)]));
        assert_eq!(names.is_empty(), ours, "{name} with {} values", args.len());
    }
}

/// The label of the producer: the file does not prove it when a called function is not in it.
fn label(json: &serde_json::Value) -> &serde_json::Value {
    json.get("determinism_stated")
        .unwrap_or(&json["determinism"])
}

/// No flag is given: an address changes the label and never refuses the build. The word `place`
/// marks a program that shows no address and touches raw memory at a place that is not decided.
#[test]
fn programs_carry_the_label_of_the_address_rule() {
    let root = common::scratch_dir("verify_address_programs");
    let texts = [
        include_str!("../fixtures/evidence_address_programs.txt"),
        include_str!("../fixtures/evidence_address_programs_more.txt"),
    ];
    let (mut ran, mut wrong) = ([0, 0, 0], Vec::new());
    for program in texts.iter().flat_map(|text| text.split("\n== ").skip(1)) {
        let (head, files) = program.split_once("\n-- ").expect("a program has files");
        let (name, want) = head.split_once(" | ").expect("name | label");
        let files: Vec<(&str, &str)> = files
            .split("\n-- ")
            .map(|file| file.split_once('\n').expect("a file has a name and a text"))
            .collect();
        let dir = root.join(name.split(' ').next().expect("an id"));
        let art = emit_project(&dir, &files, &[]);
        let v = verify_json(&art);
        assert_eq!(v.code, Some(0), "{name}: {}", v.stderr);
        let text = output_text(&mindc(&["verify", path_str(&art)]));
        let kind = match want {
            "deterministic" => 1,
            "place" => 2,
            _ => 0,
        };
        let word = ["nondeterministic", "deterministic", "nondeterministic"][kind];
        let reason = match kind {
            2 => common::only_a_place_is_open(false, &text),
            _ => !text.contains(common::OPEN_PLACE),
        };
        if label(&v.json) != word || !reason {
            wrong.push(format!("{name}: want {want}\n{text}"));
        }
        ran[kind] += 1;
    }
    assert!(wrong.is_empty(), "{} wrong: {wrong:#?}", wrong.len());
    assert_eq!(ran, [60, 17, 11], "the programs of the fixture");
}

/// A label `deterministic` over a body that can show an address is refused with the reason
/// `address`. A body that also reads the clock keeps the text for a changed label.
#[test]
fn a_deterministic_label_over_a_shown_address_is_not_proven() {
    let dir = common::scratch_dir("verify_address_label");
    let shown = "fn main() -> i64 {\n    let p: i64 = __mind_alloc(16);\n    print(p);\n    0\n}\n";
    let clock = shown.replace("print(p)", "print(p + time.now_ns())");
    let clock = format!("import std.time;\n\n{clock}");
    let allow = ["--allow-nondeterministic"];
    for (tag, program, extra, reason, refusal) in [
        (
            "address",
            shown,
            &[][..],
            "it can show a memory address, in function `main`",
            "is not proven: the body can show a memory address (reason: address), in function `main`",
        ),
        ("clock", &clock, &allow[..], "wall-clock", "TAMPERED"),
    ] {
        let art = emit(&dir, tag, program, "--emit-evidence", "ev", extra);
        let out = mindc(&["verify", path_str(&art)]);
        assert_eq!(out.status.code(), Some(0), "{}", output_text(&out));
        assert!(output_text(&out).contains(reason), "{}", output_text(&out));
        let strict = mindc(&["verify", "--require-deterministic", path_str(&art)]);
        assert_eq!(strict.status.code(), Some(1), "{}", output_text(&strict));

        let bytes = std::fs::read(&art).expect("read artifact");
        let old = dir.join(format!("{tag}_old.ev"));
        std::fs::write(
            &old,
            replace_string(&bytes, "nondeterministic", "deterministic"),
        )
        .expect("write artifact");
        for flags in [&[][..], &["--require-deterministic"][..]] {
            let out = mindc(&[&["verify", path_str(&old)], flags].concat());
            let text = output_text(&out);
            assert_eq!(out.status.code(), Some(1), "{text}");
            assert!(text.contains(refusal), "{text}");
            assert_eq!(text.contains("TAMPERED"), tag == "clock", "{text}");
        }
        assert_eq!(verify_json(&old).json["determinism"], "nondeterministic");
    }
}

/// A project function that makes an address and shows it, with nothing given or returned: the
/// entry holds only its name. The label follows the module; the body gains no witness call for an
/// address and keeps the one for a clock.
#[test]
fn an_address_in_a_project_changes_only_the_label() {
    let root = common::scratch_dir("verify_address_project");
    let main = "import w;\n\nfn main() -> i64 {\n    let a: i64 = w.f();\n    return 0;\n}\n";
    let given = main.replace("w.f()", "w.print_bytes(__mind_alloc(8), 1)");
    let entry = main.replace("return 0", "return __mind_alloc(8)");
    let shows =
        "pub fn f() -> i64 {\n    let p: i64 = __mind_alloc(16);\n    print(p);\n    0\n}\n";
    let number = shows.replace("print(p)", "print(7)");
    let clock = "pub fn f() -> i64 {\n    __mind_now_ns()\n}\n";
    let named = "pub fn print_bytes(a: i64, n: i64) -> i64 {\n    print(a);\n    0\n}\n";
    let allow = ["--allow-nondeterministic"];
    for (tag, main, w, extra, want, witness) in [
        ("shown", main, shows, &[][..], "nondeterministic", false),
        ("number", main, &number, &[][..], "deterministic", false),
        ("named", &given, named, &[][..], "nondeterministic", false),
        ("clock", &entry, clock, &allow[..], "nondeterministic", true),
    ] {
        let files = [("main.mind", main), ("w.mind", w)];
        let art = emit_project(&root.join(tag), &files, extra);
        let v = verify_json(&art);
        assert_eq!(v.code, Some(0), "{tag}: {}", v.stderr);
        assert_eq!(label(&v.json), want, "{tag}: {}", v.json);
        let has = decoded(&art).0.contains("__mind_now_ns");
        assert_eq!(has, witness, "{tag}: the witness call");
    }
}

/// Each intrinsic that keeps the label has a row in the role table, and each row has a callee
/// that the compiler or its runtime supplies.
#[test]
fn the_role_table_covers_the_deterministic_intrinsics() {
    let table = include_str!("../../src/ir/evidence/address_roles.txt");
    let mut rows = BTreeSet::new();
    for line in table.lines().filter(|line| !line.starts_with('#')) {
        for name in line.split(' ').skip(1) {
            assert!(rows.insert(name), "two rows for {name}");
        }
    }
    let module = |name: &str| {
        let mut m = IRModule::new();
        m.instrs = vec![Instr::Call {
            dst: ValueId(0),
            name: name.to_string(),
            args: Vec::new(),
            resolved_callee: None,
        }];
        m
    };
    let known = |name: &str| !calls_outside_body(&module(name));
    let quoted = include_str!("../../src/intrinsics.rs").split('"');
    let names: BTreeSet<&str> = quoted
        .filter(|s| s.starts_with("__mind_") && known(s))
        .collect();
    assert!(names.len() > 100, "the registry was read: {}", names.len());
    // A project supplies the code of these, so a call of one is code outside of the module.
    let outside =
        ["blas_", "lut_", "rt_file_size", "rt_read_file"].map(|n| format!("__mind_nerve_{n}"));
    for name in names {
        let free = ir_first_nondeterministic_call(&module(name)).is_none()
            && !outside.iter().any(|n| name.starts_with(n));
        assert!(!free || rows.contains(name), "no role for {name}");
    }
    let print = ["printI64", "printNewline", "print_bytes"];
    // The compiler makes the conversions from `as`; a program cannot name them.
    let made = |n: &str| print.contains(&n) || n.starts_with("__mind_conv_");
    rows.retain(|n| !known(n) && !made(n));
    assert!(rows.is_empty(), "nobody supplies {rows:?}");
}
