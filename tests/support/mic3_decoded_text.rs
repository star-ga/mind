// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The MLIR text made from the decoded bytes of a module equals the text made from the live module.
//! The text is a function of the module, so two modules with equal bytes then have one text: a fact
//! that the back end reads is in the bytes, and the `trace_hash` binds it. `KNOWN` names the modules
//! that break the rule today: the types of parameters and results are not in the bytes. With the
//! types of the source in the decoded module their texts must be equal, so no other fact is missing.
//! A new name is red until it has its row, and a listed module whose texts became equal without the
//! types is red until its line goes.

use super::common::require_mindc;
use super::repo_root;
use libmind::ast::{Node, TypeAnn};
use libmind::ir::compact::v3::parse_mic3;
use libmind::ir::{IRModule, Instr};
use libmind::project::module_table::{ModuleTable, build_module_table};
use libmind::project::single_file_scope::{Discovery, discover_with_source};
use libmind::type_checker::cm_set_project_table;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;

const KNOWN: &str = "tests/fixtures/mic3_decoded_mlir_known.tsv";
/// The exact number of modules with a live text on 2026-12-23, without `RELEASE_ONLY`: a module
/// that stops to build is red. Raise it when a new module builds.
const MIN_COMPARED: usize = 1_619;
/// An unlisted module of the corpus for the planted fault.
const PLANT: &str = "examples/collatz.mind";
/// A listed module for the planted fault.
const LISTED_PLANT: &str = "examples/detmath_kat/main.mind";
/// Two modules whose text needs the other modules of their project.
const PROJECT_PLANT: &str = "tools/diag/diag_cause.mind";
const PROJECT_TYPED: &str = "tests/fixtures/string_eq_module_scope/src/k.mind";

/// The compiler in MIND: a `mindc` with debug assertions needs minutes for its MLIR text, so this
/// one file is compared in a release run only (the self-host job of CI).
const RELEASE_ONLY: &str = "examples/mindc_mind/main.mind";

/// The text of the MLIR back end, or None when it refuses the module.
type Text = Option<String>;
/// The table of the other modules of a project, and the types of their functions.
type Others = (
    ModuleTable,
    BTreeMap<String, (Vec<TypeAnn>, Option<TypeAnn>)>,
);

/// The mic@3 bytes and the live MLIR text of `rel`; None when the compiler writes no module.
fn live(bin: &Path, rel: &str, tmp: &str) -> Option<(Vec<u8>, Text)> {
    let _ = std::fs::remove_file(tmp);
    let out = Command::new(bin)
        .current_dir(repo_root())
        .args([rel, "--emit-mic3", tmp, "--emit-mlir"])
        .output()
        .expect("run mindc");
    let bytes = std::fs::read(tmp).ok()?;
    let text = String::from_utf8(out.stdout).expect("MLIR text");
    Some((bytes, out.status.success().then_some(text)))
}

/// What `rel` can know of the other modules of its project: their sources give it, as their own
/// bytes hold it. `rel` itself is not among them, so a fact of it still has to be in its bytes.
fn other_modules(rel: &str) -> Option<Others> {
    let file = repo_root().join(rel);
    let src = std::fs::read_to_string(&file).expect("source");
    let Ok(Discovery::Project(scope)) = discover_with_source(&file, "cpu", &src) else {
        return None;
    };
    let own = scope.entry();
    let others = scope.sources().iter().filter(|s| s.path() != own);
    let parsed: Vec<_> = others
        .map(|s| (s.module_path().to_string(), s.module()))
        .collect();
    assert!(parsed.len() < scope.sources().len(), "{rel}: not left out");
    let mut types = IRModule::new();
    let mut seen = BTreeSet::new();
    for (_, m) in &parsed {
        add_types(&m.items, &mut types, &mut seen);
    }
    let table = build_module_table(&parsed);
    Some((table, (*types.fn_signatures).clone()))
}

/// The types of the functions that `module` calls and does not define itself.
fn add_callee_types(module: &mut IRModule, others: &Others) {
    let defines = |i: &Instr, n: &str| matches!(i, Instr::FnDef { name, .. } if name == n);
    for (name, types) in &others.1 {
        if !module.instrs.iter().any(|i| defines(i, name)) {
            module.fn_signatures.insert(name.clone(), types.clone());
        }
    }
}

/// The MLIR text of a decoded module, on a stack for the deepest body, as `mindc` prints it.
fn text_of(mut module: IRModule, others: Option<Others>) -> Text {
    if let Some(others) = &others {
        add_callee_types(&mut module, others);
    }
    std::thread::Builder::new()
        .stack_size(1 << 29)
        .spawn(move || {
            cm_set_project_table(others.map(|(table, _)| table));
            libmind::mlir::compile_ir_to_mlir_text(&mut module).ok()
        })
        .expect("spawn")
        .join()
        .expect("the back end returns")
        .map(|t| t + "\n")
}

/// The first line that differs, for the report.
fn first_difference(a: &Text, b: &Text) -> String {
    let (Some(a), Some(b)) = (a, b) else {
        let side = |t: &Text| if t.is_some() { "a text" } else { "a refusal" };
        return format!("live: {}, decoded: {}", side(a), side(b));
    };
    let at = a.lines().zip(b.lines()).find(|(x, y)| x != y);
    at.map_or("one text is longer".into(), |(x, y)| {
        format!("live `{}`, decoded `{}`", x.trim(), y.trim())
    })
}

fn known_rows(text: &str) -> BTreeMap<String, String> {
    let mut rows = BTreeMap::new();
    for l in text.lines().filter(|l| !l.starts_with('#')) {
        let (name, reason) = l.split_once('\t').expect("a row is name, tab, reason");
        assert!(!reason.trim().is_empty(), "{name}: the reason is empty");
        assert!(
            rows.insert(name.into(), reason.into()).is_none(),
            "{name}: two rows"
        );
    }
    rows
}

/// Put the types of the functions of `src` into the module, those of its std imports first.
fn add_source_types(src: &str, module: &mut IRModule) {
    let items = libmind::parser::parse(src).expect("parse").items;
    add_types(&items, module, &mut BTreeSet::new());
}

/// `seen`: the std modules that are in already, because two of them can import each other.
fn add_types(items: &[Node], module: &mut IRModule, seen: &mut BTreeSet<String>) {
    for item in items {
        match item {
            Node::Import { path, .. } if path.len() == 2 && path[0] == "std" => {
                if seen.insert(path[1].clone()) {
                    let file = repo_root().join(format!("std/{}.mind", path[1]));
                    let src = std::fs::read_to_string(file).expect("std");
                    let std = libmind::parser::parse(&src).expect("parse");
                    add_types(&std.items, module, seen);
                }
            }
            Node::Block { stmts, .. } => add_types(stmts, module, seen),
            Node::FnDef(f, _) => {
                let params = f.params.iter().map(|p| p.ty.clone()).collect();
                let types = (params, f.ret_type.clone());
                module.fn_signatures.insert(f.name.clone(), types);
            }
            _ => {}
        }
    }
}

/// The first difference of two texts, and the one that stays with the types of the source.
type Differs = (String, Option<String>);

/// The problems of a run: `differs` holds the modules with two texts.
fn judge(
    differs: &BTreeMap<String, Differs>,
    equal: &BTreeSet<String>,
    known: &BTreeMap<String, String>,
) -> Vec<String> {
    let new = differs.iter().filter(|(n, _)| !known.contains_key(*n));
    let mut bad: Vec<String> = new
        .map(|(n, (d, _))| format!("{n}: a fact of the module is not in its bytes: {d}"))
        .collect();
    bad.extend(differs.iter().filter_map(|(n, (_, typed))| {
        let d = typed.as_ref()?;
        Some(format!(
            "{n}: the types of the source do not close the difference: {d}"
        ))
    }));
    for n in known.keys().filter(|n| !differs.contains_key(*n)) {
        bad.push(if equal.contains(n) {
            format!("{n}: the texts are equal now, remove its line from {KNOWN}")
        } else {
            format!("{n}: a line of {KNOWN} names no compared module")
        });
    }
    bad
}

/// The tracked `.mind` files of the corpus.
fn corpus() -> Vec<String> {
    let out = Command::new("git")
        .current_dir(repo_root())
        .args(["ls-files", "--", "examples", "std", "tests", "tools"])
        .output()
        .expect("git ls-files");
    assert!(out.status.success(), "git ls-files failed");
    let names = String::from_utf8(out.stdout).expect("utf-8 paths");
    let mind = names.lines().filter(|l| l.ends_with(".mind"));
    mind.map(String::from).collect()
}

/// Whether `rel` has a live text, and how the decoded text differs; None for no module. `plant`
/// changes the decoded module.
fn compare(
    bin: &Path,
    rel: &str,
    tmp: &str,
    plant: fn(&mut IRModule),
) -> Option<(bool, Option<Differs>)> {
    let (bytes, live) = live(bin, rel, tmp)?;
    let others = other_modules(rel);
    let difference = |types: Option<&str>| {
        let mut module = parse_mic3(&bytes).expect("the bytes of mindc decode");
        plant(&mut module);
        if let Some(src) = types {
            add_source_types(src, &mut module);
        }
        let decoded = text_of(module, others.clone());
        (decoded != live).then(|| first_difference(&live, &decoded))
    };
    let differs = difference(None).map(|at| {
        let src = std::fs::read_to_string(repo_root().join(rel)).expect("source");
        (at, difference(Some(&src)))
    });
    Some((live.is_some(), differs))
}

#[test]
fn decoded_bytes_give_the_text_of_the_live_module() {
    let bin = require_mindc();
    let mut files = corpus();
    assert!(files.iter().any(|f| f == RELEASE_ONLY), "{RELEASE_ONLY}");
    if cfg!(debug_assertions) {
        println!("decoded text: {RELEASE_ONLY} is compared in a release run only");
        files.retain(|f| f != RELEASE_ONLY);
    }
    let dir = super::common::scratch_dir("mic3_decoded_text");
    let next = std::sync::atomic::AtomicUsize::new(0);
    let work = |w: usize| {
        let tmp = dir.join(format!("{w}.mic3")).to_string_lossy().into_owned();
        let take = || files.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
        std::iter::from_fn(take)
            .map(|rel| (rel.clone(), compare(&bin, rel, &tmp, |_| {})))
            .collect::<Vec<_>>()
    };
    let texts: Vec<_> = std::thread::scope(|sc| {
        let work = &work;
        let workers: Vec<_> = (0..6).map(|w| sc.spawn(move || work(w))).collect();
        let done = workers.into_iter().flat_map(|w| w.join().expect("worker"));
        done.collect()
    });
    let (mut differs, mut equal, mut compared) = (BTreeMap::new(), BTreeSet::new(), 0);
    for (rel, row) in texts {
        match row {
            Some((has_text, Some(at))) => {
                compared += usize::from(has_text);
                differs.insert(rel, at);
            }
            Some((true, None)) => {
                compared += 1;
                equal.insert(rel);
            }
            _ => {}
        }
    }
    println!(
        "decoded text: {compared} modules compared, {} differ",
        differs.len()
    );
    if let Ok(dst) = std::env::var("MIC3_DECODED_TEXT_REPORT") {
        let rows: String = differs
            .iter()
            .map(|(n, (d, _))| format!("{n}\t{d}\n"))
            .collect();
        std::fs::write(dst, rows).expect("write the report");
    }
    assert!(compared >= MIN_COMPARED, "only {compared} modules compared");
    assert!(
        equal.contains(PLANT),
        "{PLANT}: the plant needs equal texts"
    );
    let known = std::fs::read_to_string(repo_root().join(KNOWN)).expect(KNOWN);
    let bad = judge(&differs, &equal, &known_rows(&known));
    assert!(bad.is_empty(), "{} problems: {bad:#?}", bad.len());
}

#[test]
fn a_changed_fact_in_the_decoded_module_is_seen() {
    let bin = require_mindc();
    let dir = super::common::scratch_dir("mic3_decoded_plant");
    let tmp = dir.join("plant.mic3").to_string_lossy().into_owned();
    let run = |rel: &str, plant: fn(&mut IRModule)| {
        let (has_text, differs) = compare(&bin, rel, &tmp, plant).expect("a module");
        assert!(has_text, "{rel}: a live text");
        differs
    };
    let none = |_: &mut IRModule| {};
    let change_type = |m: &mut IRModule| {
        let sig = m.instrs.iter().find_map(|i| match i {
            Instr::FnDef { name, params, .. } if !params.is_empty() => {
                Some((name.clone(), params.len()))
            }
            _ => None,
        });
        let (name, n) = sig.expect("a function with a parameter");
        let types = (vec![TypeAnn::ScalarU32; n], Some(TypeAnn::ScalarI64));
        m.fn_signatures.insert(name, types);
    };
    assert!(run(PLANT, none).is_none(), "the control is equal");
    assert!(run(PLANT, change_type).is_some(), "a type is not seen");

    // The facts of the other modules of a project do not hide a fact of the module itself.
    let modules = |rel| other_modules(rel).expect("a project").1.len();
    assert!(modules(PROJECT_PLANT) > 0 && modules(PROJECT_TYPED) > 0);
    assert!(run(PROJECT_PLANT, none).is_none(), "the control is equal");
    assert!(run(PROJECT_PLANT, change_type).is_some(), "an own type");
    assert!(
        run(PROJECT_TYPED, none).is_none(),
        "its types are in the bytes"
    );
    assert!(
        run(PROJECT_TYPED, change_type).is_some(),
        "a type of its own"
    );

    // A listed module differs, and the types of its source close the difference. When another
    // fact is lost too, they do not.
    let (_, typed) = run(LISTED_PLANT, none).expect("a listed module differs");
    assert_eq!(typed, None, "the types close it");
    let lose_a_body = |m: &mut IRModule| {
        let body = m.instrs.iter_mut().find_map(|i| match i {
            Instr::FnDef { body, .. } if !body.is_empty() => Some(body),
            _ => None,
        });
        body.expect("a function with a body").clear();
    };
    let (_, typed) = run(LISTED_PLANT, lose_a_body).expect("it differs");
    assert!(
        typed.is_some(),
        "a lost body in a listed module is not seen"
    );
}

#[test]
fn the_known_list_only_gets_shorter() {
    let why = |n: &str| (n.to_string(), "why".to_string());
    let equal = BTreeSet::from(["b".to_string()]);
    let differs = |typed: Option<String>| BTreeMap::from([("a".into(), ("at".into(), typed))]);
    let said = |known: &[&str]| {
        let known = known.iter().map(|n| why(n)).collect();
        judge(&differs(None), &equal, &known)
    };
    assert!(said(&["a"]).is_empty());
    assert!(said(&[])[0].contains("not in its bytes"), "a new name");
    assert!(
        said(&["a", "b"])[0].contains("remove its line"),
        "an equal module"
    );
    assert!(
        said(&["a", "c"])[0].contains("no compared module"),
        "a gone module"
    );
    let other = judge(
        &differs(Some("x".into())),
        &equal,
        &BTreeMap::from([why("a")]),
    );
    assert!(
        other[0].contains("do not close"),
        "another lost fact in a listed module"
    );
}
