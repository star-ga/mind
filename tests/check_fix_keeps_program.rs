// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mindc check --fix` keeps the program: a fix of a lint rule changes layout only.
//!
//! The fault: `check --fix --no-fmt` deleted the blanks at a line end inside a string that
//! spans lines. `let s = "ab   <newline>cd"; return s.len;` gave 8 before and 5 after, exit 0.

use std::path::Path;
use std::process::Command;

use libmind::lint::rule::{LintCtx, RuleRegistry};
use libmind::lint::rules::register_defaults;
use libmind::lint::{Diagnostic, SourceSpan};
use libmind::project::{MindcraftConfig, RuleSeverity};

mod common;

fn mindc(args: &[&str], file: &Path) -> (Option<i32>, String) {
    let out = Command::new(common::mindc_bin())
        .args(args)
        .arg(file)
        .output()
        .expect("run mindc");
    let text = [out.stdout, out.stderr].concat();
    (
        out.status.code(),
        String::from_utf8_lossy(&text).into_owned(),
    )
}

/// Lines 3, 4 and 5 end inside the string, and lines 1 and 6 do not.
const SOURCE: &str = "// note  \nfn score() -> i64 {\n    let s = \"ab   \ncd\t\n \n\";\t \n    return s.len;\n}\n\n#[test]\nfn parity() {\n    let got: i64 = score();\n    assert got == 12, \"score\";\n}\n";

#[test]
fn blanks_at_a_line_end_in_a_string_are_data() {
    let file = common::scratch_dir("check_fix_blanks").join("blanks.mind");
    std::fs::write(&file, SOURCE).expect("write");
    assert_eq!(mindc(&["test"], &file).0, Some(0), "the program before");
    let (_, report) = mindc(&["check", "--no-fmt"], &file);
    let found = |line: usize| report.contains(&format!("blanks.mind:{line}:"));
    let want = [true, false, false, false, false, true];
    assert_eq!([1, 2, 3, 4, 5, 6].map(found), want, "{report}");

    let (code, report) = mindc(&["check", "--fix", "--no-fmt"], &file);
    assert_eq!(code, Some(0), "{report}");
    let after = std::fs::read_to_string(&file).expect("read");
    assert_eq!(after, SOURCE.replace("note  ", "note").replace(";\t ", ";"));
    assert_eq!(
        mindc(&["test"], &file).0,
        Some(0),
        "the program after:\n{after}"
    );
}

/// A quote in a comment of an `invariant` block opens no string: the blanks go, and the file is
/// not refused. The low-level-only profile has no `invariant` block.
#[cfg(feature = "std-surface")]
#[test]
fn a_quote_in_an_invariant_comment_opens_no_string() {
    let file = common::scratch_dir("check_fix_invariant").join("invariant.mind");
    let source = "invariant i {\n  /* say \"no  \n     then */  \n  why: \"a  \nb\"  \n}\n";
    std::fs::write(&file, source).expect("write");
    let (code, report) = mindc(&["check", "--fix", "--no-fmt"], &file);
    assert_eq!(code, Some(0), "{report}");
    let want = "invariant i {\n  /* say \"no\n     then */\n  why: \"a  \nb\"\n}\n";
    assert_eq!(std::fs::read_to_string(&file).expect("read"), want);
}

/// `check --fix` and `fmt` write through one function: what stands beside the source at any name
/// stays as it is, and a source that is a link stays a link.
#[cfg(unix)]
#[test]
fn a_write_touches_the_source_and_nothing_beside_it() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let before = "fn f() {\n}  \n";
    for (n, command) in [
        ["check", "--fix", "--no-fmt"].as_slice(),
        &["check", "--fix"],
        &["fmt"],
    ]
    .into_iter()
    .enumerate()
    {
        let dir = common::scratch_dir(&format!("safe_write_{n}"));
        let [real, link, victim] = ["real.txt", "link.mind", "victim"].map(|f| dir.join(f));
        std::fs::write(&victim, "of the user").expect("write");
        std::fs::write(&real, before).expect("write");
        std::fs::set_permissions(&real, PermissionsExt::from_mode(0o640)).expect("mode");
        symlink(&real, &link).expect("link");
        for stem in ["link", "real"] {
            symlink(&victim, dir.join(format!("{stem}.fix.tmp"))).expect("link");
            symlink(&victim, dir.join(format!("{stem}.mind.fix.tmp"))).expect("link");
            std::fs::create_dir(dir.join(format!("{stem}.tmp"))).expect("folder");
            std::fs::create_dir(dir.join(format!("{stem}.mind.tmp"))).expect("folder");
        }
        let count = || std::fs::read_dir(&dir).expect("list").count();
        let entries = count();

        let (code, report) = mindc(command, &link);
        assert_eq!(code, Some(0), "{command:?}: {report}");
        let read = |file: &Path| std::fs::read_to_string(file).expect("read");
        assert_eq!(read(&real), "fn f() {\n}\n", "{command:?}");
        assert_eq!(read(&victim), "of the user", "{command:?}");
        assert!(link.is_symlink(), "{command:?} replaced the link");
        let mode = std::fs::metadata(&real).expect("stat").permissions().mode();
        assert_eq!(mode & 0o777, 0o640, "{command:?}");
        assert_eq!(count(), entries, "{command:?} left a file");
    }
}

/// The host rules that write a fix. A new one gets a test here that runs a program before and
/// after its fix.
#[test]
fn trailing_whitespace_is_the_only_rule_with_a_fix() {
    let mut registry = RuleRegistry::new();
    register_defaults(&mut registry);
    let source = "let a = 1  \n";
    let (module, trivia) = libmind::parser::parse_with_trivia(source).expect("parses");
    let config = MindcraftConfig::default();
    let ctx = LintCtx {
        module: &module,
        trivia: &trivia,
        source,
        file: Path::new("a.mind"),
        config: &config,
    };
    let rules = registry.rules().iter();
    let with_fix: Vec<&str> = rules
        .filter(|rule| {
            let finding = Diagnostic {
                rule_id: rule.id().to_string(),
                severity: RuleSeverity::Warn,
                message: String::new(),
                file: ctx.file.to_path_buf(),
                span: SourceSpan { start: 9, end: 11 },
                help: None,
                auto_fix: None,
            };
            rule.auto_fix(&ctx, &finding).is_some()
        })
        .map(|rule| rule.id())
        .collect();
    assert_eq!(with_fix, ["lint::trailing_whitespace"]);
}
