// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The `// mind: …` lines: a warning names each one that has no effect, and `mindc fmt` and
//! `mindc check --fix` never change which ones have an effect.
//!
//! The native compiler decides on such a line in its own code. The first test asks its images: a
//! line has an effect exactly when the image is not the one of the program without the line.
#![cfg(feature = "std-surface")]

use std::path::Path;
use std::process::Command;

mod common;

const BUMP: &str = "// mind: native_alloc = bump";
const RET0: &str = "// mind: native_alloc = ret0";
const FULL: &str = "// mind: native_opt = full";

/// Each of the three lines changes the native image of this program.
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    feature = "cross-module-imports"
))]
const PROGRAM: &str = "fn work(n: i64, a: i64, b: i64) -> i64 {
    let mut i: i64 = 0;
    let mut acc: i64 = 0;
    while i < n {
        let p: i64 = __mind_alloc(1000);
        __mind_store_i64(p, i);
        let t: i64 = a * b;
        acc = acc + __mind_load_i64(p) - i + t;
        let z: i64 = __mind_free(p);
        i = i + 1;
    }
    return acc;
}
fn main() -> i64 {
    return work(3, 2, 1);
}
";

/// The text before the program, the directive in it, and the place and reason of the warning.
type Form = (
    &'static str,
    &'static str,
    Option<(&'static str, &'static str)>,
);
const FORMS: &[Form] = &[
    ("@\n", BUMP, None),
    ("@\n", RET0, None),
    ("@\n", FULL, None),
    ("@\r\n", BUMP, None),
    ("@\r\n", RET0, None),
    ("@\r\n", FULL, None),
    ("// text\n//\n@\n", BUMP, None),
    ("// text\n@\n// text\n", RET0, None),
    ("\n@\n", BUMP, Some(("2:1", "an empty line ends"))),
    ("\n@\n", FULL, Some(("2:1", "an empty line ends"))),
    ("// text\n\n@\n", RET0, Some(("3:1", "an empty line ends"))),
    ("// text\n \n@\n", BUMP, Some(("3:1", "an empty line ends"))),
    (
        "const K: i64 = 1;\n@\n",
        BUMP,
        Some(("2:1", "at the top of the file")),
    ),
    (" @\n", BUMP, Some(("1:2", "first column"))),
    ("\t@\n", FULL, Some(("1:2", "first column"))),
    (
        "const K: i64 = 1; @\n",
        RET0,
        Some(("1:19", "first column")),
    ),
    ("@ \n", BUMP, Some(("1:1", "blanks stand behind it"))),
    ("@\t\n", RET0, Some(("1:1", "blanks stand behind it"))),
    ("@ \r\n", FULL, Some(("1:1", "blanks stand behind it"))),
    ("// text\n@\n", FULL, Some(("2:1", "not the first line"))),
];

fn mindc(args: &[&str], file: &Path) -> (Option<i32>, String) {
    let project = file.ancestors().find(|d| d.join("Mind.toml").is_file());
    let out = Command::new(common::mindc_bin())
        .current_dir(project.or(file.parent()).expect("a folder"))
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

/// An image with no digest of its note, the last 32 bytes. `PROGRAM` is outside of the
/// class of the proven traces, so the digest is the hash of the source text, which a comment changes.
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    feature = "cross-module-imports"
))]
fn code_of(path: &Path) -> Vec<u8> {
    let mut image = std::fs::read(path).expect("image");
    let note = image.split_off(image.len() - 52);
    // The note: 5 bytes of name, 32 of digest, type 2 (hash of the source), `MIND`.
    let head: Vec<u8> = [5u32, 32, 2]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .chain(*b"MIND\0\0\0\0")
        .collect();
    assert_eq!(note[..20], head[..], "the image ends with its note");
    image.extend_from_slice(&note[..20]);
    image
}

/// A directive with one letter more. No compiler knows it.
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    feature = "cross-module-imports"
))]
fn twin(line: &str) -> String {
    format!("{line}x")
}

#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    feature = "cross-module-imports"
))]
#[test]
fn a_line_without_a_warning_is_a_line_that_changes_the_native_image() {
    let dir = common::scratch_dir("directive_images");
    let image = |name: String, source: String| {
        let (file, out) = (dir.join(&name).with_extension("mind"), dir.join(&name));
        std::fs::write(&file, source).expect("write");
        let out_flag = format!("--out={}", out.display());
        let args = ["build", "--backend=native", "--emit=binary", &out_flag];
        let (code, report) = mindc(&args, &file);
        assert_eq!(code, Some(0), "{report}");
        (code_of(&out), report)
    };
    // The image does not depend on a comment, so one twin serves each form with the same code.
    let code = "const K: i64 = 1;";
    let (plain, report) = image("plain.elf".into(), format!("{}\n{PROGRAM}", twin(BUMP)));
    assert!(report.contains("its text is unknown"), "{report}");
    let (with_code, _) = image("code.elf".into(), format!("{code}\n{PROGRAM}"));
    for (n, (head, line, warning)) in FORMS.iter().enumerate() {
        let (with, report) = image(format!("line{n}.elf"), head.replace('@', line) + PROGRAM);
        let without = if head.contains(code) {
            &with_code
        } else {
            &plain
        };
        assert_eq!(with != *without, warning.is_none(), "{head:?} {line}");
        assert_eq!(
            report.contains("has no effect"),
            warning.is_some(),
            "{report}"
        );
        if let Some((place, reason)) = warning {
            assert!(
                report.contains(&format!("line{n}.mind:{place}")),
                "{report}"
            );
            assert!(report.contains(reason), "{report}");
        }
    }
    let (with, report) = image("both.elf".into(), format!("{RET0}\n{BUMP}\n{PROGRAM}"));
    let (without, _) = image("bump.elf".into(), format!("{BUMP}\n{PROGRAM}"));
    assert_eq!(with, without, "the bump line wins");
    assert!(report.contains("both.mind:1:1"), "{report}");
}

/// The image takes the entry file first, so the line of an imported module has no effect.
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    feature = "cross-module-imports"
))]
#[test]
fn the_line_of_an_imported_module_is_named_in_a_native_build() {
    let dir = common::scratch_dir("directive_project");
    let build = |line: &str, name: &str| {
        let manifest = "[package]\nname = \"lines\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n";
        std::fs::create_dir_all(dir.join("src")).expect("folder");
        std::fs::write(dir.join("Mind.toml"), manifest).expect("write");
        let helper = PROGRAM.split("fn main").next().expect("work");
        let helper = format!("{line}\npub {helper}");
        std::fs::write(dir.join("src/helper.mind"), helper).expect("write");
        let entry = "import helper;\n\nfn main() -> i64 {\n    return work(3, 2, 1);\n}\n";
        let main = dir.join("src/main.mind");
        std::fs::write(&main, entry).expect("write");
        let out_flag = format!("--out={}", dir.join(name).display());
        let args = ["build", "--backend=native", "--emit=binary", &out_flag];
        let (code, report) = mindc(&args, &main);
        assert_eq!(code, Some(0), "{report}");
        (code_of(&dir.join(name)), report)
    };
    let (with, report) = build(BUMP, "with.elf");
    let (without, _) = build(&twin(BUMP), "without.elf");
    assert_eq!(with, without);
    assert!(report.contains("helper.mind:1:1"), "{report}");
    assert!(report.contains("in its entry file only"), "{report}");
}

/// The warning names the file, the line and the column on each route, and the exit status stays 0.
#[test]
fn check_and_the_emitter_warn_and_go_on() {
    let dir = common::scratch_dir("directive_check");
    for (n, (head, line, warning)) in FORMS.iter().enumerate() {
        let file = dir.join(format!("form{n}.mind"));
        let text = head.replace('@', line) + "pub fn f() -> i64 { return 1; }\n";
        std::fs::write(&file, text).expect("write");
        for args in [["check", "--no-fmt"].as_slice(), &["--verify-only"]] {
            let (code, report) = mindc(args, &file);
            let place = warning.map(|(place, _)| format!("form{n}.mind:{place}"));
            assert_eq!(code, Some(0), "{args:?} {report}");
            assert_eq!(
                report.contains("has no effect"),
                warning.is_some(),
                "{report}"
            );
            assert!(
                place.is_none_or(|p| report.contains(&p)),
                "{args:?} {report}"
            );
        }
    }
}

/// The layout would move the line to the top, where it would count: an empty line before it keeps
/// it off. A fix of a rule would cut the blanks behind it: it adds no line, so it is refused.
#[test]
fn a_write_never_changes_which_lines_have_an_effect() {
    let dir = common::scratch_dir("directive_layout");
    let fmt: &[&str] = &["fmt"];
    let fix: &[&str] = &["check", "--fix"];
    let rules: &[&str] = &["check", "--fix", "--no-fmt"];
    let code = "pub fn f() -> i64 {   return 1; }  \n";
    let laid = "pub fn f() -> i64 {\n    return 1;\n}\n";
    let cut = "pub fn f() -> i64 {   return 1; }\n";
    let effects = |file: &Path| {
        let report = mindc(&["check", "--no-fmt"], file).1;
        report.matches("has no effect").count()
    };
    let late = "// mind: native_alloc = ret0\n";
    let (after_active, kept_off) = (format!("@\n  {late}"), format!("@\n\n{late}"));
    // The text before the code, the command, the text after it, the new code, the exit status.
    for (n, (head, line, args, want, new_code, status)) in [
        ("\n@\n", BUMP, fmt, "\n@\n", laid, 0),
        ("\n@\n", RET0, fix, "\n@\n", laid, 0),
        ("\n@\n", FULL, rules, "\n@\n", cut, 0),
        ("  @\n", FULL, fmt, "\n@\n", laid, 0),
        ("  @\n", BUMP, fix, "\n@\n", laid, 0),
        ("  @\n", RET0, rules, "  @\n", cut, 0),
        ("@  \n", RET0, fmt, "@  \n", laid, 0),
        ("@  \n", FULL, fix, "@  \n", laid, 1),
        ("@  \n", BUMP, rules, "@  \n", code, 1),
        ("// a\n  @\n", BUMP, fmt, "// a\n\n@\n", laid, 0),
        ("// a\n  @\n", FULL, fmt, "// a\n@\n", laid, 0),
        (&after_active, BUMP, fmt, &kept_off, laid, 0),
        ("@\n\n", BUMP, fmt, "@\n\n", laid, 0),
        ("// a  \n@\n\n", RET0, fix, "// a\n@\n\n", laid, 0),
    ]
    .into_iter()
    .enumerate()
    {
        let file = dir.join(format!("layout{n}.mind"));
        std::fs::write(&file, head.replace('@', line) + code).expect("write");
        let active = effects(&file);
        let (found, report) = mindc(args, &file);
        let after = std::fs::read_to_string(&file).expect("read");
        assert_eq!(
            after,
            want.replace('@', line) + new_code,
            "{head:?} {args:?}"
        );
        assert_eq!(found, Some(status), "{head:?} {args:?}: {report}");
        let refused = report.contains("1:1: a `// mind:` line would be switched on or off");
        assert_eq!(refused, status == 1, "{report}");
        assert_eq!(effects(&file), active, "{head:?} {args:?}: {after:?}");
        assert_eq!(
            mindc(&["fmt", "--check"], &file).0 == Some(0),
            new_code == laid
        );
    }
}

/// A release build is the level full, by a flag or by Mind.toml: the same bytes as with the line in
/// the source. Two trees that meet can lose the switch with no conflict, and no other test sees it.
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    feature = "cross-module-imports"
))]
#[test]
fn a_release_build_has_the_bytes_of_the_full_level() {
    let dir = common::scratch_dir("directive_release");
    let project =
        "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n";
    let released = format!("{project}optimize = \"release\"\n");
    let image = |name: &str, manifest: &str, source: &str, options: &[&str]| {
        let root = dir.join(name);
        std::fs::create_dir_all(&root).expect("a folder");
        std::fs::write(root.join("Mind.toml"), manifest).expect("write");
        let (file, out) = (root.join("main.mind"), root.join("p.elf"));
        std::fs::write(&file, source).expect("write");
        let out_flag = format!("--out={}", out.display());
        let args = [&["build", "--backend=native", &out_flag], options].concat();
        let (code, report) = mindc(&args, &file);
        assert_eq!(code, Some(0), "{name}: {report}");
        std::fs::read(out).expect("the image")
    };
    let off = image("off", project, PROGRAM, &[]);
    let full = image("full", project, &format!("{FULL}\n{PROGRAM}"), &[]);
    assert_ne!(off, full, "the level full changes the loop");
    for (name, manifest, options, wanted) in [
        ("release", project, &["--release"][..], &full),
        ("optimize", project, &["--optimize", "release"], &full),
        ("manifest", &*released, &[], &full),
        ("debug_flag", &*released, &["--optimize", "debug"], &off),
        ("off_flag", &*released, &["--native-opt", "off"], &off),
    ] {
        let found = image(name, manifest, PROGRAM, options);
        assert!(found == *wanted, "{name}: not the image of its level");
    }
}
