// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A std module outside of the native seed joins the native build of a program that imports it:
//! the values are those of the MLIR build, the names of the program and of std stay apart, what
//! nothing calls is not in the code, and the artifact names each module with its hash.

#![cfg(all(
    feature = "std-surface",
    feature = "cross-module-imports",
    feature = "mlir-build",
    target_os = "linux",
    target_arch = "x86_64"
))]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const MINDC: &str = env!("CARGO_BIN_EXE_mindc");

/// The std folder of this checkout: the pin of the embedded texts does not matter here.
fn std_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("std")
}

struct Built {
    dir: tempfile::TempDir,
    out: Output,
}

impl Built {
    fn stderr(&self) -> String {
        String::from_utf8_lossy(&self.out.stderr).into_owned()
    }

    fn artifact(&self) -> PathBuf {
        self.dir.path().join("program")
    }

    fn image(&self) -> Vec<u8> {
        std::fs::read(self.artifact()).unwrap_or_else(|_| panic!("no artifact: {}", self.stderr()))
    }

    /// The exit status and the output of the program.
    fn run(&self) -> (Option<i32>, String) {
        self.image();
        let ran = Command::new(self.artifact()).output().expect("run");
        (
            ran.status.code(),
            String::from_utf8_lossy(&ran.stdout).into(),
        )
    }

    /// Refused with exit 3, no artifact, and each of `words` in the text.
    fn refused(&self, words: &[&str]) {
        let text = self.stderr();
        assert_eq!(self.out.status.code(), Some(3), "{text}");
        assert!(!self.artifact().exists(), "a refusal wrote an artifact");
        for word in words {
            assert!(text.contains(word), "missing {word:?} in {text}");
        }
    }
}

/// Build `files` (the first one is the entry) with `backend` and the std texts of `std`.
fn build(files: &[(&str, &str)], backend: &str, std: &Path) -> Built {
    let dir = tempfile::tempdir().unwrap();
    for (name, text) in files {
        let path = dir.path().join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    let out = Command::new(MINDC)
        .current_dir(dir.path())
        .args([
            "build",
            files[0].0,
            "--backend",
            backend,
            "--out",
            "program",
        ])
        .env("MINDC_STD_DIR", std)
        .env_remove("MINDC_NATIVE_ELF")
        .env_remove("MIND_STDLIB_PATH")
        .output()
        .expect("spawn mindc");
    Built { dir, out }
}

fn native(text: &str) -> Built {
    build(&[("main.mind", text)], "native", &std_dir())
}

fn mlir(text: &str) -> Built {
    build(&[("main.mind", text)], "mlir", &std_dir())
}

/// The bytes that the image loads as code.
fn code(image: &[u8]) -> &[u8] {
    let word = |at: usize| u64::from_le_bytes(image[at..at + 8].try_into().unwrap()) as usize;
    assert_eq!(
        (word(64) as u32, word(72)),
        (1, 0),
        "the first header loads the code"
    );
    &image[word(24) - 0x40_0000..word(96)]
}

/// What `mindc inspect` prints about the sources.
fn sources(built: &Built) -> Vec<String> {
    let artifact = built.artifact();
    let out = Command::new(MINDC).arg("inspect").arg(artifact).output();
    let text = String::from_utf8(out.expect("inspect").stdout).unwrap();
    let lines = text
        .lines()
        .filter_map(|l| l.strip_prefix("source_sha256:"));
    lines.map(|l| l.trim().to_string()).collect()
}

fn sha256(bytes: &[u8]) -> String {
    use sha2::Digest as _;
    let digest = sha2::Sha256::digest(bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// The bits of each function over arguments from -20 to 20, and at both ends of the range.
const VALUES: &str = "import std.detmath;

fn show(x: f64) -> i64 {
    print(__mind_f64_to_bits(sin(x)));
    print(__mind_f64_to_bits(cos(x)));
    print(__mind_f64_to_bits(exp(x)));
    print(__mind_f64_to_bits(log(x)));
    0
}

fn main() -> i64 {
    let mut i: i64 = 0;
    while i <= 80 {
        let x: f64 = i as f64;
        show(x * 0.5 - 20.0);
        i = i + 1;
    }
    show(1.0e300);
    show(0.0 - 1.0e300);
    show(1.0e-310);
    ((sin(0.5) + cos(0.5)) * 10.3) as i64
}
";

#[test]
fn the_values_of_detmath_are_those_of_the_other_back_end() {
    let ran = native(VALUES).run();
    assert_eq!(ran, mlir(VALUES).run());
    assert_eq!(ran.0, Some(13));
    assert_eq!(ran.1.lines().count(), 84 * 4);
    // sin(0.5) and cos(0.5), correctly rounded.
    for bits in [0x3fde_aee8_744b_05f0_u64, 0x3fec_1528_065b_7d50] {
        assert!(ran.1.contains(&(bits as i64).to_string()), "{bits:x}");
    }
}

/// Private helpers of std.detmath, defined by the program too: each text means its own.
const OWN: &str = "import std.detmath;

fn inf() -> f64 { return 2.0; }
fn absf(x: f64) -> f64 { return 100.0; }
const whole: i64 = 3;

fn main() -> i64 {
    let a: f64 = 0.0 - 0.5;
    let own: f64 = inf() + absf(a);
    print(whole);
    return ((sin(a) + cos(a)) * 100.0 + own) as i64;
}
";

#[test]
fn a_private_name_of_the_module_is_free_for_the_program() {
    let ran = native(OWN).run();
    assert_eq!(ran, (Some(141), "3\n".to_string()));
    assert_eq!(ran, mlir(OWN).run());
}

#[test]
fn a_public_name_that_the_program_imports_and_defines_is_its_own() {
    let own = "fn sin(x: f64) -> f64 { return 2.0; }\n\
               fn main() -> i64 { let a: f64 = 0.5; return sin(a) as i64; }\n";
    assert_eq!(
        native(&format!("import std.detmath;\n{own}")).run().0,
        Some(2)
    );
    assert_eq!(native(own).run().0, Some(2));
    // std.string_edit imports std.string_text: `string_find` is not a name that this program imports.
    let deep = "import std.string_edit;\nfn string_find(a: i64) -> i64 { return a + 1; }\n\
                fn main() -> i64 { return string_find(6); }\n";
    assert_eq!(native(deep).run().0, Some(7));
}

#[test]
fn two_modules_with_one_name_are_refused_with_both() {
    let text = "import std.posix;\nfn main() -> i64 { return 7; }\n";
    let words = ["`std.posix` and `std.", "(scope.std_name_declared_twice)"];
    native(text).refused(&words);
    assert_eq!(mlir(text).run().0, Some(7));
}

const PLAIN: &str = "fn main() -> i64 { return 41 + 1; }\n";

#[test]
fn a_function_that_nothing_calls_costs_no_byte() {
    let (without, with) = (
        native(PLAIN),
        native(&format!("import std.detmath;\n{PLAIN}")),
    );
    assert_eq!((without.run().0, with.run().0), (Some(42), Some(42)));
    assert_eq!(code(&without.image()), code(&with.image()));
    assert!(sources(&without).is_empty());
    assert!(!without.stderr().contains("std modules of this build"));
}

#[test]
fn the_order_of_the_imports_changes_no_code() {
    let manifest =
        "[package]\nname = \"parts\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n";
    let main =
        "import a;\nfn main() -> i64 { let x: f64 = 0.5; return far(x) + (exp(x) as i64); }\n";
    let far = "pub fn far(x: f64) -> i64 { return (sin(x) * 10.0) as i64; }\n";
    let images = [
        [
            "import std.detmath;\nimport std.string_edit;\n",
            "import std.detmath;\n",
        ],
        [
            "import std.string_edit;\nimport std.detmath;\n",
            "import std.detmath;\nimport std.keccak;\n",
        ],
        [
            "import std.keccak;\nimport std.detmath;\n",
            "import std.string_edit;\nimport std.detmath;\n",
        ],
    ]
    .map(|[first, second]| {
        let (main, far) = (format!("{first}{main}"), format!("{second}{far}"));
        let files = [
            ("src/main.mind", &main[..]),
            ("src/a.mind", &far),
            ("Mind.toml", manifest),
        ];
        let built = build(&files, "native", &std_dir());
        assert_eq!(built.run().0, Some(5), "{}", built.stderr());
        (code(&built.image()).to_vec(), sources(&built)[1..].to_vec())
    });
    assert_eq!(images[0].0, images[1].0);
    assert_eq!(images[1], images[2]);
    let names: Vec<&str> = images[1]
        .1
        .iter()
        .filter_map(|l| l.split(' ').next())
        .collect();
    let mut wanted: Vec<String> = detmath().iter().map(|(name, _)| name.clone()).collect();
    wanted.extend(
        ["keccak", "string_edit", "string_text", "string_utf8"].map(|m| format!("std.{m}")),
    );
    assert_eq!(names, wanted);
}

/// std.detmath and the modules that it gives on, one file for each family: name and hash.
fn detmath() -> Vec<(String, String)> {
    let mut parts: Vec<(String, String)> = std::fs::read_dir(std_dir())
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter_map(|path| {
            let name = path.file_stem()?.to_str()?.to_string();
            let text = std::fs::read(&path).ok()?;
            name.starts_with("detmath")
                .then(|| (format!("std.{name}"), sha256(&text)))
        })
        .collect();
    parts.sort();
    parts
}

/// The std folder with `text` as its std.detmath.
fn other_std(text: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    for entry in std::fs::read_dir(std_dir()).unwrap() {
        let path = entry.unwrap().path();
        std::fs::copy(&path, dir.path().join(path.file_name().unwrap())).unwrap();
    }
    std::fs::write(dir.path().join("detmath.mind"), text).unwrap();
    dir
}

#[test]
fn the_artifact_names_the_program_and_each_module_by_its_hash() {
    let program = format!("import std.detmath;\n{PLAIN}");
    let shipped = std::fs::read(std_dir().join("detmath.mind")).unwrap();
    let built = native(&program);
    let mut lines = vec![format!("program {}", sha256(program.as_bytes()))];
    lines.extend(
        detmath()
            .iter()
            .map(|(name, hash)| format!("{name} {hash}")),
    );
    assert_eq!(sources(&built), lines);
    for line in &lines {
        assert!(built.stderr().contains(line), "{}", built.stderr());
    }
    // Another text in the place of the bundled one: both hashes, and the program keeps its own.
    let text = "pub fn sin(x: f64) -> f64 { return 5.0; }\n";
    let other = other_std(text);
    let program =
        "import std.detmath;\nfn main() -> i64 { let x: f64 = 0.5; return sin(x) as i64; }\n";
    let built = build(&[("main.mind", program)], "native", other.path());
    assert_eq!(built.run().0, Some(5), "{}", built.stderr());
    let used = sha256(text.as_bytes());
    let lines = [
        format!("program {}", sha256(program.as_bytes())),
        format!("std.detmath {used} bundled {}", sha256(&shipped)),
    ];
    assert_eq!(sources(&built), lines);
}

#[test]
fn a_refusal_in_a_module_has_the_place_in_that_module() {
    let text =
        "// one\n\npub fn sin(x: f64) -> f64 {\n    let small: f32 = 1.0;\n    return x;\n}\n";
    let program =
        "import std.detmath;\nfn main() -> i64 { let x: f64 = 0.5; return sin(x) as i64; }\n";
    let files = [("main.mind", program)];
    let other = other_std(text);
    build(&files, "native", other.path())
        .refused(&["in std/detmath.mind fn `sin` at line 4, column"]);
    let other = other_std("// one\npub fn sin(x: f64) -> f64 {\n");
    let built = build(&files, "native", other.path());
    assert_eq!(built.out.status.code(), Some(1), "{}", built.stderr());
    assert!(
        built.stderr().contains("std/detmath.mind:"),
        "{}",
        built.stderr()
    );
    assert!(!built.artifact().exists());
}

/// A body whose comparison of two calls has no known types when it is lowered apart: refused by its
/// key, and not a stop of the compiler.
#[test]
fn a_body_that_cannot_be_checked_apart_is_refused_by_name() {
    let text = "import std.string_text;\n\npub fn sin(x: f64) -> f64 {\n    \
                if string_byte_is_ws(32) == string_hex_val(49) {\n        return 1.0;\n    }\n    \
                return x;\n}\n";
    let program =
        "import std.detmath;\nfn main() -> i64 { let x: f64 = 0.5; return sin(x) as i64; }\n";
    let built = build(&[("main.mind", program)], "native", other_std(text).path());
    built.refused(&["(lane.seed.lowering) in std/detmath.mind"]);
}

/// std.dns is std in the tables that ask for it: a program that reads its clock is no deterministic
/// one, and a program with its own function of that name is.
#[test]
fn a_module_of_the_build_keeps_its_class() {
    let main = "fn main() -> i64 { return dns_clock_gettime(1, __mind_alloc(16)); }\n";
    let evidence = |text: &str| {
        let built = build(&[("main.mind", text)], "native", &std_dir());
        assert_eq!(built.run().0, Some(0), "{}", built.stderr());
        let out = Command::new(MINDC)
            .current_dir(built.dir.path())
            .args(["main.mind", "--emit-evidence", "main.mic3"])
            .output();
        let out = out.expect("spawn mindc");
        (
            out.status.success(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    };
    let (taken, text) = evidence(&format!("import std.dns;\n{main}"));
    assert!(!taken && text.contains("dns_clock_gettime"), "{text}");
    let own = "fn dns_clock_gettime(a: i64, b: i64) -> i64 { return a - 1; }\n";
    let (taken, text) = evidence(&format!("{own}{main}"));
    assert!(taken, "{text}");
}

/// A folder with one std text that is not the shipped one: `more` stands behind std.detmath.
fn longer_std(more: &str) -> tempfile::TempDir {
    let shipped = std::fs::read_to_string(std_dir().join("detmath.mind")).unwrap();
    other_std(&format!("{shipped}\n{more}"))
}

/// `body` as `main` beside `import std.detmath`, with both routes reading std from `std`.
fn from_folder(std: &Path, body: &str, backend: &str) -> Built {
    let dir = tempfile::tempdir().unwrap();
    let text = format!("import std.detmath;\nfn main() -> i64 {{\n{body}\n    return 0;\n}}\n");
    std::fs::write(dir.path().join("main.mind"), text).unwrap();
    let out = Command::new(MINDC)
        .current_dir(dir.path())
        .args([
            "build",
            "main.mind",
            "--backend",
            backend,
            "--out",
            "program",
        ])
        .env("MINDC_STD_DIR", std)
        .env("MIND_STDLIB_PATH", std)
        .env_remove("MINDC_NATIVE_ELF")
        .output()
        .expect("spawn mindc");
    Built { dir, out }
}

#[test]
fn a_text_that_is_not_the_shipped_one_has_the_values_of_a_program() {
    let std = longer_std(
        "pub fn taken(n: i64) -> i64 {\n    if __mind_alloc(n) == 0 {\n        return 0;\n    }\n    \
         return 1;\n}\n\npub fn again(p: i64, n: i64) -> i64 {\n    \
         if __mind_realloc(p, n) == 0 {\n        return 0;\n    }\n    return 1;\n}\n\n\
         pub fn opened(p: i64) -> i64 {\n    return __mind_open(p);\n}\n",
    );
    // The program has a dynamic size and an open of its own: two helpers of one name stay apart.
    let body = "    let p: i64 = __mind_alloc(8);\n    __mind_store_i64(p, 113);\n    \
                print(taken(0));\n    print(taken(0 - 5));\n    print(taken(9));\n    \
                print(again(p, 0 - 1));\n    print(opened(p));\n    let n: i64 = taken(0);\n    \
                let m: i64 = __mind_alloc(n);\n    print(m);\n    print(__mind_open(p));";
    let ran = from_folder(std.path(), body, "native").run();
    assert_eq!(ran, (Some(0), "0\n0\n1\n0\n-1\n0\n-1\n".to_string()));
    assert_eq!(ran, from_folder(std.path(), body, "mlir").run());
}

#[test]
fn a_text_that_is_not_the_shipped_one_obeys_the_rules_of_a_program() {
    // A `let` that declares an outer name again, without a type: refused in a program too.
    let std = longer_std(
        "pub fn again(n: i64) -> i64 {\n    let a = 1;\n    if n > 0 {\n        let a = 2;\n        \
         return a + n;\n    }\n    return a;\n}\n",
    );
    let lines = std::fs::read_to_string(std.path().join("detmath.mind")).unwrap();
    let line = lines
        .lines()
        .position(|l| l == "        let a = 2;")
        .unwrap()
        + 1;
    let place = format!("std/detmath.mind:{line}");
    let built = from_folder(std.path(), "    print(again(1));", "native");
    built.refused(&["(native.block_shadow)", &place]);
    // The twin with both types builds.
    let typed = lines.replace("let a = ", "let a: i64 = ");
    let std = other_std(&typed);
    assert_eq!(
        from_folder(std.path(), "    print(again(1));", "native")
            .run()
            .1,
        "3\n"
    );
}

#[test]
fn a_module_of_the_project_wins_over_the_shipped_one() {
    let manifest =
        "[package]\nname = \"own\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n";
    let own = "pub fn sin(x: f64) -> f64 {\n    return 7.0;\n}\n";
    let main =
        "import std.detmath;\nfn main() -> i64 { let x: f64 = 0.5; return sin(x) as i64; }\n";
    let files = [
        ("src/main.mind", main),
        ("src/std/detmath.mind", own),
        ("Mind.toml", manifest),
    ];
    let built = build(&files, "native", &std_dir());
    assert_eq!(built.run().0, Some(7), "{}", built.stderr());
    assert_eq!(build(&files, "mlir", &std_dir()).run().0, Some(7));
    let shipped = std::fs::read(std_dir().join("detmath.mind")).unwrap();
    let line = format!(
        "std.detmath {} bundled {}",
        sha256(own.as_bytes()),
        sha256(&shipped)
    );
    assert_eq!(sources(&built)[1..], [line]);
    // A module of the seed is no other case.
    let own = "pub fn sha256(a: i64, n: i64, out: i64) -> i64 {\n    return a + n + out;\n}\n";
    let main = "import std.sha256;\nfn main() -> i64 { return sha256(1, 2, 3); }\n";
    let files = [
        ("src/main.mind", main),
        ("src/std/sha256.mind", own),
        ("Mind.toml", manifest),
    ];
    let built = build(&files, "native", &std_dir());
    assert_eq!(built.run().0, Some(6), "{}", built.stderr());
    assert_eq!(build(&files, "mlir", &std_dir()).run().0, Some(6));
}
