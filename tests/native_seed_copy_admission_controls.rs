//! Historical native admission of user copies of private std seed helpers.
//!
//! The frozen compiler receives `std_blob ++ user` and keeps the LAST
//! definition of each bare name, so a user function named like a seed helper
//! replaces that helper for every caller, std callers included. The historical
//! bridge therefore refused every such collision. A collision is an ambiguity
//! only when the two definitions differ: a user copy whose text equals the
//! seed's single private definition (comments and trailing spaces aside)
//! denotes the same function whichever copy the compiler keeps.
//!
//! A compiler with the mark `nbowns01` keeps the names of the two texts apart, so
//! on the lane a divergent and a public copy build and run too, and only an open
//! copy (it calls a helper that the program does not define) is refused. The unmarked compiler of the historical path is refused by
//! its mark before any profile judges the program. On Linux x86-64 the positive
//! case executes the real native image.
#![cfg(all(feature = "cross-module-imports", feature = "std-surface"))]

mod native_bridge_support;
use native_bridge_support::{Project, assert_native_result};

/// `sha_mask32`, `sha_ch` and `sha_maj` from `std/sha256.mind`, with different comments
/// outside and inside the bodies. Every other byte of each definition matches.
const MASK32_COPY: &str = "// sha_mask32: low word only.\n\
                           fn sha_mask32(x: i64) -> i64 {\n    x & 4294967295 // keep 32 bits\n}\n";
const CH_COPY: &str = "// sha_ch: choose y where x is set, z elsewhere.\n\
                       fn sha_ch(x: i64, y: i64, z: i64) -> i64 {\n    \
                       let notx: i64 = 4294967295 - (x & 4294967295);\n    \
                       sha_mask32((x & y) ^ (notx & z))\n}\n";
const MAJ_COPY: &str = "fn sha_maj(x: i64, y: i64, z: i64) -> i64 {\n    \
                        sha_mask32((x & y) ^ (x & z) ^ (y & z))\n}\n";
/// A call into the std seed: the image is open and keeps the seed.
const SEED_CALL: &str =
    "import std.sha256;\n\nfn keep_seed() -> i64 {\n    return sha256(0, 0, 0);\n}\n\n";
/// sha_maj(5, 3, 6) = 1 ^ 4 ^ 2 = 7; sha_ch(12, 10, 3) = 8 ^ 3 = 11.
const MAIN: &str = "fn main() -> i64 {\n    return sha_maj(5, 3, 6) + sha_ch(12, 10, 3);\n}\n";

fn build(source: &str) -> (i32, String, Option<Vec<u8>>, Project) {
    let p = Project::new("seedcopy");
    p.write("src/main.mind", source);
    let (code, err, artifact) = p.build_native("src/main.mind");
    (code, err, artifact, p)
}

/// The same build through the unmarked compiler on every host: the header's
/// historical path, which the lane-marked Linux stage1 no longer selects.
fn build_historical(source: &str) -> (i32, String, Option<Vec<u8>>, Project) {
    let p = Project::new("seedcopy");
    p.write("src/main.mind", source);
    let (code, err, artifact) = p.build_native_historical("src/main.mind");
    (code, err, artifact, p)
}

/// The measured downstream consumer shape: vendored private std helpers, comments
/// differing. Refused as `closure.std_symbol_collision` before this rule.
#[test]
fn exact_private_copies_of_seed_helpers_build_and_run() {
    let (code, err, artifact, p) = build(&format!("{MASK32_COPY}\n{CH_COPY}\n{MAJ_COPY}\n{MAIN}"));
    assert_eq!(code, 0, "an exact private copy must be admitted: {err}");
    assert!(
        !err.contains("closure."),
        "no closure refusal expected: {err}"
    );
    let bytes = artifact.expect("artifact written");
    assert_eq!(&bytes[0..4], b"\x7fELF", "must preserve ELF framing");
    assert_native_result(&p, &bytes, 18, "sha_maj(5,3,6) + sha_ch(12,10,3) == 18");
}

/// The same exact copies through the native compiler of the macOS and
/// Windows rows, built on every host. The host runs no compiler without the
/// lane mark, so an unmarked fixture there refuses every lane build of these
/// controls by the mark.
#[test]
fn exact_private_copies_are_admitted_by_the_portable_compiler() {
    let p = Project::new("seedcopy");
    p.write(
        "src/main.mind",
        &format!("{MASK32_COPY}\n{CH_COPY}\n{MAJ_COPY}\n{MAIN}"),
    );
    let (code, err, artifact) = p.build_native_portable("src/main.mind");
    assert_eq!(code, 0, "the portable compiler must be admitted: {err}");
    assert!(
        !err.contains("native.compiler_mark"),
        "no mark refusal expected: {err}"
    );
    let bytes = artifact.expect("artifact written");
    assert_eq!(bytes.len(), 397, "the drain fixture emits its fixed anchor");
    let image = std::fs::read(p.root().join("native-image.bin")).expect("captured image");
    assert!(
        !image.is_empty(),
        "the drain fixture received the source image"
    );
}

/// One divergent body through the unmarked compiler of the historical path.
/// The host runs no compiler without `nblane02`, so the refusal is the mark,
/// before any profile judges the program, and no artifact is written. On the
/// lane the divergent copy is refused in an open image (the next control).
#[test]
fn divergent_copy_of_a_seed_helper_is_still_refused() {
    let divergent = MAJ_COPY.replace("^ (y & z)", "");
    let (code, err, artifact, _p) =
        build_historical(&format!("{MASK32_COPY}\n{CH_COPY}\n{divergent}\n{MAIN}"));
    assert_ne!(code, 0, "a divergent copy must refuse: {err}");
    assert!(artifact.is_none(), "a refusal must write no artifact");
    assert!(
        err.contains("does not carry the native-lane-v1 mark `nblane02`")
            && err.contains("(native.compiler_mark)"),
        "refusal must be owned by the compiler mark: {err}"
    );
}

/// The same divergent copy in an image that keeps the seed (a call into `std.sha256`): the callers
/// of `sha_maj` in std keep the one of std, and the program runs its own (16, as below).
#[test]
fn divergent_copy_in_an_open_image_runs_beside_the_one_of_std() {
    let divergent = MAJ_COPY.replace("^ (y & z)", "");
    let (code, err, artifact, p) = build(&format!(
        "{SEED_CALL}{MASK32_COPY}\n{CH_COPY}\n{divergent}\n{MAIN}"
    ));
    assert_eq!(code, 0, "a private name of std is free: {err}");
    let bytes = artifact.expect("artifact written");
    assert_native_result(&p, &bytes, 16, "sha_maj'(5,3,6) + sha_ch(12,10,3) == 16");
}

/// The lane-marked compiler omits the seed of the closed divergent image
/// before the identical-copy guard, as 8b12cbee did (exit 16 there too): no
/// std caller of `sha_maj` is left and the user's bodies run:
/// (5 & 3) ^ (5 & 6) = 5, plus 11.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn divergent_copy_in_a_closed_image_omits_the_seed_and_runs() {
    let divergent = MAJ_COPY.replace("^ (y & z)", "");
    let (code, err, artifact, p) = build(&format!("{MASK32_COPY}\n{CH_COPY}\n{divergent}\n{MAIN}"));
    assert_eq!(code, 0, "a closed image omits the seed: {err}");
    let bytes = artifact.expect("artifact written");
    assert_native_result(&p, &bytes, 16, "sha_maj'(5,3,6) + sha_ch(12,10,3) == 16");
}

/// The seed helper is private; a public user copy is a different item. No import gives the name, so
/// it is free.
#[test]
fn public_copy_of_a_private_seed_helper_builds_and_runs() {
    let public = MASK32_COPY.replace("fn sha_mask32", "pub fn sha_mask32");
    let (code, err, artifact, p) = build(&format!("{public}\n{CH_COPY}\n{MAJ_COPY}\n{MAIN}"));
    assert_eq!(
        code, 0,
        "a public function with a private name of std: {err}"
    );
    let bytes = artifact.expect("artifact written");
    assert_native_result(&p, &bytes, 18, "sha_maj(5,3,6) + sha_ch(12,10,3) == 18");
}

/// An exact copy beside a call into `std.sha256`: both texts have the helper, and both run.
#[test]
fn exact_copies_beside_a_call_of_std_build_and_run() {
    let source = format!("{SEED_CALL}{MASK32_COPY}\n{CH_COPY}\n{MAJ_COPY}\n{MAIN}");
    let (code, err, artifact, p) = build(&source);
    assert_eq!(code, 0, "exact copies in an open image: {err}");
    let bytes = artifact.expect("artifact written");
    assert_native_result(&p, &bytes, 18, "sha_maj(5,3,6) + sha_ch(12,10,3) == 18");
}

/// An exact copy whose callee the user does not define stays OPEN: the user
/// function must not silently bind `sha_mask32` to the seed's private body.
#[test]
fn exact_copy_with_an_undefined_callee_is_refused_as_unknown() {
    let (code, err, artifact, _p) = build(&format!("{CH_COPY}\n{MAJ_COPY}\n{MAIN}"));
    assert_ne!(code, 0, "an open copy must refuse: {err}");
    assert!(artifact.is_none(), "a refusal must write no artifact");
    assert!(
        err.contains("(lane.call.unknown) in fn `sha_ch`"),
        "refusal must be the unknown call of `sha_mask32` in `sha_ch`: {err}"
    );
}

/// The compiler has one table of names for all modules, so a `print` statement next to a `print`
/// function of the program, of another module and a private one too, would call that function.
/// The type check refuses each such program by name.
#[test]
fn a_print_statement_does_not_call_the_print_of_another_module() {
    let own = "fn print(x: i64) -> i64 {\n    return x;\n}\n";
    let value = "return print(1);";
    let statement = "print(\"h\");\n    return 1;";
    for (name, helper_own, helper_body, main_own) in [
        ("printhelper", own, value, ""),
        ("printowner", own, statement, ""),
        ("printmain", "", statement, own),
    ] {
        let p = Project::new(name);
        p.write(
            "src/helper.mind",
            &format!("{helper_own}pub fn h() -> i64 {{\n    {helper_body}\n}}\n"),
        );
        p.write(
            "src/main.mind",
            &format!(
                "import helper;\n{main_own}fn main() -> i64 {{\n    print(\"m\");\n    return h();\n}}\n"
            ),
        );
        let (code, err, artifact) = p.build_native("src/main.mind");
        assert_ne!(code, 0, "{name}: {err}");
        assert!(artifact.is_none(), "{name}: a refusal writes no artifact");
        assert!(err.contains("rename the function"), "{name}: {err}");
    }
}
