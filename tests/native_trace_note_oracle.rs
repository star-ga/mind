//! ORACLE-NOTE: the native bridge compares the artifact's MIND trace note (type 1) with the Rust
//! oracle over the admitted module, and refuses a mismatch.
//!
//! A planted compiler runs the real stage1 image and then changes one byte of the trace note it
//! wrote. The same planted compiler without the change is the positive control: it is admitted,
//! the artifact runs, and its note is the last 52 bytes of the image. Only the note byte differs
//! between the two cases, so a refusal of the changed case is the compare and nothing else.
//! The real stage1 image is Linux x86-64, so the controls run only there.
#![cfg(unix)]
#![cfg(all(
    unix,
    feature = "std-surface",
    target_os = "linux",
    target_arch = "x86_64"
))]

mod native_bridge_support;
use native_bridge_support::{MINDC, Project, repo_path, run};

use std::path::{Path, PathBuf};
use std::process::Command;

const PROGRAM: &str = "fn add(a: i64, b: i64) -> i64 {\n    return a + b;\n}\n\
                       fn main() -> i64 {\n    return add(3, 4);\n}\n";

/// The admission marks of the committed seed (`src/build/native_bridge/seed.rs`). The bridge reads
/// them from the compiler file's bytes, so the planted script carries them in a comment.
const MARKS: [&[u8]; 5] = [
    b"\x48\xb8nblane02",
    b"\x48\xb8nbscope1",
    b"\x48\xb8nbextc01",
    b"\x48\xb8nbsext01",
    b"\x48\xb8nbprint1",
];

/// A shell compiler that runs the real stage1 on its stdin. With `tamper`, it replaces the last
/// byte of the image (the last byte of the trace note descriptor) with a different byte.
fn planted_compiler(dir: &Path, tamper: bool) -> PathBuf {
    let real = repo_path("examples/mindc_mind/testdata/selfhost_loop/stage1.elf");
    let tmp = dir.join(if tamper { "tampered.out" } else { "honest.out" });
    let mut script = b"#!/bin/sh\n# marks: ".to_vec();
    for mark in MARKS {
        script.extend_from_slice(mark);
        script.push(b' ');
    }
    let body = if tamper {
        format!(
            "\n\"{real}\" > \"{tmp}\" || exit $?\n\
             n=$(wc -c < \"{tmp}\")\n\
             last=$(tail -c 1 \"{tmp}\" | od -An -tu1 | tr -d ' ')\n\
             head -c $((n - 1)) \"{tmp}\"\n\
             if [ \"$last\" = 0 ]; then printf '\\001'; else printf '\\000'; fi\n",
            real = real.display(),
            tmp = tmp.display()
        )
    } else {
        format!("\nexec \"{}\"\n", real.display())
    };
    script.extend_from_slice(body.as_bytes());
    let path = dir.join(if tamper { "tampered.sh" } else { "honest.sh" });
    std::fs::write(&path, &script).expect("write planted compiler");
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    }
    path
}

/// Build `src/main.mind` natively through `compiler`: (exit code, stderr, artifact bytes).
fn build_through(p: &Project, compiler: &Path) -> (i32, String, Option<Vec<u8>>) {
    let out = p.root().join("out.elf");
    let _ = std::fs::remove_file(&out);
    let res = Command::new(MINDC)
        .args(["build", "src/main.mind", "--release", "--backend", "native"])
        .args(["--emit=binary", "--out"])
        .arg(&out)
        .current_dir(p.root())
        .env("MINDC_STD_DIR", repo_path("std"))
        .env("MINDC_NATIVE_ELF", compiler)
        .output()
        .expect("spawn mindc");
    (
        res.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&res.stderr).into_owned(),
        std::fs::read(&out).ok(),
    )
}

#[test]
fn a_planted_compiler_with_a_wrong_trace_note_is_refused() {
    let p = Project::new("tracenote");
    p.write("src/main.mind", PROGRAM);
    let bin = tempfile::tempdir().expect("compiler dir");

    // Positive control: the honest planted compiler is admitted and the artifact runs.
    let (code, err, artifact) = build_through(&p, &planted_compiler(bin.path(), false));
    assert_eq!(code, 0, "the honest planted compiler must build: {err}");
    let honest = artifact.expect("honest artifact written");
    assert_eq!(run(&honest), 7, "the honest artifact computes add(3, 4)");
    let note_at = honest.len() - 52;
    assert_eq!(
        &honest[note_at + 12..note_at + 17],
        b"MIND\0",
        "the trace note is the last 52 bytes of the image, so the planted change hits it"
    );

    // The same compiler with one changed note byte: refused, and no artifact is written.
    let (code, err, artifact) = build_through(&p, &planted_compiler(bin.path(), true));
    assert_ne!(code, 0, "a wrong trace note must be refused: {err}");
    assert!(
        err.contains("native.trace_note_mismatch"),
        "the refusal names the oracle compare: {err}"
    );
    assert!(artifact.is_none(), "no artifact may be written: {err}");
}
