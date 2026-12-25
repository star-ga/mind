// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Regression tests for the project boundary: declared native sources, the
//! build lock file, the trust rule, child environments, the launcher script
//! and the temporary manifest.

use std::fs;
use std::path::Path;

use super::build_input_snapshot::BuildInputSnapshot;
use super::{EmitKind, load_manifest};

fn write_native_manifest(root: &Path, native: &str) {
    // A TOML literal string keeps an absolute path or `..` as written.
    fs::write(
        root.join("Mind.toml"),
        format!(
            "[package]\nname = \"inputs\"\nversion = \"0.1.0\"\n\n\
             [targets.cpu]\nbackend = \"cpu\"\nnative_sources = ['{native}']\n"
        ),
    )
    .unwrap();
}

fn capture(root: &Path) -> anyhow::Result<BuildInputSnapshot> {
    let manifest = load_manifest(root).unwrap();
    BuildInputSnapshot::capture(
        root,
        &manifest,
        "cpu",
        EmitKind::Binary,
        &manifest.build.entry,
    )
}

/// The command line tests see the warning (`tests/release_notices_project.rs`).
#[test]
fn a_native_source_outside_the_project_is_read_at_its_declared_path() {
    let outer = tempfile::tempdir().unwrap();
    let root = outer.path().join("proj");
    fs::create_dir(&root).unwrap();
    let outside = outer.path().join("outside.c");
    fs::write(&outside, b"long outside(void){return 1;}\n").unwrap();
    fs::write(root.join("inside.c"), b"long inside(void){return 2;}\n").unwrap();
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut declared = vec!["../outside.c", outside.to_str().unwrap(), "inside.c"];
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&outside, root.join("link.c")).unwrap();
        declared.push("link.c");
    }
    let real = root.canonicalize().unwrap();
    for entry in declared {
        write_native_manifest(&root, entry);
        let kept = capture(&root).unwrap_or_else(|e| panic!("{entry}: {e:#}"));
        #[cfg(feature = "mlir-build")]
        assert!(kept.native_source_paths().eq([real.join(entry)]), "{entry}");
        let _ = (&kept, &real);
    }
    write_native_manifest(&root, "missing.c");
    let err = capture(&root).expect_err("a missing source");
    assert!(format!("{err:#}").contains("cannot be resolved"), "{err:#}");
}

#[cfg(unix)]
#[test]
fn the_build_lock_file_is_private_to_its_owner() {
    use std::os::unix::fs::PermissionsExt;
    let td = tempfile::tempdir().unwrap();
    let path = td.path().join(".mind-build.lock");
    let mode = || fs::metadata(&path).unwrap().permissions().mode() & 0o777;
    drop(super::build_lock::ProjectBuildLock::acquire(td.path()).unwrap());
    assert_eq!(mode(), 0o600, "a new lock file");
    fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
    drop(super::build_lock::ProjectBuildLock::acquire(td.path()).unwrap());
    assert_eq!(mode(), 0o600, "an existing lock file of the owner");
}

#[cfg(unix)]
#[test]
fn a_child_process_gets_no_signing_seed() {
    use super::child_env::{SIGNING_SEED_VARS, scrub};
    let mut cmd = std::process::Command::new("sh");
    cmd.args(["-c", "env"]);
    for name in SIGNING_SEED_VARS {
        cmd.env(name, "00");
    }
    let out = scrub(&mut cmd).output().unwrap();
    let env = String::from_utf8_lossy(&out.stdout);
    for name in SIGNING_SEED_VARS {
        assert!(!env.contains(name), "{name} reached the child");
    }
    assert!(
        env.contains("PATH="),
        "control: the rest of the environment stays"
    );
}

#[cfg(unix)]
fn launcher_runtime(dir: &Path) -> super::runtime_link::RuntimeLink {
    super::runtime_link::RuntimeLink {
        dir: dir.to_path_buf(),
        file_name: "libmind_cuda.so",
        link_name: "mind_cuda",
    }
}

#[cfg(unix)]
#[test]
fn the_launcher_runs_no_text_of_its_paths() {
    let outer = tempfile::tempdir().unwrap();
    let root = outer.path().join("p$(touch MARK)\"`touch MARK2`");
    fs::create_dir(&root).unwrap();
    let manifest = super::build_lock::temporary_manifest("quoted", "main.mind");
    fs::write(root.join("Mind.toml"), manifest).unwrap();
    let lib = outer.path().join("lib");
    fs::create_dir(&lib).unwrap();
    let out = outer.path().join("launcher");
    super::link_binary::write_launcher(&out, "cuda", &launcher_runtime(&lib), &root).unwrap();
    let status = std::process::Command::new("bash")
        .arg(&out)
        .current_dir(outer.path())
        .output()
        .unwrap();
    assert!(!outer.path().join("MARK").exists(), "$(...) ran");
    assert!(!outer.path().join("MARK2").exists(), "`...` ran");
    let stdout = String::from_utf8_lossy(&status.stdout);
    assert!(stdout.contains("runtime not found"), "control: {stdout}");
}

#[cfg(unix)]
#[test]
fn the_launcher_refuses_a_control_character_in_the_manifest() {
    let root = tempfile::tempdir().unwrap();
    fs::write(
        root.path().join("Mind.toml"),
        "[package]\nname = \"n\"\nversion = \"1\\ntouch MARK\"\n\n[build]\nentry = \"m.mind\"\n",
    )
    .unwrap();
    let out = root.path().join("launcher");
    let err = super::link_binary::write_launcher(
        &out,
        "cuda",
        &launcher_runtime(root.path()),
        root.path(),
    )
    .expect_err("a newline in the version must not reach the script");
    assert!(format!("{err:#}").contains("control character"), "{err:#}");
    assert!(!out.exists(), "no script is left");
}

#[test]
fn each_manifest_name_that_mindc_writes_is_one_toml_value() {
    for name in ["a\"b", "a\"\noutput = \"pwned\"\n#", "back\\slash", "plain"] {
        let entry = format!("dir/{name}.mind");
        let text = super::build_lock::temporary_manifest(name, &entry);
        let value: toml::Value = toml::from_str(&text).expect(name);
        assert_eq!(value["package"]["name"].as_str(), Some(name));
        assert_eq!(value["build"]["entry"].as_str(), Some(entry.as_str()));
        assert!(value["package"].get("output").is_none(), "{text}");
    }
    let quoted = "a\"\noutput = \"x\"\n#\\.mind";
    for src in ["[build]\nentry = \"o.mind\"\n", "[build]\n", ""] {
        let text = crate::build::patch_manifest_entry(src, quoted);
        let value: toml::Value = toml::from_str(&text).expect(src);
        assert_eq!(value["build"]["entry"].as_str(), Some(quoted), "{text}");
        assert!(value["build"].get("output").is_none(), "{text}");
    }
}

/// Every program mindc starts goes through `child_env::command`, so no child
/// inherits a signing seed: no `Command::new` outside it and the test files.
#[test]
fn every_child_process_is_started_without_the_signing_seeds() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut raw = Vec::new();
    let mut stack = vec![src];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            if path.is_dir() {
                stack.push(path);
            } else if name.ends_with(".rs") && !name.ends_with("tests.rs") && name != "child_env.rs"
            {
                let text = fs::read_to_string(&path).unwrap();
                for (n, line) in text.lines().enumerate() {
                    let code = line.trim_start();
                    if !code.starts_with("//") && code.contains("Command::new(") {
                        raw.push(format!("{}:{}", path.display(), n + 1));
                    }
                }
            }
        }
    }
    assert!(raw.is_empty(), "raw spawns keep the seeds: {raw:#?}");
}

#[test]
fn the_batch_launcher_refuses_text_that_cmd_would_run() {
    use super::link_binary::refuse_batch_specials;
    for bad in [
        "1 & calc", "%PATH%", "a\"b", "a|b", "a>b", "a<b", "a^b", "a!b",
    ] {
        let err = refuse_batch_specials(&[("package version", bad)])
            .expect_err("a cmd special character must not reach the batch script");
        assert!(format!("{err:#}").contains("package version"), "{err:#}");
    }
    refuse_batch_specials(&[("entry", r"C:\p\src\main.mind")]).expect("control: a plain path");
}
