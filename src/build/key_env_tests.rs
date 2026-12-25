// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Every environment switch that changes the artifact is a cache key input. A
//! child copy of this test binary reads the key inputs under one environment,
//! so no test changes the environment of this process.

use crate::project::EmitKind;
use std::process::Command;

const CHILD: &str = "MINDC_KEY_ENV_TEST_CHILD";
const SWITCHES: &[&str] = &[
    "CC",
    "MIND_FLOAT_REDUCE_FAST",
    "MIND_INTDOT",
    "MIND_NATIVE_OPT",
    "MIND_LIB_DIR",
    "MIND_STDLIB_PATH",
    "MINDC_STD_DIR",
    "MINDC_NATIVE_ELF",
];

#[test]
fn key_env_child() {
    if std::env::var_os(CHILD).is_some() {
        println!("DEPS={:?}", super::cache_dep_entries(EmitKind::Binary));
    }
}

/// The key inputs that a child sees with only `set` among the switches.
fn deps_with(set: Option<(&str, &str)>) -> String {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args([
        "--exact",
        "build::source_key::key_env_tests::key_env_child",
        "--nocapture",
        "--test-threads=1",
    ])
    .env(CHILD, "1");
    for name in SWITCHES {
        cmd.env_remove(name);
    }
    if let Some((name, value)) = set {
        cmd.env(name, value);
    }
    let out = cmd.output().expect("spawn the test binary");
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "{stdout}");
    stdout
        .lines()
        .find_map(|l| l.split_once("DEPS=").map(|(_, deps)| deps))
        .unwrap_or_else(|| panic!("the child printed no key inputs: {stdout}"))
        .to_string()
}

#[test]
fn each_build_switch_changes_the_key_inputs() {
    let base = deps_with(None);
    for (name, value) in [
        ("CC", "/opt/wrap/cc"),
        ("MIND_FLOAT_REDUCE_FAST", "1"),
        ("MIND_INTDOT", "vnni"),
        ("MIND_NATIVE_OPT", "basic"),
        ("MIND_LIB_DIR", "/opt/mind/lib"),
    ] {
        assert_ne!(
            deps_with(Some((name, value))),
            base,
            "{name} is not a key input"
        );
    }
}

#[test]
fn a_replaced_std_or_compiler_turns_the_cache_off() {
    for name in ["MIND_STDLIB_PATH", "MINDC_STD_DIR", "MINDC_NATIVE_ELF"] {
        assert_eq!(deps_with(Some((name, "/opt/x"))), "None", "{name}");
    }
}
