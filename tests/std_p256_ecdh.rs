// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `std.p256_ecdh` (secp256r1 ECDH) against published vectors, against
//! `openssl` on random keys, against a rule on the jumps of the release build
//! and against equal instruction counts.

#![cfg(all(
    target_os = "linux",
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

#[path = "support/mind_program.rs"]
mod program;

#[path = "support/memcheck.rs"]
mod memcheck;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const N_1: &str = "ffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632550";

fn hex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
        .collect()
}

fn word(v: u8) -> Vec<u8> {
    let mut b = vec![0u8; 32];
    b[31] = v;
    b
}

/// `mindc build` one program of tests/p256_ecdh or tests/crypto_ct.
fn build(name: &str, extra: &[&str]) -> Option<PathBuf> {
    let file = match name {
        "gcm" => "tests/crypto_ct/gcm.mind".to_string(),
        _ => format!("tests/p256_ecdh/p256_{name}.mind"),
    };
    let source = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(file))
        .expect("read the program");
    program::build(name, &source, extra)
}

fn run(exe: &Path, args: &[&str], input: &[u8]) -> std::process::Output {
    let mut child = Command::new(exe)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn");
    let mut stdin = child.stdin.take().expect("stdin");
    let data = input.to_vec();
    let feeder = std::thread::spawn(move || stdin.write_all(&data));
    let out = child.wait_with_output().expect("wait");
    let _ = feeder.join();
    out
}

/// Published vectors, edge scalars and refused points: tests/p256_ecdh.
#[test]
fn published_vectors_edges_and_refused_points() {
    let source = include_str!("p256_ecdh/p256_rules.mind");
    program::rules("p256_rules", source, 33);
}

/// No jump and no address depends on a secret scalar or what comes from it, also
/// in the entry functions, but the one on whether the scalar is in range.
#[cfg(target_arch = "x86_64")]
#[test]
fn no_secret_of_p256_decides_a_jump_or_an_address() {
    memcheck::check(
        "p256_secret",
        include_str!("p256_ecdh/p256_secret.mind"),
        &[
            memcheck::Case {
                id: 10,
                what: "public key",
                places: &["jump mind.p256ct_public_in", "jump program"],
            },
            memcheck::Case {
                id: 11,
                what: "shared secret",
                places: &["jump mind.p256ct_shared_in", "jump program"],
            },
            memcheck::Case {
                id: 12,
                what: "choice of the scalar",
                places: &["jump program"],
            },
        ],
    );
}

/// One openssl key: the scalar, the peer, the public key and the secret.
struct Case {
    tag: String,
    sk: Vec<u8>,
    peer: Vec<u8>,
    public: Vec<u8>,
    shared: Vec<u8>,
}

/// Run the record program over `cases` and compare every output word.
fn check(cases: &[Case]) {
    let Some(exe) = build("records", &[]) else {
        return;
    };
    let mut input = Vec::new();
    for c in cases {
        input.extend_from_slice(&c.sk);
        input.push(c.peer.len() as u8);
        input.extend_from_slice(&c.peer);
    }
    let out = run(&exe, &[], &input);
    assert!(out.status.success(), "records: {:?}", out.status);
    assert_eq!(out.stdout.len(), cases.len() * 99, "one answer per case");
    for (c, got) in cases.iter().zip(out.stdout.chunks(99)) {
        assert_eq!((got[0], got[66]), (1, 1), "{}: statuses", c.tag);
        assert_eq!(&got[1..66], &c.public[..], "{}: public", c.tag);
        assert_eq!(&got[67..], &c.shared[..], "{}: shared", c.tag);
    }
}

fn openssl(args: &[&str]) -> Vec<u8> {
    let out = Command::new("openssl")
        .args(args)
        .output()
        .expect("spawn openssl");
    assert!(out.status.success(), "openssl {args:?}: {out:?}");
    out.stdout
}

/// A key pair of `openssl`: the DER file, the scalar and the public point.
fn keypair(dir: &Path, name: &str) -> (PathBuf, Vec<u8>, Vec<u8>) {
    let path = dir.join(name);
    let file = path.to_str().expect("path");
    openssl(&[
        "ecparam",
        "-name",
        "prime256v1",
        "-genkey",
        "-noout",
        "-outform",
        "DER",
        "-out",
        file,
    ]);
    let der = std::fs::read(&path).expect("read the key");
    // SEQUENCE { INTEGER 1, OCTET STRING scalar, [0] curve, [1] BIT STRING }
    assert_eq!(
        &der[2..7],
        &[2, 1, 1, 4, 32],
        "an ECPrivateKey with 32 bytes"
    );
    let public = der[der.len() - 65..].to_vec();
    assert_eq!(public[0], 4);
    (path, der[7..39].to_vec(), public)
}

#[test]
fn five_hundred_random_keys_against_openssl() {
    let dir = common::scratch_dir("std_p256_openssl");
    // SubjectPublicKeyInfo of an uncompressed P-256 point, before the point.
    let spki = hex("3059301306072a8648ce3d020106082a8648ce3d030107034200");
    let mut cases = Vec::new();
    for i in 0..500 {
        let (key, sk, public) = keypair(&dir, "a.der");
        let (_, _, peer) = keypair(&dir, "b.der");
        let peer_file = dir.join("peer.der");
        std::fs::write(&peer_file, [&spki[..], &peer[..]].concat()).expect("write the peer");
        let shared = openssl(&[
            "pkeyutl",
            "-derive",
            "-keyform",
            "DER",
            "-inkey",
            key.to_str().expect("path"),
            "-peerform",
            "DER",
            "-peerkey",
            peer_file.to_str().expect("path"),
        ]);
        assert_eq!(shared.len(), 32);
        cases.push(Case {
            tag: format!("openssl {i}"),
            sk,
            peer,
            public,
            shared,
        });
    }
    check(&cases);
}

/// A conditional jump of the release build may only close a loop: it goes back
/// and its flags come from a count against a constant. A branch that the
/// optimizer makes from a mask is neither. The ladder has one more, on a bit of
/// the public exponent p - 2. The entry functions test public data (lengths,
/// the peer point, the range of the scalar) and are not in the rule. A loop
/// that counts down may also leave forward.
#[cfg(target_arch = "x86_64")]
#[test]
fn no_jump_on_a_secret_in_the_machine_code() {
    // p256ct_zero loops over a length of the caller, never a value.
    const ENTRIES: [&str; 3] = [
        "mind.p256ct_public_in",
        "mind.p256ct_shared_in",
        "mind.p256ct_zero",
    ];
    let mut seen = 0;
    let mut bad = Vec::new();
    for (program, prefix, must) in [
        (
            "count",
            "mind.p256ct_",
            [
                "mind.p256ct_sub",
                "mind.p256ct_cmov",
                "mind.p256ct_mul_point",
            ],
        ),
        (
            "gcm",
            "mind.ghash_mul",
            ["mind.ghash_mul", "mind.ghash_mul", "mind.ghash_mul"],
        ),
    ] {
        let Some(exe) = build(program, &["--release"]) else {
            return;
        };
        let out = Command::new("objdump")
            .args(["-d", "--no-show-raw-insn"])
            .arg(&exe)
            .output()
            .expect("spawn objdump");
        assert!(out.status.success(), "objdump: {out:?}");
        let functions = disassembly(&String::from_utf8_lossy(&out.stdout));
        for name in must {
            assert!(
                functions.iter().any(|f| f.0 == name),
                "the scan is broken: no {name} in {program}"
            );
        }
        for (name, body) in &functions {
            if !name.starts_with(prefix) || ENTRIES.contains(&name.as_str()) {
                continue;
            }
            seen += 1;
            let odd = odd_jumps(body);
            let exponent = usize::from(name == "mind.p256ct_mul_point");
            let bit_tests = odd.iter().filter(|l| l.starts_with("bt ")).count();
            if odd.len() > exponent || odd.len() != bit_tests {
                bad.push(format!("{name}: {odd:?}"));
            }
        }
    }
    assert!(seen >= 15, "only {seen} functions seen: the scan is broken");
    assert!(bad.is_empty(), "a jump that closes no loop: {bad:#?}");
}

/// (name, [(address, instruction)]) of each function of `objdump -d`.
#[cfg(target_arch = "x86_64")]
fn disassembly(text: &str) -> Vec<(String, Vec<(u64, String)>)> {
    let mut out: Vec<(String, Vec<(u64, String)>)> = Vec::new();
    for line in text.lines() {
        if let Some((_, name)) = line.strip_suffix(">:").and_then(|l| l.split_once(" <")) {
            out.push((name.to_string(), Vec::new()));
        } else if let (Some((at, code)), Some(last)) = (line.split_once(':'), out.last_mut()) {
            if let Ok(at) = u64::from_str_radix(at.trim(), 16) {
                let code = code.split_whitespace().collect::<Vec<_>>().join(" ");
                last.1.push((at, code));
            }
        }
    }
    out
}

/// For each conditional jump that does not close a counted loop, the
/// instruction that set its flags.
#[cfg(target_arch = "x86_64")]
fn odd_jumps(body: &[(u64, String)]) -> Vec<String> {
    const SETTERS: [&str; 13] = [
        "cmp", "test", "bt", "add", "sub", "dec", "inc", "and", "or", "xor", "neg", "sar", "shr",
    ];
    let mut odd = Vec::new();
    for (i, (at, code)) in body.iter().enumerate() {
        let mut words = code.split_whitespace();
        let op = words.next().unwrap_or("");
        if !op.starts_with('j') || op.starts_with("jmp") {
            continue;
        }
        let target = words.next().and_then(|t| u64::from_str_radix(t, 16).ok());
        let setter = body[..i]
            .iter()
            .rev()
            .map(|(_, c)| c.as_str())
            .find(|c| {
                let op = c.split_whitespace().next().unwrap_or("");
                SETTERS.contains(&op.trim_end_matches(['q', 'l', 'b', 'w']))
                    || SETTERS.contains(&op)
            })
            .unwrap_or("");
        let counted = setter.starts_with("dec")
            || setter.starts_with("inc")
            || (["cmp", "add", "sub"].iter().any(|s| setter.starts_with(s))
                && setter.contains('$'));
        // A loop that counts down may also leave forward.
        let down = setter.starts_with("dec") || setter.starts_with("add $0xffffffffffffffff");
        if !(down || target.is_some_and(|t| t < *at) && counted) {
            odd.push(setter.to_string());
        }
    }
    odd
}

/// The same count of instructions and branches, in the release build, for
/// scalars of very different forms. An interrupt can add to a count, so the
/// least of 15 runs is compared. Needs `perf` with user counters, so it is run by name:
/// `cargo test --test std_p256_ecdh -- --ignored`.
#[test]
#[ignore = "needs perf counters; run by name"]
fn instruction_counts_do_not_depend_on_the_scalar() {
    let Some(exe) = build("count", &["--release"]) else {
        return;
    };
    let mut one_bit = vec![0u8; 32];
    one_bit[0] = 0x80;
    let mut many = vec![0xffu8; 32];
    many[0] = 0x7f;
    let random = hex("7d7dc5f71eb29ddaf80d6214632eeae03d9058af1fb6d22ed80badb62bc1a534");
    let other = hex("38f65d6dce47676044d58ce5139582d568f64bb16098d179dbab07741dd5caf5");
    let scalars = [
        ("1", word(1)),
        ("2", word(2)),
        ("n-1", hex(N_1)),
        ("one bit", one_bit),
        ("255 bits", many),
        ("random a", random),
        ("random b", other),
        ("1 again", word(1)),
    ];
    let mut seen = Vec::new();
    for (tag, sk) in scalars {
        let path = exe.to_str().expect("path");
        let args = [
            "-R",
            "perf",
            "stat",
            "-x",
            ",",
            "-e",
            "instructions:u,branches:u",
            "--",
            path,
        ];
        let mut counts = (u64::MAX, u64::MAX);
        for _ in 0..15 {
            let out = run(Path::new("setarch"), &args, &sk);
            assert!(out.status.success(), "{tag}: {out:?}");
            let text = String::from_utf8_lossy(&out.stderr).into_owned();
            let count = |name: &str| -> u64 {
                text.lines()
                    .find(|l| l.contains(name))
                    .and_then(|l| l.split(',').next())
                    .and_then(|n| n.parse().ok())
                    .unwrap_or_else(|| panic!("{tag}: no {name} in {text}"))
            };
            counts = (
                counts.0.min(count("instructions")),
                counts.1.min(count("branches")),
            );
        }
        println!(
            "scalar {tag}: {} instructions, {} branches",
            counts.0, counts.1
        );
        seen.push((tag, counts));
    }
    for (tag, counts) in &seen {
        let (i, b) = (
            counts.0.abs_diff(seen[0].1.0),
            counts.1.abs_diff(seen[0].1.1),
        );
        assert!(
            i <= 16 && b <= 16,
            "the counts of {tag} differ from those of 1 by {i} and {b}"
        );
    }
}
