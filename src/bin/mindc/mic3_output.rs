// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Checked artifact emission and `mindc inspect` for the compiler CLI.

use std::{fs, process};

use super::CompileArgs;

pub(super) fn emit_mic3_if_requested(
    cli: &CompileArgs,
    products: &libmind::pipeline::CompileProducts,
) {
    let path = match &cli.emit_mic3 {
        Some(p) => p,
        None => return,
    };
    let bytes = libmind::ir::compact::emit_mic3_checked(&products.ir).unwrap_or_else(|err| {
        eprintln!("error[emit-mic3]: cannot encode {path}: {err}");
        process::exit(1);
    });
    if let Err(err) = fs::write(path, &bytes) {
        eprintln!("error[emit-mic3]: failed to write {path}: {err}");
        process::exit(1);
    }
    eprintln!("Wrote mic@3 artifact: {path} ({} bytes)", bytes.len());
}

/// `mindc inspect <artifact> [--diff OTHER]` — decode + pretty-print a mic@3
/// artifact and, with `--diff`, structurally compare two. The consumer/debug
/// counterpart of `--emit-mic3`: it surfaces MIND's deterministic canonical IR
/// and its tamper-evident evidence chain, and — via `--diff` — pinpoints WHERE
/// two artifacts diverge, exactly what the self-host byte-identity gates need
/// when a reseed or loop stops being byte-identical. Not a Rust `objdump` clone:
/// the value is the canonical-IR + evidence surface only MIND's wedge exposes.
///
/// Returns the process exit code: 0 = decoded (and, with `--diff`, identical);
/// 1 = artifacts differ (`--diff`) or a malformed artifact; 2 = I/O error.
pub(super) fn run_inspect(artifact: &str, json: bool, diff: Option<&str>) -> i32 {
    use libmind::ir::compact::{Determinism, mic3_evidence_report, parse_mic3_envelope};

    let bytes = match super::artifact_input::read_artifact(artifact) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("error[inspect]: {err}");
            return 2;
        }
    };

    // A native ELF carries no IR, only the MIND PT_NOTE: the sha256 of its
    // seeded mic@3 module. Decode and print that note (fail closed on a
    // malformed one); a mic@3 artifact is decoded below.
    if bytes.starts_with(b"\x7fELF") && diff.is_none() {
        return inspect_elf_note(artifact, &bytes, json);
    }

    // --diff MODE: mic@3 is canonical (RFC 0021), so byte-identity IS structural
    // identity. When the bytes differ, locate the first diverging byte and parse
    // each side to report parse status + instruction-count delta (a parse failure
    // is itself a reported difference, never a crash).
    if let Some(other) = diff {
        let other_bytes = match super::artifact_input::read_artifact(other) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("error[inspect]: {err}");
                return 2;
            }
        };
        if bytes == other_bytes {
            // Canonical mic@3: byte-identity IS structural identity — but the
            // contract is "exit 0 = decoded", so two byte-identical GARBAGE files
            // (e.g. both zero-length from an aborted build, or a self-diff of a
            // corrupt artifact) must still fail closed rather than report a
            // confident "identical: YES".
            if let Err(err) = parse_mic3_envelope(&bytes) {
                eprintln!("error[inspect]: {artifact} did not parse as mic@3: {err:?}");
                if json {
                    println!(
                        "{{\"a\":\"{}\",\"b\":\"{}\",\"identical\":true,\"decoded\":false,\"bytes\":{}}}",
                        super::json_escape(artifact),
                        super::json_escape(other),
                        bytes.len()
                    );
                }
                return 1;
            }
            if json {
                println!(
                    "{{\"a\":\"{}\",\"b\":\"{}\",\"identical\":true,\"decoded\":true,\"bytes\":{}}}",
                    super::json_escape(artifact),
                    super::json_escape(other),
                    bytes.len()
                );
            } else {
                println!("identical:  YES ({} bytes)", bytes.len());
            }
            return 0;
        }
        let common = bytes.len().min(other_bytes.len());
        let first_diff = (0..common)
            .find(|&i| bytes[i] != other_bytes[i])
            .unwrap_or(common);
        let a_instrs = parse_mic3_envelope(&bytes)
            .map(|m| m.instrs.len() as i64)
            .unwrap_or(-1);
        let b_instrs = parse_mic3_envelope(&other_bytes)
            .map(|m| m.instrs.len() as i64)
            .unwrap_or(-1);
        if json {
            println!(
                "{{\"a\":\"{}\",\"b\":\"{}\",\"identical\":false,\"a_bytes\":{},\"b_bytes\":{},\"first_diff_offset\":{},\"a_instrs\":{},\"b_instrs\":{}}}",
                super::json_escape(artifact),
                super::json_escape(other),
                bytes.len(),
                other_bytes.len(),
                first_diff,
                a_instrs,
                b_instrs
            );
        } else {
            let fmt_side = |n: i64| {
                if n < 0 {
                    "PARSE FAIL".to_string()
                } else {
                    format!("{n} instrs")
                }
            };
            println!("identical:        NO");
            println!(
                "a:                {artifact} ({} bytes, {})",
                bytes.len(),
                fmt_side(a_instrs)
            );
            println!(
                "b:                {other} ({} bytes, {})",
                other_bytes.len(),
                fmt_side(b_instrs)
            );
            println!("first_diff_byte:  {first_diff}");
            let lo = first_diff.saturating_sub(4);
            let a_hi = (first_diff + 4).min(bytes.len());
            let b_hi = (first_diff + 4).min(other_bytes.len());
            println!("  a[{lo}..]: {}", super::hex_encode(&bytes[lo..a_hi]));
            println!("  b[{lo}..]: {}", super::hex_encode(&other_bytes[lo..b_hi]));
        }
        return 1;
    }

    // INSPECT MODE: decode + pretty-print one artifact.
    let module = match parse_mic3_envelope(&bytes) {
        Ok(m) => m,
        Err(err) => {
            let reason = format!("{err:?}");
            eprintln!("error[inspect]: {artifact} did not parse as mic@3: {reason}");
            // Mirror run_verify: a scripted --json consumer reads stdout, so emit a
            // well-formed error object there too (not just stderr).
            if json {
                println!(
                    "{{\"artifact\":\"{}\",\"error\":\"{}\"}}",
                    super::json_escape(artifact),
                    super::json_escape(&reason)
                );
            }
            return 1;
        }
    };
    // A refused evidence MAP shows its refusal line; no evidence key: silent.
    let evidence = mic3_evidence_report(&bytes)
        .inspect_err(|e| super::verify_text::print_refusal("inspect", e))
        .ok();
    let det_str = |d: &Determinism| {
        if matches!(d, Determinism::Deterministic) {
            "deterministic"
        } else {
            "nondeterministic"
        }
    };

    // The stored trace_hash counts only when the body re-hashes to it.
    let hash_ok = evidence.as_ref().is_none_or(|r| r.trace_hash_valid);
    if json {
        let (attested, trace_hash, determinism, fp_mode) = match &evidence {
            Some(r) => (
                r.trace_hash_valid,
                super::hex_encode(&r.trace_hash),
                det_str(&r.determinism),
                r.fp_mode.as_str(),
            ),
            None => (false, String::new(), "", ""),
        };
        println!(
            "{{\"artifact\":\"{}\",\"bytes\":{},\"instrs\":{},\"next_id\":{},\"exports\":{},\"attested\":{},\"trace_hash_valid\":{attested},\"trace_hash\":\"{}\",\"determinism\":\"{}\",\"fp_mode\":\"{}\"}}",
            super::json_escape(artifact),
            bytes.len(),
            module.instrs.len(),
            module.next_id,
            module.exports.len(),
            attested,
            trace_hash,
            determinism,
            fp_mode
        );
    } else {
        println!("artifact:         {artifact}");
        println!("bytes:            {}", bytes.len());
        println!("instrs:           {}", module.instrs.len());
        println!("ssa_next_id:      {}", module.next_id);
        println!("exports:          {}", module.exports.len());
        match &evidence {
            Some(_) if !hash_ok => println!("attested:         NO (trace_hash MISMATCH)"),
            Some(r) => {
                println!("attested:         YES");
                println!("trace_hash:       {}", super::hex_encode(&r.trace_hash));
                println!("determinism:      {}", det_str(&r.determinism));
                println!("fp_mode:          {}", r.fp_mode.as_str());
            }
            None => println!("attested:         no (no evidence_chain MAP)"),
        }
        println!("--- canonical IR ---");
        println!("{}", libmind::ir::format_ir_module_full(&module));
    }
    if !hash_ok {
        eprintln!(
            "error[inspect]: {artifact}: trace_hash MISMATCH — the body does not match its stored hash"
        );
        return 1;
    }
    0
}

fn inspect_elf_note(artifact: &str, elf: &[u8], json: bool) -> i32 {
    let notes = match libmind::build::native_bridge::elf_note::mind_notes_of_elf(elf) {
        Ok(notes) => notes,
        Err(reason) => {
            eprintln!("error[inspect]: {artifact}: {reason}");
            return 1;
        }
    };
    let std = libmind::build::native_bridge::elf_note::std_note_of_elf(elf);
    if json {
        let std = std.map(|t| format!(",\"std_note\":\"{}\"", super::json_escape(t)));
        let rows: Vec<String> = notes
            .iter()
            .map(|(kind, d)| {
                format!(
                    "{{\"type\":{kind},\"sha256\":\"{}\"}}",
                    super::hex_encode(d)
                )
            })
            .collect();
        println!(
            "{{\"artifact\":\"{}\",\"bytes\":{},\"kind\":\"elf\",\"mind_notes\":[{}]{}}}",
            super::json_escape(artifact),
            elf.len(),
            rows.join(","),
            std.unwrap_or_default()
        );
        return 0;
    }
    println!("artifact:         {artifact}");
    println!("bytes:            {}", elf.len());
    println!("kind:             native ELF (the image holds no IR, only MIND notes)");
    for (kind, digest) in &notes {
        let what = match kind {
            1 => "sha256 of the seeded mic@3 module",
            2 => "source note",
            _ => "unknown MIND note type",
        };
        println!(
            "mind_note:        {} (type {kind}, {what})",
            super::hex_encode(digest)
        );
    }
    for line in std.unwrap_or_default().lines() {
        println!("source_sha256:    {}", line.escape_default());
    }
    0
}

/// Escape a string for embedding inside a hand-built JSON string literal.
///
/// `--json` output is assembled by interpolation rather than via serde, so any
/// free-form field (the artifact path, or the `substrate` / `toolchain` values
/// which a crafted artifact controls verbatim) must be escaped or it could
/// inject structure into the object — e.g. spoofing `trace_hash_valid` for a
/// consumer that parses the JSON instead of checking the exit code.
pub(super) fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}
