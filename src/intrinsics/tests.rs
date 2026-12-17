// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Unit tests for the intrinsic registry and the determinism classifier (`crate::intrinsics`).
//! Every runtime-support export is classified, and the classifier reads the registry rows. This
//! file keeps the registry under the 800-line ceiling `tests/module_size_ratchet.rs` pins.

use super::*;

/// Every `__mind_*` symbol `runtime-support/mind_intrinsics.c` EXPORTS, with
/// the parts it includes (`mind_fs_read.h` holds `__mind_open`, `mind_growth.h`
/// the `__mind_region_*` frame functions), sorted.
fn exported_runtime_support_intrinsics() -> Vec<String> {
    const C_SRC: &str = include_str!("../../runtime-support/mind_intrinsics.c");
    const C_PARTS: [&str; 4] = [
        include_str!("../../runtime-support/mind_growth.h"),
        include_str!("../../runtime-support/mind_fs_read.h"),
        include_str!("../../runtime-support/mind_alloc_guard.h"),
        include_str!("../../runtime-support/mind_string_push.h"),
    ];
    let mut names = Vec::new();
    for line in C_SRC
        .lines()
        .chain(C_PARTS.iter().flat_map(|part| part.lines()))
    {
        let line = line.trim_start();
        // `#  define MIND_EXPORT ...` starts with `#`, so macro definitions
        // are skipped and only definition sites are scanned.
        if !line.starts_with("MIND_EXPORT") {
            continue;
        }
        let Some(at) = line.find("__mind_") else {
            continue;
        };
        let rest = &line[at..];
        let end = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(rest.len());
        // Only a call-shaped `__mind_x(` is a definition site.
        if rest[end..].starts_with('(') {
            names.push(rest[..end].to_string());
        }
    }
    names.sort();
    names.dedup();
    names
}

/// THE structural gate this module exists for: a new `__mind_*` intrinsic in
/// the C runtime fails this test until someone classifies it, instead of
/// being silently admitted as deterministic by a blanket `__mind_*` rule.
#[test]
fn classification_covers_every_runtime_support_intrinsic() {
    let exported = exported_runtime_support_intrinsics();
    // A scan that finds nothing must not pass vacuously.
    assert!(
        exported.len() >= 25,
        "runtime-support scan found only {} intrinsics — the scan is broken, \
         not the runtime: {exported:?}",
        exported.len()
    );
    // Positive control: the scan reads the included parts, not only the file.
    for name in ["__mind_open", "__mind_region_enter"] {
        assert!(exported.iter().any(|n| n == name), "{name} was not scanned");
    }
    let unclassified: Vec<&String> = exported
        .iter()
        .filter(|n| intrinsic_determinism(n).is_none())
        .collect();
    assert!(
        unclassified.is_empty(),
        "these `__mind_*` intrinsics are exported by runtime-support but not \
         classified deterministic or non-deterministic: {unclassified:?} — add \
         each to STD_SURFACE_INTRINSICS (with its Det) or to \
         UNREGISTERED_{{WORLD,PURE}}_INTRINSICS. An unclassified intrinsic that \
         reads the clock/entropy would be attested `deterministic`."
    );
}

/// The classifier must actually READ the registry row, not a parallel array.
#[test]
fn classifier_agrees_with_every_registry_row() {
    for spec in STD_SURFACE_INTRINSICS {
        assert_eq!(
            callee_is_nondeterministic(spec.physical_name),
            spec.det == Det::World,
            "`{}` is classified {:?} in the registry but the classifier disagrees",
            spec.physical_name,
            spec.det
        );
    }
}

/// The F5 regression: the registered mind-nerve host surface (clock, entropy, stdin, getenv) and
/// the wall clock must all report non-deterministic. Each of these was attested `deterministic` —
/// and passed `mindc verify --require-deterministic` — before the registry carried the verdict.
#[test]
fn world_reading_intrinsics_are_nondeterministic() {
    for name in [
        "__mind_nerve_rt_monotonic_ns",
        "__mind_nerve_rt_os_entropy",
        "__mind_nerve_rt_read_stdin",
        "__mind_nerve_rt_getenv",
        "__mind_now_ns",
        "__mind_blas_get_use_avx2",
        "now_ns",
        "procgroup_spawn",
        "procgroup_wait_all",
        "procgroup_task_index",
        "std.procgroup.procgroup_wait_all",
        "procgroup_sys_fork",
        "procgroup_sys_wait",
        "procgroup_sys_read",
        "procgroup_sys_clock",
        "procgroup_sys_env_read",
        "std.procgroup_sys.procgroup_sys_clock",
    ] {
        assert!(
            callee_is_nondeterministic(name),
            "`{name}` reads the world but is classified deterministic"
        );
    }
}

/// The pure side of the same invariant: the allocator / raw-memory / BLAS
/// surface must NOT be tainted, or every std-surface program is attested
/// `nondeterministic` (the over-taint failure mode).
#[test]
fn pure_intrinsics_are_not_tainted() {
    for name in [
        "__mind_alloc",
        "__mind_load_i64",
        "__mind_store_i64",
        "__mind_read",
        "__mind_write",
        "__mind_blas_dot_q16",
        "__mind_nerve_rt_write_stdout",
        "__mind_nerve_blas_dot_q16_i64",
        "procgroup_new",
        "procgroup_len",
        "procgroup_failures",
        "procgroup_state",
        "procgroup_free",
        "procgroup_sys_close",
        "procgroup_sys_dup2",
        "procgroup_sys_env_set",
        "procgroup_sys_env_unset",
        "procgroup_text_decimal",
        "procgroup_text_copy_cstr",
        "procgroup_sys_execvp",
        "procgroup_sys_exit",
        "procgroup_sys_expired",
        "procgroup_sys_kill",
        "procgroup_sys_open",
        "procgroup_sys_pipe",
        "procgroup_sys_poll",
        "procgroup_sys_pollfd_ready",
        "procgroup_sys_pollfd_set",
    ] {
        assert!(
            !callee_is_nondeterministic(name),
            "`{name}` is pure w.r.t. declared inputs but is tainted"
        );
    }
}

#[test]
fn registry_and_side_lists_do_not_overlap_or_repeat() {
    let mut seen = std::collections::BTreeSet::new();
    for spec in STD_SURFACE_INTRINSICS {
        assert!(
            seen.insert(spec.physical_name),
            "duplicate registry entry `{}`",
            spec.physical_name
        );
    }
    for name in UNREGISTERED_WORLD_INTRINSICS
        .iter()
        .chain(UNREGISTERED_PURE_INTRINSICS)
    {
        assert!(
            seen.insert(*name),
            "`{name}` is in a side list AND the registry — the registry row wins, \
             so the side entry is dead and can only mislead"
        );
    }
}

/// A qualified path must resolve to the same verdict as the bare name, or a
/// module-qualified clock read walks straight past the classifier.
#[test]
fn qualified_paths_resolve_to_the_same_verdict() {
    assert!(callee_is_nondeterministic("std.rand.random"));
    assert!(callee_is_nondeterministic("rng::rand_uniform"));
    assert!(callee_is_nondeterministic("time.now_ns"));
    assert!(callee_is_nondeterministic(
        "nerve::__mind_nerve_rt_os_entropy"
    ));
    assert!(!callee_is_nondeterministic("std.blas.dot_q16"));
}

/// The std modules whose World-reaching public functions are rows of
/// `std_qualified`, with their embedded sources.
#[cfg(feature = "std-surface")]
const NAMED_STD_MODULES: &[(&str, &str)] = &[
    ("std.dns", include_str!("../../std/dns.mind")),
    ("std.entropy", include_str!("../../std/entropy.mind")),
    ("std.https", include_str!("../../std/https.mind")),
    (
        "std.https_probe",
        include_str!("../../std/https_probe.mind"),
    ),
    ("std.https_io", include_str!("../../std/https_io.mind")),
    (
        "std.os_evidence",
        include_str!("../../std/os_evidence.mind"),
    ),
    (
        "std.cpu_affinity",
        include_str!("../../std/cpu_affinity.mind"),
    ),
    (
        "std.cpu_affinity_sys",
        include_str!("../../std/cpu_affinity_sys.mind"),
    ),
];

/// Named modules whose every public function reaches the world, so the scan
/// below has no pure side. A pure public function added to one of them makes
/// its pure side non-empty and must take the module off this list.
#[cfg(feature = "std-surface")]
const ALL_WORLD_STD_MODULES: &[&str] = &["std.cpu_affinity", "std.cpu_affinity_sys"];

/// Every callee named anywhere in `instrs`, through every nested body.
#[cfg(feature = "std-surface")]
fn callees(instrs: &[crate::ir::Instr], out: &mut std::collections::BTreeSet<String>) {
    for instr in instrs {
        if let crate::ir::Instr::Call { name, .. } = instr {
            out.insert(name.clone());
        }
        for body in crate::ir::instr_bodies(instr) {
            callees(body, out);
        }
    }
}

/// `(reaches the world, does not)`: the `pub fn`s of `src`, split by whether their body reaches a
/// World callee directly or through other functions of the module. Derived from the compiled IR,
/// never from the rows under test: a callee of the module itself counts only through its own body.
#[cfg(feature = "std-surface")]
fn public_world_reach(module: &str, src: &str) -> (Vec<String>, Vec<String>) {
    public_reach(module, src, &|c| {
        // A call into another named std module (std.https calls std.dns
        // and std.entropy) reaches the world through that module's row.
        callee_is_nondeterministic(c)
            || NAMED_STD_MODULES
                .iter()
                .any(|(m, _)| crate::std_qualified::is_row(m, c))
            // `cpu_affinity_sys_errno` reads the errno cell the two affinity calls
            // write. Its extern is not classified World (std.dns and std.process
            // read the same cell for their own error codes), so the wrapper is a
            // row by this one named rule, not by the classifier.
            || (module == "std.cpu_affinity_sys" && c == "__errno_location")
    })
}

/// `(reaches, does not)`: the `pub fn`s of `src`, split by whether their body
/// reaches a callee `leaf` accepts that the module does not define, directly or
/// through other functions of the module.
#[cfg(feature = "std-surface")]
fn public_reach(
    module: &str,
    src: &str,
    leaf: &dyn Fn(&str) -> bool,
) -> (Vec<String>, Vec<String>) {
    use std::collections::{BTreeMap, BTreeSet};
    let ast = crate::parser::parse(src).unwrap_or_else(|e| panic!("{module}: parse: {e:?}"));
    let public: Vec<String> = ast
        .items
        .iter()
        .filter_map(|n| match n {
            crate::ast::Node::FnDef(f, _) if f.is_pub => Some(f.name.clone()),
            _ => None,
        })
        .collect();
    let ir = crate::pipeline::compile_source(src, &crate::pipeline::CompileOptions::default())
        .unwrap_or_else(|e| panic!("{module}: compile: {e:?}"))
        .ir;
    let mut calls: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for instr in &ir.instrs {
        if let crate::ir::Instr::FnDef { name, body, .. } = instr {
            let mut out = BTreeSet::new();
            callees(body, &mut out);
            calls.insert(name.clone(), out);
        }
    }
    let mut world: BTreeSet<String> = BTreeSet::new();
    loop {
        let before = world.len();
        for (f, cs) in &calls {
            let reaches = cs.iter().any(|c| {
                if calls.contains_key(c) {
                    world.contains(c)
                } else {
                    leaf(c.as_str())
                }
            });
            if reaches {
                world.insert(f.clone());
            }
        }
        if world.len() == before {
            break;
        }
    }
    for f in &public {
        assert!(
            calls.contains_key(f),
            "{module}: `pub fn {f}` has no IR body"
        );
    }
    public.into_iter().partition(|f| world.contains(f))
}

/// A program reaches these modules by a qualified call or by a bare call of an imported name, so
/// each public function whose body reads the world is a row of `std_qualified` and is NOT a bare
/// nondeterministic name (a user function of that spelling is deterministic). No other public
/// function is a row. Two-sided, so a row dropped and a row too many both fail, and a scan that
/// found nothing on either side fails rather than passing vacuously.
#[cfg(feature = "std-surface")]
#[test]
fn public_world_reach_of_std_entropy_dns_and_https_is_named() {
    let mut named = 0usize;
    for (module, src) in NAMED_STD_MODULES {
        let (reach, pure) = public_world_reach(module, src);
        assert!(
            !reach.is_empty() && pure.is_empty() == ALL_WORLD_STD_MODULES.contains(module),
            "{module}: vacuous scan, or its pure side changed: reach={reach:?} pure={pure:?}"
        );
        for f in &reach {
            assert!(
                crate::std_qualified::is_row(module, f),
                "{module}: `{f}` reaches a World extern but is not a qualified row, \
                 so a caller of it is attested deterministic"
            );
            assert!(
                !callee_is_nondeterministic(f),
                "{module}: `{f}` is classified by its bare name, so a user function \
                 of that spelling is refused"
            );
            named += 1;
        }
        for f in &pure {
            assert!(
                !crate::std_qualified::is_row(module, f) && !callee_is_nondeterministic(f),
                "{module}: `{f}` reaches no World callee but is classified \
                 nondeterministic"
            );
        }
    }
    assert_eq!(
        named, 29,
        "dns_resolve, tcp_connect_host(_timeout), dns_tcp_socket, dns_connect_fd, \
         dns_clock_gettime, entropy_fill, \
         https_get(_ca), https_post(_ca), https_get_with_headers, https_post_with_headers, \
         https_probe, hio_now_unix, hio_now_mono_ms, hio_remaining_ms, hio_arm, hio_io_failure, \
         procgroup_spawn_ev, procgroup_wait_all_ev, cpu_affinity_pin_ev, \
         cpu_affinity_pin, cpu_affinity_mask, cpu_affinity_has, cpu_affinity_pin_demo, \
         cpu_affinity_sys_set, cpu_affinity_sys_get, cpu_affinity_sys_errno"
    );
}

/// The four affinity names of `std.iouring` are its forwards into `std.cpu_affinity`. A public
/// function of `std.iouring` whose body reaches a World function of `std.cpu_affinity` is a row, so
/// a new forward without a row fails here, and no other public function of it is a row. The other
/// World-reaching functions of `std.iouring` (a raw `syscall`) are NOT rows yet, so this scan
/// follows `std.cpu_affinity` only. Two-sided, and a scan that found no forward fails rather than
/// passing vacuously.
#[cfg(feature = "std-surface")]
#[test]
fn std_iouring_rows_are_its_forwards_into_std_cpu_affinity() {
    let src = include_str!("../../std/iouring.mind");
    let (mut forwards, others) = public_reach("std.iouring", src, &|c| {
        crate::std_qualified::is_row("std.cpu_affinity", c)
    });
    forwards.sort();
    assert_eq!(
        forwards,
        [
            "io_reactor_affinity_has",
            "io_reactor_affinity_mask",
            "io_reactor_pin_cpu",
            "io_reactor_pin_demo",
        ],
        "the std.iouring forwards into std.cpu_affinity changed"
    );
    for f in &forwards {
        assert!(
            crate::std_qualified::is_row("std.iouring", f),
            "std.iouring: `{f}` calls a World function of std.cpu_affinity but is not a \
             qualified row, so a caller of it is attested deterministic"
        );
        assert!(
            !callee_is_nondeterministic(f),
            "std.iouring: `{f}` is classified by its bare name, so a user function \
             of that spelling is refused"
        );
    }
    assert!(!others.is_empty(), "vacuous scan: no other public function");
    for f in &others {
        assert!(
            !crate::std_qualified::is_row("std.iouring", f),
            "std.iouring: `{f}` does not reach std.cpu_affinity but is a row"
        );
    }
}
