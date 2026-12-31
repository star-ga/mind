// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Each module of std that uses floats and that no other test runs on more than one target, with
//! the bits of its results. `mindc test` runs the calls, so this test needs no MLIR tool and has no
//! condition on the system: the job `build_test` runs it on Linux x86-64, macOS x86-64, macOS ARM64
//! and Windows x86-64. `.arch-mind/release_rules.tsv` names it for each of these modules.
//!
//! The bits are those of a calculation with 2,400 bits, rounded once to the nearest f64, a half to
//! the even one, and `round` takes a half away from zero. A target that gives other bits is a fault
//! of the module on that target: no row has a tolerance.

#![cfg(all(feature = "std-surface", feature = "cross-module-imports"))]

mod common;

use common::{require_mindc, scratch_dir};
use std::process::Command;

/// A call with the bits of its arguments, and the bits of its result.
type Row = (&'static str, &'static [f64], i64);

/// The functions that give an f64, by module.
const ROWS: [(&str, &[Row]); 10] = [
    (
        "num",
        &[
            ("abs", &[-2.5], 4612811918334230528),
            ("min", &[1.5, -0.25], -4625196817309499392),
            ("max", &[1.5, -0.25], 4609434218613702656),
            ("clamp", &[7.25, -1.0, 3.5], 4615063718147915776),
        ],
    ),
    (
        "detmath_arc",
        &[
            ("atan", &[0.7], 4603676149996573869),
            ("atan2", &[-1.25, 3.0], -4622588492378593781),
            ("asin", &[0.3], 4599160474810251007),
            ("acos", &[-0.9], 4613241034461275973),
        ],
    ),
    (
        "detmath_circle",
        &[("detmath_part_tangent_exact", &[1.5], 4624128011757193079)],
    ),
    (
        "detmath_exp",
        &[
            ("exp", &[1.0], 4613303445314885481),
            ("exp", &[-20.75], 4472278967928866951),
        ],
    ),
    (
        "detmath_hypot",
        &[
            ("hypot", &[3e200, 4e200], 7609430662777223920),
            ("hypot", &[1.1, 2.2], 4612721114000651142),
        ],
    ),
    (
        "detmath_limbs",
        &[("canonical_qnan", &[], 9221120237041090560)],
    ),
    (
        "detmath_power",
        &[
            ("log", &[10.0], 4612367379483415830),
            ("pow", &[1.7, -3.3], 4595422170690696581),
        ],
    ),
    (
        "detmath_power_rows",
        &[
            ("detmath_part_exp_exact", &[0.1], 4607656066507473108),
            ("detmath_part_log_exact", &[3.0], 4607626529066517259),
            ("detmath_part_pow_exact", &[2.5, 0.4], 4609176161931298089),
        ],
    ),
    (
        "detmath_sine",
        &[
            ("sin", &[0.6], 4603261066810835289),
            ("cos", &[100.0], 4605942297449095135),
            ("tan", &[-1.2], -4610397647511284147),
        ],
    ),
    (
        "detmath_whole",
        &[
            ("floor", &[-2.5], -4609434218613702656),
            ("ceil", &[2.1], 4613937818241073152),
            ("round", &[2.5], 4613937818241073152),
            ("trunc", &[-7.9], -4603804719079489536),
            ("fmod", &[10.5, 3.2], 4606281698874543304),
        ],
    ),
];

/// The other calls: each one is an i64, with its value.
const NUMBERS: [(&str, &[(&str, i64)]); 3] = [
    (
        "detmath_circle",
        &[
            // sin(1e22) and cos(0.5)
            (
                "__mind_f64_to_bits(trig_exact(0, __mind_bits_to_f64(4936209963552724370)))",
                -4617520874450586729,
            ),
            (
                "__mind_f64_to_bits(trig_exact(1, __mind_bits_to_f64(4602678819172646912)))",
                4606079780542709072,
            ),
        ],
    ),
    (
        "detmath_limbs",
        &[
            // the f64 after 1.0, and the exponent of 1e10 beside a whole number of 53 bits
            (
                "__mind_f64_to_bits(detmath_part_next(__mind_bits_to_f64(4607182418800017408), 1))",
                4607182418800017409,
            ),
            ("detmath_part_exponent(4756540486875873280)", -19),
        ],
    ),
    (
        "string_f64",
        &[
            // 0.1, and 2/3 with four places
            (
                "equal(string_from_f64(__mind_bits_to_f64(4591870180066957722)), \"0.1\")",
                1,
            ),
            (
                "equal(string_from_f64_places(__mind_bits_to_f64(4604180019048437077), 4), \"0.6667\")",
                1,
            ),
        ],
    ),
];

fn call((name, arguments, _): &Row) -> String {
    let bits = |x: &f64| format!("__mind_bits_to_f64({})", x.to_bits() as i64);
    let arguments: Vec<_> = arguments.iter().map(bits).collect();
    format!("__mind_f64_to_bits({name}({}))", arguments.join(", "))
}

/// `mindc test` on one program with one call of `module`: did it pass, and what it wrote. A call
/// with another value writes that value.
fn run(stem: &str, module: &str, (call, value): &(String, i64)) -> (bool, String) {
    let source = format!(
        "import std.string;\nimport std.{module};\n\
         fn equal(a: string, b: string) -> i64 {{ if a == b {{ return 1; }} return 0; }}\n\
         #[test]\nfn row() {{ let got = {call}; if got != {value} {{ print(got); }} \
         assert got == {value}, \"bits\"; }}\n"
    );
    let dir = scratch_dir("float_modules").join(stem);
    std::fs::create_dir_all(&dir).expect("folder of the program");
    std::fs::write(dir.join("row.mind"), source).expect("write the program");
    let mut mindc = Command::new(require_mindc());
    let out = mindc.args(["test", "row.mind"]).current_dir(&dir).output();
    let out = out.expect("spawn mindc test");
    let [text, errors] = [&out.stdout, &out.stderr].map(|bytes| String::from_utf8_lossy(bytes));
    let passed = out.status.success() && text.contains("1 passed; 0 failed");
    (passed, format!("{text}{errors}"))
}

/// What a red row says: the call, the target and both bit patterns, or all that the run wrote.
fn fault(module: &str, (call, value): &(String, i64), log: &str) -> String {
    let target = [std::env::consts::ARCH, std::env::consts::OS].join(" ");
    let got = log.lines().find_map(|line| line.trim().parse::<i64>().ok());
    let got = got.map_or(format!("no value:\n{log}"), |got| {
        format!("the bits {got:#018x}")
    });
    format!("std.{module} on {target}: {call}, due {value:#018x}, has {got}")
}

fn all_calls() -> Vec<(&'static str, (String, i64))> {
    let floats = ROWS.iter().flat_map(|(module, rows)| {
        let calls = rows.iter().map(|row| (call(row), row.2));
        calls.map(move |call| (*module, call))
    });
    let numbers = NUMBERS.iter().flat_map(|(module, calls)| {
        let calls = calls.iter().map(|(call, value)| (call.to_string(), *value));
        calls.map(move |call| (*module, call))
    });
    floats.chain(numbers).collect()
}

#[test]
fn each_float_module_gives_its_bits_on_this_target() {
    let calls = all_calls();
    assert_eq!(calls.len(), 33, "calls");
    let red = calls.iter().enumerate().filter_map(|(at, (module, call))| {
        let (ok, log) = run(&format!("bits_{at}"), module, call);
        (!ok).then(|| fault(module, call, &log))
    });
    let red: Vec<_> = red.collect();
    assert!(red.is_empty(), "other bits:\n{}", red.join("\n"));
}

/// The control: with another last bit each row is red, and says both patterns.
#[test]
fn another_last_bit_is_seen_in_each_row() {
    for (at, (module, (call, value))) in all_calls().into_iter().enumerate() {
        let wrong = (call, value ^ 1);
        let (ok, log) = run(&format!("wrong_{at}"), module, &wrong);
        let said = fault(module, &wrong, &log);
        let both = format!("due {:#018x}, has the bits {value:#018x}", wrong.1);
        assert!(!ok && said.contains(&both), "{said}\nwanted: {both}");
    }
}
