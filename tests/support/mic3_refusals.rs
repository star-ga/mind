// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The class rows of a refused program: the compiler is asked for the reason of each.

use super::common::{legs, require_mindc};
use super::gated::{D, back, judge, tempfile_path};

/// The reason of a class row is asked from the compiler: another error is no store.
#[test]
fn a_store_is_known_by_its_error() {
    let rows = "tests/lang_conformance/";
    for (rel, store) in [
        ("types/neg_array_elem_float.mind", true),
        ("control/defer_body.mind", false),
        ("control/else_if.mind", false),
        ("types/neg_array_card_low.mind", false),
    ] {
        assert_eq!(
            legs::refused_by_name(&format!("{rows}{rel}")),
            store,
            "{rel}"
        );
    }
    let elements = "examples/mindc_mind/testdata/native_record_array/";
    for (rel, store) in [
        ("u8_aggregate_refuse.mind", true),
        ("u8_float_refuse.mind", true),
        ("u8_alias_refuse.mind", false),
        ("reference_u8.mind", false),
        ("../native_misc/a8_refuse_const_assign.mind", true),
        (
            "../native_scoped_fixed/sources/R10-extra-argument.mind",
            true,
        ),
    ] {
        assert_eq!(
            legs::refused_by_name(&format!("{elements}{rel}")),
            store,
            "{rel}"
        );
    }
}

/// An `unbuilt` row holds for a refusal of release 0.10.8 that stands with its code. Each other
/// program is red in it: one that builds again, one that release 0.10.8 built, one with another
/// refusal, and one of the baseline.
#[test]
fn an_unbuilt_row_holds_only_the_refusal_of_the_last_release() {
    let (bin, tmp) = (require_mindc(), tempfile_path("unbuilt.mic3"));
    let data = "examples/mindc_mind/testdata/";
    let now = |rel: &str| back(&bin, &format!("{data}{rel}"), &tmp);
    let refused = now("native_list_rows/list_records.mind");
    let other = now("native_misc/a8_refuse_const_assign.mind");
    let built = now("native_list_rows/list_record_order.mind");
    let both = |d: &str| (d.to_string(), d.to_string());
    assert_eq!((&refused.1, &other.1), (&both("E6009"), &both("E2009")));
    assert!(built.1.0.starts_with("sha256:") && built.1.1.starts_with("sha256:"));

    let (err, code) = (both("err:1"), both("E6009"));
    let holds = |got: &D, old: Option<&D>, want: Option<&D>, now: &(bool, D)| {
        let row = ("p".to_string(), got.clone(), "unbuilt".into(), old.cloned());
        judge(&row, got, want, now).is_none()
    };
    assert!(holds(&err, Some(&code), None, &refused));
    assert!(!holds(&built.1, Some(&code), None, &built), "it builds");
    assert!(!holds(&err, Some(&built.1), None, &refused), "0.10.8 built");
    assert!(!holds(&err, Some(&code), None, &other), "another code");
    assert!(!holds(&err, Some(&code), Some(&built.1), &refused), "0105");
    assert!(!holds(&err, None, None, &refused), "no code of 0.10.8");
}
