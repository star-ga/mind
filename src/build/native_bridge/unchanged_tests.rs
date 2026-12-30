// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The reports of the optimiser are a part of the record.

use super::{Record, project_files};
use crate::build::{atomic_publish::publish_bytes, cache};

#[test]
fn a_kept_build_says_the_report_again_and_no_hand_changes_it() {
    let folder = tempfile::tempdir().expect("a folder");
    let root = folder.path().canonicalize().expect("its path");
    let record = Record {
        user: cache::user_key(true).expect("the key of the user"),
        place: root.join("kept").join("record"),
        out: root.join("prog"),
        project: project_files(&root),
        inputs: vec!["an input".to_string()],
        root,
    };
    let image = b"the image";
    publish_bytes(&record.out, image, Some(0o755), false).expect("the output");
    let report = "0 native: functions back at level off: 1 (shift)\n";
    for report in ["", report] {
        record.write(image, report).expect("a record");
        assert_eq!(record.kept(), Some((image.len(), report.to_string())));
    }
    let text = std::fs::read_to_string(&record.place).expect("the record");
    for changed in [
        text.replace("shift", "other"),
        text.replace(report, ""),
        text.replace(report, &format!("{report}more")),
    ] {
        assert_ne!(changed, text);
        publish_bytes(&record.place, changed.as_bytes(), Some(0o600), false).expect("a change");
        assert_eq!(record.kept(), None, "{changed}");
    }
    publish_bytes(&record.place, text.as_bytes(), Some(0o600), false).expect("the first text");
    assert!(record.kept().is_some(), "the control");
}
