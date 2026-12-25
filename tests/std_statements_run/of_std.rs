// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The functions of std that append, read from its sources. A submodule of `std_statements_run`.

/// `(module, function, arguments after the first, type of the first)` for every public function of
/// std that takes a `String` or a `Map` first and gives the same type back.
pub(crate) fn functions_of_std() -> Vec<(String, String, String, String)> {
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/std");
    let mut found = Vec::new();
    for entry in std::fs::read_dir(folder).expect("the folder of std") {
        let path = entry.expect("an entry").path();
        let source = std::fs::read_to_string(&path).expect("a source of std");
        let module = path.file_stem().and_then(|stem| stem.to_str());
        for part in source.split("\npub fn ").skip(1) {
            let (name, rest) = part.split_once('(').expect("the parameters");
            let (params, rest) = rest.split_once(')').expect("the end of the parameters");
            let ret = rest.split('{').next().unwrap_or_default();
            let ret = ret.trim().trim_start_matches("->").trim();
            let mut params = params.split(',').filter_map(|param| param.split_once(':'));
            let first = params.next().map_or("", |(_, ty)| ty.trim());
            if first != ret || !matches!(ret, "String" | "Map") {
                continue;
            }
            let args = params.map(|(param, ty)| match (param.trim(), ty.trim()) {
                ("payload_addr" | "payload_len", _) => ", 0",
                (_, "i64") => ", 1",
                (_, "String") => ", \"cd\"",
                (_, "Box") => ", tui_box_new(1, 1, 4, 3)",
                (_, "Text") => ", tui_text_new(1, 1, 1)",
                (param, ty) => panic!("{name}: a value for {param}: {ty}"),
            });
            let row = (module.unwrap_or_default(), name, args.collect(), ret);
            found.push((row.0.into(), row.1.into(), row.2, row.3.into()));
        }
    }
    found.sort();
    found
}
