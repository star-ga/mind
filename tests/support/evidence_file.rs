// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Evidence files of small programs with an edited MAP, and the three answers of
//! `mindc verify` for them: exit status, text and JSON report. The including test crate
//! declares `mod common;` and `mod mic3_map;`.

#![allow(dead_code)]

use crate::common;
use crate::mic3_map::{Entry, Val, body_len, entry, mindc, parse_map, scratch, with_map};
use serde_json::Value;
use std::path::{Path, PathBuf};

pub const KEY: &str = "evidence_chain.origins";
pub const TOOLCHAIN: &str = "evidence_chain.toolchain";
/// Four std functions that touch no memory: a `Vec` that is given to a function loses the word.
pub const STD_LIST: &str = "http2_type_continuation std.http2_frame,http2_type_data std.http2_frame,http2_type_goaway std.http2_frame,http2_type_ping std.http2_frame";
pub const STD_PROGRAM: &str = "import std.http2_frame;\n\nfn own(x: i64) -> i64 {\n    return x;\n}\n\nfn main() -> i64 {\n    let a: i64 = 300;\n    let b: u8 = a as u8;\n    return own(http2_type_goaway()) + http2_type_continuation() + http2_frame.http2_type_data() + http2_type_ping() + b as i64;\n}\n";

/// An evidence file, as its body and its MAP.
pub struct File {
    pub dir: PathBuf,
    pub body: Vec<u8>,
    pub map: Vec<Entry>,
}

/// Compile `files` (the first is the entry) to evidence. The program reads no world, unless
/// `--allow-nondeterministic` lets the build pass.
pub fn emit(name: &str, files: &[(&str, &str)], std_path: Option<&Path>) -> File {
    let dir = scratch(name);
    let manifest = "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n\n[targets.cpu]\nbackend = \"cpu\"\n";
    common::scratch_src_in(&dir, "Mind.toml", manifest);
    for (file, text) in files {
        std::fs::create_dir_all(dir.join(file).parent().unwrap()).unwrap();
        common::scratch_src_in(&dir, file, text);
    }
    let out = dir.join("x.ev");
    let mut cmd = mindc();
    cmd.current_dir(&dir).args([
        files[0].0,
        "--emit-evidence",
        "x.ev",
        "--allow-nondeterministic",
    ]);
    if let Some(path) = std_path {
        cmd.env("MIND_STDLIB_PATH", path);
    }
    let run = cmd.output().expect("spawn mindc");
    let err = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "{name}: no evidence\n{err}");
    let bytes = std::fs::read(&out).unwrap();
    let (body, map) = bytes.split_at(body_len(&bytes));
    let map = parse_map(map, 0).expect("the MAP parses");
    let body = body.to_vec();
    File { dir, body, map }
}

pub fn one(name: &str, text: &str) -> File {
    emit(name, &[("main.mind", text)], None)
}

/// The answers of `mindc verify` for one file.
#[derive(Debug)]
pub struct Answer {
    pub plain: i32,
    pub require: i32,
    pub text: String,
    pub refusal: String,
    pub strict_fp: (i32, String),
    pub json: Value,
}

impl File {
    pub fn text(&self, key: &str) -> String {
        match self.map.iter().find(|e| e.key == key.as_bytes()) {
            Some(Entry {
                val: Val::Str(s), ..
            }) => String::from_utf8(s.clone()).unwrap(),
            _ => String::new(),
        }
    }

    /// Whether this compiler is a release: only then `verify` follows its own std.
    pub fn released(&self) -> bool {
        let toolchain = self.text(TOOLCHAIN);
        !toolchain.ends_with("-dirty") && !toolchain.ends_with("+unknown")
    }

    pub fn with(&self, key: &str, val: Option<Val>) -> File {
        let mut map = self.map.clone();
        map.retain(|e| e.key != key.as_bytes());
        map.extend(val.map(|val| entry(key, val)));
        let (dir, body) = (self.dir.clone(), self.body.clone());
        File { dir, body, map }
    }

    /// The emitter writes the weaker word for code that `verify` can not judge. A file of
    /// another producer can state the stronger one.
    pub fn stated(&self) -> File {
        let word = Val::Str("deterministic".into());
        self.with("evidence_chain.determinism", Some(word))
    }

    pub fn origins(&self, text: &str) -> File {
        self.with(KEY, Some(Val::Str(text.into())))
    }

    pub fn verify(&self) -> Answer {
        self.verify_with(None)
    }

    pub fn verify_with(&self, std_path: Option<&Path>) -> Answer {
        let path = self.dir.join("edited.ev");
        std::fs::write(&path, with_map(&self.body, &self.map)).unwrap();
        let run = |flags: &[&str]| {
            let mut cmd = mindc();
            cmd.arg("verify").args(flags).arg(&path);
            if let Some(std_path) = std_path {
                cmd.env("MIND_STDLIB_PATH", std_path);
            }
            let out = cmd.output().expect("spawn mindc verify");
            let err = String::from_utf8(out.stderr).unwrap();
            let text = String::from_utf8(out.stdout).unwrap();
            (out.status.code().expect("no signal"), text, err)
        };
        let (plain, out, err) = run(&[]);
        let (require, _, refusal) = run(&["--require-deterministic"]);
        let (fp, _, fp_refusal) = run(&["--require-strict-fp"]);
        let (code, json, _) = run(&["--json"]);
        assert_eq!(code, plain, "--json has the same status");
        let json = match json.is_empty() {
            true => Value::Null,
            false => serde_json::from_str(&json).expect("one JSON object"),
        };
        let text = out + &err;
        Answer {
            plain,
            require,
            text,
            refusal,
            strict_fp: (fp, fp_refusal),
            json,
        }
    }
}

impl Answer {
    /// Everything that the body calls was judged and is deterministic.
    pub fn proven(&self, tag: &str) {
        assert_eq!((self.plain, self.require), (0, 0), "{tag}: {self:?}");
        assert!(
            self.text.contains("\ndeterminism:      deterministic\n"),
            "{tag}: {self:?}"
        );
        assert_eq!(self.json["determinism"], "deterministic", "{tag}");
        assert_eq!(self.strict_fp.0, 0, "{tag}: {self:?}");
        assert!(self.json.get("outside").is_none(), "{tag}: {self:?}");
        assert!(
            !self.text.contains("NOT covered: the bodies"),
            "{tag}: {self:?}"
        );
    }

    /// The file is intact, and `list` is the code that this compiler can not judge.
    pub fn outside(&self, tag: &str, list: &[&str]) {
        let project = list.iter().all(|entry| entry.contains(" project:"));
        let require = i32::from(!project);
        assert_eq!((self.plain, self.require), (0, require), "{tag}: {self:?}");
        assert_eq!(self.json["outside"], serde_json::json!(list), "{tag}");
        assert_eq!(self.json["outside_count"], list.len(), "{tag}");
        assert_eq!(self.json["determinism"], "not_proven", "{tag}");
        assert_eq!(self.json["determinism_stated"], "deterministic", "{tag}");
        let shown = |e: &&str| e.replacen(' ', " (", 1) + ")";
        let mut names: Vec<String> = list.iter().take(20).map(shown).collect();
        let first = names[0].clone();
        if list.len() > 20 {
            names.push(format!("and {} more", list.len() - 20));
        }
        let (n, names) = (list.len(), names.join(", "));
        let limit = format!(
            "matches the re-emitted canonical IR\nNOT covered: the bodies of {n} functions that this file calls but does not hold: {names}\n"
        );
        assert!(
            self.text.contains(&limit),
            "{tag}: no `{limit}`\n{}",
            self.text
        );
        for line in self.text.lines().filter(|l| l.contains("deterministic")) {
            let stated =
                format!("not proven, outside: {first}; the producer states: deterministic");
            assert!(
                line.contains(&stated),
                "{tag}: `{line}` says more than was judged"
            );
        }
        assert!(
            !self.text.contains("hashed body: determinism"),
            "{tag}: {self:?}"
        );
        let want = format!("strict-FP is not proven: the body calls {first}, code outside");
        let (fp, refusal) = &self.strict_fp;
        assert!(*fp == 1 && refusal.contains(&want), "{tag}: {refusal}");
        let want = match project {
            true => format!(
                "determinism of {n} functions of the project is the word of the producer: this file does not hold them and this mindc did not judge them again: {}\n",
                list.iter().map(shown).collect::<Vec<_>>().join(", ")
            ),
            false => {
                format!("determinism is not proven: the body calls {first}, code outside")
            }
        };
        assert!(
            self.refusal.contains(&want),
            "{tag}: no `{want}`\n{}",
            self.refusal
        );
    }

    pub fn refused(&self, tag: &str, why: &str) {
        assert_eq!((self.plain, self.require), (1, 1), "{tag}: {self:?}");
        assert!(self.text.contains(why), "{tag}: no `{why}`\n{}", self.text);
        assert_eq!(self.json, Value::Null, "{tag}: no report");
    }

    /// `proven` for a release, else the std functions `list` are outside.
    pub fn by_std(&self, tag: &str, released: bool, list: &str) {
        match released {
            true => self.proven(tag),
            false => self.outside(tag, &list.split(',').collect::<Vec<_>>()),
        }
    }
}
