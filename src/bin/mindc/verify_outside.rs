// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What `mindc verify` can say of the functions that a body calls and does not hold. These
//! lines go when `mindc` asks the classifier that is written in MIND.

use libmind::ir::compact::{Determinism, EvidenceReport, parse_mic3_envelope};
use libmind::ir::origin::{LINKED, Origins, bare_origins, read_origins};
use libmind::ir::reach::{address::first_shown_address, place::first_open_place};
use libmind::ir::{FpMode, IRModule};
use libmind::ir::{ir_first_hard_nondeterministic_call, ir_first_nondeterministic_call};

use super::verify_text::{line, place, shown, shown_name};

/// How many names the text shows; the JSON report has all of them.
const SHOWN: usize = 20;

/// Why the body, together with the code that was judged with it, is nondeterministic.
#[derive(Default)]
enum Why {
    #[default]
    Clean,
    /// This call in the body itself, and whether it certainly reads the world.
    Body(String, bool),
    /// A call in a std function that the body reaches.
    Std,
    /// This function shows a memory address.
    Address(String),
    /// The same in a file without the origins: not proven, and not called wrong.
    OlderAddress(String),
}

/// The determinism of the body and of the code outside of it.
#[derive(Default)]
pub(super) struct Outside {
    /// Each function that this mindc can not judge, with its origin.
    pub open: Origins,
    /// How many functions were judged from the std of this mindc.
    own_std: usize,
    why: Why,
    /// A record reads or writes memory at a place that is not decided.
    place: bool,
    /// The strict-FP mode of the body together with those.
    fp: Option<FpMode>,
}

impl Outside {
    /// Judge the module `entry` together with `program`, the same module and the bodies that
    /// were followed; `open` is the code that was not. The one judgement of the label: the
    /// emitter writes `deterministic` only when it is [`Outside::proven`], as `verify` says it.
    pub(super) fn of(entry: &IRModule, program: &IRModule, open: Origins) -> Outside {
        let hard = ir_first_hard_nondeterministic_call(entry);
        let certain = hard.is_some();
        // The program has other names for the calls of open code, so it decides.
        let call = hard.or_else(|| ir_first_nondeterministic_call(program));
        let why = match (call, first_shown_address(program)) {
            (Some(name), _) if ir_first_nondeterministic_call(entry).is_some() => {
                Why::Body(name, certain)
            }
            (Some(_), _) => Why::Std,
            (None, Some((_, function))) => Why::Address(place(&function)),
            (None, None) => Why::Clean,
        };
        Outside {
            own_std: 0,
            why,
            place: first_open_place(program).is_some(),
            fp: Some(libmind::ir::fp_contract_mode(program)),
            open,
        }
    }

    /// Whether the word `deterministic` is proven.
    pub(super) fn proven(&self) -> bool {
        self.clean() && self.unproven("out").is_none()
    }

    /// No code that was judged makes the word `nondeterministic`.
    pub(super) fn clean(&self) -> bool {
        matches!(self.why, Why::Clean | Why::OlderAddress(_))
    }

    /// The first function that this mindc can not judge.
    pub(super) fn first(&self) -> Option<String> {
        self.open.first_key_value().map(shown)
    }

    /// Why the word `deterministic` is not proven, as the line of `group` (`out`, `err`): the
    /// first function that was not judged, else a place in memory that is not decided.
    pub(super) fn unproven(&self, group: &str) -> Option<String> {
        let text = |why| line(&format!("{group}.{why}"));
        let place = || self.place.then(|| text("place").into());
        if let Why::OlderAddress(function) = &self.why {
            return Some(text("address").replace("{arg}", function));
        }
        if let Some(files) = self.open.get(LINKED) {
            return Some(text("linked").replace("{arg}", &files["linked:".len()..]));
        }
        let outside = self.first();
        outside.map_or_else(place, |f| Some(text("outside").replace("{arg}", &f)))
    }

    /// The determinism line of the text report when the body is `deterministic` and that is
    /// not proven. The word stands alone only when all was judged and each place is decided.
    pub(super) fn not_proven(&self, deterministic: bool) -> Option<String> {
        self.unproven("out").filter(|_| deterministic)
    }

    /// The same for the JSON report, as the value of `determinism` and the fields after it.
    pub(super) fn word_json(&self, deterministic: bool) -> String {
        let reason = match self.why {
            Why::OlderAddress(_) => ",\"determinism_reason\":\"address\"",
            _ => "",
        };
        match self.not_proven(deterministic).is_some() {
            true => format!("\"not_proven\",\"determinism_stated\":\"deterministic\"{reason}"),
            false => format!("\"{}\"", name(deterministic)),
        }
    }

    /// `,"outside":["<name> <origin>",..],"outside_count":n`; nothing when all was judged.
    pub(super) fn json(&self) -> String {
        if self.open.is_empty() {
            return String::new();
        }
        let entries = self.open.iter();
        let entry = |(n, o)| format!("\"{}\"", super::json_escape(&format!("{n} {o}")));
        let list: Vec<String> = entries.map(entry).collect();
        let (list, n) = (list.join(","), self.open.len());
        format!(",\"outside\":[{list}],\"outside_count\":{n}")
    }

    /// Refuse `--require-deterministic`, unless all code that the body calls was judged. When only
    /// functions of the project were not, their origins say that the emitter judged them, for it
    /// wrote the label `deterministic`: a notice names each one, and the file passes.
    pub(super) fn refuses_determinism(&self) -> bool {
        let Some(why) = self.unproven("err") else {
            return false;
        };
        let project = |origin: &String| origin.starts_with("project:");
        let passes = !self.place && !self.open.is_empty() && self.open.values().all(project);
        if passes {
            let names: Vec<String> = self.open.iter().map(shown).collect();
            let text = line("note.project").replace("{n}", &names.len().to_string());
            eprintln!("{}", text.replace("{arg}", &names.join(", ")));
            eprintln!("{}", line("note.project_trust"));
        } else {
            eprintln!("{why}");
        }
        !passes
    }

    /// Refuse `--require-strict-fp`, unless the `body` and all code that it calls is strict.
    pub(super) fn refuses_strict_fp(&self, body: FpMode) -> bool {
        let mode = self.fp.unwrap_or(body);
        if !body.is_strict() {
            eprintln!(
                "error[verify]: fp_mode is {} — artifact used FMA-contraction / f32 reassociation (or was not scanned); strict-FP required",
                body.as_str()
            );
        } else if let Some(first) = self.first() {
            eprintln!("{}", line("err.outside_fp").replace("{arg}", &first));
        } else if !mode.is_strict() {
            eprintln!("{}", line("err.std_fp").replace("{arg}", mode.as_str()));
        } else {
            return false;
        }
        true
    }

    /// The notes of an unsigned file; the origins are one more statement of the producer.
    pub(super) fn print_unsigned_notes(&self, app: usize, report: &EvidenceReport) {
        let proven = self.unproven("out").is_none();
        super::verify_text::print_unsigned_notes(app, &report.toolchain, proven);
        if report.origins.is_some() {
            eprintln!("{}", line("note.origins"));
        }
    }

    /// The limit of `IR body attested`: the called functions that the file does not hold.
    pub(super) fn print_limit(&self) {
        if let Why::OlderAddress(function) = &self.why {
            eprintln!("{}", line("note.older_address").replace("{arg}", function));
        }
        let open = || self.open.iter().filter(|(name, _)| *name != LINKED);
        let n = open().count();
        if n > 0 {
            let mut names: Vec<String> = open().take(SHOWN).map(shown).collect();
            if n > SHOWN {
                names.push(format!("and {} more", n - SHOWN));
            }
            let text = line("note.not_covered").replace("{n}", &n.to_string());
            eprintln!("{}", text.replace("{arg}", &names.join(", ")));
        }
        if self.own_std > 0 {
            let n = self.own_std.to_string();
            eprintln!("{}", line("note.own_std").replace("{n}", &n));
        }
    }

    /// The note for an artifact whose label is `nondeterministic`.
    pub(super) fn print_nondeterministic(&self) {
        let why = match &self.why {
            Why::Clean if self.open.is_empty() && self.place => line("why.place").into(),
            Why::Clean if self.open.contains_key(LINKED) => line("why.linked").into(),
            Why::Clean => "labelled so for code this body calls but does not hold".into(),
            Why::Address(place) | Why::OlderAddress(place) => {
                format!("it can show a memory address, in {place}")
            }
            Why::Body(name, certain) => match self.first() {
                // The call that the emitter adds for code that it could not follow.
                Some(open) if name == "__mind_now_ns" => line("why.call").replace("{arg}", &open),
                _ => line(if *certain { "why.world" } else { "why.call" })
                    .replace("{arg}", &shown_name(name)),
            },
            Why::Std => line("why.std").into(),
        };
        eprintln!(
            "note: artifact is nondeterministic ({why}); trace_hash matches but reproducibility is not asserted"
        );
    }

    /// The refusal of a `stored` label that is not the word of the judged code.
    pub(super) fn print_wrong_label(&self, stored: bool) {
        match &self.why {
            Why::Std if stored => eprintln!("{}", line("err.std_world")),
            Why::Address(place) if stored => {
                eprintln!("{}", line("err.address").replace("{arg}", place));
            }
            _ => eprintln!(
                "error[verify]: determinism label TAMPERED — the evidence_chain.determinism field says `{}` but the hashed body is `{}`",
                name(stored),
                name(!stored)
            ),
        }
    }
}

pub(super) fn name(deterministic: bool) -> &'static str {
    match deterministic {
        true => "deterministic",
        false => "nondeterministic",
    }
}

/// Judge the body with the code that it calls, or give the line that refuses the stated
/// origins. The std bodies are followed when the file names the clean commit of this mindc,
/// always with the bundled text.
pub(super) fn judge(bytes: &[u8], report: &EvidenceReport) -> Result<Outside, String> {
    let Ok(module) = parse_mic3_envelope(bytes) else {
        return Ok(Outside::default());
    };
    // A changed body is refused for its hash; its origins say nothing.
    let stated = report.origins.as_ref().filter(|_| report.trace_hash_valid);
    let origins = match stated {
        Some(text) => {
            read_origins(text, &module).map_err(|why| line("err.origins").replace("{arg}", &why))?
        }
        // Without the key nobody states that a name of the runtime reaches the runtime.
        None => {
            let mut names = bare_origins(&module);
            // The libraries of the body are no statement: they stand without the key.
            let calls = names.iter_mut().filter(|(name, _)| *name != LINKED);
            calls.for_each(|(_, origin)| *origin = "unknown".into());
            names
        }
    };
    #[cfg(feature = "cross-module-imports")]
    let (program, open) = {
        // SAFETY: the compile thread runs alone; the main thread waits for it.
        unsafe { std::env::remove_var("MIND_STDLIB_PATH") };
        let own = libmind::version_id::evidence_toolchain();
        let own = stated.is_some() && is_own_release(&own, &report.toolchain);
        use libmind::project::single_file_scope::world_reach::follow;
        let program = follow(&module, None, Some(&origins), own, &Default::default());
        (program.module, program.open)
    };
    #[cfg(not(feature = "cross-module-imports"))]
    let (program, open) = (module.clone(), libmind::ir::origin::unread(&origins, false));
    let judged = |(name, origin): &(&String, &String)| {
        origin.starts_with("std.") && !open.contains_key(*name)
    };
    let own_std = origins.iter().filter(judged).count();
    let mut outside = Outside {
        own_std,
        ..Outside::of(&module, &program, open)
    };
    // A file without the origins can be of a release from before the rule on addresses: an
    // address alone does not call its label wrong. `of`, which the emitter uses, never says so.
    let stated_clean = matches!(report.determinism, Determinism::Deterministic);
    if report.origins.is_none() && report.trace_hash_valid && stated_clean {
        outside.why = match std::mem::take(&mut outside.why) {
            Why::Address(function) => Why::OlderAddress(function),
            why => why,
        };
    }
    Ok(outside)
}

/// Whether the file is of the release `own`: the same version and commit. A tree with
/// changes or an unknown commit is no release, because two of them can hold different std.
#[cfg_attr(not(feature = "cross-module-imports"), allow(dead_code))]
fn is_own_release(own: &str, toolchain: &str) -> bool {
    own == toolchain && !own.ends_with("-dirty") && !own.ends_with("+unknown")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_clean_commit_of_this_compiler_is_its_release() {
        let own = "0.10.7+0123456789abcdef0123456789abcdef01234567";
        assert!(is_own_release(own, own));
        assert!(!is_own_release(
            own,
            "0.10.7+1123456789abcdef0123456789abcdef01234567"
        ));
        for tree in [format!("{own}-dirty"), "0.10.7+unknown".to_string()] {
            assert!(!is_own_release(&tree, &tree), "{tree} is no release");
        }
    }

    #[test]
    fn a_hostile_name_stays_on_one_line_and_in_one_json_string() {
        let long = "n".repeat(100_000);
        let open: Origins = [("a\"b\nc", "unknown"), (long.as_str(), "unknown")]
            .into_iter()
            .map(|(n, o)| (n.to_string(), o.to_string()))
            .collect();
        let outside = Outside {
            open,
            ..Default::default()
        };
        assert_eq!(outside.first().unwrap(), "a\\\"b\\nc (unknown)");
        assert!(!outside.not_proven(true).unwrap().contains('\n'));
        assert!(shown((&long, &"unknown".to_string())).len() < 100);
        let json = outside.json();
        assert!(
            json.starts_with(",\"outside\":[\"a\\\"b\\nc unknown\",\"nnn"),
            "{}",
            &json[..60]
        );
        assert!(json.ends_with("\"],\"outside_count\":2"));
    }

    #[test]
    fn strict_fp_needs_the_body_and_all_that_it_calls() {
        let (strict, relaxed) = (FpMode::Strict, FpMode::Relaxed);
        let mut outside = Outside::default();
        assert!(!outside.refuses_strict_fp(strict), "nothing outside");
        assert!(outside.refuses_strict_fp(relaxed), "the body");
        assert!(
            outside.refuses_strict_fp(FpMode::Unknown),
            "a body that was not scanned"
        );
        outside.fp = Some(strict);
        assert!(!outside.refuses_strict_fp(strict), "a strict std function");
        outside.fp = Some(relaxed);
        assert!(outside.refuses_strict_fp(strict), "a relaxed std function");
        outside.fp = Some(strict);
        outside.open.insert("k".into(), "unknown".into());
        assert!(
            outside.refuses_strict_fp(strict),
            "code that was not judged"
        );
    }

    #[test]
    fn deterministic_stands_alone_only_when_all_was_judged() {
        let mut outside = Outside::default();
        assert_eq!(outside.not_proven(true), None);
        assert_eq!(outside.word_json(true), "\"deterministic\"");
        outside
            .open
            .insert("k".into(), "project:crate.helper".into());
        let want = "determinism:      not proven, outside: k (project:crate.helper); the producer states: deterministic";
        assert_eq!(outside.not_proven(true).unwrap(), want);
        let want = "\"not_proven\",\"determinism_stated\":\"deterministic\"";
        assert_eq!(outside.word_json(true), want);
        assert_eq!(outside.not_proven(false), None);
        assert_eq!(outside.word_json(false), "\"nondeterministic\"");
        // A function that was not judged is named before a place that is not decided.
        let named = outside.unproven("err");
        outside.place = true;
        assert_eq!(outside.unproven("err"), named);
        outside.open.clear();
        assert_eq!(outside.unproven("err").unwrap(), line("err.place"));
        assert_eq!(outside.word_json(true), want);
        assert_eq!(outside.not_proven(false), None);
    }
}
