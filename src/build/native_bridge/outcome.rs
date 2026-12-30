// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! One supervised run of the pure-MIND compiler and its verdict: the artifact bytes, or the
//! printed outcome and the exit code. Split out of `native_bridge.rs` so the bridge stays
//! under the module-size ceiling; the wording is unchanged.

use super::admission::{item_and_place, lane_refusal};
use super::{child, refuse_native, seed};
use crate::ast::{Module, Node};
use crate::ir::native_lane_profile::LaneProfileRejection;
use crate::project::toolchain_pin::MLIR_SELECTION_HINT;
use std::env::consts::{ARCH, OS};
use std::io;
use std::process::Command;
use std::time::Duration;

/// Start `cmd`, write `input` to it and keep at most `max` bytes of its stdout. With a `limit`
/// the run ends then, whatever state the process is in.
pub(super) fn run_piped(
    cmd: Command,
    input: &[u8],
    max: u64,
    limit: Option<Duration>,
) -> io::Result<child::ChildRun> {
    let child = child::spawn_piped(cmd)?;
    // Stream, drain and ALWAYS reap. A broken pipe is only a symptom of the
    // child's fate (a loader ENOMEM under an address-space cap ends in SIGSEGV
    // before stdin is read), so the report carries the reaped outcome.
    Ok(child::supervise(
        child,
        input,
        child::REAP_GRACE,
        max,
        limit,
    ))
}

/// Run the pure-MIND compiler ELF on `image`: the reaped run and the ELF path text.
pub(super) fn run_compiler(image: &[u8], bounded: bool) -> (child::ChildRun, String) {
    // Resolve the pure-MIND compiler ELF (the RI-D shell-out target):
    // `MINDC_NATIVE_ELF` when set, otherwise the embedded seed of the profile,
    // verified against its MANIFEST pin when mindc is built (`build.rs`).
    // The committed seed is an x86-64 Linux ELF: on any other host, refuse before
    // it starts. `MINDC_NATIVE_ELF` is a test-only substitution hook (not the seed).
    let substituted = std::env::var_os("MINDC_NATIVE_ELF").is_some();
    if let Some(msg) = crate::project::toolchain_pin::native_host_gate(ARCH, OS, substituted) {
        refuse_native(&msg);
    }
    let compiler = seed::compiler_elf(bounded).unwrap_or_else(|e| {
        eprintln!("error[backend-native]: {e}");
        std::process::exit(2);
    });
    let elf = compiler.path.display().to_string();

    let command = crate::project::child_env::command(&elf);
    let run = match run_piped(command, image, u64::MAX, None) {
        Ok(run) => run,
        Err(e) => {
            // execve failing before its point of no return (ENOMEM, EACCES,
            // ENOEXEC, ...) surfaces here, not as a child status.
            drop(compiler);
            eprintln!(
                "error[backend-native][{}]: failed to spawn compiler ELF '{elf}': {e}; no \
                 artifact written (native backend is fail-closed — no MLIR fallback).",
                child::CHILD_FAILURE_CODE
            );
            std::process::exit(2);
        }
    };
    // Remove an unpacked embedded seed now: every later exit skips destructors.
    drop(compiler);
    (run, elf)
}

/// The provenance note that the image of a clean run carries.
pub(super) fn note((run, _): &(child::ChildRun, String)) -> Option<(u32, [u8; 32])> {
    let ended = matches!(&run.reaped, child::Reaped::Exited(s) if s.success());
    let image = run.stdout.as_deref()?;
    super::elf_note::provenance_note_of_elf(image).filter(|_| ended && run.failure.is_none())
}

/// The functions that a check of the optimiser sent back to the level Off: the compiler writes
/// `opt.level.off NAME` on stderr for each one. Without such a function there is a report only for
/// `verbose`. The names stand in the order of the image, so the report is the same on each host.
pub(super) fn level_report(
    stderr: Option<&child::BoundedCapture>,
    verbose: bool,
) -> Option<String> {
    let text = stderr.map(|c| [c.head.as_slice(), c.tail.as_slice()].concat());
    let text = String::from_utf8_lossy(text.as_deref().unwrap_or_default()).into_owned();
    let names: Vec<&str> = text
        .lines()
        .filter_map(|line| line.strip_prefix("opt.level.off "))
        .collect();
    // A part of the text can be missing: the number is then the least one.
    let least = if stderr.is_none_or(|c| c.dropped > 0) {
        "at least "
    } else {
        ""
    };
    match names.len() {
        0 if !verbose => None,
        0 => Some(format!("native: functions back at level off: {least}0")),
        n => Some(format!(
            "native: functions back at level off: {least}{n} ({})",
            names.join(", ")
        )),
    }
}

/// What the compiler dropped after its own second reading refused it, one number for each rule. The
/// compiler writes `opt.dropped RULE PLACE`, and the columns write `opt.side.bad_rewrite`. A loop
/// stays as written (`turn`: a turned loop goes back to its written form; `kern`: a kernel of rows
/// goes back to its loop; `zero`: a block keeps its clear). The line names a function of `home` or `slot`, which keeps its slots, one
/// of `move`, which keeps the frame of before the shared slots, and one of `form`, which keeps its
/// long code. `call` is a place that prints or stops and keeps its block, `text` a function whose
/// constant texts are read as written, `once` a text that keeps a record of its own. The program is right in each
/// case, so there is a report only for `verbose`. A rule that is not known here counts under `other`.
/// `kern` and `call` name a place inside of a function, so two functions can write equal lines: the
/// two numbers are the least ones.
pub(super) fn dropped_report(
    stderr: Option<&child::BoundedCapture>,
    verbose: bool,
) -> Option<String> {
    if !verbose {
        return None;
    }
    let text = stderr.map(|c| [c.head.as_slice(), c.tail.as_slice()].concat());
    let text = String::from_utf8_lossy(text.as_deref().unwrap_or_default()).into_owned();
    // A rule asks more than one time about a function: equal lines are one place.
    let places: std::collections::BTreeSet<&str> = text
        .lines()
        .filter_map(|line| line.strip_prefix("opt.dropped "))
        .collect();
    let of = |rule: &str| places.iter().filter(|p| p.starts_with(rule)).count();
    let named = |rule: &str| {
        let names: Vec<&str> = places.iter().filter_map(|p| p.strip_prefix(rule)).collect();
        match names.len() {
            0 => "0".to_string(),
            n => format!("{n} ({})", names.join(", ")),
        }
    };
    let known = [
        "rows ", "fill ", "keep ", "test ", "turn ", "kern ", "zero ", "home ", "slot ", "move ",
        "form ", "call ", "text ", "once ",
    ];
    let other = places.len() - known.map(of).iter().sum::<usize>();
    let columns = text
        .lines()
        .filter(|line| *line == "opt.side.bad_rewrite")
        .count();
    let least = if stderr.is_none_or(|c| c.dropped > 0) {
        "at least "
    } else {
        ""
    };
    Some(format!(
        "native: rewrites of loops dropped: {least}rows {}, fill {}, keep {}, test {}, turn {}, kern {}, zero {}, columns {columns}, home {}, slot {}, move {}, form {}, call {}, text {}, once {}, other {other}",
        of("rows "),
        of("fill "),
        of("keep "),
        of("test "),
        of("turn "),
        of("kern "),
        of("zero "),
        named("home "),
        named("slot "),
        named("move "),
        named("form "),
        of("call "),
        of("text "),
        of("once ")
    ))
}

/// The mark step: the judge's `E2502` line ends the build, whatever its status. No line, no verdict.
pub(super) fn mark_verdict(run: child::ChildRun) {
    let held = |b: &[u8]| b.windows(28).any(|w| w == b"error[backend-native]: E2502");
    let e2502 = run.stderr.iter().any(|c| held(&c.head) || held(&c.tail));
    if e2502 {
        match finish_compiler_run(run, None) {
            Err(code) => std::process::exit(code),
            Ok(_) => refuse_native(
                "the native compiler reported E2502 with status 0. No artifact written. (native.mark_verdict)",
            ),
        }
    }
}

const NO_REASON: &str = "error[backend-native]: unsupported construct";

/// The program as its user knows it, for the words that the host adds to a refusal of the compiler. The
/// compiler reads one text without the names of its files, and for a form that it has no name for it
/// says `unsupported construct` and no more.
pub(super) struct Program<'a> {
    /// Its first file.
    pub(super) path: &'a str,
    /// Its text and its tree, as the admission took them.
    pub(super) text: &'a str,
    pub(super) ast: &'a Module,
    /// The lines that the host put in front of `text`.
    pub(super) added: u64,
    /// The form that the compiler has no name for, when the types of the program show it.
    pub(super) form: &'a dyn Fn() -> Option<LaneProfileRejection>,
}

impl Program<'_> {
    /// The words of the compiler with the line of the user's text.
    pub(super) fn own_lines(&self, said: &[u8]) -> Vec<u8> {
        own_lines(said, self.added)
    }

    /// The lines behind the words `said` of the compiler.
    pub(super) fn lines(&self, said: &str) -> String {
        let no_reason = said.lines().any(|line| line == NO_REASON);
        let form = || (self.form)().or_else(|| self.last_comma());
        let form = no_reason.then(form).flatten().map(|r| {
            let refusal = lane_refusal(&r, self.path, self.ast, self.text, None);
            format!("error[backend-native]: {refusal}\n")
        });
        let calls: String = said.lines().filter_map(|line| self.call(line)).collect();
        format!(
            "{}{calls}  The program is `{}`. {MLIR_SELECTION_HINT}",
            form.unwrap_or_default(),
            self.path
        )
    }

    /// The first call with a comma behind its last argument: the compiler reads no such comma, and
    /// the tree of the program does not have it.
    fn last_comma(&self) -> Option<LaneProfileRejection> {
        let mut found: Option<usize> = None;
        for item in &self.ast.items {
            crate::type_checker::nerve_walk::walk(item, &mut |node| {
                let (Node::Call { args, span, .. } | Node::Print { args, span }) = node else {
                    return;
                };
                let last = args.last().map_or(span.end(), |last| last.span().end());
                let rest = self.text.get(last..span.end()).unwrap_or_default();
                let behind = rest.trim_start();
                let at = last + rest.len() - behind.len();
                if behind.starts_with(',') && found.is_none_or(|before| at < before) {
                    found = Some(at);
                }
            });
        }
        found.map(|at| LaneProfileRejection {
            construct: "lane.source.call",
            at: Some(at),
            function: None,
            seed_module: None,
        })
    }

    /// Where the program calls the C function whose declaration the compiler refused in `line`: the
    /// declaration stands in no function.
    fn call(&self, line: &str) -> Option<String> {
        line.contains(" (lane.extern.").then_some(())?;
        let (_, name) = line.split_once(". Symbol `")?;
        let (name, _) = name.split_once('`')?;
        let mut found = None;
        for item in &self.ast.items {
            crate::type_checker::nerve_walk::walk(item, &mut |node| match node {
                Node::Call { callee, span, .. } if callee == name => {
                    found.get_or_insert(span.start());
                }
                _ => {}
            });
        }
        Some(match found {
            Some(at) => format!(
                "  `{name}` is called{}.\n",
                item_and_place(self.ast, self.text, at)
            ),
            None => format!("  No function of the program calls `{name}`.\n"),
        })
    }
}

/// The refusals of the compiler with the line of the user's text: `added` lines stand in front of it.
fn own_lines(text: &[u8], added: u64) -> Vec<u8> {
    let text = String::from_utf8_lossy(text);
    let moved = text.split_inclusive('\n').map(|line| {
        let place = line
            .split_once(" at line ")
            .filter(|_| line.contains(" of the composed user image"))
            .and_then(|(head, rest)| {
                let (number, rest) = rest.split_once(',')?;
                let number = number.parse::<u64>().ok()?.checked_sub(added)?;
                Some(format!("{head} at line {number},{rest}"))
            });
        place.unwrap_or_else(|| line.to_string())
    });
    moved.collect::<String>().into_bytes()
}

/// Turn a supervised compiler run into the artifact bytes, or print the real
/// outcome and return the exit code. Fail-closed: no artifact on any failure,
/// and never an MLIR fallback.
///
/// Two kinds of failure, told apart because they mean different things:
/// * the compiler read the whole image and exited nonzero -- it REJECTED the
///   PROGRAM; that verdict keeps its own uncoded wording and exit status;
/// * anything else -- a pipe to the child failed, it ended by a signal, it got
///   no memory to start, or it could not be reaped -- is a failure of the compiler PROCESS, coded
///   [`child::CHILD_FAILURE_CODE`] and reported with the reaped outcome (exit
///   status, or signal name and number) and the head and tail of its stderr.
pub(super) fn finish_compiler_run(
    run: child::ChildRun,
    program: Option<Program>,
) -> Result<Vec<u8>, i32> {
    let ok_status = matches!(&run.reaped, child::Reaped::Exited(s) if s.success());
    if run.failure.is_none() && ok_status {
        // Both pipes reached EOF, so stdout is complete.
        return Ok(run.stdout.unwrap_or_default());
    }
    let code = match &run.reaped {
        child::Reaped::Exited(s) | child::Reaped::KilledAfterGrace { status: s, .. } => {
            // A stream failure is the bridge's own error when the child itself
            // reported success: its input was incomplete.
            child::exit_code_for(s, if run.failure.is_some() { 2 } else { 1 })
        }
        child::Reaped::WaitFailed(_) => 2,
    };
    // The first line of a compiler that got no memory (`nb_start.mind`): it read nothing then.
    let line = b"error: cannot reserve ";
    let no_memory = run.stderr.iter().any(|c| c.head.starts_with(line));
    let rejected_program = run.failure.is_none()
        && !no_memory
        && matches!(&run.reaped, child::Reaped::Exited(s) if s.code().is_some());
    if rejected_program {
        let mut said = run.stderr;
        if let (Some(said), Some(program)) = (&mut said, &program) {
            said.head = program.own_lines(&said.head);
            said.tail = program.own_lines(&said.tail);
        }
        print_compiler_stderr(said.as_ref(), false);
        eprintln!(
            "error[backend-native]: pure-MIND compiler rejected the program (exit {code}); \
             no artifact written (native backend is fail-closed — no MLIR fallback)."
        );
        if let Some(program) = program {
            let words = said.map(|c| [c.head, c.tail].concat()).unwrap_or_default();
            eprintln!("{}", program.lines(&String::from_utf8_lossy(&words)));
        }
        return Err(code);
    }
    let coded = format!("error[backend-native][{}]", child::CHILD_FAILURE_CODE);
    match &run.failure {
        Some(failure) => {
            eprintln!("{coded}: {failure}");
            eprintln!(
                "  compiler process: {}",
                child::describe_reaped(&run.reaped)
            );
        }
        None => eprintln!(
            "{coded}: pure-MIND compiler {}",
            child::describe_reaped(&run.reaped)
        ),
    }
    print_compiler_stderr(run.stderr.as_ref(), true);
    eprintln!(
        "error[backend-native]: no artifact written (native backend is fail-closed — \
         no MLIR fallback)."
    );
    Err(code)
}

/// Re-emit the child's captured stderr -- its head, then its tail -- stating
/// the elided middle or unavailability.
fn print_compiler_stderr(capture: Option<&child::BoundedCapture>, after_failure: bool) {
    use std::io::Write as _;
    let Some(cap) = capture else {
        eprintln!(
            "  compiler stderr: unavailable (its pipe was still held open after the \
             process was reaped)"
        );
        return;
    };
    if cap.is_empty() {
        if after_failure {
            eprintln!("  compiler stderr: (empty)");
        }
        return;
    }
    let mut err = std::io::stderr().lock();
    let _ = err.write_all(&cap.head);
    if cap.dropped > 0 {
        if !cap.head.ends_with(b"\n") {
            let _ = writeln!(err);
        }
        let _ = writeln!(
            err,
            "  [{} bytes of compiler stderr truncated between the first {} and the last {}]",
            cap.dropped,
            cap.head.len(),
            cap.tail.len()
        );
    }
    let _ = err.write_all(&cap.tail);
    if cap.last_byte() != Some(b'\n') {
        let _ = writeln!(err);
    }
}

#[cfg(test)]
mod tests {
    use super::{child::BoundedCapture, dropped_report, level_report, own_lines};

    fn capture(text: &str, dropped: u64) -> BoundedCapture {
        BoundedCapture {
            head: text.as_bytes().to_vec(),
            tail: Vec::new(),
            dropped,
        }
    }

    #[test]
    fn a_refusal_names_the_line_of_the_text_of_the_user() {
        let said = "error[native-lane]: (k) in fn `f` at line 10, column 12 of the composed user image.\n\
                    error[native-lane]: (k) at line 10, column 12 in the std region.\n";
        let own = "error[native-lane]: (k) in fn `f` at line 9, column 12 of the composed user image.\n\
                   error[native-lane]: (k) at line 10, column 12 in the std region.\n";
        assert_eq!(own_lines(said.as_bytes(), 1), own.as_bytes());
        assert_eq!(own_lines(said.as_bytes(), 0), said.as_bytes());
    }

    #[test]
    fn a_function_that_lost_its_level_is_named_without_verbose() {
        let two = capture(
            "opt.home.plan\nopt.level.off left\nopt.inline.order\nopt.level.off right\n",
            0,
        );
        let line = "native: functions back at level off: 2 (left, right)";
        assert_eq!(level_report(Some(&two), false).as_deref(), Some(line));
        assert_eq!(level_report(Some(&two), true).as_deref(), Some(line));
    }

    #[test]
    fn no_such_function_is_told_only_with_verbose() {
        let none = capture("", 0);
        assert_eq!(level_report(Some(&none), false), None);
        assert_eq!(
            level_report(Some(&none), true).as_deref(),
            Some("native: functions back at level off: 0")
        );
    }

    #[test]
    fn each_rule_that_drops_a_rewrite_has_its_number() {
        let text = "opt.dropped rows 40\nopt.dropped rows 40\nopt.dropped rows 910\n\
                    opt.dropped keep 40\nopt.dropped test 7\nopt.side.bad_rewrite\n\
                    opt.dropped turn 12\nopt.dropped turn 12\nopt.dropped turn 88\n";
        let seen = capture(text, 0);
        assert_eq!(dropped_report(Some(&seen), false), None);
        assert_eq!(
            dropped_report(Some(&seen), true).as_deref(),
            Some(
                "native: rewrites of loops dropped: rows 2, fill 0, keep 1, test 1, turn 2, kern 0, zero 0, columns 1, home 0, slot 0, move 0, form 0, call 0, text 0, once 0, other 0"
            )
        );
        assert_eq!(
            dropped_report(Some(&capture(text, 3)), true).as_deref(),
            Some(
                "native: rewrites of loops dropped: at least rows 2, fill 0, keep 1, test 1, turn 2, kern 0, zero 0, columns 1, home 0, slot 0, move 0, form 0, call 0, text 0, once 0, other 0"
            )
        );
    }

    // Mutants: `home`, `slot` or `turn` is no known rule; a rule that is not known has no number.
    #[test]
    fn a_function_that_keeps_its_slots_is_named_and_a_new_rule_is_counted() {
        let report = |text: &str| dropped_report(Some(&capture(text, 0)), true);
        assert_eq!(
            report("opt.dropped newrule 7\n").as_deref(),
            Some(
                "native: rewrites of loops dropped: rows 0, fill 0, keep 0, test 0, turn 0, kern 0, zero 0, \
                 columns 0, home 0, slot 0, move 0, form 0, call 0, text 0, once 0, other 1"
            )
        );
        let text = "opt.dropped home shift\nopt.dropped slot mix@40\nopt.dropped home blend\n\
                    opt.dropped home shift\nopt.dropped fill 3\nopt.dropped homes 9\nopt.dropped turns 4\n";
        assert_eq!(
            report(text).as_deref(),
            Some(
                "native: rewrites of loops dropped: rows 0, fill 1, keep 0, test 0, turn 0, kern 0, zero 0, \
                 columns 0, home 2 (blend, shift), slot 1 (mix@40), move 0, form 0, call 0, text 0, once 0, other 2"
            )
        );
        assert_eq!(dropped_report(Some(&capture(text, 0)), false), None);
    }

    // Mutants: `kern`, `move`, `form` or `call` is no known rule; a word that begins like one counts.
    #[test]
    fn the_last_steps_and_the_kernels_have_their_numbers() {
        let text = "opt.dropped move shift\nopt.dropped move shift\nopt.dropped form mix\n\
                    opt.dropped form blend\nopt.dropped call 40\nopt.dropped call 96\n\
                    opt.dropped kern 12\nopt.dropped moves 1\nopt.dropped forms 2\n\
                    opt.dropped calls 3\nopt.dropped kernel 4\n";
        assert_eq!(
            dropped_report(Some(&capture(text, 0)), true).as_deref(),
            Some(
                "native: rewrites of loops dropped: rows 0, fill 0, keep 0, test 0, turn 0, kern 1, zero 0, \
                 columns 0, home 0, slot 0, move 1 (shift), form 2 (blend, mix), call 2, text 0, once 0, other 4"
            )
        );
        assert_eq!(dropped_report(Some(&capture(text, 0)), false), None);
    }

    // Mutants: `zero`, `text` or `once` is no known rule; a word that begins like one counts.
    #[test]
    fn a_clear_that_stays_and_the_constant_texts_have_their_numbers() {
        let text = "opt.dropped zero 310\nopt.dropped zero 310\nopt.dropped text 55\n\
                    opt.dropped text 902\nopt.dropped once 71\nopt.dropped zeros 1\n\
                    opt.dropped texts 2\nopt.dropped onces 3\n";
        assert_eq!(
            dropped_report(Some(&capture(text, 0)), true).as_deref(),
            Some(
                "native: rewrites of loops dropped: rows 0, fill 0, keep 0, test 0, turn 0, kern 0, \
                 zero 1, columns 0, home 0, slot 0, move 0, form 0, call 0, text 2, once 1, other 3"
            )
        );
    }

    #[test]
    fn a_text_with_a_missing_part_gives_the_least_number() {
        let cut = capture("opt.level.off shift\n", 7);
        assert_eq!(
            level_report(Some(&cut), false).as_deref(),
            Some("native: functions back at level off: at least 1 (shift)")
        );
        assert_eq!(
            level_report(None, true).as_deref(),
            Some("native: functions back at level off: at least 0")
        );
    }
}
