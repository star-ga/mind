// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a build says of its std modules and of the optimiser behind the line that it wrote its file:
//! without `--verbose`, and with it. The record of a build holds both, so a build that keeps its file
//! says the same.

#[derive(Debug, PartialEq)]
pub(super) struct Reports([String; 2]);

impl Reports {
    /// The lines of all `parts`, in their order. A part gives its line for a build with `verbose` or
    /// for one without.
    pub(super) fn of(parts: &[&dyn Fn(bool) -> Option<String>]) -> Self {
        Self([false, true].map(|verbose| {
            let lines = parts.iter().filter_map(|part| part(verbose));
            lines.collect::<Vec<_>>().join("\n")
        }))
    }

    pub(super) fn say(&self, verbose: bool) {
        let text = &self.0[usize::from(verbose)];
        if !text.is_empty() {
            eprintln!("{text}");
        }
    }

    /// Both in one text: each line has the number of its report in front.
    pub(super) fn text(&self) -> String {
        let lines = |(at, report): (usize, &String)| {
            let line = |line| format!("{at} {line}\n");
            report.lines().map(line).collect::<String>()
        };
        self.0.iter().enumerate().map(lines).collect()
    }

    /// The reports that [`Self::text`] wrote.
    pub(super) fn of_text(text: &str) -> Self {
        Self(["0 ", "1 "].map(|at| {
            let lines = text.lines().filter_map(|line| line.strip_prefix(at));
            lines.collect::<Vec<_>>().join("\n")
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Mutants: the reports in the other order; a line of one kind of build counts for both.
    #[test]
    fn a_text_gives_back_the_report_of_each_kind_of_build() {
        let always = |_| Some("lost: 1 (shift)".to_string());
        let numbers = |verbose: bool| verbose.then(|| "dropped: 0 1 2".to_string());
        let both = Reports::of(&[&always, &numbers, &|_| None]);
        assert_eq!(
            both.0,
            ["lost: 1 (shift)", "lost: 1 (shift)\ndropped: 0 1 2"].map(String::from)
        );
        let quiet = Reports::of(&[&numbers]);
        assert_eq!(quiet.0, ["", "dropped: 0 1 2"].map(String::from));
        for reports in [both, quiet] {
            assert_eq!(Reports::of_text(&reports.text()), reports);
        }
    }
}
