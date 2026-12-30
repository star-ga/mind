// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the host adds to a refusal of the native compiler.
//!
//! The compiler reads one text without the names of its files. Its refusal gives the line of that
//! text, and for a form that it has no name for it says `unsupported construct` and no more. The host
//! has the file, the lines that it put in front, and the tree of the program.

use super::admission::{function_and_place, lane_refusal};
use crate::ast::{Module, Node};
use crate::ir::native_lane_profile::LaneProfileRejection;
use crate::project::toolchain_pin::MLIR_SELECTION_HINT;

const NO_REASON: &str = "error[backend-native]: unsupported construct";

/// The program as its user knows it.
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
        let form = no_reason.then(self.form).flatten();
        let form = form.map(|r| {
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
                "  `{name}` is called{} of the composed user image.\n",
                function_and_place(self.ast, self.text, at)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refusal_names_the_line_of_the_text_of_the_user() {
        let said = "error[native-lane]: (k) in fn `f` at line 10, column 12 of the composed user image.\n\
                    error[native-lane]: (k) at line 10, column 12 in the std region.\n";
        let own = "error[native-lane]: (k) in fn `f` at line 9, column 12 of the composed user image.\n\
                   error[native-lane]: (k) at line 10, column 12 in the std region.\n";
        assert_eq!(own_lines(said.as_bytes(), 1), own.as_bytes());
        assert_eq!(own_lines(said.as_bytes(), 0), said.as_bytes());
    }

    const TEXT: &str = "extern \"C\" { fn nap(n: i32) -> i32; }\n\
                        fn f(n: i32) -> i64 {\n    return nap(n) as i64;\n}\n\
                        fn main() -> i64 {\n    return f(1) + nap(2) as i64;\n}\n";

    fn lines(said: &str, form: Option<(&'static str, usize)>) -> String {
        let ast = crate::parser::parse(TEXT).expect(TEXT);
        let form = || {
            form.map(|(construct, at)| LaneProfileRejection {
                construct,
                at: Some(at),
                function: Some("f".to_string()),
                seed_module: None,
            })
        };
        let program = Program {
            path: "a.mind",
            text: TEXT,
            ast: &ast,
            added: 1,
            form: &form,
        };
        let lines = program.lines(said);
        let end = format!("  The program is `a.mind`. {MLIR_SELECTION_HINT}");
        lines.strip_suffix(&end).expect(&lines).to_string()
    }

    // Mutants: the last call in place of the first one; each key asks for a call.
    #[test]
    fn a_refused_c_function_is_told_with_its_first_call() {
        let said = |name: &str, key: &str| {
            let head = "error[native-lane]: the program is outside candidate native-lane-v1";
            format!("{head} (lane.{key}) at line 2, column 17 of the image. Symbol `{name}`. No.\n")
        };
        assert_eq!(
            lines(&said("nap", "extern.unknown_symbol"), None),
            "  `nap` is called in fn `f` at line 3, column 12 of the composed user image.\n"
        );
        assert_eq!(
            lines(&said("rest", "extern.arity"), None),
            "  No function of the program calls `rest`.\n"
        );
        assert_eq!(lines(&said("nap", "call.unknown"), None), "");
    }

    // Mutant: the form is told for each refusal.
    #[test]
    fn a_refusal_without_a_reason_gets_the_form_that_the_types_show() {
        let form = Some(("lane.type.int_width", 67));
        let told = "error[backend-native]: `a.mind` is outside candidate native-lane-v1 \
                    (lane.type.int_width) in fn `f` at line 3, column 8 of the composed user image. \
                    No artifact written.\n";
        assert_eq!(lines(&format!("{NO_REASON}\n"), form), told);
        assert_eq!(lines(&format!("{NO_REASON}\n"), None), "");
        assert_eq!(lines("error[native-lane]: (lane.type.named)\n", form), "");
    }
}
