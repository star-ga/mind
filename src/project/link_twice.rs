// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The text of a link that fails because two files of the program give out one function. The linker
//! names two objects; the text names the function, both files and what to write.
//!
//! It is made behind the failure and from the words of the linker, so no program that links is
//! refused by it.

use std::cell::RefCell;
use std::path::{Path, PathBuf};

use crate::ast::Node;

thread_local! {
    /// The files of the program that is built.
    static FILES: RefCell<Vec<PathBuf>> = const { RefCell::new(Vec::new()) };
}

/// The build links an object of each of `files`.
pub(in crate::project) fn note<'a>(files: impl Iterator<Item = &'a Path>) {
    FILES.with(|all| *all.borrow_mut() = files.map(Path::to_path_buf).collect());
}

/// The name behind "multiple definition of" (GNU) or "duplicate symbol" (LLVM, Apple) in `line`.
fn twice(line: &str) -> Option<&str> {
    let of = |words: &str| line.split_once(words).map(|(_, rest)| rest);
    let rest = of("multiple definition of").or_else(|| of("duplicate symbol"))?;
    let part = |c: char| c.is_alphanumeric() || "_.$".contains(c);
    let rest = rest.trim_start_matches(|c| !part(c));
    let name = rest.split(|c| !part(c)).next()?;
    // A function `f` of the program has the symbol `mind.f`, and Apple writes `_` before each one.
    let plain = name.strip_prefix('_').unwrap_or(name);
    Some(plain.strip_prefix("mind.").unwrap_or(name))
}

/// Has the file a function `name` with `pub`?
fn gives_out(file: &Path, name: &str) -> bool {
    fn any(items: &[Node], name: &str) -> bool {
        items.iter().any(|item| match item {
            Node::FnDef(f, _) => f.is_pub && f.name == name,
            Node::Block { stmts, .. } => any(stmts, name),
            _ => false,
        })
    }
    let text = std::fs::read_to_string(file).ok();
    let module = text.and_then(|text| crate::parser::parse(&text).ok());
    module.is_some_and(|module| any(&module.items, name))
}

/// The text for `linker`, the message of a failed link, when two files of the program give out the
/// function that it has twice.
pub(super) fn text(linker: &str) -> Option<String> {
    let mut files = FILES.with(|all| all.borrow().clone());
    files.sort();
    linker.lines().filter_map(twice).find_map(|name| {
        let mut having = files.iter().filter(|file| gives_out(file, name));
        let (one, other) = (having.next()?, having.next()?);
        Some(format!(
            "`{}` and `{}` both give out the function `{name}`, and a program has one function of \
             a name: write another name in one of the two files, or no `pub` where no other file \
             calls it\n{}",
            one.display(),
            other.display(),
            linker.trim_end()
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::twice;

    #[test]
    fn each_linker_says_the_name() {
        let gnu = "ld: a.o: in function `mind.h': x:(.text+0x0): multiple definition of `mind.h'; b.o:x: first defined here";
        assert_eq!(twice(gnu), Some("h"));
        assert_eq!(
            twice("ld.lld: error: duplicate symbol: mind.h_2"),
            Some("h_2")
        );
        assert_eq!(twice("duplicate symbol '_mind.h' in:"), Some("h"));
        assert_eq!(twice("multiple definition of `_own'"), Some("_own"));
        assert_eq!(twice("undefined reference to `mind.h'"), None);
        assert_eq!(twice("duplicate symbol"), Some(""));
    }
}
