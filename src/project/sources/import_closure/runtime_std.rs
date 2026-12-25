// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! `std.vec`, `std.map` and `std.string` are provided by the runtime support, whose functions
//! grow their argument in place; the MIND text of those modules gives a new value instead. So a
//! project file takes the place of one only when the program takes a name that the file defines
//! in another way, and never under a program that relies on the growth in place.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{Module, Node};
use crate::type_checker::nerve_walk::walk;

/// The modules that the runtime support of every build provides.
pub(super) const PROVIDED: [&str; 3] = ["vec", "map", "string"];

/// The calls, as methods or as statements, that need the growth in place.
const METHODS: [&str; 3] = ["push", "insert", "push_byte"];
const CALLS: [&str; 3] = ["vec_push", "map_insert", "string_push_byte"];

/// The code of `text`: without comments, each run of white space one space, no empty line.
fn code(text: &str) -> String {
    let mut out = String::new();
    for line in text.lines() {
        let mut quoted = false;
        let mut escaped = false;
        let mut end = line.len();
        for (at, ch) in line.char_indices() {
            if quoted {
                quoted = escaped || ch != '"';
                escaped = !escaped && ch == '\\';
            } else if ch == '"' {
                quoted = true;
            } else if line[at..].starts_with("//") {
                end = at;
                break;
            }
        }
        let words: Vec<&str> = line[..end].split_whitespace().collect();
        if !words.is_empty() {
            out.push_str(&words.join(" "));
            out.push('\n');
        }
    }
    out
}

/// The items of `code`: each starts on a line outside every brace.
fn items(code: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut depth = 0i64;
    for line in code.lines() {
        if depth == 0 && !line.starts_with(['{', '}', '-', ')']) {
            out.push(String::new());
        }
        if let Some(item) = out.last_mut() {
            item.push_str(line);
            item.push('\n');
        }
        depth += line.matches('{').count() as i64 - line.matches('}').count() as i64;
    }
    out
}

/// The name of a `pub` item.
fn pub_name(item: &str) -> Option<&str> {
    let rest = item.strip_prefix("pub ")?;
    let rest = rest.split_once(' ')?.1;
    rest.split(|ch: char| !(ch.is_alphanumeric() || ch == '_'))
        .next()
}

/// What `ours` defines in another way than `bundled`: the `pub` names, and whether anything
/// without a `pub` name differs. `None` when the two have the same code.
pub(super) fn changes(ours: &str, bundled: &str) -> Option<(BTreeSet<String>, bool)> {
    let (ours, bundled) = (code(ours), code(bundled));
    if ours == bundled {
        return None;
    }
    let mut theirs = BTreeMap::<String, usize>::new();
    for item in items(&bundled) {
        *theirs.entry(item).or_default() += 1;
    }
    let mut names = BTreeSet::new();
    let mut unnamed = false;
    for item in items(&ours) {
        match theirs.get_mut(&item) {
            Some(left) if *left > 0 => *left -= 1,
            _ => match pub_name(&item) {
                Some(name) => {
                    names.insert(name.to_string());
                }
                None => unnamed = true,
            },
        }
    }
    Some((names, unnamed))
}

/// The statement lists of `node`, each with whether its last statement is the value that a
/// function returns.
fn lists<'a>(node: &'a Node, out: &mut Vec<(&'a [Node], bool)>) {
    match node {
        Node::FnDef(fd, _) => out.push((&fd.body, fd.ret_type.is_some())),
        Node::If {
            then_branch,
            else_branch,
            ..
        } => {
            out.push((then_branch, false));
            out.extend(else_branch.iter().map(|stmts| (stmts.as_slice(), false)));
        }
        Node::For { body, .. } | Node::ForEach { body, .. } => out.push((body, false)),
        #[cfg(feature = "std-surface")]
        Node::While { body, .. } | Node::Region { body, .. } => out.push((body, false)),
        Node::Block { stmts, .. } => out.push((stmts, false)),
        _ => {}
    }
}

/// The first call of `modules` that relies on an argument growing in place: a method of the
/// runtime support, or a growing call whose value nothing takes. A function or method that the
/// program declares under such a name is its own.
pub(super) fn grows_in_place(modules: &[Module]) -> Option<&'static str> {
    let items = || modules.iter().flat_map(|module| module.items.iter());
    let mut declared = BTreeSet::new();
    for item in items() {
        walk(item, &mut |node| {
            if let Node::FnDef(fd, _) = node {
                declared.insert(fd.name.clone());
            }
        });
    }
    let own = |name: &&str| !declared.contains(*name);
    let call_of = |node: &Node, names: [&'static str; 3]| {
        let written = match node {
            Node::Call { callee, .. } => callee.rsplit('.').next()?,
            Node::MethodCall { method, .. } => method.as_str(),
            _ => return None,
        };
        names.into_iter().find(|name| *name == written && own(name))
    };
    let mut found = None;
    for item in items() {
        walk(item, &mut |node| {
            if matches!(node, Node::MethodCall { .. }) {
                found = found.or(call_of(node, METHODS));
            }
            let mut inner = Vec::new();
            lists(node, &mut inner);
            for (stmts, gives_value) in inner {
                let discarded = stmts.len().saturating_sub(usize::from(gives_value));
                let calls = stmts.iter().take(discarded);
                let calls = calls.filter(|stmt| matches!(stmt, Node::Call { .. }));
                found = found.or(calls.filter_map(|stmt| call_of(stmt, CALLS)).next());
            }
        });
    }
    found
}

#[cfg(test)]
mod tests {
    use super::{changes, grows_in_place};

    const A: &str = "pub fn a(x: i64) -> i64 {\n    x\n}\nfn h() -> i64 {\n    1\n}\n";

    #[test]
    fn a_comment_is_no_change_and_a_body_is_one() {
        assert_eq!(changes(&format!("// mine\n{A}"), A), None);
        let (names, unnamed) = changes(&A.replace("    x\n", "    x + 1\n"), A).unwrap();
        assert!(names.contains("a") && !unnamed);
        let (names, unnamed) = changes(&A.replace('1', "2"), A).unwrap();
        assert!(names.is_empty() && unnamed);
    }

    #[test]
    fn only_a_parsed_call_of_the_runtime_support_relies_on_growth_in_place() {
        let grows = |text: &str| grows_in_place(&[crate::parser::parse(text).unwrap()]);
        let run = |body: &str| format!("fn f(v: Vec) -> i64 {{\n    {body}\n    return 0;\n}}\n");
        assert_eq!(grows(&run("v.push(1);")), Some("push"));
        assert_eq!(grows(&run("vec_push(v, 1);")), Some("vec_push"));
        assert_eq!(grows(&run("let w: Vec = vec_push(v, 1);")), None);
        assert_eq!(
            grows(&run("let s: str = \"v.push(1)\"; // v.push(2)")),
            None
        );
        let own = format!(
            "fn push(v: Vec, x: i64) -> i64 {{\n    return x;\n}}\n{}",
            run("v.push(1);")
        );
        assert_eq!(grows(&own), None);
    }
}
