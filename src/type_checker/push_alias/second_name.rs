// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Two names of one text or map: `let before = s;` copies nothing, so a push into `s` changes
//! what `before` reads. Also the functions of the file that push into a parameter: a call of
//! one changes the argument as the push itself does. Such a function of another file, a method
//! that pushes into a field, and a text that a list or a record holds are not seen.

use std::collections::{BTreeMap, BTreeSet};

use super::parts::{Open, path};
use super::strict::{Changing, changes_first};
use crate::ast::{FnDefData, Module, Node, TypeAnn};
use crate::type_checker::nerve_walk;
use crate::type_checker::slice_abi::std_callee;

/// The paths that share one value: each path has the number of its group.
#[derive(Default)]
pub(super) struct Same {
    group: BTreeMap<String, usize>,
    paths: BTreeMap<usize, BTreeSet<String>>,
    /// Each path that got another group, with the one that it had.
    changes: Vec<(String, Option<usize>)>,
    steps: Vec<Step>,
    groups: usize,
}

/// The first name got the value that the second one has.
pub(super) type Join = (String, String);

/// What was done with a name: it got the value of the second one, or a new value (`None`).
pub(super) type Step = (String, Option<String>);

impl Same {
    /// `name` gets the value that `of` has.
    pub(super) fn add(&mut self, name: &str, of: &str) {
        if name == of {
            return;
        }
        let group = self.group.get(of).copied().unwrap_or_else(|| {
            self.groups += 1;
            self.groups
        });
        self.put(of, Some(group));
        self.put(name, Some(group));
        self.steps.push((name.to_string(), Some(of.to_string())));
    }

    /// `name` has a new value: it shares nothing any more, and no part of it does.
    pub(super) fn forget(&mut self, name: &str) {
        let under = format!("{name}.");
        let parts = self.group.range(under.clone()..);
        let parts = parts.take_while(|(path, _)| path.starts_with(&under));
        let mut gone: Vec<String> = parts.map(|(path, _)| path.clone()).collect();
        gone.push(name.to_string());
        gone.iter().for_each(|path| self.put(path, None));
        self.steps.push((name.to_string(), None));
    }

    pub(super) fn others<'a>(&'a self, path: &'a str) -> impl Iterator<Item = &'a String> {
        let group = self.group.get(path).and_then(|group| self.paths.get(group));
        let all = group.into_iter().flatten();
        all.filter(move |other| *other != path)
    }

    /// How often a name was changed and how many steps were done.
    pub(super) fn mark(&self) -> (usize, usize) {
        (self.changes.len(), self.steps.len())
    }

    /// Put back what was there at `mark`. The result is what was done since.
    pub(super) fn undo(&mut self, mark: (usize, usize)) -> Vec<Step> {
        while self.changes.len() > mark.0 {
            if let Some((path, group)) = self.changes.pop() {
                self.set(&path, group);
            }
        }
        self.steps.split_off(mark.1)
    }

    /// Do the steps of a way again, behind the branch that it is a part of.
    pub(super) fn redo(&mut self, steps: Vec<Step>) {
        for (name, of) in steps {
            match of {
                Some(of) => self.add(&name, &of),
                None => self.forget(&name),
            }
        }
    }

    /// Were two names joined since the step `from`?
    pub(super) fn joined_since(&self, from: usize) -> bool {
        self.steps[from..].iter().any(|(_, of)| of.is_some())
    }

    /// The joins since the step `from` that hold here, under names that are not in `hidden`: a
    /// jump takes them where it goes, and the names of `hidden` are not seen there.
    pub(super) fn held(&self, from: usize, hidden: &BTreeSet<String>) -> Vec<Join> {
        let seen = |path: &str| !hidden.contains(path.split('.').next().unwrap_or_default());
        let mates = |path: &str| {
            let group = self.group.get(path).and_then(|group| self.paths.get(group));
            group.into_iter().flatten()
        };
        // A path that is seen there and has the value of `path`, but is not `but`.
        let stands = |path: &str, but: &str| {
            if seen(path) && path != but {
                return Some(path.to_string());
            }
            let mut others = mates(path);
            let found = others.find(|o| o.as_str() != path && o.as_str() != but && seen(o));
            found.cloned()
        };
        let joins = self.steps[from..].iter().filter_map(|(name, of)| {
            let of = of.as_ref()?;
            // The name can have another value by now than the one that it got.
            let of = match mates(name).any(|other| other == of) {
                true => of,
                false => mates(name).find(|other| *other != name)?,
            };
            let name = stands(name, "")?;
            let of = stands(of, &name)?;
            Some((name, of))
        });
        joins.collect()
    }

    fn put(&mut self, path: &str, group: Option<usize>) {
        let had = self.group.get(path).copied();
        if had != group {
            self.changes.push((path.to_string(), had));
            self.set(path, group);
        }
    }

    fn set(&mut self, path: &str, group: Option<usize>) {
        let had = match group {
            Some(group) => {
                let paths = self.paths.entry(group).or_default();
                paths.insert(path.to_string());
                self.group.insert(path.to_string(), group)
            }
            None => self.group.remove(path),
        };
        let other = had.filter(|had| Some(*had) != group);
        if let Some(paths) = other.and_then(|had| self.paths.get_mut(&had)) {
            paths.remove(path);
        }
    }
}

/// What a push changes in place: the path of the variable and the word for its value.
pub(super) struct Changed {
    pub(super) path: String,
    word: &'static str,
    by: Option<String>,
}

impl Changed {
    /// Does the call give back the text that it changed? A function of the file can give another.
    pub(super) fn gives_it_back(&self) -> bool {
        self.by.is_none()
    }

    /// The way out: a copy that is made before the push.
    fn copy(&self) -> String {
        let path = &self.path;
        match self.word {
            "text" => format!("write string_slice({path}, 0, string_len({path})) for a copy"),
            word => format!("both names mean one {word}"),
        }
    }

    /// The push as one that is open on the path itself: the result went to another place.
    pub(super) fn open(&self, node: &Node) -> Open {
        let by = self.by.as_ref();
        let by = by.map_or_else(String::new, |name| format!("`{name}` "));
        self.at(
            node,
            &self.path,
            format!("{by}changes `{}` itself; {}", self.path, self.copy()),
        )
    }

    /// The push as one that is open on `other`, another name of the value.
    pub(super) fn open_on(&self, node: &Node, other: &str) -> Open {
        let (path, word) = (&self.path, self.word);
        let text = format!(
            "changes `{path}` itself, and `{other}` is the same {word}; {}",
            self.copy()
        );
        self.at(node, other, text)
    }

    fn at(&self, node: &Node, path: &str, message: String) -> Open {
        let span = node.span();
        Open {
            path: path.to_string(),
            at: (span.start(), span.end()),
            message,
        }
    }
}

/// What `node` changes: a push of std into a text or a map, as a call or as a method, or the
/// call of a function of `changing`. The lists were shared by their names before, too.
pub(super) fn changed(own: &BTreeSet<String>, changing: &Changing, node: &Node) -> Option<Changed> {
    match node {
        Node::Paren(inner, _) => changed(own, changing, inner),
        Node::Call { callee, args, span } => {
            if let Some((at, word)) = changing.by.get(callee) {
                return Some(Changed {
                    path: path(args.get(*at)?)?,
                    word,
                    by: Some(callee.clone()),
                });
            }
            let word = pushes(callee, changing.strict)?;
            if own.contains(callee) || !(changing.strict || std_callee(callee, *span)) {
                return None;
            }
            Some(Changed {
                path: path(args.first()?)?,
                word,
                by: None,
            })
        }
        Node::MethodCall {
            receiver, method, ..
        } => {
            let word = match method.as_str() {
                "push_byte" | "push_str" | "push_i64" => "text",
                "insert" => "map",
                _ => return None,
            };
            // A function of the program can be the one that the method means.
            let of_program = |name: &String| {
                let start = name.strip_suffix(method.as_str());
                start.is_some_and(|start| start.ends_with('_'))
            };
            if own.iter().any(of_program) {
                return None;
            }
            Some(Changed {
                path: path(receiver)?,
                word,
                by: None,
            })
        }
        _ => None,
    }
}

/// The word for the value that a function of std changes in place.
fn pushes(callee: &str, strict: bool) -> Option<&'static str> {
    match callee {
        "string_push_byte" | "string_push_str" | "string_push_i64" => Some("text"),
        "map_insert" | "map_insert_str" => Some("map"),
        _ => (strict && changes_first(callee)).then_some("list"),
    }
}

/// The functions of `module` that push into a parameter.
pub(super) fn changing(module: &Module, own: &BTreeSet<String>, strict: bool) -> Changing {
    let mut found = Changing::empty(strict);
    // A call that hands a parameter on: the caller, its parameter, the callee and the place.
    let mut handed = Vec::new();
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| {
            if let Node::FnDef(fd, _) = node {
                parameters(fd, own, &mut found, &mut handed);
            }
        });
    }
    loop {
        let more = handed.iter().filter(|(caller, _, callee, at)| {
            let taken = found.argument(callee) == Some(*at);
            !found.by.contains_key(caller) && taken
        });
        let more = more.map(|(name, at, callee, _)| (name.clone(), (*at, found.by[callee].1)));
        let more: Vec<_> = more.collect();
        if more.is_empty() {
            let second = handed.iter().any(|(caller, param, callee, at)| {
                found.argument(callee) == Some(*at) && found.argument(caller) != Some(*param)
            });
            found.twice = found.twice.or((strict && second).then_some(0));
            return found;
        }
        found.by.extend(more);
    }
}

type Handed = (String, usize, String, usize);

/// The word for a value of the type `ty` that a push changes in place.
fn shared(ty: &TypeAnn, strict: bool) -> Option<&'static str> {
    match ty {
        TypeAnn::Named(name) if strict && matches!(name.as_str(), "Vec" | "Args") => Some("list"),
        TypeAnn::Named(name) if matches!(name.as_str(), "String" | "string") => Some("text"),
        TypeAnn::Named(name) if !strict && name == "bytes" => Some("text"),
        TypeAnn::Named(name) if name == "Map" => Some("map"),
        TypeAnn::Generic { name, .. } if name == "map" => Some("map"),
        _ => None,
    }
}

/// Note in `found` that `fd` pushes into a parameter, and in `handed` where it gives one on.
fn parameters(
    fd: &FnDefData,
    own: &BTreeSet<String>,
    found: &mut Changing,
    handed: &mut Vec<Handed>,
) {
    for (at, param) in fd.params.iter().enumerate() {
        let Some(word) = shared(&param.ty, found.strict) else {
            continue;
        };
        let mut names = BTreeSet::from([param.name.clone()]);
        for stmt in &fd.body {
            // Which push of a nested statement stands behind a new value is not followed.
            nerve_walk::walk(stmt, &mut |node| {
                if !std::ptr::eq(node, stmt) {
                    renewed(node, own, &names, found.strict)
                        .into_iter()
                        .for_each(|name| {
                            names.remove(&name);
                        });
                }
            });
            let mut pushed = false;
            nerve_walk::walk(stmt, &mut |node| {
                pushed |= pushes_into(node, own, &names, found.strict);
                if let Node::Call { callee, args, .. } = node {
                    let given = |arg: &Node| path(arg).is_some_and(|path| names.contains(&path));
                    let places = args.iter().enumerate().filter(|(_, arg)| given(arg));
                    if own.contains(callee) {
                        handed.extend(
                            places.map(|(place, _)| (fd.name.clone(), at, callee.clone(), place)),
                        );
                    }
                }
            });
            if pushed {
                if found.by.contains_key(&fd.name) {
                    found.twice = Some(stmt.span().start());
                    return;
                }
                found.by.insert(fd.name.clone(), (at, word));
                if !found.strict {
                    return;
                }
                break;
            }
            if let Some(name) = renewed(stmt, own, &names, found.strict) {
                names.remove(&name);
            } else if let Node::Let { name, value, .. } | Node::Assign { name, value, .. } = stmt {
                if path(value).is_some_and(|path| names.contains(&path)) {
                    names.insert(name.clone());
                }
            }
        }
    }
}

fn pushes_into(
    node: &Node,
    own: &BTreeSet<String>,
    names: &BTreeSet<String>,
    strict: bool,
) -> bool {
    let change = changed(own, &Changing::empty(strict), node);
    change.is_some_and(|change| names.contains(&change.path))
}

/// The one of `names` that `node` gives another value than the text of the parameter.
fn renewed(
    node: &Node,
    own: &BTreeSet<String>,
    names: &BTreeSet<String>,
    strict: bool,
) -> Option<String> {
    let (Node::Let { name, value, .. } | Node::Assign { name, value, .. }) = node else {
        return None;
    };
    let same = path(value).is_some_and(|path| names.contains(&path));
    let keeps = same || pushes_into(value, own, names, strict);
    (names.contains(name) && !keeps).then(|| name.clone())
}
