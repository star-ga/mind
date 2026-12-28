// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The names of a file that are written with their module, `limits.f`.
//!
//! The parser folds such a name to `f` and notes `limits` by the span. The written module alone
//! says what the name is; `f` may also be a function of the file or of another module.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

mod bare_constants;
mod root_constants;

use super::Member;
use crate::ast::{Literal, Module, Node, Pattern, Span};
use crate::diagnostics::Diagnostic;
use crate::pipeline::MATERIALIZATION_REFUSAL_CODE;
use crate::project::module_table::members::{Behind, Members, behind, of_import};
use crate::type_checker::nerve_walk::walk;
use crate::type_checker::resolve::closure_names::is_environment;
use crate::type_checker::resolve::{FN_VALUE_CALL_CODE, UNKNOWN_CALL_CODE, UNKNOWN_IDENT_CODE};
use crate::type_checker::{FN_AS_VALUE_CODE, diag_from_span};

#[derive(Default)]
struct Written {
    /// The last name of an import, its alias and its whole path -> the paths that it stands for.
    imports: BTreeMap<String, Vec<String>>,
    /// The start and the end of a folded name -> the module as it is written.
    names: BTreeMap<(usize, usize), String>,
    /// The constants of the file.
    constants: BTreeSet<String>,
    /// The place of the value of each constant.
    values: Vec<Span>,
    /// The enums of the file with each variant.
    variants: BTreeSet<(String, String)>,
    /// The functions of the file, its `extern "C"` declarations, its closures and its types.
    own: BTreeSet<(String, Member)>,
    path: Option<String>,
    /// The names that the file binds, where it imports `main`.
    bound: root_constants::Bound,
    /// What each written module gives, read at the first question.
    members: RefCell<BTreeMap<String, Rc<Members>>>,
    /// The names behind each written module (`behind`), read at the first miss.
    behind: RefCell<BTreeMap<String, Behind>>,
}

thread_local! {
    static FILE: RefCell<Rc<Written>> = RefCell::default();
}

/// Holds the written names of one file; the outer file comes back on drop.
pub(in crate::type_checker) struct Scope(Rc<Written>);

impl Scope {
    pub(in crate::type_checker) fn install(module: &Module, path: Option<&str>) -> Self {
        let mut file = Written::of(module);
        file.path = path.map(str::to_string);
        let file = Rc::new(file);
        Self(FILE.with(|cell| cell.replace(file)))
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        FILE.with(|cell| cell.replace(std::mem::take(&mut self.0)));
    }
}

/// Does the module that `name` at `span` is written with give a `kind` of that name? `None` for a
/// name that is written with no module.
pub(super) fn gives(span: Span, name: &str, kind: Member) -> Option<bool> {
    let file = FILE.with(|cell| cell.borrow().clone());
    let qualifier = file.names.get(&(span.start(), span.end()))?;
    let root = || kind == Member::Constant && file.root_constant(qualifier, name, span);
    Some(file.has(qualifier, name, kind) || root())
}

/// Does an import of the installed file give a `kind` of the bare name `name`?
pub(super) fn imported(name: &str, kind: Member) -> bool {
    let file = FILE.with(|cell| cell.borrow().clone());
    file.imports.keys().any(|path| file.has(path, name, kind))
}

impl Written {
    fn of(module: &Module) -> Self {
        let mut out = Self::default();
        for item in &module.items {
            walk(item, &mut |node| match node {
                Node::Import { path, alias, .. } => {
                    let whole = path.join(".");
                    for name in [Some(&whole), path.last(), alias.as_ref()] {
                        let Some(name) = name else { continue };
                        out.imports
                            .entry(name.clone())
                            .or_default()
                            .push(whole.clone());
                    }
                }
                Node::Const { name, value, .. } => {
                    out.constants.insert(name.clone());
                    out.values.push(value.span());
                }
                Node::EnumDef { name, variants, .. } => {
                    out.own.insert((name.clone(), Member::Type));
                    let pairs = variants.iter().map(|v| (name.clone(), v.name.clone()));
                    out.variants.extend(pairs);
                }
                Node::FnDef(fd, _) => {
                    out.own.insert((fd.name.clone(), Member::Function));
                }
                Node::Let { name, value, .. } if is_environment(value) => {
                    out.own.insert((name.clone(), Member::Function));
                }
                Node::ExternBlock { fns, .. } => {
                    let names = fns.iter().map(|f| (f.name.clone(), Member::Function));
                    out.own.extend(names);
                }
                Node::StructDef { name, .. } | Node::TypeAlias { name, .. } => {
                    out.own.insert((name.clone(), Member::Type));
                }
                _ => {}
            });
        }
        let names = module.spelling.call_qualifiers.iter();
        out.names = names
            .map(|(span, module)| ((span.start(), span.end()), module.replace("::", ".")))
            .collect();
        if out.imports.values().flatten().any(|path| path == "main") {
            out.bound = root_constants::Bound::of(module);
        }
        out
    }

    /// The module and the type of a name that keeps its path: `limits.S { .. }`, `limits::E::A`,
    /// and `limits.E.A`, which the parser folds to `E::A` behind the noted `limits.E`.
    fn type_of_path(&self, name: &str, at: (usize, usize)) -> Option<(String, String)> {
        if !name.contains(['.', ':']) {
            return None;
        }
        let path = name.replace("::", ".");
        let (head, rest) = path.split_once('.')?;
        if let Some((_, qualifier)) = self.names.range((at.0, 0)..at).next_back() {
            return Some((qualifier.clone(), head.to_string()));
        }
        // `Shape.Dot` is the variant of an enum `Shape`, also in a module of that name.
        let known = || crate::ir::with_global_enums(|g| g.names.iter().any(|name| name == head));
        let is_enum = self.imports.contains_key(head) && self.has(head, head, Member::Type);
        let ends = path.match_indices('.').map(|(end, _)| end);
        let end = ends
            .filter(|end| self.imports.contains_key(&path[..*end]))
            .last()?;
        let member = path[end + 1..].split('.').next().unwrap_or(rest);
        (end > head.len() || !(is_enum || known()))
            .then(|| (path[..end].to_string(), member.to_string()))
    }

    fn has(&self, qualifier: &str, name: &str, kind: Member) -> bool {
        let mut known = self.members.borrow_mut();
        let members = known.entry(qualifier.to_string()).or_insert_with(|| {
            let paths = self.paths(qualifier);
            Rc::new(paths.iter().flat_map(|path| of_import(path)).collect())
        });
        let plain = || {
            self.behind(qualifier, name, kind)
                .is_some_and(|(_, only)| only)
        };
        members.contains(&(name.to_string(), kind)) || plain()
    }

    /// The paths that a written module stands for.
    fn paths(&self, qualifier: &str) -> Vec<String> {
        let known = self.imports.get(qualifier).cloned();
        known.unwrap_or_else(|| vec![qualifier.to_string()])
    }

    /// `mid.g` where `mid` imports the module of `g` without `pub`: that module, and whether its
    /// `g` is the only one that can answer, for lowering has the bare `g`.
    fn behind(&self, qualifier: &str, name: &str, kind: Member) -> Option<(String, bool)> {
        let name = (name.to_string(), kind);
        let mut known = self.behind.borrow_mut();
        let found = known.entry(qualifier.to_string()).or_insert_with(|| {
            let paths = self.paths(qualifier);
            let all = paths.iter().map(|path| behind(path, self.path.as_deref()));
            all.flatten().collect()
        });
        let (owner, only) = found.get(&name).cloned()?;
        Some((owner, only && !self.own.contains(&name)))
    }

    /// Is `qualifier.name` a function that the compiler makes (`number_fns::of_std`), and is the
    /// bare name, which lowering has, one of this file or of another module of the program?
    fn answered_by_program(&self, qualifier: &str, name: &str) -> bool {
        let made = |path: &String| crate::number_fns::of_std::gives(path, name);
        let paths = self.paths(qualifier);
        !paths.is_empty()
            && paths.iter().all(made)
            && (self.own.contains(&(name.to_string(), Member::Function))
                || crate::number_fns::of_std::seen(name) == Some(false))
    }

    /// Does `at` lie in the value of a constant of the file?
    fn in_a_value(&self, at: Span) -> bool {
        (self.values.iter()).any(|v| v.start() <= at.start() && at.end() <= v.end())
    }

    /// Does `qualifier` stand for `import main;`, and no module of the program has that path?
    fn is_root(&self, qualifier: &str) -> bool {
        let is_main = |paths: &Vec<String>| paths.iter().all(|path| path == "main");
        self.imports.get(qualifier).is_some_and(is_main) && of_import("main").is_empty()
    }

    /// `main.f()` after `import main;`: `main` is the root file, which the table has as `crate`.
    /// Lowering has the bare `f`, so a function or constant of this file answers in no case. The
    /// value of a constant is lowered where it is read, so a call in one stays refused.
    fn root_gives(&self, qualifier: &str, name: &str, at: Span) -> bool {
        let mine = self.own.contains(&(name.to_string(), Member::Function))
            || self.constants.contains(name)
            || self.in_a_value(at);
        if mine || !self.is_root(qualifier) {
            return false;
        }
        // Only a function that the root file itself has, and whose end gives its result. Of one
        // that it passes on, of an `extern` one, or where the table has no root, no later check
        // would know the function.
        crate::project::active_module_table::with(|table| {
            table.is_some_and(|table| {
                let root = table.get("crate");
                root.is_some_and(|root| root.exported_fns.iter().any(|f| f.name == name))
                    && !table.ends_unread("crate", name, true)
            })
        })
    }
}

/// Refuse each name of the installed file whose written module does not give it: E6009 for a
/// constant that the file has too, E2037 for a function that stands for a value, else E2002.
pub(in crate::type_checker) fn check(
    module: &Module,
    src: &str,
    path: Option<&str>,
    errors: &mut Vec<Diagnostic>,
) {
    let file = FILE.with(|cell| cell.borrow().clone());
    if file.imports.is_empty() && file.names.is_empty() {
        return;
    }
    let mut receivers = BTreeSet::new();
    for item in &module.items {
        bare_constants::check(&file, item, src, path, errors);
        walk(item, &mut |node| {
            let found = match node {
                // `tensor.zeros` is the whole name of a builtin, `std.math.abs` that of a function.
                Node::Call { callee, span, .. }
                    if !callee.starts_with("tensor.")
                        && (!callee.contains('.') || crate::number_fns::find(callee).is_none()) =>
                {
                    file.fault(callee, *span, Member::Function, false)
                }
                Node::Lit(Literal::Ident(name), span) => {
                    let receiver = receivers.contains(&(span.start(), span.end()));
                    file.fault(name, *span, Member::Constant, receiver)
                }
                Node::StructLit { name, span, .. } => file.fault(name, *span, Member::Type, false),
                Node::MethodCall { receiver, .. } | Node::FieldAccess { receiver, .. } => {
                    receivers.insert((receiver.span().start(), receiver.span().end()));
                    None
                }
                Node::Match { arms, .. } => {
                    let mut arms = arms.iter();
                    arms.find_map(|arm| Some((file.constant_in(&arm.pattern)?, arm.span)))
                        .map(|(text, span)| (text, span, UNKNOWN_IDENT_CODE))
                }
                _ => None,
            };
            if let Some((text, span, code)) = found {
                report(diag_from_span(src, path, text, span, code), errors);
            }
        });
    }
}

/// Add `new`, but where the bare name has a report already that one stays. The place of `a[i] += 1`
/// is in the tree two times. A function of the bare name is not meant where the written module does
/// not have the name: that report gives way.
fn report(new: Diagnostic, errors: &mut Vec<Diagnostic>) {
    const BARE: [&str; 4] = [
        UNKNOWN_IDENT_CODE,
        UNKNOWN_CALL_CODE,
        FN_VALUE_CALL_CODE,
        FN_AS_VALUE_CODE,
    ];
    let at = |e: &Diagnostic| e.span.as_ref().map(|s| (s.line, s.column, s.length));
    let bare = |e: &Diagnostic| at(e) == at(&new) && e.code == FN_AS_VALUE_CODE;
    let gives_way = match new.code == UNKNOWN_IDENT_CODE {
        true => errors.iter().position(bare),
        false => None,
    };
    let known =
        |e: &Diagnostic| at(e) == at(&new) && (BARE.contains(&e.code) || e.code == new.code);
    if let Some(old) = gives_way {
        errors[old] = new;
    } else if !errors.iter().any(known) {
        errors.push(new);
    }
}

impl Written {
    /// The fault of `name` at `span` where a `kind` must stand. The receiver of `limits.E.A` is a
    /// type; a function has no fields, and lowering would read those of a constant of the file.
    fn fault(
        &self,
        name: &str,
        span: Span,
        kind: Member,
        receiver: bool,
    ) -> Option<(String, Span, &'static str)> {
        let at = (span.start(), span.end());
        let (module, name, kind) = match self.names.get(&at) {
            Some(module) => (module.clone(), name.to_string(), kind),
            None => {
                let (module, name) = self.type_of_path(name, at)?;
                (module, name, Member::Type)
            }
        };
        let has = |kind| self.has(&module, &name, kind);
        let own = self.constants.contains(&name);
        if kind == Member::Function && self.answered_by_program(&module, &name) {
            let why = "a function of the program with that name would answer; give it another name";
            let text = format!("`{module}.{name}` is a function of std, and {why}");
            return Some((text, span, UNKNOWN_IDENT_CODE));
        }
        if has(kind) || (receiver && has(Member::Type) && !own) {
            return None;
        }
        if kind == Member::Function && self.root_gives(&module, &name, span)
            || kind == Member::Constant && self.root_constant(&module, &name, span)
        {
            return None;
        }
        let behind = self.behind(&module, &name, kind);
        let (bare, name) = (&name, format!("{module}.{name}"));
        Some(match kind {
            Member::Constant if has(Member::Function) => {
                let why = "first-class functions are not yet supported";
                let text = format!("`{name}` is a function, not a value: {why}");
                (text, span, FN_AS_VALUE_CODE)
            }
            Member::Constant if own => {
                let text = format!("`{name}`: {}", super::NOT_EXPORTED);
                (text, span, MATERIALIZATION_REFUSAL_CODE)
            }
            _ => {
                let why = match behind {
                    Some((owner, _)) if kind == Member::Constant => format!(
                        "`{module}` does not export it; write `pub import {owner};` in `{module}`, \
                         or import `{owner}` and write `{owner}.{bare}`"
                    ),
                    // With `pub` lowering could still read the layout of the other type.
                    Some((owner, _)) => {
                        let give = format!("write `pub import {owner};` in `{module}`, or ");
                        let give = if kind == Member::Type { "" } else { &give };
                        format!(
                            "another `{bare}` could answer; {give}import `{owner}` and write `{owner}.{bare}`"
                        )
                    }
                    None => "the module does not have it or does not export it".to_string(),
                };
                let text = format!("unknown identifier `{name}`: {why}");
                (text, span, UNKNOWN_IDENT_CODE)
            }
        })
    }

    /// `limits.K => ..` compares nothing: a name in a pattern is a new one, so each value matches.
    fn constant_in(&self, pattern: &Pattern) -> Option<String> {
        match pattern {
            Pattern::Ident(name) => {
                let (module, member) = self.type_of_path(name, (0, 0))?;
                (*name == format!("{module}.{member}")).then(|| {
                    format!("`{name}` cannot stand in a pattern: compare it in a guard, `x if x == {name}`")
                })
            }
            Pattern::Tuple(parts) | Pattern::EnumVariant { args: parts, .. } => {
                parts.iter().find_map(|part| self.constant_in(part))
            }
            Pattern::EnumStruct { fields, .. } => {
                fields.iter().find_map(|(_, part)| self.constant_in(part))
            }
            Pattern::Literal(_) | Pattern::Wildcard => None,
        }
    }
}
