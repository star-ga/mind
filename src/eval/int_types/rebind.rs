// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `m.insert(k, v)` and `s.add(x)` as statements, on a place whose type its value gives, and the
//! appends of std (`std_statements`).
//!
//! `map_insert` returns a new header, so the lowering writes the statement as
//! `m = m.insert(k, v)`. `rewrite_collection_mutations` does that for a name with a written type;
//! behind `let mut m = mk()` the insert was lost: a silent wrong value. This pass types the place
//! from its declarations and writes the same assignment. `vec_push` changes its record in place,
//! so a `push` stays as it is, and a method of a struct of the program stays a call.
//!
//! The assignment has the place two times. A part of it that a second reading runs again gets a
//! name: `pick(o).ids.insert(k, v)` is `{ let t = pick(o); t.ids = t.ids.insert(k, v); }`, and
//! `o.ms[next()].insert(k, v)` is `{ let a = o.ms; let i = next(); let m = a[i];
//! m = m.insert(k, v); a[i] = m; }`. An argument may change the map too, so it runs before the
//! map is read: `o.ids.insert(k, put(o))` is `{ let v = put(o); o.ids = o.ids.insert(k, v); }`.
//! An argument may also give the place another map: when that is in doubt (`doubt`) the statement
//! stays as it is, so no program changes its value.

use super::lowering::table;
use super::std_statements::{holds, place_of};
use super::ty::Ty;
use super::{Engine, Typer, elaborate};
use crate::ast::{Literal, Module, Node, Span, TypeAnn};
use crate::eval::callees;
use crate::eval::operand_order::assigned::{moved_by, repeats};
use crate::eval::operand_order::{Names, effects, reads};
use crate::eval::type_aliases::LocalTypeAliases;
use crate::type_checker::nerve_walk::any;

/// The module with one name for a list (`lists`), the meaning of its type names (`own_names`) and
/// these assignments written out; `None` when it has none. The owners come first: the pass
/// reads the types of the fields.
pub(in crate::eval) fn normalize(module: &Module) -> Option<Module> {
    let listed = crate::eval::slice_abi::lists::normalize(module);
    let module = listed.as_ref().unwrap_or(module);
    #[cfg(feature = "cross-module-imports")]
    let owned = crate::eval::type_names::own_names(module);
    #[cfg(not(feature = "cross-module-imports"))]
    let owned = None;
    updates(owned.as_ref().unwrap_or(module))
        .or(owned)
        .or(listed)
}

fn updates(module: &Module) -> Option<Module> {
    if !module.items.iter().any(|item| any(item, &holds)) {
        return None;
    }
    let aliases = LocalTypeAliases::new(&module.items);
    let _active = aliases.install();
    callees::install(module, &aliases);
    let table = table(module);
    elaborate(module, Typer::new(&table, Engine::Updates)).0
}

/// Who reads the value of a node?
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Read {
    /// The code around it.
    Value,
    /// The caller of the function, also of one without a result: the value ends the function.
    Caller,
    Nobody,
}

impl Typer<'_> {
    /// Keep the insert that `node` makes: a statement, or the end of a function.
    pub(super) fn keep_update(&mut self, node: &mut Node, kept: Read) {
        let append = self.is_append(node, kept);
        // With a written type the statement is `p = p.insert(..)` already, with the call's span.
        let typed = !matches!(node, Node::Call { .. } | Node::MethodCall { .. });
        let call = match &mut *node {
            Node::Assign { value, span, .. }
            | Node::FieldAssign { value, span, .. }
            | Node::IndexAssign { value, span, .. }
                if value.span() == *span =>
            {
                &mut **value
            }
            other => other,
        };
        let mut none: [Node; 0] = [];
        let (receiver, args): (&mut Node, &mut [Node]) = match &mut *call {
            // Nothing of the place or of the arguments has to be named: they give no other one.
            Node::Call { args, .. } if append => (place_of(&mut args[0]), &mut none),
            Node::MethodCall { receiver, .. } if append => (place_of(receiver), &mut none),
            Node::MethodCall {
                receiver,
                method,
                args,
                ..
            } if self.engine == Engine::Updates
                && !self.decls.appends_only()
                && self.is_place(receiver)
                && gives_new_header(&self.expr(&mut (**receiver).clone()), method) =>
            {
                (receiver, args)
            }
            _ => return,
        };
        // A variable ends with its function.
        if kept == Read::Caller && matches!(receiver, Node::Lit(..)) {
            return;
        }
        if self.in_doubt(receiver, args) {
            return;
        }
        // The assignment has the place two times, and a call in it must run once: first the parts
        // of the place, then the arguments, and then the map is read.
        let (mut stmts, mut store) = (Vec::new(), None);
        let written: Names = args.iter().flat_map(effects).collect();
        let late = moved_by(receiver, args);
        let moves = |part: &Node| !repeats(part) || late && reads(part, &written);
        match &mut *receiver {
            Node::FieldAccess {
                receiver: owner, ..
            } if moves(owner) => name_part(owner, &mut stmts),
            Node::IndexAccess {
                receiver: array,
                index,
                span,
            } if moves(array) || moves(index) => {
                name_part(array, &mut stmts);
                name_part(index, &mut stmts);
                store = Some((array.clone(), index.clone(), *span));
            }
            Node::Lit(..) | Node::FieldAccess { .. } | Node::IndexAccess { .. } => {}
            // The map of a call is no place: it has no other name.
            _ => return,
        }
        for arg in args.iter_mut().filter(|arg| late && moves(arg)) {
            name_part(arg, &mut stmts);
        }
        if store.is_some() {
            name_part(receiver, &mut stmts);
        }
        if typed && stmts.is_empty() {
            return;
        }
        // The struct resolver keeps one type for a span: that of the call is its receiver.
        let (place, span) = (receiver.clone(), receiver.span());
        let (value, read) = (Box::new(call.clone()), place.clone());
        let update = match place {
            Node::Lit(Literal::Ident(name), _) => Node::Assign { name, value, span },
            Node::FieldAccess {
                receiver, field, ..
            } => Node::FieldAssign {
                receiver,
                field,
                value,
                span,
            },
            Node::IndexAccess {
                receiver, index, ..
            } => Node::IndexAssign {
                receiver,
                index,
                value,
                span,
            },
            _ => return,
        };
        stmts.push(update);
        if let Some((receiver, index, span)) = store {
            let value = Box::new(read.clone());
            stmts.push(Node::IndexAssign {
                receiver,
                index,
                value,
                span,
            });
        }
        if kept == Read::Caller {
            stmts.push(read);
        }
        *node = match stmts.len() {
            1 => stmts.remove(0),
            _ => Node::Block { stmts, span },
        };
        self.changed = true;
    }

    /// A bare `return` gives back the value of the last statement that has one, and the update of a
    /// variable has none: behind an update the end of the body stands for it.
    pub(super) fn end_body(&self, body: &mut Vec<Node>) {
        if bare_return(body) && self.changed && self.engine == Engine::Updates {
            body.pop();
        }
    }

    /// Does `node` start at a local variable, or at a value that the program makes there?
    fn is_place(&self, node: &Node) -> bool {
        match node {
            Node::Lit(Literal::Ident(name), _) => self.bound(name).is_some(),
            Node::Paren(inner, _)
            | Node::FieldAccess {
                receiver: inner, ..
            }
            | Node::IndexAccess {
                receiver: inner, ..
            } => self.is_place(inner),
            _ => true,
        }
    }
}

/// Does the lowering refuse a store in a fixed array in the statements of `node`? A block (that of
/// an arm is no node here) and a region are expressions, and a jump carries no new array.
pub(super) fn no_store(node: &Node) -> bool {
    let jump = |node: &Node| matches!(node, Node::Break { .. } | Node::Continue { .. });
    match node {
        Node::Block { .. } | Node::Region { .. } => true,
        Node::While { .. } | Node::For { .. } | Node::ForEach { .. } => any(node, &jump),
        _ => false,
    }
}

/// Does the end of `body` give back the value of a statement above it? A store in a fixed array
/// would give the array.
pub(super) fn open_end(body: &[Node]) -> bool {
    let last = body.last();
    bare_return(body)
        || matches!(last, Some(Node::Let { .. } | Node::Assign { .. }))
        || matches!(last, Some(Node::LetTuple { .. }))
        || matches!(last, Some(Node::IndexAssign { .. }))
}

fn bare_return(body: &[Node]) -> bool {
    matches!(body.last(), Some(Node::Return { value: None, .. }))
}

/// `(m.insert(k, v))` as a statement is the call in it.
pub(super) fn bare(node: &mut Node) {
    while let Node::Paren(inner, _) = node {
        *node = take(inner);
    }
}

fn take(node: &mut Node) -> Node {
    std::mem::replace(node, Node::Lit(Literal::Int(0), Span::new(0, 0)))
}

/// `let name = part;` in `stmts`, and the name in place of `part`.
fn name_part(part: &mut Node, stmts: &mut Vec<Node>) {
    let span = part.span();
    let name = format!("__mind_place_{}_{}", span.start(), stmts.len());
    let read = Node::Lit(Literal::Ident(name.clone()), span);
    let value = Box::new(std::mem::replace(part, read));
    stmts.push(Node::Let {
        name,
        mutable: true,
        ann: None,
        value,
        span,
    });
}

/// Does `method` of std give a new header for a receiver of type `ty`?
fn gives_new_header(ty: &Ty, method: &str) -> bool {
    let of = match ty {
        Ty::Is(TypeAnn::Generic { name, .. }) => name.as_str(),
        Ty::Is(TypeAnn::Named(name)) if name == "Map" || name == "std.map.Map" => "map",
        _ => return false,
    };
    // The lowering calls `map_insert` for each of them, and the program may have one of its own.
    (of == "map" && method == "insert" || of == "set" && matches!(method, "insert" | "add"))
        && callees::reaches_std("map_insert")
}

#[cfg(test)]
mod tests {
    use super::normalize;

    const DECLS: &str = "struct Own { n: i64 }\nfn mk() -> map<i64, i64> { return {} }\n\
        fn st() -> set<i64> { return {} }\nfn ar() -> array<i64> { return [] }\n\
        fn own() -> Own { return Own { n: 0 } }\n\
        fn own_insert(o: Own, k: i64) -> i64 { o.n = k  return 0 }\n\
        struct Bag { ms: array<map<i64, i64>>, ids: map<i64, i64> }\n\
        fn pick(b: Bag) -> Bag { return b }\nfn at() -> i64 { return 0 }\n";

    fn changes(body: &str) -> bool {
        let source = format!("{DECLS}fn f() -> i64 {{ {body}\n return 0 }}\n");
        let module = crate::parser::parse(&source).expect("a program that parses");
        normalize(&module).is_some()
    }

    /// How many times the program with `body` calls `name` after the pass.
    fn calls(body: &str, name: &str) -> usize {
        let source = format!("{DECLS}fn f() {{ {body} }}\n");
        let module = crate::parser::parse(&source).expect("a program that parses");
        let text = format!("{:?}", normalize(&module).expect("an update"));
        text.matches(&format!("callee: \"{name}\"")).count()
    }

    #[test]
    fn a_call_in_the_place_stays_one_call() {
        for body in [
            "let b = Bag { ms: [mk()], ids: mk() }\n pick(b).ids.insert(1, 2)",
            "let b = [Bag { ms: [mk()], ids: mk() }]\n b[at()].ids.insert(1, 2)",
            "let b = Bag { ms: [mk()], ids: mk() }\n b.ms[at()].insert(1, 2)\n return",
            "let b = Bag { ms: [mk()], ids: mk() }\n return pick(b).ms[at()].insert(1, 2)",
        ] {
            assert_eq!(calls(body, "pick"), body.matches("pick(").count(), "{body}");
            assert_eq!(calls(body, "at"), body.matches("at(").count(), "{body}");
        }
    }

    #[test]
    fn an_argument_with_a_call_runs_before_the_map_is_read() {
        for body in [
            "b.ids.insert(1, at())",
            "b.ms[0].insert(at(), 1)",
            "pick(b).ids.insert(1, at())",
        ] {
            let source = format!("{DECLS}fn f(b: Bag) {{ {body}\n return }}\n");
            let module = crate::parser::parse(&source).expect("a program that parses");
            let text = format!("{:?}", normalize(&module).expect("an update"));
            let update = text.rfind("Assign {").expect("an assignment");
            let call = text.rfind("callee: \"at\"").expect("a call");
            assert!(call < update, "{body}: {text}");
        }
    }

    #[test]
    fn an_insert_in_a_map_or_a_set_is_written_as_an_assignment() {
        for body in [
            "let mut m = mk()\n m.insert(1, 2)",
            "let mut s = st()\n s.add(1)",
            "let a = mk()\n let mut m = a\n if 1 > 0 { m.insert(1, 2) }",
            "let r: i64 = { let mut m = mk()\n m.insert(1, 2)\n 5 }",
            "let mut m = mk()\n let mut r = 0\n region { m.insert(1, 2)\n r = 5 }",
            "let mut m = mk()\n (m.insert(1, 2))",
        ] {
            assert!(changes(body), "{body}");
        }
    }

    /// A module of the project that the file imports and that exports the name has the insert.
    /// Without the import the bare name is the one of std, as in the object.
    #[cfg(feature = "cross-module-imports")]
    #[test]
    fn a_library_keeps_an_insert_when_no_module_exports_a_map_insert() {
        use crate::project::active_module_table::{Guard, ResolvedImportsGuard};
        let own = "pub fn map_insert(a: i64, b: i64, c: i64) -> i64 { return b }";
        let own = crate::parser::parse(own).expect("a program that parses");
        let std = crate::project::stdlib::parsed_stdlib_modules_for(std::iter::once(&own));
        let _module = crate::qualified_enums::ModuleGuard::install("crate.main");
        for (exported, imported) in [(false, false), (true, false), (true, true)] {
            let import = ("crate.main".to_string(), vec!["lib_a".to_string()]);
            let imports = Some((import, "crate.lib_a".to_string())).filter(|_| imported);
            let _imports = ResolvedImportsGuard::install(imports.into_iter().collect());
            let mut all: Vec<_> = std.iter().map(|(path, m)| (path.clone(), m)).collect();
            all.extend(exported.then(|| ("crate.lib_a".to_string(), &own)));
            let _table = Guard::install(crate::project::module_table::build_module_table(&all));
            let written = changes("let mut m = mk()\n m.insert(1, 2)");
            assert_eq!(
                written, !imported,
                "exported {exported}, imported {imported}"
            );
        }
    }

    /// `None`: the lowering reads the module that it read before, so its bytes stay.
    #[test]
    fn every_other_program_stays_as_it_is() {
        for body in [
            "let mut a = ar()\n a.push(1)",
            "let mut r = 0\n let mut q = 0\n region { r = 7\n q = 8 }",
            "let mut m = mk()\n for i in 0..{ m.insert(1, 2)\n 2 } { let k = i }",
            "let o = own()\n o.insert(1)",
            "let mut m = mk()\n m = m.insert(1, 2)",
            "let a = mk()\n let m = a.insert(1, 2)",
            "let u: u8 = 200\n let v = u\n let w = v + 100\n let mut a = ar()\n a.insert(w)",
            "let u: u32 = 5\n let n = at()\n let w = u << n\n let mut a = ar()\n a.insert(w)",
        ] {
            assert!(!changes(body), "{body}");
        }
        // The program has a method of its own for an array, and it gives the field another map.
        for (method, kept) in [("turn", false), ("length", true)] {
            let body = format!("let bs = [pick()]\n bs[0].ids.insert(1, bs.{method}())\n return 0");
            let source = format!(
                "struct Bag {{ ids: map<i64, i64> }}\nfn mk() -> map<i64, i64> {{ return {{}} }}\n\
                 fn pick() -> Bag {{ return Bag {{ ids: mk() }} }}\n\
                 fn vec_turn(v: array<Bag>) -> i64 {{ let b: Bag = v[0]\n b.ids = mk()\n return 5 }}\n\
                 fn f() -> i64 {{ {body} }}\n"
            );
            let module = crate::parser::parse(&source).expect("a program that parses");
            assert_eq!(normalize(&module).is_some(), kept, "{method}");
        }
        // The variable ends there, and a caller reads the value.
        for body in ["m.insert(1, 2)", "return m.insert(1, 2)"] {
            let source = format!("{DECLS}fn f() -> () {{ let m = mk()\n {body} }}\n");
            let module = crate::parser::parse(&source).expect("a program that parses");
            assert!(normalize(&module).is_none(), "{body}");
        }
    }
}
