// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `string_push_byte(s, b)`, `map_insert(m, k, v)` and the other functions of std that append to
//! their first argument give a new record back, so as a statement they lost their change.
//! `s = string_push_byte(s, b)` is written only where it is certainly the change of the record in
//! place: no argument may give the place another record. Every other statement stays as it is.
//! The type of the collection of a loop is written here too.

use super::rebind::Read;
use super::ty::{Ty, generic};
use super::{Engine, Typer};
use crate::ast::{Literal, Node, Span, TypeAnn};
use crate::eval::callees::reaches_std;
use crate::eval::operand_order::assigned::repeats;
use crate::eval::string_record::std_method;
use crate::type_checker::nerve_walk::any;

/// Does a statement inside `node` stay as it is? The arguments of a call that appends, an insert
/// too, may give its place another record.
pub(super) fn holds(node: &Node) -> bool {
    match node {
        Node::Call { callee, .. } => appends(callee) || is_vec(callee),
        Node::MethodCall { method, .. } => {
            method.starts_with("push_") || matches!(method.as_str(), "insert" | "add")
        }
        _ => false,
    }
}

/// The place in `(&mut s)`.
pub(super) fn place_of(node: &mut Node) -> &mut Node {
    match node {
        Node::Paren(inner, _) | Node::Ref { inner, .. } => place_of(inner),
        other => other,
    }
}

fn appends(name: &str) -> bool {
    name == "map_insert" || name.starts_with("string_push_") || name.starts_with("tui_")
}

/// Does std `name` change the record of its first argument and give that record back?
pub(crate) fn changes_first(name: &str) -> bool {
    appends(name) || is_vec(name) || name == "map_insert_str"
}

fn is_vec(name: &str) -> bool {
    matches!(name, "vec_push" | "args_push")
}

impl Typer<'_> {
    /// Is `node` a statement of std that appends to a place, and is it written as the assignment?
    pub(super) fn is_append(&mut self, node: &Node, kept: Read) -> bool {
        if self.engine != Engine::Updates || self.inside {
            return false;
        }
        let (mut place, args) = match node {
            Node::Call { callee, args, span } if self.gives_back(callee, *span) => {
                let Some(split) = args.split_first() else {
                    return false;
                };
                split
            }
            Node::MethodCall {
                receiver,
                method,
                args,
                span,
            } if method.starts_with("push_") => {
                let of = self.expr(&mut (**receiver).clone());
                let function = format!("string_{method}");
                // The result of a function of the program is not the new text: it is dropped.
                if self.own_method(&of, method, args.len()).is_some()
                    || !matches!(of.name(), Some("String" | "string" | "std.string.String"))
                    || !(self.gives_back(&function, *span)
                        || self.method_gives_back(&function, *span))
                {
                    return false;
                }
                (&**receiver, &args[..])
            }
            _ => return false,
        };
        while let Node::Paren(inner, _) | Node::Ref { inner, .. } = place {
            place = inner;
        }
        // A `string` place holds a record of the runtime in the evaluator: the push changes that
        // record. The result is another view of it, which would part the place from the caller.
        if self.expr(&mut place.clone()).name() == Some("string") {
            return false;
        }
        // A call in an argument can not put another record into a local name.
        let variable = matches!(place, Node::Lit(..));
        let placed = match place {
            Node::IndexAccess {
                receiver, index, ..
            } => {
                matches!(**receiver, Node::Lit(..))
                    && self.record(receiver)
                    && repeats(index)
                    && match self.expr(&mut (**receiver).clone()) {
                        // The store gives a new array: no expression and no end takes it.
                        Ty::Is(TypeAnn::Array { .. }) => !self.no_store && kept == Read::Nobody,
                        Ty::Is(TypeAnn::Generic { name, .. }) => name == "array",
                        _ => false,
                    }
            }
            _ => self.record(place),
        };
        let other = |node: &Node| match node {
            Node::Block { .. } | Node::If { .. } | Node::Match { .. } | Node::Closure(..) => true,
            Node::MethodCall { .. } => !variable,
            Node::Call { callee, span, .. } => {
                !variable
                    && (self.bound(callee).is_some()
                        || self.decls.std_params(callee, *span).is_none())
            }
            _ => false,
        };
        placed && !args.iter().any(|arg| any(arg, &other))
    }

    /// Write the type `of` a string, a map or a set on the `collection` of a loop: the lowering
    /// reads a borrow and a `Map` of std as an array.
    pub(super) fn name_collection(&mut self, collection: &mut Node, of: &Ty) {
        let (Engine::Lowering, Ty::Is(mut of)) = (self.engine, of.clone()) else {
            return;
        };
        while let TypeAnn::Ref { target, .. } = of {
            of = *target;
        }
        let reads = || ["map_len", "map_key_at"].into_iter().all(reaches_std);
        let written = match &of {
            TypeAnn::Generic { name, .. } if name == "map" || name == "set" => of.clone(),
            TypeAnn::Named(name)
                if name == "string"
                    || name == "str" && !self.decls.has_fields(name)
                    || self.decls.is_std(name, "std.string.String") =>
            {
                TypeAnn::Named("string".to_string())
            }
            TypeAnn::Named(name) if self.decls.is_std(name, "std.map.Map") && reads() => {
                generic("map", vec![TypeAnn::ScalarI64, TypeAnn::ScalarI64]).ann()
            }
            _ => return,
        };
        self.cast(collection, &written);
    }

    /// Is `node` a local name, or a field path of one? A part of a tuple is none.
    fn record(&self, node: &Node) -> bool {
        match node {
            Node::Lit(Literal::Ident(name), _) => self.bound(name).is_some(),
            Node::FieldAccess {
                receiver, field, ..
            } => !field.starts_with(|c: char| c.is_ascii_digit()) && self.record(receiver),
            _ => false,
        }
    }

    /// Is `name` a function of std that gives back, changed, what it takes first?
    fn gives_back(&self, name: &str, span: Span) -> bool {
        // A build changes the record of a `Vec` in place; `mindc test` runs the body of std.
        let vec = self.decls.appends_only() && is_vec(name);
        if !(vec || appends(name)) || self.bound(name).is_some() {
            return false;
        }
        takes_record(&self.decls.std_params(name, span).unwrap_or_default())
    }

    /// `gives_back` for the function of a method: it is the one of std also beside a function
    /// of the program with that name. The evaluator finds it by the place of a method, and a
    /// build gives it a symbol of its own there.
    fn method_gives_back(&self, name: &str, span: Span) -> bool {
        let linked = crate::project::link_names::runtime_call(name.to_string());
        let params = self.decls.std_params(&linked, std_method::made(span));
        appends(name) && params.is_some_and(|params| takes_record(&params))
    }
}

/// Is the first of `params` a record that an append of std changes?
fn takes_record(params: &[TypeAnn]) -> bool {
    matches!(params.first(), Some(TypeAnn::Named(ty))
        if matches!(ty.as_str(), "String" | "Map" | "Vec" | "Args"))
}

#[cfg(all(test, feature = "cross-module-imports"))]
mod tests {
    use crate::project::active_module_table::{FileScopeGuard, Guard, ResolvedImportsGuard};

    /// Is `statement` written as an assignment in a library? `of_project` stands in a sibling that
    /// it imports only where `of_file`, the text of its own file, does.
    fn is_written(statement: &str, of_project: &str, of_file: &str) -> bool {
        let source = format!(
            "struct Bag {{ m: Map }}\n{of_file}\n\
             fn f(v: Vec, m: Map, b: Bag, bs: array<Bag>) -> i64 {{ \
             let mut s: String = \"ab\"\n {statement}\n return 0 }}\n"
        );
        let parse = |source: &str| crate::parser::parse(source).expect("a program that parses");
        let (module, sibling) = (parse(&source), parse(of_project));
        let std = crate::project::stdlib::parsed_stdlib_modules_for([&module]);
        let mut all: Vec<_> = std.iter().map(|(path, m)| (path.clone(), m)).collect();
        all.push(("crate.lib_a".to_string(), &sibling));
        let _table = Guard::install(crate::project::module_table::build_module_table(&all));
        let _module = crate::qualified_enums::ModuleGuard::install("crate.main");
        // The import scope of a library names no module of std.
        let import = ("crate.main".to_string(), vec!["lib_a".to_string()]);
        let import = (import, "crate.lib_a".to_string());
        let imports = Some(import).filter(|_| of_file.contains("import lib_a"));
        let _imports = ResolvedImportsGuard::install(imports.into_iter().collect());
        let _file = FileScopeGuard::install(&module);
        let text = format!("{:?}", super::super::rebind::normalize(&module));
        text.contains("Assign { name: ") || text.contains("value: MethodCall {")
    }

    #[test]
    fn a_library_keeps_an_append_of_std() {
        let other = "pub fn other(n: i64) -> i64 { return n }";
        let push = "fn string_push_byte(s: String, b: i64) -> String";
        let insert = "fn map_insert(m: Map, k: i64, v: i64) -> Map";
        for (statement, function, first) in [
            ("string_push_byte(s, 99)", push, "s"),
            ("s.push_byte(99)", push, "s"),
            ("map_insert(m, 1, 5)", insert, "m"),
        ] {
            assert!(is_written(statement, other, ""), "{statement}");
            // An imported module of the project, the file or a library of C has the name.
            let own = format!("pub {function} {{ return {first} }}");
            let of_c = format!("extern \"C\" {{ {function}; }}");
            assert!(
                !is_written(statement, &own, "import lib_a\n"),
                "{statement}"
            );
            // Without the import the bare name is the one of std.
            assert!(is_written(statement, &own, ""), "{statement}");
            assert!(!is_written(statement, other, &own), "{statement}: {own}");
            assert!(!is_written(statement, other, &of_c), "{statement}: {of_c}");
        }
        // A build changes the record of a `Vec` in place.
        assert!(!is_written("vec_push(v, 5)", other, ""));
    }

    #[test]
    fn a_library_keeps_an_insert_beside_a_call_of_std() {
        let other = "pub fn other(n: i64) -> i64 { return n }";
        let reset = "fn reset(b: Bag) -> i64 { b.m = map_new()\n return 0 }\n";
        let kept = |statement: &str, of_project: &str, of_file: &str| {
            is_written(statement, of_project, &format!("{reset}{of_file}"))
        };
        let len = "fn vec_len(v: Vec) -> i64";
        let beside = "b.m.insert(1, vec_len(v))";
        assert!(kept(beside, other, ""));
        // An imported module of the project, the file or a library of C has the name.
        let own = format!("pub {len} {{ return 1 }}");
        let imported = format!("import lib_a\n{reset}");
        assert!(!is_written(beside, &own, &imported));
        assert!(kept(beside, &own, ""));
        assert!(!kept(beside, other, &own));
        assert!(!kept(beside, other, &format!("extern \"C\" {{ {len}; }}")));
        // The lowering calls `map_insert` for the insert, and `vec_turn` for `bs.turn()`.
        for (statement, function) in [
            (
                "b.m.insert(1, 5)",
                "map_insert(m: Map, k: i64, v: i64) -> Map",
            ),
            ("b.m.insert(1, bs.turn())", "vec_turn(v: array<Bag>) -> i64"),
        ] {
            let of_c = format!("extern \"C\" {{ fn {function}; }}");
            assert!(!kept(statement, other, &of_c), "{statement}");
        }
        assert!(kept("b.m.insert(1, 5)", other, ""));
        assert!(kept("b.m.insert(1, bs.length())", other, ""));
        // No other store is in the file: only the function of C may give the field another map.
        let swap = "fn swap(b: Bag) -> i64";
        let of_c = format!("extern \"C\" {{ {swap}; }}");
        assert!(!is_written("b.m.insert(1, swap(b))", other, &of_c));
        let own = format!("{swap} {{ return 1 }}");
        assert!(is_written("b.m.insert(1, swap(b))", other, &own));
        // The same from another file, which has nothing else; a function of the file hides it.
        let (beside, import) = ("b.m.insert(1, swap(b))", "import lib_a\n");
        assert!(!is_written(beside, &of_c, import));
        assert!(is_written(beside, &of_c, &format!("{import}{own}")));
    }
}
