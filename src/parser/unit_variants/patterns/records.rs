// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `E.V(..)` where `E` is a value of its scope: a record with a method `V` takes that call, and
//! no variant of an enum with the same name is built.
//
// Rust today; the MIND replacement is the name pass of the self-hosted front end.

use std::collections::BTreeSet;

use crate::ast::{FnDefData, Literal, Module, Node, Span, TypeAnn};
use crate::eval::struct_resolver::receiver_types;
use crate::parser::unit_variants::{Enums, Refusal};
use crate::type_checker::nerve_walk::walk;

/// Take back the number of values that was refused at a call which is a method of a record.
/// The receiver is a record only where the scope says so; every other call stays refused.
pub(in crate::parser::unit_variants) fn release(
    module: &Module,
    enums: &Enums<'_, '_>,
    refused: &mut Vec<Refusal>,
) {
    if refused.iter().all(|(_, code, _)| *code != "E2007") {
        return;
    }
    let found = Declared::of(module, enums);
    // The bodies below a block, an impl or a closure stand at the top too: the table of the
    // receivers reads the functions there. A written type at a `let` counts.
    let mut view = module.clone();
    view.items.extend(found.bodies.iter().cloned());
    let receivers = receiver_types(&view, Some(found.records.iter().cloned().collect()));
    let mut taken = BTreeSet::new();
    for item in &module.items {
        walk(item, &mut |node| {
            let Node::MethodCall {
                receiver,
                method,
                args,
                span,
            } = node
            else {
                return;
            };
            let value = matches!(&**receiver, Node::Lit(Literal::Ident(_), _));
            let Some(of) = receivers.get(span).filter(|_| value) else {
                return;
            };
            let record = bare(of);
            if !found.records.contains(of) && !found.records.contains(record) {
                return;
            }
            // A call without arguments that names a field reads the field.
            if args.is_empty() && found.fields.contains(&(record.to_string(), method.clone())) {
                return;
            }
            let name = format!("{}_{method}", record.to_lowercase());
            // The method may stand in an import: the check of the types decides.
            let elsewhere = found.imports && !found.names.contains(&name);
            // The first parameter is the record, or a type parameter.
            let declared = [record, ""].iter().any(|first| {
                let key = (name.clone(), first.to_string(), args.len() + 1);
                found.functions.contains(&key)
            });
            if elsewhere || declared {
                taken.insert(span.start());
            }
        });
    }
    refused.retain(|(span, code, _)| *code != "E2007" || !taken.contains(&span.start()));
}

/// What the file declares, as far as such a call asks for it.
#[derive(Default)]
struct Declared {
    /// Each function that may be `{record}_{method}`: its name, its first record (empty for a
    /// type parameter), its count.
    functions: BTreeSet<(String, String, usize)>,
    /// The names of the functions, a method of an impl also as `{type}_{method}`.
    names: BTreeSet<String>,
    fields: BTreeSet<(String, String)>,
    /// The structs of the file and the names that a literal with braces writes for a record.
    records: BTreeSet<String>,
    /// Each body below the top, as a function with a name of its own.
    bodies: Vec<Node>,
    imports: bool,
}

impl Declared {
    fn of(module: &Module, enums: &Enums<'_, '_>) -> Self {
        let mut found = Declared::default();
        for item in &module.items {
            walk(item, &mut |node| match node {
                Node::FnDef(def, span) => {
                    found.function(def.name.clone(), def);
                    if !std::ptr::eq(node, item) {
                        found.body((**def).clone(), *span);
                    }
                }
                Node::Closure(closure, span) => {
                    let def = FnDefData {
                        is_pub: false,
                        is_test: false,
                        name: String::new(),
                        type_params: Vec::new(),
                        params: closure.params.clone(),
                        ret_type: closure.ret_type.clone(),
                        body: closure.body.clone(),
                        reap_threshold: None,
                        attrs: Vec::new(),
                    };
                    found.body(def, *span);
                }
                Node::ImplBlock {
                    type_name, methods, ..
                } => {
                    let of_type = type_name.to_lowercase();
                    for method in methods {
                        if let Node::FnDef(def, _) = method {
                            found.function(format!("{of_type}_{}", def.name), def);
                        }
                    }
                }
                Node::StructDef { name, fields, .. } => {
                    found.records.insert(name.clone());
                    let own = fields.iter().map(|f| (name.clone(), f.name.clone()));
                    found.fields.extend(own);
                }
                // A record of an import is a record too; a variant with braces is not.
                Node::StructLit { name, .. } if !name.contains("::") && !enums.is_variant(name) => {
                    found.records.insert(name.clone());
                }
                Node::Import { .. } => found.imports = true,
                _ => {}
            });
        }
        found
    }

    fn function(&mut self, name: String, def: &FnDefData) {
        if let Some(record) = first_record(def) {
            self.functions
                .insert((name.clone(), record, def.params.len()));
        }
        self.names.insert(name);
    }

    fn body(&mut self, mut def: FnDefData, span: Span) {
        // A name of its own: the copy declares nothing that a call can mean.
        def.name = format!("__body_{}", self.bodies.len());
        self.bodies.push(Node::FnDef(Box::new(def), span));
    }
}

/// The record that the first parameter of `def` names; empty when it is a type parameter, which
/// takes each record.
fn first_record(def: &FnDefData) -> Option<String> {
    let mut first = &def.params.first()?.ty;
    if let TypeAnn::Ref { target, .. } = first {
        first = target;
    }
    match first {
        TypeAnn::Named(name) if def.type_params.contains(name) => Some(String::new()),
        TypeAnn::Named(record) => Some(bare(record).to_string()),
        _ => None,
    }
}

fn bare(name: &str) -> &str {
    name.rsplit('.').next().unwrap_or(name)
}
