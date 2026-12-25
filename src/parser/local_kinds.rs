// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Whether a local binding has the member that a dotted path asks for.
//!
//! The answer comes from the written type of the binding, or from its
//! initialiser. A number, a bool and an enum value have no member. A binding
//! of an unknown type counts as a record that has each field and each method
//! of the program.

use super::local_heads::Bound;
use crate::ast::{BinOp, Literal, Module, Node, Span, TypeAnn};
use std::cell::OnceCell;

mod imported;

/// What the source says about the value of a binding.
#[derive(Clone, Copy)]
pub(super) enum Init<'m> {
    Type(&'m TypeAnn),
    Value(&'m Node),
    Unknown,
}

enum Kind {
    /// A number, a bool or an enum value.
    Plain,
    Record(String),
    /// A string, an array or a slice: only the members of `built_in`.
    Container,
    Open,
}

/// Do the strings and the containers have `member`, with that number of arguments?
fn built_in(member: &str, args: Option<usize>) -> bool {
    match args {
        None => matches!(member, "addr" | "cap" | "len" | "length"),
        Some(0) => matches!(
            member,
            "addr"
                | "cap"
                | "free"
                | "is_err"
                | "is_none"
                | "is_ok"
                | "is_some"
                | "len"
                | "length"
                | "mean"
                | "sum"
                | "to_utf8_bytes"
                | "unwrap"
                | "validate_utf8"
        ),
        Some(1) => matches!(
            member,
            "add"
                | "byte"
                | "contains"
                | "contains_key"
                | "contains_key_str"
                | "eq"
                | "get"
                | "get_byte"
                | "get_str"
                | "has"
                | "insert"
                | "key_at"
                | "push"
                | "push_byte"
                | "push_i64"
                | "push_str"
                | "slice_from"
                | "split"
                | "starts_with"
                | "unwrap_or"
                | "value_at"
        ),
        Some(2) => matches!(member, "insert" | "set" | "slice"),
        Some(_) => false,
    }
}

/// The types that hold one plain value and are written with a name.
const PLAIN: [&str; 14] = [
    "bool", "f16", "f32", "f64", "i8", "i16", "i32", "i64", "isize", "u8", "u16", "u32", "u64",
    "usize",
];

struct Record {
    name: String,
    /// Declared in this module: no other record of the name counts then.
    own: bool,
    fields: Vec<(String, TypeAnn)>,
}

/// The items of the module, flat, with the records of the whole program.
pub(super) struct Items<'m> {
    module: &'m Module,
    /// The spans of the folded import references, in order, with their qualifiers.
    folded: Vec<(usize, usize, &'m str)>,
    flat: OnceCell<Vec<&'m Node>>,
    records: OnceCell<Vec<Record>>,
}

impl<'m> Items<'m> {
    pub(super) fn new(module: &'m Module) -> Self {
        let written = module.spelling.call_qualifiers.iter();
        let mut folded: Vec<_> = written
            .map(|(span, qualifier)| (span.start(), span.end(), qualifier.as_str()))
            .collect();
        folded.sort_unstable();
        Items {
            module,
            folded,
            flat: OnceCell::new(),
            records: OnceCell::new(),
        }
    }

    /// The qualifier that the parser dropped from the reference at `span`.
    pub(super) fn folded(&self, span: Span) -> Option<&'m str> {
        let key = (span.start(), span.end());
        let at = self.folded.partition_point(|row| (row.0, row.1) < key);
        let row = self.folded.get(at)?;
        ((row.0, row.1) == key).then_some(row.2)
    }

    /// The last folded reference that starts before `at`.
    pub(super) fn folded_before(&self, at: usize) -> Option<Span> {
        let rows = &self.folded[..self.folded.partition_point(|row| row.0 < at)];
        let row = rows.last().filter(|row| row.1 <= at)?;
        Some(Span::new(row.0, row.1))
    }

    /// Does the value of `bound` have the field, or with `args` the method, `member`?
    pub(super) fn takes(
        &self,
        stack: &[Bound<'m>],
        bound: &Bound<'m>,
        member: &str,
        args: Option<&[Node]>,
    ) -> bool {
        // `x.f()` with no argument reads the field `f` too.
        let field = args.is_none_or(<[Node]>::is_empty);
        let has = |record: &Record| {
            field && record.fields.iter().any(|(name, _)| name == member)
                || args.is_some() && self.has_method(&record.name, member)
        };
        let kind = self.kind(stack, bound.init, bound.sees, 0);
        let open = matches!(kind, Kind::Open);
        match kind {
            Kind::Plain => false,
            Kind::Record(name) => {
                let own = self.record(&name).is_some_and(|record| record.own);
                let mut named = self.records().iter().filter(|record| record.name == name);
                named.any(|record| record.own == own && has(record))
                    || !own && imported::method_unread(self.flat(), bound.name, member, args)
            }
            Kind::Container | Kind::Open => {
                let on_itself = args.is_some_and(|args| {
                    matches!(args.first(), Some(Node::Lit(Literal::Ident(x), _)) if x == bound.name)
                });
                // `m.len(m)` hands the binding over: that is the call of a function.
                !on_itself && built_in(member, args.map(<[Node]>::len))
                    || open && self.records().iter().any(has)
                    || open
                        && imported::only_the_binding_fits(self.flat(), bound.name, member, args)
            }
        }
    }

    fn kind(
        &self,
        stack: &[Bound<'m>],
        init: Init<'m>,
        sees: (usize, usize),
        depth: usize,
    ) -> Kind {
        let node = match init {
            Init::Unknown => return Kind::Open,
            Init::Type(ty) => return self.kind_of_type(ty, depth),
            Init::Value(_) if depth > 32 => return Kind::Open,
            Init::Value(node) => node,
        };
        let of = |node: &'m Node| self.kind(stack, Init::Value(node), sees, depth + 1);
        let plain = |node: &'m Node| matches!(of(node), Kind::Plain);
        match node {
            Node::Lit(Literal::Int(_) | Literal::Float(_), _)
            | Node::Logical { .. }
            | Node::Not { .. } => Kind::Plain,
            Node::Lit(Literal::Str(_), _) | Node::ArrayLit { .. } => Kind::Container,
            Node::Lit(Literal::Ident(name), span) if self.folded(*span).is_none() => {
                let local = stack.get(sees.0..sees.1).unwrap_or(&[]);
                if let Some(local) = local.iter().rev().find(|local| local.name == name) {
                    return self.kind(stack, local.init, local.sees, depth + 1);
                }
                if name.contains("::") {
                    return Kind::Plain;
                }
                let constant = self.flat().iter().find_map(|item| match item {
                    Node::Const {
                        name: known,
                        ty,
                        value,
                        ..
                    } if known == name => Some(ty.as_ref().map_or(Init::Value(value), Init::Type)),
                    _ => None,
                });
                let constant = constant.unwrap_or(Init::Unknown);
                self.kind(stack, constant, (0, 0), depth + 1)
            }
            Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => of(inner),
            Node::As { ty, .. } => self.kind_of_type(ty, depth + 1),
            Node::Binary {
                op, left, right, ..
            } => match op {
                BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod
                    if !(plain(left) && plain(right)) =>
                {
                    Kind::Open
                }
                _ => Kind::Plain,
            },
            Node::StructLit { name, .. } if name.contains("::") => Kind::Plain,
            Node::StructLit { name, .. } => self.named(name, depth + 1),
            Node::Call { callee, .. } if callee.contains("::") => Kind::Plain,
            Node::Call { callee, span, .. } => {
                match self.returns(callee, self.folded(*span).is_some()) {
                    Some(ty) => self.kind_of_type(&ty, depth + 1),
                    None => Kind::Open,
                }
            }
            Node::FieldAccess {
                receiver, field, ..
            } => {
                let Kind::Record(owner) = of(receiver) else {
                    return Kind::Open;
                };
                let fields = self.record(&owner).map(|record| record.fields.iter());
                match fields.and_then(|mut fields| fields.find(|(name, _)| name == field)) {
                    Some((_, ty)) => self.kind_of_type(ty, depth + 1),
                    None => Kind::Open,
                }
            }
            _ => Kind::Open,
        }
    }

    fn kind_of_type(&self, ty: &TypeAnn, depth: usize) -> Kind {
        match ty {
            TypeAnn::ScalarI32
            | TypeAnn::ScalarI64
            | TypeAnn::ScalarU32
            | TypeAnn::ScalarF32
            | TypeAnn::ScalarF64
            | TypeAnn::ScalarBool
            | TypeAnn::RawPtr { .. } => Kind::Plain,
            TypeAnn::Array { .. } | TypeAnn::Slice { .. } => Kind::Container,
            TypeAnn::Ref { target, .. } if depth <= 32 => self.kind_of_type(target, depth + 1),
            TypeAnn::Named(name) if depth <= 32 => self.named(name, depth + 1),
            _ => Kind::Open,
        }
    }

    fn named(&self, name: &str, depth: usize) -> Kind {
        let bare = last_part(name);
        if matches!(bare, "String" | "string" | "str") {
            return Kind::Container;
        }
        for item in self.flat() {
            match item {
                Node::TypeAlias {
                    name: known,
                    target,
                    ..
                } if known == name => return self.kind_of_type(target, depth),
                Node::EnumDef { name: known, .. } if known == name => return Kind::Plain,
                _ => {}
            }
        }
        if self.record(bare).is_some() {
            return Kind::Record(bare.to_string());
        }
        let an_enum = crate::ir::with_global_enums(|g| g.names.iter().any(|known| known == bare));
        if PLAIN.contains(&bare) || an_enum {
            return Kind::Plain;
        }
        Kind::Open
    }

    /// The declared result of a function of the module, or of an imported one.
    fn returns(&self, callee: &str, folded: bool) -> Option<TypeAnn> {
        let own = self.flat().iter().find_map(|item| match item {
            Node::FnDef(function, _) if function.name == callee => Some(function.ret_type.clone()),
            _ => None,
        });
        match own {
            Some(ty) if !folded => ty,
            Some(_) => None,
            None => imported_fn(callee)?,
        }
    }

    /// `x.m()` on a record `T` calls the function `t_m`, or the `m` of an `impl` for `T`.
    fn has_method(&self, record: &str, method: &str) -> bool {
        let lifted = format!("{}_{method}", record.to_lowercase());
        let own = self.flat().iter().any(|item| match item {
            Node::FnDef(function, _) => function.name == lifted,
            Node::ImplBlock {
                type_name, methods, ..
            } => {
                let named = |m: &Node| matches!(m, Node::FnDef(f, _) if f.name == method);
                type_name == record && methods.iter().any(named)
            }
            _ => false,
        });
        own || imported_fn(&lifted).is_some()
    }

    fn flat(&self) -> &[&'m Node] {
        fn flatten<'m>(items: &'m [Node], out: &mut Vec<&'m Node>) {
            for item in items {
                match item {
                    Node::Block { stmts, .. } => flatten(stmts, out),
                    _ => out.push(item),
                }
            }
        }
        self.flat.get_or_init(|| {
            let mut out = Vec::new();
            flatten(&self.module.items, &mut out);
            out
        })
    }

    fn record(&self, name: &str) -> Option<&Record> {
        self.records().iter().find(|record| record.name == name)
    }

    /// The records of this module, then the ones of the other modules of the program.
    fn records(&self) -> &[Record] {
        self.records.get_or_init(|| {
            let own = self.flat().iter().filter_map(|item| match item {
                Node::StructDef { name, fields, .. } => Some(Record {
                    name: name.clone(),
                    own: true,
                    fields: fields
                        .iter()
                        .map(|field| (field.name.clone(), field.ty.clone()))
                        .collect(),
                }),
                _ => None,
            });
            let mut records: Vec<Record> = own.collect();
            records.extend(records_of_the_program());
            records
        })
    }
}

#[cfg(feature = "std-surface")]
fn records_of_the_program() -> Vec<Record> {
    crate::ir::with_global_enums(|g| {
        let schemas = g.structs.iter().chain(&g.qualified_structs);
        schemas
            .map(|(name, (fields, types))| Record {
                name: last_part(name).to_string(),
                own: false,
                fields: fields.iter().cloned().zip(types.iter().cloned()).collect(),
            })
            .collect()
    })
}

#[cfg(not(feature = "std-surface"))]
fn records_of_the_program() -> Vec<Record> {
    Vec::new()
}

/// The declared result of the function `name` that an import makes visible.
#[cfg(feature = "cross-module-imports")]
fn imported_fn(name: &str) -> Option<Option<TypeAnn>> {
    let owner = crate::qualified_enums::current_module_path();
    crate::project::active_module_table::lookup_visible_fn(owner.as_deref(), name)
        .map(|function| function.ret_type)
}

#[cfg(not(feature = "cross-module-imports"))]
fn imported_fn(_name: &str) -> Option<Option<TypeAnn>> {
    None
}

/// `Point` of `crate.geometry.Point`.
fn last_part(name: &str) -> &str {
    name.rsplit_once('.').map_or(name, |(_, last)| last)
}
