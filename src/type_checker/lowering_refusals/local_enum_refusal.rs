// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An `enum` that is declared inside a function and used there.
//!
//! The declarations of a module are collected from its top level only. A use of an inner one
//! stopped the compiler, or took a top-level `enum` with the same name. A declaration that no
//! code names changes nothing, and so does a copy of the top-level one: both stay.
//!
//! A `struct` inside a function shares the one table of types of the file. Beside another type
//! with its name one of the two is read with the fields of the other. A copy stays here too,
//! and so does one that its function does not name. The evaluator has a scope for each of them
//! and runs both forms.

use crate::ast::{EnumVariant, Field, FnDefData, Module, Node, Pattern, Span, TypeAnn};
use crate::eval::type_aliases::LocalTypeAliases;
use crate::type_checker::nerve_walk;

/// The message and the place of each inner type that a build cannot keep apart.
pub(super) fn refused(module: &Module, src: &str) -> Vec<(String, Span)> {
    let enums = used(module).into_iter().map(|(name, span)| {
        let message = format!("`enum {name}` is declared inside a function and used there");
        (message, span)
    });
    let structs = second_structs(module, src).into_iter().map(|(name, span)| {
        let message = format!(
            "`struct {name}` is declared inside a function, and the file has another type with \
             this name"
        );
        (message, span)
    });
    enums.chain(structs).collect()
}

/// Each `struct` inside a function that its function names and whose name an earlier type or one
/// outside of functions has, with other fields.
fn second_structs(module: &Module, src: &str) -> Vec<(String, Span)> {
    // Each field also has its position, which no copy shares.
    let parts = |all: &[Field]| -> Vec<(String, TypeAnn)> {
        all.iter().map(|f| (f.name.clone(), f.ty.clone())).collect()
    };
    let (mut inner, mut types) = (Vec::new(), Vec::new());
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| match node {
            Node::StructDef {
                name, fields, span, ..
            } => {
                types.push((name, Some(parts(fields)), *span));
            }
            Node::EnumDef { name, span, .. } => types.push((name, None, *span)),
            Node::FnDef(function, around) => {
                for stmt in &function.body {
                    nerve_walk::walk(stmt, &mut |own| {
                        if let Node::StructDef { span, .. } = own {
                            inner.push((*span, *around));
                        }
                    });
                }
            }
            _ => {}
        });
    }
    let is_inner = |span: &Span| inner.iter().any(|(own, _)| own == span);
    // Each function around must name it: the innermost one is the one that sees it.
    let used = |name: &str, span: &Span| {
        let mut around = inner.iter().filter(|(own, _)| own == span);
        around.all(|(_, function)| written_beside(src, *function, *span, name))
    };
    let second = |(at, (name, fields, span)): (usize, &(&String, _, Span))| {
        let other = || {
            types.iter().enumerate().any(|(i, (own, all, place))| {
                own == name && all != fields && (i < at || !is_inner(place))
            })
        };
        (is_inner(span) && other() && used(name, span)).then(|| ((*name).clone(), *span))
    };
    types.iter().enumerate().filter_map(second).collect()
}

/// Is the word `name` written in `function` outside of the declaration at `own`? Each use of a
/// type writes its name (a literal, an annotation, a pattern, a path), so the text is asked and
/// no form of the tree is left out. A line that is a comment does not count. Yes where the text
/// cannot tell.
fn written_beside(src: &str, function: Span, own: Span, name: &str) -> bool {
    let before = src.get(function.start()..own.start());
    let after = src.get(own.end()..function.end());
    let (Some(before), Some(after)) = (before, after) else {
        return true;
    };
    let part = |c: char| c.is_alphanumeric() || c == '_';
    [before, after].iter().any(|text| {
        let code = text
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"));
        code.flat_map(|line| line.split(|c| !part(c)))
            .any(|word| word == name)
    })
}

/// Each inner `enum` that its function names, with the position of the declaration.
fn used(module: &Module) -> Vec<(String, Span)> {
    let mut found = Vec::new();
    // No `enum` in a function: the functions of the file are not asked for one by one.
    let all = functions(module);
    let is_enum = |node: &Node| matches!(node, Node::EnumDef { .. });
    let holds = |f: &FnDefData| f.body.iter().any(|stmt| nerve_walk::any(stmt, &is_enum));
    for (fd, around) in all.iter().filter(|(fd, _)| holds(fd)) {
        // The parser made each function in this one a function of the file, and it keeps its
        // place.
        let inside = |at: &Span| at.start() > around.start() && at.end() < around.end();
        let inner = all.iter().filter(|(_, at)| inside(at));
        let code = || inner.clone().flat_map(|(f, _)| &f.body).chain(&fd.body);
        for stmt in &fd.body {
            nerve_walk::walk(stmt, &mut |own| {
                let Node::EnumDef {
                    name,
                    variants,
                    span,
                    ..
                } = own
                else {
                    return;
                };
                // A value of the function with that name is no use of the `enum`.
                let value = fd.params.iter().any(|param| &param.name == name)
                    || fd.body.iter().any(|code| binds(code, name));
                if !same_as_taken(module, name, variants)
                    && code().any(|code| names(code, name, value))
                {
                    found.push((name.clone(), *span));
                }
            });
        }
    }
    found
}

/// The functions of the file and of its blocks, with their places.
fn functions(module: &Module) -> Vec<(&FnDefData, Span)> {
    let mut found = Vec::new();
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| {
            if let Node::FnDef(function, at) = node {
                found.push((&**function, *at));
            }
        });
    }
    found
}

/// Does `code` bind a value called `name`?
fn binds(code: &Node, name: &str) -> bool {
    nerve_walk::any(code, &|node| match node {
        Node::Let { name: own, .. }
        | Node::For { var: own, .. }
        | Node::ForEach { var: own, .. } => own == name,
        Node::LetTuple { names, .. } => names.iter().any(|own| own == name),
        _ => false,
    })
}

/// Does `code` name a variant of the `enum` called `name`: by a path, or as the receiver of
/// `name.variant` where no value of the function has the name?
fn names(code: &Node, name: &str, value: bool) -> bool {
    let of = |path: &str| {
        let rest = path.strip_prefix(name);
        rest.is_some_and(|r| r.starts_with("::") || r.starts_with('.'))
    };
    let receiver = |node: &Node| {
        !value && matches!(node, Node::Lit(crate::ast::Literal::Ident(own), _) if own == name)
    };
    nerve_walk::any(code, &|node| match node {
        Node::Lit(crate::ast::Literal::Ident(own), _) => of(own),
        Node::Call { callee, .. } => of(callee),
        Node::StructLit { name: own, .. } => of(own),
        Node::FieldAccess {
            receiver: of_name, ..
        }
        | Node::MethodCall {
            receiver: of_name, ..
        } => receiver(of_name),
        Node::Match { arms, .. } => arms.iter().any(|arm| pattern_names(&arm.pattern, &of)),
        _ => false,
    })
}

fn pattern_names(pattern: &Pattern, of: &dyn Fn(&str) -> bool) -> bool {
    match pattern {
        Pattern::Ident(path) => path.contains(['.', ':']) && of(path),
        Pattern::EnumVariant { path, args } => {
            of(path) || args.iter().any(|arg| pattern_names(arg, of))
        }
        Pattern::EnumStruct { path, fields } => {
            of(path) || fields.iter().any(|(_, part)| pattern_names(part, of))
        }
        Pattern::Tuple(parts) => parts.iter().any(|part| pattern_names(part, of)),
        Pattern::Literal(_) | Pattern::Wildcard => false,
    }
}

/// What a use of a variant reads: its name, its payload, the names of its fields and its number.
type Part = (String, Vec<crate::ast::TypeAnn>, Vec<String>, i64);

/// Do the variants `own` of an inner `enum` stand in the type that a build takes for its name, as
/// the first ones, in this order and with the same parts? That type is the `enum` of the file, or
/// else one of an imported module. Each use then means what it says.
fn same_as_taken(module: &Module, name: &str, own: &[EnumVariant]) -> bool {
    let aliases = LocalTypeAliases::new(&module.items);
    let part = |v: &EnumVariant| -> Part {
        let fields = v.field_names.clone();
        (
            v.name.clone(),
            resolved(&v.payload, &aliases),
            fields,
            v.number,
        )
    };
    let mine: Vec<Part> = own.iter().map(part).collect();
    let mut top = module.items.iter().filter_map(|item| match item {
        Node::EnumDef {
            name: top,
            variants,
            ..
        } if top == name => Some(variants.iter().map(part).collect::<Vec<_>>()),
        _ => None,
    });
    match top.next() {
        Some(first) => first.starts_with(&mine) || top.any(|all| all.starts_with(&mine)),
        None => of_import(module, name, &mine, &aliases),
    }
}

/// [`same_as_taken`] for the `enum`s of that name in the imported modules.
#[cfg(feature = "cross-module-imports")]
fn of_import(module: &Module, name: &str, mine: &[Part], aliases: &LocalTypeAliases) -> bool {
    let imports = crate::qualified_enums::module_imports(module);
    crate::project::active_module_table::with(|table| {
        let modules = imports.iter().filter_map(|from| table?.get(from));
        let mut enums = modules.flat_map(|from| &from.exported_enums);
        enums.any(|decl| {
            let part = |v: &crate::project::module_table::ExportedEnumVariant| -> Part {
                let fields = v.field_names.clone();
                (
                    v.name.clone(),
                    resolved(&v.payload, aliases),
                    fields,
                    v.number,
                )
            };
            let all: Vec<Part> = decl.variants.iter().map(part).collect();
            decl.name == name && all.starts_with(mine)
        })
    })
}

#[cfg(not(feature = "cross-module-imports"))]
fn of_import(_module: &Module, _name: &str, _mine: &[Part], _aliases: &LocalTypeAliases) -> bool {
    false
}

fn resolved(
    payload: &[crate::ast::TypeAnn],
    aliases: &LocalTypeAliases,
) -> Vec<crate::ast::TypeAnn> {
    payload.iter().map(|ty| aliases.resolve(ty)).collect()
}

/// Each use of an `enum` that a function declares, as a refusal.
pub(super) fn refusals(module: &Module, src: &str) -> Vec<super::Refusal> {
    refused(module, src)
        .into_iter()
        .map(|(message, span)| super::Refusal {
            code: super::E_LOCAL_ENUM,
            message,
            help: "declare the type at the top level of the module, with a name of its own",
            span,
        })
        .collect()
}
