// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The declarations that a record can come from, and the field that they put at an offset.
//!
//! The evaluator knows a record by the name of its literal and not by the module of that
//! literal, so no module is guessed. Every struct of the program and of the linked std modules
//! with the last part of that name is asked, and a word is given only when all of them put the
//! same field, of the same type, at the offset. A type alias of the struct, or one in a field of
//! it, can give the build another order or width, so these records are answered less often.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use crate::ast::{Node, TypeAnn};
use crate::eval::Value;
use crate::eval::type_aliases::LocalTypeAliases;

#[derive(PartialEq)]
struct Field {
    name: String,
    ty: TypeAnn,
    /// The byte offset and the width, when the build's place of the field is known.
    place: Option<(i64, i64)>,
}

/// One declaration of a struct name: its fields in the order of the declaration.
type Layout = Rc<[Field]>;

/// The width and the alignment of a field, as the build lays it out.
#[cfg(feature = "std-surface")]
fn size(ty: &TypeAnn) -> Option<(i64, i64)> {
    let (width, _) = crate::eval::lower::fixed_array_struct::struct_field_width(ty);
    // An inline array is placed by its cells of 8 bytes, another field by its width.
    let align = if matches!(ty, TypeAnn::Array { .. }) {
        8
    } else {
        width
    };
    Some((width, align))
}

/// Without the std surface only the words in front of the first other field have a place.
#[cfg(not(feature = "std-surface"))]
fn size(ty: &TypeAnn) -> Option<(i64, i64)> {
    matches!(ty, TypeAnn::ScalarI64).then_some((8, 8))
}

fn layout<'a>(fields: impl Iterator<Item = (&'a str, &'a TypeAnn)>) -> Layout {
    let mut end = Some(0_i64);
    let placed = fields.map(|(name, ty)| {
        let place = end.and_then(|end| {
            let (width, align) = size(ty)?;
            Some(((end + align - 1) / align * align, width))
        });
        end = place.map(|(at, width)| at + width);
        Field {
            name: name.to_string(),
            ty: ty.clone(),
            place,
        }
    });
    placed.collect()
}

/// The integer field of one word at `offset`.
fn word(layout: &[Field], offset: i64) -> Option<(&str, &TypeAnn)> {
    let field = layout.iter().find(|f| f.place == Some((offset, 8)))?;
    // A float and an inline array are no integer word, also at a width of 8 bytes.
    let other = matches!(
        field.ty,
        TypeAnn::Array { .. } | TypeAnn::ScalarF32 | TypeAnn::ScalarF64
    );
    (!other).then_some((field.name.as_str(), &field.ty))
}

/// Can this declaration have built a record with these fields? A literal writes them in any
/// order.
fn fits(layout: &[Field], record: &[(String, Value)]) -> bool {
    let mut declared = layout.iter();
    record.len() == layout.len()
        && declared.all(|field| record.iter().any(|held| field.name == held.0))
}

/// Are the words of `record` in the order of its literal also where the declaration puts them?
fn plain(layout: &[Field], record: &[(String, Value)]) -> bool {
    let mut both = (0_i64..).zip(layout.iter().zip(record));
    record.len() == layout.len()
        && both.all(|(i, (field, held))| field.name == held.0 && field.place == Some((8 * i, 8)))
}

/// The last part of a name: `Pair` of `crate.side.Pair`.
fn last(name: &str) -> &str {
    name.rsplit('.').next().unwrap_or(name)
}

/// The structs of the loaded program with the name `bare`, whether one of them is not of std,
/// and whether a program is loaded.
#[cfg(feature = "std-surface")]
fn of_modules(bare: &str) -> (Vec<Layout>, bool, bool) {
    crate::ir::with_global_enums(|g| {
        let mut all = Vec::new();
        let mut own = false;
        for (key, (fields, types)) in &g.qualified_structs {
            if last(key) == bare {
                own |= !key.trim_start_matches("crate.").starts_with("std.");
                // As written: a raw word behind an alias of another module stays unplaced.
                #[cfg(feature = "cross-module-imports")]
                let types = g.written_fields.get(key).unwrap_or(types);
                all.push(layout(fields.iter().map(String::as_str).zip(types)));
            }
        }
        (all, own, !g.qualified_structs.is_empty())
    })
}

#[cfg(not(feature = "std-surface"))]
fn of_modules(_bare: &str) -> (Vec<Layout>, bool, bool) {
    (Vec::new(), false, false)
}

/// The struct `bare` of the std sources, for an evaluation that has loaded no program: a record
/// of std can stand there too.
#[cfg(feature = "std-surface")]
fn of_std(bare: &str) -> Option<Layout> {
    let (fields, types) = crate::project::std_struct_schema::bundled_struct_schema(bare)?;
    Some(layout(fields.iter().map(String::as_str).zip(types)))
}

#[cfg(not(feature = "std-surface"))]
fn of_std(_bare: &str) -> Option<Layout> {
    None
}

/// `all` and the type aliases of the loaded program, each by the last part of its name.
#[cfg(feature = "cross-module-imports")]
fn with_module_aliases(mut all: Vec<(String, TypeAnn)>) -> Vec<(String, TypeAnn)> {
    crate::ir::with_global_enums(|g| {
        let written = g.qualified.written_aliases();
        all.extend(written.map(|(key, target)| (last(key).to_string(), target.clone())));
    });
    all
}

#[cfg(not(feature = "cross-module-imports"))]
fn with_module_aliases(all: Vec<(String, TypeAnn)>) -> Vec<(String, TypeAnn)> {
    all
}

/// Does `ty` name an alias that may stand for something else than a word of 8 bytes? The
/// aliases of the declaring module are resolved before.
fn behind_alias(ty: &TypeAnn, aliases: &[(String, TypeAnn)]) -> bool {
    match ty {
        TypeAnn::Named(name) => aliases
            .iter()
            .any(|(alias, target)| alias == last(name) && *target != TypeAnn::ScalarI64),
        TypeAnn::Array { element, .. } => behind_alias(element, aliases),
        _ => false,
    }
}

/// What the program says about one struct name.
struct Facts {
    layouts: Vec<Layout>,
    /// A type alias names such a struct, or has its name.
    aliased: bool,
    /// A type alias has this name and stands for a type of another name.
    renames: bool,
    /// A field of such a struct has a type behind an alias of another module.
    unplaced: bool,
}

/// The declarations of the evaluation that runs.
#[derive(Default)]
struct Known {
    /// The structs of the evaluated items: all there are where no program is loaded.
    items: HashMap<String, Vec<Layout>>,
    /// The type aliases of the evaluated items.
    aliases: Vec<(String, TypeAnn)>,
    /// Per last part of a name, its facts, collected at the first access.
    facts: HashMap<String, Rc<Facts>>,
}

thread_local! {
    static KNOWN: RefCell<Known> = RefCell::new(Known::default());
}

/// Restores the declarations of the enclosing eval on every exit path.
pub(in crate::eval::record_store) struct DeclaredWordsGuard(Known);

impl Drop for DeclaredWordsGuard {
    fn drop(&mut self) {
        KNOWN.with(|known| *known.borrow_mut() = std::mem::take(&mut self.0));
    }
}

fn collect(items: &[Node], all: &[Node], local: &mut Option<LocalTypeAliases>, out: &mut Known) {
    for item in items {
        match item {
            Node::StructDef { name, fields, .. } => {
                let local = local.get_or_insert_with(|| LocalTypeAliases::new(all));
                let types: Vec<TypeAnn> = fields.iter().map(|f| local.resolve(&f.ty)).collect();
                let found = layout(fields.iter().map(|f| f.name.as_str()).zip(&types));
                let name = last(name).to_string();
                out.items.entry(name).or_default().push(found);
            }
            Node::TypeAlias { name, target, .. } => {
                out.aliases.push((last(name).to_string(), target.clone()));
            }
            Node::Block { stmts, .. } => collect(stmts, all, local, out),
            _ => {}
        }
    }
}

/// Make the struct declarations of `items` the active ones.
pub(in crate::eval::record_store) fn install(items: &[Node]) -> DeclaredWordsGuard {
    let mut known = Known::default();
    collect(items, items, &mut None, &mut known);
    DeclaredWordsGuard(KNOWN.with(|m| std::mem::replace(&mut *m.borrow_mut(), known)))
}

fn facts(bare: &str) -> Rc<Facts> {
    if let Some(facts) = KNOWN.with(|known| known.borrow().facts.get(bare).cloned()) {
        return facts;
    }
    let (mut layouts, own, loaded) = of_modules(bare);
    if !loaded {
        layouts.extend(of_std(bare));
    }
    let of_items = KNOWN.with(|known| {
        let known = known.borrow();
        // A loaded program holds the structs of the evaluated items also.
        if !own {
            let items = known.items.get(bare).into_iter().flatten();
            layouts.extend(items.cloned());
        }
        known.aliases.clone()
    });
    let aliases = with_module_aliases(of_items);
    let aliased = aliases.iter().any(|(alias, target)| {
        alias == bare || matches!(target, TypeAnn::Named(of) if last(of) == bare)
    });
    let renames = aliases.iter().any(|(alias, target)| {
        alias == bare && matches!(target, TypeAnn::Named(of) if last(of) != bare)
    });
    let mut fields = layouts.iter().flat_map(|layout| layout.iter());
    let unplaced = fields.any(|field| behind_alias(&field.ty, &aliases));
    let facts = Rc::new(Facts {
        layouts,
        aliased,
        renames,
        unplaced,
    });
    KNOWN.with(|known| {
        let mut known = known.borrow_mut();
        known.facts.insert(bare.to_string(), Rc::clone(&facts));
    });
    facts
}

/// The field of the record `name` that stands at `offset`, when every declaration with this name
/// says the same; else why a test run can not tell.
pub(super) fn field_at(
    name: &str,
    record: &[(String, Value)],
    offset: i64,
) -> Result<String, String> {
    let bare = last(name);
    let facts = facts(bare);
    if !facts.layouts.iter().any(|layout| fits(layout, record)) {
        return Err(format!(
            "which struct `{name}` names for a record with these fields is not known in a \
             test run: read the field by its name"
        ));
    }
    // A literal by that alias is a record of another struct than the one of this name.
    if facts.renames {
        return Err(format!(
            "`{bare}` is the name of a struct and of a type alias in this program, so a raw \
             word of it can not be read in a test: read the field by its name"
        ));
    }
    if facts.unplaced {
        return Err(format!(
            "a field of the struct `{bare}` has the type of an alias of another module, so a \
             raw word of it can not be read in a test: read the field by its name"
        ));
    }
    // A literal that is written by an alias has its words in the order of the literal.
    let mut layouts = facts.layouts.iter();
    if facts.aliased && layouts.any(|layout| fits(layout, record) && !plain(layout, record)) {
        return Err(format!(
            "the struct `{bare}` has a type alias and this record is not one of words of 8 \
             bytes in the order of its declaration, so a raw word of it can not be read in a \
             test: read the field by its name"
        ));
    }
    let mut words = facts.layouts.iter().map(|layout| word(layout, offset));
    let first = words.next().flatten();
    let agreed = words.all(|other| other == first);
    if let (Some((field, _)), true) = (first, agreed) {
        return Ok(field.to_string());
    }
    if facts.layouts.windows(2).all(|pair| pair[0] == pair[1]) {
        return Err(format!(
            "`{bare}` has no integer field of one word at offset {offset}"
        ));
    }
    Err(format!(
        "the struct `{bare}` is declared with more than one layout in this program, so a raw \
         word of it can not be read in a test: read the field by its name"
    ))
}
