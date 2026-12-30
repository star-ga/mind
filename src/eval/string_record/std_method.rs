// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A method of a string or of a std collection: whose function it means, and what that function
//! gives. Every pass asks here. As in a build, it means the function of std and never a function
//! of the program with the same name. The evaluator writes it as a call, such as `s.len()` as
//! `string_len(s)`; that call keeps the name and gets an empty place, which no call of a source
//! text has.

#[cfg(feature = "std-surface")]
use std::cell::RefCell;
#[cfg(feature = "std-surface")]
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use crate::ast::Span;
#[cfg(feature = "std-surface")]
use crate::ast::{FnDefData, Literal, Module, Node, TypeAnn};
#[cfg(feature = "std-surface")]
use crate::project::std_struct_schema::bundled_struct_schema;

use super::super::UserFn;

/// Is `name` the type of a string, a vector, a map or a set of std? `own` says whether the module
/// declares an enum or a struct of that name itself: such a type keeps its own methods in every
/// pass, and so does one that a file declares which the current file imports.
#[cfg(feature = "std-surface")]
pub(in crate::eval) fn of_std(name: &str, own: impl Fn(&str) -> bool) -> bool {
    match name {
        "std.string.String" | "std.vec.Vec" | "std.map.Map" => true,
        "array" | "map" | "set" | "string" | "String" | "Vec" | "Map" => {
            !own(name) && !declared_elsewhere(name)
        }
        _ => false,
    }
}

/// Has the program an enum or a struct of this name that the current file can see?
#[cfg(feature = "std-surface")]
pub(in crate::eval) fn declared_elsewhere(name: &str) -> bool {
    #[cfg(feature = "cross-module-imports")]
    if let Some(seen) = seen_by_this_file(name) {
        return seen;
    }
    // Nothing is recorded about the file and its imports: any enum of the name, or a struct with
    // other fields than the one of std.
    let (is_enum, fields) = crate::ir::with_global_enums(|g| {
        let fields = g.structs.get(name).map(|(names, _)| names.clone());
        (g.names.iter().any(|known| known == name), fields)
    });
    // The records of std are read only for a struct of the name: the first read parses each module
    // of std, which a program without such a struct never pays for.
    let other = |own: Vec<String>| bundled_struct_schema(name).is_none_or(|(std, _)| *std != own);
    is_enum || fields.is_some_and(other)
}

/// Does this file, or a file that it imports, declare an enum or a struct `name` of the program,
/// with whatever fields, or can a value of that name come from no other type (`declared_behind`)?
/// It is the rule by which a build names the function of a method. `None` when the imports of the
/// file are not recorded.
#[cfg(all(feature = "std-surface", feature = "cross-module-imports"))]
fn seen_by_this_file(name: &str) -> Option<bool> {
    use crate::qualified_enums::{canonical_module, current_module_path, declared_behind};
    use crate::qualified_enums::{declaring_module, resolve_alias_target};

    // The test runner types and runs the function of an imported file as one of that file.
    let file = canonical_module(&super::super::current_eval_owner().or_else(current_module_path)?);
    let imports = crate::ir::with_global_enums(|g| g.qualified.module_imports.get(&file).cloned())?;
    let declares = |module: &String| {
        let module = canonical_module(module);
        let of_std = module.trim_start_matches("crate.").starts_with("std.");
        let key = format!("{module}.{name}");
        !of_std
            && declaring_module(&key).is_some()
            && resolve_alias_target(&key, &imports).is_none()
    };
    let seen = std::iter::once(&file).chain(&imports).any(declares);
    Some(seen || declared_behind(&file, name))
}

/// The function of std that `method` of a value of the type `name` means, such as `string_slice`.
/// `None` when the type is not one of std or std has no such function: the program's method.
#[cfg(feature = "std-surface")]
pub(in crate::eval) fn meant(
    name: &str,
    method: &str,
    own: impl Fn(&str) -> bool,
) -> Option<String> {
    of_std(name, own).then(|| of_collection(name, method))?
}

/// [`meant`] for a value that is known to be a text, a list, a map or a set of std (`string`,
/// `array`, `map`, `set`): a type `map` of the program does not change what a `map<K, V>` is.
#[cfg(feature = "std-surface")]
pub(in crate::eval) fn of_collection(name: &str, method: &str) -> Option<String> {
    let bare = name.rsplit('.').next().unwrap_or(name).to_lowercase();
    let prefix = match bare.as_str() {
        "array" => "vec",
        "set" => "map",
        other => other,
    };
    let function = format!("{prefix}_{method}");
    if crate::eval::lower::map_methods::is_added(&function) {
        return None;
    }
    let of_std = crate::test::std_import_fns::std_link_set::runtime_stands_first(&function);
    of_std.then_some(function)
}

/// The functions of std that a method of a text, a list or a map can have the name of.
#[cfg(all(feature = "std-surface", feature = "cross-module-imports"))]
pub(in crate::eval) fn names_of_methods() -> impl Iterator<Item = &'static str> {
    use crate::test::std_import_fns::std_link_set::runtime_support_exports;

    let of = |name: &&str| {
        let kind = name.split_once('_').map(|(kind, _)| kind);
        matches!(kind, Some("string" | "vec" | "map"))
            && !crate::eval::lower::map_methods::is_added(name)
    };
    runtime_support_exports().iter().copied().filter(of)
}

/// Does `method` of a value of the type `name` stay the one of std beside an `impl` of the
/// program? A statement that changes a list, a map or a set stores the new one back, so its
/// result is no other value. And `len` of the records `Vec` and `Map` is the read of their field.
#[cfg(feature = "std-surface")]
pub(in crate::eval) fn stays(name: &str, method: &str) -> bool {
    match name.rsplit('.').next().unwrap_or(name) {
        "array" | "map" | "set" => matches!(method, "push" | "insert" | "add"),
        "Vec" | "Map" => method == "len",
        _ => false,
    }
}

/// The function `function` as std writes it; `None` for one that std does not write, which the
/// runtime has alone.
#[cfg(feature = "std-surface")]
fn written_by_std(function: &str) -> Option<&'static FnDefData> {
    let module = format!("std.{}", function.split_once('_')?.0);
    let ast = crate::project::stdlib::bundled_module_ast(&module)?;
    ast.items.iter().find_map(|item| match item {
        Node::FnDef(fd, _) if fd.name == function => Some(&**fd),
        _ => None,
    })
}

/// The number of parameters of the function of std `function`: the one that std writes, or that of
/// a function which the runtime has alone.
#[cfg(feature = "std-surface")]
pub(in crate::eval) fn count(function: &str) -> Option<usize> {
    if let Some(fd) = written_by_std(function) {
        return Some(fd.params.len());
    }
    match function {
        "string_trim" | "string_to_utf8_bytes" | "string_from_utf8_bytes" => Some(1),
        "map_keys" | "vec_pop" => Some(1),
        "string_split" | "vec_remove" => Some(2),
        _ => None,
    }
}

/// The parameter types and the result that std declares for its function `function`.
#[cfg(feature = "std-surface")]
pub(in crate::eval) fn declared(function: &str) -> Option<(Vec<TypeAnn>, Option<TypeAnn>)> {
    let fd = written_by_std(function)?;
    let params = fd.params.iter().map(|param| param.ty.clone());
    Some((params.collect(), fd.ret_type.clone()))
}

/// The parameters of [`declared`] as the arguments of a call are judged: `None` for an element or
/// a key of a collection, which std holds in an `i64` whatever its type is.
#[cfg(feature = "std-surface")]
pub(in crate::eval) fn judged(function: &str) -> Option<Vec<Option<TypeAnn>>> {
    let held = |name: &str| name == "value" || name == "key";
    let params = written_by_std(function)?.params.iter();
    Some(
        params
            .map(|param| (!held(&param.name)).then(|| param.ty.clone()))
            .collect(),
    )
}

/// The result of [`declared`].
#[cfg(feature = "std-surface")]
pub(in crate::eval) fn declared_result(function: &str) -> Option<TypeAnn> {
    declared(function)?.1
}

/// The place of a call that is written for a method call on a record of std.
#[cfg(feature = "std-surface")]
pub(in crate::eval) fn made(span: Span) -> Span {
    Span::new(span.end(), span.end())
}

/// The place of the call that is written for `receiver.method(..)` at `span`: `made` for a
/// string value, which is passed as an argument, and for the type name of the strings of std. A
/// static method of a `String` of the program (`own_string`) keeps its place.
#[cfg(feature = "std-surface")]
pub(in crate::eval) fn place(receiver: &Node, passed: bool, own_string: bool, span: Span) -> Span {
    let type_name = matches!(receiver, Node::Lit(Literal::Ident(name), _)
        if name == "string" || name == "String" && !own_string);
    match passed || type_name {
        true => made(span),
        false => span,
    }
}

/// The functions that a method written as one call name can run. They depend on that name and
/// on the bundled std only: they are made once for each name, not for each call.
#[cfg(feature = "std-surface")]
struct Names {
    /// The symbol in a std module that the project supplies.
    project: String,
    bundled: String,
    /// Does the bundled module write the function?
    written: bool,
}

#[cfg(feature = "std-surface")]
fn names(callee: &str) -> Option<Rc<Names>> {
    use crate::eval::module_bindings::owned_symbol;

    thread_local! {
        static NAMES: RefCell<BTreeMap<String, Rc<Names>>> = RefCell::default();
    }
    if let Some(found) = NAMES.with(|names| names.borrow().get(callee).cloned()) {
        return Some(found);
    }
    let module = format!("std.{}", callee.split_once('_')?.0);
    let ast = crate::project::stdlib::bundled_module_ast(&module);
    let written = ast.is_some_and(|ast| {
        let is = |item: &Node| matches!(item, Node::FnDef(fd, _) if fd.name == callee);
        ast.items.iter().any(is)
    });
    let made = Rc::new(Names {
        project: owned_symbol(&format!("crate.{module}"), callee),
        bundled: owned_symbol(&module, callee),
        written,
    });
    NAMES.with(|names| {
        names
            .borrow_mut()
            .insert(callee.to_string(), Rc::clone(&made))
    });
    Some(made)
}

#[cfg(feature = "std-surface")]
thread_local! {
    /// [`program_names`] of the installed function table, once it was asked for.
    static DEFINED: RefCell<Option<Rc<BTreeSet<String>>>> = RefCell::default();
}

/// Another function table is installed: the names of the one before do not count.
pub(in crate::eval) fn installed() {
    #[cfg(feature = "std-surface")]
    DEFINED.with(|defined| defined.borrow_mut().take());
}

/// Does a file of the program, not a module of std, define a function `name`?
#[cfg(feature = "std-surface")]
fn program_defines(name: &str) -> bool {
    let known = DEFINED.with(|defined| defined.borrow().clone());
    let names = known.unwrap_or_else(|| {
        let names = Rc::new(program_names());
        DEFINED.with(|defined| *defined.borrow_mut() = Some(Rc::clone(&names)));
        names
    });
    names.contains(name)
}

/// The names of the functions that the files of the program define in the installed table.
#[cfg(feature = "std-surface")]
fn program_names() -> BTreeSet<String> {
    use crate::eval::module_bindings::{symbol_display_name, symbol_owner};

    let of_std = |owner: &str| owner.trim_start_matches("crate.").starts_with("std.");
    // A forwarder only gives the call on to an owned symbol: it defines nothing.
    let forwards = |body: &[Node]| {
        let call = match body {
            [
                Node::Return {
                    value: Some(value), ..
                },
            ] => Some(&**value),
            [call] => Some(call),
            _ => None,
        };
        matches!(call, Some(Node::Call { callee, .. }) if symbol_owner(callee).is_some())
    };
    super::super::FN_TABLE.with(|table| {
        let table = table.borrow();
        let own = table.iter().filter(|(symbol, found)| {
            !symbol_owner(symbol).is_some_and(of_std) && !forwards(&found.body)
        });
        own.map(|(symbol, _)| symbol_display_name(symbol).to_string())
            .collect()
    })
}

/// Can a function with `params` take a value of the type `owner` first: a text for a text, a
/// list or a map for one of those?
#[cfg(feature = "std-surface")]
pub(in crate::eval) fn takes(owner: &str, params: &[TypeAnn]) -> bool {
    let of = match params.first() {
        Some(TypeAnn::Ref { target, .. }) => target,
        Some(of) => of,
        None => return false,
    };
    let (TypeAnn::Named(name) | TypeAnn::Generic { name, .. }) = of else {
        return false;
    };
    let kind = |name: &str| match name.rsplit('.').next().unwrap_or(name) {
        "string" | "String" => Some("text"),
        "Vec" | "array" => Some("list"),
        "Map" | "map" | "set" => Some("map"),
        _ => None,
    };
    kind(owner).is_some() && kind(owner) == kind(name)
}

/// The functions of `module` that take a text first and that an `impl` gives, or that take another
/// number of values than the one of std with the same name, each with its number: a method of a text
/// with that many means them.
#[cfg(feature = "std-surface")]
pub(in crate::eval) fn text_functions(module: &Module) -> BTreeSet<(String, usize)> {
    let of_impl = crate::eval::callees::impls_for_std(module);
    let aliases = crate::eval::type_aliases::LocalTypeAliases::new(&module.items);
    let other = |item: &Node| {
        let Node::FnDef(own, _) = item else {
            return None;
        };
        let method = own.name.strip_prefix("string_")?;
        let found = (own.name.clone(), own.params.len());
        if of_impl.contains(&own.name) {
            return Some(found);
        }
        let changes = matches!(method, "push" | "set" | "insert" | "add");
        let std = count(&own.name)?;
        let params: Vec<TypeAnn> = own.params.iter().map(|p| aliases.resolve(&p.ty)).collect();
        let means = !changes && std != params.len() && takes("string", &params);
        means.then_some(found)
    };
    module.items.iter().filter_map(other).collect()
}

/// The records of std that `items` have from a merged module of std, and from nowhere else.
#[cfg(feature = "std-surface")]
pub(in crate::eval) fn merged_records(items: &[Node]) -> BTreeSet<String> {
    let merged = |module: &str| {
        items.iter().any(|item| match item {
            Node::FnDef(fd, _) => crate::eval::module_bindings::symbol_owner(&fd.name)
                .is_some_and(|owner| owner.trim_start_matches("crate.") == module),
            _ => false,
        })
    };
    let one = |record: &str| {
        let is = |item: &&Node| matches!(item, Node::StructDef { name, .. } if name == record);
        items.iter().filter(is).count() == 1
    };
    let of_std = |name: &&str| one(name) && merged(&format!("std.{}", name.to_lowercase()));
    let records = ["Vec", "Map", "String"].into_iter().filter(of_std);
    records.map(str::to_string).collect()
}

/// What runs for the call of `callee` at `span`, when it is written for a method: the function
/// of std, or `None` inside for one that the evaluator has itself or does not have. `None`
/// outside leaves the call to the lookup by name, as for every other call.
#[cfg(feature = "std-surface")]
pub(in crate::eval) fn resolve(callee: &str, span: Span) -> Option<Option<Rc<UserFn>>> {
    use crate::test::std_import_fns::std_link_set as std;

    // Each call of a test comes here, and nearly all have a place: they are out before a name is read.
    if span.start() != span.end() {
        return None;
    }
    // A name that the runtime does not have, or has behind the program, is the program's method.
    let of_std = std::runtime_stands_first(callee)
        || std::runtime_support_exports().contains(callee) && !program_defines(callee);
    if !of_std {
        return None;
    }
    let names = names(callee)?;
    // A std module that the project supplies takes the place of the bundled one and of a function
    // that the evaluator has itself, as in a build. Where a file of the program has a function of
    // this name too, a build gives the method the runtime's own one.
    let has = |name: &str| super::super::FN_TABLE.with(|table| table.borrow().contains_key(name));
    if has(&names.project) && !program_defines(callee) {
        return Some(super::super::fn_table_lookup(&names.project));
    }
    if crate::eval::extern_c_intrinsics::is_runtime_string_fn(callee) {
        return Some(None);
    }
    let found = super::super::fn_table_lookup(&names.bundled)
        .or_else(|| super::super::fn_table_lookup(&names.project));
    if found.is_some() {
        return Some(found);
    }
    // A function that std does not write runs in the runtime only. One that std writes and that
    // is not installed leaves the lookup by name: this run has no std. The function of the
    // program that has the name is not the method.
    (!names.written || program_defines(callee)).then_some(None)
}

#[cfg(not(feature = "std-surface"))]
pub(in crate::eval) fn resolve(_callee: &str, _span: Span) -> Option<Option<Rc<UserFn>>> {
    None
}

#[cfg(all(test, feature = "std-surface", feature = "cross-module-imports"))]
mod tests {
    /// A name without a number would leave a call with another number to the runtime.
    #[test]
    fn each_method_of_std_has_its_number_of_values() {
        let names: Vec<&str> = super::names_of_methods().collect();
        assert!(names.contains(&"string_trim") && names.contains(&"vec_get"));
        let open = names.iter().filter(|name| super::count(name).is_none());
        assert_eq!(open.collect::<Vec<_>>(), Vec::<&&str>::new());
    }
}
