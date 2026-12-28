// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Struct schemas as lowering records them, and the bundled std structs'.
//!
//! A project build gives lowering the schema of every struct in the project
//! and the bundled std through the whole-project registry
//! (`build_global_enums`). A single translation unit has no registry, so it
//! reads a std struct's schema from `bundled_struct_schema` instead. Both
//! build each schema with `struct_schema` from the same bundled sources, so
//! the two paths cannot disagree about a std layout.

use std::collections::BTreeMap;
#[cfg(feature = "cross-module-imports")]
use std::collections::BTreeSet;
use std::sync::OnceLock;

use crate::ast::{Field, Node, TypeAnn};
use crate::eval::type_aliases::LocalTypeAliases;
use crate::project::stdlib::{declared_std_module, std_is_bundled, std_sources};
#[cfg(feature = "cross-module-imports")]
use crate::qualified_enums::{canonical_module, qualifier_matches};

/// One struct's lowering schema: field names and field types in declaration
/// order, each type resolved through the declaring module's aliases.
pub(crate) type StructSchema = (Vec<String>, Vec<TypeAnn>);

/// The schema of one `StructDef` whose module has `aliases`.
pub(crate) fn struct_schema(fields: &[Field], aliases: &LocalTypeAliases) -> StructSchema {
    (
        fields.iter().map(|f| f.name.clone()).collect(),
        fields.iter().map(|f| aliases.resolve(&f.ty)).collect(),
    )
}

/// Find the structs whose bare name has several layouts in the project, and write the owner
/// into every struct field and payload that names one, so a chained read uses the layout of its owner.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn own_layouts(enums: &mut crate::ir::GlobalEnums) {
    let bare = |key: &str| {
        key.rsplit_once('.')
            .map_or(key, |(_, tail)| tail)
            .to_string()
    };
    let user = |key: &&String| !key.starts_with("std.");
    let keys = enums.qualified_structs.keys();
    let user_keys = keys.clone().filter(user);
    let named: BTreeSet<String> = user_keys.map(|key| bare(key)).collect();
    // Fields written alike (`it: Item`) differ once their owners are written, so the names
    // with several layouts are searched again until no name is added.
    let mut layouts = BTreeSet::new();
    let mut several = BTreeSet::new();
    loop {
        let before = several.len();
        let mut first = BTreeMap::new();
        for (key, schema) in &enums.qualified_structs {
            let imports = &enums.qualified.module_imports;
            let owned = owned_schema(&layouts, imports, key, schema);
            if *first.entry(bare(key)).or_insert_with(|| owned.clone()) != owned {
                several.insert(bare(key));
            }
        }
        if several.len() == before {
            break;
        }
        // A struct of std gets its owner only beside one of the program with its name.
        let keys = enums.qualified_structs.keys();
        let owned = keys.filter(|key| several.contains(&bare(key)) && named.contains(&bare(key)));
        layouts = owned.cloned().collect();
        // A struct that its module does not export is marked for `own_type`.
        let hidden = layouts.iter().filter(|key| enums.qualified.hides(key));
        let hidden: Vec<String> = hidden.map(|key| format!("!{key}")).collect();
        layouts.extend(hidden);
    }
    enums.owned_layouts = layouts;
    if enums.owned_layouts.is_empty() {
        return;
    }
    let far = unseen_owners(&enums.owned_layouts, &enums.qualified);
    enums.owned_layouts.extend(far);
    for (key, schema) in &mut enums.qualified_structs {
        let imports = &enums.qualified.module_imports;
        let owned = owned_schema(&enums.owned_layouts, imports, key, schema);
        if let Some(last) = enums.structs.get_mut(&bare(key)).filter(|s| *s == schema) {
            *last = owned.clone();
        }
        *schema = owned;
    }
    let registry = &enums.qualified;
    let payloads = registry.payloads_of_owners(&|ty, module| {
        let imports = registry.module_imports.get(module);
        let imports = imports.map_or(&[][..], Vec::as_slice);
        own_type(&enums.owned_layouts, module, imports, ty)
    });
    std::sync::Arc::make_mut(&mut enums.qualified).payload_types = payloads;
}

/// What stands in the name of a struct that nobody can tell between the written name and its module.
const UNSEEN: &str = " (not seen in ";

/// The name of a struct that `module` writes as `name` and does not see. No struct has it, so a
/// read is refused.
#[cfg(feature = "cross-module-imports")]
fn unseen(name: &str, module: &str) -> String {
    let module = module.strip_prefix("crate.").unwrap_or(module);
    let module = if module == "crate" { "main" } else { module };
    format!("{name}{UNSEEN}{})", module.replace('.', "/"))
}

/// The written name and the module of a name that [`own_layouts`] gave to a struct that nobody can
/// tell; `None` for the name of a struct.
pub(crate) fn unseen_parts(name: &str) -> Option<(&str, String)> {
    let (name, module) = name.strip_suffix(')')?.split_once(UNSEEN)?;
    Some((name, module.replace('/', ".")))
}

/// What the mark of [`unseen_owners`] gives for the bare `name`, written in `module`.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn marked(layouts: &BTreeSet<String>, module: &str, name: &str) -> Option<String> {
    let mark = format!("{module}>{name}>");
    let next = layouts.range(mark.clone()..).next()?;
    next.strip_prefix(&mark).map(str::to_string)
}

/// The structs of std that a file names without an import: a text, a list and a map have them.
const EVERYWHERE: [&str; 3] = ["Map", "String", "Vec"];

/// The structs of `layouts` with the bare `name` whose values the program can hold: its own ones,
/// and one of std when a file imports what gives it.
#[cfg(feature = "cross-module-imports")]
fn held<'a>(
    layouts: &'a BTreeSet<String>,
    registry: &'a crate::qualified_enums::Registry,
    name: &'a str,
) -> impl Iterator<Item = &'a String> {
    let named = move |key: &&String| {
        !key.contains(['!', '>']) && key.rsplit_once('.').is_some_and(|(_, tail)| tail == name)
    };
    let all = layouts.iter().filter(named);
    all.filter(|key| !key.starts_with("std.") || registry.reaches_std(key))
}

/// The struct that a program writes for the bare `name` that a module does not see: the ones of
/// other modules, else those of std.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn choices(enums: &crate::ir::GlobalEnums, name: &str) -> Vec<String> {
    let all = held(&enums.owned_layouts, &enums.qualified, name);
    // No other file can name a struct of the main one.
    let all = all.filter(|key| {
        key.rsplit_once('.')
            .is_some_and(|(owner, _)| owner != "crate")
    });
    let (std, own): (Vec<String>, Vec<String>) = all.cloned().partition(|k| k.starts_with("std."));
    if own.is_empty() { std } else { own }
}

/// A mark `module>Name>owner` for each name of a struct of `layouts`: the struct that `module` means
/// by it. A name that the module does not see has no owner: a value of it comes from another module,
/// and neither the imports nor the reader say from which one. Where the program can hold one such
/// struct only, it is that one, and no mark is written.
#[cfg(feature = "cross-module-imports")]
fn unseen_owners(
    layouts: &BTreeSet<String>,
    registry: &crate::qualified_enums::Registry,
) -> Vec<String> {
    let names = layouts
        .iter()
        .filter_map(|key| Some(key.rsplit_once('.')?.1));
    let names: BTreeSet<&str> = names.collect();
    let names: Vec<(&str, Option<String>)> = (names.into_iter())
        .filter(|name| held(layouts, registry, name).nth(1).is_some())
        .map(|name| {
            let of_std =
                |key: &&String| key.starts_with("std.") && key.ends_with(&format!(".{name}"));
            let known = EVERYWHERE
                .contains(&name)
                .then(|| layouts.iter().find(of_std));
            (name, known.flatten().cloned())
        })
        .collect();
    let modules = registry.module_imports.keys();
    let mut marks = Vec::new();
    for module in modules.filter(|module| !module.starts_with("std.")) {
        let imports = &registry.module_imports[module];
        for (name, known) in &names {
            let named = TypeAnn::Named(name.to_string());
            let owner = match own_type(layouts, module, imports, &named) {
                TypeAnn::Named(key) if key != **name => Some(key),
                _ => match registry.meaning_of(name, module) {
                    Some(source) => Some(source).filter(|key| layouts.contains(key)),
                    None => known.clone().or_else(|| Some(unseen(name, module))),
                },
            };
            marks.extend(owner.map(|owner| format!("{module}>{name}>{owner}")));
        }
    }
    marks
}

/// The schema of the struct `key` with the owners of `layouts` written into its field types.
#[cfg(feature = "cross-module-imports")]
fn owned_schema(
    layouts: &BTreeSet<String>,
    imports: &BTreeMap<String, Vec<String>>,
    key: &str,
    schema: &StructSchema,
) -> StructSchema {
    let module = key.rsplit_once('.').map_or("", |(module, _)| module);
    let imports = imports.get(module).map_or(&[][..], Vec::as_slice);
    let types = schema.1.iter();
    let types = types.map(|ty| own_type(layouts, module, imports, ty));
    (schema.0.clone(), types.collect())
}

/// The one key of `keys`; `None` for none and for two different ones.
#[cfg(feature = "cross-module-imports")]
fn only<'a>(mut keys: impl Iterator<Item = &'a String>) -> Option<String> {
    let first = keys.next()?;
    keys.all(|other| other == first).then(|| first.clone())
}

/// The struct of `layouts` that `qualifier.name` means in `module`: the qualifier names the
/// module itself or one of its imports, as a whole or by its last segment.
#[cfg(feature = "cross-module-imports")]
fn qualified_owner(
    layouts: &BTreeSet<String>,
    module: &str,
    imports: &[String],
    qualifier: &str,
    name: &str,
) -> Option<String> {
    let modules = imports.iter().map(String::as_str);
    let found: Vec<String> = modules
        .chain([module])
        .map(canonical_module)
        .filter(|owner| qualifier_matches(qualifier, owner))
        .filter_map(|owner| {
            let short = owner.strip_prefix("crate.").unwrap_or(&owner);
            [format!("{owner}.{name}"), format!("{short}.{name}")]
                .into_iter()
                .find(|key| layouts.contains(key))
        })
        .collect();
    only(found.iter())
}

/// `ty`, written in `module`, with the owner of each struct of `layouts` that it names: the
/// module itself, else the one import that exports the struct, else the one that declares it.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn own_type(
    layouts: &BTreeSet<String>,
    module: &str,
    imports: &[String],
    ty: &TypeAnn,
) -> TypeAnn {
    let own = |ty: &TypeAnn| own_type(layouts, module, imports, ty);
    match ty {
        TypeAnn::Named(name) => {
            let of = |owner: &String| {
                let key = format!("{owner}.{name}");
                [format!("crate.{key}"), key]
                    .into_iter()
                    .find(|key| layouts.contains(key))
            };
            let own = Some(format!("{module}.{name}")).filter(|key| layouts.contains(key));
            let key = match name.rsplit_once('.') {
                Some((qualifier, tail)) => {
                    qualified_owner(layouts, module, imports, qualifier, tail)
                }
                None => own
                    .or_else(|| {
                        let found: Vec<String> = imports.iter().filter_map(of).collect();
                        let open = |key: &&String| !layouts.contains(&format!("!{key}"));
                        only(found.iter().filter(open)).or_else(|| only(found.iter()))
                    })
                    .or_else(|| marked(layouts, module, name)),
            };
            TypeAnn::Named(key.unwrap_or_else(|| name.clone()))
        }
        TypeAnn::Ref { mutable, target } => TypeAnn::Ref {
            mutable: *mutable,
            target: Box::new(own(target)),
        },
        TypeAnn::Slice { mutable, element } => TypeAnn::Slice {
            mutable: *mutable,
            element: Box::new(own(element)),
        },
        TypeAnn::Array { element, length } => TypeAnn::Array {
            element: Box::new(own(element)),
            length: *length,
        },
        TypeAnn::Generic { name, args } => TypeAnn::Generic {
            name: name.clone(),
            args: args.iter().map(own).collect(),
        },
        TypeAnn::Tuple { elements } => TypeAnn::Tuple {
            elements: elements.iter().map(own).collect(),
        },
        other => other.clone(),
    }
}

static SCHEMAS: OnceLock<BTreeMap<String, StructSchema>> = OnceLock::new();

/// The schema of the bundled std struct `name`, as the whole-project registry
/// records it: every std module, `module { … }` blocks transparent, the last
/// declaration of a name wins. Built once per process, like
/// `bundled_std_fn_signatures`.
pub(crate) fn bundled_struct_schema(name: &str) -> Option<&'static StructSchema> {
    static HOMES: [OnceLock<Option<StructSchema>>; 3] = [const { OnceLock::new() }; 3];
    // A program with a text, a list or a map asks for these three only, and each has one home.
    let home = EVERYWHERE.iter().position(|of| *of == name);
    let home = home.filter(|_| std_is_bundled());
    if let Some(at) = home {
        let read = || {
            let module = declared_std_module(["std.map", "std.string", "std.vec"][at])?;
            let mut schemas = BTreeMap::new();
            let aliases = LocalTypeAliases::new(&module.items);
            collect(&module.items, &aliases, &mut schemas);
            schemas.remove(name)
        };
        return HOMES[at].get_or_init(read).as_ref();
    }
    SCHEMAS
        .get_or_init(|| {
            let mut schemas = BTreeMap::new();
            let declares = |text: &str| text.contains("struct ");
            let with_struct = std_sources().iter().filter(|(_, text)| declares(text));
            for module in with_struct.filter_map(|(path, _)| declared_std_module(path)) {
                let aliases = LocalTypeAliases::new(&module.items);
                collect(&module.items, &aliases, &mut schemas);
            }
            schemas
        })
        .get(name)
}

fn collect(items: &[Node], aliases: &LocalTypeAliases, out: &mut BTreeMap<String, StructSchema>) {
    for item in items {
        match item {
            Node::StructDef { name, fields, .. } => {
                out.insert(name.clone(), struct_schema(fields, aliases));
            }
            Node::Block { stmts, .. } => collect(stmts, aliases, out),
            _ => {}
        }
    }
}

#[cfg(all(test, feature = "cross-module-imports"))]
mod tests {
    use super::*;

    /// Every bundled std struct has the same schema on both paths.
    #[test]
    fn bundled_struct_schemas_equal_the_project_registry() {
        let parsed = super::super::stdlib::parsed_stdlib_modules();
        let registry = super::super::build_global_enums(&parsed);
        assert!(
            registry.structs.contains_key("String"),
            "the bundled std must declare String"
        );
        for (name, schema) in &registry.structs {
            assert_eq!(
                bundled_struct_schema(name),
                Some(schema),
                "bundled schema of std struct {name} differs from the project registry"
            );
        }
        let names = bundled_struct_schema("String").map(|(names, _)| names.as_slice());
        assert_eq!(
            names,
            Some(["addr", "len", "cap"].map(String::from).as_slice())
        );
    }

    /// A program without a struct pays for no module of std: the table is built by a parse of
    /// each of them. It is one for the process, so a process of its own compiles the program.
    // Mutant: `std_method::declared_elsewhere` asks for the record before it looks for a struct.
    #[test]
    fn a_program_without_a_struct_reads_no_record_of_std() {
        const ALONE: &str = "MIND_TEST_SCHEMAS_ALONE";
        if std::env::var_os(ALONE).is_some() {
            let source = "pub fn add(a: i64, b: i64) -> i64 { a + b }\n";
            crate::compile_source(source, &Default::default()).expect("the program compiles");
            assert!(SCHEMAS.get().is_none(), "the records of std were read");
            return;
        }
        let name =
            "project::std_struct_schema::tests::a_program_without_a_struct_reads_no_record_of_std";
        let test_program = std::env::current_exe().expect("this test program");
        let out = crate::project::child_env::command(test_program)
            .args(["--exact", name])
            .env(ALONE, "1")
            .output()
            .expect("run the test in a process of its own");
        let said = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && said.contains("1 passed"), "{said}");
    }
}
