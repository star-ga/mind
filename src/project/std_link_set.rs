// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! The std link set of one program: the bundled std modules a native
//! `mindc build` of it compiles from MIND source and links, and the names the
//! runtime support links into every artifact.
//!
//! `mindc test` admits std definitions through this set
//! (`src/test/std_import_fns.rs`), so a test can call exactly what the built
//! program can link. The linked modules are the build's own answer, not a
//! second walk: `substrate_link::substrate_closure` (the closure `mindc build`
//! compiles and archives) minus the modules the project supplies itself
//! (`substrate_link::drop_project_supplied`).
//! `std.vec`, `std.map` and `std.string` are never in that closure: the build
//! links the runtime-support shim for them, so only the names the shim exports
//! ([`runtime_support_exports`]) are linkable, whichever import reached them.
//!
//! A mindc built without the native linker (`mlir-build` and
//! `cross-module-imports` not both on) links no std module, so it has no link
//! set to read. There the set is the program's std import closure without the
//! runtime-support modules; a native-profile test pins it equal to the
//! substrate closure for every shipped module.

use std::collections::{BTreeSet, HashSet};

use crate::ast::{Module, Node};
use crate::parser::ParseError;

/// The std modules a program calls WITHOUT an import: the compiled build
/// resolves their `string_*` / `vec_*` / `map_*` functions through the
/// runtime-support library it links into every artifact, and the std modules
/// themselves call each other this way (std.io builds strings with
/// `string_push_byte` and no import line).
pub(crate) const AMBIENT_STD: [&str; 3] = ["std.string", "std.vec", "std.map"];

// The runtime-support source every artifact links, with each quoted include
// spliced in: the authority on which std names the compiled build can call
// without compiling their module. It is the build's own bundle. With
// `mlir-build` this reads that module (a second `#[path]` mount would put the
// text in the binary twice); without it the file is mounted here, because
// `eval::mlir_build` is not compiled then.
#[cfg(feature = "mlir-build")]
use crate::eval::mlir_build::runtime_src;
#[cfg(not(feature = "mlir-build"))]
#[path = "../eval/mlir_build_runtime_src.rs"]
mod runtime_src;

/// The function names the runtime-support library exports: each `MIND_EXPORT`
/// / `MIND_EXPORT_WEAK` definition of the whole bundle, not of the main file
/// alone (`string_push_byte` lives in an included part).
pub(crate) fn runtime_support_exports() -> &'static HashSet<&'static str> {
    static EXPORTS: std::sync::OnceLock<HashSet<&'static str>> = std::sync::OnceLock::new();
    EXPORTS.get_or_init(|| runtime_src::exported_names().collect())
}

/// Is `name`, a function of the std `module`, in no build? No object of a program has the MIND body
/// of an ambient module: what the runtime support does not give is a private part of that source.
pub(crate) fn in_no_build(module: &str, name: &str) -> bool {
    AMBIENT_STD.contains(&module) && !runtime_support_exports().contains(name)
}

/// The functions of `std.vec` that the runtime support has since release 0.10.9. A function of the
/// program with such a name was the one that a bare call means, in each file, and it stays that.
#[cfg_attr(
    not(all(feature = "cross-module-imports", feature = "mlir-build")),
    allow(dead_code)
)]
pub(crate) const LATE_RUNTIME_FNS: [&str; 2] = ["vec_free", "vec_zeroed"];

/// Does the runtime support give `name` before a function of the program that has it? One of
/// [`LATE_RUNTIME_FNS`] stands behind that function. Who asks what a name means asks here.
#[cfg_attr(
    not(any(feature = "cross-module-imports", feature = "std-surface")),
    allow(dead_code)
)]
pub(crate) fn runtime_stands_first(name: &str) -> bool {
    runtime_support_exports().contains(name) && !LATE_RUNTIME_FNS.contains(&name)
}

/// The `parsed` std `module` with the functions that a build links in the place of its own:
/// [`LATE_RUNTIME_FNS`] of `std.vec`. Each way on which `mindc test` reads std asks here, so a
/// call has one meaning in both engines.
pub(crate) fn as_built(module: &str, mut parsed: Module) -> Result<Module, Vec<ParseError>> {
    if module != "std.vec" {
        return Ok(parsed);
    }
    let items = &mut parsed.items;
    for built in crate::parser::parse(runtime_src::MIND_VEC)?.items {
        let Node::FnDef(def, _) = &built else {
            continue;
        };
        items.retain(|item| !matches!(item, Node::FnDef(own, _) if own.name == def.name));
        items.push(built);
    }
    Ok(parsed)
}

/// What a native build of one program links from std.
pub(crate) struct StdLinkSet {
    linked: BTreeSet<&'static str>,
}

impl StdLinkSet {
    /// The link set of a build whose sources are `program`, where the project
    /// supplies the std modules `project_std` itself.
    pub(crate) fn of_program(program: &str, project_std: Option<&BTreeSet<String>>) -> Self {
        let own = project_std.into_iter().flatten().map(String::as_str);
        Self {
            linked: linked_modules(program, own),
        }
    }

    /// True when the build compiles and links `module` from its MIND source,
    /// so every fn it defines is a linkable symbol.
    pub(crate) fn links_module(&self, module: &str) -> bool {
        self.linked.contains(module)
    }

    /// True when the build can link `name` as defined by std module `module`:
    /// the module is linked, or the runtime support exports the name.
    pub(crate) fn links(&self, module: &str, name: &str) -> bool {
        self.links_module(module) || runtime_support_exports().contains(name)
    }

    /// The linked modules, in name order.
    pub(crate) fn modules(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.linked.iter().copied()
    }
}

/// The modules the native build links for `program`: its substrate closure.
#[cfg(all(feature = "cross-module-imports", feature = "mlir-build"))]
fn linked_modules<'a>(
    program: &str,
    project_std: impl IntoIterator<Item = &'a str>,
) -> BTreeSet<&'static str> {
    use crate::project::substrate_link;
    let mut closure = substrate_link::substrate_closure(std::iter::once(program));
    substrate_link::drop_project_supplied(&mut closure, project_std);
    closure
}

/// No native linker in this mindc: [`import_closure`].
// deferred: would call substrate_link::substrate_closure, stubbed because that
// module is compiled only with the native linker — upgrade path: build
// substrate_link's closure walk in every profile that has the std bundle.
#[cfg(not(all(feature = "cross-module-imports", feature = "mlir-build")))]
fn linked_modules<'a>(
    program: &str,
    project_std: impl IntoIterator<Item = &'a str>,
) -> BTreeSet<&'static str> {
    import_closure(program, project_std)
}

/// The program's std import closure without the runtime-support modules and
/// the project-supplied ones: the link set of a mindc with no native linker.
#[cfg_attr(
    all(feature = "cross-module-imports", feature = "mlir-build"),
    allow(dead_code)
)]
fn import_closure<'a>(
    program: &str,
    project_std: impl IntoIterator<Item = &'a str>,
) -> BTreeSet<&'static str> {
    use crate::project::stdlib::{bundled_module_ast, given_on, std_import_roots, std_sources};
    let own: BTreeSet<&str> = project_std.into_iter().collect();
    let mut linked = BTreeSet::new();
    let Ok(ast) = crate::parser::parse(program) else {
        return linked;
    };
    let mut pending = std_import_roots(&ast);
    pending.extend(given_on::joined(&[&ast], bundled_module_ast));
    while let Some(key) = pending.pop() {
        let Some(&(name, _)) = std_sources().iter().find(|(name, _)| *name == key) else {
            continue;
        };
        if AMBIENT_STD.contains(&name) || own.contains(name) || !linked.insert(name) {
            continue;
        }
        if let Some(module) = bundled_module_ast(name) {
            pending.extend(given_on::plain(module));
        }
    }
    linked
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The runtime-support parse finds the shim's names and none of the
    /// ambient fns it does not define.
    #[test]
    fn runtime_support_exports_are_the_shim_names() {
        let exports = runtime_support_exports();
        for name in [
            "vec_new",
            "vec_len",
            "vec_push",
            "string_push_byte",
            "map_insert",
        ] {
            assert!(exports.contains(name), "{name} must be a shim export");
        }
        for name in ["map_str_key_eq", "vec_bounds_stop", "string_utf8_span"] {
            assert!(!exports.contains(name), "{name} is not a shim export");
        }
    }

    /// What an ambient module gives to a program (`pub`) is in each build of it.
    #[test]
    fn the_runtime_support_has_each_public_function_of_the_ambient_modules() {
        let mut public = 0;
        for module in AMBIENT_STD {
            let ast = crate::project::stdlib::bundled_module_ast(module).expect("bundled");
            for item in &ast.items {
                if let Node::FnDef(def, _) = item {
                    assert_eq!(in_no_build(module, &def.name), !def.is_pub, "{}", def.name);
                    public += usize::from(def.is_pub);
                }
            }
        }
        assert!(public > 30, "{public} functions were read");
    }

    /// The quoted includes of the runtime stub define exports of their own: the
    /// whole-file reader (`mind_fs_read.h`) and the region calls
    /// (`mind_growth.h`). A link set that read the stub text alone, as the
    /// reader did before the bundle read, lacked all six, though every
    /// artifact links them.
    #[test]
    fn runtime_support_exports_include_the_spliced_parts() {
        let exports = runtime_support_exports();
        for name in [
            "__mind_open",
            "is_dir_fd",
            "read_to_string",
            "__mind_region_enter",
            "__mind_region_track",
            "__mind_region_exit",
        ] {
            assert!(exports.contains(name), "{name} must be a bundle export");
        }
        assert!(StdLinkSet::of_program("", None).links("std.fs", "read_to_string"));
    }

    /// With the MLIR back end the runtime bundle this file reads is the
    /// build's own module, not a second `#[path]` mount of the same file (the
    /// bundle text would be in the binary twice, `clippy::duplicate_mod`).
    #[cfg(feature = "mlir-build")]
    #[test]
    fn runtime_bundle_is_mounted_once() {
        let read_here = std::any::type_name_of_val(&runtime_src::exported_names);
        let built =
            std::any::type_name_of_val(&crate::eval::mlir_build::runtime_src::exported_names);
        assert!(built.contains("eval::mlir_build::runtime_src"), "{built}");
        assert_eq!(read_here, built, "a second mount of the runtime bundle");
    }

    /// The set never links an ambient module, at any depth, and never a
    /// project-supplied one; a deep substrate chain is linked whole.
    #[test]
    fn link_set_excludes_ambient_and_project_supplied_modules() {
        let set = StdLinkSet::of_program("import std.toml;\nimport std.tls13_handshake;\n", None);
        for ambient in AMBIENT_STD {
            assert!(
                !set.links_module(ambient),
                "{ambient} is linked by the shim only"
            );
        }
        for module in ["std.toml", "std.tls13_handshake", "std.hkdf", "std.sha256"] {
            assert!(set.links_module(module), "{module} must be linked");
        }
        assert!(set.links("std.vec", "vec_free") && !set.links("std.vec", "vec_bounds_stop"));
        let own: BTreeSet<String> = ["std.sha256".to_string()].into_iter().collect();
        let set = StdLinkSet::of_program("import std.hkdf;\n", Some(&own));
        assert!(set.links_module("std.hkdf") && !set.links_module("std.sha256"));
    }

    /// The native link set IS the build's substrate closure for every shipped
    /// module, and the no-native-linker closure agrees with it apart from the
    /// imported module itself (a bundled non-member, which an explicit import
    /// admits anyway).
    #[cfg(all(feature = "cross-module-imports", feature = "mlir-build"))]
    #[test]
    fn link_set_is_the_substrate_closure_for_every_shipped_module() {
        use crate::project::substrate_link::{SUBSTRATE_MODULES, substrate_closure};
        for (name, _) in crate::project::stdlib::STDLIB_MIND_SOURCES {
            let program = format!("import {name};\n");
            let native = substrate_closure(std::iter::once(program.as_str()));
            let set: BTreeSet<&str> = StdLinkSet::of_program(&program, None).modules().collect();
            assert_eq!(
                set, native,
                "{name}: the link set must be the substrate closure"
            );
            assert_eq!(
                set.contains(name),
                SUBSTRATE_MODULES.contains(name),
                "{name}: linked exactly when it is a substrate member"
            );
            let mut fallback = import_closure(&program, std::iter::empty());
            let mut native = native;
            fallback.remove(name);
            native.remove(name);
            assert_eq!(fallback, native, "{name}: the fallback closure must agree");
        }
    }
}
