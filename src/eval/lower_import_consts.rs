// Copyright 2026 STARGA Inc.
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

//! Imported-constant resolution for lowering.
//!
//! `crate::ir::module_const_value` unions the per-module const table and the
//! whole-project cross-module table, but `lower_expr`'s `Lit(Ident)` arm
//! consulted it only under `std-surface`. A `cross-module-imports` build
//! without that feature therefore dropped an imported constant the type
//! checker had accepted onto the fail-closed `undefined identifier` panic.
//! This sibling (lower.rs is over its size ceiling) re-opens the lookup
//! unconditionally, with the same const-reference cycle guard, so the panic
//! stays unreachable for every imported constant name resolution accepted —
//! and a constant is never silently emitted as `const 0`.

use std::borrow::Cow;

use super::{HashMap, ast};
use crate::ir::ValueId;

type Scope<'a> = (
    Cow<'a, HashMap<String, ValueId>>,
    Cow<'a, HashMap<String, String>>,
);

/// The variables under which the constant expression `value` is lowered. Its names are those of
/// its module, not of the place that reads the constant: a parameter, a `let` or a loop variable
/// with the name of a constant that `value` reads is no part of it.
pub(super) fn module_scope<'a>(
    value: &ast::Node,
    env: &'a HashMap<String, ValueId>,
    types: &'a HashMap<String, String>,
) -> Scope<'a> {
    let hidden =
        |name: &str| env.contains_key(name) && crate::ir::module_const_value(name).is_some();
    let reads = |node: &ast::Node| matches!(node, ast::Node::Lit(ast::Literal::Ident(name), _) if hidden(name));
    if !crate::type_checker::nerve_walk::any(value, &reads) {
        return (Cow::Borrowed(env), Cow::Borrowed(types));
    }
    let (mut env, mut types) = (env.clone(), types.clone());
    crate::type_checker::nerve_walk::walk(value, &mut |node| {
        if let ast::Node::Lit(ast::Literal::Ident(name), _) = node {
            env.remove(name);
            types.remove(name);
        }
    });
    (Cow::Owned(env), Cow::Owned(types))
}

/// Inline `name`'s constant value through `lower`, or `None` when `name` is
/// not a module/project constant. Cycles (`const A = B; const B = A`) fail
/// loud rather than recursing forever.
pub(super) fn lower_imported_const<T>(
    name: &str,
    lower: impl FnOnce(&ast::Node) -> T,
) -> Option<T> {
    let value = crate::ir::module_const_value(name)?;
    if !crate::ir::begin_resolving_const(name) {
        panic!(
            "const `{name}` is defined in terms of itself (cyclic const \
             reference) — refusing to inline (that would loop)."
        );
    }
    let out = lower(&value);
    crate::ir::end_resolving_const(name);
    Some(out)
}

#[cfg(all(test, feature = "std-surface"))]
#[path = "lower_import_consts_tests.rs"]
mod tests;
