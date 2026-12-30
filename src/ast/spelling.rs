// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the “License”);
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an “AS IS” BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Part of the MIND project (Machine Intelligence Native Design).

//! Surface spelling the parser's desugars would otherwise throw away.

use std::fmt;
use std::ops::{Deref, DerefMut};
use std::sync::LazyLock;

use super::{Attribute, Node, Span};

/// Surface spelling the parser's desugars would otherwise throw away.
///
/// The parser performs semantic desugars and discards how the source was written; the
/// FORMATTER round-trips through this same AST, so every discarded spelling became text
/// `mindc fmt` deleted:
///
///   1. `true` / `false` parsed to `Literal::Int(1)` / `Int(0)` — `bool_literals` below.
///   2. `module NAME { … }` dropped its name and attributes — `module_headers` and
///      `module_attrs` below.
///   3. `use X as Y` never consumed `as Y` — fixed with `Node::Import::alias`.
///   4. `q.fn(args)` / `q.CONST` on an imported module desugared to `fn(args)` / `CONST`,
///      dropping `q` — `call_qualifiers` below.
///
/// The identifier-loss guard in `fmt` catches each of these and refuses to write rather than
/// corrupt the file, so the visible symptom was always the same: a source that can never clear
/// `fmt::drift`, and therefore can never pass `mindc check` at all.
///
/// These tables are keyed by SPAN. Most fields carry formatting alone; the AST nodes the
/// type checker and lowering see are unchanged. `call_qualifiers` is read in four
/// places: qualified POSIX calls use it to retain module ownership when a local extern has
/// the same bare name, `std_qualified` reads it to tell a `std.dns` / `std.entropy` world
/// call from a user function of the same bare name, `opt::collapse` leaves a loop that
/// reads a name of another module as it is written, and a `print` or `println` behind a
/// module name is never the one of the `io` module.
///
/// THE RULE for the next spelling that needs preserving:
///
/// * A new FIELD on an existing node is safe — it is additive, and every existing match arm
///   keeps compiling and keeps meaning what it meant. `Import::alias` and `Export::category`
///   are that shape.
/// * A new VARIANT in an enum that consumers match is NOT safe. Exhaustive matches fail loudly
///   (fine), but every `_ =>` and every `if let` that tested only the old variant fails
///   SILENTLY. A `Literal::Bool` variant was tried first for (1): `mindc check` returned 0
///   while `build` panicked ("no IR lowering for `Lit` in value position"), and constant
///   folding, comptime evaluation, SCEV and autodiff stopped treating a bool as a constant,
///   which changes the mic@3 digest of any program containing `true`. Spelling that would
///   need a new variant belongs HERE instead.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SourceSpelling {
    /// `(span of the desugared literal, the spelling)` per `true` / `false` source literal.
    ///
    /// The parser emits `Literal::Int(1)` / `Int(0)` for these, so every value consumer sees
    /// exactly the integer it always saw.
    ///
    /// The type of a constant and the comparison by parts read this table: a `true` is a `bool`
    /// there and no number. The formatter reads the words of a source from its text
    /// (`src/fmt/printer/source.rs`), so `module_headers`, `paren_asserts` and `path_qualifiers`
    /// have no reader in the compiler today. They stay as the record of what the desugars drop.
    pub bool_literals: Vec<(Span, bool)>,
    /// `(span of the transparent Block, dotted module path)` per `module NAME { … }` header.
    pub module_headers: Vec<(Span, String)>,
    /// `(span of the transparent Block, attributes)` per ATTRIBUTED `module NAME { … }` header,
    /// so `#[protection] module m { … }` keeps its attribute through the formatter. A for-each
    /// loop is here too: `Node::ForEach` has no attributes.
    pub module_attrs: Vec<(Span, Vec<Attribute>)>,
    /// `(span of the desugared node, receiver as written)` per module-qualified reference —
    /// both `q.fn(args)` calls and `q.CONST` value reads, which desugar to a bare `Call` and a
    /// bare `Ident` respectively and lose `q` either way.
    pub call_qualifiers: Vec<(Span, String)>,
    /// Spans of the `assert` statements written `assert(cond, "msg")`: the condition and the
    /// message inside one pair of parentheses, which the parser splits into both fields.
    pub paren_asserts: Vec<Span>,
    /// `(name of the binding, path, member, does the value have the member)` per reference in
    /// `call_qualifiers` with `.` whose head is also a local binding at that place. The type
    /// checker refuses such a binding (`E2730`, `type_checker/local_qualifier.rs`).
    pub local_heads: Vec<(Span, Span, String, bool)>,
    /// Spans in `call_qualifiers` whose qualifier was written with `::` (`m::f(x)`) rather
    /// than `.`.
    pub path_qualifiers: Vec<Span>,
    /// Spans of the `{ … }` of each statement list whose last statement ends in `;`: of a
    /// block, a branch, an arm, a loop, a `region` and a function. `{ f(); }` and `{ f() }`
    /// have the same node, but only the second one has a value. The type check reads this.
    pub semicolon_braces: Vec<Span>,
    /// Spans of the `vec_new()` / `map_new()` calls that the parser makes for
    /// `array<T>.new()`, `map<K, V>.new()` and `set<T>.new()`.
    pub collection_ctors: Vec<Span>,
    /// `(span, value, nearest f32 of the text)` per float literal whose value rounds to another
    /// `f32` than its text: a place of the type `f32` takes the third one.
    pub single_floats: Vec<(Span, f64, f32)>,
    /// `(end, word)` per decimal integer literal above the largest `i64`. Alone it is the number that
    /// it writes; one in base 16, 8 or 2 writes the 64 bits of the word.
    pub whole_numbers: Vec<(usize, i64)>,
    /// The functions that `eval::desugar_traits` makes of the `impl` blocks, each with the type
    /// that its block names: `string_len` can be of `string` and of a struct `String`. The check
    /// of the number of arguments of a method call reads them, after the blocks are dropped.
    pub impl_functions: std::collections::BTreeMap<String, String>,
    /// `(place of the statement list, name as written, types of the parameters)` per function that
    /// a function declares: the parser makes it a function of the file under a name of its own
    /// (`parser/unit_variants/scoped_names.rs`), and it is seen in its list only.
    pub inner_functions: Vec<(Span, String, Vec<super::TypeAnn>)>,
    /// The place of each method call on a `const` of a function, or on a part of it, and the name
    /// of that constant: the parser writes the constant as a `let`.
    pub on_const: std::collections::BTreeMap<(usize, usize), String>,
    /// The place of each `type` of a function that a line above it or a function inside reads, and
    /// the text of the warning about it.
    pub outer_types: std::collections::BTreeSet<(usize, usize, String)>,
    /// The place of each name that an argument is written with (`f(name = value)`), by the place
    /// of its value. Only these are names: a comment or another `=` in front of a value is none.
    pub argument_names: ArgumentNames,
    /// Where each constant and each type alias without `pub` starts: these nodes have no
    /// `is_pub`. A module that is put together from others names none here.
    pub private_starts: std::collections::BTreeSet<usize>,
}

/// [`SourceSpelling::argument_names`].
pub type ArgumentNames = std::collections::BTreeMap<(usize, usize), Span>;

/// Does `;` end the list whose last statement is `last` and whose `}` is in `form`? `braces` is
/// [`SourceSpelling::semicolon_braces`]. Of the braces that end after `last`, its own is the
/// first one, when it is recorded.
pub(crate) fn ends_in_semicolon(braces: &[Span], last: &Node, form: Span) -> bool {
    let (from, to) = (last.span().start(), last.span().end());
    let own = braces.partition_point(|b| b.end() <= to);
    braces
        .get(own)
        .is_some_and(|b| form.start() <= b.start() && b.start() < from && b.end() <= form.end())
}

impl SourceSpelling {
    /// Is `item`, a constant or a type alias, written with `pub`?
    #[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
    pub(crate) fn is_pub(&self, item: &Node) -> bool {
        !self.private_starts.contains(&item.span().start())
    }
}

/// The [`SourceSpelling`] of a module. Most of its tables are empty in most modules, so there is
/// no record before the parser writes the first row, and a module stays small when it is moved.
#[derive(Clone, Default)]
pub struct Spellings(Option<Box<SourceSpelling>>);

impl Deref for Spellings {
    type Target = SourceSpelling;

    fn deref(&self) -> &SourceSpelling {
        static NONE: LazyLock<SourceSpelling> = LazyLock::new(SourceSpelling::default);
        self.0.as_deref().unwrap_or_else(|| &NONE)
    }
}

impl DerefMut for Spellings {
    fn deref_mut(&mut self) -> &mut SourceSpelling {
        self.0.get_or_insert_default()
    }
}

impl PartialEq for Spellings {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl fmt::Debug for Spellings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (**self).fmt(f)
    }
}

impl Spellings {
    /// What a module keeps when items of other files join it: the words of its literals, and those
    /// of the numbers in the files of `joined`.
    pub(crate) fn literals(self, joined: Option<&Self>) -> Self {
        let own = self.0.map(|own| *own).unwrap_or_default();
        let mut kept = SourceSpelling {
            bool_literals: own.bool_literals,
            single_floats: own.single_floats,
            whole_numbers: own.whole_numbers,
            ..SourceSpelling::default()
        };
        if let Some(joined) = joined {
            kept.single_floats.extend(&joined.single_floats);
            kept.whole_numbers.extend(&joined.whole_numbers);
        }
        Self(Some(Box::new(kept)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_record_reads_as_an_empty_one() {
        let none = Spellings::default();
        let mut some = Spellings::default();
        some.whole_numbers.push((3, 4));
        assert_ne!(none, some);
        some.whole_numbers.clear();
        assert!(some.0.is_some() && none.0.is_none() && none == some);
        assert_eq!(
            format!("{none:?}"),
            format!("{:?}", SourceSpelling::default())
        );
        let mut joined = Spellings::default();
        joined.whole_numbers.push((1, 2));
        joined.private_starts.insert(5);
        let kept = none.literals(Some(&joined));
        assert_eq!(kept.whole_numbers, [(1, 2)]);
        assert!(kept.private_starts.is_empty());
    }
}
