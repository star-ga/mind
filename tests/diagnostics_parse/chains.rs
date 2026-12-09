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

use super::rows::{LEVELS, Shape, Source, check_src, probe};

// Parser limit, chains: a long run of operators, casts or trailers builds a left-deep
// tree without recursing, so the nesting limit never sees it, and every later pass
// recurses once per link. The parser bounds the height of the tree instead
// (`MAX_HEIGHT`, 200 in src/parser/limits.rs): one unit per link on a path; an open
// nesting level costs none. Each shape is `(name, source for k links, k_max)`.
pub(super) fn chain_main(expr: String) -> String {
    format!("fn main() -> i64 {{\n    return {expr}\n}}\n")
}

/// `k` arms in one `match`: `k - 1` literal arms and the wildcard.
pub(super) fn arms_main(k: usize) -> String {
    let arms: String = (0..k.saturating_sub(1))
        .map(|i| format!("        {i} => {},\n", i + 1))
        .collect();
    format!(
        "fn main() -> i64 {{\n    let x = 3\n    return match x {{\n{arms}        _ => 0,\n    }}\n}}\n"
    )
}

pub(super) fn chain_shapes() -> Vec<Shape> {
    type Row = (&'static str, fn(usize) -> String, usize);
    let rows: Vec<Row> = vec![
        // Lowering nests the arms of a `match` into an `else` chain.
        ("arms", arms_main, 201),
        ("add", |k| chain_main(format!("1{}", " + 1".repeat(k))), 200),
        (
            "as",
            |k| chain_main(format!("1{}", " as i64".repeat(k))),
            200,
        ),
        (
            "and",
            |k| chain_main(format!("1{}", " && 1".repeat(k))),
            100,
        ),
        ("or", |k| chain_main(format!("1{}", " || 1".repeat(k))), 100),
        (
            "method",
            |k| chain_main(format!("x{}", ".f()".repeat(k))),
            201,
        ),
        (
            "index",
            |k| chain_main(format!("x{}", "[0]".repeat(k))),
            201,
        ),
        ("field", |k| chain_main(format!("x{}", ".a".repeat(k))), 201),
        (
            "elem",
            |k| chain_main(format!("x{}", " .+ x".repeat(k))),
            200,
        ),
        (
            "try",
            |k| {
                format!(
                    "fn main() -> Result<i64, i64> {{\n    return x{}\n}}\n",
                    "?".repeat(k)
                )
            },
            201,
        ),
        // The heaviest mixes: 256 levels (the body block and 255 more) around the longest chain.
        (
            "deep_add",
            |k| {
                chain_main(format!(
                    "{}1{}{}",
                    "(".repeat(LEVELS - 1),
                    " + 1".repeat(k),
                    ")".repeat(LEVELS - 1)
                ))
            },
            200,
        ),
        (
            "deep_and",
            |k| {
                chain_main(format!(
                    "{}1{}{}",
                    "(".repeat(LEVELS - 1),
                    " && 1".repeat(k),
                    ")".repeat(LEVELS - 1)
                ))
            },
            100,
        ),
        (
            "deep_block",
            |k| {
                format!(
                    "fn main() -> i64 {{\n{}    return 1{}\n{}    return 0\n}}\n",
                    "if 1 == 1 {\n".repeat(LEVELS - 1),
                    " + 1".repeat(k),
                    "}\n".repeat(LEVELS - 1)
                )
            },
            200,
        ),
        // A lone trailer is a level, not a link: 254 nested indexes cost no unit.
        (
            "deep_index",
            |k| {
                chain_main(format!(
                    "{}x{}{}",
                    "a[".repeat(LEVELS - 2),
                    "[0]".repeat(k),
                    "]".repeat(LEVELS - 2)
                ))
            },
            201,
        ),
    ];
    let boxed = |(name, source, k): Row| (name.to_string(), Box::new(source) as Source, k, None);
    rows.into_iter().map(boxed).collect()
}

#[test]
fn chain_limit_boundary_is_pinned() {
    for shape in chain_shapes() {
        probe(None, shape, "taller than the parser limit of 200");
    }
}

#[test]
fn chains_add_up_along_a_path_and_not_across_siblings() {
    // Each level wraps the level below in parentheses and adds `m` links after it:
    // the path through the tree is `d * m` links tall, though no single run of links
    // is longer than `m`.
    let pyramid = |d: usize, m: usize| {
        let mut e = String::from("1");
        for _ in 0..d {
            e = format!("({e}){}", " + 1".repeat(m));
        }
        chain_main(e)
    };
    for (what, src) in [("20x20", pyramid(20, 20)), ("100x2000", pyramid(100, 2000))] {
        let (code, text) = check_src(&src);
        assert!(
            code == Some(1) && text.contains("E1108"),
            "pyramid {what}: {text}"
        );
    }
    let (_, text) = check_src(&pyramid(5, 30));
    assert!(!text.contains("E1108"), "5 x 30 fits: {text}");
    // The same number of links in sibling arguments sit side by side.
    let arg = format!("1{}", " + 1".repeat(100));
    let (_, text) = check_src(&chain_main(format!("f({})", vec![arg; 50].join(", "))));
    assert!(
        !text.contains("E1108"),
        "50 siblings of 100 links fit: {text}"
    );
}
