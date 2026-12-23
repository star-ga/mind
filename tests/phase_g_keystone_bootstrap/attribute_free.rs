// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! No source of the self-host compiler carries an attribute: `main.mind`, its
//! fixture and every part file of the project's one list.

#[path = "../common/compiler_parts.rs"]
mod compiler_parts;

/// Guard the self-host bootstrap fixed point: the pure-MIND parser in
/// `examples/mindc_mind/main.mind` is attribute-BLIND and fails OPEN (it would
/// consume `#[` as a stray token, desyncing). The byte-identity oracle holds
/// only because no bootstrap-path source carries an attribute. If the compiler
/// ever annotates its own source with `#[deterministic]`/`#[target]`/`#[q16]`,
/// the Rust mindc (which understands `#[`) and the self-hosted parser would
/// produce different IR → the `.so` would diverge and the oracle would break
/// silently. This converts that latent landmine into a loud, toolchain-free
/// precondition (recommended by the architecture audit, 2026-05-23). Remove
/// this guard only when the pure-MIND `parse_item` learns to parse attributes.
fn has_attribute_token(src: &str) -> bool {
    // Match MIND's double-quoted strings and line comments. A mention in
    // either is data, while `#[` in code remains a bootstrap precondition.
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                i += 1;
                while i < bytes.len() && bytes[i] != b'"' {
                    i += if bytes[i] == b'\\' { 2 } else { 1 };
                }
            }
            b'/' if bytes.get(i + 1) == Some(&b'/') => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'#' if bytes.get(i + 1) == Some(&b'[') => return true,
            _ => {}
        }
        i += 1;
    }
    false
}

#[test]
fn bootstrap_source_is_attribute_free() {
    for src in [
        "// expands #[bimap]\r\nfn main() {}",
        r##"fn text() { "#[target]"; }"##,
        r##"fn text() { "escaped \" #[target] // λ"; } // #[test]"##,
    ] {
        assert!(
            !has_attribute_token(src),
            "prose is not an attribute: {src}"
        );
    }
    for src in [
        "#[deterministic]\nfn main() {}",
        "// #[comment]\n#[test]\nfn main() {}",
        r#"fn text() { "escaped \\"; } #[target] fn main() {}"#,
        "fn main() { #[collapse] for i in 0..2 {} }",
    ] {
        assert!(has_attribute_token(src), "missed an attribute: {src}");
    }
    let parts = compiler_parts::compiler_components();
    let roots = ["main.mind", "fixture.mind"].map(String::from);
    for name in roots.into_iter().chain(parts) {
        let path = super::repo_root().join("examples/mindc_mind").join(&name);
        let src = std::fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("cannot read {}: {err}", path.display()));
        assert!(
            !has_attribute_token(&src),
            "examples/mindc_mind/{name} contains an attribute `#[` but the \
                 pure-MIND self-host parser is attribute-blind — this would break \
                 the byte-identity bootstrap oracle. Teach `parse_item` to parse \
                 attributes before annotating the compiler's own source."
        );
    }
}
