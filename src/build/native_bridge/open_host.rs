// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Hosted `__mind_open` error sentinel.
//!
//! `docs/runtime-open-errors.md` specifies libc's `-1` for the hosted runtime.
//! The MLIR backend returns that sentinel. The pinned native emitter
//! (`nb_emit_open`) is the raw `open` syscall and returns `-errno`. The
//! compiler binary's own arena probe reads that raw value, so the emitter
//! stays as it is. User images are normalized here, before admission and
//! before the emitter runs, so both see one program and a failed open is `-1`
//! on both backends. A descriptor (`fd >= 0`) is unchanged. Sources that do
//! not call `__mind_open` are left byte-identical.

const NAME: &[u8] = b"__mind_open";
const HOSTED: &[u8] = b"lane_open_hosted";
pub(super) const HELPER: &str = "
fn lane_open_hosted(path: i64) -> i64 {
    let fd: i64 = __mind_open(path);
    if fd < 0 {
        return 0 - 1;
    }
    return fd;
}
";

pub(super) fn host_open_errors(sources: &mut [Vec<u8>]) {
    let mut helper = HELPER.as_bytes();
    for src in sources.iter_mut().filter(|src| holds(src, NAME)) {
        let code = code_only(src);
        let mut out = Vec::with_capacity(src.len() + 16);
        let mut from = 0;
        while let Some(at) = next_call(&code, from) {
            out.extend_from_slice(&src[from..at]);
            out.extend_from_slice(HOSTED);
            from = at + NAME.len();
        }
        if from > 0 {
            out.extend_from_slice(&src[from..]);
            out.extend_from_slice(std::mem::take(&mut helper));
            *src = out;
        }
    }
}

fn holds(src: &[u8], name: &[u8]) -> bool {
    src.windows(name.len()).any(|w| w == name)
}

/// Does the code of `src` hold `name`, outside its literals and comments?
pub(super) fn code_holds(src: &str, name: &str) -> bool {
    src.contains(name) && holds(&code_only(src.as_bytes()), name.as_bytes())
}

/// `src` with spaces for the bytes of its string literals and of its comments. The length stays, so an offset in the result is an offset in `src`. Each search for a name reads this.
fn code_only(src: &[u8]) -> Vec<u8> {
    let mut out = src.to_vec();
    let mut i = 0;
    while i < src.len() {
        let rest = &src[i..];
        let len = match rest {
            [b'/', b'/', ..] => rest.iter().position(|&b| b == b'\n').unwrap_or(rest.len()),
            [b'"', ..] => {
                let mut end = 1;
                while end < rest.len() && rest[end] != b'"' {
                    end += 1 + usize::from(rest[end] == b'\\');
                }
                rest.len().min(end + 1)
            }
            // The only character literals that hold a `"`.
            [b'\'', b'"', b'\'', ..] => 3,
            [b'\'', b'\\', b'"', b'\'', ..] => 4,
            _ => 0,
        };
        out[i..i + len].fill(b' ');
        i += len.max(1);
    }
    out
}

/// Offset of the next `__mind_open` call of `code` at or behind `from`. A preceding identifier
/// character means this is a longer name, not the intrinsic.
fn next_call(code: &[u8], from: usize) -> Option<usize> {
    let word = |b: &u8| b.is_ascii_alphanumeric() || *b == b'_';
    (from..code.len()).find(|&i| {
        code[i..].starts_with(NAME)
            && !code[..i].last().is_some_and(word)
            && code[i + NAME.len()..].trim_ascii_start().starts_with(b"(")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_program_without_open_is_byte_identical() {
        let src = b"fn main() -> i64 {\n    return 7;\n}".to_vec();
        let mut sources = vec![src.clone()];
        host_open_errors(&mut sources);
        assert_eq!(sources, vec![src]);
    }

    #[test]
    fn a_longer_name_is_not_a_call() {
        let src = b"fn main() -> i64 {\n    return not__mind_open(1);\n}".to_vec();
        let mut sources = vec![src.clone()];
        host_open_errors(&mut sources);
        assert_eq!(sources, vec![src]);
    }

    #[test]
    fn a_failed_open_folds_to_the_hosted_sentinel() {
        let mut sources =
            vec![b"fn main() -> i64 {\n    return __mind_open(p) + 100;\n}\n".to_vec()];
        host_open_errors(&mut sources);
        let text = String::from_utf8(sources[0].clone()).unwrap();
        assert!(text.contains("return lane_open_hosted(p) + 100;"));
        assert!(text.contains("let fd: i64 = __mind_open(path);"));
        assert!(text.contains("if fd < 0 {"));
        assert!(
            text.contains("return 0 - 1;"),
            "a mutant that drops the hosted sentinel must fail here"
        );
        assert_eq!(text.matches("fn lane_open_hosted(").count(), 1);
    }

    #[test]
    fn a_user_function_with_the_name_of_the_helper_is_a_second_definition() {
        // The admission refuses it by name; before, the call kept the raw `-errno`.
        let mut sources = vec![
            b"fn lane_open_hosted(p: i64) -> i64 { return p; }\nfn main() -> i64 { return __mind_open(0); }\n"
                .to_vec(),
        ];
        host_open_errors(&mut sources);
        let text = String::from_utf8(sources[0].clone()).unwrap();
        assert_eq!(text.matches("fn lane_open_hosted(").count(), 2);
    }

    #[test]
    fn a_name_inside_a_literal_or_a_comment_stays() {
        for kept in [
            r#"string_len("__mind_open(p)")"#,
            r#"f("a\"__mind_open(p)\\")"#,
            r#"g('"', '\"', "__mind_open(p)")"#,
            r#"g('é','"', "__mind_open(p)")"#,
            "1; // it's \"__mind_open(p)\n",
        ] {
            let alone = format!("fn main() -> i64 {{ return {kept}; }}").into_bytes();
            let mut sources = vec![alone.clone()];
            host_open_errors(&mut sources);
            assert_eq!(sources, vec![alone], "{kept}");
            // A real call behind it, on the same line where the text has no line end.
            let mut sources = vec![format!("{kept} + __mind_open(q)").into_bytes()];
            host_open_errors(&mut sources);
            let text = String::from_utf8(sources.remove(0)).unwrap();
            assert!(
                text.starts_with(&format!("{kept} + lane_open_hosted(q)")),
                "{text}"
            );
        }
        let named = "// fn lane_open_hosted(\nfn main() -> i64 { return __mind_open(0); }\n";
        let mut sources = vec![named.as_bytes().to_vec()];
        host_open_errors(&mut sources);
        let text = String::from_utf8(sources.remove(0)).unwrap();
        assert!(text.contains("return lane_open_hosted(0);"), "{text}");
    }

    #[test]
    fn only_the_file_that_calls_open_changes() {
        let untouched = b"fn other() -> i64 { return 1; }\n".to_vec();
        let mut sources = vec![
            untouched.clone(),
            b"fn main() -> i64 { return __mind_open(p); }\n".to_vec(),
        ];
        host_open_errors(&mut sources);
        assert_eq!(sources[0], untouched);
        let text = String::from_utf8(sources[1].clone()).unwrap();
        assert!(text.contains("lane_open_hosted(p)"));
        assert!(text.contains("return 0 - 1;"));
    }

    #[test]
    fn a_string_literal_and_a_comment_keep_their_bytes() {
        let src = b"// see __mind_open(p)\nfn main() -> i64 {\n    let s: String = \"a\\\"__mind_open(\";\n    return __mind_open(p);\n}\n";
        let mut sources = vec![src.to_vec()];
        host_open_errors(&mut sources);
        let text = String::from_utf8(sources[0].clone()).unwrap();
        assert!(text.contains("// see __mind_open(p)\n"));
        assert!(text.contains("let s: String = \"a\\\"__mind_open(\";"));
        assert!(text.contains("return lane_open_hosted(p);"));
    }

    #[test]
    fn a_literal_alone_leaves_the_source_byte_identical() {
        let src = b"fn main() -> i64 {\n    let s: String = \"__mind_open(\";\n    return 0;\n}\n"
            .to_vec();
        let mut sources = vec![src.clone()];
        host_open_errors(&mut sources);
        assert_eq!(sources, vec![src]);
    }

    #[test]
    fn a_quote_in_a_char_literal_does_not_hide_the_next_call() {
        let src = b"fn main() -> i64 {\n    let q: i64 = '\"' as i64;\n    let e: i64 = '\\'' as i64;\n    return __mind_open(p);\n}\n";
        let mut sources = vec![src.to_vec()];
        host_open_errors(&mut sources);
        let text = String::from_utf8(sources[0].clone()).unwrap();
        assert!(text.contains("return lane_open_hosted(p);"));
        assert!(text.contains("return 0 - 1;"));
    }

    #[test]
    fn whitespace_before_the_paren_is_still_a_call() {
        let mut sources = vec![b"fn main() -> i64 { return __mind_open\n(p); }\n".to_vec()];
        host_open_errors(&mut sources);
        let text = String::from_utf8(sources[0].clone()).unwrap();
        assert!(text.contains("lane_open_hosted\n(p)"));
        assert!(text.contains("return 0 - 1;"));
    }
}
