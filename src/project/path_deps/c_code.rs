// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The text of a C file that the compiler of C would read, as far as it can be told without
//! one: comments and the contents of literals are taken out, and so are preprocessor lines and
//! the parts that `#if 0` leaves out. A part under any other condition may or may not be read.

/// The code of `c`; with `maybe`, also the parts under a condition that is not known here.
pub(super) fn code_of(c: &str, maybe: bool) -> String {
    let mut out = String::new();
    // For each open condition: the branch being read, and whether an earlier or this branch
    // has a condition that is not known.
    let mut open: Vec<(Branch, bool)> = Vec::new();
    let mut continued = false;
    for line in bare(c).lines() {
        let inside = continued;
        let directive = line.trim_start().strip_prefix('#').map(str::trim);
        let directive = directive.filter(|_| !inside);
        continued = (inside || directive.is_some()) && line.ends_with('\\');
        if let Some(directive) = directive {
            let word = directive.split(|ch: char| !ch.is_ascii_alphabetic()).next();
            let word = word.unwrap_or_default();
            let branch = match directive[word.len()..].trim() {
                "0" => Branch::Out,
                _ => Branch::Maybe,
            };
            match word {
                "if" | "ifdef" | "ifndef" => {
                    let branch = if word == "if" { branch } else { Branch::Maybe };
                    open.push((branch, branch == Branch::Maybe));
                }
                "elif" => {
                    if let Some(level) = open.last_mut() {
                        *level = (branch, level.1 || branch == Branch::Maybe);
                    }
                }
                "else" => {
                    if let Some(level) = open.last_mut() {
                        level.0 = if level.1 { Branch::Maybe } else { Branch::In };
                    }
                }
                "endif" => {
                    open.pop();
                }
                _ => {}
            }
        } else if !inside
            && open.iter().all(|(branch, _)| match branch {
                Branch::In => true,
                Branch::Maybe => maybe,
                Branch::Out => false,
            })
        {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Branch {
    In,
    Maybe,
    Out,
}

/// `c` with a space for each comment and nothing inside each literal. The lines stay.
fn bare(c: &str) -> String {
    let mut out = String::with_capacity(c.len());
    let mut chars = c.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '/' if chars.peek() == Some(&'/') => {
                let mut last = ' ';
                while let Some(next) = chars.next_if(|&next| next != '\n' || last == '\\') {
                    if next == '\n' {
                        out.push('\n');
                    }
                    if next != '\r' {
                        last = next;
                    }
                }
                out.push(' ');
            }
            '/' if chars.peek() == Some(&'*') => {
                chars.next();
                let mut last = ' ';
                for next in chars.by_ref() {
                    if last == '*' && next == '/' {
                        break;
                    }
                    if next == '\n' {
                        out.push('\n');
                    }
                    last = next;
                }
                out.push(' ');
            }
            '"' | '\'' => {
                out.push(ch);
                // A literal ends with its line at the latest: an apostrophe may stand in text.
                while let Some(next) = chars.next_if(|&next| next != '\n') {
                    if next == '\\' {
                        chars.next();
                    } else if next == ch {
                        out.push(ch);
                        break;
                    }
                }
            }
            _ => out.push(ch),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::code_of;

    #[test]
    fn comments_literals_and_dead_parts_are_no_code() {
        let c = "/* a(x) {\n } */ // b(x) { \\\n c(x) {\n\
                 char *s = \"d(x) {\"; char q = '\"';\n\
                 #define e(x) { \\\n f(x) {\n\
                 #if 0\n g(x) {\n#ifdef Z\n h(x) {\n#endif\n#else\n i(x) {\n#endif\n\
                 #ifdef Y\n j(x) {\n#else\n k(x) {\n#endif\nl(x) {\n";
        let sure = code_of(c, false);
        let all = code_of(c, true);
        for name in ["a(", "b(", "c(", "d(", "e(", "f(", "g(", "h("] {
            assert!(!all.contains(name), "{name}: {all}");
        }
        assert!(sure.contains("i(") && sure.contains("l("), "{sure}");
        for name in ["j(", "k("] {
            assert!(all.contains(name) && !sure.contains(name), "{name}: {sure}");
        }
    }
}
