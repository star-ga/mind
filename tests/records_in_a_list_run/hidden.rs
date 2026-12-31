// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The hidden ways of a record of another layout into a list: behind a number, by a second value of
//! a name, through a type parameter. Release 0.10.8 refused each read here.

use super::assert_right;
use super::common::project_parity::{
    assert_build, assert_refused, assert_unread_element, assert_wrong_layout, eval_passes,
};
use super::far::{FAR, own_records};

const OWN: &str = "import far;\nstruct P { x: i64, y: i64 }\nstruct L { x: i64, y: i64, z: i64 }\n\
    fn id<T>(x: T) -> T { return x; }\nfn all() -> array<P> { return [P { x: 1, y: 2 }]; }\n\
    fn maps() -> map<i64, P> { let mut m: map<i64, P> = {}; m.insert(1, P { x: 1, y: 2 }); return m; }\n";

/// Each of these gives its program a warning, or makes a record of a number.
const BACK: &str = "fn back(n: i64) -> P { return n as P; }\n";
const PLAIN: &str = "fn plain(n: i64) -> P { return n; }\n";
const AGAIN: &str =
    "fn again(v: array<P>) -> i64 { let mut w = v; w = far.list(); return w[0].x; }\n";

fn score(body: &str) -> String {
    let calls = [("back(", BACK), ("plain(", PLAIN), ("again(", AGAIN)];
    let used = calls.iter().filter(|(call, _)| body.contains(call));
    let used: String = used.map(|(_, text)| *text).collect();
    format!("{OWN}{used}fn score() -> i64 {{ {body} }}\n")
}

/// The head of each program here builds with a body that reads no record, so a refusal comes from
/// the line that its row names. `again` has its line itself.
#[test]
fn the_heads_of_these_programs_build() {
    let body = "fn score() -> i64 { return 10; }\n";
    assert_right("head_own", &format!("{OWN}{body}"), FAR, 10, false);
    assert_right("head_back", &format!("{OWN}{BACK}{body}"), FAR, 10, false);
    assert_right("head_plain", &format!("{OWN}{PLAIN}{body}"), FAR, 10, true);
}

/// The same program with the record of its place is read, on both engines.
fn assert_own_is_read(stem: &str, body: &str) {
    let own = own_records(&score(body));
    assert_right(&format!("{stem}_own"), &own, FAR, 10, false);
    if tested(body).is_some() {
        let (ok, log) = eval_passes(&format!("{stem}_own"), &own, FAR, 10);
        assert!(ok, "{stem}: mindc test must give 10\n{log}");
    }
}

/// `mindc test` runs no map and no `pop`.
fn tested(body: &str) -> Option<i64> {
    let not_run = ["map", ".pop()", "{1: "];
    (!not_run.iter().any(|part| body.contains(part))).then_some(10)
}

/// The address of a record says nothing of its type. A cast makes a record of it, so the program
/// says itself what it is: no warning, and no more than release 0.10.8 knew.
#[test]
fn a_record_behind_a_number_is_read_by_no_new_line() {
    for (name, body) in [
        (
            "push",
            "let mut v: array<P> = []; v.push((far.q() as i64) as P); return v[0].x;",
        ),
        (
            "name",
            "let n = far.q() as i64; let mut v: array<P> = []; v.push(n as P); return v[0].x;",
        ),
        (
            "function",
            "let mut v: array<P> = []; v.push(back(far.q() as i64)); return v[0].x;",
        ),
        (
            "list",
            "let v = (far.list() as i64) as array<P>; return v[0].x;",
        ),
        (
            "map",
            "let mut m: map<i64, P> = {}; m.insert(1, (far.q() as i64) as P); return m.get(1).x;",
        ),
        (
            "pop",
            "let mut v: array<P> = []; v.push((far.q() as i64) as P); return v.pop().x;",
        ),
    ] {
        let (stem, program) = (format!("number_{name}"), score(body));
        assert_refused(&stem, &program, FAR, &["E6009"]);
        if let Some(value) = tested(body) {
            let (ok, log) = eval_passes(&stem, &program, FAR, value);
            assert!(ok, "{stem}: mindc test must give {value}\n{log}");
        }
    }
    for (name, body) in [
        (
            "result",
            "let mut v: array<P> = []; v.push(plain(far.q() as i64)); return v[0].x;",
        ),
        (
            "let",
            "let n: i64 = far.q() as i64; let p: P = n; let v = [p]; return v[0].x;",
        ),
    ] {
        assert_unread_element(&format!("number_{name}"), &score(body), FAR, tested(body));
    }
}

/// The first value of a name gives the type of each read, whatever its later value is.
#[test]
fn a_later_value_of_a_name_has_the_record_of_the_first() {
    for (name, body) in [
        ("list", "let mut u = all(); u = far.list(); return u[0].x;"),
        (
            "loop",
            "let mut u = all(); for i in 0..2 { u = far.list(); } return u[0].x;",
        ),
        (
            "map",
            "let mut m = maps(); m = {1: far.q()}; return m.get(1).x;",
        ),
        (
            "tuple",
            "let mut t = (P { x: 1, y: 2 }, 1); t = (far.q(), 1); return t.0.x;",
        ),
        (
            "option",
            "let mut o = Some(P { x: 1, y: 2 }); o = Some(far.q());\n\
             return match o { Some(p) => p.x, None => 0 };",
        ),
        ("parameter", "return again(all());"),
        (
            "copy",
            "let u = all(); let mut w = u; w = far.list(); return w[0].x;",
        ),
        (
            "emptied",
            "let mut u = all(); u = []; u.push(far.q()); return u[0].x;",
        ),
        (
            "emptied_place",
            "let mut u = all(); u = []; u.push(P { x: 1, y: 2 }); u[0] = far.q(); return u[0].x;",
        ),
        (
            "emptied_far",
            "let mut u = far.list(); u = []; u.push(P { x: 10, y: 20 }); return u[0].x;",
        ),
    ] {
        assert_unread_element(&format!("later_{name}"), &score(body), FAR, tested(body));
        // No build reads the record in a tuple or in an option of a name with two values.
        if !["tuple", "option"].contains(&name) {
            assert_own_is_read(&format!("later_{name}"), body);
        }
    }
    // Release 0.10.8 built no list of a later `[]`, whatever line reads it.
    for (name, body) in [
        (
            "loop",
            "u.push(far.q()); for e in u { return e.x; } return 0;",
        ),
        ("let", "u.push(far.q()); let e = u[0]; return e.x;"),
        ("typed", "u.push(far.q()); let e: P = u[0]; return e.x;"),
    ] {
        let program = score(&format!("let mut u = all(); u = []; {body}"));
        assert_refused(&format!("emptied_{name}"), &program, FAR, &["error"]);
    }
    let own = "let mut u = all(); u = []; u.push(P { x: 10, y: 20 }); return u[0].x;";
    assert_build("later_emptied_own", &score(own), FAR, 10);
}

#[test]
fn a_type_parameter_hides_no_record() {
    for (name, body) in [
        (
            "element",
            "let mut v: array<P> = []; v.push(id(far.q())); return v[0].x;",
        ),
        ("list", "let v: array<P> = id(far.list()); return v[0].x;"),
    ] {
        assert_unread_element(&format!("generic_{name}"), &score(body), FAR, tested(body));
        // No build knows the type parameter of a call with a list that another call gives.
        if name != "list" {
            assert_own_is_read(&format!("generic_{name}"), body);
        }
    }
}

/// The parser gives `None` as a name: it is none of the value that the `match` reads.
#[test]
fn a_none_beside_another_option_is_the_one_of_its_place() {
    for (name, body) in [
        (
            "record",
            "let o: Option<P> = match far.some() { Some(r) => Some(P { x: 10, y: 1 }), None => None };\n\
             return match o { Some(p) => { let q: P = p; q.x }, None => 0 };",
        ),
        (
            "number",
            "let o: Option<i64> = match far.some() { Some(r) => Some(10), None => None };\n\
             return match o { Some(n) => n, None => 0 };",
        ),
    ] {
        let (stem, program) = (format!("none_of_a_{name}"), score(body));
        assert_build(&stem, &program, FAR, 10);
        let (ok, log) = eval_passes(&stem, &program, FAR, 10);
        assert!(ok && !log.contains("refused from 0.11 on"), "{stem}: {log}");
    }
}

/// A cast moves no field and makes no number of a text. It is refused where a field stands at
/// another place, it warns where one has a value of another kind, and it builds where the record
/// begins with the fields of the other one.
#[test]
fn a_cast_between_two_records_keeps_each_field_or_is_refused() {
    for (name, body) in [
        ("order", "let p = far.q() as P; return p.x;"),
        ("place", "let p: P = far.q() as P; return p.x;"),
        ("own", "let q = P { x: 10, y: 20 } as far.Q; return q.x;"),
    ] {
        assert_wrong_layout(&format!("cast_{name}"), &score(body), FAR, 10);
    }
    let text = score("let p: P = far.t() as P; return p.y;");
    assert_right("cast_text", &text, FAR, 1, true);
    let nested = "struct In { n: i64, p: P }\nstruct Out { n: i64, p: far.Q }\n\
        fn number(a: In) -> i64 { return a.n; }\n";
    let nested = format!(
        "{}{nested}",
        score("return number(Out { n: 10, p: far.q() } as In);")
    );
    assert_right("cast_nested", &nested, FAR, 10, true);
    let same = "let l: P = far.l() as P; let m: P = L { x: 1, y: 2, z: 3 } as P; return l.x * m.x;";
    assert_build("cast_same", &score(same), FAR, 10);
}
