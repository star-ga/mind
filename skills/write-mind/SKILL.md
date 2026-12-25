---
name: write-mind
description: Write, port or repair MIND (.mind) programs that build and run with mindc. Load it before you write MIND code.
---


# Write MIND Code

For mindc 0.10.7. Each program here runs as it stands, and the block under it is its exact output. Use these forms, not those of another language.

## A program that runs

```mind
const LIMIT: i64 = 5;

fn square(x: i64) -> i64 {
    return x * x;
}

fn main() -> i64 {
    let mut total: i64 = 0;
    for i in 0..LIMIT {
        total += square(i);
    }
    print("total ", total);
    return 0;
}
```
```output
total 30
```

Save it as `main.mind`. Check, build and run it:

```bash
mindc check --no-fmt main.mind
mindc build main.mind --backend mlir --out main
./main
```

- `main` returns the exit status of the program.
- Give each parameter, result and constant its type. A function without a result has no `->` and never `return;`.
- A function with a result ends each path with `return`, or with its value as the last expression.
- `let mut` makes a name that can change. End each statement with `;`.
- Do not write closures, function values, `impl` blocks, macros or exceptions.

## Types and texts

`i64` (the integer to use, signed), `f64`, `bool` (`true`, `false`), `String` (a row of bytes), `(i64, i64)` (a tuple, for two results), and your structs and enums. `u8`, `i32`, `u32` and `u64` are for storage: cast to `i64` before you compute or print.

No conversion between an integer and a float is implicit: write `n as f64`, `x as i64`. `as i64` and `/` on integers cut toward zero; `%` has the sign of the left operand. Integer `+` and `*` wrap. Operators: `+ - * / %`, `== != < > <= >=`, `&& || !`, `& | ^ << >>`. They take numbers. Compare texts only with `==` and `!=`.

```mind mlir
fn divide(a: i64, b: i64) -> (i64, i64) {
    return (a / b, a % b);
}

fn main() -> i64 {
    let (q, r) = divide(-17, 5);
    print(q);
    print(r);
    let mean: f64 = (q + 10) as f64 / 2.0;
    print((mean * 1000.0) as i64);
    print((sqrt(2.0) * 1000.0) as i64);
    return 0;
}
```
```output
-3
-2
3500
1414
```

A function that gets a struct gets the same struct: a change of a field there shows to the caller. To keep the old value, return a new struct:

```mind mlir
struct Point {
    x: i64,
    y: i64,
}

fn shift(p: Point, d: i64) -> Point {
    return Point { x: p.x + d, y: p.y };
}

fn main() -> i64 {
    let mut p: Point = Point { x: 1, y: 2 };
    p.y = 7;
    p = shift(p, 5);
    print(p.x + p.y);
    return 0;
}
```
```output
13
```

For work on texts, start with `import std.string;`:

- `string_len(s)`, `string_get_byte(s, i)`: numbers. `'a'` is a number too, its byte.
- `string_slice(s, start, end)`: the bytes from `start` to `end - 1`.
- `string_push_str(s, t)`, `string_push_byte(s, b)`, `string_push_i64(s, n)`: a longer text. Store it back in `s`.

A push changes the text itself, the result is the same text. Write `s = string_push_byte(s, b);` and read only `s`. `string_slice` gives a copy:

```mind mlir
import std.string;

fn main() -> i64 {
    let mut base: String = "";
    base = string_push_byte(base, 'a');
    let same = string_push_byte(base, 'b'); // warned: `same` and `base` are one text
    let copy = string_slice(base, 0, string_len(base));
    string_push_byte(copy, 'c'); // changes `copy` alone
    print(string_len(base) * 10 + string_len(copy));
    return 0;
}
```
```output
23
```

```mind mlir
import std.string;

fn number(s: String) -> i64 {
    let mut value: i64 = 0;
    for i in 0..string_len(s) {
        value = value * 10 + (string_get_byte(s, i) - '0');
    }
    return value;
}

fn main() -> i64 {
    let mut line: String = "";
    for b in 'a'..'d' {
        line = string_push_byte(line, b);
    }
    line = string_push_str(line, " = ");
    line = string_push_i64(line, number("41") + 1);
    print(line, "\n");
    if string_slice(line, 0, 3) == "abc" {
        print(string_len(line));
    }
    return 0;
}
```
```output
abc = 42
8
```

## Collections

Use `array<T>` for data that changes, with `i64`, `String`, a struct or an enum as `T`. Scale floats to `i64` first. Make it with `array<i64>.new()` or `[3, 1, 2]`. `v.push(x);` is a statement of its own; `v.pop()` takes the last element. A function that gets an array changes the same array, and `let w = v;` is a second name, not a copy. Test each index against `v.len()` or `string_len(s)` first.

`let w = vec_push(v, x)` can give one list two names. Write `v = vec_push(v, x);` and read only `v`: `mindc check` warns (`push_alias`) where `v` is read beside `w`.


```mind mlir
fn squares(n: i64) -> array<i64> {
    let mut v: array<i64> = array<i64>.new();
    for i in 0..(n + 1) {
        v.push(i * i);
    }
    return v;
}

fn sort(v: array<i64>) {
    for i in 1..v.len() {
        let x: i64 = v[i];
        let mut j: i64 = i;
        while j > 0 && v[j - 1] > x {
            v[j] = v[j - 1];
            j -= 1;
        }
        v[j] = x;
    }
}

fn main() -> i64 {
    let mut v: array<i64> = squares(3);
    v.push(2);
    sort(v);
    for x in v {
        print(x);
    }
    let last: i64 = v.pop();
    print("sum ", last + v.len());
    return 0;
}
```
```output
0
1
2
4
9
sum 13
```

Read and store a field of an element in one step: `items[1].price`. Write a matrix as one flat array, with the index `row * columns + column`.

```mind mlir
struct Item {
    price: i64,
}

fn main() -> i64 {
    let mut items: array<Item> = [Item { price: 30 }, Item { price: 45 }];
    items[1].price = 50;
    let mut total: i64 = 0;
    for item in items {
        total += item.price;
    }
    print(total);
    print(items[1].price);
    let grid: array<i64> = [1, 2, 3, 4, 5, 6];
    print(grid[1 * 3 + 2]);
    return 0;
}
```
```output
80
50
6
```

The keys of a `map` are `i64` or `String`; texts compare by their bytes. `insert` of a key that is there replaces its value. A function that gets a map changes the same map. `for k in m` gives the keys in the order of their first `insert`. Test `contains_key` before `get`: `get` of a missing key gives 0, without a message.

```mind mlir
fn set_age(ages: map<String, i64>, name: String, years: i64) {
    ages.insert(name, years);
}

fn main() -> i64 {
    let mut ages: map<String, i64> = map_new();
    set_age(ages, "ann", 31);
    set_age(ages, "bob", 29);
    set_age(ages, "ann", 32);
    if ages.contains_key("ann") {
        print(ages.get("ann"));
    }
    for name in ages {
        print(ages.get(name));
    }
    return 0;
}
```
```output
32
32
29
```

## Loops and errors

```mind
fn main() -> i64 {
    let mut n: i64 = 0;
    let mut odd: i64 = 0;
    while n < 30 {
        n += 1;
        if n % 2 == 0 {
            continue;
        } else if n > 9 {
            break;
        }
        odd += n;
    }
    let sign: i64 = if odd > 20 { 1 } else { -1 };
    print(odd * sign);
    return 0;
}
```
```output
25
```

- `a..b` stops before `b`. Count down with `while`.
- `if` and `while` take a `bool`: `while go`.
- `-x` negates an integer or a float.
- A fixed array `[i64; 3]` or `[f64; 3]` keeps its length; write the length as a number. With `let mut`, you can store into it.

An error is an `Option` or a `Result`. A `match` names every variant or has an arm `_`. On numbers, give it `_`: a `match` that gives a value is refused without it.

```mind mlir
enum Shape {
    Rect(i64, i64),
    Empty,
}

fn area(s: Shape) -> i64 {
    match s {
        Shape::Rect(a, b) => a * b,
        Shape::Empty => 0,
    }
}

fn find(v: array<i64>, wanted: i64) -> Option<i64> {
    for i in 0..v.len() {
        if v[i] == wanted {
            return Some(i);
        }
    }
    return None;
}

fn divide(a: i64, b: i64) -> Result<i64, String> {
    if b == 0 {
        return Err("no quotient");
    }
    return Ok(a / b);
}

fn main() -> i64 {
    print(area(Shape::Rect(2, 5)));
    let at: i64 = match find([4, 9], 9) {
        Some(i) => i,
        None => -1,
    };
    print("at ", at);
    match divide(1, 0) {
        Ok(q) => {
            print(q);
        }
        Err(e) => {
            print(e, "\n");
        }
    }
    return 0;
}
```
```output
10
at 1
no quotient
```

An integer division by zero stops the program without a text; its status is not 0.

## Print

Each number and each `bool` (1 or 0) ends its line, also in the middle of a call. A text does not end its line: write `"\n"`. `println(x)` writes one value, a text or an `i64`, and ends the line. `eprint(t)` and `eprintln(t)` write a text to stderr. There is no `{}` in a text.

```mind
fn main() -> i64 {
    let n: i64 = 42;
    print("n = ", n);
    print(n, " is n\n");
    print(n > 3);
    return 0;
}
```
```output
n = 42
42
 is n
1
```

For more numbers on one line, build a text with `string_push_i64`. To print a float, scale it and cast it to `i64`.

## Check, build, run

- `mindc check --no-fmt main.mind` finds errors of form and type, but not all. Build, run, and compare the output. Without `--no-fmt` it also refuses a layout that `mindc fmt` would change.
- `mindc test` does not run `vec_push` or the `insert` of a map yet. `v.push(x);` runs.
- `--backend mlir` builds every program here. It needs `mlir-opt`, `mlir-translate` and `clang` of LLVM 20 or later on `PATH`.
- Without the flag, x86-64 Linux uses the native back end. It needs no tools and takes only `i64`, `f64`, `bool`, constants, functions with a result, `if`, loops, fixed tables and `print`. For it, name the result of a call before you print it after a text. Blocks marked `mind mlir` need the flag.

## Short forms

An arm of a `match` may be a call, a field of an element is read at once, and the end of a range may be a sum.

```mind mlir
fn main() -> i64 {
    match 3 {
        3 => print("three\n"),
        _ => {}
    }
    return 0;
}
```
```output
three
```

```mind mlir
struct Item {
    price: i64,
}

fn main() -> i64 {
    let items: array<Item> = [Item { price: 30 }];
    print(items[0].price);
    return 0;
}
```
```output
30
```

```mind
fn main() -> i64 {
    let n: i64 = 2;
    for i in 0..n + 1 {
        print(i);
    }
    return 0;
}
```
```output
0
1
2
```

## Seven refusals

Each program gets the refusal under it. With the text after `// repair:` in place of its line, it gives the last output.

```mind mlir
fn main() -> i64 {
    let v: array<i64> = [3, 4];
    print(v); // repair: for x in v { print(x); }
    return 0;
}
```
```refusal mlir
error[lower][lower.print_operand]: `print` of an array, slice, set or tensor
```
```output
3
4
```

The native back end refuses this one; repair: `--backend mlir`.

```mind mlir
fn main() -> i64 {
    let v: array<i64> = array<i64>.new();
    print(v.len());
    return 0;
}
```
```refusal native
is outside candidate native-lane-v1 (lane.call.unknown)
```
```output
0
```

```mind mlir
fn main() -> i64 {
    let mut a = tensor.zeros[i64, (3,)]; // repair: let mut a: array<i64> = [0, 0, 0];
    a[1] = 4;
    print(a[1]);
    return 0;
}
```
```refusal check
main.mind:2:33: error: expected `]` to close index expression [type_check::E1001]
```
```output
4
```

```mind
fn main() -> i64 {
    let a: [i64; 3] = [7; 3]; // repair: let a: [i64; 3] = [7, 7, 7];
    print(a[2]);
    return 0;
}
```
```refusal check
main.mind:2:25: error: expected ']', found Some(';') [type_check::E1001]
```
```output
7
```

```mind mlir
import std.string;

fn first(s: &[u8]) -> i64 { // repair: fn first(s: String) -> i64 {
    return string_get_byte(s, 0);
}

fn main() -> i64 {
    print(first("abc"));
    return 0;
}
```
```refusal check
the argument is not a proven compatible `array<T>`/slice Vec-layout handle; pass an `array<T>` with the same element type [type_check::E2032]
```
```output
97
```

```mind mlir
import std.string;

fn main() -> i64 {
    let s: String = "abc";
    print(s[1]); // repair: print(string_get_byte(s, 1));
    return 0;
}
```
```refusal mlir
error[build]: MLIR lowering failed: missing type information for value ValueId(0) while lowering array load base
```
```output
98
```

```mind
fn main() -> i64 {
    let n: i64 = 3;
    let x: f64 = n * 1.5; // repair: let x: f64 = n as f64 * 1.5;
    print((x * 10.0) as i64);
    return 0;
}
```
```refusal check
this operator mixes an integer and a float operand; convert one side with an explicit `as` cast [type_check::E2013]
```
```output
45
```

