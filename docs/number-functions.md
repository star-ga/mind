# Number functions

A program calls these six functions without an `import`. Their source is
[`std/num.mind`](../std/num.mind). Each back end compiles the same source.

| Call | `i64` | `f64` |
|------|-------|-------|
| `abs(x)` | yes | yes |
| `min(a, b)`, `max(a, b)` | yes | yes |
| `clamp(x, lo, hi)` | yes | yes |
| `pow(base, exp)` | yes | no |
| `gcd(a, b)` | yes | no |

A function, a constant or an import of the program with one of these names wins
over the function here.

After `import std.math;` a call with the word of the module, `std.math.abs(x)` or
`math.abs(x)`, is always the function here, also beside an `abs` of the program.
Where an import of std gives the name, as `std.detmath` gives `pow`, `math.pow`
is that function. The value of a constant keeps the function in each file that reads
the constant. The native back end refuses the import by name.

The functions of `std/num.mind` have names that start with `__mind_num_`. No
program may define a `__mind_` name (E2023), so no function of a program
replaces them by accident.

## Arguments

All arguments are integers, or all are `f64` (`abs(sqrt(x))` is an `f64` call). A whole number that the source
writes is a float beside a float, as at any `f64` parameter. An integer narrower
than 64 bits is widened to `i64`, and the result is an `i64`.

So a smaller place takes the result only where it holds each argument: `let a: u8 = max(x, 2)` with a
`u8` `x`. With an `i64` in it, and for each `pow` that is not written with two numbers, it is refused
(`E2001`), as each other `i64` is: write `max(n, 2) as u8` for the low bits. `abs` and `gcd` of an `i8`
need more than an `i8`, for they give 128 for -128: `let a: i16 = abs(x)`.

These calls are refused:

- another number of arguments (E2005);
- an integer variable beside a float, or a float for `pow` or `gcd`;
- a `u64` argument (write `x as i64`);
- an `f32` argument (write `x as f64`).

For a float power, import `std.detmath` and call its `pow`.

Each function of `std.detmath` gives the `f64` nearest to the true value. A result that does not
exist is a NaN with the bits 7ff8000000000000: `log` of a negative number, `sin`, `cos` and `tan` of
an infinity, a negative number to a power that is not whole.

## Integers

The results wrap in two's complement, as `+` and `*` do
([determinism](determinism.md)).

- `abs` of the smallest `i64` is that number.
- `pow` keeps the low 64 bits of the product. `pow(x, 0)` is 1, also for `x == 0`.
- `pow` with an exponent below 0 has no integer result. The program stops as at a
  division by zero: exit status 79.
- `gcd` is the greatest common divisor of the magnitudes. `gcd(0, 0)` is 0 and
  `gcd(0, b)` is the magnitude of `b`. The one divisor that no `i64` holds, 2^63,
  wraps to the smallest `i64`: `gcd` of that number and 0 is that number.
- `clamp(x, lo, hi)` is `min(max(x, lo), hi)`. When `lo` is above `hi` the result
  is `hi`.

## Floats

`min`, `max` and `clamp` use the total order of
[determinism](determinism.md): a NaN sorts after every number, and `-0.0` sorts
before `0.0`. Each result is one of the arguments, bit for bit, or `0.0` for
`abs(-0.0)`, so these functions make no new NaN.

- `min(a, b)`: a number beats a NaN. Of two NaNs the result is the first.
  `min(0.0, -0.0)` is `-0.0`.
- `max(a, b)`: a NaN beats a number. Of two NaNs the result is the first.
  `max(0.0, -0.0)` is `0.0`.
- `clamp(x, lo, hi)` is `min(max(x, lo), hi)` in this order. A NaN `x` gives
  `hi`.
- `abs(x)` of a NaN is that NaN, unchanged.

## Native back end

The native back end takes these calls with the limits of its own subset. It
refuses, for example, a whole number at an `f64` place (write `0.0`, not `0`) and
an argument narrower than 64 bits.
