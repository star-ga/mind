# Why the functions of `std.detmath` give the nearest `f64`

Each function has two steps. The first one is `f64` arithmetic. It gives the result as a head `r` and a small rest `y`,
and a number `m` that is above its error: the true value lies between `r + y - m` and `r + y + m`. When `r + (y - m)`
and `r + (y + m)` round to the same `f64`, the true value rounds to it as well, because rounding never changes the order
of two numbers. When they differ, the second step decides in whole numbers. This page has the bound of each first step
and the reason why each second step is right.

Rules of this page: `u` is 2^-53. One operation `+ - * /` or `sqrt` gives the true result times `1 + e` with `|e| <= u`.
A sum `a + b` with `|a| >= |b|` or `a = 0` has the exact error `(a - s) + b`, `s` the rounded sum. `x * 2^k` is exact.
A head and a tail come from `t = x * (2^s + 1)`, `h = t - (t - x)`: `h` has `53 - s` bits, `x - h` is exact, fits in
`s` bits and is at most half a unit of the last place of `h`.

## `atan`, `atan2`, `asin`, `acos`: `dm_angle(b, a, ..)`

`0 < b <= a`, both far from the ends of the range. `s` is 32, so a head has 21 bits and `|tail| <= 2^-21 |x|`.

**The knot.** `i` is the whole number nearest to `15.99 b / a` up to 2^-47, `c = i / 16`, `0 <= i <= 16`. With
`t0 = (b - c a) / (a + c b)` the angle is `atan c + atan t0`. From `|15.99 b / a - i| <= 1/2 + 2^-47`:
`|t0| <= (1/2 + 2^-47) / 15.99 < 0.03128`; for `i > 0` the denominator is large enough to keep this.

**The quotient.** `c` has 5 bits. These are exact:

- `c ah`, `c al`, `c bh`, `c (b - bh)`: at most 26, 37, 26 and 37 bits.
- `nh = b - c ah`: for `i > 0`, `b / a` is from `1.0006 c / 2` to `1.51 c`, so `b` is between half and twice `c ah`,
  and such a difference is exact. This is why the factor is 15.99: with 16 the lower end would be `c / 2` itself.
- `dh = ah + c bh`: a whole number of units `2^(e - 29)` below `2^(e + 2)` for `a` in `[2^e, 2^(e + 1))`: 31 bits.
- `th dh`: 21 + 31 bits.

So `N = nh - nl` is `b - c a` without an error, and `D = a + c b` is `dh + dl` up to `2^-20 u a`. `t` has four
roundings: `|t - N / D| <= 4.01 u |t|`. The rest `d` is `(N - t D) / D`. Its sums are made of parts below
`2^-21 a (c + 4 |t|)`, `2^-21 a (c + 2 |t|)` and `2^-21 a 2 |t|`, so with all roundings
`|t + d - N / D| <= 1.03 * 2^-21 u (2 c + 16 |t|)`.

**The series.** `atan(t + d) = atan t + d - t^2 d` up to `2^-17.9 u |t|`. `atan t = t + g`, `g = t^3 P(t^2)`. The five
coefficients give `atan t` with a relative error below 2^-65.6, which is below `0.51 u |g|` at every `t` up to 0.03128.
`g` has a relative error of `4.52 u`: `z = t t`, `t z`, the polynomial (its last sum has almost all of its error) and
the last product, and the coefficients. `|g| <= 0.01043 z`.

**The sums.** `x = h + t` and `r = k pi/2 + s x` have exact errors: the row `h` is 0 or above 0.062, and `k pi/2` is 0
or above 1.57. All parts of `y` but `g` are below `8 u`, so their roundings are below `20 u^2`; the four sums with `g`
add `4 u |g|`. Together with the quotient, and `c <= 2` times the angle:

    |true - (r + y)| <= 8.6 u |g| + 2^-69.1 atan(b / a) <= 0.0897 u z + 2^-69.1 atan(b / a)

The code takes `m = 2^-68 r + 1.4e-17 z` and `1.4e-17` is `0.126 u`. `r` is at least 0.92 `atan(b / a)` for each `k` and
`s`. `2 m` is below half a unit of the last place of `r`, so the two ends are one `f64` or two neighbours.

**The callers.** `atan2` scales both numbers by one power of two, which changes no angle. For `b <= a / 2^60` the angle
is `pi/2` or `pi` up to 2^-60, and the rounded constant is nearer than that, or it is `v / u - (v / u)^3 / 3`: no
middle of two neighbours lies between this and `v / u`. A middle `M = J 2^f` with `J < 2^54` that is not `v / u` is
further away than `2^-108 v / u`, and `(v / u)^2 / 3` is below 2^-121. For a normal quotient `J` has 54 bits and is odd,
so `J b = a 2^k` with 53 bit numbers has no solution. Only a subnormal quotient can lie on a middle, and the true value
is just below it: `dm_quotient` takes the lower neighbour there. It compares two products whose difference is a whole
number below 2^54, so their low 64 bits are enough.

`asin` and `acos` make the other side `sqrt(1 - u^2)` as `a + al` with a relative error below 2^-75. The point `(a, u)`
is on the circle up to `3 u`, so the tail turns the angle by `al u` up to `5 u^2`: this is `more`.

**Measured.** 32,000,000 random arguments: the largest `|true - (r + y)| / m` is 0.30. 500,046 arguments of `atan2`
whose angle lies about 2^-53 units beside a middle (from the continued fraction of the tangent of the middle): 0 wrong.
