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

**The sums.** `x = h + t` and `r = q + s x` have exact errors: the row `h` is 0 or above 0.062, and `q`, the `f64` for 0,
pi/2 or pi, is 0 or above 1.57. The rest of pi/2 is `q * 3.9e-17` up to 2^-104. All parts of `y` but `g` are below `8 u`, so their roundings are below `20 u^2`; the four sums with `g`
add `4 u |g|`. Together with the quotient, and `c <= 2` times the angle:

    |true - (r + y)| <= 8.6 u |g| + 2^-69.1 atan(b / a) <= 0.0897 u z + 2^-69.1 atan(b / a)

The code takes `m = 2^-68 r + 1.4e-17 z` and `1.4e-17` is `0.126 u`. `r` is at least 0.92 `atan(b / a)` for each `k` and
`s`. `2 m` is below half a unit of the last place of `r`, so the two ends are one `f64` or two neighbours.

**The callers.** `atan2` scales both numbers by one power of two, which changes no angle. Two infinities have the angles
of 1 and 1. For `b <= a / 2^55` the angle is `pi/2` or `pi` up to `2^-55 = 2.8e-17`. `pi/2` is 6.1e-17 and `pi` 1.2e-16 above
its `f64`, so the angle is less than 1.3e-16 from it: for `pi/2` below 9e-17 where half a last place is 1.1e-16, for `pi`
below 1.3e-16 where it is 2.2e-16. Or the angle is `v / u - (v / u)^3 / 3`: no
middle of two neighbours lies between this and `v / u`. A middle `M = J 2^f` with `J < 2^54` that is not `v / u` is
further away than `2^-108 v / u`, and `(v / u)^2 / 3` is below 2^-111. For a normal quotient `J` has 54 bits and is odd,
so `J b = a 2^k` with 53 bit numbers has no solution. Only a subnormal quotient can lie on a middle, and the true value
is just below it: `dm_quotient` takes the lower neighbour there. It compares two products whose difference is a whole
number below 2^54, so their low 64 bits are enough.

`asin` and `acos` make the other side `sqrt(1 - u^2)` as `a + al` with a relative error below 2^-75. The point `(a, u)`
is on the circle up to `3 u`, so the tail turns the angle by `al u` up to `5 u^2`: this is `more`.

**Measured.** 32,000,000 random arguments: the largest `|true - (r + y)| / m` is 0.30. 500,046 arguments of `atan2`
whose angle lies about 2^-53 units beside a middle (from the continued fraction of the tangent of the middle): 0 wrong.

## `sin`, `cos`: `dm_sine_kernel`

`x = k pi/128 + rho`, `a = k pi/128`, `f = |sin a|`, `g = +-|cos a|`, and `sin(a + rho) = f cos rho + g sin rho`. The rows
hold `sin a` as a whole number of 2^-27 and a rest that is right to 2^-81.4. `|r| <= 0.01228`, `z = r r <= 1.51e-4`.

**The reduction**, `|x| < 2^20`: `n` is below 2^25.4. `pi/128 = c0 + c1 + c2` up to 2^-115; `c0` has 25 bits, `c1` 24.
`n c0`, `x - n c0` and `n c1` are exact, and so is the rest of `r0 - n c1`: when `r0` is the smaller of the two, both are
whole numbers of 2^-55 below 2^-5. What stays is the rounding of `n c2`, of the rest, and the end of pi/128:
`2 * 2^-107.5 |x| + 2^-109.7 |x|` and `u^2 r`, together below `2^-105 |x|`. The code takes `er = 2^-103 |x|`. For `n = 0`
the rest is `x` itself.

**The parts.** `rh` has 26 bits, `rh gh` is exact, and `fh + rh gh` has an exact error, for `fh` is 0 or above 0.024.

| part | error |
|---|---|
| `f cp`, `cp = cos r - 1`: three roundings, `f`, the product | `2.51 u f z` |
| the end of its series, `z^4 / 40320` | `0.77 u f z` |
| `cos rho` for `cos r`: the tail of `rho` is below `u r` | `1.00 u f z` |
| `r g sp`, `sp = sin r / r - 1`: 6 roundings, the end, the tail | `1.60 u z r` |
| the four sums that hold these two | `1.50 u f z + 0.50 u z r` |
| the products with tails below 2^-26, their sums, the rows | `2^-73 (f + r)` |

Sum: `5.8 u z f + 2.1 u z r + 2^-73 (f + r) + er`. The code takes `8 u z (f + r) + 2^-70 (f + r) + er`.
Below 2^-26 `sin x` is `x`: `x^3 / 6` is less than `2^-54 x`.

**Small arguments.** From 2^-26 to 2^-14 `sin x = x - c`, `c = x z (1/6 - z / 120)`, `z = x x`. The next term is below
`2^-96 x`. `c` is below `2^-30.5 x` and has five roundings, the sums with `m` one more: below `2^-80.7 x`. The code takes
`m = 2^-70 x`.

**Far arguments**, `|x| >= 2^20`: `detmath_part_circle_far`. `|x| = m 2^e` with `m < 2^53`, and a circle is `|x| / (2 pi)`. The table has
the limbs `T_i` of `1 / (2 pi)`, `T_i` with the weight `2^(-28 i)`, and two limbs of 0 in front of `T_1`.

- With `a = ceil(e / 28)` and `b = 28 a - e`, `0 <= b < 28`: the limbs in front of `T_a` have a weight that makes
  `m 2^e T_i 2^(-28 i)` whole, so they give only whole circles and stay out. This is why the cost has nothing to do with
  the size. The largest `e` is 971, so the last limb that is read is `T_41`.
- The row `t` is `2^(28 a) / (2 pi) * 2^-b` from `T_a` on, seven limbs, cut: less than one unit `2^-168` is lost.
- `m = m1 2^28 + m0`. The row `t` without its first limb is `2^28 t` less a whole number, so `d = d m1 + t m0` is `m t` up
  to whole circles. The one part that is left out, limb 6 of `t` times `m0`, is below `2^(56 - 168)`. No product
  leaves 64 bits: `2^28 2^25 + 2^28 2^28 + 2^29`.
- 56 bits of the fraction give `k`, the nearest whole number of steps of pi/128, and `g`, `|g| <= 2^47`, the rest in units
  of 2^-56 of a circle. `g = i 2^21 + g'` with `|i| <= 2^26`, and `g'` goes with the next 32 bits into one whole number `w`
  of 53 bits: `r = 2 pi (i 2^-35 + w 2^-88)`. The cut is below `2 pi 2^-88 = 2^-85.3`.
- `2 pi 2^-35` is kept as a head of 27 bits and a tail, so `r1 = i * head` is exact. `rl = i * tail + w * (2 pi 2^-88)` is
  below 2^-33 and has three roundings and the constant: below `2^-84.9`.

Together `r1 + rl` is within `0.45 * 2^-83`. The code takes `er = 2^-83`. `r1` is 0 or larger than `rl`, so the kernel
splits the sum without an error. **Measured** against whole numbers of 2,600 bits: 25,523 arguments, 13,523 of them beside a
multiple of pi/2 or pi/4 for each exponent: at most `0.34 * 2^-83`.

## `tan`

Sine and cosine as above, each as a head and a tail, then one division with its rest. The sine is at
least half of `f` in a row that is not 0, so the relative error is below `24 u z + 2^-70.9` and `er` over the cosine. The code takes `26 u z + 2^-70` and `er (1 + |q|) / |cos|`.

From 2^-27 to 2^-9 `tan x = x + c`, `c = x z (1/3 + z (2/15 + z (17/315 + z 62/2835)))`. The next term is below `2^-96 x`.
`c` is below `2^-19.5 x` and has five roundings, the sums with `m` one more: below `2^-69.9 x`. The code takes `2^-69 x`.
Below 2^-27 `x^3 / 3` is less than `2^-54 x`.

## `hypot`

`h = sqrt(sh + sl)` with the squares of the 26 bit heads exact and the sum of the two exact, then one correction
`c = (u^2 + v^2 - h^2) / 2 h`. The tails are below `2^-26` of the squares, so the error is below `2^-76 h`; the code
takes `2^-74 h`.

**The second step.** `M` is the middle of `lo` and the next `f64`, and the unit is half a last place of `lo`, `2^e`.
`M` is a whole number `m < 2^54`, the larger side `a` is a whole number `n`. The smaller side is `w / 2^s` with a whole
`w < 2^54` and `s >= 0`. The sign of `D = a^2 + b^2 - M^2` decides. With `w = p 2^s + r`, `0 <= r < 2^s`:

    b^2 = p^2 + (2 p r + r^2 / 2^s) / 2^s

and cutting the inner and then the outer division gives the whole part of the second term. The rest is 0 only for
`r = 0`: for `0 < r < 2^s` the number `w^2 / 2^(2 s)` could be whole only if `2^s` divided `w`. So `D > 0` when the whole
number `d` is above 0, or 0 with `r > 0`; `D = 0` is a tie and goes to the even neighbour. The true value is at most 3
units from `M`, so `|D| < 2^58`, and 64 bits that run over still hold it. The first step never fails for
`b < 2^-26.5 a`, where the result is `a`, so `s <= 29` and `r^2`, `2 p r` are below 2^59.

A result below 2^-1022 has fewer bits. The first step runs with both sides times 2^600 and gives `z` within half a last
place. `z` less one unit, cut to a whole number of 2^-474, is `lo` or below it by less than one step, and the true value
is below `lo` plus one and a half steps: again `lo` or the next one.

## The second step of the circle: `dm_circle_rows`, `dm_circle_sum`, `dm_circle_round`

It gives the sign of `S = (p cos a + q sin a + r) / 4`. A row is a number in limbs of 28 bits: limb 0 is the whole part
with its sign, limb `i` has the weight `2^(-28 i)`. One unit is `h = 2^(-28 n)`. The rows of the sine and the cosine are made
one time for a call; each question about them costs a sum of three products.

- `detmath_part_row_mix` is exact. `detmath_part_row_divide` and `detmath_part_row_down` cut less than 1 unit.
- `detmath_part_row_times(a, b)`: the limbs `i` of `a` and `j` of `b` meet at `i + j`. Pairs up to `n` are kept, the pair at
  `n + 1` gives its carry, cut to a whole unit. A limb of `a` so loses less than 1 unit there and less than 1 unit in all
  pairs behind it: `2 n + 2` units in the whole product. A limb that is 0 is left out. The same holds for numbers below
  0: a row has its sign in limb 0, and after a division all its limbs have it.
- pi/2: 46 limbs in a table, or the sum `1 + 1/3 (1 + 2/5 (1 + 3/7 (..)))` with `28 n + 28` terms. Each term is below half
  of the one before, so the end and the cuts are below 2 units.

**The quarters.** `a = v 2^e`, `k` limbs in front make `v 2^(e - 28 k) < 1`, `k <= 37`. Each of the `k` steps takes `2^28` times
the rest less `q` times pi/2 in one pass. `q` is the whole number nearest to the quotient, computed from three limbs with an
error below 2^-22, so the rest stays within `pi/2 (1/2 + 2^-22) < 0.7855`; `a` itself is the rest when it is below 1. A step
works with one limb less than the one before. In units of its last limb but one it adds 1 for the limb that it drops, and
`q` times 3 units of its last limb, which is below 1.93. So the rest is within `3 k + 2 <= 113` units of limb `n`.

**The series.** The term `t_j = rest^j / j!`, `|rest| < 1`: with `e_j` its error, `e_j <= (e_(j-1) + 2 n + 2) / j + 1` and the
share of the error of the rest. So `e_j <= 2 n + 3.5` without that share. A term is 0 after `28 n + 3` steps at the latest.
Sine and cosine together are within `(28 n + 3) (2 n + 3.5)` units and 2.8 times the error of the rest.

**The sum.** `|p|, |q|, |r| < 4`, each product is cut one time. So `S` is within `56 n^2 + 104 n + 330 < 100 n^2` units for
`n >= 6`. When a limb `i < n - n / 1024` is not 0, `|S|` is at least 2^28 units, and more for `n >= 1024`: the sign is certain.
When that limb is two further in front, the error is below `2^-56 |S|`: the first 53 bits are the number below `|S|` up to an
eighth of a last place. Else `n` is doubled. With `n = 6` the sign of every `|S| >= 2^-140` is certain, and a result of usual
size with its middle leaves `2^-55` times the distance in last places: no argument of the tests needs more limbs.

**It ends**, because `S` is not 0. `a` is not 0 and a fraction, so `e^(i a)` is no root of a polynomial with whole
coefficients (Lindemann). `p cos a + q sin a + r = 0` with fractions `p`, `q`, `r`, not all 0, would make it one.

**What the callers ask.**

- `atan2`: the angle is above the middle `M` of `lo` and the next one when `y cos M - x sin M > 0`; `asin`: when
  `u - sin M > 0`; `acos`: when `cos M - x > 0`. The first step gave `lo` with the angle at `lo` or above.
- `sin`, `cos`: the sum gives the value cut to 53 bits, `y`, up to an eighth of a last place, so the result is `y` or
  the next one; the sum less the middle of the two tells which.
- `tan`: the quotient of two sums is some last places away; `sin a - M cos a` tells the side of each middle.

**The rare parts** have a check of their own, for no argument of the tests reaches them: with the series in place of the
table of pi/2 in each call, and with 3 limbs as the first length, so that most calls double it, the same 0 wrong results
came out of 13,774 arguments beside multiples of pi/2 and of 28,618 arguments beside a middle.

**Measured**, against a reference of 400 bits: the largest `|true - (r + y)| / m` is 0.43 for `sin` and `cos`, 0.15 for `tan`,
0.16 for `hypot`.

**The values** against MPFR, on the LLVM back end: 21,982,749 arguments of the eleven functions and `fmod`, then 10,240,755 more
of `sin`, `cos` and `tan`: 0 wrong bits. On both back ends 206 classes with 592,942 arguments, among them 43,566
beside a middle: 0 wrong bits.

## `exp`, `log`, `pow`

The first steps have the same form. Their bounds, added up from the code, against what the code takes (`z = r r`, `f` the
result over a power of two):

| function | bound | the code |
|---|---|---|
| `exp` | `5.1 u z f + 2^-78 f`, for a subnormal result `6.0 u z f` | `6 u z f + 2^-74 f` |
| `log` with a row | `0.51 * 2^-71` | `2^-71` |
| `log` beside 1 | `2.1 u r^3 + 2^-80 r` | `4 u r^3 + 2^-75 r` |
| `pow` | the logarithm: `0.4 * 2^-79`, beside 1 `0.38 u r^3 / 2^7` | `2^-79`, `2^-60 r^3 + 2^-79 r` |

**The second step** makes `e^rest`, or the logarithm, in rows and rounds it when all numbers within 2^28 units round alike.

- ln2 is a table of 10 limbs, or `2/3 (1 + 1/27 (1 + 3/45 (1 + 5/63 (..))))`: each term is below a ninth of the one before,
  `9 n + 9` terms, below 2 units.
- `e^rest`, `0 <= rest < ln2`: a term has an error below `1.5 n + 4`, there are at most `28 n + 3`: below
  `42 n^2 + 117 n + 12` units, and the rest itself is within `2 * 1077` units.
- `log x = k ln2 +- 2 artanh c` with `c < 0.172`: the square and each power lose `2 n + 2` units, there are at most `5.5 n + 1`
  terms: below `2,200 + 44 n + 26 n^2` units. `pow` takes three limbs more, so `|y| < 2^63` makes less than one unit of it.

Both stay below 2^28 units for rows of up to 2,400 limbs, which is 67,000 bits. The start is 8 limbs. For `exp` and `log` the
value is never a middle (Lindemann), so some length decides. `pow` first takes out the cases where the power is an `f64` or
a middle (`dm_pow_dyadic`); for the others it is irrational or has more than 54 bits.

## What a call costs

Instructions of one call on the native back end, the measuring loop taken off, the mean of 3,840 arguments of the class (beside a
middle: 24 to 1,440 arguments that lie within 2^-18 to 2^-24 of a last place of the middle of two `f64`, so the first step can not decide). *Published*:
the text of one file that this one replaces. *Before*: this text in its first form, whose far step divided by pi/2. The limit
for each class is 1.10 times the published cost.

| `sin`, size of the argument | published | before | now | now / published |
|---|---|---|---|---|
| 2^12 | 306 | 370 | 292 | 0.95 |
| 2^19 | 271 | 328 | 287 | 1.06 |
| 2^20 | 991 | 2,159 | 968 | 0.98 |
| 2^22 | 1,033 | 2,254 | 999 | 0.97 |
| 2^26 | 993 | 2,573 | 969 | 0.98 |
| 2^30 | 995 | 2,600 | 978 | 0.98 |
| 2^40 | 990 | 2,542 | 961 | 0.97 |
| 2^50 | 989 | 2,619 | 983 | 0.99 |
| 2^60 | 974 | 3,010 | 972 | 1.00 |
| 2^80 | 973 | 2,879 | 978 | 1.00 |
| 2^100 | 973 | 3,485 | 970 | 1.00 |
| 2^150 | 992 | 4,576 | 990 | 1.00 |
| 2^200 | 998 | 5,607 | 964 | 0.97 |
| 2^300 | 973 | 7,512 | 965 | 0.99 |
| 2^400 | 995 | 10,509 | 982 | 0.99 |
| 2^500 | 991 | 12,536 | 971 | 0.98 |
| 2^600 | 1,001 | 16,645 | 966 | 0.96 |
| 2^700 | 1,000 | 20,810 | 966 | 0.97 |
| 2^800 | 1,003 | 24,350 | 999 | 1.00 |
| 2^900 | 1,067 | 29,296 | 1,000 | 0.94 |
| 2^1000 | 974 | 33,226 | 978 | 1.00 |
| 2^1023 | 973 | 34,580 | 968 | 0.99 |

| class | published | before | now | now / published |
|---|---|---|---|---|
| `sin` usual | 270 | 295 | 275 | 1.02 |
| `sin` small | 162 | 281 | 148 | 0.92 |
| `sin` the argument is the result | 77 | 43 | 34 | 0.44 |
| `sin` 0, infinity, NaN | 65 | 47 | 48 | 0.74 |
| `sin` beside a multiple of pi/2 | 7,131 | 159,591 | 4,289 | 0.60 |
| `sin` beside a middle | 77,129 | 97,298 | 26,748 | 0.35 |
| `sin` beside a middle, small | 35,497 | 107,976 | 13,695 | 0.39 |
| `sin` beside a middle, 2^19 | 82,697 | 93,466 | 28,812 | 0.35 |
| `sin` beside a middle, 2^60 | 81,279 | 97,895 | 29,232 | 0.36 |
| `sin` beside a middle, 2^1000 | 123,994 | 184,048 | 46,877 | 0.38 |
| `cos` usual | 267 | 330 | 275 | 1.03 |
| `cos` 2^20 | 1,001 | 2,222 | 972 | 0.97 |
| `cos` 2^200 | 1,004 | 5,658 | 967 | 0.96 |
| `cos` 2^1000 | 997 | 33,261 | 981 | 0.98 |
| `cos` beside a multiple of pi/2 | 7,034 | 157,803 | 4,227 | 0.60 |
| `cos` beside a middle | 76,751 | 93,013 | 26,575 | 0.35 |
| `cos` beside a middle, 2^60 | 79,015 | 94,305 | 28,490 | 0.36 |
| `cos` beside a middle, 2^1000 | 123,009 | 293,871 | 46,397 | 0.38 |
| `tan` usual | 428 | 692 | 384 | 0.90 |
| `tan` small | 213 | 486 | 130 | 0.61 |
| `tan` the argument is the result | 82 | 24 | 28 | 0.34 |
| `tan` 2^20 | 1,165 | 2,751 | 1,085 | 0.93 |
| `tan` 2^200 | 1,078 | 5,878 | 1,027 | 0.95 |
| `tan` 2^1000 | 1,146 | 33,972 | 1,088 | 0.95 |
| `tan` beside a multiple of pi/2 | 17,839 | 727,967 | 13,452 | 0.75 |
| `tan` beside a middle | 80,685 | 205,899 | 31,690 | 0.39 |
| `tan` beside a middle, small | 39,924 | 174,498 | 18,676 | 0.47 |
| `tan` beside a middle, 2^60 | 85,777 | 208,712 | 34,149 | 0.40 |
| `tan` beside a middle, 2^1000 | 128,684 | 386,407 | 52,075 | 0.40 |
| `exp` usual | 391 | 249 | 249 | 0.64 |
| `exp` small | 273 | 249 | 249 | 0.91 |
| `exp` 16 to 500 | 390 | 249 | 249 | 0.64 |
| `exp` result below 2^-1022 | 460 | 316 | 316 | 0.69 |
| `exp` 0, infinity, NaN | 80 | 77 | 77 | 0.96 |
| `exp` beside a middle | 36,878 | 29,051 | 18,416 | 0.50 |
| `log` usual | 552 | 265 | 265 | 0.48 |
| `log` beside 1 | 208 | 205 | 206 | 0.99 |
| `log` below 2^-1022 | 572 | 289 | 289 | 0.51 |
| `log` 0, infinity, NaN | 65 | 63 | 63 | 0.97 |
| `log` beside a middle | 61,909 | 52,074 | 34,415 | 0.56 |
| `log` beside a middle, beside 1 | 18,929 | 16,234 | 11,376 | 0.60 |
| `pow` usual | 1,118 | 704 | 704 | 0.63 |
| `pow` whole power | 1,121 | 702 | 702 | 0.63 |
| `pow` exact result | 1,078 | 700 | 700 | 0.65 |
| `pow` result on a middle | 1,573 | 1,139 | 1,139 | 0.72 |
| `pow` result below 2^-1022 | 1,200 | 778 | 778 | 0.65 |
| `pow` 0, infinity, NaN | 263 | 211 | 211 | 0.80 |
| `pow` beside a middle | 301,649 | 208,375 | 147,460 | 0.49 |
| `atan` usual | 279 | 281 | 256 | 0.92 |
| `atan` small | 257 | 292 | 263 | 1.02 |
| `atan` large | 258 | 284 | 259 | 1.01 |
| `atan` above 2^60 | 40 | 52 | 32 | 0.81 |
| `atan` 0, infinity, NaN | 98 | 104 | 92 | 0.95 |
| `atan` beside a middle | 76,513 | 55,062 | 25,705 | 0.34 |
| `atan` beside a middle, small | 42,200 | 94,089 | 14,764 | 0.35 |
| `atan` beside a middle, large | 35,185 | 57,123 | 13,294 | 0.38 |
| `atan2` usual | 302 | 349 | 297 | 0.98 |
| `atan2` y = x | 300 | 357 | 296 | 0.99 |
| `atan2` on an axis | 112 | 112 | 91 | 0.81 |
| `atan2` y below x / 2^10 | 300 | 364 | 299 | 1.00 |
| `atan2` y / x 2^-62 to 2^-57 | 244 | 277 | 121 | 0.50 |
| `atan2` below 2^-1022 | 400 | 363 | 306 | 0.76 |
| `atan2` quotient on a middle | 273 | 182 | 165 | 0.61 |
| `atan2` 0, infinity, NaN | 110 | 130 | 103 | 0.94 |
| `atan2` beside a middle | 74,430 | 49,069 | 25,054 | 0.34 |
| `atan2` beside a middle, y below x / 2^20 | 21,643 | 52,915 | 8,874 | 0.41 |
| `asin` usual | 392 | 384 | 361 | 0.92 |
| `asin` small | 372 | 382 | 360 | 0.97 |
| `asin` beside 1 | 378 | 441 | 357 | 0.94 |
| `asin` 0, infinity, NaN | 32 | 39 | 35 | 1.08 |
| `asin` beside a middle | 80,515 | 55,262 | 27,373 | 0.34 |
| `asin` beside a middle, beside 1 | 58,029 | 156,410 | 20,656 | 0.36 |
| `acos` usual | 372 | 355 | 344 | 0.92 |
| `acos` beside 1 | 377 | 354 | 344 | 0.91 |
| `acos` 0, infinity, NaN | 33 | 35 | 35 | 1.07 |
| `acos` beside a middle | 40,805 | 30,592 | 14,138 | 0.35 |
| `acos` beside a middle, beside 1 | 31,128 | 58,982 | 10,762 | 0.35 |
| `hypot` usual | 171 | 154 | 154 | 0.90 |
| `hypot` one side 2^20 times larger | 168 | 151 | 151 | 0.90 |
| `hypot` 2^600 | 210 | 198 | 198 | 0.94 |
| `hypot` below 2^-1022 | 411 | 394 | 394 | 0.96 |
| `hypot` result on a middle | 407 | 300 | 300 | 0.74 |
| `hypot` 0, infinity, NaN | 115 | 115 | 115 | 1.00 |
| `hypot` beside a middle | 409 | 297 | 297 | 0.73 |

The whole measurement has 206 classes on each back end, and 1,570 more on the native one: each binade of the functions of one
argument, each ratio from 2^-70 to 2^70 for `atan2` and `hypot`. The largest quotient of the 206 is 1.08 there. On the LLVM back end `sin` and `cos`
of usual size have 1.05 to 1.10 (98,304 arguments near 2^19: 1.08), and no other class is above 1.08. A class with few arguments moves by the rare one beside a middle,
which costs about 27,000 instructions (77,000 in the published text): six of the 1,570 classes, with 24 arguments each, came out above 1.10 by one such argument,
and with 8,192 arguments each of them has 0.92 to 1.05.
