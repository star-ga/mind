# Finite arithmetic circuits — Pure MIND example

The `permanent_2x2.mind` program encodes the 2×2 permanent
`perm([[a,b],[c,d]]) = a*d+b*c` in a tiny arithmetic DAG.
A circuit includes 4 input gates, 2 multiplication gates and 1 addition
gate (7 gates total); the gate-count convention includes input gates.

It **actually evaluates an encoded DAG** using exact signed i64 arithmetic
with restricted inputs, output bounds, strict 1-based backward references,
and fail-closed opcode checks. The independent reference computes `ad+bc`
without consulting the DAG. Positive tests check three input assignments, with independently pinned outputs 10, 57 and 0.
Negative checks: incorrect but structurally valid multiplication edge, forward reference, unknown operation, out-of-bound
input, overflowing output bound, and out-of-range node count.

This is a bounded example of arithmetic-gate evaluation. It does **not**
formalize the permanent for arbitrary dimension, polynomial families,
asymptotic circuit lower bounds, or VP versus VNP.

## Native local replay

Every circuit calculation and every rejection is in the MIND program. To build
and run it with the native backend (`--emit binary`, because the `Mind.toml` at
the repository root selects a library):

```sh
mindc check examples/arithmetic_circuits/permanent_2x2.mind
mindc build examples/arithmetic_circuits/permanent_2x2.mind \
  --backend native --target cpu --emit binary --out permanent_2x2.elf
./permanent_2x2.elf
echo $?
```

The program writes exactly these four lines to stdout, writes nothing to
stderr, and exits with status 0:

```text
EXAMPLE=ARITHMETIC_CIRCUIT
CASES=3
NEGATIVE=6
THEOREM_AUTHORITY=NONE
```

A failed check exits with a nonzero status instead: 10 to 15 for the three
positive cases, 20 to 25 for the six negative controls.
It exits 2 if an allocation fails and 90 if the result write is short.
