# Acknowledgments

People who found real problems in MIND. Each entry names the reporter, what they
found, and the change that fixed it. Thank you.

How to be listed: send a problem report or a change proposal (see
[Contributing](CONTRIBUTING.md#making-contributions)). An entry is added when
the report is accepted, and the fix is linked when it lands.

| Reporter | Found | Report | Fixed in |
|---|---|---|---|
| @Neutize | The MLIR printer emits symbolic tensor dimensions by name (`tensor<Bx4xf32>`) instead of `?` | #419 | open |
| @mateososa48 | Autodiff returns an empty gradient map for programs with `for` or `while` loops | #412 | open |
| @oppo2357 | The broadcast shape error does not name the conflicting axis | #418 | open |
| @windsup516 | Parentheses around a call can hide a symbolic-dimension conflict; a parameter that shadows a module tensor raises a false conflict | #420, #414 | open |
| @max60504-cell | Reproducers for the symbolic-dimension call-scope problems | #414 | open |
