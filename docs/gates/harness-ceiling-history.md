# Harness ceiling history, rows 247 -> 260

The oldest rows of the `HARNESS_CEILING` history in `scripts/check_gate_wiring.py`, moved there
unchanged so that the file stays under its line limit. The newer rows stay beside the constant.

```text
# 247 -> 249. Two mutation proofs that could not be folded joined the harness in
# this integration: scripts/test_exec_semantics_gate.py (nine replayed tier logs
# proving the executable-semantics gate attributes a failing target instead of
# exiting 0) and scripts/test_smoke_wiring_lint.py (five fixture repos proving the
# smoke-wiring lint reds a class=gate row that reaches no workflow, and reds an
# "UNCONDITIONALLY" claim written from inside preflight's `--full` branch). Both
# drive their gate through its REAL CLI as a subprocess, so neither can be folded
# behind a `--self-test` flag without importing the gate it is meant to mutate.
# 249 -> 250 for examples/mindc_mind/selfhost_so_provenance_smoke.py, which is not a
# mutation proof at all but a GATE in its own right: it is the only thing asserting
# that _selfhost_so.resolve_so() still refuses an oracle it cannot prove fresh, and
# that no sibling smoke opts out of that contract unnamed.
# 250 -> 251 -> 250: the exec_semantics_markers.sh extraction was reversed.
# Historical rationale moved to docs/gates/exec-semantics-tiers.md; the shell
# functions remain together in exec_semantics_gate.sh, below its source ceiling.
# 252 -> 257 adds five advance/LOOP modules under the same source ceilings.
# 257 -> 258 adds self_host_alias_controls_smoke.py for alias/scope/join controls.
# 258 -> 259 adds the required, non-vacuous two-feature pqc_hybrid_ci.sh gate.
# 259 -> 260 adds the required pure-MIND v04 prefix mirror gate driver.
```
