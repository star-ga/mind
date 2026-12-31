#!/usr/bin/env bash
# arch_gate.sh - architectural-governance gate (arch-mind).
#
# Re-scans the tree with arch-mind's MIND reflection at pinned commit c12d08b3
# (c12d08b31a166b774abb775a4b1974dbe2b8b6e0) and enforces .arch-mind/rules.mind.
# Fails closed when:
#   1. the arch-mind binary is missing or does not match the pinned tool hashes,
#   2. .arch-mind/rules.mind is missing or empty,
#   3. sidecar-scan fails or writes nothing,
#   4. check-rules reports 0 rules, or
#   5. any rule regresses against origin/main in its rule direction (merge-
#      procedure interim rule: no rule may get worse than origin/main, while
#      not demanding absolute floors main has never met),
#   6. ARCH_BASE_REF is set and is not a proper ancestor of HEAD, or
#   7. the run is a GitHub Actions run and ARCH_BASE_REF is not set.
# Two rules have limits of their own for release 0.10.9 (.arch-mind/release_rules.tsv, scripts/arch_release_rules.py):
# an import chain has 7 modules at most, and 80 percent of the modules are pure, 85 percent again from the next version on.
# Base (ARCH_BASE_REF; .github/workflows/ci.yml names it for each event): the
# main tip that this change lands on, never a later main, never a commit from
# inside the change. pull_request: HEAD^1, the base parent of the merge commit.
# push (to land/next only): origin/main, the tip that the landing goes on, so a landing of several commits is
# one unit (a fast-forward of one pull request: the two trees of its pull request run).
# workflow_dispatch: HEAD^1, the tip commit only. A base that is not a proper
# ancestor of HEAD (land/next not on top of main) fails the job, with
# no fallback. MIND-CI (mindci.toml) names origin/main.
# Prints asserted=<rules enforced>. --self-test: the gate on planted changes of this tree, each with the wanted status and line.
set -uo pipefail

ARCH_MIND_PIN="c12d08b31a166b774abb775a4b1974dbe2b8b6e0"
CLI_SHA256="bffd3bc841817978de80ac24e81c04c7a119ab823a3c1e31bae618a0c1579660"
REFLECT_SHA256="980ad5c540067c7f98c7ef7e2b519b39836125d7e5d1b2f4c63159bc2cadbf79"
ENGINE_SHA256="910ed02c361d08d774c50168722ee0f121121939e83626701607cce01e2ad153"
LOOK_TOOLS="sibling_loader.py scan_scope.py mind_lex.py mind_parse.py mind_calls.py mind_effects.py summary.py" # the third look reads with them
LOOK_SHA256="ec607c2bd7c53a6e8bb3e8a79f58c52064e074b603d180268d47d8a0bf4d5c69" LOOK_TAG="v0.10.6" # the hash of these files, one after the other; the release to compare with

ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$ROOT" || exit 1

if [ "${1:-}" = "--self-test" ]; then
  T="$(mktemp -d "${TMPDIR:-/tmp}/arch-self.XXXXXX")" || exit 1; trap 'rm -rf "$T"' EXIT; bad=0; ran=0
  E="$T/tree/std/os_evidence.mind"; S="$T/tree/std/string.mind"; N="$T/tree/std/arch_self_new.mind"; F=fs_read_dir_checked_ev; L="lost against"
  g() { git -C "$T/tree" -c user.name=self-test -c user.email=self@test.invalid "$@"; }; release() { g tag -f "$LOOK_TAG" "$1" > /dev/null; }
  commit() { g add -A && g commit -q --no-verify -m "$1" || { echo "::error::self-test: $1: nothing was planted"; bad=1; }; }
  planted() { # planted NAME WANTED-STATUS WANTED-TEXT: commits what the caller planted in $T/tree and runs the gate on it
    commit "$1"; [ -z "${TAG_HEAD:-}" ] || release HEAD
    ARCH_BASE_REF=HEAD^1 bash "$T/tree/scripts/arch_gate.sh" > "$T/log" 2>&1; local got=$?; ran=$((ran + 1))
    if [ "$got" = "$2" ] && grep -q "$3" "$T/log"; then echo "self-test: $1: status $got, as wanted"; else
      tail -n 14 "$T/log"; echo "::error::self-test: $1: status $got, want $2 with '$3'"; bad=1; fi; g reset -q --hard "$START"; release "$START"; }
  # E holds evidence calls, the first one in F; S holds none. add FILE LINE: at the top of its first function. check FILE: two branch
  # words there, so the first two looks are red. gone NAME: a check in S, the first evidence call has another name. MANY: for a tenth call.
  add() { sed -i '0,/^pub fn .* -> i64 {$/s//&\n    '"$2"'/' "$1"; }; check() { add "$1" 'if 1 > 2 { return 0; }'; }
  gone() { check "$S"; sed -i '0,/\bevidence_record(/s//'"$1"'(/' "$E"; }; MANY="$(printf 'if a > %d { return 0; } ' $(seq 1000))"
  git clone -q --shared --no-hardlinks . "$T/tree" && g checkout -q --detach "$(git rev-parse HEAD)" && g rm -rq . ':!std' ':!scripts' ':!.arch-mind' ':!runtime-support' ':!Cargo.toml' ':!tests/float_modules_targets.rs' || exit 1
  g for-each-ref --format='delete %(refname)' refs/heads | g update-ref --stdin || exit 1  # a run on main has a local main, a pull request has none
  pure() { for n in $(seq "$1" "$2"); do printf 'pub fn arch_pure_%d(a: i64) -> i64 {\n    a\n}\n' "$n" > "$T/tree/std/arch_pure_$n.mind"; done; }
  pure 1 50 # without examples and tools the share of pure modules is under its floor
  commit "std alone, for speed"; START="$(g rev-parse HEAD)"; g update-ref refs/remotes/origin/main "$START"; release "$START"
  NEW="$(for n in $(seq 20); do printf 'pub fn arch_new_%d(a: i64) -> i64 {\n' "$n"; printf '    if a > %d { return 1; }\n' $(seq "$n"); printf '    a\n}\n'; done)"
  echo "$NEW" > "$N"; planted "a new file with no evidence call (the second look)" 0 "^OK: all .* HEAD^1\.$"
  echo "$NEW" > "$N"; sed -i '0,/\bevidence_record(/s//lost_record(/' "$E"; planted "a lost evidence call beside a new file" 1 "FAIL\] EVIDENCE_FLOOR"
  check "$S"; planted "a new check in a module without evidence" 0 "third look: no loss"; gone lost_record; planted "a lost call" 1 "$L"
  gone audit_record; planted "another callee for a lost call" 1 "$L"; gone '\/\/ evidence_record'; planted "a comment for a lost call" 1 "$L"
  gone noop.evidence_record; planted "a path before the name of a lost call" 1 "$L"
  gone lost_record; echo "enum $F { evidence_record(i64) }" >> "$E"; planted "an enum with the name of the function for a lost call" 1 "$L"
  gone lost_record; echo "const $F: i64 = evidence_record(0, 0, 0, 0, 0, 0);" >> "$E"; planted "a constant with the name of the function" 1 "$F stands for two things"
  gone lost_record; echo "module m { fn $F(a: i64) -> i64 { evidence_record(a, 0, 0, 0, 0, 0) } }" >> "$E"; planted "a function of that name in a block" 1 "$L"
  gone lost_record; add "$E" 'enum K { evidence_record(i64) }'; planted "an enum in the function for a lost call" 1 "evidence_record stands for two things"
  gone lost_record; add "$E" '#[evidence_record(1)]\n    const G: i64 = 1;'; planted "an attribute for a lost call" 1 "evidence_record stands for two things"
  check "$S"; calls=($(grep -n '\bevidence_record(' "$E" | cut -d: -f1)); sed -i "${calls[0]}{h;d};${calls[-1]}G" "$E"; planted "a call moved out of its function" 1 "$L"
  check "$E"; planted "a new branch in a module with evidence and no call beside it" 1 "third look: std/os_evidence.mind: .* LOWER"
  check "$E"; add "$S" "$MANY"; echo "enum K { evidence_record(i64) }" >> "$E"; planted "a new branch beside an enum variant" 1 "std/os_evidence.mind: .* LOWER"
  check "$E"; add "$S" "$MANY"; add "$E" 'audit_none(1);'; planted "a new branch beside a call that the base does not know" 1 "std/os_evidence.mind: .* LOWER"
  add "$S" '\/\/ evidence (x)'; commit "a comment"; release HEAD; sed -i '/evidence (x)/d' "$S"; planted "the comment goes away" 0 "third look: no loss"
  add "$S" 'evidence_record(0);'; commit "a younger call"; sed -i '/evidence_record(0)/d' "$S"; planted "a call younger than the release is lost" 1 "$L HEAD^1"
  check "$S"; g tag -d "$LOOK_TAG" > /dev/null; planted "no tag" 0 "third look: no loss against the merge base with origin/main"
  g update-ref -d refs/remotes/origin/main; check "$S"; g tag -d "$LOOK_TAG" > /dev/null; planted "no tag and no main" 1 "third look: NOT_RUN"
  check "$S"; TAG_HEAD=1 planted "the tag stands on the change itself" 1 "third look: NOT_RUN"
  # The two rules of this release (scripts/arch_release_rules.py), each planted case for its own reason.
  R="$T/tree/.arch-mind/release_rules.tsv"; TOML="$T/tree/std/toml.mind"; M="$T/tree/Cargo.toml"; BITS="$T/tree/tests/float_modules_targets.rs"
  float() { printf 'pub fn arch_float(a: f64) -> f64 {\n    a\n}\n' >> "$1"; }; next() { sed -i '0,/^version = .*/s//version = "0.10.10"/' "$M"; }
  printf 'import std.toml;\npub fn arch_deep(a: i64) -> i64 {\n    a\n}\n' > "$N"; planted "a chain of 8 modules" 1 "longest import chain 8, limit 7"
  sed -i 's/^depth\t7$/depth\t8/' "$R"; planted "a higher limit of the chain" 1 "the limit of the import chain went up from 7 to 8"
  float "$S"; planted "a pure module made impure" 1 "std/string.mind is pure on the base and impure now"
  float "$N"; planted "a new impure module without a row" 1 "std/arch_self_new.mind is new, impure by float and has no row"
  rm "$T"/tree/std/arch_pure_*; planted "too few pure modules" 1 "is under the floor 8000 of version 0.10.9"
  next; planted "the next version with the share of this one" 1 "is under the floor 8500 of version 0.10.10"
  pure 51 200; next; planted "the next version with the row was-pure" 1 "the row was-pure ended with 0.10.9, and this is 0.10.10"
  float "$TOML"; planted "a second function with a float in std.toml" 1 "std/toml.mind: the functions with a float are"
  sed -i 's/fn tv_float_value(h: i64)/fn tv_float_value(h: i64, k: i64)/' "$TOML"; planted "another signature in std.toml" 1 "std/toml.mind: the functions with a float are"
  printf 'was-pure\tstd/string.mind\tarch_float(a: f64) -> f64\n' >> "$R"; float "$S"; planted "a second row was-pure" 1 "one row was-pure at most, not 2"
  sed -i '/^new-os\tstd\/fs_text/s/,write$//' "$R"; planted "a call of the system that its row does not have" 1 "std/fs_text.mind: its calls of the system are"
  sed -i 's/"detmath_arc"/"detmath_ark"/' "$BITS"; planted "a test that does not name its module" 1 "std/detmath_arc.mind: its test .* does not name it"
  sed -i 's/^#!\[cfg(all(/&unix, /' "$BITS"; planted "a test for some targets only" 1 "does not run on each target: \['unix'\]"
  printf 'new-float\tstd/string.mind\ttests/float_modules_targets.rs\n' >> "$R"; planted "a row that nobody needs" 1 "std/string.mind: the row new-float is not needed"
  [ "$bad" = 0 ] && echo "asserted=$ran"; exit "$bad"
fi

AM="${ARCH_MIND:-}"
if [ -z "$AM" ]; then
  if command -v arch-mind >/dev/null 2>&1; then AM="$(command -v arch-mind)"
  elif [ -x "$HOME/arch-mind/bin/arch-mind" ]; then AM="$HOME/arch-mind/bin/arch-mind"
  elif [ -x "$ROOT/../arch-mind/bin/arch-mind" ]; then AM="$ROOT/../arch-mind/bin/arch-mind"
  fi
fi
if [ -z "$AM" ]; then
  echo "::error::arch-mind not found (set ARCH_MIND or put arch-mind on PATH)"
  exit 1
fi
AM_BIN="$(command -v "$AM" 2>/dev/null || printf '%s' "$AM")"
if [ ! -f "$AM_BIN" ] || [ ! -x "$AM_BIN" ]; then
  echo "::error::arch-mind binary is missing or not executable: $AM"
  exit 1
fi

AM_ROOT="$(cd "$(dirname "$AM_BIN")/.." 2>/dev/null && pwd)"
if [ ! -d "$AM_ROOT/tools" ]; then
  echo "::error::arch-mind tools directory missing under $AM_ROOT"
  exit 1
fi
if [ -e "$AM_ROOT/.git" ]; then
  am_head="$(git -C "$AM_ROOT" rev-parse HEAD 2>/dev/null || true)"
  if [ "$am_head" != "$ARCH_MIND_PIN" ]; then
    echo "::error::arch-mind HEAD is '$am_head', expected pinned '$ARCH_MIND_PIN'"
    exit 1
  fi
fi
printf '%s  %s\n%s  %s\n%s  %s\n' \
  "$CLI_SHA256" "$AM_ROOT/tools/arch_mind_cli.py" \
  "$REFLECT_SHA256" "$AM_ROOT/tools/mind_reflect.py" \
  "$ENGINE_SHA256" "$AM_ROOT/tools/rules_engine.py" | sha256sum -c - >/dev/null 2>&1 \
  && [ "$(cd "$AM_ROOT/tools" && cat $LOOK_TOOLS | sha256sum)" = "$LOOK_SHA256  -" ] || {
  echo "::error::arch-mind tool sha256 mismatch against pinned commit ${ARCH_MIND_PIN:0:8}"
  exit 1
}

[ -s .arch-mind/rules.mind ] || { echo "::error::.arch-mind/rules.mind missing or empty"; exit 1; }

WORK="$(mktemp -d "${TMPDIR:-/tmp}/arch-gate.XXXXXX")" || exit 1
trap 'rm -rf "$WORK"' EXIT

FIX=.arch-mind/last_summary.json
rm -f "$FIX"
LOG="$WORK/head-scan.log"
"$AM_BIN" sidecar-scan --repo . --lang mind --out "$FIX" > "$LOG" 2>&1 || {
  tail -n 20 "$LOG"
  echo "::error::arch-mind sidecar-scan failed"
  exit 1
}
[ -s "$FIX" ] || { echo "::error::scan produced no fixture"; exit 1; }

out=$("$AM_BIN" check-rules --repo . --fixture "$FIX" --rules .arch-mind/rules.mind --mode enforce 2>&1)
rc=$?
echo "$out"
n=$(sed -n '/^rules: \([0-9][0-9]*\).*/{s//\1/p;q;}' <<<"$out")
[ -n "$n" ] && [ "$n" -ge 1 ] || {
  echo "::error::check-rules reported no rules; a pass would assert nothing"
  exit 1
}

BASE_REF="${ARCH_BASE_REF:-}"
if [ -z "$BASE_REF" ]; then
  # On a push to main the default base (origin/main) is HEAD: a pass would assert nothing.
  if [ -n "${GITHUB_ACTIONS:-}" ]; then
    echo "::error::ARCH_BASE_REF is not set in CI; the workflow must name the base"
    exit 1
  fi
  if git rev-parse --verify "origin/main^{commit}" >/dev/null 2>&1; then
    BASE_REF="origin/main"
  elif git rev-parse --verify "main^{commit}" >/dev/null 2>&1; then
    BASE_REF="main"
  else
    echo "::error::cannot resolve origin/main or main for baseline rule comparison"
    exit 1
  fi
else
  HEAD_SHA="$(git rev-parse --verify "HEAD^{commit}" 2>/dev/null)" || {
    echo "::error::HEAD does not resolve to a commit"
    exit 1
  }
  # A named base is the tree that HEAD landed on. A base equal to HEAD asserts
  # nothing. A base outside the history of HEAD (forced push) is another line.
  # A base that is no commit here (new branch: 40 zeros) gets the same refusal.
  BASE_SHA="$(git rev-parse --verify "${BASE_REF}^{commit}" 2>/dev/null)" || BASE_SHA="no such commit"
  if [ "$BASE_SHA" = "no such commit" ] || [ "$BASE_SHA" = "$HEAD_SHA" ] || ! git merge-base --is-ancestor "$BASE_SHA" "$HEAD_SHA"; then
    echo "::error::ARCH_BASE_REF '$BASE_REF' ($BASE_SHA) is not a proper ancestor of HEAD ($HEAD_SHA)"
    exit 1
  fi
  echo "arch-mind base: $BASE_REF = $BASE_SHA, a proper ancestor of HEAD $HEAD_SHA"
fi

BASE_DIR="$WORK/base"
mkdir -p "$BASE_DIR" || exit 1
git archive "$BASE_REF" | tar -x -C "$BASE_DIR" || {
  echo "::error::failed to archive baseline ref '$BASE_REF'"
  exit 1
}
[ -s "$BASE_DIR/.arch-mind/rules.mind" ] || {
  echo "::error::baseline '$BASE_REF' is missing .arch-mind/rules.mind"
  exit 1
}

BASE_FIX="$WORK/base_summary.json"
BASE_LOG="$WORK/base-scan.log"
"$AM_BIN" sidecar-scan --repo "$BASE_DIR" --lang mind --out "$BASE_FIX" > "$BASE_LOG" 2>&1 || {
  tail -n 20 "$BASE_LOG"
  echo "::error::baseline arch-mind sidecar-scan failed on '$BASE_REF'"
  exit 1
}
[ -s "$BASE_FIX" ] || { echo "::error::baseline scan produced no fixture"; exit 1; }

HEAD_SCAN="$WORK/head_scan.json"
BASE_SCAN="$WORK/base_scan.json"
"$AM_BIN" scan --fixture "$FIX" --out "$HEAD_SCAN" >/dev/null 2>&1 || {
  echo "::error::failed to compute Q16 metric snapshot for working tree"
  exit 1
}
"$AM_BIN" scan --fixture "$BASE_FIX" --out "$BASE_SCAN" >/dev/null 2>&1 || {
  echo "::error::failed to compute Q16 metric snapshot for baseline '$BASE_REF'"
  exit 1
}
[ -s "$HEAD_SCAN" ] && [ -s "$BASE_SCAN" ] || {
  echo "::error::metric snapshot is empty"
  exit 1
}

# The two density metrics divide evidence calls and protected symbols by all branches and symbols of the product, so a
# new file with no such duty lowers them though nothing is lost. For these two, "no worse than the base" is asked twice:
# the number of calls and of marks of the whole head is not below the base, and the share holds in the files that the
# base has as product. For that the head is scanned once more without its new product files: the .mind files that the
# change adds (a renamed file is not an added one), and the folders that leave the scope `tooling`. The floors of
# rules.mind hold for the whole head. A tree with uncommitted .mind files gets no such second look.
OLD_SCAN="$HEAD_SCAN"
if [ -z "$(git status --porcelain -- '*.mind' .arch-mind/rules.mind)" ]; then
  git diff -z --name-only --diff-filter=A -M -l0 "$BASE_REF" HEAD -- '*.mind' > "$WORK/new.list" || {
    echo "::error::the list of added files failed"; exit 1; }
  python3 - "$BASE_DIR/.arch-mind/rules.mind" .arch-mind/rules.mind "$BASE_DIR" >> "$WORK/new.list" <<'PY' || exit 1
import re
import sys
from pathlib import Path

SCOPE = re.compile(r'\[arch_scope\(tooling\)\]\s*const\s+\w+\s*:\s*str\s*=\s*"([^"]*)"')
base, head = ({f.strip().rstrip("/") for m in SCOPE.findall(Path(p).read_text(encoding="utf-8")) for f in m.split(",") if f.strip()}
              for p in sys.argv[1:3])
for f in sorted(head - base):
    if any((Path(sys.argv[3]) / f).rglob("*.mind")):
        print(f"::error::{f} is product in the base: it can not enter the scope tooling", file=sys.stderr)
        sys.exit(1)
sys.stdout.write("".join(f + "\0" for f in sorted(base - head)))
PY
  if [ -s "$WORK/new.list" ]; then
    OLD_DIR="$WORK/old"; OLD_SCAN="$WORK/old_scan.json"
    mkdir -p "$OLD_DIR" && git archive HEAD | tar -x -C "$OLD_DIR" || { echo "::error::failed to archive HEAD"; exit 1; }
    while IFS= read -r -d '' f; do rm -rf -- "${OLD_DIR:?}/${f:?}"; done < "$WORK/new.list"
    "$AM_BIN" sidecar-scan --repo "$OLD_DIR" --lang mind --out "$WORK/old_summary.json" >/dev/null 2>&1 \
      && "$AM_BIN" scan --fixture "$WORK/old_summary.json" --out "$OLD_SCAN" >/dev/null 2>&1 && [ -s "$OLD_SCAN" ] || {
      echo "::error::scan of the head without its new files failed"
      exit 1
    }
  fi
fi

# The third look, for EVIDENCE_FLOOR alone when the two above are red, counts calls in functions (tokens: no comment, no declaration).
# No loss: (1) each call of the base is there, by module, function and callee, and both names stand for one thing; (2) in the modules
# that hold a call on the base the calls to its callees for each branch word are not fewer, in each and in all. Its base: where HEAD left
# the release LOOK_TAG, or else main, never HEAD; without one it is NOT_RUN and red. BASE_REF has to hold too, for younger calls.
LOOK_DIR=""; LOOK_NAME="HEAD has no older merge base with $LOOK_TAG or main"
for name in "refs/tags/$LOOK_TAG" refs/remotes/origin/main refs/heads/main; do
  look="$(git merge-base HEAD "$name" 2>/dev/null)"; [ -n "$look" ] && [ "$look" != "$(git rev-parse HEAD)" ] || continue
  LOOK_NAME="the merge base with ${name#refs/*/} (${look:0:12})"; LOOK_DIR="$WORK/look"
  mkdir -p "$LOOK_DIR" && git archive "$look" | tar -x -C "$LOOK_DIR" || { echo "::error::failed to archive $look"; exit 1; }; break
done

python3 - "$AM_ROOT/tools" "$BASE_DIR/.arch-mind/rules.mind" ".arch-mind/rules.mind" "$BASE_SCAN" "$HEAD_SCAN" "$BASE_REF" "$OLD_SCAN" "$BASE_FIX" "$FIX" "$LOOK_DIR" "$LOOK_NAME" <<'PY'
import json
import sys
from pathlib import Path

tools_dir, base_rules_path, head_rules_path, base_scan_path, head_scan_path, base_ref, old_scan_path, base_fix, head_fix, look_dir, look_name = sys.argv[1:]
sys.path[:0] = [tools_dir, "scripts"]
import arch_release_rules as parts  # noqa: E402
import rules_engine as eng  # noqa: E402

base_rules = eng.load_rules(Path(base_rules_path))
head_rules = eng.load_rules(Path(head_rules_path))
if not base_rules or not head_rules:
    print("::error::0 rules loaded from rules.mind", file=sys.stderr)
    sys.exit(1)

base_by_name = {r.name: r for r in base_rules}
head_by_name = {r.name: r for r in head_rules}
for name, br in base_by_name.items():
    if name not in head_by_name:
        print(f"::error::rule {name} from {base_ref} was deleted in working tree", file=sys.stderr)
        sys.exit(1)
    hr = head_by_name[name]
    if (hr.metric, hr.op) != (br.metric, br.op):
        print(
            f"::error::rule {name} changed metric/op from {(br.metric, br.op)} to {(hr.metric, hr.op)}",
            file=sys.stderr,
        )
        sys.exit(1)
    if br.op in ("ge", "gt") and hr.threshold_raw < br.threshold_raw:
        print(
            f"::error::rule {name} lowered floor from {br.threshold_raw} to {hr.threshold_raw}",
            file=sys.stderr,
        )
        sys.exit(1)
    if br.op in ("le", "lt") and hr.threshold_raw > br.threshold_raw:
        print(
            f"::error::rule {name} raised ceiling from {br.threshold_raw} to {hr.threshold_raw}",
            file=sys.stderr,
        )
        sys.exit(1)
    if br.op in ("eq", "ne") and hr.threshold_raw != br.threshold_raw:
        print(
            f"::error::rule {name} changed target from {br.threshold_raw} to {hr.threshold_raw}",
            file=sys.stderr,
        )
        sys.exit(1)

base_scan = json.loads(Path(base_scan_path).read_text(encoding="utf-8"))
head_scan = json.loads(Path(head_scan_path).read_text(encoding="utf-8"))
old_scan = json.loads(Path(old_scan_path).read_text(encoding="utf-8"))
base_sum, head_sum = (json.loads(Path(p).read_text(encoding="utf-8"))["_aggregated_for_phase_a"] for p in (base_fix, head_fix))
DENSITY = {"evidence_chain_density": "sum_evidence_calls", "governance_kernel_coverage": "sum_protected_decls"}

try:
    release = parts.ReleaseRules(Path("."), Path(base_rules_path).parents[1])
except (OSError, ValueError, KeyError) as error:
    print(f"::error::the rules of this release: {error}", file=sys.stderr)
    sys.exit(1)

print(f"arch-mind baseline comparison against {base_ref} (pin={eng.__file__}):")
regressions, third = [], ""
for rule in head_rules:
    if rule.metric not in base_scan or rule.metric not in head_scan:
        print(f"::error::metric {rule.metric!r} missing from scan output", file=sys.stderr)
        sys.exit(1)
    bq = int(base_scan[rule.metric])
    hq = int(head_scan[rule.metric])
    b_raw = bq // eng.Q16_ONE
    h_raw = hq // eng.Q16_ONE
    thresh_q16 = rule.threshold_raw * eng.Q16_ONE
    base_abs_ok = eng._compare(bq, rule.op, thresh_q16)
    head_abs_ok = eng._compare(hq, rule.op, thresh_q16)

    if rule.op in ("ge", "gt"):
        dir_ok = hq >= bq
    elif rule.op in ("le", "lt"):
        dir_ok = hq <= bq
    elif rule.op == "eq":
        if bq == thresh_q16:
            dir_ok = hq == thresh_q16
        else:
            dir_ok = abs(hq - thresh_q16) <= abs(bq - thresh_q16)
    elif rule.op == "ne":
        dir_ok = head_abs_ok if base_abs_ok else True
    else:
        dir_ok = False

    note, said = "", []
    if rule.metric == "depth_q16":
        dir_ok, said = release.depth(int(head_sum["longest_path"]))
    elif rule.metric == "q16_determinism_purity":
        dir_ok, said = release.purity(h_raw, hq >= bq)
    print("".join(f"  release rule: {line}\n" for line in said), end="")
    if rule.metric in DENSITY and rule.op == "ge":
        oq, bn, hn = int(old_scan[rule.metric]), int(base_sum[DENSITY[rule.metric]]), int(head_sum[DENSITY[rule.metric]])
        dir_ok = (dir_ok or (oq >= bq and head_abs_ok)) and hn >= bn
        note = f" count {bn} -> {hn}, files of the base alone q16={oq}"
        if not dir_ok and head_abs_ok and rule.metric == "evidence_chain_density":
            dir_ok = parts.third_look(look_dir, look_name) and parts.third_look(Path(base_rules_path).parents[1], base_ref)
            note += (third := f" ({rule.name} by the third look alone)" if dir_ok else "")

    # Any rule that passed its absolute floor on base must still pass its
    # absolute floor on head AND not get worse than base. Rules whose absolute
    # floor main has not yet met must not get worse than base.
    rule_ok = dir_ok and (head_abs_ok or not base_abs_ok)
    verdict = "PASS" if rule_ok else "FAIL"
    print(
        f"  [{verdict}] {rule.name:<24} {rule.metric:<28} {rule.op} {rule.threshold_raw:>5} "
        f"base={b_raw:>5} (q16={bq}) -> head={h_raw:>5} (q16={hq}){note}"
    )
    if not rule_ok:
        regressions.append(rule.name)

if regressions:
    print(
        f"::error::arch-mind regression vs {base_ref} on {len(regressions)} rule(s): "
        + ", ".join(regressions),
        file=sys.stderr,
    )
    sys.exit(1)
print(f"OK: all {len(head_rules)} rules no worse than {base_ref}{third}.")
PY
cmp_rc=$?
[ "$cmp_rc" -eq 0 ] || exit "$cmp_rc"
echo "asserted=$n"
