#!/bin/bash
# run.sh FOLDER [decisions]: the parts nb_opt_side*.mind, compiled by the frozen native compiler.
# 1. The decisions of decisions.mind are those of DECISIONS.tsv.
# 2. The second reading takes the new loops of each pair that fires.
# 3. A compiler with the rule and the frozen one give programs with the same output, error text and
#    exit status (values.mind, stop_in_head.mind). `decisions` = without step 3. Exit 0 = all equal.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); O=${1:?folder}; mkdir -p "$O"
python3 "$D/compose.py" "$D/say_driver.mind" "$O/say"
"$O/say" < "$D/decisions.mind" > "$O/said.txt"
n=$(grep -vc '^#' "$D/DECISIONS.tsv")
diff <(grep -v '^#' "$D/DECISIONS.tsv" | awk -F'\t' '{print $1" "$2" "$3}') "$O/said.txt"
echo "side by side: $n of $n decisions"
python3 "$D/compose.py" "$D/check_driver.mind" "$O/check"
f=0; : > "$O/read.txt"
for p in decisions values; do
  "$O/check" < "$D/$p.mind" >> "$O/read.txt"
  f=$((f + $("$O/say" < "$D/$p.mind" | awk '/ fires$/ {print $1}' | sort -u | wc -l)))
done
[ "$(grep -c ' right$' "$O/read.txt")" = "$f" ] && ! grep ' wrong$' "$O/read.txt" || { echo "RED: the second reading does not take each of the $f functions"; exit 1; }
echo "side by side: the second reading takes $f of $f functions with new loops"
[ "${2:-}" = decisions ] && exit 0
python3 "$D/compose.py" --compiler "$O/with_rule"
for p in values stop_in_head; do
  for c in "$O/with_rule" "$D/../selfhost_loop/stage1.elf"; do
    k=$(basename "$c" .elf); python3 "$D/compose.py" --run "$c" "$D/$p.mind" "$O/$p.$k"
    r=0; timeout 60 "$O/$p.$k" > "$O/$p.$k.out" 2>&1 || r=$?; echo "exit $r" >> "$O/$p.$k.out"
  done
  cmp -s "$O/$p.with_rule" "$O/$p.stage1" && { echo "RED: $p: the rule changed nothing"; exit 1; }
  diff "$O/$p.stage1.out" "$O/$p.with_rule.out"
  echo "side by side: $p: $(wc -l < "$O/$p.stage1.out") lines equal"
done
