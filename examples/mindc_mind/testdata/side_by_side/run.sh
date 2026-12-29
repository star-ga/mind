#!/bin/bash
# run.sh FOLDER: the parts nb_opt_side*.mind with the parser and say_driver.mind, compiled by
# the frozen native compiler, answer decisions.mind; compared with DECISIONS.tsv. Exit 0 = equal.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); O=${1:?folder}; mkdir -p "$O"
python3 "$D/compose.py" "$D/say_driver.mind" "$O/say"
"$O/say" < "$D/decisions.mind" > "$O/said.txt"
n=$(grep -vc '^#' "$D/DECISIONS.tsv")
diff <(grep -v '^#' "$D/DECISIONS.tsv" | awk -F'\t' '{print $1" "$2" "$3}') "$O/said.txt"
echo "side by side: $n of $n decisions"
