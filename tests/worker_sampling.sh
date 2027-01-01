#!/usr/bin/env bash
# Compare greedy slots against a mixed-temperature batch. The next request
# must also get the same draws from the worker's seeded MLX random stream.
set -euo pipefail
worker=$1
model=$2
prompts=$3
short=$(sed -n 's/^count //p' "$prompts")
long=$(sed -n 's/^json //p' "$prompts")
test -n "$short" && test -n "$long"

sample_requests() {
  "$worker" "$model" <<EOF | awk '
    /^OUT / {
      ++batch
      rows = $2
      if (rows != (batch == 1 ? 3 : 2)) exit 1
      for (i = 1; i <= rows; ++i) {
        if ((getline) <= 0) exit 1
        if (batch == 1 && i == 2) continue
        if (batch == 1 && NF != 4) exit 1
        if (batch == 2) sampled += NF
        print batch, i, $0
      }
    }
    END { if (batch != 2 || !sampled) exit 1 }
  '
GEN 3 4 0 $1 0
$short
$long
$long
GEN 2 8 0.8 1.2
$short
$long
QUIT
EOF
}

greedy=$(sample_requests 0)
mixed=$(sample_requests 0.7)
if [[ "$greedy" != "$mixed" ]]; then
  printf 'Greedy or subsequent random predictions diverged\n%s\n%s\n' "$greedy" "$mixed" >&2
  exit 1
fi
echo "Greedy slots and subsequent sampled predictions PASS"
