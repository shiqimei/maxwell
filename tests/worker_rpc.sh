#!/usr/bin/env bash
# Exercise masked prefill and decode, then train and serve another request
# through the same native worker. Each OUT line corresponds to one request.
set -euo pipefail
worker=$1
model=$2
prompts=$3
short=$(sed -n 's/^count //p' "$prompts")
long=$(sed -n 's/^json //p' "$prompts")
test -n "$short" && test -n "$long"
n=$(awk '{print NF}' <<< "$short")
"$worker" "$model" <<EOF | awk '
  /^READY$/ { ready++; next }
  /^OUT / {
    batch++
    if ($2 != (batch == 1 ? 3 : 1)) exit 1
    rows = $2
    for (i = 1; i <= rows; ++i) {
      if ((getline) <= 0 || NF < 1 || NF > 4) exit 1
      for (j = 1; j <= NF; ++j)
        if ($j !~ /^[0-9]+$/ || $j >= 130560) exit 1
      if (batch == 1 && i == 1) first = $0
      if (batch == 1 && i == 3 && $0 != first) exit 1
      if (batch == 2 && $0 != first) exit 1
      print "batch",batch,"slot",i,$0
    }
    next
  }
  /^OK / {
    if (NF != 2 || $2 !~ /^-?[0-9]+[.][0-9]+$/) exit 1
    losses++
    print
    next
  }
  /^OK$/ { merged++ }
  END { if (ready != 1 || batch != 3 || losses != 2 || merged != 1) exit 1 }
'
GEN 3 4 0 0 0
$short
$long
$short
GEN 1 4 0
$short
ORPO 0.000015 0.15 $n $n
$short 42 43 44 45
$short 88 89 90 91 92
RLOO 0.000015 1.0 $n
$short 42 43 44 45
MERGE
GEN 1 4 0
$short
QUIT
EOF
echo "Padded generation, ORPO, RLOO, merge and single-request generation PASS"
