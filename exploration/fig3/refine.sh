#!/usr/bin/env bash
# Keep the initial experiment immutable. Sample difficult routes six times as often.
set -euo pipefail
: "${P:?Path to first experiment}"
cd "$(dirname "$0")"
base="$(cd "$P" && pwd)"
export P="$base/stairs"
mkdir -p "$P/data" "$P/logs"
ln -sf "$base/sim.so" "$P/sim.so"
for i in {0..9}; do
  for suffix in bin xml; do
    ln -sf "$base/data/$i.$suffix" "$P/data/$i.$suffix"
  done
  ln -sfn "$base/data/h$i" "$P/data/h$i"
  awk -v id="$i" '{ n=(id<8 && $5==2 ? 6 : 1); for(j=0;j<n;j++) print }' \
    "$base/data/$i.txt" > "$P/data/$i.txt"
done
"${PT:-python}" -u train.py --refine "$base/checkpoints/best.pt" --validation-only \
  --n 192 --threads 20 --iters 720 --eval-every 60 --seed 7194 "$@"
