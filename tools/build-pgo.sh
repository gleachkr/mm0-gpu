#!/bin/sh
# Build mm0-gpu with profile-guided optimisation, into
# target/pgo/release/mm0-gpu. The profile comes from checking TRAIN.mmb in
# each mode (a translation of set.mm is a good training file); a GPU mode
# that does not run on this machine is left out of it.
#
# Needs an llvm-profdata of the same LLVM major version as rustc's. It is
# looked for in $LLVM_PROFDATA, in the rustup component `llvm-tools`, then on
# PATH (the flake's development shell has one).
#
# usage: tools/build-pgo.sh TRAIN.mmb [TRAIN.mm0]
set -eu
[ $# -ge 1 ] || { echo "usage: tools/build-pgo.sh TRAIN.mmb [TRAIN.mm0]" >&2; exit 1; }
mmb=$(realpath "$1")
spec=
[ $# -ge 2 ] && spec=$(realpath "$2")
cd "$(dirname "$0")/.."

host=$(rustc -vV | sed -n 's/^host: //p')
major=$(rustc -vV | sed -n 's/^LLVM version: \([0-9]*\).*/\1/p')
pd=${LLVM_PROFDATA:-$(rustc --print sysroot)/lib/rustlib/$host/bin/llvm-profdata}
if [ ! -x "$pd" ]; then
  pd=$(command -v llvm-profdata || true)
  have=
  [ -n "$pd" ] && have=$("$pd" --version | sed -n 's/.*LLVM version \([0-9]*\).*/\1/p')
  if [ "$have" != "$major" ]; then
    echo "no llvm-profdata for LLVM $major (rustc's version)${have:+; the one on PATH is LLVM $have}." >&2
    echo "Try 'rustup component add llvm-tools', or set LLVM_PROFDATA." >&2
    exit 1
  fi
fi

gen=$PWD/target/pgo-gen
prof=$gen/profile
rm -rf "$prof"
mkdir -p "$prof"
RUSTFLAGS="${RUSTFLAGS:-} -Cprofile-generate=$prof" \
  cargo build --release --target-dir "$gen" --bin mm0-gpu

run() {
  if [ -n "$spec" ]; then
    "$gen/release/mm0-gpu" "$@" "$mmb" < "$spec"
  else
    "$gen/release/mm0-gpu" --no-spec "$@" "$mmb"
  fi
}
echo "training on $mmb" >&2
run > /dev/null 2>&1 || { echo "the instrumented build rejects $mmb:" >&2; run; exit 1; }
run -j 1 > /dev/null 2>&1
for mode in --hybrid --gpu; do
  run $mode > /dev/null 2>&1 || echo "($mode did not run here: left out of the profile)" >&2
done

"$pd" merge -o "$gen/mm0-gpu.profdata" "$prof"
RUSTFLAGS="${RUSTFLAGS:-} -Cprofile-use=$gen/mm0-gpu.profdata" \
  cargo build --release --target-dir "$PWD/target/pgo" --bin mm0-gpu
echo "built target/pgo/release/mm0-gpu"
