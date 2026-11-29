#!/bin/sh
# Build mm0-c with the capacity limits raised, as Lean0's flake does, into
# target/mm0-c. The mm0 checkout is only read: the sources are copied first.
# usage: tools/build-mm0c.sh [PATH_TO_MM0_REPO]
set -e
src=${1:-$HOME/Projects/mm0}/mm0-c
out=$(cd "$(dirname "$0")/.." && pwd)/target
mkdir -p "$out/mm0-c-src"
cp "$src"/*.c "$out/mm0-c-src/"
cd "$out/mm0-c-src"
sed -i -e 's/^#define THM_TRIE_SIZE (1 << 20)$/#define THM_TRIE_SIZE (1 << 22)/' \
       -e 's/^#define TERM_TRIE_SIZE (1 << 16)$/#define TERM_TRIE_SIZE (1 << 22)/' \
       -e 's/^#define STORE_SIZE (1 << 26)$/#define STORE_SIZE (1 << 29)/' \
       -e 's/^#define INPUT_SIZE (1 << 29)$/#define INPUT_SIZE ((size_t)1 << 31)/' \
       -e 's/^#define UNIFY_STACK_SIZE 256$/#define UNIFY_STACK_SIZE 65536/' \
  verifier_types.c
for d in 'THM_TRIE_SIZE (1 << 22)' 'TERM_TRIE_SIZE (1 << 22)' 'STORE_SIZE (1 << 29)' \
         'INPUT_SIZE ((size_t)1 << 31)' 'UNIFY_STACK_SIZE 65536'; do
  grep -qF "#define $d" verifier_types.c || { echo "limit not patched: $d" >&2; exit 1; }
done
gcc main.c -mcmodel=medium -O2 -o "$out/mm0-c"
echo "built $out/mm0-c"
