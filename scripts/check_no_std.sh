#!/usr/bin/env bash
# Check that the solver builds without `std`, for the host and for bare metal.
# Usage: ./scripts/check_no_std.sh [target...]
#
# A host build alone is not enough: there, a dependency that needs `std` still
# compiles. The default targets have no `std` at all. Install them with
#   rustup target add thumbv7em-none-eabihf riscv32imac-unknown-none-elf
set -euo pipefail

cd "$(dirname "$0")/.."

if [ "$#" -eq 0 ]; then
    set -- thumbv7em-none-eabihf riscv32imac-unknown-none-elf
fi

for crate in oxiz-sat oxiz-theories oxiz-solver oxiz; do
    echo "== $crate (host)"
    cargo clippy -p "$crate" --no-default-features -- -D warnings
    for target in "$@"; do
        echo "== $crate ($target)"
        cargo clippy -p "$crate" --no-default-features --target "$target" -- -D warnings
    done
done
echo "no_std: all builds passed"
