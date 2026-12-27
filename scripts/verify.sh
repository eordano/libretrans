#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
echo "=== Host ==="
hostname
rustc --version
cargo --version

echo "=== Test: default features ==="
RUSTFLAGS="-D warnings" cargo test --offline

echo "=== Test: workspace --all-features ==="
RUSTFLAGS="-D warnings" cargo test --workspace --all-features --offline

for f in alt-sherpa-qnn alt-hymt-llamacpp alt-litert-gemma alt-hibiki-s2s alt-sme2-executorch; do
  echo "=== Test: feature $f ==="
  RUSTFLAGS="-D warnings" cargo test --features "$f" --offline
done

echo "=== CLI: default build ==="
cargo run -q --offline -- --list-stacks

echo "=== CLI: all-alternatives build ==="
cargo run -q --features all-alternatives --offline -- --list-stacks

echo "=== CLI: simulate default ==="
cargo run -q --offline -- --simulate-turn --src en --tgt es

echo "=== CLI: simulate alt-sherpa-qnn (opted in) ==="
LIBRETRANS_ENABLE_ALT_SHERPA_QNN=1 cargo run -q --features alt-sherpa-qnn --offline -- \
  --stack alt-sherpa-qnn --simulate-turn --src en --tgt es

echo "=== Comment audit ==="
if grep -rnE '//|/\*' src crates/*/src tests; then
  echo "ERROR: comments found in Rust sources"
  exit 1
else
  echo "0 comments found"
fi
