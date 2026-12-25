#!/usr/bin/env bash
set -euo pipefail

scripts/check-fast.sh
# check-fast already ran the default workspace tests.
bash scripts/check-optional-features.sh
cargo doc --locked --workspace --no-deps
cargo package --workspace --locked --no-verify
