#!/usr/bin/env bash
set -euo pipefail

cargo test --locked --workspace
bash scripts/check-optional-features.sh
