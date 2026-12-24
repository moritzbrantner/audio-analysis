# Agent instructions

This repository owns the audio analysis and generation capabilities. `README.md` lists the package surfaces, and `CONTEXT.md` states the boundary to foundation, NLP and visual analysis that `.harness/invariants.md` cites.

## Start

- Fresh machine or changed toolchain: `bash scripts/codex-environment.sh setup`; an existing environment whose dependencies changed: the same script with `maintenance`.
- Before implementation: `bash scripts/check-agent-readiness.sh`, with `--with-source` when the task needs the exact foundation source. [docs/checks.md](docs/checks.md#before-you-start) says what it verifies; never lower its free-space floor to hide a full disk.
- Follow the shared rules that `conventions.json` selects (`coding-tooling conventions resolve` lists them). Keep no copy here.

## What to work on

- [docs/decisions/atlas.md](docs/decisions/atlas.md) decides approved behavior and acceptance for the chosen issue, not the order of work. Under Decision 1.9.2 a defined issue is actionable once its own dependencies and required human inputs are satisfied, whatever its feature family; older speech-first and deferral wording is no schedule.
- Ask the owner only when a missing consequential decision blocks that issue. Do not start another prioritization interview.
- The Atlas is append-only and keeps its IDs. Existing ADRs keep their architecture authority.
- Extraction and release authority: [ADR 0012](docs/adr/0012-capability-repository-split.md) and [docs/PROVENANCE.md](docs/PROVENANCE.md).

## Code and packages

- Reusable Rust code lives under `crates/`, package surfaces under `packages/`. Inside a capability crate, `lib.rs` declares modules and re-exports the public API.
- The capability library crates are the default workspace members. The per-capability CLI, server, WASM and app packages are [compatibility shells](README.md#development-surface): touch one only when its public operation or transport contract changes, and add no new one. A new transport is one repository-level adapter that reuses the library's operation contracts.
- [No new independently versioned crate](docs/SOURCE_DEVELOPMENT.md#package-count) without a second independent consumer, a hard dependency boundary or another concrete reason. Repeated co-change is evidence for consolidation, not for another abstraction layer.
- Committed manifests contain no sibling path, moving Git dependency, visual-analysis dependency or NLP implementation dependency.
- Timed-text interchange belongs to `moenarch-media-core`. Transcript parsing, formatting and NLP enrichment stay optional and downstream.
- The apps share `@moritzbrantner/analysis-workbench` from `platform-packages`, pinned once in the `catalog` of the root `package.json`. Change the workbench there, not here.
- Configuration values are listed in [docs/CONFIGURATION.md](docs/CONFIGURATION.md). A new one needs an entry there.

## Source development and releases

- Work source-first. `bash scripts/source-deps activate` when you need unreleased `moenarch-foundation` changes, and `deactivate` before staging, committing or registry-only release checks. [docs/SOURCE_DEVELOPMENT.md](docs/SOURCE_DEVELOPMENT.md#foundation-source-mode) explains the locks.
- Never commit `.cargo/config.toml` or `.cargo/registry-Cargo.lock`. A changed `.coding-tooling.source-lock.sha256` is a deliberate dependency change.
- Source mode uses local sibling checkouts at the pinned revision. No private tokens or authenticated Git fallback in hosted CI.
- Publishing, version bumps, tags, release trains and source removal each need explicit authorization, never just to unblock a consumer or dependency.
- A consumer task that grows beyond the consumer and two upstream repositories is an [architecture boundary problem](docs/SOURCE_DEVELOPMENT.md#consumer-driven-work), unless a broader migration was assigned.

## Checks

[docs/checks.md](docs/checks.md) describes each tier.

- While developing: `bash scripts/check-fast.sh`.
- Once before review: `bash scripts/check-handoff.sh`.
- After changing an adapter shell or model code behind a feature: `bash scripts/check-adapters.sh`.
- `bash scripts/check-preflight.sh` belongs to hosted CI. Do not replay it after every edit.
- CUDA only through `bash scripts/check-cuda.sh` on a CUDA machine. A missing `nvcc` is no application failure; keep CPU and CUDA evidence apart.
