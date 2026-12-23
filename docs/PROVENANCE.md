# Clean-copy provenance

This repository was created by clean-copy extraction. Git history was not
rewritten or filtered.

- Source repository: `moritzbrantner/rust-packages`
- Reviewed Phase-A ownership baseline: `d032ad2890c1df3c6a5b9eff024562f00d017fce`
- Exact extraction commit: `b8b29cf8db0b86ed1b133a18155adf24992f9483`
- Extraction issue: `moritzbrantner/rust-packages#115`
- Parent PRD: `moritzbrantner/rust-packages#106`
- Destination: `moritzbrantner/audio-analysis`
- Reviewed 79-record digest: `b3e231c734b8615c524b012971458ea1370997c20bc2c57ced41934e6af317fc`
- License: MIT OR Apache-2.0; `LICENSE-MIT` and `LICENSE-APACHE` were copied

The 53 Cargo directories and 26 Bun package directories named in the reviewed
ownership inventory were copied from the exact commit. `audio-contracts` was
not copied because it is foundation-owned. The destination package selection
is also frozen in `docs/ownership/audio-package-ownership.json`, which records
the source ownership manifest and extraction commit.

Adapted trees are recorded by `docs/repository-split/copy-adaptations.json`.
All other inventory trees must remain byte-identical to the source. Root
manifests, locks, documentation, CI, Harness metadata and validators are
destination-authored support. Copied code keeps its
focused source layout under `crates/audio/`, `crates/bindings/`, and `packages/`.
Generated `dist/` and WASM `pkg/` artifacts are ignored.

The source `Cargo.lock` was deliberately not retained because it identifies
`moenarch-audio-contracts` as a monolith-local path package. The destination
`Cargo.lock` is generated from the now-released exact registry contracts.

## App UI

The 13 app packages use `@moritzbrantner/analysis-workbench`, the operation
workbench that `platform-packages` owns for all analysis repositories. It is
pinned to one distribution commit in the `catalog` of the root `package.json`.
The copy this repository received in the extraction was removed.

No package publication, tag, release, consumer migration, source deletion, or
source relocation is authorized by this extraction.
