# Audio source development

The audio capability repository is developed as source first and released separately.

## Consumer-driven work

Consumer-driven work should begin from a concrete Native WhisperX or application requirement. Change the smallest existing audio package surface that owns the behavior, then let the consumer pin the exact resulting source revision through its source-development declaration. Do not publish intermediate crate versions solely so the consumer can compile.

Native WhisperX and other consumers may validate an exact source revision this way before a registry release exists. If a consumer task expands beyond the consumer plus two upstream repositories, treat that as an architecture boundary problem unless a broader migration was assigned.

## Foundation source mode

Ordinary work resolves the foundation crates from the registry. For unreleased foundation changes, `bash scripts/source-deps activate` switches to local source:

- The committed `.coding-tooling.source-deps.json` pins one reviewed foundation revision. Every declared sibling checkout must exist at exactly that revision.
- Activation saves the registry `Cargo.lock`, resolves the source graph once and compares it with `.coding-tooling.source-lock.sha256`. Later Cargo checks in source mode use the lock as it is.
- `bash scripts/source-deps deactivate` restores the registry lock. Run it before staging or committing, and before registry-only release verification.
- `.cargo/config.toml` and `.cargo/registry-Cargo.lock` are generated and never committed.

The fingerprint covers only the source overrides: the declaration, and the path, version and dependency names that the activated lock resolves for each declared crate. Registry updates of `Cargo.lock` leave it unchanged. When it does change, through a new foundation revision or changed declared crates, that is a deliberate dependency change. On a mismatch, activation prints the actual value to commit.

Source mode belongs to the local workspace. Do not add private tokens or authenticated Git fallbacks so that hosted CI can reproduce it.

## Versions and releases

Package versions remain stable during normal source changes when compatibility permits. A later release task determines the minimal publication closure, performs version bumps, validates packages, publishes in dependency order, and proves registry-only consumer resolution.

This separation means an unreleased source graph may be valid development evidence. It does not weaken release requirements: registry publication and clean registry-only consumer checks still occur before distribution.

## Package count

The current package count is not a target. Avoid adding independently versioned crates unless independent consumers or hard dependency boundaries justify them. Repeated co-change across packages is evidence for later consolidation rather than a reason to add more release surfaces.
