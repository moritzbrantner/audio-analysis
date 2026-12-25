# Checks

A script in this list is no evidence that it passed. Report what you ran.

## Before you start

`scripts/check-agent-readiness.sh` verifies the environment fingerprint, the locked Cargo metadata and the free disk space before work begins. `--with-source` also verifies the exact foundation source graph.

It asks for 8 GiB of free space on the target filesystem. Raise `AGENT_MIN_FREE_GIB` for larger builds. Lower it only for an intentionally small environment, never to hide a full disk.

## Tiers

| Script | Content | When |
| --- | --- | --- |
| `scripts/check-fast.sh` | Lockfile, workspace Clippy, workspace tests | The local loop |
| `scripts/check-handoff.sh` | Diff hygiene, readiness for the active profile, then `check-fast.sh` | Once before review |
| `scripts/check-adapters.sh` | Workspace tests plus the optional CPU feature sets | After changes to adapter shells or to model code behind a feature |
| `scripts/check-optional-features.sh` | Non-CUDA feature combinations shared by adapter checks and preflight | After workspace tests |
| `scripts/check-preflight.sh` | `check-fast.sh`, optional feature checks, documentation and packaging | Hosted CI |
| `scripts/check-cuda.sh` | Transcription and TTS with CUDA | On a machine with a CUDA device and `nvcc` |

The workspace tests use default features and leave out most model code, so a change to model loading or execution needs `check-adapters.sh` or its line for the affected crate.

CPU CI does not enable `--all-features`, because that includes `cuda`. It claims no CUDA evidence, and a missing `nvcc` is no application failure.

The browser pages have their own checks; see [site/README.md](../site/README.md#verification).

## Releases

A release issue also needs a clean checkout, `cargo package` for each public crate, and the native-whisperx consumer matrix with a temporary patch. Registry-only consumer verification is release evidence. Source-mode evidence is useful without it.
