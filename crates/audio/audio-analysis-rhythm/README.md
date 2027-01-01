# audio-analysis-rhythm

Onset, tempo, beat, downbeat, and rhythmic-section analysis for music and media audio pipelines.

## Feature flags

- No optional feature flags today.

## Whole-track music analysis

`track::analyze_rhythm_track` is the production path for music and DJ preparation. It keeps the older deterministic onset helpers available for compatibility, but replaces their simple interval estimator with a fuller pipeline:

1. Hann-window STFT analysis through `audio-analysis-core::spectral`.
2. Log-compressed, frequency-weighted spectral flux with local adaptive whitening.
3. Ranked tempo candidates from mixed-envelope autocorrelation and beat-path support, with independent low-band pulse-family evidence weighted by its periodicity. In both envelopes a candidate shares the autocorrelation of its doubles and halves, except of a relative that a more periodic pulse divides in three: that relative is a multiple of the other pulse, so a kick on every beat with a hat between the kicks is not read at two thirds of its tempo. Alternative candidates remain visible so half/double-tempo ambiguity is not hidden; lag bounds keep candidates inside the configured BPM range. Candidates are found at whole-frame lags. Each has a refined period, at most one frame from its lag and never outside the configured range: the period that maximizes the harmonic-sum periodogram of the whole envelope (spectral power at the beat rate and its next three harmonics). Ranking reads each candidate's autocorrelation at that period, from the Gaussian through the lag and its two neighbours, so a beat that is not a whole number of frames does not lose against its own multiples. Candidates closer together than the family tolerance are one tempo, represented by the strongest, and a weak preference for a beat near 120 BPM lowers every candidate by the same rule. The retained candidates report their refined periods: the BPM of a steady track is as exact as the length of the track allows, not one hop: a 512-sample hop alone is a step of about 1 BPM near 126 BPM. Beat tracking, the tempo map and local tempos still work in whole frames and stay anchored on the whole-frame lag.
4. A variable-tempo path with a soft global anchor prior, then dynamic-programming beat tracking using the retained pulse evidence.
5. Four-beat bar-phase inference from transient and low-frequency beat accents.

Stable tempo maps retain the selected global candidate as the song BPM. With at least eight finite positive local estimates and a 15% tempo spread after trimming the outer 10% at each end, the song BPM becomes the trimmed median. This is a summary per tracked beat, not per elapsed second; spread can reflect acceleration, abrupt changes, or tracking instability. Ranked candidates and local tempo points remain available, and confidence still describes the selected global candidate and beat path rather than a separately calibrated summary.

When that robust trajectory summary differs from the initial anchor by more than
2.5%, the local trajectory is inferred once more using the summary as its octave
anchor. This allows genuine drift while correcting edge windows that were folded
into an octave closer to the original global candidate. The retained low-band
curve adds global/local autocorrelation work without another FFT pass; drifting
tracks can require the one additional trajectory pass. These are correctness
choices, not measured speed improvements.

The downbeat result is intentionally a confidence-bearing 4/4 heuristic rather than a claim of meter recognition. Tracks with unusual meter, weak bar accents, changing tempo, or intentionally ambiguous half-time feel should use the returned candidates and confidence values rather than treating one number as ground truth.

```rust,ignore
use audio_analysis_rhythm::track::{analyze_rhythm_track, TrackRhythmConfig};

let analysis = analyze_rhythm_track(&samples, 48_000, TrackRhythmConfig::default())?;
println!("BPM: {:?}", analysis.bpm);
println!("beats: {}", analysis.beats.len());
println!("downbeats: {}", analysis.downbeats.len());
```

For a file-backed smoke path using the repository's normal FFmpeg decoder plus musical-key analysis:

```text
cargo run -p moenarch-audio-analysis-rhythm --example dj_analyze -- song.mp3
```

## Package surface

Primary music workflow: `audio.rhythm.analyze`.

Workflow operations:

- `audio.rhythm.analyze`: Estimates ranked BPM candidates, beats, and 4/4 downbeats from a spectral-flux novelty curve. The runtime result uses the versioned `audio-analysis-song/v1` contract, keeps every tracked beat, adds integer-millisecond and `HH:MM:SS.mmm` timestamps, derives conservative rhythmic structural sections from downbeat-aligned intensity changes, and annotates each beat with `barIndex`, `sectionIndex`, and `sectionLabel` so event consumers do not need to reconstruct those joins themselves.
- `audio.rhythm.onsets`: Computes the legacy deterministic onset envelope and onset list.
- `audio.rhythm.tempo`: Estimates BPM from detected onset intervals for compatibility and small deterministic inputs.
- `audio.rhythm.beatGrid`: Creates an exact beat grid from an already-known start time, BPM, and beat count.

Debug operations:

- `describe`: inspect package metadata and runtime support.

Runtime support: library, CLI, server, and WASM wrappers expose these operations. Preview-oriented operations keep the smaller sample limit. `audio.rhythm.analyze` accepts up to 15 minutes of PCM at the supplied sample rate so the browser whole-song workflow can explicitly opt into heavier local analysis without making the fast Audio Inspector pay that cost by default.

Structural `sections` are intentionally rhythmic change points named `section-1`, `section-2`, and so on. They are not claims that a segment is a verse, chorus, bridge, or another semantic song form; that would require a separate classifier and evaluation contract.

`barIndex` is a one-based ordinal over the tracked beat path. If the tracker begins before its first inferred downbeat, the initial partial bar is still `barIndex: 1`; each later inferred downbeat advances the ordinal. `sectionIndex` is one-based and corresponds directly to the entry in the top-level `sections` array.

Run the music workflow through the CLI with an in-memory preview:

```bash
cargo run -p moritzbrantner-audio-analysis-rhythm-cli -- run \
  --operation audio.rhythm.analyze \
  --json '{"sampleRate":48000,"samples":[1.0,0.0,0.0,1.0]}'
```

Successful responses use the shared package-surface shape with `operation`,
`title`, `message`, `summary`, and `result`. Default surface calls are
deterministic, local-first, and do not download models, write persistent files,
or execute external tools unless an operation explicitly documents native or
external-tool execution.

## Golden evaluation

`scripts/evaluate-dj-goldens.py` downloads checksum-pinned reusable music fixtures into `target/`, runs this crate's real file-analysis path, and compares tempo against librosa and, when available, Essentia. Half/double tempo is treated as an explicit equivalence class. Stored Essentia 2.1b6.dev1389 key outputs (Choice: G major; Brahms: G minor) remain explicit comparison evidence rather than being promoted to ground truth.

The evaluator is opt-in because the third-party Python packages and audio downloads are intentionally outside ordinary deterministic repository CI.

Consumer scenarios run offline through public rhythm, key, and playback APIs:

```text
cargo run --locked -p moenarch-audio-analysis-rhythm --example dj_consumer_acceptance
```

The JSON report includes case IDs and provenance from
`tests/fixtures/consumer-scenarios.v1.json`. These authored synthetic cases
exercise DJ Party's analyzed 1/2/4/8-beat loop inputs and Media Player's planned
two-track transition evidence. They are also tested by the ordinary workspace
gate. Media Player issue #8 remains a planned integration: these tests do not
claim downstream playback, queue, crossfade, or audible acceptance. Consumer
policy and calibrated confidence thresholds stay downstream.

## Consumer-reported failures

When a product gets a wrong or failed analysis on a real track, the case goes
into `tests/fixtures/consumer-failures.v1.json`. DJ Party produces cases with
`cargo run --example capture_analysis_case -- <file> --id … --scenario … --expected-bpm …`,
which runs its exact deck analysis path and records expected vs observed values
plus consumer and audio-analysis revisions.

- Free-licensed (CC0, CC-BY, CC-BY-SA, CC-PDM) audio is committed as a short
  mono 16-bit excerpt under `tests/fixtures/consumer-audio/`, checksum-pinned,
  with license and attribution in the case.
- Other audio is recorded as `"kind": "private"`: features, expected vs
  observed values and provenance only, with no audio committed. Reduce it to a
  free or authored excerpt to make it runnable.
- `cargo test -p moenarch-audio-analysis-rhythm --test consumer_failures` runs
  every excerpt case. `open` cases must still fail. Once a fix makes one pass,
  the test fails until its status is flipped to `fixed`, and from then on it
  gates as a regression.

## Related crates

- `audio-analysis-core`
- `audio-analysis-fourier`
- `audio-analysis-pitch`

## Whole-track processing costs

The [core STFT scan](../audio-analysis-core/README.md#spectral-work-and-storage)
feeds band energy, chroma and flux in frame order. Flux retains one previous
log magnitude per bin. The separate complex-difference pass uses its own
phase history and hop schedule. Both still read a finite decoded recording.
For F analysis frames, the rhythm pipeline stores O(F) novelty values and
descriptors in addition to the PCM and transform workspace.

Tempo scoring compares each of L admissible lags against up to F frames.
It sorts P local peaks before rescoring selected paths. The global search
requests at most 24 raw candidates. Refining a retained candidate
reads the F novelty values once, then searches O(F / lag²) periods over F / lag
per-period sums for each of four harmonics. Local trajectory transitions can compare
every candidate in adjacent blocks, quadratic in candidates per block.
Section means use two binary searches on ordered frame timestamps and visit
only the K descriptors in the half-open interval, O(log F + K). Labeling S
sections can still make O(S²) prototype comparisons if each is distinct.

Run `python3 scripts/dj-oracle.py gate` to check the 18 pinned tracks against
the existing beat, tempo, key and section references. Keep the known gaps
independent of work counts. For a paired peak-RSS comparison, run the following
on each release binary with the same downloaded input and compare its JSON.

```sh
/usr/bin/time -f 'peak KiB %M' target/release/examples/dj_analyze \
  target/dj-goldens/MJ-PIA*.ogg > /tmp/track.json
```
