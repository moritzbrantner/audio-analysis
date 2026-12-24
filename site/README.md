# Audio Inspector site

The static GitHub Pages site composes existing `audio-analysis` package surfaces instead of creating a new capability owner.

## User flow

The public experience is deliberately task-first:

1. choose or drop an audio file, or start from a deterministic guided example;
2. read the file summary and key findings first;
3. listen and inspect the waveform;
4. drill into levels, spectrum, pitch/key, and rhythm;
5. open **Technical details** only when coverage, runtime, provenance, glossary, or raw JSON is needed.

The input controls lock while an analysis is active and analysis generations invalidate stale async completions. This prevents an older decode or WASM run from replacing the report for a newer user action.

The waveform is an interactive seek surface: pointer/click seeks playback, Left/Right move one second, Shift+Left/Right move five seconds, and Home/End jump to the start/end. A textual readout exposes time and sample amplitude.

The detailed waveform zooms from the whole file down to beat scale (1.5 s): the mouse wheel, a trackpad pinch (Ctrl+wheel) and a two-finger touch pinch zoom around the pointer or fingers, dragging pans without seeking (a click without movement still seeks), and the Zoom in/Zoom out buttons and the +/− keys zoom around the playhead so it keeps its screen position. While playing, a playhead that leaves the zoomed window pages the view. A persistent whole-file overview above the waveform marks the visible window with a labelled indicator and recentres the view when pressed or dragged. `waveform-viewport.js` owns the time↔pixel, zoom and pan math with its bounds; the canvas, playhead, hover readout, click-to-seek, beat and downbeat markers, section rail, boundary markers and the context HUD all map time through the same viewport, and the slider's `aria-valuenow` keeps absolute time. Drawing reads a min/max peak pyramid (`waveform-peaks.js`), built once per file in `waveform-peaks-worker.js` and shared by the overview and the detailed view, so the cost of a frame depends on the canvas width rather than the track's sample count; until the pyramid arrives the waveform is drawn from a bounded sparse scan. The spectral timeline supports pointer inspection plus Left/Right/Home/End keyboard navigation and exposes the selected frame through a textual readout.

Both canvases retain textual equivalents so their useful information is not available only visually. Motion-sensitive users are respected through `prefers-reduced-motion`.

## Browser analysis

The public site decodes audio with the browser and runs the existing core, Fourier, pitch, and rhythm Rust packages through their WASM adapters. Whole-file signal statistics are computed directly over decoded PCM, while package-surface analyses use explicitly reported bounded windows to respect their existing request limits.

The main waveform's musical timeline covers the whole decoded file. After the fast window report renders, a module worker (`whole-track-worker.js`) runs the same Rust whole-song entry points as `song-analysis.html` on the complete file: `analyzeTrack` (`audio-analysis-song/v1` sections, beats, and tempo map) and `analyzeTrackKey` (`audio-analysis-key-track` segments). The report stores both under `wholeTrack`, and the JSON export keeps them. The structure rail draws one region per Rust section with its Rust identity; repeated identities share a color. A region shows its local tempo (median of the Rust tempo map inside it) or key (the Rust key segment covering most of it) only when that value differs from a neighbouring region: by at least 4% for tempo, or a different key. The browser adds no segmentation or semantic labels of its own. The bounded center window remains the source for spectrum, pitch, and the window key and tempo summaries. The rhythm window is used for the overlay only if the whole-track analysis fails or the file is longer than 15 minutes, and it is then labelled as a window.

The two built-in examples are synthesized deterministically in the browser: a 440 Hz reference tone and a 120 BPM click track. Their cards explain what the user should expect to discover. Tempo output explicitly surfaces plausible half-time/double-time candidates instead of implying that one selected BPM is uniquely correct.

## Scripts

`app.js` wires the inputs, runs one analysis after another and builds the report. The rest has one file per job:

- `waveform-view.js`: the zoomable waveform, its overview, seeking and playback
- `spectral-timeline.js`: the spectral chart
- `report-view.js`: the report panels
- `inspector-state.js`: the state and page elements these share
- `signal-statistics.js`, `findings.js`, `example-audio.js`: whole-file statistics and analysis windows, key findings, built-in examples
- `format.js`, `page-support.js`: helpers shared with the song page (`song-analysis.js`), which also prepares its samples and loads its analyzers through `whole-track-analysis.js`

## Backend boundary

On GitHub Pages, backend access is disabled even when a `backend` query parameter is supplied. On localhost, the inspector probes `http://127.0.0.1:3000` by default; another base URL can be selected with `?backend=<base-url>`.

The current site only discovers and reports the local transcription capability. It does not upload the selected audio or trigger heavy model execution automatically. A later enrichment slice can add explicit user-triggered backend operations without changing the browser-local default.

## Build

Run:

```text
bash scripts/build-pages.sh
```

The script validates the site, builds the four WASM adapters, and assembles `_site/` with relative asset paths suitable for the repository Pages URL.

## Verification

Run the fast deterministic browser-contract tests without compiling WASM:

```text
bun run test:pages
```

These tests cover signal math, privacy/runtime boundaries, deterministic examples, task-state locking, stale-generation handling, tempo-family interpretation, and interaction helper behavior.

Run the Pages artifact gate, including the WASM build and deployable-artifact checks:

```text
bun run check:pages
```

Run the real-browser integration smoke test after `_site/` exists:

```text
bun run test:pages:e2e
```

The E2E runner serves the built artifact locally, installs the pinned Playwright 1.62.1 toolchain in an isolated temporary directory, and launches headless Chromium. It verifies the task-first entry point and report hierarchy, then runs the generated 440 Hz example through WebAudio decoding and real core/Fourier/pitch WASM execution. It checks rendered findings, pointer and keyboard waveform seeking, spectral-frame inspection, progressive technical disclosure, and JSON export. It then runs the generated 120 BPM click track through the real rhythm WASM path and verifies the resulting tempo family and beat report.

`test:pages:e2e` is also exposed as the repository `test:e2e:smoke` capability. It stays separate from the cheaper `check:pages` gate so local and agent validation can progress from deterministic unit/contract checks to the heavier browser integration tier.

The GitHub Pages workflow runs both gates before it uploads or deploys `_site/`.
