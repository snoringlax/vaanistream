# Free and paid parts of VaaniStream

VaaniStream is split into a free core and paid modules.

## Free

The free core is licensed under the Apache License 2.0. You can use it, change it, and ship it, including in a commercial product, if you follow that license.

The free core includes:

- The voice engine, pipeline, and software interfaces
- The 91-kilobyte neural voice activity detector and its weights
- Turn detection for Hindi and English
- The public benchmark suite and published results, including the Silero and LiveKit comparisons
- Replay mode and the test suite

## Paid

These parts need a paid commercial license from the owner:

- Turn detection for Bengali, Tamil, Telugu, Kannada, Malayalam, Marathi, Gujarati, Punjabi, and Odia
- Coming later, and not in this repository yet:
  - An audio-first turn detector that listens to pitch and rhythm
  - A version tuned for low-quality telephone audio
  - Builds for small embedded chips
  - Custom tuning on a company's own call recordings

If the free build is asked to run one of those nine languages, it stops and returns a message that a commercial license is required. It does not silently fall back to a weaker detector.

## How the paid module loads

The free core looks for an optional package named `vaanistream_pro`. If that package is installed and licensed, the core loads it and turns on the paid languages. If the package is missing, Hindi and English keep working.

Set `VAANISTREAM_DISABLE_PRO=1` to keep the free Hindi and English build even when the paid package is present.

## How to get a commercial license

[OWNER: replace this line with the commercial licensing contact]

Until that contact line is filled in, use the GitHub account `snoringlax` as the owner identity for licensing questions.

The legal terms for paid modules are in `LICENSE-COMMERCIAL.md`.
