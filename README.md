# VaaniStream

VaaniStream is a low-latency voice-to-voice runtime and live latency benchmark for Hinglish and Indian-language voice agents. The target is under 400 ms p50 time-to-first-audio (TTFA). A naive sequential pipeline typically lands around 1.6–2.0 s.

![VaaniStream blueprint sketch](docs/blueprint-sketch.png)

## Core pipeline

1. Local VAD on the mic stream (`vaanistream/vad.py`)
2. `saaras:v4` speech-to-text
3. 44 ms `sarvam-prism` end-of-turn gate (`vaanistream/prism_eot.py`)
4. `sarvam-105b-conversations` for the reply
5. `bulbul:v4-flash` clause-chunked TTS, with barge-in cancellation (`vaanistream/pipeline.py`)

Naive mode waits for 600 ms of silence, then runs STT, a full LLM completion, and full TTS in order. VaaniStream mode treats a 180 ms pause as a cue to ask Prism whether the turn is done, streams LLM tokens, splits the reply on clause boundaries (`,`, `.`, `?`, `!`, `।`, `—`), and starts TTS on the first chunk.

Day 1 measured the naive REST path in `baseline_benchmark.py`. Day 2 adds the streaming engine, the comparison bench, and a local UI.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export SARVAM_API_KEY="your-key"
# or put SARVAM_API_KEY=... in a .env file
```

Day-1 baseline:

```bash
python baseline_benchmark.py
python baseline_benchmark.py --dry-run
```

Day-2 comparison bench (naive vs VaaniStream):

```bash
python benchmark_compare.py --dry-run
python benchmark_compare.py
```

`--dry-run` runs the real VAD, Prism heuristic, clause chunker, and telemetry on synthetic 16 kHz frames. No API key required. Live mode needs `SARVAM_API_KEY`. Both write `results/compare.json` and print p50 / p95 / p99.

Local UI:

```bash
python server.py
# open http://127.0.0.1:8000
```

The page can toggle Naive vs VaaniStream, run the canned Hinglish/Tamil turns, capture 16 kHz mic PCM, show the Prism end-of-turn score, draw the latency waterfall, and send a barge-in. If `SARVAM_API_KEY` is missing, the server stays in dry-run.

Health check: `GET /health`. Benchmark JSON: `GET /api/benchmark`. Voice socket: `/ws/voice`.

Tests:

```bash
pytest
```

A trainable streaming neural voice activity detector lives in `neural_vad/`.
It exports an 8-bit model under 100 KB and includes a Silero comparison
benchmark. See `neural_vad/README.md` for the synthetic smoke run and the
full training path.

## 5-day roadmap

| Day | Date | Work |
| --- | --- | --- |
| 1 | Dec 25 | Naive sequential baseline (`baseline_benchmark.py`) |
| 2 | Dec 26 | Local VAD, Prism end-of-turn, streaming pipeline, comparison UI |
| 3 | Dec 27 | Tighter clause TTS, barge-in polish, live UI pass |
| 4 | Dec 28 | 50-clip Hinglish/regional benchmark suite |
| 5 | Dec 29 | Polish and demo |
