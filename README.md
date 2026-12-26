# VaaniStream

VaaniStream is a low-latency voice-to-voice runtime and latency bench for Indian-language voice agents. Day 2 made clause TTS 2.4x faster than the naive REST path. Day 3 takes `sarvam-prism` off the serial critical path.

![VaaniStream blueprint sketch](docs/blueprint-sketch.png)

## Day 2 live bottleneck

A live run against the public Sarvam APIs (`sarvam-prism`, `sarvam-105b`, `bulbul:v4-flash`, `saaras:v4`) landed here:

| Path | p50 TTFA | p95 TTFA | TTS TTFB p50 |
| --- | --- | --- | --- |
| Naive serial | 5000.5 ms | 6065.5 ms | 3162.4 ms |
| VaaniStream v1 | 3922.3 ms | 4052.4 ms | 1298.8 ms |

v1 TTS is faster because it starts speaking on the first clause. The remaining serial cost is Prism: `POST /v2/systemone` took **1315.2 ms p50 (p95 1466.3 ms)** over the public API, including network RTT and optional double-pass de-biasing. In v1 that call blocks before `sarvam-105b` starts streaming.

## Day 3: speculative parallel pipeline

When local VAD hears a 180 ms pause, v2 starts two jobs together:

1. Prism end-of-turn scoring
2. Speculative `sarvam-105b` streaming prefill

Incoming LLM tokens sit in a buffer while Prism is in flight.

- If Prism confirms EOT (`end_of_turn >= 0.62`), the buffer flushes into `bulbul:v4-flash` clause by clause. Later clauses are pipelined so TTS does not stall between chunks.
- If Prism rejects EOT (mid-utterance hesitation), the in-flight LLM stream is cancelled. The turn records `speculative_cancels` and `wasted_tokens`.

TTFA for v2 is `vad + stt + max(prism, llm_ttft) + tts_ttfb`. Prism overlap savings equal `min(prism, llm_ttft)`. On the Day 2 live numbers that hides about 0.7 s of the 1.3 s Prism wait behind LLM prefill. The rest of the Prism RTT is still on the critical path whenever Prism is slower than first token.

`--mock` uses those Day 2 live stage times so the 3-way bench can run offline with the same shape as the public API.

## Languages

Presets cover the 10 Indic languages Bulbul and Saaras REST both accept:

`hi-IN`, `ta-IN`, `te-IN`, `kn-IN`, `bn-IN`, `mr-IN`, `gu-IN`, `ml-IN`, `pa-IN`, `od-IN`

Each language has a true EOT turn and a mid-sentence hesitation. Odia uses `od-IN` on REST STT/TTS.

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
python baseline_benchmark.py --dry-run
python baseline_benchmark.py
```

Day-3 three-way bench:

```bash
python benchmark_compare.py --mock
python benchmark_compare.py --live
python benchmark_compare.py --mock --language ta-IN
```

`--mock` needs no API key. `--live` needs `SARVAM_API_KEY`. Both write `results/compare.json` and print p50/p95 TTFA, Prism latency, Prism overlap savings, TTS TTFB, speculative cancel rate, wasted tokens, and a per-language TTFA table.

Local UI:

```bash
python server.py
# open http://127.0.0.1:8000
```

Without `SARVAM_API_KEY` the server stays in **Replay/Demo** mode and labels itself that way. The waterfall uses the Day 2 live stage times. Set `SARVAM_API_KEY` and the same process switches to live Sarvam APIs.

The page has a 3-mode toggle (Naive / v1 Serial / v2 Speculative), a TTFA gauge, a 10-language selector, EOT and hesitation presets, mic capture, barge-in, and the 3-way bench.

Health check: `GET /health`. Runtime label: `GET /api/runtime`. Languages: `GET /api/languages`. Demo turn: `GET /api/demo`. Voice socket: `/ws/voice`.

## Docker

```bash
docker build -t vaanistream .
docker run --rm -p 8000:8000 -e PORT=8000 vaanistream
# live:
docker run --rm -p 8000:8000 -e SARVAM_API_KEY="$SARVAM_API_KEY" vaanistream
```

The container binds `0.0.0.0` and reads `$PORT` (default 8000), which is what Render, Fly.io, Railway, and Cloud Run inject.

## Tests

```bash
pytest
python benchmark_compare.py --mock
```

## 5-day roadmap

| Day | Date | Work |
| --- | --- | --- |
| 1 | Dec 25 | Naive sequential baseline (`baseline_benchmark.py`) |
| 2 | Dec 26 | Local VAD, Prism end-of-turn, streaming pipeline, comparison UI |
| 3 | Dec 27 | Speculative parallel Prism+LLM, 10 languages, 3-way bench, Docker |
| 4 | Dec 28 | 50-clip Hinglish/regional benchmark suite |
| 5 | Dec 29 | Polish and demo |
