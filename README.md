# VaaniStream

VaaniStream is a low-latency voice-to-voice runtime and latency bench for Indian-language voice agents. Day 2 made clause TTS faster than the naive REST path. Day 3 took `sarvam-prism` off the serial critical path. v3 starts TTS before Prism returns and holds playback until end-of-turn is confirmed.

![VaaniStream blueprint sketch](docs/blueprint-sketch.png)

## Day 2 live bottleneck

A live run against the public Sarvam APIs (`sarvam-prism`, `sarvam-105b`, `bulbul:v4-flash`, `saaras:v4`) landed here:

| Path | p50 TTFA | p95 TTFA | TTS TTFB p50 |
| --- | --- | --- | --- |
| Naive serial | 5000.5 ms | 6065.5 ms | 3162.4 ms |
| VaaniStream v1 | 3922.3 ms | 4052.4 ms | 1298.8 ms |

v1 TTS is faster because it starts speaking on the first clause. The remaining serial cost is Prism: `POST /v2/systemone` took **1315.2 ms p50 (p95 1466.3 ms)** over the public API. In v1 that call blocks before `sarvam-105b` starts streaming.

## Speculative pipelines

When local VAD hears a 180 ms pause:

- **v2** starts Prism and speculative `sarvam-105b` together, buffers tokens, then starts TTS only after Prism confirms EOT.
- **v3** does the same LLM/Prism overlap, and as soon as the first clause exists it starts `bulbul:v4-flash` **behind a playback gate**. If Prism confirms, the already-synthesized audio is released immediately. If Prism rejects, or the user barges in, LLM and TTS are cancelled, gated audio is discarded, and the turn records `wasted_tokens` and `wasted_tts_chars`.

v2 TTFA is `vad + stt + max(prism, llm_ttft) + tts_ttfb`. That still waits a full TTS TTFB after Prism whenever first token arrives before Prism returns.

v3 TTFA is `vad + stt + max(prism, first_clause + tts_ttfb)`. TTS wait after EOT confirm is `max(0, first_clause + tts_ttfb - prism)`. On the Day 2 live numbers that cuts the post-Prism TTS wait from 1298.8 ms to about 702 ms.

The cost is wasted TTS on hesitation turns. The 4-way bench prints that Pareto directly: TTFA vs cancel rate vs wasted tokens vs wasted TTS chars.

`--mock` uses the Day 2 live stage times so the bench can run offline with the same shape as the public API.

Live turns reuse one `httpx.AsyncClient` with keep-alive pooling (HTTP/2 when `h2` is installed) so STT, Prism, LLM, and TTS do not open a new TCP/TLS session per stage.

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

4-way bench:

```bash
python3 benchmark_compare.py --mock
python3 benchmark_compare.py --live
python3 benchmark_compare.py --mock --language ta-IN
```

`--mock` needs no API key. `--live` needs `SARVAM_API_KEY`. Both write `results/compare.json` and print p50/p95 TTFA, Prism overlap savings, TTS wait after EOT confirm, speculative cancel rate, wasted tokens, wasted TTS chars, and a per-language TTFA table.

Local UI:

```bash
python3 server.py
# open http://127.0.0.1:8000
```

Without `SARVAM_API_KEY` the server stays in **Replay/Demo** mode and labels itself that way. Set `SARVAM_API_KEY` and the same process switches to live Sarvam APIs.

The page has a 4-mode toggle (Naive / v1 Serial / v2 Speculative / v3 Gated TTS), a TTFA gauge, a 10-language selector, EOT and hesitation presets, mic capture, barge-in with cancel-latency ack, and the 4-way bench.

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
python3 benchmark_compare.py --mock
```

CI runs the same two commands on push and pull request.

## 5-day roadmap

| Day | Date | Work |
| --- | --- | --- |
| 1 | Dec 25 | Naive sequential baseline (`baseline_benchmark.py`) |
| 2 | Dec 26 | Local VAD, Prism end-of-turn, streaming pipeline, comparison UI |
| 3 | Dec 27 | Speculative parallel Prism+LLM, gated TTS v3, 10 languages, 4-way bench, Docker |
| 4 | Dec 28 | 50-clip Hinglish/regional benchmark suite |
| 5 | Dec 29 | Polish and demo |
