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
- **v4** adds two more cuts. A local EOT scorer takes a **fast path** when the transcript has terminal punctuation, a real pause, and no trailing hesitation marker, and skips the Prism HTTP call. TTS then flushes the first **4-6 words** as a micro-chunk instead of waiting for a full clause. Ambiguous turns stay on the v3 Prism path, still with speculative LLM+TTS overlap, but using micro-chunks.
- **v5** starts speculative `sarvam-105b` prefill and Prism after a **90 ms** pause. The first TTS chunk flushes on clause punctuation, at 8 words, or after 220 ms from the first token. Live turns prefer a warm `bulbul:v4-flash` WebSocket and fall back to HTTP/2 `/text-to-speech/stream` if the socket handshake fails. Prism remains the safety gate, so hesitations still cancel.

v2 TTFA is `vad + stt + max(prism, llm_ttft) + tts_ttfb`. That still waits a full TTS TTFB after Prism whenever first token arrives before Prism returns.

v3 TTFA is `vad + stt + max(prism, first_clause + tts_ttfb)`. TTS wait after EOT confirm is `max(0, first_clause + tts_ttfb - prism)`. On the Day 2 live numbers that cuts the post-Prism TTS wait from 1298.8 ms to about 702 ms.

v4 fast-path TTFA is `vad + stt + local_eot + first_micro_chunk + micro_tts`. Hesitation fixtures must never take the fast path. The 5-way bench reports `fast_path_rate`, `prism_calls_saved`, `false_early_commit_rate`, wasted tokens, and wasted TTS chars.

## Mock progression

| Mode | TTFA p50 | TTFA p95 | TTS wait after EOT |
| --- | --- | --- | --- |
| Naive | 5046.4 ms | 5092.3 ms | 3177.7 ms |
| v1 serial | 3975.4 ms | 4028.5 ms | 1314.1 ms |
| v2 speculative | 3241.8 ms | 3279.6 ms | 1314.1 ms |
| v3 gated TTS | 2653.0 ms | 2698.9 ms | 725.3 ms |
| v4 micro + fast EOT | 1667.1 ms | 1713.0 ms | 633.3 ms |
| v5 90 ms + adaptive WS | 1837.7 ms | 1860.2 ms | 0.0 ms |

`--mock` uses the Day 2 live stage times so the bench can run offline with the same shape as the public API.

## Live hi-IN discovery

A later `--live --language hi-IN` run against the public Sarvam APIs, with a warm keep-alive pool, landed here:

| Path | p50 TTFA | p95 TTFA |
| --- | --- | --- |
| Naive | 3562.3 ms | 5064.0 ms |
| v1 | 1971.9 ms | 2055.0 ms |
| v2 | 1844.9 ms | 1972.8 ms |
| v3 | 819.5 ms | 820.7 ms |
| v4 | 1082.9 ms | 1318.2 ms |

v3 hit **819.5 ms** live TTFA once keep-alive dropped Prism to **300.4 ms**, faster than the 324.6 ms LLM TTFT, so Prism was fully hidden. v4 was the fastest total turn, but live TTFA rose because `h2` was missing from the install and extra 4-6 word REST micro-chunk POSTs contended on HTTP/1.1 (`tts_ttfb_ms` 314.9 ms → 569.6 ms). v5 keeps HTTP/2 in `requirements.txt`, prefers a persistent TTS WebSocket, and uses adaptive flushing so short clauses are not split into extra round trips.

Live turns reuse one `httpx.AsyncClient` with HTTP/2 multiplexing when `h2` is installed.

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

6-way bench:

```bash
python3 benchmark_compare.py --mock
python3 benchmark_compare.py --live
python3 benchmark_compare.py --mock --language ta-IN
```

`--mock` needs no API key. `--live` needs `SARVAM_API_KEY`. Both write `results/compare.json` and print TTFA p50/p95, delta vs naive, TTS wait after EOT, fast-path rate, hesitation cancel accuracy, wasted tokens, wasted TTS chars, and a per-language TTFA table.

Local UI:

```bash
python3 server.py
# open http://127.0.0.1:8000
```

Without `SARVAM_API_KEY` the server stays in **Replay/Demo** mode and labels itself that way. Set `SARVAM_API_KEY` and the same process switches to live Sarvam APIs.

The page has a 6-mode toggle (Naive / v1 / v2 / v3 / v4 / v5), a TTFA gauge, a 10-language selector, EOT and hesitation presets, mic capture, barge-in with cancel-latency ack, and the 6-way bench.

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
| 3 | Dec 27 | Speculative v2-v5, hybrid EOT, adaptive WS TTS, 10 languages, 6-way bench |
| 4 | Dec 28 | 50-clip Hinglish/regional benchmark suite |
| 5 | Dec 29 | Polish and demo |
