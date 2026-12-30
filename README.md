# VaaniStream

VaaniStream is a low-latency voice-to-voice runtime for Indian-language voice agents. A speaker talks, VaaniStream detects when speech has ended, transcribes it, decides whether the turn is finished or only a hesitation, generates a short spoken reply, and plays that reply back.

The free build supports Hindi and English. Turn detection for Bengali, Tamil, Telugu, Kannada, Malayalam, Marathi, Gujarati, Punjabi, and Odia is a paid commercial module.

The current engine is **Version 13**. On a live 21-turn run across 10 Indian languages, median time to first audio is **308.02 ms**, versus **2,460.79 ms** for a naive serial pipeline. Those published numbers were measured with the full 10-language turn detector.

## Free and paid

| Part | License | What you get |
| --- | --- | --- |
| Voice engine, pipeline, and software interfaces | Apache License 2.0 | Free |
| 91-kilobyte neural voice activity detector and its weights | Apache License 2.0 | Free |
| Turn detector for Hindi and English | Apache License 2.0 | Free |
| Public benchmark suite and results, including Silero and LiveKit comparisons | Apache License 2.0 | Free |
| Replay mode and tests | Apache License 2.0 | Free |
| Turn detector for Bengali, Tamil, Telugu, Kannada, Malayalam, Marathi, Gujarati, Punjabi, and Odia | Commercial license | Paid |
| Audio-first turn detector using pitch and rhythm | Commercial license | Coming |
| Turn detector tuned for low-quality telephone audio | Commercial license | Coming |
| Builds for small embedded chips | Commercial license | Coming |
| Custom tuning on a company's own call recordings | Commercial license | Coming |

If the free build is asked for a paid language, it returns a commercial-license message and does not guess. Details are in `COMMERCIAL.md`.

**Demo video:** [PLACEHOLDER — add demo video URL]

![VaaniStream blueprint sketch](docs/blueprint-sketch.png)

## Version 13 live results

Source: `results/compare_v13_neural_vad.json`. Live Sarvam speech-to-speech, 21 turns (11 complete turns and 10 hesitations) across 10 Indian languages. Every Version 13 turn used neural voice activity detector v4 (`neural_v4`).

| Path | Median time to first audio | 95th percentile | Hesitations held |
| --- | --- | --- | --- |
| Naive serial | 2,460.79 ms | 3,995.73 ms | 0/10 |
| VaaniStream v13 | **308.02 ms** | **344.62 ms** | **10/10** |

All 11 complete turns finished under 400 ms. The slowest complete turn was the Hindi cab booking at **361.26 ms**.

Median Version 13 breakdown on the complete turns:

| Stage | Median |
| --- | --- |
| Voice-detector wait | 60 ms |
| Saaras recognition | 247.61 ms |
| Local turn decision | 0.53 ms |

Version 13 sends Sarvam's realtime `speech_end` signal at the acoustic end of speech, about 60 ms before the silence commit boundary. The reply still waits for that 60 ms boundary, and a hesitation heard before the boundary still holds the reply.

### Version progression (median time to first audio)

Same live 21-turn suite (`results/compare_v13_neural_vad.json`):

| Version | Median ms |
| --- | --- |
| Naive | 2460.79 |
| v7 | 1409.62 |
| v8 | 1532.06 |
| v9 | 1556.38 |
| v10 | 1186.39 |
| v11 | 607.08 |
| v12 | 377.26 |
| **v13** | **308.02** |

## Neural voice activity detector v4

The live detector is `vaanistream/models/vad_v4_int8.onnx`: **91.10 KB** (93,286 bytes, INT8, 68,793 parameters), versus Silero at **2,152 KB**.

On 45.67 hours of test audio (`results/endurance_benchmark_v4.json`):

| Measure | VaaniStream v4 | Silero |
| --- | --- | --- |
| ROC AUC | 0.9503 | 0.9163 |
| F1 at threshold 0.5 | 0.8669 | 0.8351 |
| Pure-noise false alarms | 4.15% | 10.70% |
| Speech missed at threshold 0.5 | 6.73% | 2.59% |

Silero misses less speech (2.59% vs 6.73% at threshold 0.5). Version 4 is smaller, ranks speech higher overall, and false-alarms less on pure noise.

## Turn detector versus LiveKit

On the 21 scripted Indian-language turns:

| System | Correct | Median decision | Size |
| --- | --- | --- | --- |
| VaaniStream | **21/21** | **0.23 ms** | 15.02 KB weights |
| LiveKit v1 Mini (audio) | 19/21 | 143.2 ms | 94.52 MB |
| LiveKit text model | 11/21 | — | — |

On 120 unseen Google FLEURS clips, VaaniStream and LiveKit Mini tied at **71/120**. On the Hindi subset, VaaniStream scored **21/30** versus LiveKit Mini **19/30**. Known failure: the recognizer added sentence punctuation on **43 of 60** unfinished clips, and a text-only turn decision then treated those clips as finished.

## Sarvam products used

| Product | Role in VaaniStream |
| --- | --- |
| **Saaras** (`saaras:v4`) | Speech recognition. Version 13 uses the realtime socket `wss://api.sarvam.ai/speech-to-text-realtime/ws`. |
| **Sarvam 105B** (`sarvam-105b-conversations`) | Reply generation. |
| **Bulbul** (`bulbul:v4-flash`) | Speech synthesis for the spoken reply. |
| **Sarvam Prism** (`sarvam-prism`) | Cloud end-of-turn check in earlier versions. Version 13 decides the turn locally. |

## Languages

Free build: `hi-IN` (Hindi and Hinglish) and `en-IN` (English).

Paid commercial module: `bn-IN`, `ta-IN`, `te-IN`, `kn-IN`, `ml-IN`, `mr-IN`, `gu-IN`, `pa-IN`, `od-IN`.

Each free language has a complete-turn preset and a mid-sentence hesitation preset. The published 10-language benchmark results below are unchanged. Reproducing the paid-language turn detector requires the commercial module.

## License

The free core is licensed under the Apache License 2.0. See `LICENSE` and `NOTICE`. Paid modules are described in `COMMERCIAL.md` and `LICENSE-COMMERCIAL.md`. Contributions must follow `CONTRIBUTING.md`.

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Replay mode needs no API key.** Start the local UI:

```bash
python3 server.py
# open http://127.0.0.1:8000
```

Without `SARVAM_API_KEY` the server stays in **Replay/Demo** mode and labels itself that way.

**Live mode:** set `SARVAM_API_KEY` (environment variable or a `.env` file) and the same process switches to live Sarvam APIs.

```bash
export SARVAM_API_KEY="your-key"
python3 server.py
```

Offline mock bench (no API key):

```bash
python3 benchmark_compare.py --mock
```

Live bench (needs `SARVAM_API_KEY`):

```bash
python3 benchmark_compare.py --live
python3 benchmark_compare.py --audio-live --language hi-IN,ta-IN,te-IN,kn-IN
```

Health check: `GET /health`. Runtime label: `GET /api/runtime`. Languages: `GET /api/languages`. Demo turn: `GET /api/demo`. Voice socket: `/ws/voice`.

### Docker

```bash
docker build -t vaanistream .
docker run --rm -p 8000:8000 -e PORT=8000 vaanistream
# live:
docker run --rm -p 8000:8000 -e SARVAM_API_KEY="$SARVAM_API_KEY" vaanistream
```

The container binds `0.0.0.0` and reads `$PORT` (default 8000).

## Tests

```bash
pytest
python3 benchmark_compare.py --mock
```

CI runs the same two commands on push and pull request. `test_health_and_demo_routes` expects replay mode, so run pytest without `SARVAM_API_KEY`.

The free test suite checks Hindi and English, and checks that a paid language returns the commercial-license message.

A trainable streaming neural voice activity detector lives in `neural_vad/`. See `neural_vad/README.md` for the synthetic smoke run and the full training path.

## Version history

Older Day 2 numbers (around 5,000 ms) and the versions that followed are kept below.

### Day 2 live bottleneck

A live run against the public Sarvam APIs (`sarvam-prism`, `sarvam-105b`, `bulbul:v4-flash`, `saaras:v4`) landed here:

| Path | p50 TTFA | p95 TTFA | TTS TTFB p50 |
| --- | --- | --- | --- |
| Naive serial | 5000.5 ms | 6065.5 ms | 3162.4 ms |
| VaaniStream v1 | 3922.3 ms | 4052.4 ms | 1298.8 ms |

v1 TTS is faster because it starts speaking on the first clause. The remaining serial cost is Prism: `POST /v2/systemone` took **1315.2 ms p50 (p95 1466.3 ms)** over the public API. In v1 that call blocks before `sarvam-105b` starts streaming.

### Speculative pipelines

When local VAD hears a 180 ms pause:

- **v2** starts Prism and speculative `sarvam-105b` together, buffers tokens, then starts TTS only after Prism confirms EOT.
- **v3** does the same LLM/Prism overlap, and as soon as the first clause exists it starts `bulbul:v4-flash` **behind a playback gate**. If Prism confirms, the already-synthesized audio is released immediately. If Prism rejects, or the user barges in, LLM and TTS are cancelled, gated audio is discarded, and the turn records `wasted_tokens` and `wasted_tts_chars`.
- **v4** adds two more cuts. A local EOT scorer takes a **fast path** when the transcript has terminal punctuation, a real pause, and no trailing hesitation marker, and skips the Prism HTTP call. TTS then flushes the first **4-6 words** as a micro-chunk instead of waiting for a full clause. Ambiguous turns stay on the v3 Prism path, still with speculative LLM+TTS overlap, but using micro-chunks.
- **v5** starts speculative `sarvam-105b` prefill and Prism after a **90 ms** pause. The first TTS chunk flushes on clause punctuation, at 8 words, or after 220 ms from the first token. Live turns prefer a warm `bulbul:v4-flash` WebSocket and fall back to HTTP/2 `/text-to-speech/stream` if the socket handshake fails. Prism remains the safety gate, so hesitations still cancel.
- **v6** starts that prefill on a stable partial transcript about **180 ms before speech ends**, overlapping LLM TTFT with the tail of the utterance and the 90 ms pause. A prefix-drift guard cancels and re-issues if the final transcript does not extend the partial. v6 also uses a short fixed system prompt so the provider can reuse the prefix across turns.
- **v7** streams PCM into `wss://api.sarvam.ai/speech-to-text/ws` while the user is speaking and falls back to REST `/speech-to-text` if the socket fails. `stt_ms` is the time from the flush signal to the final transcript. ASR output is normalized before hesitation gating so a trailing `.` or `।` after a filler does not look like a finished turn.
- **v8** keeps speculative `sarvam-105b` prefill on early partials, but holds speculative `bulbul:v4-flash` TTS until two consecutive partial prefixes agree or a 70 ms stability hold passes with no hesitation cue. Streaming STT uses 40 ms PCM frames with no client-side pacing, then sends an immediate flush at the 90 ms VAD boundary.

v2 TTFA is `vad + stt + max(prism, llm_ttft) + tts_ttfb`. That still waits a full TTS TTFB after Prism whenever first token arrives before Prism returns.

v3 TTFA is `vad + stt + max(prism, first_clause + tts_ttfb)`. TTS wait after EOT confirm is `max(0, first_clause + tts_ttfb - prism)`. On the Day 2 live numbers that cuts the post-Prism TTS wait from 1298.8 ms to about 702 ms.

v4 fast-path TTFA is `vad + stt + local_eot + first_micro_chunk + micro_tts`. Hesitation fixtures must never take the fast path. The 5-way bench reports `fast_path_rate`, `prism_calls_saved`, `false_early_commit_rate`, wasted tokens, and wasted TTS chars.

### Mock progression

| Mode | TTFA p50 | TTFA p95 | TTS wait after EOT |
| --- | --- | --- | --- |
| Naive | 5046.4 ms | 5092.3 ms | 3177.7 ms |
| v1 serial | 3975.4 ms | 4028.5 ms | 1314.1 ms |
| v2 speculative | 3241.8 ms | 3279.6 ms | 1314.1 ms |
| v3 gated TTS | 2653.0 ms | 2698.9 ms | 725.3 ms |
| v4 micro + fast EOT | 1667.1 ms | 1713.0 ms | 633.3 ms |
| v5 90 ms + adaptive WS | 1837.7 ms | 1860.2 ms | 0.0 ms |
| v6 pre-silence prefill | 1837.7 ms | 1860.2 ms | 0.0 ms |
| v7 streaming STT | 1607.7 ms | 1630.2 ms | 0.0 ms |
| v8 stability gate | 1547.7 ms | 1570.2 ms | 0.0 ms |

On the Day-2 mock numbers, Prism is still about 1315 ms, so v6 mock TTFA matches v5. The live v5 run already hid Prism at 323 ms; v6 is aimed at the remaining live LLM TTFT. Mock v8 drops STT finalization from 180 ms to 120 ms and records `wasted_tts_chars = 0` on the hesitation cancels, versus 169 for v7.

`--mock` uses the Day 2 live stage times so the bench can run offline with the same shape as the public API.

### Live hi-IN discovery

An earlier `--live --language hi-IN` run, before HTTP/2 and WebSocket TTS, landed at v3 **819.5 ms** p50 once keep-alive dropped Prism to **300.4 ms**. v4 then rose to 1082.9 ms because HTTP/1.1 micro-chunk POSTs contended.

The v5 live run with `h2` and WebSocket TTS hit **556.5 ms** p50 TTFA (**691.6 ms** p95, **-83.3%** vs Naive **3324.8 ms**):

| Stage | v5 live |
| --- | --- |
| vad | 90.0 ms |
| prism | 323.0 ms, hidden behind LLM TTFT |
| llm TTFT | 339.9 ms |
| tts TTFB | 126.7 ms |
| barge-in | 0.21 ms, leaked=0 |

v6 live text-in TTFA was **522.5 ms** p50 (**538.7 ms** p95, **-86.1%** vs Naive **3747.9 ms**), with 108.3 ms TTS wait after EOT and 100% hesitation accuracy.

v6 `--audio-live` was **1178.5 ms** p50 (**1220.7 ms** p95). REST `saaras:v4` alone took **706.1 ms** after the utterance, about 60% of the remaining speech-to-speech latency. Real ASR also appended punctuation after hesitation fillers, which dropped v1/v2/v4/v5 hesitation accuracy to 0%. v7 streams STT during speech and strips that spurious punctuation before the gate.

v7 live `--audio-live` (`hi-IN` + `ta-IN`, real `.wav` through `saaras:v4` WebSocket STT) landed at **868.8 ms** p50 (**948.7 ms** p95, **-61.8%** vs Naive **2274.7 ms**), with **0.0 ms** TTS wait after EOT, 100% hesitation accuracy, and 0.31 ms barge-in. Hindi was **784.6 ms** (Naive **3511.6 ms**). Tamil was **957.6 ms** (Naive **2274.7 ms**).

| Stage | v7 audio-live |
| --- | --- |
| vad | 90.0 ms |
| stt | 469.0 ms |
| prism | 315.6 ms, hidden |
| llm TTFT | 326.4 ms |
| tts TTFB | 0.2 ms |
| TTS wait after EOT | 0.0 ms |

v7 `--live` text-in was **526.7 ms** p50 (**544.1 ms** p95, **-84.2%** vs Naive **3342.6 ms**) and was the only mode with 100% live hesitation accuracy. The remaining live cost is STT: `stt_ms` 469.0 ms is still more than half of speech-to-speech TTFA. Speculative TTS on unstable early partials also caused 5 cancels, 39 wasted tokens, and 356 wasted TTS chars. v8 holds TTS until the partial prefix is stable and flushes 40 ms STT frames at the VAD boundary.

Live turns reuse one `httpx.AsyncClient` with HTTP/2 multiplexing when `h2` is installed.

### Version 10

v10 wires the 91.10 KB INT8 neural voice activity detector (`vaanistream/models/vad_v3_int8.onnx`) into the live pipeline, replaces the cloud Prism wait with turn detector v2, splits replies with the prosody chunker, and handles listener audio through a backchannel-aware barge-in controller so short `haan` / `hmm` acknowledgements duck playback instead of cancelling the turn.

Live speech-to-speech (`results/compare_v10_neural_vad.json`):

| Path | TTFA p50 | TTFA p95 | Voice wait after EOT | Hesitations held |
| --- | --- | --- | --- | --- |
| Naive | 2256.7 ms | 4072.4 ms | 1067.6 ms | 0/10 |
| VaaniStream v10 | 1056.1 ms | 1246.6 ms | 0.0 ms | 10/10 |

Component benches and the earlier v9/v10 comparison dumps live under `results/`. `benchmark_compare.py --mock` now includes v9 and v10 alongside the Day-3 modes.

### Version 11 with neural voice activity detector version 4

v11 keeps the v10 stack and opens the streaming speech recognition connection while the speaker is still talking. Each 40 ms audio slice is sent in real time, and the stream is flushed the moment the turn ends, instead of opening the connection after the turn and sending the whole recording in a burst. On turns where the transcript arrives before the turn finishes, the speech recognition wait after the flush is zero.

The default neural voice activity detector is now version 4 (`vaanistream/models/vad_v4_int8.onnx`, 93,286 bytes, 91.10 KB, backend `neural_v4`). If that file is missing, the runtime falls back to version 3 (`vaanistream/models/vad_v3_int8.onnx`, backend `neural_v3`), and if neither model or `onnxruntime` is available it falls back to the signal-processing detector.

Live speech-to-speech, version 10 and version 11 both running detector version 4 (`results/compare_v11_vad_v4.json`, all 21 Indian-language turns succeeded in both modes, `neural_v4` on every turn):

| Path | TTFA p50 | TTFA p95 | Speech recognition p50 | Voice wait after EOT | Hesitations held | Prefix-drift cancels | Wasted voice characters |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VaaniStream v10 | 1141.5 ms | 2014.0 ms | 996.2 ms | 0.0 ms | 10/10 | 0 | 420 |
| VaaniStream v11 | 568.0 ms | 807.0 ms | 477.3 ms | 0.0 ms | 10/10 | 0 | 468 |

Earlier live run of version 11 with detector version 3 (`results/compare_v11_neural_vad.json`): version 11 median 511.1 ms and 95th percentile 720.7 ms, versus version 10 at 1058.1 ms and 1291.6 ms. Live network timing varies between runs; in the version 4 run, one Hindi version 10 turn (redis) took 2506.5 ms, which raises the version 10 95th percentile.

Detector version 4 on the 45.67-hour endurance benchmark (`results/endurance_benchmark_v4.json`, 43.7 hours of unseen speech plus 2 continuous hours of pure noise):

| Measure | Silero (2,152.44 KB) | Version 3 (91.10 KB) | Version 4 (91.10 KB) |
| --- | --- | --- | --- |
| Speech separation score (higher is better) | 0.9163 | 0.9612 | 0.9503 |
| Speech balance score at 0.5 (higher is better) | 0.8351 | 0.8851 | 0.8669 |
| Speech missed at 0.5 (lower is better) | 2.59% | 12.65% | 6.73% |
| Pure-noise false alarms at 0.5, overall | 10.70% | 8.09% | 4.15% |
| Pure-noise false alarms at 0.5, excluding crowd babble | 2.12% | 4.69% | 0.90% |
| Speech-shaped noise false alarms at 0.5 | 0.00% | 7.66% | 0.00% |
| City noise false alarms at 0.5 | 0.75% | 20.79% | 0.30% |

### Version 12

v12 uses Sarvam's fast real-time speech-recognition socket with manual turn-ending. It sends the end-of-speech signal at the version 4 neural detector's 60 ms silence boundary, acts on a safe interim transcript when one arrives, and decides the Marathi question ending and unpunctuated final request words locally, so no turn falls back to the cloud turn check.

The default neural voice activity detector stays version 4 (`vaanistream/models/vad_v4_int8.onnx`, backend `neural_v4`), including for version 10 and version 11.

Live speech-to-speech (`results/compare_v12_neural_vad.json`, all 21 Indian-language turns succeeded in every version, `vad_v4_int8.onnx` active on version 12):

| Path | TTFA p50 | TTFA p95 | Voice detector wait | Speech recognition p50 | Turn decision p50 | Voice wait after EOT | Hesitations held | Prefix-drift cancels | Wasted voice characters |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Naive | 2701.83 ms | 5148.74 ms | 3.43 ms | 712.49 ms | 0.0 ms | 1545.50 ms | 0/10 | 0 | 0 |
| VaaniStream v11 | 571.86 ms | 800.93 ms | 90.0 ms | 464.82 ms | 0.56 ms | 0.0 ms | 10/10 | 0 | 436 |
| VaaniStream v12 | 371.54 ms | 429.93 ms | 60.0 ms | 311.21 ms | 0.55 ms | 0.0 ms | 10/10 | 1 | 360 |

Version 12 median time to first audio is 371.54 ms, versus 571.86 ms for version 11 and 2701.83 ms for the naive setup. The local turn decision is 0.55 ms with zero cloud fallbacks. The single prefix-drift cancellation was on the Bengali hesitation turn, which was still held correctly.

### Version 13

v13 sends the realtime `speech_end` signal at the acoustic end of speech, 60 ms before the existing silence commit boundary. Audio is split on 40 ms frames so the signal can land inside a frame, while the 60 ms silence commit boundary and hesitation holds stay in place. Headline live numbers are at the top of this README (`results/compare_v13_neural_vad.json`).

### 5-day roadmap

| Day | Date | Work |
| --- | --- | --- |
| 1 | Dec 25 | Naive sequential baseline (`baseline_benchmark.py`) |
| 2 | Dec 26 | Local VAD, Prism end-of-turn, streaming pipeline, comparison UI |
| 3 | Dec 27 | Speculative v2-v8, streaming STT, stability-gated TTS, 10 languages, 9-way bench |
| 4 | Dec 28 | Neural VAD, local turn detector, v10–v13 live latency cuts |
| 5 | Dec 29 | Polish and demo |
