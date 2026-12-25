# VaaniStream

VaaniStream is a low-latency voice-to-voice runtime and live latency benchmark for Hinglish and Indian-language voice agents. The target is under 400 ms p50 time-to-first-audio (TTFA). A naive sequential pipeline typically lands around 1.6–2.0 s.

![VaaniStream blueprint sketch](docs/blueprint-sketch.png)

## Core pipeline

1. Local VAD on the mic stream
2. `saaras:v4` streaming speech-to-text
3. 44 ms `sarvam-prism` end-of-turn gate
4. `sarvam-105b-conversations` for the reply
5. `bulbul:v4-flash` clause-chunked TTS, with barge-in cancellation

Day 1 only measures the naive sequential REST path: Prism, then the LLM, then TTS, one call after the other.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export SARVAM_API_KEY="your-key"
# or put SARVAM_API_KEY=... in a .env file

python baseline_benchmark.py
```

The script runs five Hinglish/Indic prompts, logs `prism_ms`, `llm_ms`, `tts_ms`, and `total_ms` per turn, prints p50/p95, and writes `results/baseline.json`.

To check the script without an API key:

```bash
python baseline_benchmark.py --dry-run
```

## 5-day roadmap

| Day | Date | Work |
| --- | --- | --- |
| 1 | Dec 25 | Naive sequential baseline (`baseline_benchmark.py`) |
| 2 | Dec 26 | Streaming WebSocket + local VAD + Prism end-of-turn |
| 3 | Dec 27 | Clause-level TTS + barge-in + live UI |
| 4 | Dec 28 | 50-clip Hinglish/regional benchmark suite |
| 5 | Dec 29 | Polish and demo |
