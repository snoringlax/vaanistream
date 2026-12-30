# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
import json, os, time
from concurrent.futures import ThreadPoolExecutor
from benchmarks.turn_detector_data import base_utterances
from vaanistream.prism_eot import PrismEndOfTurn

p = PrismEndOfTurn(api_key=os.environ.get("SARVAM_API_KEY"))
bases = base_utterances()

def one(b):
    for attempt in range(3):
        d = p.score(b.text)
        if d.source == "prism":
            return b.uid, {"score": d.end_of_turn, "complete": d.complete, "latency_ms": d.latency_ms, "source": d.source}
        time.sleep(2)
    return b.uid, {"score": d.end_of_turn, "complete": d.complete, "latency_ms": d.latency_ms, "source": d.source, "error": d.error}

out = {}
with ThreadPoolExecutor(4) as ex:
    for uid, res in ex.map(one, bases):
        out[uid] = res
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/prism_live_scores.json", "w"), indent=1)
print("done", len(out), sum(1 for v in out.values() if v["source"] != "prism"), "non-prism")
