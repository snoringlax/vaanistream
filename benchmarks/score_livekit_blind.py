# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Score a blind split with the real LiveKit multilingual turn detector."""
import json, sys
from pathlib import Path
from benchmarks.turn_baselines import LiveKitTurnDetector

split = sys.argv[1] if len(sys.argv) > 1 else "blind"
if split == "blind2":
    from benchmarks.turn_detector_blind2_data import blind2_utterances as load
else:
    from benchmarks.turn_detector_blind_data import blind_utterances as load
det = LiveKitTurnDetector()
out = {b.uid: det.probability(b.text) for b in load()}
Path(f"results/livekit_{split}_probs.json").write_text(json.dumps(out, indent=1))
print("scored", split, len(out))
