# Third-party licenses

This note records licenses that matter for VaaniStream and for a later commercial license from the owner. It is not legal advice.

The current repository supports 10 Indian languages and is licensed under the PolyForm Noncommercial License 1.0.0. Third-party software and datasets keep their own licenses.

## Runtime libraries

The packages in `requirements.txt` use permissive licenses: Apache 2.0, MIT, or BSD. Those licenses allow use and redistribution, including alongside a noncommercial project license, as long as their own notices are kept when the packages themselves are redistributed.

| Package | License |
| --- | --- |
| FastAPI | MIT |
| Starlette | BSD 3-Clause |
| Uvicorn | BSD 3-Clause |
| Pydantic | MIT |
| HTTPX | BSD 3-Clause |
| h2 | MIT |
| websockets | BSD 3-Clause |
| NumPy | BSD 3-Clause, plus other permissive notices in the NumPy package |
| SciPy | BSD 3-Clause |
| ONNX Runtime | MIT |
| Requests | Apache License 2.0 |
| python-dotenv | BSD 3-Clause |
| python-multipart | Apache License 2.0 |

Optional training and comparison tools, not vendored here:

- PyTorch, BSD-style license
- Silero voice activity detector, MIT License, Copyright 2020-present Silero Team
- Hugging Face Datasets and huggingface_hub, Apache License 2.0
- scikit-learn, BSD 3-Clause License

## Silero teacher model

Silero voice activity detector is MIT licensed. The training code can use Silero as an optional teacher (`--label-mode silero`). The default labeler is an energy oracle. This repository does not redistribute Silero weights. If Silero code or weights are redistributed, the MIT notice must be kept.

## Google FLEURS

Google FLEURS is Creative Commons Attribution 4.0. Attribution is required if FLEURS audio or text is redistributed. The clips are not in this repository. Published scores, including the 71/120 result and the Hindi 21/30 result, are evaluation numbers. Creative Commons Attribution 4.0 does not replace the PolyForm Noncommercial License on VaaniStream's own code.

## LiveKit files

This repository does not contain LiveKit model weights, tokenizer files, or LiveKit source. It contains benchmark scripts and saved probability files used to score the comparison.

The LiveKit turn detector model is under the LiveKit Model License. That license says the model may be used with LiveKit Agents, and not on a standalone basis or with another framework. It also restricts using model outputs to develop other models.

That LiveKit restriction does not relicense VaaniStream. It does mean:

- Do not vendor LiveKit model files into this repository.
- Anyone who reruns the LiveKit comparison must follow LiveKit's license.
- The owner should get legal review before treating saved LiveKit probability files as unrestricted material. The published summary scores in the README are comparison results.

## Datasets used only by training scripts

These datasets are downloaded by the trainer. They are not committed to this repository.

| Dataset | License note | Compatibility flag |
| --- | --- | --- |
| LibriSpeech | Creative Commons Attribution 4.0 | Compatible if attributed. Not redistributed here. |
| LibriVAD | Hugging Face card: Creative Commons Attribution-NonCommercial-ShareAlike 4.0. The dataset paper lists Creative Commons Attribution-NonCommercial-NoDerivatives 4.0. | **Noncommercial.** The starter download fetches LibriVAD noise. Do not use LibriVAD to train weights that will later be sold until the owner confirms the released voice activity detector was not trained on LibriVAD, or retrains without it. |
| MUSAN | OpenSLR lists Creative Commons Attribution 4.0. The corpus notes that included clips allow commercial use, with mixed source licenses inside. | Compatible if attributed. Optional download. |
| OpenSLR room impulse responses, SLR28 | Apache License 2.0 | Compatible. |
| DEMAND | Zenodo description: Creative Commons Attribution-ShareAlike 3.0. Zenodo metadata also shows Attribution 4.0. | **Share-alike risk.** DEMAND is an optional download. Do not train commercial weights on DEMAND until the license is confirmed. |
| AI4Bharat Kathbath | Hugging Face tag Creative Commons Attribution 4.0. The dataset card says the packaging is CC0, and the raw text comes from IndicCorp, which AI4Bharat says it does not own. | Attribution and provenance need owner review before commercial training. Gated download. Not redistributed here. |
| ARTPARK-IISc Vaani | Creative Commons Attribution 4.0. Access is gated. | Compatible if attributed and the gate terms are accepted. Not redistributed here. |
| Sorika Vaani-v3 | Check the Hugging Face card before use. | Confirm before commercial training. Not redistributed here. |

## Sarvam services

Saaras, Sarvam 105B, Bulbul, and Prism are Sarvam cloud services. This repository calls those services. It does not redistribute Sarvam models. A Sarvam API key and Sarvam's own terms are required for live mode.

## What the owner should do

1. Confirm which datasets trained the released 91-kilobyte voice activity detector.
2. If LibriVAD or DEMAND was used, retrain on commercially usable data before selling a commercial license that includes those weights.
3. Keep LiveKit model files out of this repository.
4. Fill in the commercial contact line in `COMMERCIAL.md`.
