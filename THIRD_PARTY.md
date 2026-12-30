# Third-party licenses

This note records licenses that matter for the free Apache 2.0 core and for selling a commercial VaaniStream license. It is not legal advice.

## Runtime libraries

The packages in `requirements.txt` use permissive licenses: Apache 2.0, MIT, or BSD. Those licenses are compatible with Apache 2.0 and with selling a separate commercial license for VaaniStream's own paid modules. See `NOTICE` for the list.

## Silero teacher model

Silero voice activity detector is MIT licensed. The training code can use Silero as an optional teacher (`--label-mode silero`). The default labeler is an energy oracle. This repository does not redistribute Silero weights. MIT is compatible with Apache 2.0 and with commercial use, as long as the MIT notice is kept if Silero code or weights are redistributed.

## Google FLEURS

Google FLEURS is Creative Commons Attribution 4.0. Attribution is required if FLEURS audio or text is redistributed. The clips are not in this repository. Published scores, including the 71/120 result and the Hindi 21/30 result, are evaluation numbers. Creative Commons Attribution 4.0 does not block Apache 2.0 licensing of VaaniStream code, and it does not block a commercial license for VaaniStream's own modules.

## LiveKit files

This repository does not contain LiveKit model weights, tokenizer files, or LiveKit source. It contains benchmark scripts and saved probability files used to score the comparison.

The LiveKit turn detector model is under the LiveKit Model License, not Apache 2.0. That license says the model may be used with LiveKit Agents, and not on a standalone basis or with another framework. It also restricts using model outputs to develop other models.

That LiveKit restriction does not relicense VaaniStream. It does mean:

- Do not vendor LiveKit model files into this Apache repository.
- Anyone who reruns the LiveKit comparison must follow LiveKit's license.
- The owner should get legal review before treating saved LiveKit probability files as unrestricted Apache material. The published summary scores in the README are comparison results.

## Datasets used only by training scripts

These datasets are downloaded by the trainer. They are not committed to this repository.

| Dataset | License note | Compatibility flag |
| --- | --- | --- |
| LibriSpeech | Creative Commons Attribution 4.0 | Compatible if attributed. Not redistributed here. |
| LibriVAD | Hugging Face card: Creative Commons Attribution-NonCommercial-ShareAlike 4.0. The dataset paper lists Creative Commons Attribution-NonCommercial-NoDerivatives 4.0. | **Not compatible with commercial use.** The starter download fetches LibriVAD noise. Do not use LibriVAD to train weights that will be sold until the owner confirms the released voice activity detector was not trained on LibriVAD, or retrains without it. |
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
4. Fill in the commercial contact line in `COMMERCIAL.md` and `LICENSE-COMMERCIAL.md`.
