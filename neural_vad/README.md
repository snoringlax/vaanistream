# Streaming neural voice activity detector

This folder trains, quantizes, and benchmarks a strictly causal streaming
voice activity detector for VaaniStream. The exported model is an 8-bit
integer Open Neural Network Exchange file smaller than 100 KB. Inference
keeps a recurrent hidden state from one 20 ms frame to the next, so the
detector can sit on the live microphone path.

The network has about 41 thousand parameters: three causal depthwise
separable one-dimensional convolutions, one gated recurrent unit with
hidden size 64, and a linear speech logit. Future audio never changes a
past frame score.

## Setup

Keep the root `requirements.txt` for the live VaaniStream runtime. Install
the training extras in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r neural_vad/requirements-train.txt
```

A CUDA or Apple GPU is used automatically when PyTorch can see one. CPU
training also works.

## Fast offline smoke run

`--synthetic` builds formant-like speech, silence gaps, colored noise,
optional reverberation, random gain, and optional 8 kHz telephone
band-limiting in memory. No dataset download is required.

```bash
python -m neural_vad.train --synthetic --epochs 6 --export --out neural_vad/artifacts
python -m neural_vad.export --checkpoint neural_vad/artifacts/best.pt --out neural_vad/artifacts/vad_int8.onnx
python -m neural_vad.benchmark --synthetic --model neural_vad/artifacts/vad_int8.onnx
```

The export step prints the parameter count and the file size in kilobytes,
then asserts that the integer model is smaller than 100 KB. It also checks
that batch PyTorch scores and frame-by-frame Open Neural Network Exchange
scores stay close.

`pytest tests/test_neural_vad.py` runs the same synthetic train, export,
size check, streaming inference, and benchmark path.

## Download the starter mix

Speech corpora are streamed from Hugging Face at train time. The starter
download fetches OpenSLR room impulse responses and the LibriVAD noise
archive:

```bash
python -m neural_vad.download --starter --out data/neural_vad
```

Optional larger noise sets:

```bash
python -m neural_vad.download --starter --musan --demand --out data/neural_vad
```

MUSAN is the OpenSLR corpus at `openslr.org/17/` (about 11 GB). Room
impulse responses come from `openslr.org/28`. DEMAND is the Zenodo record
`zenodo.org/records/1227121`.

Supported Hugging Face speech sets:

| Role | Dataset identifier |
| --- | --- |
| Labeled English voice activity | `LibriVAD/LibriVAD` |
| Indian speech | `ARTPARK-IISc/Vaani` |
| Indian speech | `ai4bharat/kathbath` |
| Indian speech | `sorika-labs/vaani-v3-dataset` |

Some of those repositories are gated. Accept the dataset terms on Hugging
Face and run `huggingface-cli login` before streaming them. Local folders
of wav or flac files also work: put speech under `data/neural_vad/speech`,
noise under `data/neural_vad/noise`, and impulse responses under
`data/neural_vad/rir`. Sidecar `.json`, `.csv`, `.txt`, or `.npy` labels
are used when present.

## Train on a single GPU

Labels are generated on the clean waveform before noise is mixed in. The
default labeler is an energy oracle. `--label-mode silero` distills soft
Silero speech probabilities on the clean audio when that package is
installed.

On-the-fly augmentation mixes background noise at a random
signal-to-noise ratio from -5 dB to +20 dB, convolves a room impulse
response, applies random gain, and sometimes simulates 8 kHz telephony.

```bash
python -m neural_vad.train \
  --data-root data/neural_vad \
  --hf-datasets librivad,vaani,kathbath,vaani_v3 \
  --max-hf-items 512 \
  --noise-dir data/neural_vad/noise \
  --rir-dir data/neural_vad/rir \
  --epochs 20 \
  --qat-epochs 2 \
  --batch-size 16 \
  --device auto \
  --out neural_vad/artifacts
```

Training uses binary cross-entropy, an optional soft distillation term
(`--distill-weight`), a cosine learning-rate schedule, checkpointing, and
a short quantization-aware fine-tune in the last epochs.

## Export to under 100 KB

```bash
python -m neural_vad.export \
  --checkpoint neural_vad/artifacts/best.pt \
  --out neural_vad/artifacts/vad_int8.onnx
```

The exporter unrolls the gated recurrent unit into matrix multiplies so
the integer kernels can quantize those weights, writes the 8-bit model,
prints the exact size, and hard-fails if the file is 100 KB or larger.

## Benchmark against Silero

```bash
python -m neural_vad.benchmark \
  --model neural_vad/artifacts/vad_int8.onnx \
  --eval-dir data/neural_vad/eval
```

`--eval-dir` accepts AVA-Speech style comma-separated labels or a folder
of wav files with sidecar labels. `--synthetic` builds a held-out mixture
set when you only need a smoke comparison.

The report is a Markdown table with model size in kilobytes, parameter
count, area under the receiver operating characteristic curve, F1 score,
false-alarm rate at 1 percent and 5 percent miss rate, and CPU latency in
milliseconds per frame. Silero is skipped only when the package and
`torch.hub` weights are both unavailable. The VaaniStream digital signal
processing baseline in `vaanistream/vad.py` is always included.

Silero scores 32 ms windows. Those scores are aligned onto the 20 ms
label grid before the metrics are computed. Neural and digital signal
processing latency is measured per 20 ms frame, including feature
extraction for the neural model.

## Drop-in streaming runtime

```python
from neural_vad.runtime import NeuralVadRuntime

vad = NeuralVadRuntime("neural_vad/artifacts/vad_int8.onnx")
for frame in frames:  # 20 ms, 16 kHz PCM
    decision = vad.process_frame(frame)
    # decision["probability"], decision["is_speech"]
```

`NeuralVadRuntime` extracts causal log-mel features, runs the integer
session, and applies dual-threshold hysteresis plus hangover so a short
dip inside a word does not chatter the speech flag.
