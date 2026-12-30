---
license: apache-2.0
language:
- my
library_name: pytorch
pipeline_tag: automatic-speech-recognition
base_model: freococo/myanmar_asr
datasets:
- winhtike/myanmar-phone-number-tts
tags:
- speech
- audio
- automatic-speech-recognition
- burmese
- myanmar
- phone-number
- conformer
- ctc
- constrained-decoding
- onnx
- business
- voice-input
metrics:
- ser
---

# myanmar-phone-number-asr

**Burmese spoken phone-number ASR — fine-tuned `freococo/myanmar_asr` Conformer-CTC that turns a spoken Myanmar mobile number (`09xxxxxxxxx`) into exact digits.**

This is the **v4** checkpoint (`best_v4.pt`) of the
[myanmar-phone-number-asr](https://github.com/kowinhtike/myanmar-phone-number-asr) project —
v3 (TTS-only) plus real-voice recordings and place-value (`ဆယ်`/`ရာ`/`ထောင်`) training data.
The v3 checkpoint is kept in the same repo as `best.pt` (and `onnx/myanmar_phone_asr_v3*.onnx`).
It is a derivative of [`freococo/myanmar_asr`](https://huggingface.co/freococo/myanmar_asr)
and is released under **Apache-2.0**.

**Links:** [GitHub (code, web demo, training scripts)](https://github.com/kowinhtike/myanmar-phone-number-asr) · [🤗 Live demo (Space)](https://huggingface.co/spaces/winhtike/myanmar-phone-number-asr-demo) · [🤗 Dataset](https://huggingface.co/datasets/winhtike/myanmar-phone-number-tts) · [Base model](https://huggingface.co/freococo/myanmar_asr)

![demo](https://raw.githubusercontent.com/kowinhtike/myanmar-phone-number-asr/main/docs/demo.png)

**Try it live in your browser (no install): [🤗 Space — myanmar-phone-number-asr-demo](https://huggingface.co/spaces/winhtike/myanmar-phone-number-asr-demo)** — static Space, the ONNX model runs in-browser with ONNX Runtime Web (WASM); audio never leaves the device.

## Model details

| | |
|---|---|
| Base model | `freococo/myanmar_asr` (23,753,868 params, 12-layer Conformer encoder, d_model 256, 4 heads RoPE, 2-layer attention decoder, CTC) |
| Fine-tuned part | Conformer blocks 8–11 + `enc_norm` + `ctc_fc` = **6,751,750 / 23,753,868 params (28.4%)**; frontend, blocks 0–7 and the decoder are frozen |
| Checkpoint | `best_v4.pt` (~91 MB, PyTorch state dict + training metadata); v3 = `best.pt` |
| Input | 16 kHz mono audio (wav / mp3 / m4a / webm / flac via ffmpeg), 80-dim log-mel (n_fft 400, win 400, hop 160), CMVN from `cmvn.json` |
| Output | Digit string `09xxxxxxxxx` (9–11 digits), with confidence and syllable breakdown |
| Vocab | 2,566 BPE syllables; decoding masked to **21 token ids** (blank + digit syllables + 7/0 variants + `ဆယ်`/`ရာ`/`ထောင်` + `လုံး`/`ခါ` + `ဝ` + `နစ်`) |
| Training data | v3: 3,823 synthetic Burmese clips (edge-tts 1,386 · nara-mini 1,433 · howard-0.6b 1,004; a 577-clip gTTS pilot was excluded) — [dataset](https://huggingface.co/datasets/winhtike/myanmar-phone-number-tts). v4 adds 450 synthetic place-value clips (`generate_tts_place.py`, edge-tts Nilar/Thiha) and 136 real-voice clips self-recorded by the project author (oversampled ×4; 24 more for dev, 40 held out for testing; audio kept local, not published) |
| Hardware | Apple Silicon M4, 16 GB, PyTorch 2.16 MPS; ~30–100 ms per clip at inference |
| ONNX builds | `onnx/` — opset 17, dynamic time axis, four **v4** variants: **raw-audio int8** (`myanmar_phone_asr_v4.audio.int8.onnx`, 28.5 MB, log-mel + CMVN inside the graph), raw-audio fp32 (78.2 MB), features int8 (27.8 MB), features fp32 (77.5 MB, input `features [batch, time, 80]` → `logits [batch, enc_time, 2566]`). All four: 97.91% (374/382) on the full TTS val split, same digits/syllables as fp32 on 382/382 clips, ~9–10 ms/clip CPU, and 98.5% exact on 200 real-voice clips |

## Intended use

- Turning a customer's spoken Myanmar mobile number (`09xxxxxxxxx`) into clean digits for a
  Myanmar business workflow — phone orders, delivery, bookings and appointments, customer
  registration, front-desk / call-centre notes, or any voice-first form field.
- Local / offline inference on a laptop (Apple Silicon MPS or CPU).
- **Not** a payment, wallet or transaction service — the model only converts speech to digits
  and is not affiliated with or endorsed by any payment/wallet provider.
- **Not** intended for: general Burmese speech transcription (use the base model), speaker
  identification, or any surveillance / profiling use. The model does not store or send audio;
  callers are responsible for consent and data-protection rules in their own deployment.

## How to use

The checkpoint is loaded by the project's `PhonePredictor` (it uses the `base_model/` code
and `asr_utils.py` from the GitHub repository):

```bash
git clone https://github.com/kowinhtike/myanmar-phone-number-asr.git
cd myanmar-phone-number-asr
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python setup_base.py                       # downloads freococo/myanmar_asr into base_model/
mkdir -p checkpoints
curl -L -o checkpoints/best_v4.pt \
  https://huggingface.co/winhtike/myanmar-phone-number-asr/resolve/main/best_v4.pt

python predict.py my_clip.wav
# or: python web_app.py --port 8765  ->  http://127.0.0.1:8765/
```

```python
from predict import PhonePredictor

p = PhonePredictor("checkpoints/best_v4.pt", device="auto")   # mps / cuda / cpu (or best.pt = v3)
res = p.predict_file("my_clip.wav")
# {"valid": True, "phone": "09123456789", "confidence": 0.987,
#  "raw_syllables": "သု ည ကိုး …", "reason": "ok", ...}
```

The validator accepts `^09\d{7,9}$`; anything else returns `valid: false` with a `reason`
(`no_digits`, `non_digit`, `missing_09_prefix`, `too_short`, `too_long`, `bad_format`,
`audio_too_short`).

### ONNX runtime (no PyTorch)

For devices without PyTorch (Windows/Linux CPU, mobile via ONNX Runtime), download one of the
exported graphs from [`onnx/`](https://huggingface.co/winhtike/myanmar-phone-number-asr/tree/main/onnx)
and run it with the standalone script:

| File | Input | Size | Notes |
|---|---|---|---|
| `onnx/myanmar_phone_asr_v4.audio.int8.onnx` | raw audio `[batch, samples]` | 28.5 MB | **recommended** — v4, log-mel + CMVN inside the graph, int8 weights |
| `onnx/myanmar_phone_asr_v4.audio.onnx` | raw audio `[batch, samples]` | 78.2 MB | v4, full fp32 precision |
| `onnx/myanmar_phone_asr_v4.int8.onnx` | features `[batch, time, 80]` | 27.8 MB | v4, int8 weights, your own frontend |
| `onnx/myanmar_phone_asr_v4.onnx` | features `[batch, time, 80]` | 77.5 MB | v4 reference fp32 graph |
| `onnx/myanmar_phone_asr_v3*.onnx` | same four variants | same sizes | previous TTS-only model (kept for comparison) |

```bash
curl -L -o myanmar_phone_asr_v4.audio.int8.onnx \
  https://huggingface.co/winhtike/myanmar-phone-number-asr/resolve/main/onnx/myanmar_phone_asr_v4.audio.int8.onnx
curl -L -o predict_onnx.py \
  https://raw.githubusercontent.com/kowinhtike/myanmar-phone-number-asr/main/predict_onnx.py
pip install onnxruntime numpy soundfile      # no torch / torchaudio needed
python predict_onnx.py my_clip.wav
```

```python
from predict_onnx import OnnxPhonePredictor

p = OnnxPhonePredictor("myanmar_phone_asr_v4.audio.int8.onnx")
res = p.predict_file("my_clip.wav")          # same JSON keys as PhonePredictor (+ "backend": "onnxruntime")
```

- **Audio variant** — input `audio` float32 `[batch, samples]`: raw 16 kHz mono waveform in [-1, 1]
  (≥ 4,800 samples). The graph computes 80-dim log-mel (n_fft 400, win 400, hop 160, HTK mel,
  reflect padding, periodic Hann, power 2) → `log(clamp(min=1e-5))` → CMVN with a fixed Conv1d STFT
  + MatMul filterbank, then the Conformer. Outputs `logits` `[batch, enc_time, 2566]` and `features`
  `[batch, time, 80]` (debugging).
- **Features variant** — input `features` float32 `[batch, time, 80]`: the caller supplies the
  CMVN-normalized log-mel (`predict_onnx.py` contains a numpy port matching torchaudio to
  ≤ 4.2e-05). Output `logits` `[batch, enc_time, 2566]`.
- `enc_time = ceil(time / 4)`; `time` / `samples` are dynamic. Apply the 21-token mask, softmax,
  argmax and repeat/blank collapse from `predict_onnx.py` (blank id 0).
- **Parity** (`export_onnx.py --full-val`, v4): all four files decode the same **374/382 = 97.91%** on
  the full TTS validation split and produce the same digits and syllable tokens as the fp32 features
  graph on **382/382** clips. fp32 logits differ from PyTorch by ≤ 3.6e-05 (features graph) /
  ≤ 5.6e-04 (audio graph), cosine 1.000000, confidence diff ≤ 5e-05. int8 builds keep digits and
  syllables identical but shift logits/confidences slightly (mean confidence up to ±0.04; a few
  near-tie `7`-variant tokens move more) — use fp32 if you rely on confidence thresholds.
- int8 = ONNX Runtime dynamic quantization (QInt8 weights, per-channel, `MatMul/Gemm` only; STFT
  Conv + mel MatMul stay fp32). `onnx/myanmar_phone_asr_v4.*.meta.json` record SHA-256, graph
  signature, quantization settings and verification numbers.
- Tested with `onnxruntime` 1.32.0 CPUExecutionProvider (opset 17, IR 8); other execution
  providers and static quantization are untested.

### Supported spoken forms

| Form | Example | Digits |
|---|---|---|
| Digit by digit | `သု ည ကိုး ငါး ဆယ် …` | `09…` |
| 7 as `ခု နှစ်` / `ခွင်` / `ခွန်` / `ခု နစ်` | `ခွင်` | `7` |
| 0 as `သု ည` / `ဝ` | `ဝ` | `0` |
| Colloquial place suffix (appends zeros) | `ကိုးငါးဆယ်` · `နှစ်ရာ` · `ကိုးထောင်` | `950` · `200` · `9000` |
| Repetition (digit + count + `လုံး`/`ခါ`) | `ငါးနှစ်လုံး` · `ကိုးသုံးလုံး` · `သုညသုံးလုံး` · `ခြောက်လေးလုံး` · `သုံးငါးလုံး` · `ကိုးသုံးခါ` | `55` · `999` · `000` · `6666` · `33333` · `999` |

## Training

- **v3** (base fine-tune): 3,823 synthetic clips, 10% stratified validation by engine + voice
  (382 clips). AdamW, lr 1e-4, weight decay 0.01, 50-step warmup + cosine, grad clip 1.0, batch 16
  length-bucketed, light SpecAugment, CTC loss computed on CPU; 25 epochs max, model selection
  by exact phone match. Training time ≈ 10 min on M4.
- **v4** (this checkpoint, `train_v4.py`): continues from the v3 checkpoint. Training set =
  3,441 TTS base train clips + 405 TTS place-value train clips + 136 real-voice clips × 4
  oversample (4,390 samples/epoch); lr 5e-5, 25 epochs, otherwise the same recipe. Checkpoint
  selection by combined exact match on TTS val (382) + TTS place val (45) + real dev (24); the
  40 real test clips are never trained on or used for selection. Training time ≈ 15 min on M4.
- Version history: v1 (3,000 clips incl. gTTS) 98.00% val → v2 (edge+nara only) 100.00% on an
  easier split → v3 (adds Howard natural voice + 600 repetition clips) 97.91% → **v4**
  (adds real-voice recordings + place-value TTS) **97.91% TTS val, 98.5% real voice**.

## Evaluation

**TTS validation set** (382 clips: edge 139 · nara 143 · howard 100), same features and same
constrained CTC decode for all rows.

| Metric | Base (zero-shot) | v3 (TTS-only) | **v4 (this model)** |
|---|---|---|---|
| **Exact phone match** | 73.82% | 97.91% | **97.91%** (374/382) |
| Syllable error rate (SER) | 3.10% | 0.25% | **0.25%** |
| Exact match, unconstrained decode | 21.20% | 97.64% | — (not measured) |

| Engine | Base | v3 | v4 |
|---|---|---|---|
| edge-tts (n=139) | 84.2% | 100.0% | **100.0%** |
| nara-mini-v1 (n=143) | 71.3% | 100.0% | **100.0%** |
| howard-0.6b (n=100) | 63.0% | 92.0% | **92.0%** |

| Pattern | Base | v3 | v4 |
|---|---|---|---|
| Repetition `လုံး`/`ခါ` (n=56) | 66.1% | 96.4% | **96.4%** |
| `ဝ` for 0 (n=27) | 63.0% | 96.3% | **96.3%** |
| Formal 7 `ခု နစ်` (n=8) | 75.0% | 100.0% | **100.0%** |

The remaining 8 TTS-val errors are all Howard voice (syllable swallowed at utterance edges or
Howard TTS self-repetition). TTS place-value validation (45 clips, edge-tts): **100.0%**
(v3 scored 93.6% on the full 450-clip place set before v4 training).

**Real-voice evaluation** — 200 clips self-recorded by one speaker (winhtike) across 7 reading
styles, 16 kHz mono, 40 clips strictly held out (`split=test`; 20 mixed styles + 20 place-value).
Decoded with `onnx/myanmar_phone_asr_v4.audio.int8.onnx`:

| Set | n | v3 exact | **v4 exact** | v4 valid | v4 SER |
|---|---|---|---|---|---|
| All recorded clips | 200 | 80.5% | **98.5%** | 99.5% | 0.4% |
| Held-out test | 40 | 77.5% | **95.0%** | 100.0% | 0.5% |
| Place-value `ဆယ်/ရာ/ထောင်` | 80 | 61.2% | **98.8%** | 100.0% | 0.1% |
| Normal / slow / fast | 65 | 93.8% | **100.0%** | 100.0% | 0.0% |
| Grouped 3 / 4 digits | 38 | 92.1% | **97.4%** | 100.0% | 0.2% |
| Repetition `လုံး`/`ခါ` | 17 | 94.1% | **94.1%** | 94.1% | 3.2% |

v3 failed place-value readings mostly by dropping the final `ဆယ်`/`ရာ`/`ထောင်` (21 of 31 misses)
because its TTS training data contained no place-value clips; v4 adds 450 synthetic place-value
clips plus 136 real-voice clips (oversampled ×4), which fixes that and the microphone-domain gap.

## Limitations

- **Carrier words** ("ဖုန်းနံပါတ်က ၀၉… ပါ/နော်/ဗျ") are **not** supported: the constrained decoder
  forces non-digit speech into digit tokens. Ask the caller to read digits only. A mitigation
  (unconstrained decode + digits-only + `09`-anchored window filter + carrier-phrase training
  batch) is designed but not implemented.
- Speech **without `09`** returns `missing_09_prefix` (auto-prepend is a product decision).
- Formal linking forms `ဆယ့်` / `ရာ့` / `ထောင့်` are not handled (colloquial place suffixes
  `ကိုးဆယ်` / `ရှစ်ရာ` / `ကိုးထောင်` are supported).
- **Real-voice training data is from a single speaker** (the project author, 136 clips,
  oversampled ×4) — other accents, dialects, genders and noisy environments are still unverified.
  Real-voice accuracy is 95.0% exact on that speaker's held-out 40 clips (98.5% over all 200).
- The base vocab has no single tokens for `နံပါတ်`, `အစ်ကို`, `ခင်ဗျာ`, `သုည`; English "zero"
  is not supported.
- Rare final-syllable ambiguity (`ဆယ်` vs `တစ်`) can flip the last digit on real microphone
  audio.
- **ONNX build:** features variants need the caller's own log-mel + CMVN frontend (numpy reference
  in `predict_onnx.py`); raw-audio variants avoid that but need ≥ 0.3 s of audio. Only the CPU
  execution provider was tested — no CoreML / NNAPI / XNNPACK / static-quantization build yet; int8
  confidences shift slightly from fp32 (digits identical on the whole val split).

## Ethical & privacy notes

- v3 was trained only on synthetic TTS audio. v4 additionally used 136 clips self-recorded by
  the project author (with consent); those recordings stay local and are not published. No
  third-party voice data was collected, and no real phone numbers were used for training.
- Phone numbers are personal data. Deployments must obtain consent from the speaker, avoid
  logging raw audio, and follow local data-protection rules.

## License & attribution

- Model weights: **Apache-2.0**, as a derivative of `freococo/myanmar_asr` (Apache-2.0).
- Training-data TTS engines: edge-tts (tool only), Nara Mini v1 (Apache-2.0),
  aungzaythant/Howard-0.6B (Apache-2.0).
- Code: MIT © 2026 Win Htike (IT By Win Htike) — https://github.com/kowinhtike/myanmar-phone-number-asr
- Full third-party notice: `NOTICE.md` in the GitHub repo.

## Citation

```bibtex
@misc{winhtike2026myanmarphonenumberasr,
  title  = {myanmar-phone-number-asr: Burmese spoken phone-number recognition},
  author = {Win Htike},
  year   = {2026},
  url    = {https://github.com/kowinhtike/myanmar-phone-number-asr}
}
```
