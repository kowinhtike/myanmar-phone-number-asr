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

This is the **v3** checkpoint (`best.pt`, epoch 14) of the
[myanmar-phone-number-asr](https://github.com/kowinhtike/myanmar-phone-number-asr) project.
It is a derivative of [`freococo/myanmar_asr`](https://huggingface.co/freococo/myanmar_asr)
and is released under **Apache-2.0**.

**Links:** [GitHub (code, web demo, training scripts)](https://github.com/kowinhtike/myanmar-phone-number-asr) · [🤗 Dataset](https://huggingface.co/datasets/winhtike/myanmar-phone-number-tts) · [Base model](https://huggingface.co/freococo/myanmar_asr)

![demo](https://raw.githubusercontent.com/kowinhtike/myanmar-phone-number-asr/main/docs/demo.png)

## Model details

| | |
|---|---|
| Base model | `freococo/myanmar_asr` (23,753,868 params, 12-layer Conformer encoder, d_model 256, 4 heads RoPE, 2-layer attention decoder, CTC) |
| Fine-tuned part | Conformer blocks 8–11 + `enc_norm` + `ctc_fc` = **6,751,750 / 23,753,868 params (28.4%)**; frontend, blocks 0–7 and the decoder are frozen |
| Checkpoint | `best.pt` (~91 MB, PyTorch state dict + training metadata) |
| Input | 16 kHz mono audio (wav / mp3 / m4a / webm / flac via ffmpeg), 80-dim log-mel (n_fft 400, win 400, hop 160), CMVN from `cmvn.json` |
| Output | Digit string `09xxxxxxxxx` (9–11 digits), with confidence and syllable breakdown |
| Vocab | 2,566 BPE syllables; decoding masked to **21 token ids** (blank + digit syllables + 7/0 variants + `ဆယ်`/`ရာ`/`ထောင်` + `လုံး`/`ခါ` + `ဝ` + `နစ်`) |
| Training data | 3,823 synthetic Burmese clips (edge-tts 1,386 · nara-mini 1,433 · howard-0.6b 1,004; a 577-clip gTTS pilot was excluded) — [dataset](https://huggingface.co/datasets/winhtike/myanmar-phone-number-tts) |
| Hardware | Apple Silicon M4, 16 GB, PyTorch 2.16 MPS; ~30–100 ms per clip at inference |
| ONNX build | `onnx/myanmar_phone_asr_v3.onnx` — opset 17, 77.5 MB, dynamic time axis; input `features [batch, time, 80]` (log-mel + CMVN), output `logits [batch, enc_time, 2566]`; 10/10 held-out clips decode identically to PyTorch, **97.91%** on the full val split via `predict_onnx.py` (~11 ms/clip on CPU) |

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
curl -L -o checkpoints/best.pt \
  https://huggingface.co/winhtike/myanmar-phone-number-asr/resolve/main/best.pt

python predict.py my_clip.wav
# or: python web_app.py --port 8765  ->  http://127.0.0.1:8765/
```

```python
from predict import PhonePredictor

p = PhonePredictor("checkpoints/best.pt", device="auto")   # mps / cuda / cpu
res = p.predict_file("my_clip.wav")
# {"valid": True, "phone": "09123456789", "confidence": 0.987,
#  "raw_syllables": "သု ည ကိုး …", "reason": "ok", ...}
```

The validator accepts `^09\d{7,9}$`; anything else returns `valid: false` with a `reason`
(`no_digits`, `non_digit`, `missing_09_prefix`, `too_short`, `too_long`, `bad_format`,
`audio_too_short`).

### ONNX runtime (no PyTorch)

For devices without PyTorch (Windows/Linux CPU, mobile via ONNX Runtime), download the exported
graph and run it with the standalone script:

```bash
curl -L -o myanmar_phone_asr_v3.onnx \
  https://huggingface.co/winhtike/myanmar-phone-number-asr/resolve/main/onnx/myanmar_phone_asr_v3.onnx
curl -L -o predict_onnx.py \
  https://raw.githubusercontent.com/kowinhtike/myanmar-phone-number-asr/main/predict_onnx.py
pip install onnxruntime numpy soundfile      # no torch / torchaudio needed
python predict_onnx.py my_clip.wav
```

```python
from predict_onnx import OnnxPhonePredictor

p = OnnxPhonePredictor("myanmar_phone_asr_v3.onnx")
res = p.predict_file("my_clip.wav")          # same JSON keys as PhonePredictor (+ "backend": "onnxruntime")
```

- **Input** `features` float32 `[batch, time, 80]`: 80-dim log-mel (16 kHz, n_fft 400, win 400,
  hop 160, HTK mel, reflect padding, periodic Hann, power 2) → `log(clamp(min=1e-5))` → CMVN from
  `cmvn.json`, transposed to `(batch, time, 80)`. `time` is dynamic; the graph subsamples it 4×.
- **Output** `logits` float32 `[batch, enc_time, 2566]`: raw CTC logits. Apply the 21-token mask,
  softmax, argmax and repeat/blank collapse from `predict_onnx.py` (blank id 0).
- Feature extraction is deliberately **outside** the graph; `predict_onnx.py` contains a
  numpy port that matches torchaudio to ≤ 4.2e-05 (max abs diff) and the full
  `PhonePredictor` decode pipeline. `onnx/myanmar_phone_asr_v3.meta.json` records SHA-256,
  graph signature, allowed token ids and per-clip verification numbers.
- Parity: ONNX Runtime vs PyTorch logits max abs diff 3.6e-05 (cosine 1.000000); decoded phone,
  syllables and confidence identical on 10/10 held-out validation clips; the complete 382-clip
  validation split scores 97.91% (374/382) through `predict_onnx.py`.
- Tested with `onnxruntime` 1.32.0 CPUExecutionProvider (opset 17, IR 8); other execution
  providers and quantized builds are untested.

### Supported spoken forms

| Form | Example | Digits |
|---|---|---|
| Digit by digit | `သု ည ကိုး ငါး ဆယ် …` | `09…` |
| 7 as `ခု နှစ်` / `ခွင်` / `ခွန်` / `ခု နစ်` | `ခွင်` | `7` |
| 0 as `သု ည` / `ဝ` | `ဝ` | `0` |
| Colloquial place suffix (appends zeros) | `ကိုးငါးဆယ်` · `နှစ်ရာ` · `ကိုးထောင်` | `950` · `200` · `9000` |
| Repetition (digit + count + `လုံး`/`ခါ`) | `ငါးနှစ်လုံး` · `ကိုးသုံးလုံး` · `သုညသုံးလုံး` · `ခြောက်လေးလုံး` · `သုံးငါးလုံး` · `ကိုးသုံးခါ` | `55` · `999` · `000` · `6666` · `33333` · `999` |

## Training

- 3,823 clips from the synthetic dataset, 10% stratified validation by engine + voice (382 clips).
- AdamW, lr 1e-4, weight decay 0.01, 50-step warmup + cosine, grad clip 1.0, batch 16
  length-bucketed, light SpecAugment, CTC loss computed on CPU; 25 epochs max, model selection
  by exact phone match. Training time ≈ 10 min on M4.
- Version history: v1 (3,000 clips incl. gTTS) 98.00% val → v2 (edge+nara only) 100.00% on an
  easier split → **v3** (adds Howard natural voice + 600 repetition clips) **97.91%**.

## Evaluation

Validation set: 382 clips (edge 139 · nara 143 · howard 100), same features and same
constrained CTC decode for both rows.

| Metric | Base (zero-shot) | **v3 (this model)** |
|---|---|---|
| **Exact phone match** | 73.82% | **97.91%** |
| Digit error rate (Levenshtein / digit) | 3.88% | **0.38%** |
| Syllable error rate (SER) | 3.10% | **0.25%** |
| Exact match, unconstrained decode | 21.20% | **97.64%** |

| Engine | Base | v3 |
|---|---|---|
| edge-tts (n=139) | 84.2% | **100.0%** |
| nara-mini-v1 (n=143) | 71.3% | **100.0%** |
| howard-0.6b (n=100) | 63.0% | **92.0%** |

| Pattern | Base | v3 |
|---|---|---|
| Repetition `လုံး`/`ခါ` (n=56) | 66.1% | **96.4%** |
| `ဝ` for 0 (n=27) | 63.0% | **96.3%** |
| Formal 7 `ခု နစ်` (n=8) | 75.0% | **100.0%** |

Remaining 8 errors are all Howard voice: syllable swallowed at utterance edges (6) or Howard
TTS self-repetition (2). Raw numbers: `logs/eval_base_vs_v3.json` in the GitHub repo.

## Limitations

- **Carrier words** ("ဖုန်းနံပါတ်က ၀၉… ပါ/နော်/ဗျ") are **not** supported: the constrained decoder
  forces non-digit speech into digit tokens. Ask the caller to read digits only. A mitigation
  (unconstrained decode + digits-only + `09`-anchored window filter + carrier-phrase training
  batch) is designed but not implemented.
- Speech **without `09`** returns `missing_09_prefix` (auto-prepend is a product decision).
- Formal linking forms `ဆယ့်` / `ရာ့` / `ထောင့်` are not handled.
- **All training audio is synthetic TTS** — no real human recordings; accent/dialect
  robustness is unverified. Howard voice is the closest to natural (92%).
- The base vocab has no single tokens for `နံပါတ်`, `အစ်ကို`, `ခင်ဗျာ`, `သုည`; English "zero"
  is not supported.
- Rare final-syllable ambiguity (`ဆယ်` vs `တစ်`) can flip the last digit on real microphone
  audio.
- **ONNX build:** feature extraction (log-mel + CMVN) is not part of the graph and must be
  reproduced on the target device (numpy reference in `predict_onnx.py`); only the CPU execution
  provider was tested — no CoreML / NNAPI / XNNPACK / int8-quantized build yet.

## Ethical & privacy notes

- The model was trained only on synthetic TTS audio; no real person's voice or phone number
  was collected for training.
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
