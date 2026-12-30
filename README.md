# myanmar-phone-number-asr

**Turn a customer's spoken phone number into digits — on-device Burmese ASR for Myanmar businesses.**

Fine-tuned from `freococo/myanmar_asr` for 09xxxxxxxxx (Myanmar mobile) numbers.

[![License: MIT](https://img.shields.io/badge/code%20license-MIT-green.svg)](LICENSE)
[![Weights: Apache-2.0](https://img.shields.io/badge/weights%20license-Apache--2.0-blue.svg)](NOTICE.md)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](requirements.txt)
[![ONNX](https://img.shields.io/badge/ONNX-opset%2017-005CED.svg)](https://huggingface.co/winhtike/myanmar-phone-number-asr/tree/main/onnx)
[![Base model](https://img.shields.io/badge/base-freococo%2Fmyanmar__asr-orange.svg)](https://huggingface.co/freococo/myanmar_asr)
[![HF Model](https://img.shields.io/badge/%F0%9F%A4%97%20model-myanmar--phone--number--asr-yellow.svg)](https://huggingface.co/winhtike/myanmar-phone-number-asr)
[![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-myanmar--phone--number--tts-yellow.svg)](https://huggingface.co/datasets/winhtike/myanmar-phone-number-tts)
[![HF Space](https://img.shields.io/badge/%F0%9F%A4%97%20space-live%20demo-orange.svg)](https://huggingface.co/spaces/winhtike/myanmar-phone-number-asr-demo)

**Links:** [GitHub](https://github.com/kowinhtike/myanmar-phone-number-asr) · [🤗 Model](https://huggingface.co/winhtike/myanmar-phone-number-asr) · [🤗 Dataset](https://huggingface.co/datasets/winhtike/myanmar-phone-number-tts) · [🤗 Live demo (Space)](https://huggingface.co/spaces/winhtike/myanmar-phone-number-asr-demo) · [Base model](https://huggingface.co/freococo/myanmar_asr)

> **မြန်မာလို အကျဉ်းချုပ်** — မြန်မာစီးပွားရေးလုပ်ငန်းတွေမှာ customer ဆီက ဖုန်းနံပါတ်ကို အသံနဲ့
> လက်ခံရတဲ့အခါ (ဖုန်းနဲ့ မှာယူတာ၊ booking၊ delivery၊ customer record) သုံးဖို့ ASR model ပါ။
> မြန်မာလူမျိုးတွေ ဖုန်းနံပါတ် (`09xxxxxxxxx`) ကို နေ့စဉ်ပြောသလို
> (ဂဏန်းတစ်လုံးချင်း၊ `ခွင်`/`ခွန်`/`ဝ`/`နစ်` အသံထွက်မျိုးစုံ၊ `ငါးနှစ်လုံး`/`ကိုးသုံးခါ` ထပ်ပြောပုံ၊
> `ကိုးငါးဆယ်`/`နှစ်ရာ`/`ကိုးထောင်` နေရာတန်ဖိုးပုံစံ) ပြောတာကို နားထောင်ပြီး ဂဏန်း ၁၁ လုံးအဖြစ်
> ပြန်ထုတ်ပေးတဲ့ ASR model ပါ။ Base model ထက် exact accuracy **73.82% → 97.91%** (TTS val) တက်လာပါတယ်။
> နောက်ဆုံး **v4** မှာ လူအသံအစစ်နဲ့ ဆက်သင်ထားပြီး **real-voice 98.5% exact** (held-out test 40: 95.0%)၊
> `ဆယ်/ရာ/ထောင်` အခေါ်အဝေါ် 98.8% (v3 က 61.2%) ရပါတယ်။
> Local (Apple Silicon MPS / CPU) မှာ အလုပ်လုပ်ပြီး web demo UI (`http://127.0.0.1:8765/`) ပါပါတယ်။

![myanmar-phone-number-asr — web demo](docs/demo.png)

*Live demo (mic test): `09123456789` → **VALID**, confidence 98.7%, 4.92 s clip, 29.7 ms inference on M4 (MPS).*

**▶️ Try it live in your browser (no install): [huggingface.co/spaces/winhtike/myanmar-phone-number-asr-demo](https://huggingface.co/spaces/winhtike/myanmar-phone-number-asr-demo)** — a static Space that runs the ONNX model on-device in your browser (WASM); audio never leaves your device.

---

## Why this exists

Myanmar businesses take a customer's phone number by voice every day — a phone order, a
booking, a delivery, a new customer record — and then someone types the 11 digits into a
form. Typing a number you just heard is slow and easy to get wrong.

The original `freococo/myanmar_asr` model transcribes general Burmese speech well (9.42% SER),
but on a phone number read out loud it drops or confuses digits (73.82% exact match on our
validation set). Myanmar speakers also say numbers in many colloquial ways that a generic ASR
does not handle. This project fine-tunes the model with a constrained digit vocabulary and a
rule-based normalizer so a spoken `09xxxxxxxxx` number comes out as exactly the digits that
were spoken — ready to drop into any form, POS, CRM, booking sheet or order note.

## Use cases

| Scenario | What it does |
|---|---|
| Phone orders & delivery | Customer reads their number; the order form gets clean digits, no typo |
| Bookings & appointments | Clinics, salons, hotels, restaurants taking a number over the phone |
| Customer registration | Membership / loyalty lists, repair tickets, service requests |
| Call centre & front desk | Staff capture the number in one pass instead of typing it |
| Field sales / door-to-door | Runs offline on a laptop (Apple Silicon MPS or CPU) |
| Voice-first forms | Any web form or internal tool that needs a phone-number field by voice |

### What it is not

- **Not a payment, wallet or transaction service.** It only converts speech to digits; it does
  not initiate payments, check accounts or connect to any payment/wallet provider, and it is
  not affiliated with or endorsed by any such provider.
- **Not a general Burmese transcription model** — use the base model for that.
- **Not a cloud service.** Everything runs locally; the demo UI keeps uploads in
  `.cache/web_upload/` on the same machine and sends nothing to a third party.

## Results

### TTS validation (382 clips: edge-tts 139 · nara-mini 143 · howard-0.6b 100)

Same constrained CTC decode (21 allowed token ids). **v4** keeps the same TTS score as v3 and
adds real-voice + place-value data.

| Metric | Base (zero-shot) | **Fine-tuned (v3 / v4)** | Gain |
|---|---|---|---|
| **Exact phone match** | 73.82% | **97.91%** | **+24.09 pts** (errors 100 → 8, 12.5× fewer wrong numbers) |
| Digit error rate (Levenshtein / digit) | 3.88% | **0.38%** | −3.50 pts (≈10× fewer digit errors) |
| Syllable error rate (SER) | 3.10% | **0.25%** | −2.85 pts |
| Exact match, unconstrained decode (no token masking) | 21.20% | **97.64%** | +76.44 pts |

Per TTS engine (constrained decode):

| Engine | Base | Fine-tuned |
|---|---|---|
| edge-tts (n=139) | 84.2% | **100.0%** |
| nara-mini-v1 (n=143) | 71.3% | **100.0%** |
| howard-0.6b (n=100) | 63.0% | **92.0%** |

Per spoken pattern (constrained decode):

| Pattern | Example | Base | Fine-tuned |
|---|---|---|---|
| Repetition `လုံး` / `ခါ` (n=56) | `ငါးနှစ်လုံး` → 55 · `ကိုးသုံးခါ` → 999 | 66.1% | **96.4%** |
| `ဝ` for zero (n=27) | `သု ည ကိုး ဝ ဝ …` | 63.0% | **96.3%** |
| Formal 7 `ခု နစ်` (n=8) | `ခု နစ်` → 7 | 75.0% | **100.0%** |

The 8 remaining errors are all from the Howard voice (syllable swallowed at utterance edges
or Howard TTS self-repetition), not from the edge/nara voices (both 100%).
Decoding rules alone also lift the base model from 21.20% → 73.82% (+52.6 pts) before any
fine-tuning — the constrained vocabulary is doing real work.

### Real-voice evaluation (v4)

200 clips self-recorded by one speaker (winhtike) across 7 reading styles (normal, slow, fast,
repetition `လုံး/ခါ`, grouped 3/4 digits, place-value `ဆယ်/ရာ/ထောင်`), 16 kHz mono; 40 clips are
strictly held out (`split=test`, never trained on, never used for checkpoint selection). Decoded
with `onnx/myanmar_phone_asr_v4.audio.int8.onnx`:

| Set | n | v3 exact | **v4 exact** | v4 valid | v4 SER |
|---|---|---|---|---|---|
| All recorded clips | 200 | 80.5% | **98.5%** | 99.5% | 0.4% |
| Held-out test | 40 | 77.5% | **95.0%** | 100.0% | 0.5% |
| Place-value `ဆယ်/ရာ/ထောင်` | 80 | 61.2% | **98.8%** | 100.0% | 0.1% |
| Normal / slow / fast | 65 | 93.8% | **100.0%** | 100.0% | 0.0% |
| Grouped 3 / 4 digits | 38 | 92.1% | **97.4%** | 100.0% | 0.2% |
| Repetition `လုံး/ခါ` | 17 | 94.1% | **94.1%** | 94.1% | 3.2% |

v3 failed place-value readings mostly by dropping the final `ဆယ်`/`ရာ`/`ထောင်` (21 of 31 misses)
because the TTS dataset had zero place-value clips. v4 adds 450 synthetic place-value clips
(`generate_tts_place.py`) + 136 real-voice clips × 4 oversample (`train_v4.py`, continuing from
the v3 checkpoint); TTS place-value validation is 100% (45/45).

## Supported speech patterns

The decoder masks CTC logits to **21 token ids** (blank + digits + variants + place/repeat
markers), then `asr_utils.tokens_to_digits()` applies these rules:

| Spoken form | Example | Output |
|---|---|---|
| Digit by digit | `သု ည ကိုး ငါး ဆယ် …` | `09…` |
| 7 variants | `ခု နှစ်` · `ခွင်` · `ခွန်` · `ခု နစ်` | `7` |
| 0 variants | `သု ည` · `ဝ` | `0` |
| Place suffix (colloquial, appends zeros) | `ကိုးငါးဆယ်` · `နှစ်ရာ` · `ကိုးထောင်` | `950` · `200` · `9000` |
| Repetition (digit, count + marker) | `ငါးနှစ်လုံး` · `ကိုးသုံးလုံး` · `သုညသုံးလုံး` · `ခြောက်လေးလုံး` · `သုံးငါးလုံး` · `ကိုးသုံးခါ` | `55` · `999` · `000` · `6666` · `33333` · `999` |
| Marker without valid context | `လုံး` alone, count `0` | unknown → ignored |

Output is validated as `^09\d{7,9}$` (9–11 digits). Anything else is reported `INVALID`
with a machine-readable `reason` (`no_digits`, `non_digit`, `missing_09_prefix`,
`too_short`, `too_long`, `bad_format`, `audio_too_short`).

## Repository layout

```
myanmar-phone-number-asr/
├── phone_rules.py             # torch-free digit rules, 21-token CTC set, parser, phone validator
├── asr_utils.py               # shared: audio, log-mel+CMVN features, model load (re-exports phone_rules)
├── setup_base.py              # Phase 1 — download & verify base model (freococo/myanmar_asr)
├── generate_tts_dataset.py    # Phase 2 — multi-engine TTS dataset generator (edge/nara/gtts/howard)
├── howard_tts.py              # Howard-0.6B TTS wrapper (MLX, Apple Silicon)
├── train.py                   # Phase 4 — fine-tune + evaluation (engine/voice/pattern breakdowns)
├── predict.py                 # Phase 5 — CLI predictor + phone-number validator
├── export_onnx.py             # export best.pt -> 4 ONNX builds (fp32/int8 x features/raw-audio) + verification
├── predict_onnx.py            # standalone ONNX runtime (onnxruntime + numpy + soundfile, no torch)
├── space/                     # static Hugging Face Space (in-browser ONNX demo: index.html, app.js, examples/)
├── web_app.py                 # local web server (stdlib http.server, 127.0.0.1:8765)
├── web/index.html             # mic / file demo UI (dark, Burmese labels)
├── record_real_voices.py      # real-voice dataset recorder (localhost:8766, prompts + wav + CSV)
├── web/recorder.html          # recorder UI (one prompt at a time, Burmese spoken guide)
├── eval_real.py               # real-voice accuracy report on recorded clips (ONNX, no torch)
├── generate_tts_place.py      # place-value TTS augmentation (edge-tts, 450 clips) for v4
├── train_v4.py                # v4 training: v3 ckpt + real-voice (x4) + place-value TTS
├── docs/demo.png              # demo screenshot
├── MODEL_CARD.md              # Hugging Face model card
├── DATASET_CARD.md            # Hugging Face dataset card
├── NOTICE.md                  # third-party components & licenses
├── LICENSE                    # MIT (code); weights are Apache-2.0
├── requirements.txt
├── data/tts_metadata.csv      # 3,823-clip dataset manifest (audio not committed)
└── data/tts_place_metadata.csv # 450-clip place-value TTS manifest (v4, audio not committed)
```

Not in git (see `.gitignore`): `base_model/`, `models/`, `checkpoints/`, `data/tts_wavs/`,
`data/real_wavs/`, `data/features_tts.pt`, `.cache/`, `logs/` — weights live on Hugging Face,
audio on the dataset repo.

## Quick start

Requirements: Python 3.10+ (tested on 3.13), `ffmpeg` on PATH. Apple Silicon recommended
(MPS); CPU works too.

```bash
git clone https://github.com/kowinhtike/myanmar-phone-number-asr.git
cd myanmar-phone-number-asr

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) base model (freococo/myanmar_asr) -> base_model/  (~97 MB)
python setup_base.py

# 2) fine-tuned checkpoint -> checkpoints/best_v4.pt  (~91 MB, v4 = real-voice + place-value)
#    download from https://huggingface.co/winhtike/myanmar-phone-number-asr
mkdir -p checkpoints
curl -L -o checkpoints/best_v4.pt \
  https://huggingface.co/winhtike/myanmar-phone-number-asr/resolve/main/best_v4.pt
#    (v3 TTS-only checkpoint is still available as best.pt)

# 3) optional: ONNX builds -> checkpoints/  (see "ONNX runtime" below; recommended single file, 28.5 MB)
curl -L -o checkpoints/myanmar_phone_asr_v4.audio.int8.onnx \
  https://huggingface.co/winhtike/myanmar-phone-number-asr/resolve/main/onnx/myanmar_phone_asr_v4.audio.int8.onnx
```

### Predict a single clip

```bash
python predict.py clip.wav
python predict.py clip.wav --json          # one compact JSON line
python predict.py a.wav b.m4a --device cpu
```

```json
{
  "file": "clip.wav",
  "valid": true,
  "phone": "09123456789",
  "raw_digits": "09123456789",
  "raw_syllables": "သု ည ကိုး တစ် နှစ် သုံး လေး ငါး ခြောက် ခု နှစ် ရှစ် ကိုး",
  "unknown_tokens": [],
  "confidence": 0.987,
  "token_confidences": [0.99, ...],
  "n_tokens": 11,
  "duration_s": 4.92,
  "latency_ms": 29.7,
  "reason": "ok",
  "status": "ok"
}
```

### Python API

```python
from predict import PhonePredictor

p = PhonePredictor("checkpoints/best.pt", device="auto")   # mps / cuda / cpu
res = p.predict_file("clip.wav")
if res["valid"]:
    print(res["phone"], res["confidence"])
```

### Web demo (mic + file upload)

```bash
python web_app.py --port 8765        # http://127.0.0.1:8765/
```

- `GET  /` → `web/index.html` (mic recording max 15 s, file upload, playback, Copy button,
  low-confidence warning)
- `GET  /api/health` → `{"status": "ok", "ckpt": ..., "device": "mps", "epoch": 14}`
- `POST /api/predict` (multipart field `file`, ≤ 40 MB) → same JSON as above

The web UI is a **demo / testing tool only** — no auth, no rate limiting, uploads are written
to `.cache/web_upload/`.

### Live demo — Hugging Face Space (static, in-browser)

**https://huggingface.co/spaces/winhtike/myanmar-phone-number-asr-demo** ·
[direct app](https://winhtike-myanmar-phone-number-asr-demo.static.hf.space)

A **static** Space (no server, no Gradio backend — free on Hugging Face): the browser downloads
`audio.int8.onnx` (28.5 MB, cached) from the model repo, runs it with ONNX Runtime Web (WASM,
single thread), and decodes with a JavaScript port of `predict_onnx.py` (same 21 allowed token
ids, token table, `tokens_to_digits()` parser and `09xxxxxxxxx` validator). Recordings and
uploads never leave the device. Source: `space/` (`index.html`, `app.js`, `examples/`).
Measured: ~70–150 ms inference per clip in desktop Chromium; first load ~15–20 s (model download).

### ONNX runtime (no PyTorch)

Four ONNX builds of the **v4** model (opset 17, dynamic time axis) are published in
[🤗 `onnx/`](https://huggingface.co/winhtike/myanmar-phone-number-asr/tree/main/onnx) (the v3 builds
are kept alongside). `predict_onnx.py`
runs any of them with only `onnxruntime`, `numpy` and `soundfile` — no PyTorch, no torchaudio, no
repo modules: the 21-token constrained CTC decoder and the Myanmar phone-number parser are inline in
that single file, and the graph variant (raw audio vs features) is auto-detected from the input name.

| File | Input | Size | Best for |
|---|---|---|---|
| `myanmar_phone_asr_v4.audio.int8.onnx` | raw audio `[1, samples]` | **28.5 MB** | mobile / edge — **recommended**: v4, one file, no feature code |
| `myanmar_phone_asr_v4.audio.onnx` | raw audio `[1, samples]` | 78.2 MB | v4, when you want full fp32 precision |
| `myanmar_phone_asr_v4.int8.onnx` | features `[1, time, 80]` | 27.8 MB | v4, server / desktop with your own log-mel frontend |
| `myanmar_phone_asr_v4.onnx` | features `[1, time, 80]` | 77.5 MB | v4 reference fp32 graph |
| `myanmar_phone_asr_v3*.onnx` | same four variants | same sizes | previous TTS-only model (kept for comparison) |

```bash
# download the recommended single-file build
curl -L -o checkpoints/myanmar_phone_asr_v4.audio.int8.onnx \
  https://huggingface.co/winhtike/myanmar-phone-number-asr/resolve/main/onnx/myanmar_phone_asr_v4.audio.int8.onnx
pip install onnxruntime numpy soundfile        # the only requirements on the target device

python predict_onnx.py clip.wav                # auto-picks the best model present in checkpoints/
python predict_onnx.py a.wav b.mp3 --json      # same JSON keys as predict.py (+ "backend": "onnxruntime")
python predict_onnx.py clip.wav --model path/to/any_of_the_four.onnx
```

```python
from predict_onnx import OnnxPhonePredictor

p = OnnxPhonePredictor()                       # or OnnxPhonePredictor("myanmar_phone_asr_v4.audio.int8.onnx")
res = p.predict_file("clip.wav")
if res["valid"]:
    print(res["phone"], res["confidence"])
```

**Graph contracts** (all: batch 1, `enc_time = ceil(time / 4)`):

- **audio variant** — input `audio` float32 `[batch, samples]`: raw 16 kHz mono waveform in [-1, 1],
  at least 4,800 samples (0.3 s). Log-mel + CMVN are computed **inside the graph** with a fixed
  Conv1d STFT (periodic Hann × cos/sin weights) + mel MatMul + `log(clamp(1e-5))` + CMVN — only
  `Conv / Pad / MatMul / Log` ops, no STFT/DFT op, so it runs on any ONNX Runtime build.
  Outputs: `logits` float32 `[batch, enc_time, 2566]` (raw CTC logits) and `features`
  `[batch, time, 80]` (the normalized log-mel, for debugging).
- **features variant** — input `features` float32 `[batch, time, 80]` (CMVN-normalized log-mel,
  `time` dynamic), output `logits` `[batch, enc_time, 2566]`. The numpy frontend in `predict_onnx.py`
  computes the features (matches torchaudio to ≤ 4.2e-05).

Audio file decoding uses `soundfile` for 16 kHz wav/flac/ogg and falls back to the `ffmpeg` CLI for
mp3/m4a/webm or other sample rates.

**Verification** (`export_onnx.py --full-val`, 2026-12-30; 10 held-out clips for the detailed
checks, all 382 val clips for the split metrics):

| Variant | Size | Features diff vs torchaudio | Logits vs PyTorch | 10 held-out clips | Full val (382) | Same digits as fp32 on val |
|---|---|---|---|---|---|---|
| fp32 features | 77.5 MB | 4.2e-05 | ≤ 3.6e-05, cos 1.000000 | 10/10 identical | **97.91%** (374/382) | — (reference) |
| fp32 audio | 78.2 MB | 1.0e-03 | ≤ 5.6e-04, cos 1.000000 | 10/10 identical | **97.91%** (374/382) | 382/382 |
| int8 features | 27.8 MB | 4.2e-05 | cos 0.999966 (quantized) | 10/10 identical | **97.91%** (374/382) | 382/382 |
| int8 audio | 28.5 MB | 1.0e-03 | cos 0.999977 (quantized) | 10/10 identical | **97.91%** (374/382) | 382/382 |

- fp32 "identical" = same phone number, syllable string, validity and confidences as
  `PhonePredictor` (confidence diff ≤ 5e-05). All four also match the same 374/382 on the full
  val split, ~9–10 ms/clip (inference only, CPU).
- **int8 note:** dynamic quantization (QInt8 weights, per-channel, `MatMul/Gemm` only; the STFT Conv
  and mel MatMul stay fp32). Digits and syllables are identical to fp32 on all 382 val clips, but
  logits and confidences shift slightly (mean confidence up to ±0.04; on the full split a few
  near-tie tokens move more, e.g. `7` variants that map to the same digit) — use an fp32 build if
  you rely on confidence thresholds.
- Only the CPU execution provider was tested (no CoreML / NNAPI / XNNPACK build yet).

Re-export and re-verify after any checkpoint change (`onnx` + `onnxscript` are only needed for the
export step):

```bash
pip install onnx onnxscript onnxruntime
python export_onnx.py                  # -> 4 .onnx files + one .meta.json each
python export_onnx.py --full-val       # + full 382-clip metrics recorded in the .meta.json files
python export_onnx.py --skip-export    # re-verify existing files only
python export_onnx.py --no-int8        # fp32 builds only
```

`export_onnx.py` exits non-zero unless all checks pass: embedded constants in `predict_onnx.py`
match `base_model/vocab.json` + `cmvn.json` + `phone_rules.py`; fp32 builds match torchaudio
features and PyTorch logits within tolerance and decode every verified clip to the identical phone
number, syllable string and confidence; int8 builds must decode every clip to the identical phone
number, syllables and validity. Each `.meta.json` records the SHA-256, graph signature, quantization
settings, checkpoint metrics, per-clip verification numbers and (with `--full-val`) the full-split
metrics.

## Dataset

3,823 synthetic Burmese phone-number clips (16 kHz mono PCM_16 wav, mean 2.98 s), generated
by `generate_tts_dataset.py` with three TTS engines, speed perturbation 0.85–1.35×, light
noise (SNR 20–35 dB) and random gain:

| Batch | Clips | Engines | Purpose |
|---|---|---|---|
| `tts_00000–02999` | 2,423 | edge 1,184 · nara 1,239 | base dataset |
| `howard_00000–00799` | 800 | Howard-0.6B reference voice | natural-voice coverage |
| `rep_00000–00599` | 600 | edge 202 · nara 194 · howard 204 | repetition patterns `လုံး` / `ခါ`, `ဝ`, `နစ်` |

A 577-clip gTTS pilot was generated for the first experiment but is **not** part of the
dataset: its `တစ်`/`နှစ်` label noise caused 6/6 of the v1 errors, so it was dropped from
training and later removed from the published dataset as well.
Metadata manifest: [`data/tts_metadata.csv`](data/tts_metadata.csv) (3,823 rows).
Audio + manifest: [🤗 winhtike/myanmar-phone-number-tts](https://huggingface.co/datasets/winhtike/myanmar-phone-number-tts).
See [DATASET_CARD.md](DATASET_CARD.md).

### Real-voice data collection (v4)

All training audio above is TTS, so real-microphone accuracy is the next gap to close.
`record_real_voices.py` is a local recorder (no model needed) that shows one prompt at a
time — phone digits, the exact spoken syllable guide (`သုည` / `ခွင်` / `လုံး` / `ကိုးဆယ်`
forms) and a reading mode (`ပုံမှန်`, `တိုးတိုး`, `မြန်မြန်`, `ထပ်ဂဏန်း (လုံး/ခါ)`,
`အုပ်စုခွဲ (၃/၄ လုံး)`, `အခေါ်အဝေါ် (ဆယ်/ရာ/ထောင်)`) — records from the mic, converts to
16 kHz mono WAV with ffmpeg and saves `data/real_wavs/<speaker>_<idx>.wav` +
`data/real_metadata.csv`.

Indices `< 120` use the base plan; indices `>= 120` are the **place-value batch**
(`အခေါ်အဝေါ်`): 1–3 chunks read with `ဆယ်` / `ရာ` / `ထောင်` (e.g. `096690800` →
`သုည ကိုး ခြောက် ခြောက် ကိုးဆယ် ရှစ်ရာ`), because the TTS dataset has no place-value
clips at all.

```bash
# recorder UI -> http://127.0.0.1:8766/  (prompts are deterministic; pause/resume any time)
python record_real_voices.py --speaker winhtike --count 200 --test-count 20

# check files + metadata, then measure real-voice accuracy with the ONNX model
python record_real_voices.py --verify
python eval_real.py --split test --show-misses
```

The last `--test-count` prompts of each speaker are marked `split=test` and never used for
training, so `eval_real.py` reports honest real-voice accuracy (exact match, SER, per
pattern) next to the TTS validation numbers. Real recordings are kept local, not published.

**Collected so far:** 200 clips from one speaker (winhtike): batch 1 = 120 clips in 6 styles
(normal / slow / fast / repeat / grouped3 / grouped4), batch 2 = 80 place-value clips
(`အခေါ်အဝေါ် (ဆယ်/ရာ/ထောင်)`). 160 are used for training (136 fit + 24 dev) and 40 are held out
for testing. v3 scored 80.5% exact on these 200 clips (place-value 61.2%); **v4 scores 98.5%
(place-value 98.8%, held-out test 95.0%)**.

## Training

The fine-tune freezes the frontend, Conformer blocks 0–7 and the attention decoder, and
trains blocks 8–11 + encoder norm + CTC head — 6.75M of 23.75M params (28.4%). CTC loss on
CPU, AdamW (lr 1e-4, wd 0.01, 50-step warmup, cosine, grad clip 1.0), batch 16 length-bucketed,
light SpecAugment, 10% stratified validation, model selection by exact phone match.

```bash
# regenerate the dataset (optional)
python generate_tts_dataset.py --num-clips 3000 --seed 42 --workers 3 --no-download

# train (3,823 clips) — ~10 min on M4
python train.py --epochs 25

# evaluate a checkpoint
python train.py --eval-only checkpoints/best.pt

# v4: continue from v3 with real-voice (x4) + place-value TTS — ~15 min on M4
python generate_tts_place.py --num-clips 450 --workers 10     # place-value TTS clips
python train_v4.py --epochs 25 --lr 5e-5 --init-from checkpoints/best.pt
python eval_real.py --model checkpoints/myanmar_phone_asr_v4.audio.int8.onnx
```

| Version | Training data | TTS val exact | Real-voice exact | Best epoch |
|---|---|---|---|---|
| v1 | 3,000 (with gTTS) | 98.00% (n=300) | — | 13 |
| v2 | 2,423 (edge+nara) | 100.00% (n=242) | — | 8 |
| v3 | 3,823 (edge+nara+howard) | 97.91% (n=382) | 80.5% (n=200) / test 77.5% | 14 |
| **v4** | **v3 + 450 place-value TTS + 136 real ×4** | **97.91% (n=382)** | **98.5% (n=200) / test 95.0%** | **1** |

v3's validation set is larger and harder (includes Howard's natural voice and repeat-pattern
clips), so it is the fair TTS benchmark; v2's 100% was on an easier edge/nara-only split. v4
selects its checkpoint by combined exact match on TTS val (382) + TTS place val (45) + real dev
(24); the 40 real test clips are never trained on or used for selection.

## Limitations

- **Carrier words are not supported.** The decoder only emits the 21 digit tokens, so extra
  speech like "ဖုန်းနံပါတ်က ၀၉… ပါ/နော်/ဗျ" is forced into digits and can add spurious ones.
  Ask the caller to read digits only. A mitigation (unconstrained decode + digits-only +
  `09`-anchored window filter + a carrier-phrase batch) is designed but not implemented.
- **No `09` spoken → `INVALID` (`missing_09_prefix`)**. Auto-prepending `09` is a product
  decision and is not implemented.
- **Formal linking forms** (`ဆယ့်` / `ရာ့` / `ထောင့်`, e.g. `ကိုးရာ့ငါးဆယ်`) are not
  handled — only the colloquial suffix rule.
- **Real-voice data is from a single speaker** (the project author; 136 clips, oversampled ×4 in
  v4). Other accents, dialects, genders and noisy environments are still unverified; the TTS
  validation set is unchanged (97.91%, remaining errors are all the Howard voice at 92%).
- **Vocabulary gaps:** `နံပါတ်`, `အစ်ကို`, `ခင်ဗျာ`, `သုည` are not single tokens in the base
  vocab; English "zero" is not supported.
- One real microphone clip flips between `…140` and `…141` because of a final-syllable
  `ဆယ်`/`တစ်` ambiguity.
- **ONNX build:** feature extraction is either inside the graph (raw-audio variants, Conv1d STFT) or
  must be reproduced on the target device (features variants — numpy reference in `predict_onnx.py`).
  Only the CPU execution provider was tested (no CoreML / NNAPI / XNNPACK build yet); int8 is dynamic
  weight quantization only — digits are identical to fp32 on the whole val split but confidences
  shift slightly.

## License

- **Code:** [MIT](LICENSE) © 2026 Win Htike (IT By Win Htike)
- **Model weights:** Apache-2.0 (derivative of `freococo/myanmar_asr`)
- Third-party components and TTS provenance: [NOTICE.md](NOTICE.md)

## Acknowledgements

- [`freococo/myanmar_asr`](https://huggingface.co/freococo/myanmar_asr) — base Conformer-CTC model (Apache-2.0)
- [`aungzaythant/Howard-0.6B`](https://huggingface.co/aungzaythant/Howard-0.6B) — natural Burmese TTS voice (Apache-2.0)
- [Nara Mini v1](https://naraaudio.app) — local Burmese ONNX TTS (Apache-2.0)
- Microsoft Edge TTS voices & Google Translate TTS — used as data-generation tools only

*Made in Myanmar 🇲🇲 — questions and issues are welcome.*

## ☕ Support

This project is free and open source (MIT code, Apache-2.0 weights). If it saves you time,
you can buy me a coffee — totally optional, everything stays free either way:
https://donate-win.netlify.app/
