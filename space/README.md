---
title: Myanmar Phone Number ASR
emoji: 📞
colorFrom: blue
colorTo: green
sdk: static
pinned: false
license: apache-2.0
models:
  - winhtike/myanmar-phone-number-asr
datasets:
  - winhtike/myanmar-phone-number-tts
short_description: Burmese spoken phone number to digits (in-browser ONNX)
---

# 📞 Myanmar Phone Number ASR — voice-to-digits demo

Turn a customer's spoken phone number into digits — **on-device Burmese ASR for
Myanmar businesses**. This is a **static Space**: the whole model runs in your
browser with ONNX Runtime Web (WASM) — no server, no PyTorch, and the audio you
record or upload never leaves your device.

- 🎙️ Press **Record**, say a phone number in Burmese — e.g.
  `သု ည ကိုး တစ် နှစ် သုံး လေး ငါး ခြောက် ခု နှစ် ရှစ် ကိုး` (09xxxxxxxxx) — or upload
  a wav / mp3 / m4a / webm / flac / ogg file.
- Supported spoken forms: single digits (`တစ် … ကိုး`, `သု ည` for 0), `ခု` / `နှစ်` /
  `ခွင်` / `ခွန်` for 7, place-value words (`ဆယ်`, `ရာ`, `ထောင်`), repeat markers
  (`လုံး`, `ခါ`), `ဝ` / `နစ်` for 0 and 7.
- Output: digits (`09xxxxxxxxx`), validity, confidence, syllable tokens.

**Demo only** — speech → digits; no payment/wallet functionality, no login, no data
stored. Not a general-purpose transcriber.

## How it works

```
mic / file -> Web Audio API -> 16 kHz mono float32
           -> ONNX Conformer (audio.int8.onnx, 28.5 MB, WASM)  [log-mel + CMVN inside the graph]
           -> 21-token constrained CTC decoding -> Myanmar phone parser -> digits
```

- Model: [`winhtike/myanmar-phone-number-asr`](https://huggingface.co/winhtike/myanmar-phone-number-asr)
  (`onnx/myanmar_phone_asr_v3.audio.int8.onnx`, fine-tuned from `freococo/myanmar_asr`, Apache-2.0)
  — 97.91% exact on the held-out validation split (374/382).
- Browser runtime: ONNX Runtime Web 1.31.1 (WASM, single thread) from jsDelivr;
  `app.js` is a JS port of [`predict_onnx.py`](https://github.com/kowinhtike/myanmar-phone-number-asr/blob/main/predict_onnx.py)
  (same allowed token ids, token table, `tokens_to_digits()` parser and validator).
- Dataset: [`winhtike/myanmar-phone-number-tts`](https://huggingface.co/datasets/winhtike/myanmar-phone-number-tts)
  — 3,823 synthetic Burmese clips.
- Code: [`kowinhtike/myanmar-phone-number-asr`](https://github.com/kowinhtike/myanmar-phone-number-asr) (MIT).

## Notes & limitations

- First visit downloads the 28.5 MB model once (progress bar shown); after that it
  is cached by the browser. Inference takes roughly 0.1–0.5 s per clip on a laptop
  (CPU, single-threaded WASM), longer on phones.
- Synthetic-TTS training data; best with clear speech. Rare final-syllable
  `ဆယ်`/`တစ်` ambiguity can flip the last digit.
- Runs in current Chrome / Edge / Firefox / Safari. Microphone requires HTTPS
  (this Space is HTTPS).
