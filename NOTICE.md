# NOTICE — third-party components & licenses

`myanmar-phone-number-asr` builds on the following open-source works. All model
weights used for training are Apache-2.0.

## License split

- **Source code** in this repository (`*.py`, `web/index.html`): MIT — see `LICENSE`.
- **Fine-tuned model weights** (`checkpoints/best.pt`, published on Hugging Face): Apache-2.0,
  because they are a derivative of `freococo/myanmar_asr` (Apache-2.0). The exported ONNX graphs
  (`onnx/*.onnx` on Hugging Face — fp32 and int8 variants) contain the same weights and are
  Apache-2.0 as well.

## Base ASR model

- **freococo/myanmar_asr** — https://huggingface.co/freococo/myanmar_asr
  - License: Apache-2.0
  - Conformer-CTC (23.75M params), 12-layer encoder, 4 heads, 256 d_model, vocab 2,566.
  - Used as the starting checkpoint; the fine-tuned weights in `checkpoints/best.pt`
    (and the published Hugging Face model) are a derivative of this model and remain
    under Apache-2.0.
  - The architecture code in `base_model/` (`model.py`, `vocab.json`, `cmvn.json`,
    `preprocessor_config.json`, `config.json`) is copied from this model.

## Text-to-speech engines used to build the synthetic dataset

| Engine | Source | License | Notes |
|---|---|---|---|
| **edge-tts** | https://github.com/rany2/edge-tts (Microsoft Edge voices `my-MM-NilarNeural`, `my-MM-ThihaNeural`) | GPL-3.0 (tool); voice output subject to Microsoft's terms | Used as a generation tool only — not vendored. Output audio is not part of the code license. |
| **gTTS** | https://github.com/pndurette/gTTS (Google Translate TTS) | LGPL-3.0 (tool); output subject to Google's terms | 577 clips were generated for the v1 pilot; they were excluded from training and **removed from the dataset** (local + Hugging Face) on 2026-12-30. Not redistributed. |
| **Nara Mini v1** | https://naraaudio.app — `models/nara-mini-v1/` (Apache-2.0, see its `LICENSE` / `NOTICE`) | Apache-2.0 | Local ONNX TTS, 4 Burmese voices (shoon, thazin, ko-banyar, htet-myat). Adapted from Kokoro-82M (hexgrad, Apache-2.0) and VoxCPM2 (OpenBMB, Apache-2.0). |
| **Howard-0.6B** | https://huggingface.co/aungzaythant/Howard-0.6B — `models/howard-0.6b/` | Apache-2.0 | Local MLX TTS (Apple Silicon), zero-shot voice clone with `assets/voice-reference.wav`; wrapper `howard_tts.py`. |

## Runtime libraries

- PyTorch / torchaudio (BSD-3-Clause), NumPy (BSD-3-Clause), SciPy (BSD-3-Clause),
  soundfile / libsndfile (BSD-3-Clause / LGPL-2.1), safetensors (Apache-2.0).
- mlx / mlx-audio (MIT) — Apple Silicon only, optional, needed for Howard TTS.
- onnxruntime (MIT) — standalone ONNX inference (`predict_onnx.py`) and Nara Mini TTS.
- onnx (Apache-2.0) + onnxscript (MIT) — export-time only (`export_onnx.py`), not redistributed.
- ffmpeg (system binary; LGPL/GPL depending on build) — audio decode / atempo.

## Assets

- `docs/demo.png` — screenshot of this project's own web demo UI (taken by the author).

## What is NOT included in this repository

- No real human voice recordings are published (Phase 3 was never recorded).
- No scraped or third-party audio other than the synthetic TTS clips listed above.
- No payment, wallet or transaction functionality: this project only converts speech to digits
  and is not affiliated with or endorsed by any payment or wallet provider.
