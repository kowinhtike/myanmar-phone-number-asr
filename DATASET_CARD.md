---
license: apache-2.0
language:
- my
task_categories:
- automatic-speech-recognition
- text-to-speech
size_categories:
- 1K<n<10K
tags:
- burmese
- myanmar
- phone-number
- tts
- synthetic
- asr
- conformer
- ctc
---

# myanmar-phone-number-tts

**3,823 synthetic Burmese phone-number utterances** (16 kHz mono PCM_16 wav) for training and
evaluating spoken Myanmar mobile-number recognition (`09xxxxxxxxx`).

Companion dataset of the model
[`winhtike/myanmar-phone-number-asr`](https://huggingface.co/winhtike/myanmar-phone-number-asr)
and the code at [github.com/kowinhtike/myanmar-phone-number-asr](https://github.com/kowinhtike/myanmar-phone-number-asr).

**Links:** [GitHub (generator + training code)](https://github.com/kowinhtike/myanmar-phone-number-asr) · [🤗 Model](https://huggingface.co/winhtike/myanmar-phone-number-asr)

## Dataset summary

| | |
|---|---|
| Clips | **3,823** wav files + `tts_metadata.csv` manifest |
| Audio | 16 kHz, mono, PCM_16; mean 2.98 s (1.45–6.93 s) |
| Content | A random 11-digit Myanmar mobile number (`09` + 9 digits) spoken in Burmese |
| Text labels | `phone` (digits), `syllables` (exact Burmese syllable tokens as spoken) |
| Generation | 3 TTS engines (edge-tts, Nara Mini, Howard-0.6B), speed 0.85–1.35× (ffmpeg atempo), noise SNR 20–35 dB, gain 0.6–1.0 |
| Seed | deterministic plan (`--seed 42` for `tts_`, `777` for `howard_`, `2027` for `rep_`) |
| Language | Burmese (`my`) |
| License | Apache-2.0 (see provenance note below) |

## Splits / batches

| Batch | IDs | Clips | Engines (clips) | Notes |
|---|---|---|---|---|
| base | `tts_00000`–`tts_02999` | 2,423 | edge 1,184 · nara 1,239 | main set |
| howard | `howard_00000`–`howard_00799` | 800 | Howard-0.6B 800 (reference voice) | natural-voice coverage |
| repeat | `rep_00000`–`rep_00599` | 600 | edge 202 · nara 194 · howard 204 | every clip contains a repetition run (2–5 equal digits) → `… လုံး` / `… ခါ`; `ခါ` 170 clips, `ဝ` in 244, `နစ်` in 99 |

Total by engine: **nara 1,433 · edge 1,386 · howard 1,004** (3,823 clips).

**gTTS subset removed (2026-12-30).** 577 gTTS clips were generated for the first experiment
but are not part of this dataset: their `တစ်` / `နှစ်` pronunciation caused label noise
(6/6 errors in model v1) and they were never used for training. All 577 wavs and their
manifest rows were deleted from this repository.

## Spoken styles covered

- **Digit-by-digit** Burmese syllables: `သု ည` (0), `တစ်` (1), `နှစ်` (2), `သုံး` (3),
  `လေး` (4), `ငါး` (5), `ခြောက်` (6), `ခု နှစ်` (7), `ရှစ်` (8), `ကိုး` (9).
- **7 variants** (35% of 7s): `ခွင်` (25.7%) · `ခွန်` (9.8%) · `ခု နှစ်` (64.5%);
  the `rep_` batch also contains formal `ခု နစ်`.
- **0 as `ဝ`** (in `rep_`, 244 clips) as well as `သု ည`.
- **Colloquial place suffixes**: `ဆယ်` (×10), `ရာ` (×100), `ထောင်` (×1000) — e.g.
  `ကိုးငါးဆယ်` = `950`, `နှစ်ရာ` = `200`, `ကိုးထောင်` = `9000`.
- **Repetition**: `ငါးနှစ်လုံး` = `55`, `ကိုးသုံးလုံး` = `999`, `သုညသုံးလုံး` = `000`,
  `ခြောက်လေးလုံး` = `6666`, `သုံးငါးလုံး` = `33333`, `ကိုးသုံးခါ` = `999`
  (marker `လုံး` or `ခါ`, count 2–5 in this batch).

## Files

```
tts_metadata.csv          one row per clip
tts_wavs/<id>.wav         audio (16 kHz mono PCM_16)
```

`tts_metadata.csv` columns:

| Column | Meaning |
|---|---|
| `id` | clip id (`tts_00000`, `howard_00000`, `rep_00000`, …) |
| `wav` | relative path `data/tts_wavs/<id>.wav` in the source project; on Hugging Face the same file is `tts_wavs/<id>.wav` (strip the `data/` prefix) |
| `phone` | ground-truth digits (11 digits, starts with `09`) |
| `syllables` | Burmese syllable tokens exactly as synthesized (space-separated) |
| `engine` | `edge` · `nara` · `howard` |
| `voice` | `my-MM-NilarNeural` / `my-MM-ThihaNeural` · `shoon` / `thazin` / `ko-banyar` / `htet-myat` · `reference` (Howard) |
| `tts_rate` | edge-tts rate (e.g. `-10%`), empty for other engines |
| `speed` | atempo factor applied (0.85–1.35) |
| `snr_db` | added Gaussian noise level (20–35 dB) |
| `duration_s` | final clip duration in seconds |

## How it was generated

`generate_tts_dataset.py` from the GitHub repository. TTS text → temp wav → ffmpeg `atempo`
→ add noise + random gain → 16 kHz mono PCM_16. Plan is deterministic from the seed and the
generator is resume-safe (rows are flushed per clip).

| Engine | Model | Voices | License |
|---|---|---|---|
| edge | Microsoft Edge TTS (`edge-tts` 7.4.3) | `my-MM-NilarNeural`, `my-MM-ThihaNeural`, rate −10%…+35% | tool GPL-3.0; voice output subject to Microsoft terms |
| nara | [Nara Mini v1](https://naraaudio.app) local ONNX | `shoon`, `thazin`, `ko-banyar`, `htet-myat` | Apache-2.0 |
| howard | [aungzaythant/Howard-0.6B](https://huggingface.co/aungzaythant/Howard-0.6B) local MLX, zero-shot clone | `reference` voice | Apache-2.0 |

> gTTS (Google Translate TTS) was used only for the 577-clip pilot that is no longer part of this dataset — see the note above.

## Intended use

- Training / evaluating Burmese phone-number ASR and constrained CTC decoding.
- Testing digit normalization rules (variants, place values, repetition).

**Out of scope:** general Burmese speech, speaker recognition, real personal data. No real
human recordings are included — all audio is machine-generated from randomly chosen numbers.

## Limitations

- Synthetic speech only: prosody, background noise, accents and microphone characteristics of
  real speakers are not represented (the Howard voice is the closest to natural).
- No carrier words ("ဖုန်းနံပါတ်… ပါ/နော်") and no formal linking forms (`ဆယ့်`/`ရာ့`/`ထောင့်`).
- Repetition count in the `rep_` batch is limited to 2–5; place suffixes are limited to
  `ဆယ်`/`ရာ`/`ထောင်`.
- edge-tts outputs depend on a third-party service; re-generation may not be bit-identical.

## Provenance & license note

Annotations and the nara/howard subsets are Apache-2.0-compatible. The `edge` subset was
generated with Microsoft Edge TTS; review Microsoft's terms before redistributing or using
it commercially. The gTTS pilot clips were removed from this dataset on 2026-12-30 and are
not redistributed here.

## Citation

```bibtex
@misc{winhtike2026myanmarphonenumbertts,
  title  = {myanmar-phone-number-tts: synthetic Burmese phone-number speech dataset},
  author = {Win Htike},
  year   = {2026},
  url    = {https://huggingface.co/datasets/winhtike/myanmar-phone-number-tts}
}
```
