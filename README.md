# VoxLab

**Local, free, open-source AI voice lab.** Write a dialogue in a text file,
give each character a voice, pick a sound style, get a WAV — all on your own
machine.

```bash
voxlab generate examples/dialogue.txt --preset arcade_80s
```

```text
[OPERATOR]
¿Me recibes?

[COMPUTER]
AFIRMATIVO.

[OPERATOR]
Inicia protocolo.

[COMPUTER]
PROTOCOLO INICIADO.
```

→ `output/dialogue.wav`: two characters, two voices, 1980s arcade speech chip.
Swap `--preset arcade_80s` for `--preset clean` and the same engine gives you
natural narration instead.

Built for game NPCs, audiobooks, podcasts, radio plays, demos, sci-fi and
cyberpunk ship computers, and anything else that needs voices. The retro
aesthetics are **audio presets**, not a limitation of the engine.

---

## Contents

1. [What VoxLab is](#what-voxlab-is)
2. [Features](#features)
3. [Architecture](#architecture)
4. [Installation](#installation)
5. [Downloading the model](#downloading-the-model)
6. [First example](#first-example)
7. [Dialogue format](#dialogue-format)
8. [Voices](#voices)
9. [Voice cloning](#voice-cloning)
   - [Voice styles (moods)](#voice-styles-moods)
   - [Basque (euskara)](#basque-euskara)
10. [Presets](#presets)
11. [Arcade 80s](#arcade-80s)
12. [Offline use and privacy](#offline-use-and-privacy)
13. [Hardware requirements](#hardware-requirements)
14. [Disk space](#disk-space)
15. [Limitations](#limitations)
16. [Model licences](#model-licences)
17. [Roadmap](#roadmap)

---

## What VoxLab is

A small command-line tool that turns multi-character scripts into finished
audio. It combines:

- **one** high-quality, lightweight neural TTS model
  ([Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)), chosen after
  comparing current open models — see [`MODEL_SELECTION.md`](MODEL_SELECTION.md);
- a **voice system** that maps characters to voices;
- an **audio processing** chain (EQ, compression, bit-crushing, reverb…)
  configured with simple YAML presets.

The TTS model produces a clean, natural voice; style comes afterwards from
audio processing. That keeps the speech intelligible and lets one engine cover
everything from audiobooks to 8-bit robots.

It is deliberately not a giant wrapper around every TTS model.

## Features

- 🗣️ Multi-character dialogues from plain text files
- 🎭 50+ built-in voices, voice **blending** and custom voice profiles
- 🌍 Spanish (Spain, Latin America, Río de la Plata), English (US/UK), French, Italian, Portuguese and Hindi — plus **Basque** (HiTZ voices, via Docker)
- 🎛️ Seven presets: `clean`, `radio`, `arcade_80s`, `crt_terminal`, `cyberpunk`, `sci_fi`, `fantasy_rpg` — and your own
- 🎚️ Per-line parameters: speed, pitch, volume, pause, language
- 💾 WAV export, 48 kHz / 24-bit by default (44.1 kHz and 16-bit available)
- 🔒 100 % local inference once the model is downloaded; no cloud APIs
- ⚡ ~4× faster than real time on a laptop CPU, no GPU needed
- 📦 ~0.6 GB total footprint, no PyTorch
- 🧬 Optional **voice cloning** from a 10–30 s recording (Qwen3-TTS on the Apple Silicon GPU), mixed freely with built-in voices
- 🧩 Pluggable TTS backends

## Architecture

```text
TXT dialogue ─▶ Dialogue parser ─▶ Voice assignment ─▶ TTS backend ─▶ Per-line FX ─▶ Mixer ─▶ Preset ─▶ WAV
               voxlab.dialogue    voxlab.voices       voxlab.tts      (pitch, volume)  voxlab.audio
```

```text
src/voxlab/
├── cli.py            # argument parsing only
├── config.py         # config.yaml loading and validation
├── pipeline.py       # orchestrates the steps above (plan → render → export)
├── benchmark.py      # `voxlab benchmark`
├── storage.py        # model cache size and `voxlab clean`
├── dialogue/         # parser + data models
├── voices/           # voice profiles, casting, built-in voices
├── tts/
│   ├── base.py       # TTSBackend interface + capabilities
│   ├── factory.py    # backend registry (`tts.backend`, `tts.clone_backend`)
│   ├── kokoro.py     # Kokoro-82M on ONNX Runtime (default)
│   ├── qwen.py       # Qwen3-TTS 0.6B on MLX (optional, voice cloning)
│   ├── ahotts.py     # HiTZ Basque voices (aHoTTS in Docker, optional)
│   └── styletts2.py  # HiTZ emotional Basque voices (StyleTTS2, optional)
└── audio/
    ├── effects.py    # effect functions (filters, compressor, bitcrush, reverb…)
    ├── presets.py    # YAML presets → effect chains
    ├── mixer.py      # joins lines with gaps
    └── export.py     # resampling, dithering, WAV writing
```

The pipeline talks only to the abstract `TTSBackend`. Each backend declares its
**capabilities** — languages, voice cloning, parameters it handles natively —
and VoxLab adapts: unsupported parameters are emulated in post-processing
(`pitch`, `volume`, `pause`) or ignored with a warning. Voices with a
reference clip are routed to the clone backend when the main one cannot clone,
and lines in a language the main backend lacks (e.g. `eu`) go to an installed
backend that speaks it, so a single dialogue can mix built-in, cloned and
Basque voices.

**Adding a backend** (e.g. Chatterbox, F5-TTS, XTTS, CosyVoice) means writing
one `TTSBackend` subclass and one registry entry in `tts/factory.py`. Dialogue,
voices, audio and CLI code stay untouched.

## Installation

Requires **Python 3.10–3.13** (3.12 recommended) on Linux, macOS or Windows.
No GPU, PyTorch or system packages needed — the phonemiser (espeak-ng) ships as
a Python wheel.

```bash
git clone https://github.com/franrolotti/VoxLab.git
cd VoxLab
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
```

With [uv](https://docs.astral.sh/uv/):

```bash
uv venv -p 3.12 && uv pip install -e .
```

For development: `pip install -e ".[dev]"`, then `pytest` and `ruff check .`.

Voice cloning (Apple Silicon Macs, adds ~2.4 GB model + ~260 MB of packages):

```bash
pip install -e ".[clone]"
```

## Downloading the model

```bash
voxlab models --download
```

This fetches Kokoro-82M (ONNX, ~355 MB) from Hugging Face into
`~/.cache/voxlab` — never into the repository. If you skip this step, the
model is downloaded automatically the first time you generate audio
(disable with `storage.auto_download: false`).

```bash
voxlab models   # backend, model, licence, size, status and disk usage
```

A smaller model is available if disk space matters more than speed (on CPU the
quantised variants are smaller but *slower* than fp32):

```yaml
# config.yaml
tts:
  options:
    variant: q8f16   # fp32 (default, 326 MB) | fp16 | q8 | q8f16 (86 MB)
```

## First example

```bash
voxlab generate examples/dialogue.txt --preset arcade_80s
voxlab generate examples/dialogue.txt --preset clean
voxlab generate examples/dialogue.txt --preset cyberpunk --output output/demo.wav
voxlab generate examples/dialogue.txt --voice OPERATOR=deep --sample-rate 44100 --bit-depth 16
voxlab generate examples/dialogue.txt --dry-run      # show who says what, no synthesis
```

Other commands:

```bash
voxlab voices              # voice profiles
voxlab voices --speakers   # the model's built-in speakers
voxlab presets             # audio presets
voxlab models              # backends and model status
voxlab benchmark           # speed and memory on this machine
voxlab clean               # delete downloaded models
voxlab --help
voxlab generate --help
```

## Dialogue format

```text
# Lines starting with '#' are comments.

[OPERATOR]
¿Me recibes?

[COMPUTER|speed=0.9|pitch=-2]
AFIRMATIVO.
Iniciando secuencia.        <- consecutive lines join into one utterance

[NARRATOR|lang=en|pause=1200]
Meanwhile, on the bridge...
```

- `[SPEAKER]` starts a block; every non-empty line until the next header is
  what that speaker says.
- Optional parameters follow `|` as `key=value`:

| Parameter | Range | Implemented by | Meaning |
|---|---|---|---|
| `speed` | 0.5–2.0 | model (Kokoro) | speaking rate |
| `pitch` | -12–12 | VoxLab | semitones up/down |
| `volume` | -30–12 | VoxLab | gain in dB |
| `pause` | 0–10000 | VoxLab | silence after the line, in ms (default `audio.gap_ms`) |
| `lang` | e.g. `es`, `es-ar`, `en`, `en-gb` | model | language/dialect of the line |

### Spanish variants

| Code | Variant | Pronunciation |
|---|---|---|
| `es` / `es-es` | Spain | *distinción* (`cielo` → /θ/), lateral `ll` |
| `es-419` (`es-mx`) | Latin America | *seseo* (`cielo` → /s/), *yeísmo* |
| `es-ar` (`es-uy`) | Río de la Plata | *seseo* + *sheísmo* (`calle`, `yo` → /ʃ/) |

Set it per line (`[CRONISTA|lang=es-ar]`), per voice (`language: es-ar`), per
run (`--language es-ar`) or globally (`tts.language: es-ar`). The variants
change **pronunciation**; intonation still comes from the model's Spanish
voices, so the rioplatense melody is only approximated. Write *voseo*
directly in the text (`vos querés`).

Parameters a backend does not support are ignored with a warning. A text file
**without any header** is read as narration, one utterance per paragraph.

Errors point at the offending line (`line 12 [COMPUTER]: parameter 'speed'
must be between 0.5 and 2`), and everything is validated before the model is
loaded.

## Voices

A **voice** is a profile describing how a character sounds. Speakers map to
voices in this order:

1. `--voice SPEAKER=voice` on the command line
2. the `cast:` section of `config.yaml`
3. a voice with the same name as the speaker (`OPERATOR` → `operator`)
4. `voice.default` (with a warning), or an error with `--strict` / `voice.strict: true`

### Each character speaks its own language

Give characters a default language once and they keep it for every line — no
need to pass `--language` or tag lines:

```yaml
# config.yaml
cast:
  CRONISTA: {voice: male, language: es-ar}
  JOHN: {voice: operator, language: en}
  MADRILEÑA: {voice: female, language: es-es}
```

or in a voice profile (`language: es-ar` in `voices/<name>/voice.yaml`).
The language of a line is chosen in this order: `lang=` on the line >
character (cast) or voice language > `--language` > `tts.language`.

Built-in voices: `default`, `narrator`, `operator`, `computer`, `female`,
`male`, `deep`. Each one picks a suitable speaker for Spanish and English.

Create your own in `voices/<name>/voice.yaml` (user voices override built-ins
with the same name):

```yaml
# voices/captain/voice.yaml
description: Grizzled starship captain
speaker:
  kokoro: {es: em_santa, en: am_onyx}   # per backend, per language
# speaker: em_alex:0.6,em_santa:0.4    # or a blend of built-in speakers
language: es
params: {speed: 0.95, pitch: -1}
preset: radio                          # optional: always process this voice
```

Or from the command line:

```bash
voxlab voices add captain --speaker "em_alex:0.6,em_santa:0.4" --language es
voxlab voices --speakers               # list speaker ids to use/blend
```

The `pitch` control resamples the audio (and asks the model for the inverse
tempo change so speed is preserved). It is artefact-free but moves formants
with the pitch, so large shifts sound less natural — ideal for robots and
computers, use ±1–3 semitones for human characters.

## Voice cloning

Clone a voice from a short recording and use it like any other voice. Cloning
runs **Qwen3-TTS 0.6B** (Apache-2.0) on the Mac GPU through
[MLX](https://github.com/ml-explore/mlx); it copies timbre *and accent*
(a Rioplatense recording gives Rioplatense speech, *sheísmo* included).

**1. Install the extra** (Apple Silicon only for now):

```bash
pip install -e ".[clone]"
voxlab models --download --backend qwen     # ~2.4 GB, once
```

**2. Record 10–30 s** of natural speech in a quiet room (QuickTime → New Audio
Recording works). Convert to WAV:

```bash
afconvert -f WAVE -d LEI16@24000 recording.m4a recording.wav
```

**3. Create the voice with the exact transcript** of what you said:

```bash
voxlab voices add fran --reference recording.wav --language es-ar \
  --reference-text "Che, ¿vos te acordás de la calle donde vivía mi abuela? ..."
```

This creates `voices/fran/` (git-ignored) with `reference.wav`,
`reference.txt` and `voice.yaml`. The transcript is optional but makes cloning
noticeably more accurate.

**4. Use it.** A speaker named `FRAN` picks it up automatically, or map it in
`cast:`. Cloned and built-in voices can share a dialogue: VoxLab sends cloned
voices to Qwen3-TTS and the rest to Kokoro.

```bash
voxlab generate examples/dialogue.txt --voice OPERATOR=fran --dry-run   # BACKEND column shows qwen
voxlab generate examples/dialogue.txt --voice OPERATOR=fran
```

Speed on an Apple M4: ~1.2× real time for long lines, ~2.5 s per short line
(RTF 1.7 overall) — slower than Kokoro, but fine for scripts. Shorter
references (8–12 s) are faster, since the clip is part of every prompt.
`speed` is not supported by this backend (ignored with a warning); `pitch`,
`volume` and `pause` work. Set `tts.clone_backend: none` to disable routing.

Only clone voices you have permission to use.

### Better references

`voxlab voices add` cleans every recording before saving it as
`reference.wav`: it decodes M4A/WebM/MP3 (via ffmpeg or `afconvert`), converts
to mono 24 kHz, trims the silence at both ends, removes low rumble, normalises
the level and warns about clipping or clips that are too short or too long.
Pass several `--reference` takes to join them into one reference; without
`--reference-text`, the transcript is read from the `.txt` next to each take.
`--raw` copies a single clip untouched.

The clone copies *everything* in the reference, so the recording matters more
than any setting: a quiet room, 10–20 s, no music, mouth ~20 cm from the mic,
and spoken the way you want the voice to sound.

### Voice styles (moods)

The cloning model has no "speak angrily" switch: it reproduces the energy,
tempo and mood of the reference. So a voice gets **styles** — the same person
recorded in different moods:

```bash
voxlab voices add fran --style agil      --reference agil.m4a      --reference-text "..."
voxlab voices add fran --style divertido --reference risas1.wav --reference risas2.wav
voxlab voices add fran --style enojado   --reference enojado.wav   --param temperature=1.0
voxlab say fran:enojado "¡Te dije que no toques eso!"      # quick test -> output/say_fran_enojado.wav
```

Each style lives in `voices/fran/styles/<style>/` (`reference.wav`,
`reference.txt`, optional `style.yaml`) and overrides only what it sets;
everything else (language, params, preset) comes from the voice. A style
without its own clip just changes parameters, e.g. a quicker delivery with
shorter pauses. Styles can also be written inline:

```yaml
# voices/fran/voice.yaml
reference: reference.wav
language: es-ar
styles:
  agil: {params: {pause: 120, temperature: 1.0}}   # same clip, snappier
```

Use a style per line, per character, or from the command line:

```text
[FRAN]
Bueno, a ver qué pasó acá.

[FRAN|style=enojado]
¿¡Quién se comió mi alfajor!?
```

```yaml
cast:
  FRAN_FURIOSO: {voice: fran, style: enojado}   # or simply: fran:enojado
```

```bash
voxlab generate escena.txt --voice NARRADOR=fran:divertido
```

`temperature` (default 0.9) makes the clone more varied and expressive when
raised (1.0–1.1) and steadier when lowered (0.7). Styles work for every voice,
not just cloned ones (e.g. a Kokoro voice with a `pitch`/`speed` style).

## Basque (euskara)

Lines in Basque (`lang=eu`) are spoken by the two studio voices of
[HiTZ / Aholab](https://github.com/hitz-zentroa/aHoTTS) (UPV/EHU):
**`antton`** (male) and **`maider`** (female), VITS models with HiTZ's Basque
text front end. That engine only exists as a Linux x86-64 binary, so VoxLab
runs it in a small throwaway container (no network, files mounted read-only).
Kokoro and Qwen3-TTS do not speak Basque.

**Requirements:** Docker running (Docker Desktop or colima). Nothing else to
install. The engine and voices (~245 MB) are downloaded to `~/.cache/voxlab/ahotts`
on first use, checksum-verified; Docker keeps a ~120 MB Debian image.

```bash
voxlab models --download --backend ahotts     # optional: fetch everything now
```

```text
[AITONA|lang=eu]
Kaixo, txikiak. Etorri hona, sutondora.
```

Map characters to the voices in a profile and every line of theirs is Basque:

```yaml
# voices/aitona/voice.yaml
speaker: {ahotts: antton}
language: eu
params: {pitch: -2.5, pause: 550}   # older, slower
```

Built-in voices also work in Basque: `female` / `computer` → maider,
`male` / `narrator` / `operator` / `deep` → antton.

Tips: write numbers and acronyms as words; the engine reads ISO-8859-1, so
emoji and other non-Latin characters are rejected (typographic quotes, dashes
and `…` are converted). There is no `speed` control; `pitch` (varispeed) makes
a voice younger and quicker (`+2…+3`) or older and slower (`-2…-3`). Speech is
sampled, so the same line sounds slightly different on every run.
Speed on an Apple M4: ~2× real time under x86 emulation (~2 s per line).

### Emotional Basque voices

For livelier characters install the `emotion` extra. VoxLab then uses
[HiTZ/StyleTTS2-eu_emo](https://huggingface.co/HiTZ/StyleTTS2-eu_emo)
(Apache-2.0): the same Antton and Maider, with **neutral, happy and sad**
delivery, running on PyTorch (Apple GPU or CPU). Basque lines go to it
automatically when it is installed; Docker is still needed for the phonemiser.

```bash
pip install -e ".[emotion]"                    # PyTorch etc., ~0.65 GB
voxlab models --download --backend styletts2   # 2.1 GB download, kept as ~0.3 GB
```

```text
[MUTILA|emotion=poz|intensity=0.85]
Basajaun, lagunduko didazu?
```

| Parameter | Values | Meaning |
|---|---|---|
| `emotion` | `neu` (neutral), `poz` (happy), `tri` (sad) | delivery style (English/Spanish names also accepted) |
| `intensity` | 0–1 (default 0.8) | how strongly the emotion comes through |
| `speed` | 0.5–2.0 | speaking rate (so `pitch` no longer changes tempo) |
| `seed` | integer | another take of the same line |

Put them in a voice profile (`params: {emotion: poz, intensity: 0.6}`) or on a
line. Speed on an Apple M4: ~1.5 s per line after a ~6 s model load.

## Presets

Presets are YAML effect chains in [`presets/`](presets/). They run on the
final mix at the output sample rate.

| Preset | Sound |
|---|---|
| `clean` | Natural voice. Rumble filter, gentle leveling, normalisation. Nothing else. |
| `radio` | Two-way radio: 300–3400 Hz band, presence boost, compression, light saturation and hiss. |
| `arcade_80s` | 8-bit / 11 kHz speech chip through a small cabinet speaker. |
| `crt_terminal` | Terminal speaker, partial bit reduction, faint 15.7 kHz CRT whine. |
| `cyberpunk` | Grit, chorus, heavy compression, slap delay and a neon-city space. |
| `sci_fi` | Ring-modulated starship computer with doubling and a large hall. |
| `fantasy_rpg` | Warm, gentle adventure-game voice: soft 16-bit grain, rounded highs, shimmer, glade reverb. |

The first six were checked with automatic speech recognition: every line of the
example dialogue stays intelligible (priority: **intelligible > aesthetic >
extreme effects**).

Make your own by copying one into `presets/` (or any folder listed in
`preset.dirs`) and editing it; a user preset with a built-in name overrides
it. You can also pass a path: `--preset my/preset.yaml`.

```yaml
name: walkie_talkie
description: Cheap handheld radio
chain:
  - effect: bandpass
    low_hz: 500
    high_hz: 3000
  - effect: saturation
    drive: 3
    mix: 0.6
  - effect: noise
    level_db: -40
    color: white
  - effect: normalize
    peak_db: -1
```

Available effects: `gain`, `normalize`, `compressor`, `highpass`, `lowpass`,
`bandpass`, `peaking_eq`, `saturation`, `bitcrush`, `ring_mod`, `noise`,
`tone`, `chorus`, `delay`, `reverb`. Parameters are validated when the preset
is loaded; add `enabled: false` to a step to bypass it. See
[`src/voxlab/audio/effects.py`](src/voxlab/audio/effects.py) for parameters
and defaults.

A voice profile can also have its own `preset:` — e.g. only the `COMPUTER`
sounds like a CRT while the operator stays clean.

## Arcade 80s

Sampled speech in 1980s arcade cabinets and home computers came out of 8-bit
DACs at low sample rates through small, band-limited speakers. `arcade_80s`
recreates that chain:

1. **High-pass 180 Hz** — tiny speakers have no low end.
2. **+4 dB presence at 2.5 kHz** before degrading, so consonants survive.
3. **Compression** — keeps quiet syllables above the quantisation noise.
4. **Bitcrush: 8 bits, 11 025 Hz sample-and-hold** — the core of the sound:
   quantisation grain plus the metallic aliasing of low-rate playback.
5. **Low-pass 6.5 kHz** — the cabinet speaker.
6. **Light saturation** — an overdriven amplifier.
7. **Very small reverb (8 % wet)** — the cabinet box.
8. **Normalise to -1 dBFS.**

It sounds great on the `computer` voice (lowered, slightly slower female
voice). For a harsher chip, lower `bits` to 6 or `downsample_hz` to 8000 in a
copy of the preset.

## Offline use and privacy

- After the model download, generation runs **entirely on your machine**.
  Text, audio, voices and reference clips are never sent anywhere.
- VoxLab disables Hugging Face telemetry and, once the model is cached, sets
  the Hub to offline mode for the rest of the process
  (`privacy.offline: true`).
- The model is pinned to a specific revision; VoxLab checks the local cache
  first and does not contact the network when the files are present.
- The only network access is installing Python packages and the one-time
  model download (`voxlab models --download`). To prepare an air-gapped
  machine, copy `~/.cache/voxlab` from a machine that has downloaded it.

## Hardware requirements

| | Minimum | Measured (Apple M4) |
|---|---|---|
| CPU | any 64-bit x86-64 / ARM64 CPU | RTF 0.27 (3.8× real time) |
| RAM | 2 GB free | ~0.9 GB peak |
| GPU | not needed | not used |
| Voice cloning | Apple Silicon Mac, 8 GB RAM | RTF 1.7 on the GPU, ~2.7 GB peak |

An NVIDIA GPU can be used with `pip install onnxruntime-gpu` and
`tts.device: cuda`, but Kokoro is fast enough on CPU that it is rarely worth
it. See [`benchmarks/`](benchmarks/README.md) and run `voxlab benchmark` on
your machine.

## Disk space

| Item | Size |
|---|---|
| VoxLab + Python dependencies (onnxruntime, numpy, scipy, …) | ~230 MB |
| Kokoro-82M fp32 model + 54 voices (`~/.cache/voxlab`) | ~365 MB |
| **Total** | **~0.6 GB** (budget: 5 GB) |
| Optional: `[clone]` packages (MLX, mlx-audio, transformers) | ~260 MB |
| Optional: Qwen3-TTS 0.6B bf16 model | ~2.4 GB |
| Optional: Basque engine + 2 voices (+ ~120 MB Docker image) | ~245 MB |
| Optional: emotional Basque voices (StyleTTS2 fp16 weights) + `[emotion]` packages | ~0.3 GB + ~0.65 GB |
| **Total with cloning** | **~3.3 GB** |

With `variant: q8f16` the model shrinks to ~115 MB (slower on CPU). Output WAVs are ~8.6 MB
per minute at 48 kHz / 24-bit mono.

```bash
voxlab models            # shows the model directory size
voxlab clean --dry-run   # what would be deleted
voxlab clean             # delete ~/.cache/voxlab (asks first; -y to skip)
```

`voxlab clean` only touches `storage.model_dir`; it refuses to delete your home
folder, the current directory or anything that looks like a project.

## Limitations

- **Voice cloning needs an Apple Silicon Mac** for now (MLX). A PyTorch
  runtime for Linux/Windows is on the roadmap. Cloning has no speed control.
- **Spanish voices:** three native speakers (`ef_dora`, `em_alex`,
  `em_santa`); blending and pitch give more variety. English has ~20 voices.
- **Languages:** es (es-es, es-419, es-ar), en (US/UK), fr, it, pt-BR, hi, and eu (Basque, needs Docker). Japanese and Chinese
  voices exist in the model but need a different phonemiser; not supported yet.
- **No emotion/style control**: Kokoro reads text neutrally. Punctuation
  (`!`, `?`, `…`) still shapes intonation.
- **Pitch** shifts formants too (see [Voices](#voices)).
- Lines are **sequential**; no overlapping speech. Output is **mono WAV**.
- Tested on macOS (Apple Silicon). Linux and Windows are supported by all
  dependencies but not yet covered by CI.

## Model licences

| Component | Licence | Commercial use |
|---|---|---|
| VoxLab code | MIT | ✅ |
| Kokoro-82M weights (and ONNX export) | Apache-2.0 | ✅ |
| kokoro-onnx, onnxruntime | MIT | ✅ |
| phonemizer, espeak-ng (phonemisation) | **GPL-3.0** | ✅ for use; see note |
| Qwen3-TTS 0.6B Base weights (optional) | Apache-2.0 | ✅ |
| mlx, mlx-audio (optional) | MIT | ✅ |
| aHoTTS engine, HiTZ Basque voices (optional) | Apache-2.0; voice data CC BY 4.0 | ✅ credit *HiTZ / Aholab (UPV/EHU), ILENIA project* |
| HiTZ StyleTTS2-eu_emo (optional), StyleTTS2_basque code | Apache-2.0, MIT | ✅ credit *HiTZ / Aholab (UPV/EHU)* |

Audio you generate is yours to use, including commercially. The GPL-3.0
components only matter if you **redistribute VoxLab bundled** into a single
binary or image: that bundle must then comply with the GPL-3.0. Normal
`pip install` use is unaffected. Full analysis, and the licences of the models
that were *not* chosen (several are non-commercial), in
[`MODEL_SELECTION.md`](MODEL_SELECTION.md#licences).

## Roadmap

**v0.1 (this release)** — text → dialogue → TTS → voices → audio FX → WAV,
plus optional voice cloning on Apple Silicon.

**v0.2**
- Voice cloning on Linux/Windows (Qwen3-TTS on PyTorch/CUDA)
- Batch generation (folders of dialogues, one WAV per line for game engines)
- Loudness normalisation (LUFS) and stereo placement per character

**v0.3+**
- More TTS backends through the same interface
- Advanced voice cloning workflows
- Timeline editor, overlapping lines and sound cues
- GUI
- Video, lip-sync data and diarisation

Fine-tuning the cloning model on a speaker's recordings (needs ~30 min+ of
clean audio per voice and a CUDA GPU) may come later; styles from reference
recordings cover moods without training. Out of scope: music or sound-effect
generation, cloud services.

## License

VoxLab is released under the [MIT License](LICENSE).
