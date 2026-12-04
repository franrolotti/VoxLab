"""Turn raw recordings into a clean reference clip for voice cloning.

Zero-shot cloning copies *everything* in the reference: timbre, accent, energy,
tempo, but also room noise, hum and clipping. A tidy reference is the cheapest
way to get a better clone, so ``voxlab voices add`` runs every recording
through :func:`prepare_reference` unless ``--raw`` is given:

* decode (WAV/FLAC/OGG/MP3 natively; M4A, WebM… through ffmpeg or afconvert);
* mono, 24 kHz (the rate of the cloning model);
* trim leading/trailing silence, remove rumble below 70 Hz;
* join several takes with short pauses (one style from many short clips);
* normalise the level and report problems (clipping, too short/long, quiet).
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from voxlab.audio.dsp import db_to_gain, peak, resample, to_mono_float
from voxlab.errors import VoiceError

SAMPLE_RATE = 24000
NATIVE_SUFFIXES = (".wav", ".flac", ".ogg", ".mp3")
CONVERTIBLE_SUFFIXES = (".m4a", ".aac", ".mp4", ".mov", ".webm", ".opus", ".aiff", ".caf")
INPUT_SUFFIXES = NATIVE_SUFFIXES + CONVERTIBLE_SUFFIXES

GAP_SECONDS = 0.4  # pause inserted between joined takes
TRIM_BELOW_PEAK_DB = 40.0  # edges quieter than peak - 40 dB count as silence
KEEP_SECONDS = 0.08  # margin kept around the trimmed speech
HIGHPASS_HZ = 70.0
TARGET_PEAK_DB = -1.0
TARGET_RMS_DB = -20.0
CLIP_LEVEL = 0.99
CLIP_RATIO_WARN = 0.001  # >0.1 % of samples at full scale sounds distorted

# Qwen3-TTS includes the whole clip in every prompt: long references are slow
# and do not clone better; very short ones miss the voice.
MIN_SECONDS = 6.0
MAX_SECONDS = 30.0


@dataclass
class ReferenceReport:
    path: Path
    seconds: float
    takes: int
    clipped_ratio: float
    gain_db: float
    warnings: list[str] = field(default_factory=list)
    available: int = 0  # takes offered before selection (0: no selection)


@dataclass(frozen=True)
class TakeInfo:
    path: Path
    seconds: float  # speech, without the silent edges
    clipped_ratio: float

    @property
    def clipped(self) -> bool:
        return self.clipped_ratio > CLIP_RATIO_WARN


MIN_TAKE_SECONDS = 2.0  # shorter takes carry too little of the voice


def analyze_take(path: Path) -> TakeInfo:
    audio, rate = load_recording(path)
    ratio = float(np.count_nonzero(np.abs(audio) >= CLIP_LEVEL)) / max(audio.size, 1)
    speech = trim_edges(audio, rate)
    return TakeInfo(path=Path(path), seconds=speech.size / rate, clipped_ratio=ratio)


def select_takes(recordings: Sequence[Path], max_seconds: float) -> list[Path]:
    """Pick the cleanest takes that fit in ``max_seconds`` (in their original order).

    Unclipped takes come first, then those of a comfortable length (5-15 s);
    takes shorter than 2 s are skipped. At least one take is always returned.
    """
    infos = [analyze_take(p) for p in recordings]
    usable = [t for t in infos if t.seconds >= MIN_TAKE_SECONDS] or infos
    if not usable:
        raise VoiceError("No recordings given")

    def rank(take: TakeInfo) -> tuple[bool, float]:
        comfort = 0.0 if 5.0 <= take.seconds <= 15.0 else min(abs(take.seconds - 10.0), 30.0)
        return (take.clipped, comfort)

    chosen: list[TakeInfo] = []
    total = 0.0
    for take in sorted(usable, key=rank):
        extra = take.seconds + (GAP_SECONDS if chosen else 0.0)
        if chosen and total + extra > max_seconds:
            continue
        chosen.append(take)
        total += extra
    order = {t.path: i for i, t in enumerate(infos)}
    return [t.path for t in sorted(chosen, key=lambda t: order[t.path])]


def load_recording(path: Path) -> tuple[np.ndarray, int]:
    """Decode any supported recording to mono float32."""
    path = Path(path)
    if not path.is_file():
        raise VoiceError(f"Recording not found: {path}")
    suffix = path.suffix.lower()
    if suffix not in INPUT_SUFFIXES:
        raise VoiceError(
            f"Unsupported recording {path.name!r}; use one of {', '.join(INPUT_SUFFIXES)}"
        )
    if suffix in NATIVE_SUFFIXES:
        try:
            audio, rate = sf.read(path, dtype="float32", always_2d=False)
        except (RuntimeError, sf.LibsndfileError) as exc:
            raise VoiceError(f"Cannot read {path}: {exc}") from exc
        return to_mono_float(audio), int(rate)
    with tempfile.TemporaryDirectory(prefix="voxlab-") as tmp:
        wav = Path(tmp) / "decoded.wav"
        _convert(path, wav)
        audio, rate = sf.read(wav, dtype="float32", always_2d=False)
    return to_mono_float(audio), int(rate)


def _convert(source: Path, target: Path) -> None:
    if shutil.which("ffmpeg"):
        command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(source),
                   "-ac", "1", "-ar", str(SAMPLE_RATE), str(target)]  # fmt: skip
    elif shutil.which("afconvert"):
        command = ["afconvert", "-f", "WAVE", "-d", f"LEI16@{SAMPLE_RATE}", "-c", "1",
                   str(source), str(target)]  # fmt: skip
    else:
        raise VoiceError(f"Cannot decode {source.name}: install ffmpeg, or convert it to WAV first")
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not target.is_file():
        raise VoiceError(f"Cannot decode {source}: {result.stderr.strip() or 'conversion failed'}")


def trim_edges(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Drop silence at both ends, relative to the clip's own peak."""
    top = peak(audio)
    if top == 0.0:
        return audio[:0]
    threshold = top * db_to_gain(-TRIM_BELOW_PEAK_DB)
    # Use a short RMS envelope so a single click does not count as speech.
    window = max(1, int(sample_rate * 0.02))
    envelope = np.sqrt(np.convolve(audio**2, np.ones(window) / window, mode="same"))
    loud = np.flatnonzero(envelope > threshold)
    if loud.size == 0:
        return audio[:0]
    keep = int(sample_rate * KEEP_SECONDS)
    return audio[max(0, loud[0] - keep) : min(audio.size, loud[-1] + keep + 1)]


def prepare_reference(recordings: Sequence[Path], output: Path) -> ReferenceReport:
    """Clean, join and normalise ``recordings`` into a 24 kHz mono WAV at ``output``."""
    if not recordings:
        raise VoiceError("No recordings given")
    takes: list[np.ndarray] = []
    clipped = 0
    total = 0
    for path in recordings:
        audio, rate = load_recording(path)
        clipped += int(np.count_nonzero(np.abs(audio) >= CLIP_LEVEL))
        total += audio.size
        audio = trim_edges(resample(audio, rate, SAMPLE_RATE), SAMPLE_RATE)
        if audio.size == 0:
            raise VoiceError(f"{path} is silent")
        takes.append(audio)

    gap = np.zeros(int(SAMPLE_RATE * GAP_SECONDS), dtype=np.float32)
    joined = np.concatenate([part for take in takes for part in (take, gap)][:-1])
    sos = butter(2, HIGHPASS_HZ, btype="highpass", fs=SAMPLE_RATE, output="sos")
    joined = sosfiltfilt(sos, joined).astype(np.float32)

    rms = float(np.sqrt(np.mean(joined**2)))
    gain = min(db_to_gain(TARGET_PEAK_DB) / max(peak(joined), 1e-9),
               db_to_gain(TARGET_RMS_DB) / max(rms, 1e-9))  # fmt: skip
    joined = np.clip(joined * gain, -1.0, 1.0)

    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output, joined, SAMPLE_RATE, subtype="PCM_16")

    seconds = joined.size / SAMPLE_RATE
    ratio = clipped / max(total, 1)
    report = ReferenceReport(
        path=output,
        seconds=seconds,
        takes=len(takes),
        clipped_ratio=ratio,
        gain_db=float(20 * np.log10(gain)),
    )
    if ratio > CLIP_RATIO_WARN:
        report.warnings.append(
            f"{ratio:.1%} of the samples are clipped (saturated): the clone will copy the "
            "distortion. Record again a bit further from the mic or with lower input gain."
        )
    if seconds < MIN_SECONDS:
        report.warnings.append(
            f"only {seconds:.1f} s of speech; {MIN_SECONDS:.0f}-20 s captures the voice better"
        )
    elif seconds > MAX_SECONDS:
        report.warnings.append(
            f"{seconds:.0f} s is long: every line will be slower to generate. "
            f"10-20 s is usually enough"
        )
    if report.gain_db > 20:
        report.warnings.append(
            f"the recording was very quiet (+{report.gain_db:.0f} dB of gain); "
            "background noise was amplified too"
        )
    return report
