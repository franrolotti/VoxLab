"""Voice profiles and speaker-to-voice assignment.

A voice profile describes *how a character sounds*: which built-in speaker of
the backend to use (or a reference clip for cloning), default language,
default parameters and optionally a per-voice preset. Profiles come from
``builtin.yaml`` and from ``voices/<name>/voice.yaml`` (user profiles win).

A voice can have **styles**: named variations of the same character (``fran``
→ ``fran:enojado``, ``fran:divertido``). A style overrides any part of the
profile; for cloned voices that is usually its own reference clip, recorded
with that energy, since the clone copies the delivery of the reference. Styles
live in ``voices/<name>/styles/<style>/`` (``reference.wav``, ``reference.txt``
and an optional ``style.yaml``) or under ``styles:`` in ``voice.yaml``.
"""

from __future__ import annotations

import logging
import re
import shutil
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from voxlab.errors import UnknownSpeakerError, VoiceError

log = logging.getLogger(__name__)

BUILTIN_FILE = Path(__file__).with_name("builtin.yaml")
PROFILE_FILENAME = "voice.yaml"
STYLE_FILENAME = "style.yaml"
STYLES_DIR = "styles"
STYLE_SEPARATOR = ":"
REFERENCE_SUFFIXES = (".wav", ".flac", ".mp3", ".ogg")
VOICE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_\-]*$")
_PROFILE_KEYS = {
    "name",
    "description",
    "speaker",
    "reference",
    "reference_text",
    "language",
    "params",
    "preset",
    "styles",
}
_STYLE_KEYS = _PROFILE_KEYS - {"name", "styles"}

SpeakerSpec = str | Mapping[str, Any] | None


@dataclass(frozen=True)
class VoiceProfile:
    name: str
    description: str = ""
    speaker: SpeakerSpec = None
    reference: Path | None = None
    # Transcript of the reference clip; improves cloning on backends that use it.
    reference_text: str | None = None
    language: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    preset: str | None = None
    source: str = "builtin"
    styles: dict[str, VoiceStyle] = field(default_factory=dict)
    # Name of the style this profile was derived from (``None`` for the base voice).
    style: str | None = None

    @property
    def uses_cloning(self) -> bool:
        return self.reference is not None

    @property
    def base_name(self) -> str:
        return self.name.split(STYLE_SEPARATOR, 1)[0]

    def with_style(self, style: str) -> VoiceProfile:
        """The profile of this voice in ``style`` (``fran`` -> ``fran:enojado``)."""
        key = style.strip().lower()
        if self.style is not None:
            if key == self.style:
                return self
            raise VoiceError(f"Voice {self.name!r} already has a style; cannot add {style!r}")
        if key not in self.styles:
            available = ", ".join(sorted(self.styles)) or "none"
            raise VoiceError(
                f"Voice {self.name!r} has no style {style!r} (available: {available}). "
                f"Create it with: voxlab voices add {self.name} --style {key} --reference <clip>"
            )
        variant = self.styles[key]
        reference, reference_text = self.reference, self.reference_text
        if variant.reference is not None:
            reference, reference_text = variant.reference, variant.reference_text
        return replace(
            self,
            name=f"{self.name}{STYLE_SEPARATOR}{key}",
            description=variant.description or self.description,
            speaker=variant.speaker if variant.speaker is not None else self.speaker,
            reference=reference,
            reference_text=reference_text,
            language=variant.language or self.language,
            params={**self.params, **variant.params},
            preset=variant.preset or self.preset,
            styles={},
            style=key,
        )

    def speaker_for(self, backend: str, language: str) -> str | None:
        """Pick the backend speaker id for ``language`` (None -> backend default)."""
        spec = self.speaker
        if isinstance(spec, Mapping):
            spec = spec.get(backend)
        if isinstance(spec, Mapping):
            language = language.lower()
            spec = spec.get(language) or spec.get(language.split("-")[0])
        return str(spec) if spec else None


@dataclass(frozen=True)
class VoiceStyle:
    """Overrides applied on top of a voice profile; unset fields keep the voice's value."""

    name: str
    description: str = ""
    speaker: SpeakerSpec = None
    reference: Path | None = None
    reference_text: str | None = None
    language: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    preset: str | None = None


def read_transcript(reference: Path) -> str | None:
    """Transcript stored next to a reference clip (``clip.txt`` or ``reference.txt``)."""
    for candidate in (reference.with_suffix(".txt"), reference.parent / "reference.txt"):
        if candidate.is_file():
            text = candidate.read_text(encoding="utf-8").strip()
            if text:
                return text
    return None


def validate_voice_name(name: str, what: str = "voice") -> str:
    if not VOICE_NAME_RE.match(name):
        raise VoiceError(
            f"Invalid {what} name {name!r}: use lowercase letters, digits, '-' and '_'"
        )
    return name


def parse_profile(data: Any, name: str, source: str, base_dir: Path | None = None) -> VoiceProfile:
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise VoiceError(f"Voice {name!r}: profile must be a mapping")
    unknown = set(data) - _PROFILE_KEYS
    if unknown:
        raise VoiceError(f"Voice {name!r}: unknown key(s) {', '.join(sorted(unknown))}")

    params = data.get("params") or {}
    if not isinstance(params, dict):
        raise VoiceError(f"Voice {name!r}: 'params' must be a mapping")
    speaker = data.get("speaker")
    if speaker is not None and not isinstance(speaker, (str, dict)):
        raise VoiceError(f"Voice {name!r}: 'speaker' must be a string or mapping")

    reference = None
    if data.get("reference"):
        reference = Path(str(data["reference"])).expanduser()
        if not reference.is_absolute() and base_dir is not None:
            reference = base_dir / reference
        if not reference.is_file():
            raise VoiceError(f"Voice {name!r}: reference audio not found: {reference}")

    reference_text = data.get("reference_text")
    if reference is not None and not reference_text:
        reference_text = read_transcript(reference)

    styles_data = data.get("styles") or {}
    if not isinstance(styles_data, dict):
        raise VoiceError(f"Voice {name!r}: 'styles' must be a mapping of style name -> settings")
    styles = {
        str(key).lower(): parse_style(body, name, str(key), base_dir)
        for key, body in styles_data.items()
    }

    return VoiceProfile(
        name=name,
        description=str(data.get("description", "")),
        speaker=speaker,
        reference=reference,
        reference_text=str(reference_text).strip() if reference_text else None,
        language=str(data["language"]).lower() if data.get("language") else None,
        params=dict(params),
        preset=str(data["preset"]) if data.get("preset") else None,
        source=source,
        styles=styles,
    )


def parse_style(data: Any, voice: str, style: str, base_dir: Path | None = None) -> VoiceStyle:
    validate_voice_name(style.lower(), what="style")
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise VoiceError(f"Style {voice}:{style}: settings must be a mapping")
    unknown = set(data) - _STYLE_KEYS
    if unknown:
        raise VoiceError(f"Style {voice}:{style}: unknown key(s) {', '.join(sorted(unknown))}")
    # Reuse the profile parser for validation and path handling.
    parsed = parse_profile(data, f"{voice}:{style}", "user", base_dir)
    return VoiceStyle(
        name=style.lower(),
        description=parsed.description,
        speaker=parsed.speaker,
        reference=parsed.reference,
        reference_text=parsed.reference_text,
        language=parsed.language,
        params=parsed.params,
        preset=parsed.preset,
    )


def _load_style_dirs(voice: str, directory: Path) -> dict[str, VoiceStyle]:
    """Styles stored as ``<voice>/styles/<style>/`` folders."""
    root = directory / STYLES_DIR
    if not root.is_dir():
        return {}
    styles: dict[str, VoiceStyle] = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        style_file = folder / STYLE_FILENAME
        data: dict[str, Any] = {}
        if style_file.is_file():
            try:
                data = yaml.safe_load(style_file.read_text(encoding="utf-8")) or {}
            except yaml.YAMLError as exc:
                raise VoiceError(f"Invalid YAML in {style_file}: {exc}") from exc
            if not isinstance(data, dict):
                raise VoiceError(f"{style_file}: must be a mapping")
        if not data.get("reference"):
            clips = [p for p in sorted(folder.iterdir()) if p.suffix.lower() in REFERENCE_SUFFIXES]
            if clips:
                data = {**data, "reference": clips[0].name}
        if not data:
            log.debug("Ignoring %s: no %s or reference audio", folder, STYLE_FILENAME)
            continue
        styles[folder.name.lower()] = parse_style(data, voice, folder.name, base_dir=folder)
    return styles


class VoiceManager:
    def __init__(self, user_dir: Path | None = None, builtin_file: Path | None = BUILTIN_FILE):
        self.user_dir = Path(user_dir) if user_dir else None
        self.builtin_file = builtin_file
        self._cache: dict[str, VoiceProfile] | None = None
        self.last_report: Any = None  # ReferenceReport of the last add()

    def _load_builtin(self) -> dict[str, VoiceProfile]:
        if not self.builtin_file or not self.builtin_file.is_file():
            return {}
        data = yaml.safe_load(self.builtin_file.read_text(encoding="utf-8")) or {}
        return {name: parse_profile(body, name, "builtin") for name, body in data.items()}

    def _load_user(self) -> dict[str, VoiceProfile]:
        profiles: dict[str, VoiceProfile] = {}
        if not self.user_dir or not self.user_dir.is_dir():
            return profiles
        for directory in sorted(p for p in self.user_dir.iterdir() if p.is_dir()):
            profile = self._load_user_dir(directory)
            if profile is not None:
                profiles[profile.name] = profile
        return profiles

    def _load_user_dir(self, directory: Path) -> VoiceProfile | None:
        name = directory.name.lower()
        profile_file = directory / PROFILE_FILENAME
        if profile_file.is_file():
            try:
                data = yaml.safe_load(profile_file.read_text(encoding="utf-8"))
            except yaml.YAMLError as exc:
                raise VoiceError(f"Invalid YAML in {profile_file}: {exc}") from exc
            profile = parse_profile(data, name, "user", base_dir=directory)
        else:
            # A folder with just a reference clip is a valid cloning voice.
            clips = [
                p for p in sorted(directory.iterdir()) if p.suffix.lower() in REFERENCE_SUFFIXES
            ]
            if not clips:
                log.debug("Ignoring %s: no %s or reference audio", directory, PROFILE_FILENAME)
                return None
            profile = VoiceProfile(
                name=name,
                reference=clips[0],
                reference_text=read_transcript(clips[0]),
                source="user",
            )
        # Styles in voice.yaml win over style folders with the same name.
        styles = {**_load_style_dirs(name, directory), **profile.styles}
        return replace(profile, styles=styles)

    def _profiles(self) -> dict[str, VoiceProfile]:
        if self._cache is None:
            self._cache = {**self._load_builtin(), **self._load_user()}
        return self._cache

    def all(self) -> list[VoiceProfile]:
        return sorted(self._profiles().values(), key=lambda v: v.name)

    def names(self) -> list[str]:
        return sorted(self._profiles())

    def get(self, name: str) -> VoiceProfile:
        """A voice by name; ``voice:style`` returns that style of the voice."""
        profiles = self._profiles()
        key, _, style = name.strip().lower().partition(STYLE_SEPARATOR)
        if key not in profiles:
            raise VoiceError(f"Unknown voice {name!r}. Available: {', '.join(sorted(profiles))}")
        return profiles[key].with_style(style) if style else profiles[key]

    def has(self, name: str) -> bool:
        key, _, style = name.strip().lower().partition(STYLE_SEPARATOR)
        profile = self._profiles().get(key)
        return profile is not None and (not style or style in profile.styles)

    def resolve_cast(
        self,
        speakers: Iterable[str],
        cast: Mapping[str, str | Mapping[str, str]] | None = None,
        default: str = "default",
        strict: bool = False,
    ) -> dict[str, VoiceProfile]:
        """Assign a voice profile to every speaker.

        Priority: explicit ``cast`` entry (case-insensitive) > voice with the
        speaker's name > ``default`` (or an error when ``strict``). A cast entry
        may be a voice name or ``{voice: ..., language: ...}``; its language
        becomes the character's default language.
        """
        lookup = {k.lower(): v for k, v in (cast or {}).items()}
        assignment: dict[str, VoiceProfile] = {}
        for speaker in speakers:
            key = speaker.lower()
            entry = lookup.get(key)
            if isinstance(entry, Mapping):
                voice_name = entry.get("voice") or (key if self.has(key) else default)
                voice = self.get(voice_name)
                if entry.get("style"):
                    voice = voice.with_style(str(entry["style"]))
                if entry.get("language"):
                    voice = replace(voice, language=str(entry["language"]).lower())
                assignment[speaker] = voice
            elif entry:
                assignment[speaker] = self.get(entry)
            elif self.has(key):
                assignment[speaker] = self.get(key)
            elif strict:
                raise UnknownSpeakerError(
                    f"Speaker {speaker!r} has no voice. Add it to 'cast' in config.yaml, "
                    f"pass --voice {speaker}=<voice>, or create voices/{key}/"
                )
            else:
                log.warning("Speaker %r has no assigned voice; using %r", speaker, default)
                assignment[speaker] = self.get(default)
        return assignment

    def add(
        self,
        name: str,
        reference: Path | Sequence[Path] | None = None,
        speaker: str | None = None,
        reference_text: str | None = None,
        language: str | None = None,
        description: str = "",
        overwrite: bool = False,
        style: str | None = None,
        params: Mapping[str, Any] | None = None,
        prepare: bool = True,
        max_seconds: float | None = None,
    ) -> VoiceProfile:
        """Create ``voices/<name>/voice.yaml``, or a style in ``voices/<name>/styles/<style>/``.

        Reference recordings are cleaned and joined into ``reference.wav`` (see
        :mod:`voxlab.voices.reference`) unless ``prepare`` is false, in which
        case a single clip is copied as is. With ``max_seconds``, only the
        cleanest takes that fit are used (transcripts then come from the
        ``clip.txt`` next to each take). The report of the preparation is
        available as :attr:`last_report`.

        With ``overwrite``, an existing profile is updated: settings that are
        not given (description, params, styles, preset…) are kept.
        """
        if self.user_dir is None:
            raise VoiceError("No user voices directory configured")
        validate_voice_name(name)
        recordings = _as_paths(reference)
        self.last_report = None

        if style is not None:
            style = validate_voice_name(style.strip().lower(), what="style")
            if not (self.user_dir / name).is_dir():
                raise VoiceError(
                    f"Voice {name!r} has no folder in {self.user_dir}; create the voice first "
                    f"(voxlab voices add {name} --reference <clip>)"
                )
            if not recordings and speaker is None and not params:
                raise VoiceError("A style needs a reference clip, a --speaker or --param values")
            target = self.user_dir / name / STYLES_DIR / style
            profile_file = target / STYLE_FILENAME
            label = f"Style {name}:{style}"
        else:
            if not recordings and speaker is None:
                raise VoiceError("A voice needs a reference clip (--reference) or a --speaker")
            target = self.user_dir / name
            profile_file = target / PROFILE_FILENAME
            label = f"Voice {name!r}"
        exists = profile_file.exists() or (style is not None and target.is_dir())
        if exists and not overwrite:
            raise VoiceError(f"{label} already exists in {target} (use --force)")

        for clip in recordings:
            if not clip.is_file():
                raise VoiceError(f"Reference audio not found: {clip}")
        if not prepare:
            if len(recordings) > 1:
                raise VoiceError("Several recordings can only be joined when preparing them")
            if recordings and recordings[0].suffix.lower() not in REFERENCE_SUFFIXES:
                raise VoiceError(f"Reference must be one of {', '.join(REFERENCE_SUFFIXES)}")
        available = len(recordings)
        if max_seconds is not None and recordings:
            if not prepare:
                raise VoiceError("Selecting takes (max_seconds) needs prepared references")
            if reference_text and len(recordings) > 1:
                raise VoiceError(
                    "With several takes and a time limit, give each take its transcript as "
                    "<clip>.txt instead of one reference text"
                )
            from voxlab.voices.reference import select_takes

            recordings = select_takes(recordings, max_seconds)
        if recordings and not reference_text:
            reference_text = _joined_transcripts(recordings)

        data: dict[str, Any] = _read_mapping(profile_file) if exists else {}
        if recordings:
            data.pop("reference_text", None)  # the new clip has its own transcript
        if description:
            data["description"] = description
        target.mkdir(parents=True, exist_ok=True)
        if recordings:
            for old in target.glob("reference.*"):
                old.unlink()
            if prepare:
                from voxlab.voices.reference import prepare_reference

                self.last_report = prepare_reference(recordings, target / "reference.wav")
                self.last_report.available = available
                data["reference"] = "reference.wav"
            else:
                copied = target / f"reference{recordings[0].suffix.lower()}"
                shutil.copyfile(recordings[0], copied)
                data["reference"] = copied.name
            transcript = target / "reference.txt"
            if reference_text:
                transcript.write_text(reference_text.strip() + "\n", "utf-8")
            elif transcript.exists():
                transcript.unlink()  # it described the previous clip
        if speaker:
            data["speaker"] = speaker
        if language:
            data["language"] = language.lower()
        if params:
            data["params"] = {**(data.get("params") or {}), **params}
        profile_file.write_text(
            yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
        self._cache = None
        return self.get(f"{name}{STYLE_SEPARATOR}{style}" if style else name)


def _read_mapping(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise VoiceError(f"Invalid YAML in {path}: {exc}") from exc
    return dict(data) if isinstance(data, dict) else {}


def _as_paths(reference: Path | Sequence[Path] | None) -> list[Path]:
    if reference is None:
        return []
    if isinstance(reference, (str, Path)):
        return [Path(reference)]
    return [Path(r) for r in reference]


def _joined_transcripts(recordings: Sequence[Path]) -> str | None:
    """Transcripts stored next to each recording (``clip.txt``), if all of them have one."""
    texts = []
    for clip in recordings:
        transcript = clip.with_suffix(".txt")
        if not transcript.is_file():
            return None
        texts.append(transcript.read_text(encoding="utf-8").strip())
    return " ".join(t for t in texts if t) or None
