import numpy as np
import pytest
import soundfile as sf

from voxlab.errors import UnknownSpeakerError, VoiceError
from voxlab.voices.manager import VoiceManager, parse_profile


@pytest.fixture
def manager(tmp_path):
    return VoiceManager(tmp_path / "voices")


def test_builtin_voices_exist(manager):
    assert {"default", "operator", "computer", "narrator"} <= set(manager.names())


def test_speaker_resolution_by_backend_and_language():
    voice = parse_profile(
        {"speaker": {"kokoro": {"es": "em_alex", "en": "am_adam"}, "other": "x"}}, "v", "user"
    )
    assert voice.speaker_for("kokoro", "es") == "em_alex"
    assert voice.speaker_for("kokoro", "en-gb") == "am_adam"
    assert voice.speaker_for("kokoro", "fr") is None
    assert voice.speaker_for("other", "es") == "x"
    assert voice.speaker_for("unknown", "es") is None
    assert parse_profile({"speaker": "id"}, "v", "user").speaker_for("any", "es") == "id"


def test_cast_matches_speaker_names_case_insensitively(manager):
    cast = manager.resolve_cast(["OPERATOR", "Computer"])
    assert cast["OPERATOR"].name == "operator"
    assert cast["Computer"].name == "computer"


def test_explicit_cast_wins(manager):
    cast = manager.resolve_cast(["OPERATOR"], cast={"operator": "deep"})
    assert cast["OPERATOR"].name == "deep"


def test_unknown_speaker_falls_back_to_default(manager, caplog):
    cast = manager.resolve_cast(["STRANGER"], default="narrator")
    assert cast["STRANGER"].name == "narrator"
    assert "STRANGER" in caplog.text


def test_unknown_speaker_strict_raises(manager):
    with pytest.raises(UnknownSpeakerError, match="STRANGER"):
        manager.resolve_cast(["STRANGER"], strict=True)


def test_cast_to_unknown_voice_raises(manager):
    with pytest.raises(VoiceError, match="Unknown voice 'ghost'"):
        manager.resolve_cast(["A"], cast={"A": "ghost"})


def test_user_profile_overrides_builtin(tmp_path):
    folder = tmp_path / "voices" / "operator"
    folder.mkdir(parents=True)
    (folder / "voice.yaml").write_text("description: mine\nspeaker: am_adam\nlanguage: EN\n")
    voice = VoiceManager(tmp_path / "voices").get("operator")
    assert voice.source == "user"
    assert voice.description == "mine"
    assert voice.language == "en"


def test_folder_with_only_reference_is_cloning_voice(tmp_path):
    folder = tmp_path / "voices" / "captain"
    folder.mkdir(parents=True)
    (folder / "sample.wav").write_bytes(b"RIFF")
    voice = VoiceManager(tmp_path / "voices").get("captain")
    assert voice.uses_cloning
    assert voice.reference == folder / "sample.wav"


def test_add_voice_with_reference(tmp_path, speech_clip):
    clip = speech_clip
    manager = VoiceManager(tmp_path / "voices")
    voice = manager.add("captain", reference=clip, speaker="em_alex", language="es")
    assert voice.reference == tmp_path / "voices" / "captain" / "reference.wav"
    assert voice.speaker == "em_alex"
    with pytest.raises(VoiceError, match="already exists"):
        manager.add("captain", speaker="em_alex")
    assert manager.add("captain", speaker="am_adam", overwrite=True).speaker == "am_adam"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"name": "Bad Name", "speaker": "x"}, "Invalid voice name"),
        ({"name": "ok"}, "needs a reference"),
        ({"name": "ok", "reference": "missing.wav"}, "not found"),
    ],
)
def test_add_voice_errors(tmp_path, kwargs, message):
    if "reference" in kwargs:
        kwargs["reference"] = tmp_path / kwargs["reference"]
    with pytest.raises(VoiceError, match=message):
        VoiceManager(tmp_path / "voices").add(**kwargs)
    assert not (tmp_path / "voices" / kwargs["name"]).exists()


def test_add_voice_rejects_non_audio(tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("hi")
    with pytest.raises(VoiceError, match="Unsupported recording"):
        VoiceManager(tmp_path / "voices").add("x", reference=notes)
    with pytest.raises(VoiceError, match="Reference must be"):
        VoiceManager(tmp_path / "voices").add("x", reference=notes, prepare=False)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"colour": "red"}, "unknown key"),
        ({"params": [1, 2]}, "'params' must be a mapping"),
        ({"speaker": 3}, "'speaker' must be"),
        ({"reference": "nope.wav"}, "reference audio not found"),
        ("text", "must be a mapping"),
    ],
)
def test_invalid_profiles(tmp_path, data, message):
    with pytest.raises(VoiceError, match=message):
        parse_profile(data, "v", "user", base_dir=tmp_path)


def test_cast_entry_can_set_character_language(manager):
    cast = manager.resolve_cast(
        ["CRONISTA", "OPERATOR", "GUEST"],
        cast={"cronista": {"voice": "male", "language": "es-AR"}, "OPERATOR": {"language": "en"}},
        default="female",
    )
    assert (cast["CRONISTA"].name, cast["CRONISTA"].language) == ("male", "es-ar")
    assert (cast["OPERATOR"].name, cast["OPERATOR"].language) == ("operator", "en")
    assert cast["GUEST"].language is None
    assert manager.get("male").language is None  # the shared profile is untouched


def test_reference_transcript_is_loaded(tmp_path):
    folder = tmp_path / "voices" / "fran"
    folder.mkdir(parents=True)
    (folder / "reference.wav").write_bytes(b"RIFF")
    (folder / "reference.txt").write_text("  Che, ¿vos te acordás?\n")
    assert VoiceManager(tmp_path / "voices").get("fran").reference_text == "Che, ¿vos te acordás?"
    (folder / "voice.yaml").write_text("reference: reference.wav\nreference_text: Otro texto\n")
    assert VoiceManager(tmp_path / "voices").get("fran").reference_text == "Otro texto"


def test_add_voice_saves_transcript(tmp_path, speech_clip):
    voice = VoiceManager(tmp_path / "voices").add(
        "fran", reference=speech_clip, reference_text="Hola"
    )
    assert voice.reference_text == "Hola"
    assert (tmp_path / "voices" / "fran" / "reference.txt").read_text() == "Hola\n"


def _fran_with_styles(tmp_path):
    from conftest import write_speech_clip

    root = tmp_path / "voices" / "fran"
    write_speech_clip(root / "reference.wav")
    (root / "reference.txt").write_text("Hola, ¿cómo andás?")
    (root / "voice.yaml").write_text(
        "reference: reference.wav\nlanguage: es-ar\nparams: {pause: 400}\n"
        "styles:\n  agil: {params: {pause: 120, temperature: 1.0}, description: Rápido}\n"
    )
    write_speech_clip(root / "styles" / "enojado" / "reference.wav", level=0.6)
    (root / "styles" / "enojado" / "reference.txt").write_text("¡Pero qué me estás diciendo!")
    (root / "styles" / "enojado" / "style.yaml").write_text("preset: radio\n")
    return VoiceManager(tmp_path / "voices")


def test_styles_from_yaml_and_folders(tmp_path):
    manager = _fran_with_styles(tmp_path)
    fran = manager.get("fran")
    assert set(fran.styles) == {"agil", "enojado"}

    angry = manager.get("Fran:Enojado")
    assert angry.name == "fran:enojado"
    assert angry.style == "enojado" and angry.base_name == "fran"
    assert angry.reference == tmp_path / "voices/fran/styles/enojado/reference.wav"
    assert angry.reference_text == "¡Pero qué me estás diciendo!"
    assert angry.preset == "radio"
    assert angry.language == "es-ar"  # inherited
    assert angry.params == {"pause": 400}

    quick = manager.get("fran:agil")
    assert quick.reference == fran.reference  # no clip of its own: keeps the voice's
    assert quick.reference_text == "Hola, ¿cómo andás?"
    assert quick.params == {"pause": 120, "temperature": 1.0}
    assert quick.description == "Rápido"

    assert manager.has("fran:agil") and not manager.has("fran:triste")
    with pytest.raises(VoiceError, match=r"no style 'triste'.*agil, enojado"):
        manager.get("fran:triste")


def test_cast_can_pick_a_style(tmp_path):
    manager = _fran_with_styles(tmp_path)
    cast = manager.resolve_cast(
        ["FRAN", "FRAN_ENOJADO", "OTRO"],
        cast={"FRAN_ENOJADO": {"voice": "fran", "style": "enojado"}, "OTRO": "fran:agil"},
    )
    assert cast["FRAN"].name == "fran"
    assert cast["FRAN_ENOJADO"].name == "fran:enojado"
    assert cast["OTRO"].name == "fran:agil"


def test_add_style_prepares_reference(tmp_path, speech_clip):
    from conftest import write_speech_clip

    manager = _fran_with_styles(tmp_path)
    second = write_speech_clip(tmp_path / "toma2.wav", seconds=4)
    speech_clip.with_suffix(".txt").write_text("Primera toma.")
    second.with_suffix(".txt").write_text("Segunda toma.")
    voice = manager.add(
        "fran", style="divertido", reference=[speech_clip, second], params={"temperature": 1.0}
    )
    assert voice.name == "fran:divertido"
    assert voice.reference_text == "Primera toma. Segunda toma."
    assert voice.params["temperature"] == 1.0
    report = manager.last_report
    assert report.takes == 2
    assert 12.0 < report.seconds < 13.5  # trimmed edges, 0.4 s gap
    audio, rate = sf.read(voice.reference)
    assert rate == 24000 and audio.ndim == 1
    rms_db = 20 * np.log10(np.sqrt(np.mean(audio**2)))
    assert abs(rms_db + 20) < 0.5  # normalised to -20 dBFS RMS
    assert np.max(np.abs(audio)) <= 10 ** (-1 / 20) + 1e-3  # peak never above -1 dBFS

    with pytest.raises(VoiceError, match="already exists"):
        manager.add("fran", style="divertido", reference=speech_clip)
    with pytest.raises(VoiceError, match="create the voice first"):
        manager.add("nadie", style="x", reference=speech_clip)


def test_prepare_reference_warns_about_clipping_and_length(tmp_path):
    from conftest import write_speech_clip
    from voxlab.voices.reference import prepare_reference

    loud = write_speech_clip(tmp_path / "loud.wav", seconds=3, level=1.4)
    report = prepare_reference([loud], tmp_path / "out.wav")
    text = " ".join(report.warnings)
    assert "clipped" in text and "only" in text


def test_select_takes_prefers_clean_takes_that_fit(tmp_path):
    from conftest import write_speech_clip
    from voxlab.voices.reference import select_takes

    a = write_speech_clip(tmp_path / "a.wav", seconds=8)
    clipped = write_speech_clip(tmp_path / "b.wav", seconds=8, level=1.5)
    tiny = write_speech_clip(tmp_path / "c.wav", seconds=1)
    d = write_speech_clip(tmp_path / "d.wav", seconds=10)
    long = write_speech_clip(tmp_path / "e.wav", seconds=40)
    assert select_takes([a, clipped, tiny, d, long], max_seconds=20) == [a, d]
    assert select_takes([clipped, long], max_seconds=5) == [long]  # clean beats short; one at least


def test_force_updates_and_keeps_other_settings(tmp_path):
    from conftest import write_speech_clip

    manager = _fran_with_styles(tmp_path)
    takes = [write_speech_clip(tmp_path / f"t{i}.wav", seconds=6) for i in range(5)]
    for i, take in enumerate(takes):
        take.with_suffix(".txt").write_text(f"Toma {i}.")
    voice = manager.add("fran", reference=takes, max_seconds=13, overwrite=True)
    assert voice.params == {"pause": 400}  # kept
    assert set(voice.styles) == {"agil", "enojado"}  # kept
    assert voice.language == "es-ar"
    assert manager.last_report.takes == 2 and manager.last_report.available == 5
    assert voice.reference_text == "Toma 0. Toma 1."

    with pytest.raises(VoiceError, match="transcript as"):
        manager.add("fran", reference=takes, reference_text="x", max_seconds=10, overwrite=True)
