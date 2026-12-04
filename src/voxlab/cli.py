"""Command-line interface. Thin layer: parses arguments and delegates."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from voxlab import __version__
from voxlab.audio.export import SUPPORTED_BIT_DEPTHS, SUPPORTED_SAMPLE_RATES
from voxlab.audio.presets import PresetLibrary
from voxlab.config import Config, load_config
from voxlab.dialogue.parser import load_dialogue
from voxlab.errors import VoxLabError
from voxlab.pipeline import GenerateOptions, Pipeline
from voxlab.storage import clean_model_dir, dir_size, human_size
from voxlab.tts.factory import (
    backend_names,
    create_backend,
    get_backend_class,
    resolve_backend_name,
    resolve_clone_backend_name,
)
from voxlab.voices.manager import VoiceManager

log = logging.getLogger("voxlab")


def main(argv: Sequence[str] | None = None) -> int:
    # Privacy: never send usage telemetry to the Hugging Face Hub.
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose, args.quiet)
    if not getattr(args, "handler", None):
        parser.print_help()
        return 0
    try:
        config = load_config(args.config)
        return args.handler(args, config) or 0
    except VoxLabError as exc:
        log.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        log.error("Interrupted")
        return 130


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voxlab",
        description="VoxLab: local AI voice generation for dialogues, with audio style presets.",
    )
    parser.add_argument("--version", action="version", version=f"voxlab {__version__}")
    parser.add_argument("-c", "--config", type=Path, help="path to config.yaml")
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug logs")
    parser.add_argument("-q", "--quiet", action="store_true", help="only show warnings and errors")
    sub = parser.add_subparsers(title="commands", metavar="<command>")

    gen = sub.add_parser(
        "generate",
        help="synthesize a dialogue file to WAV",
        description="Synthesize a dialogue file into a single WAV file.",
    )
    gen.add_argument("dialogue", type=Path, help="dialogue .txt file")
    gen.add_argument("-p", "--preset", help="audio preset name or .yaml path (default: config)")
    gen.add_argument("-o", "--output", type=Path, help="output .wav (default: output/<name>.wav)")
    gen.add_argument(
        "--voice",
        action="append",
        default=[],
        metavar="SPEAKER=VOICE",
        help="assign a voice to a speaker (repeatable)",
    )
    gen.add_argument("--language", help="default language code, e.g. es, en")
    gen.add_argument("--sample-rate", type=int, choices=SUPPORTED_SAMPLE_RATES)
    gen.add_argument("--bit-depth", type=int, choices=SUPPORTED_BIT_DEPTHS)
    gen.add_argument(
        "--strict", action="store_true", help="fail on speakers without an assigned voice"
    )
    gen.add_argument(
        "--dry-run", action="store_true", help="validate and show the plan without synthesizing"
    )
    gen.set_defaults(handler=cmd_generate)

    voices = sub.add_parser(
        "voices", help="list voice profiles", description="List voice profiles, or manage them."
    )
    voices.add_argument(
        "--speakers", action="store_true", help="list the backend's built-in speakers instead"
    )
    voices.set_defaults(handler=cmd_voices)
    voices_sub = voices.add_subparsers(title="subcommands", metavar="<subcommand>")
    add = voices_sub.add_parser(
        "add",
        help="create a voice profile, or a style of a voice, in the voices folder",
        description=(
            "Create a voice (voices/<name>/) or, with --style, a variation of an existing "
            "voice (voices/<name>/styles/<style>/), e.g. fran --style enojado. Recordings "
            "are cleaned, joined and normalised into reference.wav unless --raw is given."
        ),
    )
    add.add_argument("name", help="voice name (lowercase, e.g. captain)")
    add.add_argument(
        "--style", help="create this style of an existing voice instead (e.g. enojado)"
    )
    add.add_argument(
        "--reference",
        type=Path,
        action="append",
        metavar="CLIP",
        help="recording to clone (repeatable: several takes are joined; WAV, M4A, MP3…)",
    )
    add.add_argument(
        "--reference-text",
        help="exact transcript of the reference clip(s) (text, or a path to a .txt file); "
        "default: the clip.txt next to each recording",
    )
    add.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="default parameter, e.g. pause=150, temperature=1.0, pitch=1 (repeatable)",
    )
    add.add_argument(
        "--raw", action="store_true", help="copy a single clip as is, without cleaning it"
    )
    add.add_argument(
        "--max-seconds",
        type=float,
        metavar="N",
        help="use only the cleanest takes that fit in N seconds (e.g. 20)",
    )
    add.add_argument("--speaker", help="backend speaker id or blend, e.g. em_alex:0.7,am_adam:0.3")
    add.add_argument("--language", help="default language of the voice")
    add.add_argument("--description", default="", help="short description")
    add.add_argument(
        "--force",
        action="store_true",
        help="update an existing voice or style (keeps the settings not given)",
    )
    add.set_defaults(handler=cmd_voices_add)

    say = sub.add_parser(
        "say",
        help="speak a sentence with one voice (quick test of a voice or style)",
        description="Speak TEXT with VOICE (e.g. fran or fran:enojado) and write a WAV.",
    )
    say.add_argument("voice", help="voice or voice:style")
    say.add_argument("text", help="text to speak")
    say.add_argument("-p", "--preset", help="audio preset (default: config)")
    say.add_argument(
        "-o", "--output", type=Path, help="output .wav (default: output/say_<voice>.wav)"
    )
    say.add_argument("--language", help="language code, e.g. es-ar")
    say.add_argument(
        "--param", action="append", default=[], metavar="KEY=VALUE", help="line parameter"
    )
    say.set_defaults(handler=cmd_say)

    presets = sub.add_parser("presets", help="list audio presets")
    presets.set_defaults(handler=cmd_presets)

    models = sub.add_parser(
        "models",
        help="show TTS backends and model status",
        description="Show TTS backends, model files and disk usage.",
    )
    models.add_argument("--download", action="store_true", help="download the configured model")
    models.add_argument("--backend", help="backend to download (default: tts.backend)")
    models.set_defaults(handler=cmd_models)

    bench = sub.add_parser(
        "benchmark",
        help="measure speed and memory of the installed model",
        description="Benchmark the installed model (never downloads others).",
    )
    bench.add_argument("--language", nargs="+", help="languages to test (default: es en)")
    bench.add_argument("--runs", type=int, default=1, help="repetitions per sentence")
    bench.add_argument("--json", type=Path, help="also write the report as JSON")
    bench.add_argument("--backend", help="backend to benchmark (default: tts.backend)")
    bench.add_argument("--voice", help="voice to use (required for cloning-only backends)")
    bench.set_defaults(handler=cmd_benchmark)

    clean = sub.add_parser(
        "clean",
        help="delete downloaded models and caches",
        description="Delete VoxLab's model directory (storage.model_dir).",
    )
    clean.add_argument("-y", "--yes", action="store_true", help="do not ask for confirmation")
    clean.add_argument("--dry-run", action="store_true", help="only show what would be removed")
    clean.set_defaults(handler=cmd_clean)
    return parser


# --- commands ---------------------------------------------------------------


def cmd_generate(args: argparse.Namespace, config: Config) -> int:
    dialogue = load_dialogue(args.dialogue)
    options = GenerateOptions(
        preset=args.preset,
        output=args.output,
        cast=_parse_assignments(args.voice),
        language=args.language,
        sample_rate=args.sample_rate,
        bit_depth=args.bit_depth,
        strict=True if args.strict else None,
    )
    pipeline = Pipeline(config)
    if args.dry_run:
        plan = pipeline.plan(dialogue, options)
        _print_table(
            ["#", "speaker", "voice", "lang", "backend", "speaker id", "text"],
            [
                [
                    str(j.index + 1),
                    j.line.speaker,
                    j.voice.name,
                    j.request.language,
                    j.backend.name,
                    "(clone)" if j.request.reference_audio else j.request.speaker or "(default)",
                    _shorten(j.line.text, 40),
                ]
                for j in plan.jobs
            ],
        )
        print(f"\npreset: {plan.preset.name}  ->  {pipeline.output_path(dialogue, options)}")
        return 0

    result = pipeline.generate(dialogue, options)
    cast = ", ".join(f"{s}={v}" for s, v in result.cast.items())
    print(
        f"✔ {result.output}  ({result.duration:.1f} s audio, {result.lines} lines, "
        f"preset {result.preset}, {result.elapsed:.1f} s)"
    )
    print(f"  cast: {cast}")
    return 0


def cmd_voices(args: argparse.Namespace, config: Config) -> int:
    if args.speakers:
        backend = create_backend(config)
        speakers = backend.speakers()
        if not speakers:
            print("Model not downloaded yet. Run: voxlab models --download")
            return 1
        _print_table(
            ["speaker id", "language", "gender"], [[s.id, s.language, s.gender] for s in speakers]
        )
        return 0

    manager = VoiceManager(config.voices_dir)
    rows = []
    for voice in manager.all():
        if voice.uses_cloning:
            kind = "clone"
        elif isinstance(voice.speaker, str):
            kind = voice.speaker
        else:
            kind = "preset"
        styles = ", ".join(sorted(voice.styles)) or "-"
        rows.append(
            [
                voice.name,
                voice.source,
                kind,
                voice.language or "-",
                _shorten(styles, 40),
                _shorten(voice.description, 50),
            ]
        )
    _print_table(["voice", "source", "speaker", "lang", "styles", "description"], rows)
    print(f"\nUser voices folder: {config.voices_dir}")
    return 0


def cmd_voices_add(args: argparse.Namespace, config: Config) -> int:
    manager = VoiceManager(config.voices_dir)
    reference_text = _text_or_file(args.reference_text)
    full_name = f"{args.name}:{args.style}" if args.style else args.name
    existed = manager.has(full_name) and manager.get(args.name).source == "user"
    voice = manager.add(
        args.name,
        reference=args.reference,
        reference_text=reference_text,
        speaker=args.speaker,
        language=args.language,
        description=args.description,
        overwrite=args.force,
        style=args.style,
        params=_parse_params(args.param),
        prepare=not args.raw,
        max_seconds=args.max_seconds,
    )
    folder = config.voices_dir / args.name
    if voice.style:
        folder = folder / "styles" / voice.style
    action = "Updated" if existed else "Created"
    print(f"✔ {action} {'style' if voice.style else 'voice'} {voice.name!r} in {folder}")
    report = manager.last_report
    if report is not None:
        takes = f" from {report.takes} takes" if report.takes > 1 else ""
        if report.available > report.takes:
            takes = f" from the best {report.takes} of {report.available} takes"
        print(f"  reference: {report.seconds:.1f} s{takes}, level {report.gain_db:+.1f} dB")
        for warning in report.warnings:
            log.warning("  warning: %s", warning)
    if voice.uses_cloning and args.reference:
        backend_cls = get_backend_class(resolve_backend_name(config.tts.backend))
        clone = resolve_clone_backend_name(config.tts.clone_backend)
        if backend_cls.capabilities.voice_cloning:
            print(f"  cloned by: {backend_cls.name}")
        elif clone:
            print(f"  cloned by: {clone}")
        else:
            print(
                '  note: no cloning backend installed. pip install "voxlab[clone]" (Apple Silicon)'
            )
        if not voice.reference_text:
            print(f"  tip: save the exact transcript as {folder / 'reference.txt'}")
        print(f'  try it: voxlab say {voice.name} "Una frase para escuchar cómo suena."')
    return 0


def cmd_say(args: argparse.Namespace, config: Config) -> int:
    from voxlab.dialogue.parser import parse_dialogue

    VoiceManager(config.voices_dir).get(args.voice)  # fail early on unknown voices/styles
    header = "|".join(["VOZ", *args.param])
    dialogue = parse_dialogue(f"[{header}]\n{args.text}\n")
    output = args.output or config.output_dir / f"say_{args.voice.replace(':', '_')}.wav"
    options = GenerateOptions(
        preset=args.preset, output=output, cast={"VOZ": args.voice}, language=args.language
    )
    result = Pipeline(config).generate(dialogue, options)
    print(f"✔ {result.output}  ({result.duration:.1f} s, {result.elapsed:.1f} s)")
    return 0


def cmd_presets(args: argparse.Namespace, config: Config) -> int:
    library = PresetLibrary(config.preset_dirs)
    rows = []
    for preset in library.all():
        effects = " > ".join(step.effect for step in preset.chain)
        rows.append([preset.name, _shorten(preset.description, 45), _shorten(effects, 60)])
    _print_table(["preset", "description", "chain"], rows)
    return 0


def cmd_models(args: argparse.Namespace, config: Config) -> int:
    main = resolve_backend_name(config.tts.backend)
    clone = resolve_clone_backend_name(config.tts.clone_backend)
    if args.download:
        create_backend(config, args.backend or main).download()
    rows = []
    missing = []
    for name in backend_names():
        cls = get_backend_class(name)
        role = "main" if name == main else "clone" if name == clone else ""
        if not cls.is_installed():
            rows.append(
                [
                    name,
                    "-",
                    "-",
                    "-",
                    "-",
                    _yes(cls.capabilities.voice_cloning),
                    "not installed",
                    role,
                ]
            )
            continue
        backend = create_backend(config, name)
        info = backend.model_info()
        downloaded = backend.is_downloaded()
        if role and not downloaded:
            missing.append(name)
        rows.append(
            [
                name,
                info.model_id,
                info.license,
                f"~{info.download_mb} MB",
                info.variant,
                _yes(cls.capabilities.voice_cloning),
                "downloaded" if downloaded else "not downloaded",
                role,
            ]
        )
    _print_table(
        ["backend", "model", "license", "size", "variant", "cloning", "status", "role"], rows
    )
    print(f"\nModel directory: {config.model_dir} ({human_size(dir_size(config.model_dir))})")
    for name in missing:
        print(f"Download with: voxlab models --download --backend {name}")
    return 0


def _yes(flag: bool) -> str:
    return "yes" if flag else "no"


def cmd_benchmark(args: argparse.Namespace, config: Config) -> int:
    from voxlab.benchmark import run_benchmark

    backend = create_backend(config, args.backend)
    if not backend.is_downloaded():
        print("The model is not downloaded; benchmark only uses installed models.")
        print(f"Download with: voxlab models --download --backend {backend.name}")
        return 1
    voice = VoiceManager(config.voices_dir).get(args.voice) if args.voice else None
    if (
        backend.capabilities.voice_cloning
        and not backend.speakers()
        and not (voice and voice.uses_cloning)
    ):
        print(f"Backend {backend.name!r} only clones voices: pass --voice <voice with reference>")
        return 1
    report = run_benchmark(
        backend,
        languages=args.language,
        runs=max(1, args.runs),
        reference_audio=voice.reference if voice else None,
        reference_text=voice.reference_text if voice else None,
    )
    system = report.system
    print(
        f"System : {system['cpu']} ({system['cpu_count']} threads), "
        f"{system['ram_gb']} GB RAM, {system['os']}, Python {system['python']}"
    )
    print("Runtime: " + ", ".join(f"{k}={v}" for k, v in report.runtime.items()))
    print(f"Load   : {report.load_seconds:.2f} s\n")
    _print_table(
        ["lang", "text", "gen (s)", "audio (s)", "RTF"],
        [
            [
                r.language,
                _shorten(r.text, 40),
                f"{r.seconds:.2f}",
                f"{r.audio_seconds:.2f}",
                f"{r.rtf:.3f}",
            ]
            for r in report.results
        ],
    )
    memory = f"{report.peak_memory_mb:.0f} MB" if report.peak_memory_mb else "n/a"
    print(
        f"\nTotal  : {report.total_seconds:.2f} s for {report.total_audio_seconds:.2f} s of "
        f"audio  ->  RTF {report.rtf:.3f} ({1 / report.rtf:.1f}x real time)"
    )
    print(f"Peak memory: {memory}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        print(f"Report written to {args.json}")
    return 0


def cmd_clean(args: argparse.Namespace, config: Config) -> int:
    target = config.model_dir
    size = clean_model_dir(target, dry_run=True)
    if size == 0 and not target.exists():
        print(f"Nothing to clean: {target} does not exist.")
        return 0
    print(f"This will delete {target} ({human_size(size)}).")
    if args.dry_run:
        return 0
    if not args.yes:
        answer = input("Continue? [y/N] ").strip().lower()
        if answer not in ("y", "yes", "s", "si", "sí"):
            print("Aborted.")
            return 1
    freed = clean_model_dir(target)
    print(f"✔ Freed {human_size(freed)}. Models will be downloaded again on next use.")
    return 0


# --- helpers ----------------------------------------------------------------


def _parse_assignments(items: list[str]) -> dict[str, str]:
    cast: dict[str, str] = {}
    for item in items:
        speaker, sep, voice = item.partition("=")
        if not sep or not speaker.strip() or not voice.strip():
            raise VoxLabError(f"--voice expects SPEAKER=VOICE, got {item!r}")
        cast[speaker.strip()] = voice.strip()
    return cast


def _parse_params(items: list[str]) -> dict[str, float | str]:
    params: dict[str, float | str] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key.strip() or not value.strip():
            raise VoxLabError(f"--param expects KEY=VALUE, got {item!r}")
        try:
            params[key.strip().lower()] = float(value)
        except ValueError:
            params[key.strip().lower()] = value.strip()
    return params


def _text_or_file(value: str | None) -> str | None:
    """Return the contents of ``value`` if it names a .txt file, else ``value`` itself."""
    if value and value.lower().endswith(".txt") and "\n" not in value:
        path = Path(value).expanduser()
        if path.is_file():
            return path.read_text(encoding="utf-8")
    return value


def _shorten(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


def _print_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [max(len(str(c)) for c in col) for col in zip(headers, *rows, strict=False)]
    line = "  ".join(h.upper().ljust(w) for h, w in zip(headers, widths, strict=True))
    print(line)
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(row, widths, strict=True)).rstrip())


def _setup_logging(verbose: bool, quiet: bool) -> None:
    # Third-party libraries only speak up for warnings unless --verbose.
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s" if verbose else "%(message)s",
    )
    log.setLevel(logging.DEBUG if verbose else logging.WARNING if quiet else logging.INFO)


if __name__ == "__main__":
    sys.exit(main())
