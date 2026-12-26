"""
Command line of NeuroScope.

    python -m neuroscope app                      open the app
    python -m neuroscope report FILE...           analyse without the app
    python -m neuroscope sources                  list data sources
    python -m neuroscope case-study               repeat the eyes study
    python -m neuroscope lesson                   repeat the lesson in the world
    python -m neuroscope learn --list             experiments of the learning lab
    python -m neuroscope learn habituation        run one of them
    python -m neuroscope methods docs/METHODS.md  write the methods document
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from neuroscope import __version__


def _report(args: argparse.Namespace) -> int:
    from neuroscope.core.pipeline import AnalysisSettings, run_analysis
    from neuroscope.core.recording import OTHER
    from neuroscope.exports.files import bundle, safe_name
    from neuroscope.exports.report import figure_images, pdf_report
    from neuroscope.integrations.sources import open_file

    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    failures = 0
    for path in args.files:
        try:
            recording = open_file(
                path, sampling_rate_hz=args.rate, units=args.units,
                modality=args.modality or OTHER, time_unit=args.time_unit,
                max_signal_s=args.seconds,
            )
            result = run_analysis(recording, AnalysisSettings(
                mains_hz=args.mains, max_signal_s=args.seconds,
            ))
            report = pdf_report(result)
            place = Path(path)
            title = place.name if place.is_dir() else place.stem
            target = folder / f"{safe_name(title)}_neuroscope"
            number = 2
            base = target.name
            while Path(f"{target}.zip").exists():
                target = folder / f"{base}_{number}"
                number += 1
            Path(f"{target}.pdf").write_bytes(report)
            Path(f"{target}.zip").write_bytes(
                bundle(result, figure_images(result), report)
            )
        except (ValueError, OSError) as error:
            print(f"{path}: {error}", file=sys.stderr)
            failures += 1
            continue
        print(f"{path}: {recording.origin} data, "
              f"{recording.duration_s:.1f} s, saved as {target}.pdf and .zip")
        for part, reason in result.skipped.items():
            print(f"  {part} skipped. {reason}")
    return 1 if failures else 0


def _case_study(args: argparse.Namespace) -> int:
    from neuroscope.case_studies import eyes

    people = list(range(1, args.people + 1))
    if args.download:
        size = len(people) * eyes.PERSON_BYTES / 1e6
        print(f"Downloading {2 * len(people)} files, about {size:.0f} MB, "
              f"from {eyes.BASE_URL}")
        print(f"Licence: {eyes.DATASET['license']}")
        eyes.download(people, args.folder, confirmed=True)
    try:
        results = eyes.run(people, args.folder)
    except (ValueError, OSError) as error:
        print(f"{error}\nAdd --download to get the recordings first.",
              file=sys.stderr)
        return 1
    print(f"{results['people']} people. Alpha power rose in "
          f"{results['rose']} of them. Median change "
          f"{results['median_db']:+.2f} dB "
          f"({results['low_db']:+.2f} to {results['high_db']:+.2f}), "
          f"p = {results['p_value']:.2g}.")
    if args.output:
        eyes.save(results, args.output)
        print(f"Saved as {args.output}")
    return 0


def _sources(args: argparse.Namespace) -> int:
    from neuroscope.integrations.sources import source_statuses
    for name, found in source_statuses().items():
        print(f"{name}: {found.state}\n    {found.message}")
    return 0


def _methods(args: argparse.Namespace) -> int:
    from neuroscope.core.methods import as_markdown
    Path(args.path).write_text(as_markdown(), encoding="utf-8")
    return 0


def _app(args: argparse.Namespace) -> int:
    return subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        str(Path(__file__).with_name("app.py")),
        "--server.address", "localhost",
        "--browser.gatherUsageStats", "false",
    ]).returncode


def _lesson(args: argparse.Namespace) -> int:
    from neuroscope.case_studies import first_lesson
    from neuroscope.core.teaching import Lesson, teach

    played = teach(Lesson())
    first_lesson.FILE.write_text(played.to_json(), encoding="utf-8")
    print(played.summary().round(1).to_string())
    return 0


def _piano(args: argparse.Namespace) -> int:
    """Both networks as one file, which the web page of the piano reads."""
    import json

    from neuroscope.learning.piano import culture, network

    played = culture.practise(culture.Practice(seed=args.seed))
    composer = network.train(seed=args.seed)
    for condition in culture.CONDITIONS:
        print(f"{condition:26} {played.level(condition, False).mean():4.0f}% "
              f"-> {played.level(condition).mean():4.0f}%")
    if args.output:
        Path(args.output).write_text(json.dumps({
            "origin": "synthetic", "keys": culture.KEYS,
            "right": [culture.KEYS.index(n) for n in culture.PHRASE],
            "takes": played.takes, "sleep": played.sleep,
            "composer": json.loads(composer.to_json()),
        }, separators=(",", ":")), encoding="utf-8")
        print(f"Written to {args.output}")
    return 0


def _learn(args: argparse.Namespace) -> int:
    from dataclasses import fields, replace

    from neuroscope.learning import engine
    from neuroscope.learning.files import session_zip

    if args.list or not args.experiment:
        for key, experiment in engine.EXPERIMENTS.items():
            print(f"{key:<16} {experiment.title}")
            for f in fields(experiment.settings):
                about = f.metadata
                allowed = (" or ".join(about["choices"]) if about["choices"]
                           else f"{about['low']:g} to {about['high']:g}")
                print(f"    {f.name} = {f.default}   "
                      f"{about['label']}: {allowed}")
        return 0
    try:
        experiment, settings = engine.prepare(args.experiment, None)
        known = {f.name: f.default for f in fields(settings)}
        for text in args.set:
            name, equals, value = text.partition("=")
            if not equals or name not in known:
                raise ValueError(f"{text!r} is not a setting of "
                                 f"{args.experiment}. See: learn --list")
            try:
                value = type(known[name])(value)
            except ValueError:
                raise ValueError(f"{value!r} is not a value for "
                                 f"{name}.") from None
            settings = replace(settings, **{name: value})
        session = engine.run(args.experiment, settings, args.cultures,
                             args.seed)
        print(f"{experiment.title}, {session.origin} data, "
              f"{session.cultures} cultures for each group, seed "
              f"{session.seed}")
        print(f"Result: {session.verdict}\n{session.statement}\n"
              f"{session.caution}\n")
        print(session.tests.round(4).to_string(index=False))
        if args.output:
            folder = Path(args.output)
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / f"{session.key}.zip"
            target.write_bytes(session_zip(session, spikes=args.spikes))
            print(f"\nSaved as {target}")
    except (ValueError, OSError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="neuroscope")
    parser.add_argument("--version", action="version",
                        version=f"NeuroScope {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("app", help="open the app").set_defaults(run=_app)

    report = commands.add_parser(
        "report", help="write a PDF report and a zip for each file"
    )
    report.add_argument("files", nargs="+")
    report.add_argument("-o", "--output", default="reports")
    report.add_argument("--rate", type=float,
                        help="sampling rate in Hz, if the file has none")
    report.add_argument("--units", default="unknown",
                        choices=["unknown", "uV", "mV", "V"])
    report.add_argument("--modality", choices=["mea", "lfp", "eeg"])
    report.add_argument("--time-unit", default="seconds", choices=[
        "seconds", "milliseconds", "microseconds", "samples",
    ])
    report.add_argument("--mains", type=float, default=50.0,
                        help="mains frequency in Hz")
    report.add_argument("--seconds", type=float, default=60.0,
                        help="most signal to analyse")
    report.set_defaults(run=_report)

    commands.add_parser(
        "sources", help="list data sources and their state"
    ).set_defaults(run=_sources)

    study = commands.add_parser(
        "case-study", help="repeat the eyes open against eyes closed study"
    )
    study.add_argument("--download", action="store_true",
                       help="get the recordings from PhysioNet first")
    study.add_argument("--people", type=int, default=30,
                       help="how many people, from the first one")
    study.add_argument("--folder", default="data/eegmmidb")
    study.add_argument("-o", "--output",
                       help="write the results as JSON to this path")
    study.set_defaults(run=_case_study)

    commands.add_parser(
        "lesson", help="repeat the lesson that the 3D world shows"
    ).set_defaults(run=_lesson)

    learn = commands.add_parser(
        "learn", help="run an experiment of the Neural Learning Lab on "
                      "simulated cultures")
    learn.add_argument("experiment", nargs="?")
    learn.add_argument("--list", action="store_true",
                       help="list the experiments and their settings")
    learn.add_argument("--cultures", type=int, default=10,
                       help="cultures in each group")
    learn.add_argument("--seed", type=int, default=1)
    learn.add_argument("--set", action="append", default=[],
                       metavar="NAME=VALUE", help="change a setting")
    learn.add_argument("--spikes", action="store_true",
                       help="add the spikes of the first cultures")
    learn.add_argument("-o", "--output",
                       help="folder for a zip with all results")
    learn.set_defaults(run=_learn)

    piano = commands.add_parser(
        "piano", help="let two simulated networks learn a sonata")
    piano.add_argument("--seed", type=int, default=1)
    piano.add_argument("-o", "--output",
                       help="JSON with what they play, and the sleep")
    piano.set_defaults(run=_piano)

    methods = commands.add_parser("methods", help="write the methods document")
    methods.add_argument("path")
    methods.set_defaults(run=_methods)

    args = parser.parse_args(arguments)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
