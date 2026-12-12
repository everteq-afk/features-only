# SPDX-License-Identifier: Apache-2.0
"""Command line: python -m featuresonly <command>."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from . import features, linkage, pipeline, retention, synth


def cmd_synth(args: argparse.Namespace) -> None:
    """Write synthetic raw recordings into an inbox folder."""
    inbox = Path(args.inbox)
    inbox.mkdir(parents=True, exist_ok=True)
    for pid in range(args.people):
        person = synth.make_person(pid, args.seed)
        for session in range(args.sessions):
            stem = f"p{pid:04d}_s{session}"
            (inbox / f"{stem}_tongue.png").write_bytes(synth.png_bytes(synth.render_tongue(person, session, args.seed)))
            (inbox / f"{stem}_face.png").write_bytes(synth.png_bytes(synth.render_face(person, session, args.seed)))
            (inbox / f"{stem}_pulse.npy").write_bytes(synth.npy_bytes(synth.render_pulse(person, session, args.seed)))
    print(f"wrote {args.people * args.sessions * 3} raw recordings to {inbox}")


def cmd_extract(args: argparse.Namespace) -> None:
    """Extract features from every raw recording in the inbox, then delete the recording."""
    written = pipeline.process_inbox(Path(args.inbox), Path(args.out), correct=not args.no_correction)
    left = [p for p in Path(args.inbox).iterdir()]
    print(f"wrote {len(written)} feature records to {args.out}; {len(left)} raw files left in the inbox")


def cmd_retention(args: argparse.Namespace) -> None:
    result = retention.run_all(Path(args.work), args.seed)
    print(json.dumps(result, indent=1))
    sys.exit(0 if result["passed"] else 1)


def cmd_linkage(args: argparse.Namespace) -> None:
    print(json.dumps(linkage.evaluate(linkage.load_records(Path(args.features))), indent=1))


def _colour_errors(features_dir: Path) -> tuple[float, float]:
    before, after = [], []
    for path in Path(features_dir).glob("*.json"):
        f = json.loads(path.read_text(encoding="utf-8"))["features"]
        if "card_error_before" in f:
            before.append(f["card_error_before"])
            after.append(f["card_error_after"])
    return float(np.mean(before)), float(np.mean(after))


def _uncorrected_colour_linkage(people: int, seed: int) -> float:
    """Colour-only linkage when the colour-card correction is switched off."""
    rows = {0: [], 1: []}
    for pid in range(people):
        person = synth.make_person(pid, seed)
        for session in (0, 1):
            t = features.tongue_features(synth.render_tongue(person, session, seed), correct=False)
            f = features.face_features(synth.render_face(person, session, seed), correct=False)
            merged = {**t, **f}
            rows[session].append([merged[k] for k in sorted(features.COLOUR_KEYS)])
    return linkage.nearest_neighbour_accuracy(np.array(rows[0]), np.array(rows[1]))


def cmd_all(args: argparse.Namespace) -> None:
    """One command: synthetic data, extraction, retention test, linkage demo, result tables."""
    work, results_dir = Path(args.work), Path(args.results)
    if work.exists():
        shutil.rmtree(work)
    results_dir.mkdir(parents=True, exist_ok=True)

    inbox, feats = work / "run" / "inbox", work / "run" / "features"
    cmd_synth(argparse.Namespace(inbox=inbox, people=args.people, sessions=2, seed=args.seed))
    raw_count = len(list(inbox.iterdir()))
    pipeline.process_inbox(inbox, feats)
    raw_left = len(list(inbox.iterdir()))
    print(f"extracted {raw_count} recordings; {raw_left} raw files left")

    err_before, err_after = _colour_errors(feats)
    link = linkage.evaluate(linkage.load_records(feats))
    uncorrected = _uncorrected_colour_linkage(args.people, args.seed)
    kept = retention.run_all(work / "retention", args.seed)

    results = {
        "settings": {"people": args.people, "sessions": 2, "seed": args.seed},
        "extraction": {"raw_recordings": raw_count, "raw_left_after_extraction": raw_left},
        "colour_card_error": {"before": round(err_before, 2), "after": round(err_after, 2)},
        "linkage": link,
        "linkage_colour_only_uncorrected": uncorrected,
        "retention": kept,
    }
    results = _rounded(results)
    (results_dir / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    (results_dir / "RESULTS.md").write_text(_markdown(results), encoding="utf-8")
    print(_markdown(results))
    ok = kept["passed"] and raw_left == 0
    print("RESULT:", "all checks passed" if ok else "A CHECK FAILED")
    sys.exit(0 if ok else 1)


def _rounded(value):
    """Round every float so that result files are identical across machines."""
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    return value


def _pct(x: float) -> str:
    return f"{100 * x:.1f} %"


def _markdown(r: dict) -> str:
    link, cat, ret = r["linkage"], r["linkage"]["categories"], r["retention"]
    lines = [
        "<!-- SPDX-License-Identifier: CC-BY-4.0 -->",
        "# Results (synthetic data)",
        "",
        "Generated by `python -m featuresonly all`. Every number below comes from invented data and",
        "placeholder feature extractors. It shows that the pipeline and the measurements run; it is",
        "not evidence about real people.",
        "",
        f"Settings: {r['settings']['people']} synthetic people, 2 sessions each, seed {r['settings']['seed']}.",
        "",
        "## Extract and forget",
        "",
        f"- Raw recordings processed: {r['extraction']['raw_recordings']}",
        f"- Raw recordings left afterwards: {r['extraction']['raw_left_after_extraction']}",
        f"- Mean colour-card error (CIE76): {r['colour_card_error']['before']} before correction, "
        f"{r['colour_card_error']['after']} after",
        "",
        "## Retention test",
        "",
        f"- Clean pipeline: {len(ret['clean']['findings'])} findings in {ret['clean']['files_scanned']} files scanned",
    ]
    for label, outcome in ret["faulty"].items():
        lines.append(f"- {label.capitalize()}: {'caught' if outcome['caught'] else 'MISSED'} "
                     f"({len(outcome['findings'])} findings)")
    lines += [
        f"- Overall: {'passed' if ret['passed'] else 'FAILED'}",
        "",
        "## Linkage demonstration",
        "",
        f"Share of people matched to their own earlier record. Chance is {_pct(link['chance'])}.",
        "",
        "| Features released | Linkage accuracy |",
        "|---|---|",
        f"| All numeric features | {_pct(link['numeric']['all'])} |",
        f"| Tongue only | {_pct(link['numeric']['tongue'])} |",
        f"| Face only | {_pct(link['numeric']['face'])} |",
        f"| Pulse only | {_pct(link['numeric']['pulse'])} |",
        f"| Colour features only, colour-corrected | {_pct(link['numeric']['colour_only'])} |",
        f"| Colour features only, not corrected | {_pct(r['linkage_colour_only_uncorrected'])} |",
        f"| Coarse categories only | {_pct(cat['accuracy'])} |",
        "",
        f"Coarse categories take {cat['distinct_combinations']} distinct combinations in this population and "
        f"carry {cat['entropy_bits']:.1f} bits per release, against {cat['max_bits']:.1f} bits needed to single "
        "out one person.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="featuresonly", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("all", help="run everything and rebuild the result tables")
    p.add_argument("--work", default="work")
    p.add_argument("--results", default="results")
    p.add_argument("--people", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_all)

    p = sub.add_parser("synth", help="write synthetic raw recordings to an inbox")
    p.add_argument("--inbox", default="work/inbox")
    p.add_argument("--people", type=int, default=20)
    p.add_argument("--sessions", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("extract", help="extract features from an inbox and delete the raw recordings")
    p.add_argument("--inbox", default="work/inbox")
    p.add_argument("--out", default="work/features")
    p.add_argument("--no-correction", action="store_true", help="skip the colour-card correction")
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser("retention-test", help="plant canaries and search for leftovers")
    p.add_argument("--work", default="work/retention")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_retention)

    p = sub.add_parser("linkage", help="linkage demonstration on a folder of feature records")
    p.add_argument("--features", default="work/features")
    p.set_defaults(func=cmd_linkage)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
