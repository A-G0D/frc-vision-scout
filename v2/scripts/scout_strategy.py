"""scout_strategy — offline strategy scouting on saved tracks (no video, model or network).

run_scout.py writes tracks_<key>.json and a first strategy report. Use this to re-classify
a match after adding a calibration or naming tracks, and to roll an event up to teams.

    # one match: add a fixed-camera calibration and name two tracks
    PYTHONPATH=src python scripts/scout_strategy.py match \
        --record data/scout_out/match_qual56.json \
        --field-calib calib.json --assign 0=7907 --assign 3=8889

    # every strategy_*.json in a directory -> per-team table
    PYTHONPATH=src python scripts/scout_strategy.py event \
        --scout-dir data/scout_out --event 2026ctwat

    # agreement with human labels (CSV: match_key,track_id,label)
    PYTHONPATH=src python scripts/scout_strategy.py compare \
        --scout-dir data/scout_out --labels human_labels.csv

Re-running ``match`` replaces that match's strategy files, so pass every --assign again.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

# make `frcscout` importable when run as a plain script (PYTHONPATH=src also works)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from frcscout.strategy.aggregate import (  # noqa: E402
    aggregate_event, compare_labels, load_strategy_docs, write_event,
)
from frcscout.strategy.calibration import load_calibration  # noqa: E402
from frcscout.strategy.classify import load_strategy_config  # noqa: E402
from frcscout.strategy.match import (  # noqa: E402
    build_strategy_doc, load_match_files, parse_assignments, write_strategy,
)


def print_match_summary(doc: dict) -> None:
    ident = doc["match_identity"]
    print(f"[strategy] match={ident['requested_key']} tba={ident.get('tba_key') or 'unknown'} "
          f"geometry={doc['geometry']['mode']} window={doc['window']['duration_s']}s", flush=True)
    for r in doc["robots"].values():
        s, who = r["strategy"], r["identity"]
        team = f"team {who['team']} ({who['method']})" if who["resolved"] else "team unresolved"
        what = (f"{s['label']} (rule strength {s['score']:.2f})" if s["label"]
                else f"ABSTAINED {s['abstain_reason']}: {s['abstain_detail']}")
        print(f"  {r['alliance'] or '?':<4} track {r['track_id']:<3} {team}: {what}", flush=True)
    for n in doc["notes"]:
        print(f"  note: {n}", flush=True)


def cmd_match(a) -> int:
    tracks, record = load_match_files(a.record, a.tracks)
    doc = build_strategy_doc(
        tracks, record,
        calib=load_calibration(a.field_calib) if a.field_calib else None,
        assignments=parse_assignments(a.assign),
        cfg=load_strategy_config(a.strategy_config))
    print_match_summary(doc)
    paths = write_strategy(doc, a.out_dir or Path(a.record or a.tracks).parent)
    for p in paths.values():
        print(f"wrote {p}")
    return 0


def cmd_event(a) -> int:
    docs = load_strategy_docs(a.scout_dir)
    if not docs:
        print(f"no strategy_*.json in {a.scout_dir}; run run_scout.py or `match` first",
              file=sys.stderr)
        return 2
    doc = aggregate_event(docs, a.event, load_strategy_config(a.strategy_config))
    n_prim = sum(1 for t in doc["teams"].values() if t["primary_strategy"])
    print(f"event={doc['event_key']} matches={doc['n_matches']} teams={len(doc['teams'])} "
          f"with_primary_strategy={n_prim} unattributed_tracks={doc['unattributed']['tracks']}")
    for s in doc["skipped"]:
        print(f"skipped {s['file']}: {s['reason']}")
    for p in write_event(doc, a.out_dir or a.scout_dir).values():
        print(f"wrote {p}")
    return 0


def cmd_compare(a) -> int:
    res = compare_labels(load_strategy_docs(a.scout_dir), a.labels)
    out = Path(a.out or Path(a.scout_dir) / "label_agreement.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(f"labels={res['n_labels']} compared={res['n_compared']} "
          f"coverage={res['coverage']} agreement_when_classified="
          f"{res['agreement_when_classified']} (n={res['n_classified']})")
    print(f"note: {res['note']}")
    print(f"wrote {out}")
    return 0 if res["n_compared"] else 2


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Offline strategy scouting on saved tracks.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("match", help="classify one match from its saved tracks")
    m.add_argument("--record", default=None, help="match_<key>.json (tracks found beside it)")
    m.add_argument("--tracks", default=None, help="tracks_<key>.json, if not beside the record")
    m.add_argument("--field-calib", dest="field_calib", default=None,
                   help="fixed-camera calibration JSON (see strategy/calibration.py)")
    m.add_argument("--assign", action="append", metavar="TRACK=TEAM",
                   help="name a track; repeatable")
    m.add_argument("--out-dir", dest="out_dir", default=None, help="default: input directory")
    m.add_argument("--strategy-config", dest="strategy_config", default=None)
    m.set_defaults(fn=cmd_match)

    e = sub.add_parser("event", help="aggregate strategy_*.json into a team table")
    e.add_argument("--scout-dir", dest="scout_dir", default="data/scout_out")
    e.add_argument("--event", default=None, help="TBA event key, e.g. 2026ctwat")
    e.add_argument("--out-dir", dest="out_dir", default=None, help="default: --scout-dir")
    e.add_argument("--strategy-config", dest="strategy_config", default=None)
    e.set_defaults(fn=cmd_event)

    c = sub.add_parser("compare", help="measure agreement with human labels")
    c.add_argument("--scout-dir", dest="scout_dir", default="data/scout_out")
    c.add_argument("--labels", required=True, help="CSV with match_key,track_id,label")
    c.add_argument("--out", default=None, help="default: <scout-dir>/label_agreement.json")
    c.set_defaults(fn=cmd_compare)

    a = ap.parse_args(argv)
    if a.cmd == "match" and not (a.record or a.tracks):
        ap.error("match needs --record or --tracks")
    try:
        return a.fn(a)
    except (ValueError, OSError) as e:      # bad input: say what, without a traceback
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
