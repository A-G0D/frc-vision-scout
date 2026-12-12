"""Roll per-match strategy documents up to teams, and compare them with human labels.

A team only receives strategies from tracks whose identity was resolved. Unresolved tracks
are counted separately, never spread over the roster. One match counts once however many
times it was processed, and a team needs several classified matches before it gets a
primary strategy.
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

from frcscout.strategy import report
from frcscout.strategy.classify import LABELS, load_strategy_config

EVENT_SCHEMA = "rebuilt-2026.strategy_event.v1"
_MEAN_FEATURES = ("own_frac", "neutral_frac", "opp_frac", "cycles_per_min", "shadow_frac",
                  "moving_frac")


def load_strategy_docs(scout_dir: str | Path) -> list[tuple[str, dict]]:
    out = []
    for p in sorted(Path(scout_dir).glob("strategy_*.json")):
        with open(p, encoding="utf-8") as f:
            doc = json.load(f)
        if isinstance(doc, dict) and "match_identity" in doc and "robots" in doc:
            out.append((p.name, doc))
    return out


def _match_name(ident: dict) -> str:
    return ident.get("match_short") or ident.get("requested_key") or "?"


def _select(docs: list[tuple[str, dict]], event_key: Optional[str]):
    """Apply the event filter and drop repeat runs of a match (longest window wins)."""
    skipped: list[dict] = []
    event_key = event_key.strip().lower() if event_key else None
    events = {d["match_identity"].get("event_key") for _f, d in docs} - {None}
    if event_key is None:
        if len(events) > 1:
            raise ValueError(f"strategy files span events {sorted(events)}; pass --event")
        event_key = next(iter(events), None)
    best: dict[str, tuple[str, dict]] = {}
    for name, doc in docs:
        ident = doc["match_identity"]
        ev = ident.get("event_key")
        if ev is not None and ev != event_key:
            skipped.append({"file": name, "reason": f"belongs to event {ev}"})
            continue
        if ident.get("agreement") is False:
            skipped.append({"file": name, "reason": "operator match key and broadcast label "
                            f"disagree ({ident.get('requested_key')!r} vs "
                            f"{ident.get('broadcast_label')!r})"})
            continue
        key = _match_name(ident)
        old = best.get(key)
        if old is None:
            best[key] = (name, doc)
            continue
        longer = (doc.get("window") or {}).get("duration_s", 0) > \
            (old[1].get("window") or {}).get("duration_s", 0)
        loser = old[0] if longer else name
        if longer:
            best[key] = (name, doc)
        skipped.append({"file": loser, "reason": f"repeat of match {key}; the longer run is used"})
    return event_key, list(best.values()), skipped


def aggregate_event(docs: list[tuple[str, dict]], event_key: Optional[str] = None,
                    cfg: Optional[dict] = None) -> dict:
    ac = (cfg or load_strategy_config())["aggregate"]
    event_key, used, skipped = _select(docs, event_key)
    entries: dict[int, list[tuple[dict, dict]]] = defaultdict(list)   # team -> (row, features)
    rostered: Counter = Counter()
    loose: Counter = Counter()
    n_loose = 0
    matches = []
    for name, doc in used:
        ident = doc["match_identity"]
        for side in ("red", "blue"):
            rostered.update(set(doc["roster"].get(side) or []))
        n_res = 0
        for r in doc["robots"].values():
            s, who = r["strategy"], r["identity"]
            if not who["resolved"]:
                n_loose += 1
                if s["label"]:
                    loose[s["label"]] += 1
                continue
            n_res += 1
            entries[int(who["team"])].append(({
                "match_key": ident.get("tba_key") or ident.get("requested_key"),
                "track_id": r["track_id"], "label": s["label"], "status": s["status"],
                "abstain_reason": s["abstain_reason"], "score": s["score"],
                "identity_method": who["method"]}, r["features"]))
        matches.append({"match_key": ident.get("requested_key"), "tba_key": ident.get("tba_key"),
                        "file": name, "n_tracks": doc["summary"]["n_tracks"],
                        "n_classified": doc["summary"]["n_classified"], "n_resolved": n_res})

    teams = {str(t): _team_row(t, entries.get(t, []), rostered.get(t, 0), ac)
             for t in sorted(set(entries) | {int(t) for t in rostered})}
    notes = ["Strategy is descriptive, not a rating: no label is better than another.",
             "No accuracy has been measured. Use `compare` with human labels."]
    if any(m["tba_key"] is None for m in matches):
        notes.append("Some matches have no TBA key, so their event is the operator's claim.")
    return {
        "schema_version": EVENT_SCHEMA, "event_key": event_key, "n_matches": len(used),
        "matches": matches, "skipped": skipped, "teams": teams,
        "unattributed": {"tracks": n_loose, "classified": sum(loose.values()),
                         "label_counts": dict(loose),
                         "needs": "a track-to-team assignment (--assign TRACK=TEAM)"},
        "notes": notes,
    }


def _team_row(team: int, entries: list[tuple[dict, dict]], n_rostered: int, ac: dict) -> dict:
    rows = [r for r, _f in entries]
    classified = [(r, f) for r, f in entries if r["status"] == "classified"]
    labels = Counter(r["label"] for r, _f in classified)
    n = len(classified)
    primary = share = reason = None
    if not rows:
        status, reason = "insufficient", "no track was identified as this team"
    elif n < ac["min_matches"]:
        status = "insufficient"
        reason = f"{n} classified match(es), {ac['min_matches']} needed"
    else:
        top, count = sorted(labels.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        share = round(count / n, 3)
        if share >= ac["min_share"]:
            status, primary = "aggregated", top
        else:
            status = "varied"
            reason = f"most common label {top} holds only {count} of {n} matches"
    means: dict[str, Optional[float]] = {}
    for k in _MEAN_FEATURES:
        vals = [f[k] for _r, f in classified if f.get(k) is not None]
        means[k] = round(statistics.fmean(vals), 4) if vals else None
    return {
        "team": team, "status": status, "primary_strategy": primary, "primary_share": share,
        "reason": reason, "matches_rostered": n_rostered, "matches_observed": len(rows),
        "matches_classified": n, "matches_abstained": len(rows) - n,
        "label_counts": dict(labels),
        "abstain_reasons": dict(Counter(r["abstain_reason"] for r in rows
                                        if r["status"] == "abstained")),
        "features_mean": means, "matches": rows,
    }


def write_event(doc: dict, outdir: str | Path) -> dict:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / "event_strategy"
    with open(f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    return {"json": f"{stem}.json", "csv": report.write_event_csv(doc, f"{stem}.csv"),
            "html": report.write_event_html(doc, f"{stem}.html")}


# ───────────────────────────── human-label comparison ────────────────────────
def compare_labels(docs: list[tuple[str, dict]], labels_csv: str | Path) -> dict:
    """Agreement with a human-labelled CSV (columns match_key, track_id, label). The label
    may be ``other`` when none fits; the classifier is then right to abstain. Coverage and
    agreement are reported together because abstaining trades one for the other."""
    by_key: dict[str, dict] = {}
    for _name, doc in docs:
        ident = doc["match_identity"]
        for k in (ident.get("requested_key"), ident.get("tba_key"), ident.get("match_short")):
            if k:
                by_key.setdefault(k, doc)
    with open(labels_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = {"match_key", "track_id", "label"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{labels_csv}: missing columns {sorted(missing)}")
        rows = list(reader)

    allowed = set(LABELS) | {"other"}
    n = classified = agree = 0
    confusion: dict[str, Counter] = defaultdict(Counter)
    unmatched = []
    for row in rows:
        human = (row["label"] or "").strip().lower()
        if human not in allowed:
            raise ValueError(f"{labels_csv}: unknown label {human!r}; use {sorted(allowed)}")
        key, tid = (row["match_key"] or "").strip(), (row["track_id"] or "").strip()
        robot = (by_key.get(key) or {}).get("robots", {}).get(tid)
        if robot is None:
            unmatched.append({"match_key": key, "track_id": tid})
            continue
        n += 1
        pred = robot["strategy"]["label"]
        confusion[human][pred or "abstained"] += 1
        if pred:
            classified += 1
            agree += int(pred == human)
    return {
        "n_labels": len(rows), "n_compared": n, "n_unmatched": len(unmatched),
        "unmatched": unmatched, "n_classified": classified,
        "coverage": round(classified / n, 4) if n else None,
        "n_agree": agree,
        "agreement_when_classified": round(agree / classified, 4) if classified else None,
        "confusion": {h: dict(c) for h, c in confusion.items()},
        "note": "Only held-out matches count as validation. Labels used to tune "
                "configs/strategy.yaml do not.",
    }


__all__ = ["aggregate_event", "load_strategy_docs", "write_event", "compare_labels"]
