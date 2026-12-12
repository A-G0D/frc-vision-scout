"""One match: saved tracks + match record -> strategy document.

Keeps four facts apart, each with its own provenance: the match (``match_identity``), the
teams on the field (``roster``), which track is which team (``robots[*].identity``) and the
broadcast scores (``scores``). A strategy belongs to a TRACK; it only becomes a team's
strategy through a resolved identity.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

from frcscout.fuse.match_id import match_identity
from frcscout.strategy import report
from frcscout.strategy.calibration import FieldCalibration
from frcscout.strategy.classify import classify, load_strategy_config
from frcscout.strategy.features import (
    compute_features, infer_match_phases, load_samples, opponent_index,
)
from frcscout.strategy.recorder import tracks_filename
from frcscout.strategy.zones import FieldZones

STRATEGY_SCHEMA = "rebuilt-2026.strategy.v1"
OPERATOR = "operator"
_RESOLVED_METHODS = ("anchor", "elimination", OPERATOR)
_MIN_ID_CONFIDENCE = 0.5             # same floor as MetricsAggregator.MIN_ID_CONFIDENCE
_ROBOTS_PER_ALLIANCE = 3


class AssignmentError(ValueError):
    """An operator track->team assignment contradicts the match."""


def parse_assignments(items: Optional[list[str]]) -> dict[int, int]:
    """["0=254", "3=1678"] -> {0: 254, 3: 1678}."""
    out: dict[int, int] = {}
    for item in items or []:
        tid, sep, team = item.partition("=")
        if not sep or not tid.strip().isdigit() or not team.strip().isdigit():
            raise AssignmentError(f"bad assignment {item!r}; expected TRACK=TEAM, e.g. 0=254")
        if int(tid) in out:
            raise AssignmentError(f"track {int(tid)} is assigned twice")
        out[int(tid)] = int(team)
    return out


def _roster(record: dict) -> dict:
    r = record.get("roster")
    if r:
        return {"red": list(r.get("red") or []), "blue": list(r.get("blue") or []),
                "source": r.get("source") or "none"}
    exp = record.get("expected_alliances") or {}         # records written before `roster`
    red, blue = list(exp.get("red") or []), list(exp.get("blue") or [])
    return {"red": red, "blue": blue, "source": "hud_ocr" if red or blue else "none"}


def _identities(tracks: dict[int, Optional[str]], record: dict, roster: dict,
                assignments: dict[int, int], notes: list[str]) -> dict[int, dict]:
    robots = record.get("robots") or {}
    out: dict[int, dict] = {}
    for tid, alliance in tracks.items():
        r = robots.get(str(tid)) or robots.get(tid) or {}
        team, method = r.get("team"), r.get("id_method") or "unknown"
        conf = float(r.get("id_confidence") or 0.0)
        ok = team is not None and method in _RESOLVED_METHODS and conf >= _MIN_ID_CONFIDENCE
        if ok and method == "elimination" \
                and len(set(roster.get(alliance) or [])) != _ROBOTS_PER_ALLIANCE:
            ok = False
            notes.append(f"track {tid}: ignored team {team} by elimination because the "
                         f"{alliance} roster does not have three teams")
        out[tid] = {"team": int(team) if ok else None, "method": method if ok else "unknown",
                    "confidence": conf if ok else 0.0, "resolved": ok}

    for tid, team in assignments.items():
        if tid not in tracks:
            raise AssignmentError(f"track {tid} does not exist; tracks are {sorted(tracks)}")
        alliance = tracks[tid]
        known = roster.get(alliance) if alliance else None
        if known and team not in known:
            raise AssignmentError(f"team {team} is not on the {alliance} roster {known} "
                                  f"that track {tid} belongs to")
        prev = out[tid]["team"]
        if prev is not None and prev != team:
            notes.append(f"track {tid}: operator assignment {team} replaced {prev} "
                         f"({out[tid]['method']})")
        out[tid] = {"team": team, "method": OPERATOR, "confidence": 1.0, "resolved": True}
    owners = Counter(i["team"] for i in out.values() if i["team"] is not None)
    dup = [t for t, n in owners.items() if n > 1]
    if dup:
        raise AssignmentError(f"teams {dup} are assigned to more than one track")
    return out


def _scores(record: dict) -> dict:
    if record.get("scores"):
        return record["scores"]
    return {a: {"value": None, "available": False, "needs": "broadcast HUD OCR (--hud)",
                "source": None, "is_final": False} for a in ("red", "blue")}


def build_strategy_doc(tracks_doc: dict, record: Optional[dict] = None,
                       calib: Optional[FieldCalibration] = None,
                       assignments: Optional[dict[int, int]] = None,
                       cfg: Optional[dict] = None, zones: Optional[FieldZones] = None) -> dict:
    """Classify every track of one match. Raises ValueError subclasses on contradictory
    input (bad calibration frame size, impossible assignment)."""
    record = record or {}
    cfg = cfg or load_strategy_config()
    zones = zones or FieldZones.from_tag_map()
    notes: list[str] = []
    hz = float(tracks_doc.get("sample_hz") or 10.0)

    samples, sources = load_samples(tracks_doc, zones, cfg["tracks"]["bounds_tol_m"], calib)
    if calib is not None:
        notes.append("Positions use the operator calibration for every sample. It is only "
                     "valid while the camera does not pan, zoom or cut.")
        if not (calib.frame_wh and tracks_doc.get("frame_wh")):
            notes.append("Frame size unknown on one side; calibration resolution not checked.")
    if tracks_doc.get("truncated"):
        notes.append("Track recording hit its row limit; the end of the match is missing.")

    phases = infer_match_phases(samples)
    excluded = set(cfg.get("exclude_match_phases") or [])
    kept = [s for s in samples if phases[s.t] not in excluded]
    if len(kept) < len(samples):
        notes.append(f"Excluded match phases: {', '.join(sorted(excluded))}.")
    elif samples and all(p is None for p in phases.values()):
        notes.append("Match phase unknown (no usable timer); AUTO and any pre-match or "
                     "post-match footage in the clip are included.")

    t0, t1 = (kept[0].t, kept[-1].t) if kept else (0.0, 0.0)
    duration = t1 - t0
    index = opponent_index(kept)
    by_tid: dict[int, list] = defaultdict(list)
    for s in kept:
        by_tid[s.tid].append(s)
    # tracks that only existed in an excluded phase are still listed (and will abstain)
    tracks: dict[int, Optional[str]] = {}
    for s in samples:
        if s.alliance or s.tid not in tracks:
            tracks[s.tid] = s.alliance

    roster = _roster(record)
    idents = _identities(tracks, record, roster, assignments or {}, notes)

    robots: dict[str, dict] = {}
    for tid in sorted(tracks):
        feats, quality = compute_features(by_tid[tid], index, zones, cfg, duration, hz)
        quality["alliance"] = quality["alliance"] or tracks[tid]
        robots[str(tid)] = {
            "track_id": tid, "alliance": tracks[tid], "identity": idents[tid],
            "strategy": classify(feats, quality, cfg), "features": feats, "quality": quality,
            "timeline": _timeline(by_tid[tid], index, zones, cfg, t0, t1, hz),
        }

    reasons = Counter(r["strategy"]["abstain_reason"] for r in robots.values()
                      if r["strategy"]["status"] == "abstained")
    n_class = sum(r["strategy"]["status"] == "classified" for r in robots.values())
    key = tracks_doc.get("match_key") or record.get("match_key") or "match"
    identity = record.get("match_identity") or match_identity(
        key, None, (record.get("overlay") or {}).get("match_label"))
    if identity.get("agreement") is False:
        notes.append("The operator's match key and the broadcast label disagree. Check the "
                     "clip before using this match in an event roll-up.")
    metric = any(s.usable for s in kept)
    return {
        "schema_version": STRATEGY_SCHEMA,
        "match_identity": identity,
        "roster": roster,
        "scores": _scores(record),
        "geometry": {
            "mode": ("calib" if calib is not None else "tag") if metric else "none",
            "length_m": zones.length_m, "width_m": zones.width_m, "zones": zones.as_dicts(),
            "sample_counts": sources,
            "calibration": calib.summary() if calib is not None else None,
        },
        "window": {"t_start_s": round(t0, 2), "t_end_s": round(t1, 2),
                   "duration_s": round(duration, 2), "sample_hz": hz},
        "robots": robots,
        "summary": {"n_tracks": len(robots), "n_classified": n_class,
                    "n_abstained": len(robots) - n_class, "abstain_reasons": dict(reasons)},
        "config": cfg,
        "notes": notes + ["Rule scores are rule strength on hand-set thresholds, not "
                          "probabilities. No accuracy has been measured."],
    }


def _timeline(track: list, index: dict, zones: FieldZones, cfg: dict,
              t0: float, t1: float, hz: float) -> list[dict]:
    """The same rules per window, so a mid-match change of role is visible."""
    tc = cfg["timeline"]
    width = float(tc["window_s"])
    out = []
    a = t0
    while a < t1:
        b = min(a + width, t1)
        if b - a < tc["min_usable_s"]:                   # a tail too short to ever classify
            break
        part = [s for s in track if a <= s.t < b]
        feats, quality = compute_features(part, index, zones, cfg, b - a, hz)
        quality["alliance"] = quality["alliance"] or next(
            (s.alliance for s in track if s.alliance), None)
        res = classify(feats, quality, cfg, min_usable_s=tc["min_usable_s"])
        out.append({"t_start_s": round(a, 2), "t_end_s": round(b, 2), "label": res["label"],
                    "status": res["status"], "abstain_reason": res["abstain_reason"]})
        a += width
    return out


# ─────────────────────────────────── files ───────────────────────────────────
def load_match_files(record_path: Optional[str | Path] = None,
                     tracks_path: Optional[str | Path] = None) -> tuple[dict, dict]:
    """(tracks document, match record). Given only a record, its tracks file is looked up
    next to it; given only tracks, the record is empty and identities stay unresolved."""
    record: dict = {}
    if record_path is not None:
        with open(record_path, encoding="utf-8") as f:
            record = json.load(f)
    if tracks_path is None:
        if record_path is None:
            raise ValueError("need a match record or a tracks file")
        name = record.get("tracks_file") or tracks_filename(record.get("match_key") or "match")
        tracks_path = Path(record_path).parent / name
    with open(tracks_path, encoding="utf-8") as f:
        tracks = json.load(f)
    if record and record.get("match_key") != tracks.get("match_key"):
        raise ValueError(f"record is for {record.get('match_key')!r} but tracks are for "
                         f"{tracks.get('match_key')!r}")
    return tracks, record


def write_strategy(doc: dict, outdir: str | Path) -> dict:
    """Write strategy_<key>.{json,csv,html} next to the match files."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"strategy_{doc['match_identity']['requested_key']}"
    jpath = f"{stem}.json"
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    return {"json": jpath, "csv": report.write_match_csv(doc, f"{stem}.csv"),
            "html": report.write_match_html(doc, f"{stem}.html")}


__all__ = ["build_strategy_doc", "load_match_files", "write_strategy", "parse_assignments",
           "AssignmentError", "STRATEGY_SCHEMA"]
