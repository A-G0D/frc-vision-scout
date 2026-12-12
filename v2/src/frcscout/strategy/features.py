"""Spatiotemporal features from saved robot tracks.

Only samples that were OBSERVED (not coasting) and METRIC (tag pose, external pose or
operator calibration) and inside the field are "usable". Everything else counts against
coverage instead of being interpreted. Fractions are of usable time, so coverage has to be
read alongside them; ``classify`` gates on it.

Pure python; thresholds come from configs/strategy.yaml.
"""
from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable, Optional

from frcscout.strategy.calibration import FieldCalibration
from frcscout.strategy.recorder import COLUMNS
from frcscout.strategy.zones import (
    NEUTRAL, OPP, OPP_LINE, OWN, OWN_LINE, ZONES, FieldZones,
)

_METRIC_GEO = ("tag", "pose")
_TELEOP_MIN_TIMER_S = 20.0       # AUTO counts down from 0:20, so a higher timer is TELEOP
_ENDGAME_TIMER_S = 30.0


class TracksError(ValueError):
    """The tracks document is malformed."""


@dataclass(frozen=True)
class Sample:
    t: float
    tid: int
    alliance: Optional[str]
    xy: Optional[tuple[float, float]]    # metric field position, or None
    observed: bool
    activity: Optional[str]
    match_phase: Optional[str]
    timer_s: Optional[float]

    @property
    def usable(self) -> bool:
        return self.observed and self.xy is not None


# ───────────────────────────────── loading ───────────────────────────────────
def load_samples(doc: dict, zones: FieldZones, bounds_tol_m: float,
                 calib: Optional[FieldCalibration] = None) -> tuple[list[Sample], dict]:
    """Tracks document -> (time-ordered samples, counts of where positions came from).

    With a calibration, EVERY position is recomputed from the foot pixel so one consistent
    frame is used; mixing two position sources creates jumps where they disagree."""
    cols = {c: i for i, c in enumerate(doc.get("columns") or [])}
    missing = [c for c in COLUMNS if c not in cols]
    if missing:
        raise TracksError(f"tracks document lacks columns {missing}")
    if calib is not None and calib.frame_wh and doc.get("frame_wh") \
            and list(calib.frame_wh) != [int(v) for v in doc["frame_wh"]]:
        raise TracksError(f"calibration is for {list(calib.frame_wh)} frames but the tracks "
                          f"are {doc['frame_wh']}; re-click the points at that resolution")
    counts: Counter = Counter()
    out: list[Sample] = []
    for row in doc.get("rows") or []:
        def g(name, _row=row):
            return _row[cols[name]]
        xy: Optional[tuple[float, float]] = None
        source = g("geo")
        if calib is not None:
            xy = calib.project((float(g("foot_x_px")), float(g("foot_y_px"))))
            source = "calib" if xy is not None else "calib_beyond_horizon"
        elif source in _METRIC_GEO and g("x_m") is not None and g("y_m") is not None:
            xy = (float(g("x_m")), float(g("y_m")))
        if xy is not None and not zones.in_field(xy, bounds_tol_m):
            xy, source = None, f"{source}_out_of_field"
        counts[source] += 1
        timer = g("timer_s")
        out.append(Sample(
            t=float(g("t_s")), tid=int(g("track_id")), alliance=g("alliance"), xy=xy,
            observed=bool(g("observed")), activity=g("activity"),
            match_phase=g("match_phase"), timer_s=float(timer) if timer is not None else None))
    out.sort(key=lambda s: (s.t, s.tid))
    return out, dict(counts)


def infer_match_phases(samples: list[Sample]) -> dict[float, Optional[str]]:
    """Match phase per sample time. The overlay's own phase wins. Otherwise the countdown is
    used: a timer above 0:20 can only be TELEOP, so the first pair of distinct such readings
    (two, to survive one OCR misread) splits AUTO from TELEOP. None when it cannot be told."""
    by_t: dict[float, Sample] = {}
    for s in samples:
        by_t.setdefault(s.t, s)
    times = sorted(by_t)
    readings: list[tuple[float, float]] = []             # (t, timer) at each change
    for t in times:
        v = by_t[t].timer_s
        if v is not None and (not readings or readings[-1][1] != v):
            readings.append((t, v))
    teleop_t = next((a[0] for a, b in zip(readings, readings[1:])
                     if a[1] > _TELEOP_MIN_TIMER_S and b[1] > _TELEOP_MIN_TIMER_S), None)
    out: dict[float, Optional[str]] = {}
    for t in times:
        s = by_t[t]
        phase = s.match_phase.lower() if s.match_phase else None
        if phase is None and s.timer_s is not None and teleop_t is not None:
            if t < teleop_t:
                phase = "auto" if s.timer_s <= _TELEOP_MIN_TIMER_S else None
            else:
                phase = "teleop" if s.timer_s > _ENDGAME_TIMER_S else "endgame"
        out[t] = phase
    return out


def opponent_index(samples: Iterable[Sample]) -> dict[float, list[Sample]]:
    """Usable samples by frame time. All robots are sampled on the same frame, so a lookup
    by exact time gives simultaneous positions."""
    idx: dict[float, list[Sample]] = defaultdict(list)
    for s in samples:
        if s.usable and s.alliance is not None:
            idx[s.t].append(s)
    return idx


# ───────────────────────────── segments and smoothing ────────────────────────
@dataclass
class _Segment:
    samples: list[Sample]
    after_jump: bool = False


def _segments(usable: list[Sample], cfg: dict) -> tuple[list[_Segment], int]:
    """Split at gaps and at physically impossible jumps (identity switch or pose error)."""
    segs: list[_Segment] = []
    jumps = 0
    for s in usable:
        if not segs:
            segs.append(_Segment([s]))
            continue
        p = segs[-1].samples[-1]
        dt = s.t - p.t
        dist = math.dist(s.xy, p.xy)
        jumped = dist > max(cfg["jump_floor_m"], cfg["max_speed_mps"] * dt)
        if jumped:
            jumps += 1
        if jumped or dt > cfg["max_gap_s"]:
            segs.append(_Segment([s], after_jump=jumped))
        else:
            segs[-1].samples.append(s)
    return segs, jumps


def _smooth(seg: _Segment, n: int) -> list[tuple[float, float]]:
    half = max(0, int(n) // 2)
    pts = [s.xy for s in seg.samples]
    out = []
    for i in range(len(pts)):
        h = min(half, i, len(pts) - 1 - i)               # symmetric window, no end bias
        win = pts[i - h:i + h + 1]
        out.append((statistics.median(p[0] for p in win), statistics.median(p[1] for p in win)))
    return out


# ───────────────────────────────── features ──────────────────────────────────
def compute_features(track: list[Sample], index: dict[float, list[Sample]],
                     zones: FieldZones, cfg: dict, window_s: float,
                     sample_hz: float) -> tuple[dict, dict]:
    """(features, quality) for one robot over one analysis window. ``track`` is that robot's
    time-ordered samples inside the window. A feature is None when it cannot be evaluated."""
    tc, mc, vc, sc = cfg["tracks"], cfg["motion"], cfg["visits"], cfg["shadow"]
    alliance = next((s.alliance for s in reversed(track) if s.alliance), None)
    usable = [s for s in track if s.usable]
    n_observed = sum(1 for s in track if s.observed)
    segs, jumps = _segments(usable, tc) if alliance else ([], 0)

    zone_s: Counter = Counter()
    opp_half_s = shadow_s = opp_visible_s = longest_shadow = run = 0.0
    run_last_t: Optional[float] = None
    distance = moving_s = motion_s = 0.0
    speeds: list[float] = []

    visits: list[Optional[tuple[str, float]]] = []       # (zone, arrival t); None breaks a chain
    cur_zone: Optional[str] = None
    dwell, arrived, confirmed = 0.0, 0.0, False
    prev_end: Optional[float] = None

    for seg in segs:
        pts = _smooth(seg, tc["smooth_samples"])
        times = [s.t for s in seg.samples]
        if prev_end is not None and (seg.after_jump or times[0] - prev_end > vc["max_gap_s"]):
            if visits and visits[-1] is not None:
                visits.append(None)
            cur_zone = None
        prev_end = times[-1]

        anchor = 0
        for i, (t, xy) in enumerate(zip(times, pts)):
            if t - times[anchor] >= mc["step_s"] - 1e-6:
                d, dt_m = math.dist(xy, pts[anchor]), t - times[anchor]
                speed = d / dt_m
                speeds.append(speed)
                motion_s += dt_m
                if speed >= mc["moving_min_mps"]:
                    moving_s += dt_m
                    distance += d
                anchor = i

            dt = times[i + 1] - t if i + 1 < len(times) else 0.0
            z = zones.zone(xy[0], alliance)
            zone_s[z] += dt

            # zone visits: HUB lines are transit, they neither start nor end a visit
            if z in (OWN, NEUTRAL, OPP):
                if z != cur_zone:
                    cur_zone, dwell, arrived, confirmed = z, 0.0, t, False
                dwell += dt
                if not confirmed and dwell >= vc["min_dwell_s"]:
                    confirmed = True
                    if not visits or visits[-1] is None or visits[-1][0] != z:
                        visits.append((z, arrived))

            in_half = zones.in_opponent_half(xy[0], alliance)
            if in_half:
                opp_half_s += dt
            opponents = [o for o in index.get(t, ()) if o.alliance != alliance]
            if opponents:
                opp_visible_s += dt
                if in_half and min(math.dist(xy, o.xy) for o in opponents) <= sc["radius_m"]:
                    shadow_s += dt
                    if run_last_t is None or t - run_last_t > sc["max_gap_s"]:
                        run = 0.0
                    run += dt
                    run_last_t = t
                    longest_shadow = max(longest_shadow, run)

    usable_s = sum(zone_s.values())
    cycles, periods = _cycles(visits)

    def frac(v: float, total: float) -> Optional[float]:
        return round(v / total, 4) if total > 0 else None

    opp_visible_frac = frac(opp_visible_s, usable_s)
    shadow_ok = (opp_visible_frac is not None
                 and opp_visible_frac >= cfg["gates"]["min_opponent_visible_frac"])
    activity = Counter(s.activity for s in track if s.observed and s.activity)
    features = {
        "usable_s": round(usable_s, 2),
        "own_frac": frac(zone_s[OWN], usable_s),
        "transit_frac": frac(zone_s[OWN_LINE] + zone_s[OPP_LINE], usable_s),
        "neutral_frac": frac(zone_s[NEUTRAL], usable_s),
        "opp_frac": frac(zone_s[OPP], usable_s),
        "opp_side_frac": frac(zone_s[OPP_LINE] + zone_s[OPP], usable_s),
        "opp_half_frac": frac(opp_half_s, usable_s),
        "zone_seconds": {z: round(zone_s[z], 2) for z in ZONES},
        "cycles": cycles if usable_s > 0 else None,
        "cycles_per_min": round(cycles / (usable_s / 60.0), 3) if usable_s > 0 else None,
        "median_cycle_s": round(statistics.median(periods), 2) if periods else None,
        "shadow_frac": frac(shadow_s, opp_visible_s) if shadow_ok else None,
        "longest_shadow_s": round(longest_shadow, 2) if shadow_ok else None,
        "moving_frac": frac(moving_s, motion_s),
        "median_speed_mps": round(statistics.median(speeds), 3) if speeds else None,
        "distance_m": round(distance, 2) if motion_s > 0 else None,
        # Context only, never scored: the phase machine's intake/shot recall is unvalidated.
        "activity_seconds": {k: round(v / sample_hz, 1) for k, v in sorted(activity.items())},
    }
    quality = {
        "alliance": alliance,
        "usable_s": round(usable_s, 2),
        "window_s": round(window_s, 2),
        "usable_frac": round(min(1.0, usable_s / window_s), 4) if window_s > 0 else 0.0,
        "observed_frac": (round(min(1.0, n_observed / sample_hz / window_s), 4)
                          if window_s > 0 else 0.0),
        "jumps": jumps,
        "jumps_per_min": round(jumps / (usable_s / 60.0), 2) if usable_s > 0 else None,
        "opponent_visible_frac": opp_visible_frac,
        "n_segments": len(segs),
    }
    return features, quality


def _cycles(visits: list[Optional[tuple[str, float]]]) -> tuple[int, list[float]]:
    """A cycle is a confirmed visit elsewhere followed by a confirmed return to the own
    alliance zone. Periods run between consecutive returns with no track loss between."""
    n = 0
    periods: list[float] = []
    last_return: Optional[float] = None
    for prev, cur in zip(visits, visits[1:]):
        if cur is None:
            last_return = None
            continue
        if cur[0] == OWN and prev is not None:
            n += 1
            if last_return is not None:
                periods.append(cur[1] - last_return)
            last_return = cur[1]
    return n, periods


__all__ = ["Sample", "TracksError", "load_samples", "infer_match_phases", "opponent_index",
           "compute_features"]
