"""Record the refined (<=6 robot) tracks of a match with per-sample provenance.

The match record keeps only aggregates, so positions used to be lost after the run. This
writes them to ``tracks_<key>.json``, letting strategy rules, calibration and team
assignment be revised offline with no video and no model.

``geo`` says where x_m/y_m came from, because "a number in metres" is not evidence of a
metric position:

    tag        fresh AprilTag pose            metric
    pose       pose supplied by another path  metric
    tag_stale  pose older than max_pose_age_s NOT metric (the camera may have moved)
    px         pixel * constant fallback      NOT metric
    none       no field position

``observed`` is False while a track only coasts on prediction. The foot pixel is always
kept so a fixed-camera calibration can be applied later.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from frcscout.io.types import FrameState

TRACKS_SCHEMA = "rebuilt-2026.tracks.v1"
COLUMNS = ["t_s", "frame_idx", "track_id", "alliance", "foot_x_px", "foot_y_px",
           "x_m", "y_m", "geo", "observed", "activity", "match_phase", "timer_s"]

_DEFAULTS = {
    "sample_hz": 10.0,
    "max_pose_age_s": 1.0,       # older tag poses are kept but marked tag_stale
    "max_detector_age_s": 0.5,   # detector silence tolerated before "observed" goes False
    "max_rows": 250_000,         # ~70 min of six robots at 10 Hz; bounds a live session
}


def _geo_of(track, max_pose_age_s: float) -> str:
    if track.field_xy_m is None:
        return "none"
    geo = getattr(track, "geo", None)
    if geo is None:
        return "pose"
    if geo == "tag" and (getattr(track, "pose_age_s", None) or 0.0) > max_pose_age_s:
        return "tag_stale"
    return geo


class TrackRecorder:
    def __init__(self, cfg: Optional[dict] = None):
        c = {**_DEFAULTS, **{k: v for k, v in (cfg or {}).items() if k in _DEFAULTS}}
        self.sample_hz = float(c["sample_hz"])
        if self.sample_hz <= 0:
            raise ValueError("strategy.sample_hz must be > 0")
        self.max_pose_age_s = float(c["max_pose_age_s"])
        self.max_detector_age_s = float(c["max_detector_age_s"])
        self.max_rows = int(c["max_rows"])
        self.rows: list[list] = []
        self.truncated = False
        self._last_t: Optional[float] = None

    def update(self, st: FrameState, phase_out: dict) -> None:
        t = float(st.t_s)
        if self._last_t is not None and 0 <= t - self._last_t < 1.0 / self.sample_hz - 1e-6:
            return
        if len(self.rows) + len(st.robots) > self.max_rows:
            self.truncated = True
            return
        self._last_t = t
        timer = getattr(st.overlay, "timer_s", None)
        match_phase = getattr(st.overlay, "phase", None)
        for r in st.robots:
            x1, _y1, x2, y2 = r.xyxy
            xy = r.field_xy_m
            observed = (not getattr(r, "est", False)
                        and (getattr(r, "coast_s", None) or 0.0) <= self.max_detector_age_s)
            self.rows.append([
                round(t, 4), int(st.frame_idx), int(r.tid), r.alliance,
                round((x1 + x2) / 2.0, 1), round(float(y2), 1),
                round(float(xy[0]), 3) if xy is not None else None,
                round(float(xy[1]), 3) if xy is not None else None,
                _geo_of(r, self.max_pose_age_s), bool(observed),
                (phase_out.get(r.tid) or {}).get("phase"), match_phase, timer,
            ])

    def to_doc(self, match_key: str, frame_wh=None, fps: Optional[float] = None) -> dict:
        return {
            "schema_version": TRACKS_SCHEMA,
            "match_key": match_key,
            "frame_wh": [int(frame_wh[0]), int(frame_wh[1])] if frame_wh else None,
            "fps": fps,
            "sample_hz": self.sample_hz,
            "truncated": self.truncated,
            "columns": list(COLUMNS),
            "rows": self.rows,
        }

    def write(self, outdir: str | Path, match_key: str, frame_wh=None,
              fps: Optional[float] = None) -> str:
        out = Path(outdir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / tracks_filename(match_key)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_doc(match_key, frame_wh, fps), f, separators=(",", ":"))
        return str(path)


def tracks_filename(match_key: str) -> str:
    return f"tracks_{match_key}.json"


__all__ = ["TrackRecorder", "TRACKS_SCHEMA", "COLUMNS", "tracks_filename"]
