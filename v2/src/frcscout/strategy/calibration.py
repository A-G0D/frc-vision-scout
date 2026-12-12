"""Operator field calibration: image px -> field metres for a FIXED camera.

Broadcast footage often shows too few AprilTags for a pose, and without metric positions
every strategy label must abstain. If the camera does not move, four or more clicked
ground points are enough. The file is plain JSON::

    {"frame_wh": [1920, 1080],
     "points": [{"px": [412, 655], "field": [4.01, 0.0]}, ...]}

``field`` uses the WPILib frame of ``configs/apriltags_2026.json`` (origin at the blue
alliance wall corner, metres, on the carpet). Use more than four well-spread points: with
exactly four the fit is exact, so its residual says nothing about mistakes.

The calibration is applied to saved tracks, so it can be added or fixed without re-running
the video. A pan, zoom or camera cut invalidates it; nothing here can detect that.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

MIN_POINTS = 4
MAX_RMS_M = 0.5                  # reject a fit whose own points miss by more than this
_MIN_RANK_RATIO = 1e-6           # second-smallest / largest singular value


class CalibrationError(ValueError):
    """The calibration file cannot produce a trustworthy homography."""


@dataclass(frozen=True)
class FieldCalibration:
    H: tuple[tuple[float, float, float], ...]
    w_sign: float                        # sign of the projective w on the visible side
    n_points: int
    rms_m: float
    frame_wh: Optional[tuple[int, int]]

    def project(self, px: tuple[float, float]) -> Optional[tuple[float, float]]:
        """Field XY of a ground-contact pixel; None beyond the horizon."""
        a, b, c = (r[0] * px[0] + r[1] * px[1] + r[2] for r in self.H)
        if c * self.w_sign <= 1e-9:
            return None
        return (a / c, b / c)

    def summary(self) -> dict:
        return {"n_points": self.n_points, "rms_m": round(self.rms_m, 4),
                "frame_wh": list(self.frame_wh) if self.frame_wh else None,
                "residual_informative": self.n_points > MIN_POINTS}


def _normaliser(pts):
    """Similarity transform giving zero mean and sqrt(2) mean distance (Hartley)."""
    import numpy as np
    c = pts.mean(axis=0)
    d = float(np.mean(np.hypot(*(pts - c).T)))
    if d < 1e-9:
        raise CalibrationError("calibration points coincide")
    s = math.sqrt(2.0) / d
    return np.array([[s, 0.0, -s * c[0]], [0.0, s, -s * c[1]], [0.0, 0.0, 1.0]])


def fit_calibration(px_points, field_points, frame_wh=None) -> FieldCalibration:
    """Normalised DLT least-squares homography."""
    import numpy as np
    src = np.asarray(px_points, dtype=float).reshape(-1, 2)
    dst = np.asarray(field_points, dtype=float).reshape(-1, 2)
    if len(src) != len(dst) or len(src) < MIN_POINTS:
        raise CalibrationError(f"need >= {MIN_POINTS} px/field point pairs, got {len(src)}")
    if not (np.isfinite(src).all() and np.isfinite(dst).all()):
        raise CalibrationError("calibration points must be finite numbers")

    T, U = _normaliser(src), _normaliser(dst)
    s = src @ T[:2, :2].T + T[:2, 2]
    d = dst @ U[:2, :2].T + U[:2, 2]
    rows = []
    for (u, v), (x, y) in zip(s, d):
        rows.append([-u, -v, -1, 0, 0, 0, x * u, x * v, x])
        rows.append([0, 0, 0, -u, -v, -1, y * u, y * v, y])
    _, sv, vt = np.linalg.svd(np.asarray(rows))      # always returns a full 9x9 vt
    if sv[7] < _MIN_RANK_RATIO * sv[0]:
        raise CalibrationError("calibration points are degenerate (three or more on one line?)")
    H = np.linalg.inv(U) @ vt[-1].reshape(3, 3) @ T
    H = H / np.abs(H).max()

    hom = np.column_stack([src, np.ones(len(src))]) @ H.T
    w = hom[:, 2]
    if not (np.all(w > 0) or np.all(w < 0)):
        raise CalibrationError("calibration points straddle the horizon; check the pairs")
    err = hom[:, :2] / w[:, None] - dst
    rms = float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))))
    if rms > MAX_RMS_M:
        raise CalibrationError(f"calibration RMS {rms:.2f} m exceeds {MAX_RMS_M} m; "
                               "a point pair is probably wrong")
    return FieldCalibration(
        H=tuple(tuple(float(v) for v in row) for row in H), w_sign=float(np.sign(w[0])),
        n_points=len(src), rms_m=rms,
        frame_wh=(int(frame_wh[0]), int(frame_wh[1])) if frame_wh else None)


def load_calibration(path: str | Path) -> FieldCalibration:
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    try:
        pts = doc["points"]
        px = [p["px"] for p in pts]
        field = [p["field"] for p in pts]
        return fit_calibration(px, field, doc.get("frame_wh"))
    except (KeyError, TypeError) as e:
        raise CalibrationError(f"{path}: expected points[].px and points[].field ({e})") from e


__all__ = ["FieldCalibration", "CalibrationError", "fit_calibration", "load_calibration"]
