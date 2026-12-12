"""Field zones for strategy features, derived from the official AprilTag map.

``configs/field_2026_rebuilt.yaml`` still holds placeholder HUB centres, so zone edges come
from the surveyed HUB-face tags in ``configs/apriltags_2026.json`` instead. Along the field
length (x), from one alliance wall to the other:

    alliance zone | HUB/BUMP/TRENCH line | neutral zone | HUB/BUMP/TRENCH line | alliance zone

The zone edge is taken at the HUB tag faces. That approximates the painted zone lines; it
is close enough for dwell-time features, not for judging G407-style line calls.

All queries are alliance-relative: ``progress`` is metres from a robot's OWN wall.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from frcscout.geometry.tagmap import load_tag_map

V2_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TAG_MAP = V2_ROOT / "configs" / "apriltags_2026.json"

# HUB tag ids (REBUILT-2026-game-model.md section 2.1), split by field half.
_BLUE_HUB_TAGS = (18, 19, 20, 21, 24, 25, 26, 27)
_RED_HUB_TAGS = (2, 3, 4, 5, 8, 9, 10, 11)

OWN, OWN_LINE, NEUTRAL, OPP_LINE, OPP = "own", "own_line", "neutral", "opp_line", "opp"
ZONES = (OWN, OWN_LINE, NEUTRAL, OPP_LINE, OPP)


@dataclass(frozen=True)
class FieldZones:
    length_m: float
    width_m: float
    blue_line: tuple[float, float]       # x extent of the blue HUB (wall side, neutral side)
    red_line: tuple[float, float]        # x extent of the red HUB (neutral side, wall side)

    @classmethod
    def from_tag_map(cls, path: Optional[str | Path] = None) -> "FieldZones":
        m = load_tag_map(path or DEFAULT_TAG_MAP)
        tags, fld = m["tags"], m["field"]
        missing = [i for i in _BLUE_HUB_TAGS + _RED_HUB_TAGS if i not in tags]
        if missing or fld["length"] <= 0 or fld["width"] <= 0:
            raise ValueError(f"tag map lacks HUB tags {missing} or field size; cannot build zones")
        blue = [tags[i]["xyz"][0] for i in _BLUE_HUB_TAGS]
        red = [tags[i]["xyz"][0] for i in _RED_HUB_TAGS]
        z = cls(fld["length"], fld["width"], (min(blue), max(blue)), (min(red), max(red)))
        if not (0 < z.blue_line[0] < z.blue_line[1] < z.red_line[0] < z.red_line[1] < z.length_m):
            raise ValueError("tag map HUB positions are not ordered blue -> neutral -> red")
        return z

    def in_field(self, xy: tuple[float, float], tol_m: float) -> bool:
        return (-tol_m <= xy[0] <= self.length_m + tol_m
                and -tol_m <= xy[1] <= self.width_m + tol_m)

    def progress(self, x: float, alliance: str) -> float:
        """Metres from the robot's own alliance wall."""
        return x if alliance == "blue" else self.length_m - x

    def in_opponent_half(self, x: float, alliance: str) -> bool:
        return self.progress(x, alliance) > self.length_m / 2.0

    def zone(self, x: float, alliance: str) -> str:
        """Alliance-relative zone name for a field x coordinate."""
        lo, hi = self.blue_line, self.red_line
        if alliance == "blue":
            edges = (lo[0], lo[1], hi[0], hi[1])
        else:
            n = self.length_m
            edges = (n - hi[1], n - hi[0], n - lo[1], n - lo[0])
        p = self.progress(x, alliance)
        for name, edge in zip(ZONES, edges):
            if p < edge:
                return name
        return OPP

    def as_dicts(self) -> list[dict]:
        """Absolute zone extents, for reports."""
        edges = [0.0, *self.blue_line, *self.red_line, self.length_m]
        names = ("blue alliance zone", "blue HUB line", "neutral zone", "red HUB line",
                 "red alliance zone")
        return [{"name": n, "x_min_m": round(a, 3), "x_max_m": round(b, 3)}
                for n, a, b in zip(names, edges, edges[1:])]


__all__ = ["FieldZones", "ZONES", "OWN", "OWN_LINE", "NEUTRAL", "OPP_LINE", "OPP",
           "V2_ROOT", "DEFAULT_TAG_MAP"]
