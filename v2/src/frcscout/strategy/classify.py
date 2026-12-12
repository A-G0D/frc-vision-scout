"""Interpretable strategy rules with evidence and abstention.

A rule is a list of terms; each term ramps one feature to 0..1 and the rule's score is its
WEAKEST term. So a label always means "every listed condition held", and the evidence list
is the whole explanation. Scores are rule strength on hand-set priors. They are not
probabilities and have not been calibrated against labelled matches.

What position alone can and cannot say:
  cycler         repeated trips out of and back to the own alliance zone
  defender       sustained time at the opponent end, close to opponents
  neutral_zone   mostly midfield; collecting and feeding look the same from tracks
  alliance_zone  mostly home; shooting and waiting look the same from tracks
  stationary     barely moved; does not say why
Climbing, scoring and fuel volume are not inferred here.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from frcscout.io.config import Config
from frcscout.strategy.zones import V2_ROOT

DEFAULT_CONFIG = V2_ROOT / "configs" / "strategy.yaml"
LABELS = ("cycler", "defender", "neutral_zone", "alliance_zone", "stationary")

# abstain_reason codes
ALLIANCE_UNKNOWN = "alliance_unknown"
NO_METRIC_POSITIONS = "no_metric_positions"
INSUFFICIENT_TIME = "insufficient_time"
LOW_COVERAGE = "low_coverage"
UNSTABLE_TRACK = "unstable_track"
DEFENSE_NOT_EVALUABLE = "defense_not_evaluable"
NO_RULE_MATCHED = "no_rule_matched"
AMBIGUOUS = "ambiguous"


def load_strategy_config(path: Optional[str | Path] = None) -> dict:
    cfg = Config.load(path or DEFAULT_CONFIG)
    need = ("tracks", "motion", "visits", "shadow", "gates", "timeline", "rules", "aggregate")
    missing = [k for k in need if k not in cfg]
    if missing:
        raise ValueError(f"strategy config lacks sections {missing}")
    unknown = [k for k in cfg["rules"] if k not in LABELS]
    if unknown:
        raise ValueError(f"strategy config has rules for unknown labels {unknown}")
    return dict(cfg)


def _ramp(v: float, lo: float, hi: float) -> float:
    """0 at lo, 1 at hi, linear between; lo > hi gives a falling ramp."""
    if lo == hi:
        return 1.0 if v >= hi else 0.0
    return min(1.0, max(0.0, (v - lo) / (hi - lo)))


def _fmt(v, unit: Optional[str]) -> str:
    if v is None:
        return "not evaluable"
    if unit == "fraction":
        return f"{100 * v:.0f}%"
    if unit == "count":
        return str(int(v))
    return f"{v:.2f} {unit or ''}".strip()


def _score_rule(terms: list[dict], feats: dict) -> tuple[Optional[float], list[dict]]:
    """(weakest term, evidence). None when any term cannot be evaluated AND the evaluable
    terms do not already rule the label out."""
    scores: list[Optional[float]] = []
    evidence = []
    for term in terms:
        v = feats.get(term["feature"])
        lo, hi, unit = float(term["lo"]), float(term["hi"]), term.get("unit")
        s = _ramp(float(v), lo, hi) if v is not None else None
        scores.append(s)
        half = (lo + hi) / 2.0
        shown = f"{half:g}" if unit == "count" else _fmt(half, unit)
        threshold = (">= " if hi >= lo else "<= ") + shown
        evidence.append({
            "feature": term["feature"], "value": v, "unit": unit, "threshold": threshold,
            "term_score": round(s, 3) if s is not None else None,
            "supports": s is not None and s >= 0.5,
            "text": f"{term['text']}: {_fmt(v, unit)} (rule wants {threshold})",
        })
    known = [s for s in scores if s is not None]
    if len(known) < len(scores):
        return (0.0 if known and min(known) == 0.0 else None), evidence
    return min(known), evidence


def _abstain(reason: str, detail: str, rule_scores: Optional[dict] = None,
             evidence: Optional[list] = None, score: Optional[float] = None,
             margin: Optional[float] = None) -> dict:
    return {"label": None, "status": "abstained", "score": score, "margin": margin,
            "abstain_reason": reason, "abstain_detail": detail,
            "rule_scores": rule_scores or {}, "evidence": evidence or []}


def classify(features: dict, quality: dict, cfg: dict,
             min_usable_s: Optional[float] = None) -> dict:
    """One label with its evidence, or an abstention with the first reason that applies."""
    gates = cfg["gates"]
    need_s = float(min_usable_s if min_usable_s is not None else gates["min_usable_s"])
    if quality["alliance"] is None:
        return _abstain(ALLIANCE_UNKNOWN, "no bumper colour, so own and opponent ends are unknown")
    if quality["usable_s"] <= 0:
        return _abstain(NO_METRIC_POSITIONS,
                        "no observed sample has a metric field position; supply --field-calib "
                        "for a fixed camera or footage with visible AprilTags")
    if quality["usable_s"] < need_s:
        return _abstain(INSUFFICIENT_TIME,
                        f"{quality['usable_s']:.1f} s usable, {need_s:.0f} s needed")
    if quality["usable_frac"] < gates["min_usable_frac"]:
        return _abstain(LOW_COVERAGE,
                        f"usable for {100 * quality['usable_frac']:.0f}% of the window, "
                        f"{100 * gates['min_usable_frac']:.0f}% needed")
    if (quality["jumps_per_min"] or 0.0) > gates["max_jumps_per_min"]:
        return _abstain(UNSTABLE_TRACK,
                        f"{quality['jumps_per_min']:.1f} impossible position jumps per minute; "
                        "the track probably mixes robots or the pose is unreliable")

    scored = {label: _score_rule(terms, features) for label, terms in cfg["rules"].items()}
    rule_scores = {k: (round(s, 3) if s is not None else None) for k, (s, _e) in scored.items()}
    ranked = sorted(((s, k) for k, (s, _e) in scored.items() if s is not None),
                    key=lambda p: (-p[0], p[1]))
    if not ranked:
        return _abstain(NO_RULE_MATCHED, "no rule could be evaluated", rule_scores)
    best, label = ranked[0]
    second = ranked[1] if len(ranked) > 1 else None
    margin = round(best - second[0], 3) if second else None
    evidence = scored[label][1]
    best_r = round(best, 3)

    # A rule that could not be evaluated might have won; say so rather than pick the next one.
    if scored.get("defender", (0.0, []))[0] is None:
        side = next((e for e in scored["defender"][1] if e["feature"] == "opp_side_frac"), None)
        if side is not None and side["supports"]:
            return _abstain(DEFENSE_NOT_EVALUABLE,
                            f"{side['text']}, but opponents were visible too rarely to test "
                            "shadowing", rule_scores, scored["defender"][1])
    if best < gates["min_rule_score"]:
        return _abstain(NO_RULE_MATCHED,
                        f"strongest rule {label} scored {best:.2f}, "
                        f"{gates['min_rule_score']:.2f} needed",
                        rule_scores, evidence, best_r, margin)
    if second is not None and best - second[0] < gates["min_margin"]:
        return _abstain(AMBIGUOUS,
                        f"{label} ({best:.2f}) and {second[1]} ({second[0]:.2f}) are too close",
                        rule_scores, evidence + scored[second[1]][1], best_r, margin)
    return {"label": label, "status": "classified", "score": best_r, "margin": margin,
            "abstain_reason": None, "abstain_detail": None,
            "rule_scores": rule_scores, "evidence": evidence}


__all__ = ["classify", "load_strategy_config", "LABELS", "DEFAULT_CONFIG"]
