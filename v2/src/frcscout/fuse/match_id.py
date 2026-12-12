"""Match identity — kept separate from team identity, track identity and scores.

Three strings can name the same match and they are NOT interchangeable:

  requested key    what the operator typed (``--match qual56``); also the output file key
  TBA key          ``2026ctwat_qm56`` — needs an event key, the only globally unique one
  broadcast label  what the HUD OCR read (``Qualification 56 of 78``); may be misread

``match_identity`` reports all three plus whether the operator and the broadcast AGREE, so
a mislabelled clip is visible instead of silently polluting an event roll-up.

Pure string logic, no heavy deps.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

_FULL = re.compile(r"^(\d{4}[a-z0-9]+)_(.+)$")
_PLAYOFF = re.compile(r"^(ef|qf|sf|f)(\d+)m(\d+)$")
_QUAL = re.compile(r"^(?:qual\D*|qm\D*|q\s*)(\d+)")      # must not match "quarterfinal 1"
_FINAL = re.compile(r"^finals?\D*(\d+)")
# Eight-alliance double elimination: bracket match N (1..13) is TBA ``sfNm1``.
_BRACKET = re.compile(r"^(?:[ul]br\d+m(\d+)$|(?:upper|lower)\s*bracket.*?\bm(?:atch)?\s*(\d+))")
_BRACKET_MATCHES = 13


@dataclass(frozen=True)
class MatchId:
    raw: str
    event_key: Optional[str] = None
    short: Optional[str] = None          # "qm56" | "sf11m1" | "f1m1"; None if not parseable

    @property
    def tba_key(self) -> Optional[str]:
        return f"{self.event_key}_{self.short}" if self.event_key and self.short else None


def _short(text: str) -> Optional[str]:
    if _PLAYOFF.match(text):
        return text
    m = _QUAL.match(text)
    if m:
        return f"qm{int(m.group(1))}"
    m = _FINAL.match(text)
    if m:
        return f"f1m{int(m.group(1))}"
    m = _BRACKET.match(text)
    if m:
        n = int(m.group(1) or m.group(2))
        return f"sf{n}m1" if 1 <= n <= _BRACKET_MATCHES else None
    return None                          # e.g. "Match 11": the level is unknown, do not guess


def parse_match_id(text: Optional[str], event_key: Optional[str] = None) -> MatchId:
    """Parse any of the known spellings. A full TBA key carries its own event key, which
    wins over ``event_key``. Unparseable input yields ``short=None`` (never a guess)."""
    raw = (text or "").strip()
    t = raw.lower()
    event_key = event_key.strip().lower() if event_key else None
    m = _FULL.match(t)
    if m:
        short = _short(m.group(2))
        if short:
            return MatchId(raw, m.group(1), short)
    return MatchId(raw, event_key, _short(t))


def match_identity(requested_key: str, event_key: Optional[str] = None,
                   broadcast_label: Optional[str] = None) -> dict:
    """The JSON block stored on every match record. ``agreement`` is None (not True) when
    either side could not be parsed. On disagreement the operator's key is kept."""
    req = parse_match_id(requested_key, event_key)
    event = req.event_key
    seen = parse_match_id(broadcast_label, event)
    if req.short:
        short, source = req.short, "requested_key"
    elif seen.short:
        short, source = seen.short, "broadcast_label"
    else:
        short, source = None, None
    return {
        "requested_key": requested_key,
        "event_key": event,
        "match_short": short,
        "tba_key": f"{event}_{short}" if event and short else None,
        "tba_key_source": source if event else None,
        "broadcast_label": broadcast_label,
        "broadcast_tba_key": seen.tba_key,
        "agreement": (req.short == seen.short) if (req.short and seen.short) else None,
    }


__all__ = ["MatchId", "parse_match_id", "match_identity"]
