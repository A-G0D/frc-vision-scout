"""Offline scouting report renderer (CSV + self-contained HTML) for strategy documents.

Consumes the match strategy doc and event doc (plain JSON-like dicts, every field optional).
Display principles: unavailable values print "n/a" (never a fabricated 0); abstentions are shown
as prominently as classifications and carry their reason; a track id is never shown as a team
number; rule scores are called "rule strength", not probability/confidence. Pure stdlib.
"""
from __future__ import annotations

import csv
import html
from pathlib import Path

STRATEGY_COLUMNS = [
    "match_key", "track_id", "team", "identity_method", "alliance", "strategy", "status",
    "rule_score", "margin", "abstain_reason", "usable_s", "usable_frac", "own_frac",
    "neutral_frac", "opp_frac", "opp_half_frac", "cycles", "cycles_per_min", "median_cycle_s",
    "shadow_frac", "moving_frac", "distance_m", "evidence",
]
_MEAN_FEATURES = ["own_frac", "neutral_frac", "opp_frac", "cycles_per_min", "shadow_frac",
                  "moving_frac"]
EVENT_COLUMNS = [
    "team", "status", "primary_strategy", "primary_share", "reason", "matches_rostered",
    "matches_observed", "matches_classified", "matches_abstained", "label_counts",
    "abstain_reasons",
] + [f"mean_{k}" for k in _MEAN_FEATURES]

_CSS = """
body{font-family:system-ui,Arial,sans-serif;color:#1a1a1a;background:#fff;margin:0 auto;
max-width:1100px;padding:1rem;line-height:1.4}
h1{font-size:1.5rem}h2{font-size:1.2rem;border-bottom:2px solid #444;padding-bottom:.2rem;
margin-top:1.6rem}
table{border-collapse:collapse;width:100%;margin:.5rem 0}
th,td{border:1px solid #888;padding:.25rem .5rem;text-align:left;vertical-align:top;
font-size:.9rem}
th{background:#e8e8e8}
.warn{border:3px double #a00;background:#fff0f0;padding:.5rem;font-weight:bold}
.tag{border:1px solid #555;padding:0 .3rem;font-size:.8rem;background:#f3f3f3}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:.8rem}
.card{border:1px solid #666;border-radius:4px;padding:.6rem;break-inside:avoid}
.card.abst{border:2px dashed #a00;background:#fff8f0}
.card h4{margin:.1rem 0}
.bar{background:#eee;border:1px solid #999;height:.8rem;width:100%}
.bar>div{background:#456;height:100%}
.zone{display:flex;border:1px solid #444;height:1.3rem;font-size:.7rem}
.zone>div{overflow:hidden;white-space:nowrap;text-align:center;border-right:1px solid #fff}
.z-own{background:#9ab}.z-transit{background:#ddd}
.z-neutral{background:#bcb}.z-opp{background:#dbb}
.tl{display:flex;flex-wrap:wrap;gap:2px}
.tl>div{border:1px solid #555;padding:0 .3rem;font-size:.75rem;background:#eef}
.tl>div.abst{border-style:dashed;background:#fee}
.muted{color:#555;font-size:.85rem}
ul{margin:.2rem 0;padding-left:1.2rem}
@media print{body{max-width:none}details{display:block}}
"""


def _d(x) -> dict:
    return x if isinstance(x, dict) else {}


def _l(x) -> list:
    return x if isinstance(x, list) else []


def _num(v):
    """Return v as float if it is a real number (not bool), else None."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v)


def _fmt(v, nd: int = 2, unit: str = "") -> str:
    n = _num(v)
    if n is None:
        return "n/a" if v is None else str(v)
    return f"{n:.{nd}f}{unit}"


def _pct(v) -> str:
    n = _num(v)
    return "n/a" if n is None else f"{n * 100:.0f}%"


def _human(label) -> str:
    return "n/a" if label is None else str(label).replace("_", " ")


def _e(x) -> str:
    return html.escape("" if x is None else str(x))


def _cell(v):
    return "" if v is None else v


def _tid_key(tid) -> int:
    try:
        return int(tid)
    except (TypeError, ValueError):
        return 10**9


def _sorted_robots(doc: dict) -> list[dict]:
    """Robot dicts sorted by (alliance, int track id); track_id filled from the key if absent."""
    out = []
    for k, r in _d(doc.get("robots")).items():
        r = dict(_d(r))
        if r.get("track_id") is None:
            r["track_id"] = k
        out.append(r)
    order = {"red": 0, "blue": 1}
    out.sort(key=lambda r: (order.get(r.get("alliance"), 2), _tid_key(r.get("track_id"))))
    return out


def _team_text(ident: dict) -> str:
    t = ident.get("team")
    return "unresolved" if t is None or not ident.get("resolved", True) else str(t)


def _counts(d) -> str:
    items = sorted(_d(d).items(), key=lambda kv: (-(_num(kv[1]) or 0), str(kv[0])))
    return "; ".join(f"{_human(k)}: {v}" for k, v in items)


def _match_key(doc: dict) -> str:
    mi = _d(doc.get("match_identity"))
    return str(mi.get("tba_key") or mi.get("requested_key") or "")


def _write(path, text: str) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return str(path)


def _write_csv(path, columns: list[str], rows: list[dict]) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({c: _cell(row.get(c)) for c in columns})
    return str(path)


def write_match_csv(doc: dict, path) -> str:
    """One row per track. Unresolved team and unavailable values are blank cells."""
    mk = _match_key(doc)
    rows = []
    for r in _sorted_robots(doc):
        ident, st = _d(r.get("identity")), _d(r.get("strategy"))
        feat, qual = _d(r.get("features")), _d(r.get("quality"))
        row = {
            "match_key": mk, "track_id": r.get("track_id"),
            "team": ident.get("team") if ident.get("resolved", True) else None,
            "identity_method": ident.get("method"), "alliance": r.get("alliance"),
            "strategy": st.get("label"), "status": st.get("status"),
            "rule_score": st.get("score"), "margin": st.get("margin"),
            "abstain_reason": st.get("abstain_reason"),
            "usable_s": feat.get("usable_s", qual.get("usable_s")),
            "usable_frac": qual.get("usable_frac"),
            "evidence": "; ".join(str(_d(ev).get("text") or "") for ev in _l(st.get("evidence"))),
        }
        for c in ("own_frac", "neutral_frac", "opp_frac", "opp_half_frac", "cycles",
                  "cycles_per_min", "median_cycle_s", "shadow_frac", "moving_frac",
                  "distance_m"):
            row[c] = feat.get(c)
        rows.append(row)
    return _write_csv(path, STRATEGY_COLUMNS, rows)


def write_event_csv(doc: dict, path) -> str:
    """One row per team (numeric order); dict-valued fields are flattened to text."""
    rows = []
    for k, t in sorted(_d(doc.get("teams")).items(), key=lambda kv: _tid_key(kv[0])):
        t = _d(t)
        row = dict(t)
        row["team"] = t.get("team", k)
        row["label_counts"] = _counts(t.get("label_counts"))
        row["abstain_reasons"] = _counts(t.get("abstain_reasons"))
        for f in _MEAN_FEATURES:
            row[f"mean_{f}"] = _d(t.get("features_mean")).get(f)
        rows.append(row)
    return _write_csv(path, EVENT_COLUMNS, rows)


# ---------------------------------------------------------------- HTML helpers

def _page(title: str, body: str) -> str:
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{_e(title)}</title><style>{_CSS}</style></head><body>\n"
        f"{body}\n</body></html>\n"
    )


def _table(headers: list[str], rows: list[list[str]]) -> str:
    """Rows are lists of already-escaped HTML strings."""
    head = "".join(f"<th>{_e(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _notes(doc: dict) -> str:
    notes = [n for n in _l(doc.get("notes")) if n is not None]
    if not notes:
        return ""
    return "<h2>Notes</h2><ul>" + "".join(f"<li>{_e(n)}</li>" for n in notes) + "</ul>"


def _kv_rows(pairs: list[tuple[str, str]]) -> str:
    """Pairs of (label, already-escaped value)."""
    return _table(["Field", "Value"], [[_e(k), v] for k, v in pairs])


def _bar(score) -> str:
    n = _num(score)
    if n is None:
        return '<span class="muted">not evaluable</span>'
    w = max(0.0, min(1.0, n))
    return (f'<div class="bar"><div style="width:{w * 100:.0f}%"></div></div>'
            f'<span class="muted">rule strength {w:.2f}</span>')


def _zone_bar(feat: dict) -> str:
    segs = [(k, _num(feat.get(f"{k}_frac"))) for k in ("own", "transit", "neutral", "opp")]
    segs = [(k, v) for k, v in segs if v is not None]
    if not segs:
        return '<div class="muted">zone occupancy: n/a</div>'
    cells = "".join(
        f'<div class="z-{k}" style="width:{max(0.0, min(1.0, v)) * 100:.1f}%" '
        f'title="{k} {v * 100:.0f}%">{k[0].upper()} {v * 100:.0f}%</div>'
        for k, v in segs)
    legend = ", ".join(f"{k} {_pct(v)}" for k, v in segs)
    return (f'<div class="zone" role="img" aria-label="zone occupancy">{cells}</div>'
            f'<div class="muted">zone occupancy: {_e(legend)}</div>')


def _timeline(items: list) -> str:
    if not items:
        return '<div class="muted">timeline: n/a</div>'
    cells = []
    for w in items:
        w = _d(w)
        span = f"{_fmt(w.get('t_start_s'), 0)}-{_fmt(w.get('t_end_s'), 0)}s"
        if w.get("status") == "abstained" or w.get("label") is None:
            txt = f"{span} ABSTAINED: {_human(w.get('abstain_reason') or 'reason not given')}"
            cells.append(f'<div class="abst">{_e(txt)}</div>')
        else:
            cells.append(f"<div>{_e(span)} {_e(_human(w.get('label')))}</div>")
    return '<div class="tl">' + "".join(cells) + "</div>"


def _evidence(items: list) -> str:
    if not items:
        return ""
    lis = []
    for ev in items:
        ev = _d(ev)
        mark = "supports" if ev.get("supports") else "against"
        val = _fmt(ev.get("value"), 2, f" {ev['unit']}" if ev.get("unit") else "")
        txt = ev.get("text") or (
            f"{_human(ev.get('feature'))} = {val} (threshold {ev.get('threshold')})")
        lis.append(f"<li><b>[{mark}]</b> {_e(txt)}</li>")
    return "<ul>" + "".join(lis) + "</ul>"


def _card(r: dict) -> str:
    ident, st = _d(r.get("identity")), _d(r.get("strategy"))
    feat, qual = _d(r.get("features")), _d(r.get("quality"))
    team = _team_text(ident)
    team_txt = "team unresolved" if team == "unresolved" else f"team {team}"
    abst = st.get("status") != "classified" or st.get("label") is None
    if abst:
        reason = _human(st.get("abstain_reason") or "reason not given")
        detail = f" - {st['abstain_detail']}" if st.get("abstain_detail") else ""
        head = f"ABSTAINED: {reason}{detail}"
    else:
        head = _human(st.get("label"))
    method = ident.get("method") or "unknown"
    parts = [
        f"<h4>Track {_e(r.get('track_id'))} | {_e(team_txt)}</h4>",
        f'<div class="muted">identity method: {_e(method)}; alliance: '
        f"{_e(r.get('alliance') or 'n/a')}</div>",
        f"<div><b>{_e(head)}</b></div>",
    ]
    if not abst:
        parts.append(f'<div class="muted">rule strength {_e(_fmt(st.get("score")))}, '
                     f'margin {_e(_fmt(st.get("margin")))}</div>')
    rules = _d(st.get("rule_scores"))
    for lab, sc in sorted(rules.items(), key=lambda kv: str(kv[0])):
        parts.append(f"<div>{_e(_human(lab))}</div>{_bar(sc)}")
    parts.append(_evidence(_l(st.get("evidence"))))
    parts.append(_zone_bar(feat))
    parts.append(_timeline(_l(r.get("timeline"))))
    parts.append(
        '<div class="muted">quality: usable '
        f"{_e(_fmt(feat.get('usable_s', qual.get('usable_s')), 1, ' s'))} "
        f"({_e(_pct(qual.get('usable_frac')))}), observed {_e(_pct(qual.get('observed_frac')))}, "
        f"jumps {_e(_fmt(qual.get('jumps'), 0))} ({_e(_fmt(qual.get('jumps_per_min'), 1))}/min), "
        f"opponent visible {_e(_pct(qual.get('opponent_visible_frac')))}</div>")
    cls = "card abst" if abst else "card"
    return f'<div class="{cls}">' + "".join(parts) + "</div>"


def _header(doc: dict) -> str:
    mi = _d(doc.get("match_identity"))
    out = []
    if mi.get("agreement") is False:
        out.append('<p class="warn">WARNING: broadcast label and TBA key disagree. '
                   "Verify the match identity before using this report.</p>")
    agr = {True: "yes", False: "NO", None: "unknown"}.get(mi.get("agreement"), "unknown")
    out.append(_kv_rows([
        ("Requested key", _e(mi.get("requested_key") or "n/a")),
        ("Event key", _e(mi.get("event_key") or "n/a")),
        ("TBA key", _e(mi.get("tba_key") or "n/a")
         + f' <span class="muted">(source: {_e(mi.get("tba_key_source") or "n/a")})</span>'),
        ("Broadcast label", _e(mi.get("broadcast_label") or "n/a")
         + f' <span class="muted">(TBA key read from broadcast: '
         f'{_e(mi.get("broadcast_tba_key") or "n/a")})</span>'),
        ("Keys agree", _e(agr)),
    ]))
    ro = _d(doc.get("roster"))
    rost = "; ".join(f"{a}: {', '.join(str(t) for t in _l(ro.get(a))) or 'n/a'}"
                     for a in ("red", "blue"))
    out.append(f"<h2>Roster</h2><p>{_e(rost)} <span class=\"muted\">(source: "
               f"{_e(ro.get('source') or 'none')})</span></p>")
    sc_rows = []
    for a in ("red", "blue"):
        s = _d(_d(doc.get("scores")).get(a))
        if s.get("available") and _num(s.get("value")) is not None:
            val = _e(int(s["value"]))
            if not s.get("is_final"):
                val += ' <span class="tag">mid-match snapshot, not final</span>'
        else:
            val = f"n/a ({_e(s.get('needs') or 'not available')})"
        sc_rows.append([_e(a), val, _e(s.get("source") or "n/a")])
    out.append("<h2>Scores</h2>" + _table(["Alliance", "Score", "Source"], sc_rows))
    g = _d(doc.get("geometry"))
    zones = ", ".join(
        f"{_d(z).get('name')} [{_fmt(_d(z).get('x_min_m'), 1)}-{_fmt(_d(z).get('x_max_m'), 1)} m]"
        for z in _l(g.get("zones")))
    cnt = _counts(g.get("sample_counts"))
    out.append(f"<h2>Geometry</h2><p>mode: <b>{_e(g.get('mode') or 'none')}</b>; field "
               f"{_e(_fmt(g.get('length_m'), 2))} x {_e(_fmt(g.get('width_m'), 2))} m; zones: "
               f"{_e(zones or 'n/a')}; samples: {_e(cnt or 'n/a')}</p>")
    w = _d(doc.get("window"))
    out.append(f'<p class="muted">window {_e(_fmt(w.get("t_start_s"), 1))}-'
               f'{_e(_fmt(w.get("t_end_s"), 1))} s, duration {_e(_fmt(w.get("duration_s"), 1))} s, '
               f'{_e(_fmt(w.get("sample_hz"), 1))} Hz</p>')
    return "".join(out)


def write_match_html(doc: dict, path) -> str:
    """Self-contained per-match HTML report."""
    mk = _match_key(doc) or "match"
    sm = _d(doc.get("summary"))
    body = [f"<h1>Match strategy report: {_e(mk)}</h1>", _header(doc)]
    body.append(
        f"<h2>Summary</h2><p>tracks: {_e(_fmt(sm.get('n_tracks'), 0))}; classified: "
        f"{_e(_fmt(sm.get('n_classified'), 0))}; abstained: {_e(_fmt(sm.get('n_abstained'), 0))}"
        f"</p>")
    if _d(sm.get("abstain_reasons")):
        body.append(f"<p>abstention reasons: {_e(_counts(sm.get('abstain_reasons')))}</p>")
    robots = _sorted_robots(doc)
    body.append("<h2>Robots</h2>")
    if not robots:
        body.append('<p class="muted">No tracks in this document.</p>')
    for a in ("red", "blue", None):
        group = [r for r in robots if (r.get("alliance") if r.get("alliance") in
                                       ("red", "blue") else None) == a]
        if group:
            body.append(f"<h3>{_e(a or 'alliance unknown')}</h3><div class=\"cards\">"
                        + "".join(_card(r) for r in group) + "</div>")
    body.append(_notes(doc))
    return _write(path, _page(f"Match strategy {mk}", "\n".join(body)))


def _team_detail(t: dict) -> str:
    rows = []
    for m in _l(t.get("matches")):
        m = _d(m)
        abst = m.get("status") != "classified"
        lab = (f"ABSTAINED: {_human(m.get('abstain_reason') or 'reason not given')}"
               if abst else _human(m.get("label")))
        rows.append([_e(m.get("match_key")), _e(m.get("track_id")), _e(lab),
                     _e(_fmt(m.get("score"))), _e(m.get("identity_method") or "n/a")])
    if not rows:
        return '<span class="muted">no per-match rows</span>'
    return _table(["match", "track", "strategy", "rule strength", "identity method"], rows)


def write_event_html(doc: dict, path) -> str:
    """Self-contained event-level HTML report."""
    ek = doc.get("event_key") or "event"
    body = [f"<h1>Event strategy report: {_e(ek)}</h1>",
            f"<p>matches: {_e(_fmt(doc.get('n_matches'), 0))}</p>", "<h2>Matches</h2>"]
    body.append(_table(
        ["match", "TBA key", "file", "tracks", "classified", "resolved"],
        [[_e(m.get("match_key")), _e(m.get("tba_key") or "n/a"), _e(m.get("file")),
          _e(_fmt(m.get("n_tracks"), 0)), _e(_fmt(m.get("n_classified"), 0)),
          _e(_fmt(m.get("n_resolved"), 0))] for m in map(_d, _l(doc.get("matches")))]))
    body.append("<h2>Teams</h2>")
    rows = []
    for k, t in sorted(_d(doc.get("teams")).items(), key=lambda kv: _tid_key(kv[0])):
        t = _d(t)
        if t.get("status") == "aggregated" and t.get("primary_strategy"):
            prim = f"{_human(t['primary_strategy'])} (share {_pct(t.get('primary_share'))})"
        else:
            prim = f"{_human(t.get('status') or 'n/a')}: {t.get('reason') or 'no reason given'}"
        rows.append([
            _e(t.get("team", k)), _e(prim), _e(_counts(t.get("label_counts")) or "n/a"),
            _e(_fmt(t.get("matches_observed"), 0)), _e(_fmt(t.get("matches_classified"), 0)),
            _e(_fmt(t.get("matches_abstained"), 0)),
            _e(_counts(t.get("abstain_reasons")) or "none"),
            f"<details><summary>{len(_l(t.get('matches')))} matches</summary>"
            f"{_team_detail(t)}</details>"])
    body.append(_table(["team", "primary strategy", "label counts", "observed", "classified",
                        "abstained", "abstention reasons", "per-match"], rows))
    un = _d(doc.get("unattributed"))
    if un:
        body.append(
            "<h2>Unattributed tracks (no team identity)</h2>"
            f"<p>tracks: {_e(_fmt(un.get('tracks'), 0))}; classified: "
            f"{_e(_fmt(un.get('classified'), 0))}; labels: "
            f"{_e(_counts(un.get('label_counts')) or 'n/a')}</p>"
            f"<p class=\"muted\">needs: {_e(un.get('needs') or 'n/a')}</p>")
    skipped = [_d(s) for s in _l(doc.get("skipped"))]
    if skipped:
        body.append("<h2>Skipped files</h2>" + _table(
            ["file", "reason"], [[_e(s.get("file")), _e(s.get("reason") or "n/a")]
                                 for s in skipped]))
    body.append(_notes(doc))
    return _write(path, _page(f"Event strategy {ek}", "\n".join(body)))
