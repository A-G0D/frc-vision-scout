# FRC Vision Scout v2 — Results

> **Provenance note.** Every number in this file is historical and class B: recorded in the
> project log/docs, raw artifacts (match JSON, videos, dashboard) not in this clone, so not
> independently reproducible here. The only committed measurement artifact is
> `results/overlay_ocr.json` (class A, synthetic frames). Anything not evaluated is class C.
> Nothing was re-run in the change that added this note, and no test count is asserted for
> the current tree. All footage is the one 2026ctwat Waterbury VOD.

Watches an FRC REBUILT (2026) broadcast, a local file or a YouTube URL, and writes, per
match, a scouting JSON + CSV and an annotated demo video. Targets CPU (no CUDA) via OpenVINO.
Values not derivable from the footage are marked `available:false` with a `needs` note.

Footage is from **2026ctwat** (NE District Waterbury). Numbers below were recorded on an
Intel Core Ultra 7 255U (CPU/OpenVINO) at about 3.8 fps synchronous. A later log entry records
2.2 fps rising to 11.9 fps with the gated `sync_performance` settings. 60fps is a design
target, not a measurement.

---

## Run it

```bash
# from v2/ ; the package is run with PYTHONPATH=src
# (1) a downloaded match file:
PYTHONPATH=src python scripts/run_scout.py --sync --hud \
    --source data/footage/qual56.mp4 --start 2000 --frames 600 \
    --out-mp4 data/scout_out/qual56_demo.mp4 \
    --out-dir data/scout_out --match qual56

# (2) directly from a live / VOD YouTube URL (resolved via yt-dlp, then streamed):
PYTHONPATH=src python scripts/run_scout.py --sync --hud \
    --source "https://www.youtube.com/watch?v=<LIVE_ID>" \
    --out-dir data/scout_out --match live   # add --out-mp4 to also render

# dashboard from the exported match record:
python scripts/make_scout_dashboard.py
```

`--sync` is the deterministic per-frame path (recommended for files/VODs). `configs/deploy.yaml`
sets `sync_performance.hud_ocr: false`, so `--sync` alone does not read teams or scores; the
`--hud` flag (added after these results were recorded) turns overlay OCR on. The async
`Engine` (`pipeline/engine.py`) is the real-time live path; on a fast file source it races,
so `--sync` is what the demos use. For a live stream, force a 720p60 format — team OCR is
unreadable below ~360p.

## Outputs (in `data/scout_out/`)

| file | what |
|---|---|
| `qual56_demo.mp4` | annotated video: 6 alliance-colored robot boxes + stable IDs + phase labels, magenta-outlined balls, real HUD (teams/score/timer), right-side per-robot metrics panel |
| `match_qual56.json` | full per-robot record: phase, held, every metric in the `{value,available,needs}` envelope, per-robot phase timeline, the read overlay (teams/scores/fuel) |
| `scouting_qual56.csv` | one row per robot, the 18 scout columns |
| `tracks_qual56.json` | robot track samples at 10 Hz with position provenance (added later; no recorded results) |
| `strategy_qual56.{json,csv,html}` | per-track strategy label or abstention, with evidence (added later; no recorded results) |
| `scout_dashboard.png` | 9-panel results dashboard (phase mix, possession, intake, ball-count timeline, 6-robot establishment, ID-stability fix, jitter, max-held, measured-vs-gated honesty panel) |

## What was recorded (class B; qual56, frames 2000–2600)

- **6-robot tracking, stable identity.** Exactly 3 red + 3 blue held every frame; IDs stay
  fixed (0–5) and **coast** through full occlusions (raw detections drop to 0 → still 6 tracked).
  Distinct IDs over 600 frames: vanilla ByteTrack 32 → 6-robot prior 6. Caveat: the "3 + 3
  every frame" is an output of the six-slot structural prior, coasting included. It is not
  detection recall. A later held-out-gate run on the same match and window recorded max 4
  robots tracked and six_full_frac 0.00 (see `README.md`), and the hand-labelled eval in
  `autobuild_log.md` recorded robot F1 0.44, precision 0.61, alliance accuracy 0.70 on qual59
  (precision 0.68, F1 0.45 with the static mask), and F1 0.356 / precision 0.444 / recall
  0.296 on `match_1080`.
- **Dense balls — never zero.** The ball model (YOLO11s@960) reads **up to 74 balls/frame**
  in a pile (5→30→57→74 as it accumulates).
- **Phases:** TRAVERSING / INTAKING / HOLDING (possession), per robot, per frame.
- **Per-robot metrics:** intake attempts, mean time-to-intake (1.4–2.6 s), max balls held
  (1–2), possession time (0–8.6 s), jitter index.
- **HUD OCR:** teams **B 8889/6933/6328  R 7907/7127/10266** (conf 1.0, voted over
  frames), match label, timer (counts down), blue score. These teams match the qm56 rosters
  recorded as TBA-verified (v1 recorded 16/16 quals agreeing with TBA at 2026ctwat), so the
  broadcast OCR agrees with the known result for this match. This is broadcast OCR, not robot
  vision.

## Second match (qual59, same broadcast)

Not a generalization test: `qual59` is `split: train` in `configs/sources.yaml`, from the
same VOD as qual56. Recorded: 6 robots held (again the structural prior), **117–135
balls/frame** detected, scores read (B 19 / R 58 at that window). It also exposed
limitations (see below). Full-match comparison against TBA (class B, qual59 only, n=1,
broadcast OCR): blue score 92 vs 92, red 593 vs 613 (3.26% error); blue fuel 92 vs 92; the
red fuel counter caps at 100 while TBA has 518 in teleop alone. `match_1080` (`ubr4m11`) is also `split:
train` from the same VOD, so it is not cross-event evidence either. `final1` is the held-out
match; `eval_held_out.py` on it measures detection-count health, not accuracy.

## Honest limitations (not bugs — physics / footage)

- **Per-robot scoring (`fuel_scored`, `shot_accuracy`, `scoring_rate`) = n/a.** Resolving a
  *made shot to a specific robot* needs a hub pose or an unambiguous shot; the classical
  flight detector is unreliable on a *moving broadcast camera* (suppressed in render). The
  **alliance** fuel/score IS read from the HUD and is authoritative.
- **Field pose on broadcast is intermittent.** AprilTags are sometimes visible, depending on
  footage; where no pose is recovered, positions are **image-approximate** (a linear scale,
  good enough for proximity-based intake which is scale-invariant). Those pixel-fallback
  positions are not metric and must not be used for zones. **Climb** is disabled (the only
  monocular signal is a bbox-growth heuristic that a robot driving toward camera can fool, so
  we never claim a climb we can't verify). The AprilTag PnP path was recorded as tested (5/5)
  and resolves on footage that shows the tags (e.g. a calibrated field cam).
- **Intake over-fires in ball-flooded endgames.** When 100+ balls blanket the field, every
  robot is always within intake radius of *some* ball, so proximity can't distinguish
  "surrounded" from "consuming." Normal play is clean; the end-of-match dump over-credits
  INTAKING.
- **Team→robot attribution is alliance-level**, not per-robot (the 6 teams are known from the
  HUD, but mapping which track is which team needs bumper-number OCR, unreliable on broadcast).
  `ScoutPipeline` never produces bumper OCR reads, so tracks stay unresolved unless
  elimination or an operator assigns them.
- **Live aggregator missing.** `metrics.aggregator` (imported by `live/run_live.py`) is not in
  this clone, so `run_live` publishing and `release_gate` end to end are broken here and the
  logged live results cannot be reproduced.
- **Team OCR robustness varies by match/window** (qual56 perfect; qual59's window misread).

## Architecture

`detect (OpenVINO) → track (ByteTrack) → 6-robot structural prior (sixbot) → identity →
phase state machine (embeds the scoring-event tracker) → metrics → export`. The robot
detector reuses the **multi-class ball model's `robot` class @960** (the single-class robot
nets detect ~0 on downscaled broadcast). Centerpiece: `pipeline/match_runner.py` +
`viz/scout_render.py`; HUD reader `scripts/hud_read.py`.

## Tests

`PYTHONPATH=src python -m pytest`. An earlier run recorded 543 passed, 1 skipped; that count
is historical (other docs quote 823 from a later tree). No count is asserted for the current
tree and no tests were run in the change that edited this file.
