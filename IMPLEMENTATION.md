# Offline strategy scouting: implementation notes

Python syntax and static analysis reviewed. No tracks or footage were available in this checkout. No runtime evaluation or accuracy measurement.

## Plan and status

One path was prioritised: video → saved tracks → strategy label with evidence → event table.

| Step | Where (under `v2/`) | Status |
|---|---|---|
| Record stable robot tracks with position provenance | `src/frcscout/strategy/recorder.py`, `pipeline/match_runner.py` | written, not run |
| Field zones from the real AprilTag map | `strategy/zones.py` | written, not run |
| Optional fixed-camera calibration | `strategy/calibration.py` | written, not run |
| Features, rules, abstention | `strategy/features.py`, `strategy/classify.py`, `configs/strategy.yaml` | written, not run; thresholds are guesses |
| Match document, CSV and HTML report | `strategy/match.py`, `strategy/report.py` | written, not run |
| Event roll-up and human-label comparison | `strategy/aggregate.py` | written, not run |
| CLI | `scripts/run_scout.py`, `scripts/scout_strategy.py`, `make strategy`, `make event-strategy` | written, not run |
| Strategy in the team table and pick list (shown, never ranked) | `scripts/build_event_scout.py`, `scripts/make_picklist.py` | written, not run |
| README and results reconciled | `README.md`, `PROJECT_SUMMARY.md`, `v2/README.md`, `v2/RESULTS.md` | done; `v2/autobuild_log.md` left as history |

## How a label is made

- Labels are `cycler`, `defender`, `neutral_zone`, `alliance_zone` and `stationary`.
- Each rule is a list of conditions, such as time in a zone, cycles per minute or time near an
  opponent. The rule scores as its weakest condition. Every value is kept as evidence.
- The score is rule strength, not a probability.
- It abstains, with a reason, when the alliance is unknown, positions are not metric, usable
  time is under 30 s or 40% of the window, the track jumps, defense cannot be evaluated, no
  rule fits, or two rules are too close.
- A team gets a primary strategy only after 2 classified matches with a 60% share.

## Four facts kept separate

| Fact | Field | Source |
|---|---|---|
| Match | `match_identity` | operator key, TBA key and broadcast label, plus whether they agree |
| Teams in the match | `roster` | operator or HUD OCR |
| Which track is which team | `robots[*].identity` | `--assign`, elimination or bumper OCR, with confidence |
| Score | `scores` | HUD OCR; `is_final` only if the timer read 0:00 |

Unresolved tracks are counted as unattributed and never credited to a team. Matches whose
operator key and broadcast label disagree are left out of the event table.

## Behaviour changes in existing code

- Pixel-fallback positions no longer count as metres for tower, defense and jitter logic.
- A robot with no detection no longer borrows another robot's position.
- `defense_time_s` is now accumulated. It was reported as available but never incremented.
- Overlay scores feed OPR only when the timer read 0:00.

## Usage

From `v2/`, with footage and detector weights in place (neither ships here):

```bash
# video -> match, tracks and strategy files
PYTHONPATH=src python scripts/run_scout.py --sync --hud --frames 0 \
  --source data/footage/qual56.mp4 --out-dir data/scout_out \
  --match qual56 --event 2026ctwat --field-calib calib.json

# name tracks or change calibration later, without the video (track numbers are examples)
PYTHONPATH=src python scripts/scout_strategy.py match \
  --record data/scout_out/match_qual56.json --field-calib calib.json --assign 0=7907

PYTHONPATH=src python scripts/scout_strategy.py event --scout-dir data/scout_out --event 2026ctwat
PYTHONPATH=src python scripts/scout_strategy.py compare --scout-dir data/scout_out --labels human_labels.csv
```

The calibration format and output files are described in `v2/README.md`. Re-running `match`
replaces that match's strategy files, so pass the calibration and every `--assign` again.

## Limits

- Without a tag pose or a calibration, every track abstains. Tag pose on broadcast footage is
  intermittent, so expect many abstentions.
- A calibration holds only while the camera does not pan, zoom or cut. This is not detected.
- Nothing in the pipeline produces bumper-number reads. In practice teams need `--assign`.
- Recorded robot detection is weak (F1 0.44 on qual59, from project logs). A swapped track gives
  a wrong label unless the swap causes visible jumps.
- If the timer is unreadable, AUTO and pre/post-match footage are included, and the report says so.
- `team` in the older `scouting_<key>.csv` still falls back to the track number, because an
  existing test requires it. Use `strategy_<key>.csv` for team identity.
- `v2/live/run_live.py` publishing is still broken: `metrics.aggregator` is missing.

## Next validation

1. Run the existing suite (`python -m pytest -q` in `v2/`) and `ruff check src tests`.
2. Run one full clip with `--hud` and a calibration. Check the track file, the HTML report and
   the abstention reasons against the video.
3. Have a person label tracks (`match_key,track_id,label`) without seeing the output.
4. Tune `configs/strategy.yaml` on some matches, then report `compare` coverage and agreement
   only on held-out ones, ideally from another event.
