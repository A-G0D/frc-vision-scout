# FRC Vision Scout

Track FRC robots and estimate their roles from match video.

[![FRC Vision Scout · Synthetic tracks](demo/preview.png)](https://github.com/A-G0D/frc-vision-scout/raw/refs/heads/main/demo/index.html)

[Download simulated match](https://github.com/A-G0D/frc-vision-scout/raw/refs/heads/main/demo/index.html) · [Strategy rules](v2/configs/strategy.yaml)

## Reading the results

**A** indicates a stored evaluation artifact, **B** a historical result without the raw data in this checkout, and **C** an unevaluated feature.

## Prototype status

The original pipeline is in `src/`. The rewrite is in `v2/`. Both still need end-to-end validation.

- **v1** (class B numbers) showed feasibility on one real event stream: a ball detector
  reported at 90.7% mAP, 31fps live on an Intel Arc iGPU, and 100% match-ID agreement
  against The Blue Alliance on 16/16 qualification matches from that one stream. The 90.7%
  is agreement with the auto-labelling teacher with frame leakage between train and val, not
  accuracy against human labels. The 31fps is the detector only, not a full pipeline, and
  the broadcast is not 60fps-processed end to end. Robot detection never worked in v1
  (YOLO-World produced 0 robot labels), and per-robot scoring attribution was never solved.
- **v2** is a ground-up rewrite: configs, eval gates, a cloud-training app and a test suite.
  The v2 module bodies (detect, track, geometry, fuse, eval) are implemented, not TODO
  scaffolding, but implemented is not validated: see `v2/RESULTS.md` for what has been
  measured and with what provenance. HUB/TOWER centres and `hub_image_regions` in
  `v2/configs/field_2026_rebuilt.yaml` are still placeholders. The real AprilTag map is
  `v2/configs/apriltags_2026.json`.
- All recorded results come from one historical event (2026ctwat, NE Waterbury), mostly the
  same VOD. Nothing has been run against a live stream or a different event.
- 60fps is a design target, not a measurement. Recorded v2 figures (class B): 3.8 fps
  synchronous, 2.2 fps rising to 11.9 fps with the gated `sync_performance` settings.
- Root video assets referenced in some docs (e.g. `match_720.mp4`) are not present in this
  working tree, so any "quick start" that names them cannot be reproduced as written.

## How to run it
**v1**, from repo root (requires `yt-dlp`, `ffmpeg`, `opencv-python`, `numpy`):
```bash
python src/scan_timeline.py data/ngvsHrmoW8U_144p.mp4
```
This needs the source video downloaded first (`src/youtube_extractor.py`); the file is not
included in this repo (see Known gaps). OCR-based overlay reading additionally needs
`easyocr` installed and is only partly built.

**v2**, from `v2/` (requires the deps in `v2/pyproject.toml`, notably `torch`, `ultralytics`,
`openvino`, `pytest`):
```bash
cd v2
pip install -e ".[train]" easyocr     # ultralytics loads the detector; easyocr is for --hud
PYTHONPATH=src python scripts/run_scout.py --sync --source data/footage/qual56.mp4 \
  --out-dir data/scout_out --match qual56 --hud
```
This also needs source footage at the given path and the detector in
`weights/ball_openvino_model/`; neither ships in this repo.
`configs/deploy.yaml` sets `sync_performance.hud_ocr: false`, so `--sync` alone does not
read teams or scores; `--hud` turns the overlay OCR on.

Tests (v2, from `v2/`):
```bash
python -m pytest -q
```
No pass count is asserted for the current tree and no tests were run in this documentation
change. Historical counts (543 in `v2/RESULTS.md`, 823 in `v2/README.md`) are from earlier
trees and are not reproducible from this clone.

## Offline strategy scouting (unvalidated)

`v2/scripts/scout_strategy.py` classifies saved per-robot tracks into strategy labels
(cycler, defender, neutral_zone, alliance_zone, stationary, or abstain with a reason) and
aggregates per event. No strategy accuracy has been measured; thresholds are hand-set design
priors. See "Offline strategy scouting" in `v2/README.md` for commands and outputs, and
`IMPLEMENTATION.md` at the repo root for implementation notes.

## Layout
- `src/`: v1: broadcast-overlay match extraction (`scan_timeline.py`, `overlay_detect.py`,
  `match_list.py`, `verify_tba.py`) plus classical/YOLO ball and robot detection
  (`detect_fuel*.py`, `detect_robots.py`, `pipeline*.py`) and the OpenVINO live deploy path
  (`live_openvino.py`).
- `v2/src/frcscout/`: v2 package: `io/` (config, types), `pipeline/` (orchestrator,
  scheduler), `detect/`, `track/`, `geometry/` (AprilTag pose, field mapping), `fuse/`
  (event/attribution logic), `strategy/` (offline strategy labels from saved tracks), `eval/`
  (gates, metrics, TBA verification).
- `v2/configs/`: all tunables (timing in seconds/meters, not frame counts). HUB/TOWER centres
  in `field_2026_rebuilt.yaml` are placeholders; `apriltags_2026.json` is the real tag map.
- `v2/tests/`: the v2 test suite.
- `colab/`, `kaggle/`: cloud training notebooks (teacher-student distillation to OpenVINO).
- `PROJECT_SUMMARY.md`, `ARCHITECTURE.md`, `UPGRADE_PLAN.md`: v1 results and gap writeups.
- `v2/README.md`, `v2/RESULTS.md`, `v2/AUTONOMOUS.md`: v2 design rationale and results.

## Known gaps
- Robot detection never worked in v1 (0 labels from YOLO-World). v2 has a bumper-colour
  filter and 6-robot prior, but recorded accuracy is low (class B, hand-labelled qual59
  frames: robot F1 0.44, precision 0.61, alliance accuracy 0.70; with the static mask
  precision 0.68, F1 0.45). The "3 red + 3 blue every frame" in `v2/RESULTS.md` is the
  six-slot prior coasting, not detection recall.
- Per-robot scoring attribution is unsolved in both v1 and v2 (alliance-level only).
- Per-robot team identity: `ScoutPipeline` never produces bumper-number OCR reads, so tracks
  stay unresolved unless elimination or an operator assigns them.
- v2 module bodies are implemented but not validated; passing tests do not show the
  detection or geometry logic is correct on real footage.
- AprilTag pose from broadcast footage is intermittent and footage-dependent. Without a
  pose, positions are pixel-fallback and not metric; do not use them for zones.
- `metrics.aggregator` is missing from this clone (see Limits), so `v2/live/run_live.py`
  end-to-end publishing and `release_gate` do not work here, and logged live results cannot
  be reproduced.
- Score check against TBA (class B, qual59 only, n=1, broadcast OCR not robot vision): blue
  score 92 vs 92, red 593 vs 613 (3.26% error); blue fuel 92 vs 92; the red fuel counter caps
  at 100 while TBA has 518 in teleop alone.
- No validation against a live stream or a different contest event. Within the one event,
  `qual59` and `match_1080` (`ubr4m11`) are both `split: train` in `configs/sources.yaml`
  and come from the same VOD, so neither is held-out or cross-event evidence. `final1` is the
  held-out match. `v2/scripts/eval_held_out.py` runs on it, but it measures detection-count
  health (robots tracked, balls detected), not accuracy. See `v2/README.md`.
- Root video assets some docs reference are missing from this working tree.

## Score and timer reader (v2, CPU only)

`v2/src/frcscout/detect/digit_ocr.py` reads the score and match-timer boxes of the overlay with numpy and OpenCV only: Otsu threshold, connected components, template match against Hershey-font digits. The existing easyocr path in `overlay_ocr.py` needs easyocr or tesseract, neither of which installs in the CPU-only setup this was measured on.

```
cd v2
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt   # once
.venv/bin/python -m pytest -q
.venv/bin/python scripts/bench_overlay_ocr.py 200 --out results/overlay_ocr.json
```

```
frames 200   fps 88
score exact  1.00 (clean 1.00, degraded 1.00)
timer exact  0.96 (clean 1.00, degraded 0.91, held-out font 0.97)
```

The bench draws 640x360 frames with a blue-score box and a timer box at the `_LIVE_BAR_ROIS` positions, in three Hershey fonts, with brightness jitter, noise, blur and JPEG. Level 0 is clean; level 1 is degraded. Triplex is not in the template set. Command above, machine `macOS arm64, cv2 5.1.0` (as recorded in `v2/results/overlay_ocr.json`, the one class A artifact), one core under `nice`.

### Limits

- Synthetic data only. Templates and test frames both come from Hershey fonts, so the numbers are optimistic. No real broadcast frame is in the repo and none was committed.
- Degraded timer accuracy is 0.91. Typical misses: a "1" merging with the colon halo is read as "2", and 5/6 confusion.
- The ROI coordinates are placeholders for the real REBUILT overlay; `OverlayReader({"ocr": "template"})` uses the new reader for score and timer only (fuel, phase and teams still need easyocr and are left unset), and the bench measures through it.
- v1 and v2 are still not an end-to-end product (see above).
- `metrics.aggregator` (MatchRecordBuilder, referenced by `v2/live/run_live.py` and the build log) was real but never committed: an old generated `.gitignore` line excluded `v2/metrics/`. No source survives in this clone, so its test was deleted and `run_live.py`'s aggregator path is broken until it is rewritten.
- Tests need Python 3.10 or newer.

## License

MIT, see `LICENSE`.
