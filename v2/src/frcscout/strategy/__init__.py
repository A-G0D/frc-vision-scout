"""Offline strategy scouting: saved robot tracks -> interpretable labels with evidence.

    recorder     FrameState stream -> tracks_<key>.json (provenance kept on every sample)
    zones        field zones from the official AprilTag map
    calibration  operator image->field homography for a fixed camera
    features     tracks -> zone occupancy, cycles, shadowing, motion, track quality
    classify     features -> one label with evidence, or an abstention with a reason
    match        one match: tracks + match record -> strategy_<key>.json document
    aggregate    many matches -> per-team strategy table; agreement with human labels
    report       CSV / HTML renderers
"""
