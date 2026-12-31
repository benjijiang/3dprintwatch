#!/usr/bin/env python3
"""How well the watch does on made-up prints: python tests/evaluate.py [runs per case] [words in the case]

Each run is a print of 15 to 25 mm tall parts that is fine for 20 stills, and then has a
fault for 20 more (or has none). Every run has its own camera error, noise and toolhead.
"""
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # one process a core is enough
import numpy as np  # noqa: E402

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import cv2  # noqa: E402

import sim  # noqa: E402
from printwatch.gcode import parse  # noqa: E402
from printwatch.watch import Watch  # noqa: E402

BOX = {1: (58.0, 72.0, 102.0, 108.0)}  # 44 x 36 mm, near the middle
FAR = {1: (150.0, 84.0, 195.0, 112.0)}  # 45 x 28 mm, farther away, on clear plate
FINE, BAD = 20, 20  # stills
CASES = [("clean, near", BOX, {}, None), ("clean, far", FAR, {}, None),
         ("clean, red", BOX, dict(color="red"), None), ("clean, gray", BOX, dict(color="gray"), None),
         ("clean, black", BOX, dict(color="black"), None),
         ("clean, two parts", {**BOX, 2: (62.0, 118.0, 84.0, 134.0)}, {}, None),
         ("clean, camera 2x worse", BOX, dict(camera_error=2.0), None)]
for mm in (0.5, 1.0, 1.5, 2.0, 3.0):
    CASES.append((f"front-left corner up {mm} mm", BOX, {}, ("bend", sim.curl("lf", mm, 30), "curling")))
CASES += [
    ("same, 1.5 mm, no dark gap", BOX, dict(shadow=1.0), ("bend", sim.curl("lf", 1.5, 30), "curling")),
    ("same, 1.5 mm, red", BOX, dict(color="red"), ("bend", sim.curl("lf", 1.5, 30), "curling")),
    ("same, 1.5 mm, black", BOX, dict(color="black"), ("bend", sim.curl("lf", 1.5, 30), "curling")),
    ("same, 1.5 mm, far part", FAR, {}, ("bend", sim.curl("lf", 1.5, 30), "curling")),
    ("back-left corner up 1.5 mm", BOX, {}, ("bend", sim.curl("lb", 1.5, 30), "curling")),
    ("front-right corner up 1.5 mm", BOX, {}, ("bend", sim.curl("rf", 1.5, 30), "curling")),
    ("back-right corner up 3 mm", BOX, {}, ("bend", sim.curl("rb", 3.0, 30), "curling")),
    ("tipped 2 deg", BOX, {}, ("bend", sim.tip(2), "leaning")),
    ("tipped 4 deg", BOX, {}, ("bend", sim.tip(4), "leaning")),
    ("tipped 4 deg, other way", BOX, {}, ("bend", sim.tip(4, "y"), "leaning")),
    ("moved 2 mm", BOX, {}, ("bend", sim.shift(2, 0), "shifted")),
    ("moved 4 mm", BOX, {}, ("bend", sim.shift(0, 4), "shifted")),
    ("knocked off", BOX, {}, ("gone", None, "down")),
    ("noodles, 20 mm", BOX, {}, ("noodle", ((75, 125), 20), "noodles")),
    ("noodles, 20 mm, in front", BOX, {}, ("noodle", ((35, 95), 20), "noodles")),
    ("noodles, 40 mm", BOX, {}, ("noodle", ((70, 130), 40), "noodles")),
]


def run(job):
    """(first fault, stills it took, any fault in the good stretch, last numbers)."""
    case, seed = job
    cv2.setNumThreads(1)
    warnings.filterwarnings("ignore")
    _, boxes, scene, fault = CASES[case]
    s = sim.Scene(seed, **scene)
    w = Watch(parse(sim.gcode(boxes, 130)), s.fitted)
    early, first, took, last = None, None, None, None
    for n in range(FINE + BAD):
        layer = 75 + n // 2 + seed % 20
        kw = {}
        if fault and n >= FINE:
            if fault[0] == "bend":
                kw["bends"] = {1: fault[1]}
            elif fault[0] == "gone":
                kw["gone"] = [1]
            else:
                kw["noodles"] = [fault[1]]
        reports = w.add(s.shot(boxes, (layer - 1) * sim.LAYER, **kw), layer)
        for r in reports:
            if r.fault and n < FINE:
                early = early or r.fault
            elif r.fault and first is None:
                first, took = r.fault, n - FINE + 1
        last = reports[0] if reports else last
    return case, first, took, early, (last.curl, last.lean, last.shift, last.seen, last.base_in_view)


def main():
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    only = " ".join(sys.argv[2:])
    jobs = [(c, s) for c in range(len(CASES)) if only in CASES[c][0] for s in range(runs)]
    print(f"{runs} runs a case. Numbers: medians over the runs, at the last still.")
    print(f"{'case':32s} {'found':>7s} {'as':>30s} {'stills':>6s} {'early':>5s}  "
          "curl mm  lean  shift  seen")
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        results = pool.map(run, jobs)
        for c, _ in jobs[::runs]:
            show(CASES[c][0], [next(results) for _ in range(runs)])


def show(name, rs):
    said = [r[1] for r in rs if r[1]]
    kinds = ", ".join(f"{k} {said.count(k)}" for k in sorted(set(said))) or "-"
    took = [r[2] for r in rs if r[2]]
    n = np.array([[np.nan if v is None else v for v in r[4]] for r in rs], float)
    m = np.nanmedian(n, 0)
    print(f"{name:32s} {len(said):3d}/{len(rs):<3d} {kinds:>30s} "
          f"{np.median(took) if took else np.nan:6.0f} {sum(bool(r[3]) for r in rs):5d}  "
          f"{m[0]:7.2f} {m[1]:5.2f} {m[2]:6.2f} {m[3]:5.2f}", flush=True)


if __name__ == "__main__":
    main()
