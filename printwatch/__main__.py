"""Watch a P1S print for failures, with its own chamber camera.

    python -m printwatch record FOLDER                 keep a print's stills, judge nothing
    python -m printwatch show JOB.gcode.3mf STILL.jpg --layer 95   does the camera fit?
    python -m printwatch replay JOB.gcode.3mf FOLDER   judge a recording
    python -m printwatch watch JOB.gcode.3mf           judge the print in progress

JOB is the sliced file: in Bambu Studio, File > Export > Export plate sliced file.
The printer's address is read from printer.toml (see printer.example.toml).
"""
import argparse
import csv
import time
import tomllib
import warnings
from pathlib import Path

import cv2
import numpy as np

from . import gcode
from .camera import Camera
from .watch import Watch

CAMERA = Path(__file__).resolve().parents[1] / "testdata" / "p1s_camera.json"
COLOR = {None: (90, 220, 90), "curling": (0, 140, 255), "leaning": (0, 80, 255),
         "shifted": (0, 80, 255), "down": (0, 0, 255)}  # BGR


def draw(watch, still, layer, reports):
    """The still with each part's outline as the G-code has it, and what is wrong."""
    out = still.copy()
    views = watch.expected.views(layer - 1)
    named = {r.name: r for r in reports}
    for i, v in views.items():
        r = named.get(watch.expected.name(i))
        color = COLOR.get(r.fault if r else None)
        found, _ = cv2.findContours(v.mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, found, -1, color, 1, cv2.LINE_AA)
        if r and r.fault == "curling":
            h = watch.expected.nozzle(layer - 1)
            u, w = watch.cam.project([[*r.curl_at, -h]])[0]
            cv2.circle(out, (int(u), int(w)), 22, COLOR["curling"], 2, cv2.LINE_AA)
    if watch.strays is not None and watch.strays.any() and "the plate" in named:
        h = watch.expected.nozzle(layer - 1)
        cells = watch.noodles.xy[watch.strays.ravel()]
        for u, w in watch.cam.project(np.c_[cells, np.full(len(cells), -h)]):
            cv2.circle(out, (int(u), int(w)), 1, (0, 0, 255), -1)
    for n, r in enumerate(x for x in reports if x.fault):
        (w, h), _ = cv2.getTextSize(say(r), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 1)
        y = 12 + 34 * n
        cv2.rectangle(out, (12, y), (28 + w, y + h + 14), (0, 0, 0), cv2.FILLED)
        cv2.putText(out, say(r), (20, y + h + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255),
                    1, cv2.LINE_AA)
    return out


def say(r):
    where = f" near X {r.curl_at[0]:.0f} Y {r.curl_at[1]:.0f}" if r.curl_at else ""
    return {"curling": lambda: f"{r.name}: base lifted {r.curl:.1f} mm{where}",
            "leaning": lambda: f"{r.name}: leaning {r.lean:.1f} degrees",
            "shifted": lambda: f"{r.name}: moved {r.shift:.1f} mm",
            "down": lambda: f"{r.name}: no longer standing where it should",
            "noodles": lambda: f"stray filament{where}, {r.note}"}[r.fault]()


def judge(watch, items, alerts, on_new=None):
    """Run stills through the watch, and keep a picture of each new fault."""
    told = {}
    for name, still, layer in items:
        reports = watch.add(still, layer)
        for r in reports:
            if r.note and told.get(r.name) != r.note and not r.fault:
                print(f"layer {layer}: {r.name}: {r.note}", flush=True)
            told[r.name] = r.note
        new = [r for r in reports if r.new]
        if new:
            alerts.mkdir(parents=True, exist_ok=True)
            path = alerts / f"layer{layer:04d}-{name}-{new[0].fault}.jpg"
            cv2.imwrite(str(path), draw(watch, still, layer, reports))
            for r in new:
                print(f"layer {layer}: {say(r)}  ({path})", flush=True)
            if on_new:
                on_new(new)


def live(config, keep=None, quiet=False):
    """(name, still, layer) as they come, while the printer is really printing. keep: a
    folder for every still, judged or not."""
    from .printer import Status, judged, stills
    status, last = Status(config["host"], config["serial"], config["access_code"]), None
    table = None
    if keep:
        keep.mkdir(parents=True, exist_ok=True)
        new = not (keep / "frames.csv").exists()
        table = open(keep / "frames.csv", "a", newline="")
        rows = csv.writer(table)
        if new:
            rows.writerow(("file", "time", "layer", "state", "stage"))
    for jpeg in stills(config["host"], config["access_code"]):
        layer, state, stage = status.get()
        if (state, stage) != last:
            print(f"printer: {state}, stage {stage}, layer {layer}", flush=True)
            last = state, stage
        now = time.time()
        name = time.strftime("%H%M%S", time.localtime(now)) + f"-{int(now % 1 * 1000):03d}"
        if table and state in ("RUNNING", "PAUSE"):
            (keep / f"{name}.jpg").write_bytes(jpeg)
            rows.writerow((f"{name}.jpg", f"{now:.3f}", layer, state, stage))
            table.flush()
        if not quiet and layer and judged(state, stage):
            still = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if still is not None:
                yield status, name, still, int(layer)


def recorded(folder):
    from .printer import judged
    with open(folder / "frames.csv", newline="") as f:
        for r in csv.DictReader(f):
            stage = int(r["stage"]) if r["stage"].lstrip("-").isdigit() else None
            still = cv2.imread(str(folder / r["file"]))
            if still is not None and r["layer"].isdigit() and judged(r["state"], stage):
                yield Path(r["file"]).stem, still, int(r["layer"])


def main():
    ap = argparse.ArgumentParser(prog="printwatch", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("printer.toml"))
    sub = ap.add_subparsers(dest="do", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("folder", type=Path)
    for name in ("show", "replay", "watch"):
        p = sub.add_parser(name)
        p.add_argument("job", type=Path)
        if name == "show":
            p.add_argument("still", type=Path)
            p.add_argument("--layer", type=int, required=True, help="as the printer shows it")
            p.add_argument("-o", "--out", type=Path, default=Path("show.jpg"))
        if name == "replay":
            p.add_argument("folder", type=Path)
        p.add_argument("--camera", type=Path, default=CAMERA,
                       help="the fitted camera; the default is another P1S's, close but not yours")
        p.add_argument("--alerts", type=Path, default=Path("alerts"))
    p.add_argument("--record", type=Path, help="also keep every still in this folder")
    p.add_argument("--pause", action="store_true",
                   help="press Pause when a part is down or leaning (needs Developer Mode)")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", "All-NaN|Mean of empty", RuntimeWarning)

    config = None
    if args.do in ("record", "watch"):
        config = tomllib.loads(args.config.read_text())
    if args.do == "record":
        for _ in live(config, args.folder, quiet=True):
            pass
        return
    watch = Watch(gcode.load(args.job), Camera.load(args.camera))
    if args.do == "show":
        still = cv2.imread(str(args.still))
        if still is None:
            ap.error(f"can't read {args.still}")
        cv2.imwrite(str(args.out), draw(watch, still, args.layer, []))
        print(f"wrote {args.out}: the green outline should sit on the part, within about 15 px")
        return
    print("watching", ", ".join(watch.expected.name(i) for i in watch.parts), flush=True)
    if args.do == "replay":
        judge(watch, recorded(args.folder), args.alerts)
        return
    at = {}

    def items():
        for status, *item in live(config, args.record):
            at["status"] = status
            yield item

    def react(new):
        if args.pause and any(r.fault in ("down", "leaning") for r in new):
            print("pressing Pause", flush=True)
            at["status"].pause()
    judge(watch, items(), args.alerts, react)


if __name__ == "__main__":
    main()
