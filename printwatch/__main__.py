"""Watch a P1S print for failures, with its own chamber camera.

    python -m printwatch check                         can the printer be reached?
    python -m printwatch record FOLDER                 keep a print's stills, judge nothing
    python -m printwatch show JOB.gcode.3mf STILL.jpg --layer 95   does the camera fit?
    python -m printwatch replay JOB.gcode.3mf FOLDER   judge a recording
    python -m printwatch watch JOB.gcode.3mf           judge the print in progress

JOB is the sliced file: in Bambu Studio, File > Export > Export plate sliced file.
The printer's address is kept in printer.toml, which check asks for the first time.
"""
import argparse
import csv
import os
import sys
import time
import tomllib
import warnings
from pathlib import Path

import cv2
import numpy as np

from . import gcode, printer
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


def load_image(path):
    """cv2.imread, for any path: on Windows, it can't open one with accents."""
    try:
        return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None


def save_image(path, image):
    """Write a JPEG in one go, so that a viewer never sees half of one."""
    new = path.with_name(path.name + ".new")
    cv2.imencode(".jpg", image)[1].tofile(new)
    try:
        os.replace(new, path)
    except PermissionError:  # on Windows, while a viewer has it open
        new.unlink(missing_ok=True)


def judge(watch, items, alerts, on_new=None, on_each=None):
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
            save_image(path, draw(watch, still, layer, reports))
            for r in new:
                print(f"layer {layer}: {say(r)}  ({path})", flush=True)
            if on_new:
                on_new(new)
        if on_each:
            on_each(still, layer, reports)


def numbers(r):
    """A part's numbers in a line."""
    if r.seen is None or r.note:
        return f"{r.name}: {r.note or 'settling'}"
    mm = lambda v, unit: "?" if v is None else f"{v:.1f}{unit}"
    return (f"{r.name}: lift {mm(r.curl, ' mm')}, lean {mm(r.lean, ' deg')}, "
            f"shift {mm(r.shift, ' mm')}, {100 * r.seen:.0f}% of the outline found")


class Recorder:
    """Keeps every still of a print, and what the printer said as it came."""

    def __init__(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        self.folder, new = folder, not (folder / "frames.csv").exists()
        self.table = open(folder / "frames.csv", "a", newline="", encoding="utf-8")
        self.rows, self.count = csv.writer(self.table), 0
        if new:
            self.rows.writerow(("file", "time", "layer", "state", "stage"))

    def keep(self, jpeg, now):
        if now.state not in ("RUNNING", "PAUSE"):
            return
        t = time.time()
        name = f"{stamp(t)}.jpg"
        (self.folder / name).write_bytes(jpeg)
        self.rows.writerow((name, f"{t:.3f}", now.layer, now.state, now.stage))
        self.table.flush()
        self.count += 1


def stamp(t):
    return time.strftime("%m%d-%H%M%S", time.localtime(t)) + f"-{int(t % 1 * 1000):03d}"


class Live:
    """A print in progress, or the next one to start."""

    def __init__(self, p, folder=None):
        self.recorder = Recorder(folder) if folder else None
        self.status = printer.Status(p)
        self.feed = printer.Feed(p, self.status, self.recorder and self.recorder.keep)
        self.asked = None  # when Pause was pressed

    def stills(self, layers=None):
        """(name, still, layer) for each still that can be judged, until the print is over.
        layers: how many the sliced file has, to notice a wrong one."""
        gate, last, running, told = printer.Gate(), None, False, False
        quiet = time.monotonic()
        self.feed.start()
        try:
            while True:
                item = self.feed.next()
                now = item[1] if item else self.status.now()
                if (now.state, now.stage) != last and now.state:
                    print(f"printer: {now.state}, stage {now.stage}, layer {now.layer} of "
                          f"{now.layers}: {now.task}", flush=True)
                    last = now.state, now.stage
                if item and now.fresh:
                    quiet = time.monotonic()
                elif time.monotonic() - quiet > 60:
                    print("nothing from the printer for a minute; still trying", flush=True)
                    quiet = time.monotonic()
                if now.state == "PAUSE" and self.asked:
                    print("the printer has paused", flush=True)
                    self.asked = None
                elif self.asked and time.monotonic() - self.asked > 15:
                    print("the printer did NOT pause: it refuses that unless Developer Mode is "
                          "on. Pause it by hand.", flush=True)
                    self.asked = None
                running |= now.state in ("RUNNING", "PAUSE")
                if running and now.state in ("FINISH", "FAILED", "IDLE"):
                    print("the print is over", flush=True)
                    return
                if layers and running and now.layers and now.layers != layers and not told:
                    print(f"WARNING: the printer is printing {now.layers} layers, but this file "
                          f"has {layers}. It is probably another plate, or sliced again since: "
                          "don't trust what follows.", flush=True)
                    told = True
                if not item or not now.fresh or not gate.open(now.state, now.stage, now.layer):
                    continue
                still = cv2.imdecode(np.frombuffer(item[0], np.uint8), cv2.IMREAD_COLOR)
                if still is not None:
                    yield stamp(time.time()), still, int(now.layer)
        finally:
            self.feed.over.set()
            self.status.close()

    def pause(self):
        self.status.pause()
        self.asked = time.monotonic()


def recorded(folder):
    gate = printer.Gate()
    with open(folder / "frames.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            stage = int(r["stage"]) if r["stage"].lstrip("-").isdigit() else None
            layer = int(r["layer"]) if r["layer"].isdigit() else None
            if gate.open(r["state"], stage, layer):
                still = load_image(folder / r["file"])
                if still is not None:
                    yield Path(r["file"]).stem, still, layer


def settings(path, ask=False):
    """The Printer in printer.toml; ask: ask for it if there is no such file."""
    if not path.exists():
        if not ask:
            sys.exit(f"there is no {path} here: run  python -m printwatch check  first")
        print("The printer's screen shows these, under its settings (the network page has the "
              "first two).")
        host = input("IP address: ").strip()
        code = input("Access code: ").strip()
        serial = input("Serial number (starts with 01P on a P1S): ").strip().upper()
        path.write_text("".join(f"{k} = {json_string(v)}\n" for k, v in
                                (("host", host), ("serial", serial), ("access_code", code))),
                        encoding="utf-8")
        print(f"saved in {path}; delete it to start over\n")
    got = tomllib.loads(path.read_text(encoding="utf-8-sig"))  # Notepad may add a mark
    try:
        return printer.Printer(**got)
    except TypeError as e:
        sys.exit(f"{path}: {e}; see printer.example.toml")


def json_string(v):
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'


def check(p, out):
    """Try each connection in turn, and say what is wrong. True if all is well."""
    import socket
    for name, port in (("status", p.status_port), ("camera", p.camera_port)):
        try:
            socket.create_connection((p.host, port), 5).close()
        except OSError as e:
            print(f"NO   can't reach the printer's {name} at {p.host}:{port} ({e}).\n     Is the "
                  "IP address right, the printer on, and this computer on the same network?")
            return False
    print(f"ok   the printer answers at {p.host}")
    status, end = printer.Status(p), time.monotonic() + 20
    while time.monotonic() < end and not status.now().state and not status.problem:
        time.sleep(0.2)
    now = status.now()
    if not now.state:
        why = (f"{status.problem}. Is the access code right?" if status.problem else
               "it connected but says nothing. Is the serial number right?" if status.connected
               else "no connection. Is the access code right?")
        print(f"NO   status: {why}")
        status.close()
        return False
    print(f"ok   status: {now.state}, layer {now.layer} of {now.layers}, {now.task or 'no job'}")
    status.close()
    try:
        jpeg = next(printer.connect_camera(p))
    except OSError as e:
        print(f"NO   camera: {e}\n     Close other live views (Bambu Studio, Home Assistant): it "
              "serves two at once.")
        return False
    out.write_bytes(jpeg)
    print(f"ok   camera: a picture is in {out}")
    return True


def main():
    ap = argparse.ArgumentParser(prog="printwatch", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("printer.toml"))
    sub = ap.add_subparsers(dest="do", required=True)
    sub.add_parser("check")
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

    sys.stdout.reconfigure(errors="replace")

    if args.do == "check":
        sys.exit(0 if check(settings(args.config, ask=True), Path("check.jpg")) else 1)
    if args.do == "record":
        live = Live(settings(args.config), args.folder)
        print(f"recording into {args.folder}; Ctrl+C stops it", flush=True)
        for _ in live.stills():
            if live.recorder.count % 300 == 1:
                print(f"{live.recorder.count} stills", flush=True)
        return
    p = settings(args.config) if args.do == "watch" else None
    watch = Watch(gcode.load(args.job), Camera.load(args.camera))
    if args.do == "show":
        still = load_image(args.still)
        if still is None:
            ap.error(f"can't read {args.still}")
        save_image(args.out, draw(watch, still, args.layer, []))
        print(f"wrote {args.out}: the green outline should sit on the part, within about 15 px")
        return
    print("watching", ", ".join(watch.expected.name(i) for i in watch.parts), flush=True)
    if args.do == "replay":
        judge(watch, recorded(args.folder), args.alerts)
        return
    live, last = Live(p, args.record), {"line": 0.0, "view": 0.0}
    args.alerts.mkdir(parents=True, exist_ok=True)
    print(f"the newest view is kept in {args.alerts / 'live.jpg'}; Ctrl+C stops", flush=True)

    def react(new):
        print("\a", end="", flush=True)
        if args.pause and any(r.fault in ("down", "leaning") for r in new):
            print("pressing Pause", flush=True)
            live.pause()

    def show(still, layer, reports):
        t = time.monotonic()
        if t - last["view"] > 10:
            last["view"] = t
            save_image(args.alerts / "live.jpg", draw(watch, still, layer, reports))
        if t - last["line"] > 60 and reports:
            last["line"] = t
            print(f"layer {layer}: " + "; ".join(numbers(r) for r in reports), flush=True)
    judge(watch, live.stills(max(watch.expected.job.layer_z)), args.alerts, react, show)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("stopped")
