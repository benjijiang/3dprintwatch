"""Reads Bambu Studio / OrcaSlicer G-code into what the camera can see: the outer walls
and brim of every object, layer by layer."""
import math
import re
import zipfile
from dataclasses import dataclass, field

import numpy as np

WORD = re.compile(r"([A-Z])([-+]?\d*\.?\d+)")
SEEN = {"Outer wall": 0, "Overhang wall": 0, "Brim": 1, "Support": 0, "Support interface": 0}
WHOLE = -1  # the object number of plastic outside any labelled object


@dataclass
class Job:
    seg: np.ndarray  # (N, 4): x0, y0, x1, y1 of each line's middle
    z: np.ndarray  # the line's top, mm above the plate
    height: np.ndarray
    width: np.ndarray
    layer: np.ndarray  # as the printer reports it, from 1
    obj: np.ndarray
    brim: np.ndarray
    layer_z: dict  # layer: nozzle height
    names: dict = field(default_factory=dict)

    @property
    def objects(self):
        return [int(i) for i in np.unique(self.obj)]


def read_text(path):
    """The G-code of a .gcode file, or of the first plate in a sliced .gcode.3mf."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            plates = sorted(n for n in z.namelist()
                            if re.fullmatch(r"Metadata/plate_\d+\.gcode", n))
            if not plates:
                raise ValueError(f"{path} isn't sliced: export the plate sliced file")
            return z.read(plates[0]).decode("utf-8", "replace")
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def arc(x, y, nx, ny, i, j, clockwise, chord=0.5):
    """Points along a G2 or G3 arc, its end included."""
    cx, cy = x + i, y + j
    r, a0 = math.hypot(i, j), math.atan2(y - cy, x - cx)
    sweep = math.atan2(ny - cy, nx - cx) - a0
    if clockwise and sweep >= 0:
        sweep -= 2 * math.pi
    elif not clockwise and sweep <= 0:
        sweep += 2 * math.pi
    n = max(1, math.ceil(abs(sweep) * r / chord))
    return [(cx + r * math.cos(a0 + sweep * k / n), cy + r * math.sin(a0 + sweep * k / n))
            for k in range(1, n)] + [(nx, ny)]


def parse(text):
    rows, names, layer_z = [], {}, {}
    x = y = z = e = 0.0
    rel, rel_e = False, False
    layer, obj, kind, width, height, top, name = 0, WHOLE, None, 0.42, 0.2, 0.0, ""
    for raw in text.splitlines():
        s = raw.strip()
        if s.startswith(";"):
            c = s[1:].strip()
            if c.startswith("FEATURE:"):
                kind = SEEN.get(c[8:].strip())
            elif c.startswith("LINE_WIDTH:"):
                width = float(c[11:])
            elif c.startswith("LAYER_HEIGHT:"):
                height = float(c[13:])
            elif c.startswith("Z_HEIGHT:"):
                top = float(c[9:])
            elif c.startswith("layer num/total_layer_count:"):
                layer = int(c.split(":")[1].split("/")[0])
                layer_z[layer] = top
            elif c.startswith("printing object "):
                name = c[16:].split(" id:")[0]
            elif c.startswith("start printing object, unique label id:"):
                obj = int(c.rsplit(":", 1)[1])
                names.setdefault(obj, name or f"object {obj}")
            elif c.startswith("stop printing object, unique label id:"):
                obj = WHOLE
            continue
        code = s.split(";", 1)[0].strip().upper()
        cmd = code.split(None, 1)[0] if code else ""
        if cmd in ("G90", "G91"):
            rel = cmd == "G91"
        elif cmd in ("M82", "M83"):
            rel_e = cmd == "M83"
        elif cmd == "G92":
            e = float(dict(WORD.findall(code[3:])).get("E", e))
        elif cmd in ("G0", "G1", "G2", "G3"):
            w = {k: float(v) for k, v in WORD.findall(code[2:])}
            base = (x, y, z) if rel else (0.0, 0.0, 0.0)
            nx, ny, nz = (w[k] + b if k in w else now
                          for k, b, now in zip("XYZ", base, (x, y, z)))
            push = 0.0
            if "E" in w:
                push = w["E"] if rel_e else w["E"] - e
                e = e + w["E"] if rel_e else w["E"]
            if push > 0 and (nx, ny) != (x, y) and kind is not None and layer > 0:
                path = [(nx, ny)]
                if cmd in ("G2", "G3"):
                    path = arc(x, y, nx, ny, w.get("I", 0.0), w.get("J", 0.0), cmd == "G2")
                a = x, y
                for b in path:
                    rows.append((*a, *b, nz, height, width, layer, obj, kind))
                    a = b
            x, y, z = nx, ny, nz
    if not rows:
        raise ValueError("no outer walls found: is this G-code from Bambu Studio or Orca?")
    a = np.array(rows, float)
    return Job(a[:, :4], a[:, 4], a[:, 5], a[:, 6], a[:, 7].astype(int), a[:, 8].astype(int),
               a[:, 9] == 1, layer_z, names)


def load(path):
    return parse(read_text(path))
