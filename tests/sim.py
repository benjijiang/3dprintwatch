"""Made-up prints on a real plate, to test the watch.

The plate, its glints and its light are a real P1S still. The parts are drawn on it with
their own geometry (a mesh of the box, bent or turned), not with the code under test, and
through a camera that is slightly wrong on purpose, as a fitted one always is.
"""
from pathlib import Path

import cv2
import numpy as np

from printwatch.camera import Camera

DATA = Path(__file__).resolve().parents[1] / "testdata"
STILL_H = 18.8  # mm printed when the real still was taken
LAYER = 0.2
FILAMENT = {"white": (232, 220, 215), "red": (45, 40, 200), "gray": (135, 132, 130),
            "black": (38, 36, 36)}  # BGR


def gcode(boxes, layers):
    """Bambu-style G-code of boxes: {label: (x0, y0, x1, y1)}."""
    out = ["G90", "M83"]
    for n in range(1, layers + 1):
        out += [f"; Z_HEIGHT: {n * LAYER:.2f}", f"; layer num/total_layer_count: {n}/{layers}",
                f"G1 Z{n * LAYER:.2f}"]
        for i, (x0, y0, x1, y1) in boxes.items():
            a, b, c, d = x0 + 0.21, y0 + 0.21, x1 - 0.21, y1 - 0.21
            out += [f"; printing object box{i} id:{i} copy 0",
                    f"; start printing object, unique label id: {i}", "; FEATURE: Outer wall",
                    "; LINE_WIDTH: 0.42", f"; LAYER_HEIGHT: {LAYER}", f"G1 X{a} Y{b} F30000",
                    f"G1 X{c} Y{b} E1", f"G1 X{c} Y{d} E1", f"G1 X{a} Y{d} E1", f"G1 X{a} Y{b} E1",
                    f"; stop printing object, unique label id: {i}"]
    return "\n".join(out)


def curl(corner, mm, reach):
    """A corner of the box that lifts by mm, fading out over reach mm. Upper layers were
    laid at the right height after some of the lift, so they rose less."""
    def bend(p, box, h):
        x = box[0] if corner[0] == "l" else box[2]
        y = box[1] if corner[1] == "f" else box[3]
        away = np.hypot(p[:, 0] - x, p[:, 1] - y)
        up = mm * np.clip(1 - away / reach, 0, 1) ** 1.5
        q = p.copy()
        q[:, 2] += up * (1 - 0.8 * (p[:, 2] + h) / h)
        return q
    return bend


def tip(degrees, axis="x"):
    """The whole box turned about one bottom edge, as when it comes loose."""
    def bend(p, box, h):
        a, q = np.radians(degrees), p.copy()
        k, pivot = (0, box[2]) if axis == "x" else (1, box[3])
        r, z = p[:, k] - pivot, p[:, 2] + h
        q[:, k] = pivot + r * np.cos(a) + z * np.sin(a)
        q[:, 2] = -r * np.sin(a) + z * np.cos(a) - h
        return q
    return bend


def shift(dx, dy):
    return lambda p, box, h: p + (dx, dy, 0)


class Scene:
    def __init__(self, seed=0, camera_error=1.0, color="white", shadow=0.45):
        """camera_error: about how many px the real camera is off the fitted one."""
        self.rng = np.random.default_rng(seed)
        self.fitted = Camera.load(DATA / "p1s_camera.json")
        g = lambda s: float(self.rng.normal(0, s * camera_error))
        self.cam = self.fitted.moved(x=g(0.12), y=g(0.12), z=g(0.12), yaw=g(0.05), pitch=g(0.04),
                                     roll=g(0.05), f=g(0.8), u0=g(0.5), v0=g(0.5))
        self.still = cv2.imread(str(DATA / "p1s_real_still.jpg")).astype(np.float32)
        self.color, self.shadow = np.array(FILAMENT[color], np.float32), shadow
        self._plate = None, None

    def plate(self, h):
        """The real plate, moved to where it would be h mm below the nozzle."""
        if self._plate[0] != h:
            v, u = np.mgrid[0:720, 0:1280].astype(float)
            xy = self.cam.to_plane(np.c_[u.ravel(), v.ravel()], -h)
            far = np.isnan(xy).any(1) | (np.abs(xy) > 400).any(1)
            uv = self.fitted.project(np.c_[np.nan_to_num(xy), np.full(len(xy), -STILL_H)])
            uv[far] = np.c_[u.ravel(), v.ravel()][far]
            uv = np.nan_to_num(uv, nan=-1).astype(np.float32).reshape(720, 1280, 2)
            self._plate = h, cv2.remap(self.still, uv, None, cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_REFLECT)
        return self._plate[1].copy()

    def box(self, img, box, h, bend=None):
        x0, y0, x1, y1 = box
        faces = []
        steps = lambda a, b: np.linspace(a, b, max(2, int(abs(b - a) / 1.5) + 1))
        for wall, shade in (("l", 1.0), ("f", 0.55), ("r", 0.35), ("b", 0.4)):
            along = steps(y0, y1) if wall in "lr" else steps(x0, x1)
            fixed = dict(l=x0, r=x1, f=y0, b=y1)[wall]
            zs = np.linspace(-h, 0, 9)
            for a, b in zip(along, along[1:]):
                for i, (lo, hi) in enumerate(zip(zs, zs[1:])):
                    c = [(a, lo), (b, lo), (b, hi), (a, hi)]
                    p = np.array([(fixed, s, z) if wall in "lr" else (s, fixed, z) for s, z in c])
                    faces.append((p, shade, i == 0))
        for a, b in zip(steps(x0, x1), steps(x0, x1)[1:]):
            faces.append((np.array([(a, y0, 0), (b, y0, 0), (b, y1, 0), (a, y1, 0)]), 0.95, False))
        warp = (lambda p: bend(p, box, h)) if bend else (lambda p: p)
        # The dark gap under anything that has lifted.
        gap = np.zeros(img.shape[:2], np.uint8)
        q = warp(np.concatenate([p[:2] for p, _, low in faces if low])).reshape(-1, 2, 3)
        on_plate = q[:, ::-1] * (1, 1, 0) - (0, 0, h)
        for uv in self.cam.project(np.concatenate([q, on_plate], 1)).reshape(-1, 4, 2):
            if np.isfinite(uv).all():
                cv2.fillConvexPoly(gap, np.round(uv).astype(np.int32), 255)
        dark = cv2.GaussianBlur(gap.astype(np.float32) / 255, (0, 0), 1.0)[..., None]
        img *= 1 - dark * (1 - self.shadow)
        p = warp(np.concatenate([p for p, _, _ in faces])).reshape(-1, 4, 3)
        uv = self.cam.project(p).reshape(-1, 4, 2)
        for i in np.argsort(-np.linalg.norm(p.mean(1) - self.cam.pos, axis=1)):
            if np.isfinite(uv[i]).all():
                cv2.fillConvexPoly(img, np.round(uv[i] * 16).astype(np.int32),
                                   [float(c) for c in self.color * faces[i][1]], cv2.LINE_AA, 4)

    def noodle(self, img, middle, size, h, seed=3):
        """A tangle of filament lying around a spot on the plate."""
        rng = np.random.default_rng(seed)
        t = np.linspace(0, 1, 160)
        path = np.zeros((160, 3))
        for k in range(1, 7):
            a, b = rng.normal(0, 1 / k ** 0.7, 3), rng.uniform(0, 6.3, 3)
            path += a * np.sin(2 * np.pi * k * t[:, None] + b)
        path *= size / 2 / np.abs(path[:, :2]).max()
        path[:, 2] = np.abs(path[:, 2]) * 0.4 - h + 0.5
        path[:, :2] += middle
        uv = self.cam.project(path)
        thick = np.linalg.norm(self.cam.jacobian([[*middle, -h]])[0, :, 0]) * 0.6
        cv2.polylines(img, [np.round(uv * 16).astype(np.int32)], False,
                      [float(c) for c in self.color], max(1, round(thick)), cv2.LINE_AA, 4)

    def toolhead(self, img, x, y):
        """A dark block over the nozzle, smeared by its motion."""
        base = np.array([(-25, -28), (30, -28), (30, 40), (-25, 40)]) + (x, y)
        pts = np.r_[np.c_[base, np.full(4, 5.0)], np.c_[base, np.full(4, 60.0)],
                    [[x - 1, y, 0.0], [x + 1, y, 0.0]]]
        uv = self.cam.project(pts)
        uv = uv[np.isfinite(uv).all(1)]
        if len(uv) < 4:
            return
        m = np.zeros(img.shape[:2], np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(np.round(uv).astype(np.int32)), 255)
        n = int(self.rng.integers(5, 45)) | 1
        m = cv2.blur(m, (n, 5)).astype(np.float32)[..., None] / 255
        img[:] = img * (1 - m) + 30 * m

    def shot(self, boxes, h, bends=None, noodles=(), gone=(), toolhead=True):
        """A still, as the printer would send it."""
        img, bends = self.plate(h), bends or {}
        for middle, size in noodles:
            self.noodle(img, middle, size, h)
        mid = lambda b: np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, -h / 2])
        for i in sorted(boxes, key=lambda i: -np.linalg.norm(mid(boxes[i]) - self.cam.pos)):
            if i not in gone:
                self.box(img, boxes[i], h, bends.get(i))
        if toolhead:
            b = boxes[self.rng.choice(list(boxes))]
            self.toolhead(img, self.rng.uniform(b[0], b[2]), self.rng.uniform(b[1], b[3]))
        img = cv2.GaussianBlur(img, (0, 0), 0.7) * self.rng.uniform(0.94, 1.06)
        img += self.rng.normal(0, 4, img.shape)
        img = np.clip(img, 0, 255).astype(np.uint8)
        return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1], 1)
