"""What the camera should see at a layer: every object's silhouette, the points around its
base where it meets the plate, and the points along its sides."""
from dataclasses import dataclass

import cv2
import numpy as np

SUB = 16  # cv2 draws at 1/16 px
SPACING = 0.5  # mm between base points
SEARCH = 3.5  # mm below the plate that measure.py looks for a base edge
SKIN = 3.0  # mm under the nozzle that the toolhead usually hides, so it isn't judged


@dataclass
class View:
    """One object at one layer. Pixels are (u, v)."""
    mask: np.ndarray  # pixels it covers
    base: np.ndarray  # (N, 3) base points, the same ones at every layer
    base_seen: np.ndarray  # which of them the camera has a clear view of
    side: np.ndarray  # (M, 3) points along the rest of the outline
    side_uv: np.ndarray
    side_n: np.ndarray  # outward normals in the picture


class Expected:
    def __init__(self, job, cam):
        self.job, self.cam = job, cam
        self.rings = {i: self._ring(i) for i in job.objects}
        self.middle = {i: r.mean(0) for i, r in self.rings.items()}
        self._last = None, None

    def name(self, i):
        return self.job.names.get(i, "the print")

    def nozzle(self, layer):
        """The nozzle's height once a layer is done. In a by-object print, the bed comes
        back up for the next object."""
        z = self.job.layer_z
        return min(z[layer], z.get(layer + 1, z[layer]))

    def _ring(self, i):
        """(N, 2) points around the outside of an object's first layer, brim included."""
        j = self.job
        k = j.obj == i
        k &= j.layer == j.layer[k].min()
        seg, half = j.seg[k], j.width[k] / 2
        at = seg.reshape(-1, 2).min(0) - 3
        scale = 20  # px per mm
        size = np.ceil((seg.reshape(-1, 2).max(0) + 3 - at) * scale).astype(int)
        img = np.zeros(size[::-1], np.uint8)
        for (x0, y0, x1, y1), w in zip(seg, half):
            a, b = (tuple(int(q) for q in np.round((np.array(p) - at) * scale))
                    for p in ((x0, y0), (x1, y1)))
            cv2.line(img, a, b, 255, max(1, round(2 * w * scale)))
        img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        found, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        ring = max(found, key=cv2.contourArea)[:, 0].astype(float) / scale + at
        gone = np.r_[0, np.cumsum(np.hypot(*np.diff(ring, axis=0, append=ring[:1]).T))]
        t = np.arange(0, gone[-1], SPACING)
        ring = np.r_[ring, ring[:1]]
        return np.c_[np.interp(t, gone, ring[:, 0]), np.interp(t, gone, ring[:, 1])]

    def _walls(self, i, layer):
        """The object's printed lines up to a layer, as corners of their top and sides."""
        j = self.job
        k = (j.obj == i) & (j.layer <= layer)
        a, b, half = j.seg[k, :2], j.seg[k, 2:], j.width[k, None] / 2
        along = (b - a) / (np.hypot(*(b - a).T)[:, None] + 1e-9)
        out = np.c_[-along[:, 1], along[:, 0]] * half
        a, b = a - along * half, b + along * half
        top = j.z[k] - self.nozzle(layer)
        low = top - j.height[k]
        at = lambda p, z: np.c_[p, z]
        return np.concatenate([
            np.stack([at(a + out, top), at(b + out, top), at(b - out, top), at(a - out, top)], 1),
            np.stack([at(a + out, top), at(b + out, top), at(b + out, low), at(a + out, low)], 1),
            np.stack([at(a - out, top), at(b - out, top), at(b - out, low), at(a - out, low)], 1)])

    def views(self, layer):
        """{object: View} of everything printed so far, once a layer is done."""
        if self._last[0] == layer:
            return self._last[1]
        cam, shape = self.cam, (self.cam.height, self.cam.width)
        masks, walls = {}, {}
        for i in self.job.objects:
            if not ((self.job.obj == i) & (self.job.layer <= layer)).any():
                continue
            quads = walls[i] = self._walls(i, layer)
            uv = cam.project(quads).reshape(-1, 4, 2)
            uv = uv[np.isfinite(uv).all((1, 2)) & (np.abs(uv) < 4000).all((1, 2))]
            img = np.zeros(shape, np.uint8)
            for q in np.round(uv * SUB).astype(np.int32):
                cv2.fillConvexPoly(img, q, 255, shift=4)
            found, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, found, -1, 255, cv2.FILLED)
            masks[i] = img > 0
        out = {}
        for i, mask in masks.items():
            others = np.zeros(shape, bool)
            for n, m in masks.items():
                if n != i:
                    others |= m
            others = cv2.dilate(others.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
            out[i] = self._view(i, layer, mask, others, walls[i])
        self._last = layer, out
        return out

    def _view(self, i, layer, mask, others, quads):
        cam, h = self.cam, self.nozzle(layer)
        ring = self.rings[i]
        base = np.c_[ring, np.full(len(ring), -h)]
        uv = cam.project(base)
        # A base point is seen if the picture just under it is bare plate: not the object
        # itself, not another one, and inside the frame.
        under = uv - 3.0 * unit(cam.jacobian(base)[:, :, 2])
        seen = inside(uv, mask.shape, 8) & inside(under, mask.shape, 8)
        seen[seen] &= ~at(mask, under[seen]) & ~at(others, uv[seen])
        # Nor may another part stand where its edge is searched for, just below.
        low = cam.project(base - (0, 0, SEARCH))
        seen &= inside(low, mask.shape, 2)
        seen[seen] &= ~at(others, low[seen])
        # Close to the body's own outline, or it is hidden behind the object.
        edge = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
        seen[seen] &= at(edge, uv[seen]) < 2.5

        found, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_NONE)
        pts, normals = [], []
        for c in found:
            c = c[:, 0].astype(float)
            if len(c) < 30:
                continue
            soft = np.stack([smooth_ring(c[:, k], 5) for k in (0, 1)], 1)
            t = unit(np.roll(soft, -3, 0) - np.roll(soft, 3, 0))
            n = np.c_[-t[:, 1], t[:, 0]]
            probe = soft + 3 * n  # flip normals that point into the body
            ok = inside(probe, mask.shape, 0)
            flip = np.zeros(len(n), bool)
            flip[ok] = at(mask, probe[ok])
            n[flip] *= -1
            pts.append(soft[::2])
            normals.append(n[::2])
        if not pts:
            none = np.zeros((0, 2))
            return View(mask, base, seen, np.zeros((0, 3)), none, none)
        suv, n = np.concatenate(pts), np.concatenate(normals)
        # Where each outline pixel is in space: the nearest spot on a printed line.
        spots = on_walls(quads)
        suv32, spot_uv = suv.astype(np.float32), cam.project(spots).astype(np.float32)
        spot_uv = np.nan_to_num(spot_uv, nan=-1e4)
        side = spots[[int(((spot_uv - p) ** 2).sum(1).argmin()) for p in suv32]]
        away = suv + 6 * n
        keep = (inside(suv, mask.shape, 14) & (side[:, 2] < -SKIN) & (side[:, 2] > 0.6 - h))
        keep[keep] &= ~at(others, away[keep]) & ~at(others, suv[keep])
        return View(mask, base, seen, side[keep], suv[keep], n[keep])


def on_walls(quads, most=20000):
    """(N, 3) spots about 1 mm apart along the sides of printed lines."""
    a, b = quads[:, 0], quads[:, 1]
    n = np.ceil(np.linalg.norm(b - a, axis=1)).astype(int).clip(1)
    i = np.repeat(np.arange(len(n)), n)
    t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[i]
    spots = np.unique(np.round(a[i] + t[:, None] * (b - a)[i], 1), axis=0)
    # Thinned out by height, not at random, so that no stretch of wall is left bare.
    levels = np.unique(spots[:, 2])
    keep = levels[::len(spots) // most + 1]
    return spots[np.isin(spots[:, 2], keep)]


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def inside(uv, shape, margin):
    with np.errstate(invalid="ignore"):
        return ((uv >= margin) & (uv < np.array(shape[::-1]) - margin)).all(1)


def at(img, uv):
    p = uv.astype(int)
    return img[p[:, 1], p[:, 0]]


def smooth_ring(v, n):
    """A moving average of n values around a closed ring."""
    pad = n // 2
    return np.convolve(np.r_[v[-pad:], v, v[:pad]], np.ones(n) / n, "valid")
