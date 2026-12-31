"""How far each edge in a still is from where the G-code puts it.

At every outline point, a line of pixels is read across the edge, and the edge is where
the average color before it differs most from the average after it. Averages, not
gradients: a textured plate is full of glints that make strong gradients.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .expect import SEARCH

UP, DOWN = 4.0, SEARCH  # mm of lift searched for at the base, above and below the plate
STEP = 0.1  # mm between samples there
REACH, WING = 14.0, 4.0  # px searched either side of the sides; px averaged on each side
CLEAR = 0.55  # least fall across an edge, as a share of the body against the plate
APART = 1.5  # least difference between the two, in spreads of the plate


@dataclass
class Edges:
    lift: np.ndarray  # mm that each base point is above the plate, NaN where not seen
    off: np.ndarray  # px that each side point is off, outward; NaN where not seen


def features(still):
    """The still as four numbers a pixel: its color, and how rough it is around there. A
    textured plate is grainy and plastic is smooth, which tells a gray part from a plate
    of the same gray."""
    img = cv2.GaussianBlur(still.astype(np.float32), (0, 0), 0.8)
    g = cv2.cvtColor(still, cv2.COLOR_BGR2GRAY).astype(np.float32)
    var = cv2.blur(g * g, (5, 5)) - cv2.blur(g, (5, 5)) ** 2
    rough = 30 * np.log1p(np.sqrt(np.maximum(var, 0)) / 3)
    return np.dstack([img, rough])


def usual_spread(img, mask):
    """How much the plate around an object varies, as a covariance, without the few
    pixels that are something else: other parts, a glint."""
    k = lambda n: np.ones((n, n), np.uint8)
    m = mask.astype(np.uint8)
    ring = (cv2.dilate(m, k(61)) > 0) & ~(cv2.dilate(m, k(17)) > 0)
    a = img[ring]
    a = a[::len(a) // 6000 + 1]
    if len(a) < 100:
        return None
    mid = np.median(a, 0)
    far = np.abs(a - mid) / (1.48 * np.median(np.abs(a - mid), 0) + 2)
    a = a[(far < 3).all(1)]
    return np.cov(a.T) + 16 * np.eye(a.shape[1]) if len(a) > 50 else None


def filament_score(still, mask):
    """(the still as one number a pixel, about 1 for filament and 0 for plate, by color
    alone; how well the two can be told apart), for finding stray filament."""
    img = cv2.GaussianBlur(still.astype(np.float32), (0, 0), 0.8)
    spread = usual_spread(img, mask)
    body = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    if spread is None or body.sum() < 60:
        return None, 0.0
    ring = (cv2.dilate(mask.astype(np.uint8), np.ones((61, 61), np.uint8)) > 0) & ~mask
    lit, plate = np.median(img[body], 0), np.median(img[ring], 0)
    w = np.linalg.solve(spread, lit - plate)
    gap = float(w @ (lit - plate))
    return ((img - plate) @ (w / max(gap, 1e-6)).astype(np.float32)), float(np.sqrt(gap))


def step_at(rows, wing):
    """Where along each row the values fall from about 1 to about 0 the most: (index,
    size of the fall)."""
    c = np.cumsum(np.pad(rows, ((0, 0), (1, 0))), 1)
    n = rows.shape[1]
    mid = np.arange(wing, n - wing + 1)
    before = (c[:, mid] - c[:, mid - wing]) / wing
    after = (c[:, mid + wing] - c[:, mid]) / wing
    fall = before - after
    best = fall.argmax(1)
    rowi = np.arange(len(rows))
    top = fall[rowi, best]
    # Between samples: the peak of a parabola through the best and its neighbors.
    l, r = fall[rowi, np.maximum(best - 1, 0)], fall[rowi, np.minimum(best + 1, len(mid) - 1)]
    bend = l - 2 * top + r
    part = np.where(bend < -1e-9, 0.5 * (l - r) / np.minimum(bend, -1e-9), 0)
    return mid[best] + part.clip(-0.5, 0.5), top


def along(rows, n):
    """Average each row (points, samples, features) with its neighbors along the outline,
    ignoring NaN rows."""
    shape, flat = rows.shape, rows.reshape(len(rows), -1)
    ok = np.isfinite(flat).all(1)
    pad, wrap = n // 2, cv2.BORDER_WRAP if len(rows) > n else cv2.BORDER_REPLICATE
    out = np.zeros_like(flat)
    count = np.zeros(len(rows))
    fill = np.where(ok[:, None], flat, 0)
    index = np.arange(len(rows))
    for s in range(-pad, pad + 1):
        at = (index + s) % len(rows) if wrap == cv2.BORDER_WRAP else (index + s).clip(0, len(rows) - 1)
        out += fill[at]
        count += ok[at]
    out = np.where(ok[:, None], out / np.maximum(count, 1)[:, None], np.nan)
    return out.reshape(shape).astype(np.float32)


def as_steps(rows, spread, ends):
    """Each row as numbers that are about 1 where it starts, in the body, and 0 where it
    ends, on the plate; and how far apart the two are. Judged point by point: a part's
    shaded face can be darker than the plate while its lit one is brighter."""
    inner, outer = rows[:, :ends].mean(1), rows[:, -ends:].mean(1)
    d = inner - outer
    w = np.linalg.solve(spread, d.T).T
    gap = np.einsum("nk,nk->n", w, d)
    score = np.einsum("nsk,nk->ns", rows - outer[:, None], w) / np.maximum(gap, 1e-6)[:, None]
    return score.clip(-1, 1.5), np.sqrt(np.maximum(gap, 0))


def sample(img, uv):
    p = uv.astype(np.float32)
    return cv2.remap(img, p[..., 0], p[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=(float("nan"),) * 4)


def measure(still, view, cam):
    """The Edges of one object in a still (BGR)."""
    img = features(still).astype(np.float32)
    spread = usual_spread(img, view.mask)
    n = len(view.base)
    out = Edges(np.full(n, np.nan), np.full(len(view.side), np.nan))
    if spread is None:
        return out
    k = np.nonzero(view.base_seen)[0]
    if len(k) > 4:
        # Along the line that the base would rise on, from high to low, so that it goes
        # from body to plate. Not past the top of a low print.
        up = np.arange(min(UP, -0.8 * view.base[0, 2]), -DOWN - 1e-6, -STEP)
        pts = np.repeat(view.base[k, None], len(up), 1)
        pts[..., 2] += up
        rows = np.full((n, len(up), 4), np.nan, np.float32)
        rows[k] = sample(img, cam.project(pts).reshape(len(k), len(up), 2))
        rows = along(rows, 7)[k]
        scale = np.linalg.norm(cam.jacobian(view.base[k])[:, :, 2], axis=1)  # px per mm
        wing = int(np.clip(round(WING / np.median(scale) / STEP), 4, len(up) // 4))
        ok = np.isfinite(rows).all((1, 2))
        if ok.any():
            score, gap = as_steps(rows[ok], spread, int(1.0 / STEP))
            i, fall = step_at(score, wing)
            good = (fall > CLEAR) & (gap > APART)
            out.lift[k[ok][good]] = np.interp(i - 0.5, np.arange(len(up)), up)[good]
    if len(view.side):
        o = np.arange(-REACH, REACH + 0.25, 0.5)
        uv = view.side_uv[:, None] + o[None, :, None] * view.side_n[:, None]
        rows = along(sample(img, uv), 5)
        ok = np.isfinite(rows).all((1, 2))
        if ok.any():
            score, gap = as_steps(rows[ok], spread, 10)
            i, fall = step_at(score, int(WING / 0.5))
            good = (fall > CLEAR) & (gap > APART)
            out.off[ok] = np.where(good, np.interp(i - 0.5, np.arange(len(o)), o), np.nan)
    return out
