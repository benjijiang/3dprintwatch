"""Turns still after still into a diagnosis for each part.

  curling   the base lifts in one place while the rest of it stays on the plate
  leaning   the whole outline is turned
  shifted   the whole outline has moved
  down      the outline is no longer there
  noodles   filament where the G-code put none

Nothing is said on one still. The toolhead hides something in most of them, so every
number is a median over the last WINDOW stills, and a fault has to hold for HOLD of them.
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .expect import Expected
from .measure import filament_score, measure
from .noodles import Noodles

WINDOW, HOLD, FIRST = 15, 5, 10  # stills, stills, and stills before judging
CURL = 0.8  # mm
LEAN = 1.5  # degrees
SHIFT = 1.2  # mm
MIN_H = 3.0  # mm of print before its shape is judged
TOLD_APART = 2.5  # least contrast of filament and plate, in spreads, to look for noodles
LOWERED = -1.2  # mm: a base this far under the plate means that the bed is down
AGREE, AGREED = 0.3, 0.6  # mm, and the share of the stills that must be that close
STICKS = 30  # the percentile of lift taken as the part of the base still stuck down


@dataclass
class Part:
    lifts: deque = field(default_factory=lambda: deque(maxlen=WINDOW))
    poses: deque = field(default_factory=lambda: deque(maxlen=WINDOW))
    shares: deque = field(default_factory=lambda: deque(maxlen=WINDOW))
    start: np.ndarray = None  # the pose at first: the camera's fit is never perfect
    first: np.ndarray = None  # and the lift of the base
    was_good: bool = False
    held: dict = field(default_factory=dict)
    told: set = field(default_factory=set)


@dataclass
class Report:
    """What is known about one part. Numbers are None until they can be judged."""
    name: str
    curl: float = None  # mm
    curl_at: tuple = None  # X and Y on the plate
    lean: float = None  # degrees
    shift: float = None  # mm
    seen: float = None  # share of the outline found
    base_in_view: float = None  # share of the base the camera can judge
    fault: str = None
    new: bool = False  # the first report with this fault
    note: str = ""


def pose(view, edges, cam):
    """The small move that best explains where the outline is: (X mm, Y mm, tilt about X
    and Y in degrees, twist in degrees), turning about the middle of the base. None if
    too little of the outline was found."""
    c = view.base.mean(0)
    k = np.isfinite(edges.off)
    b = np.isfinite(edges.lift)
    if k.sum() < 20:
        return None
    p = np.r_[view.side[k], view.base[b]]
    jac = cam.jacobian(p)
    up = jac[k.sum():, :, 2]
    size = np.linalg.norm(up, axis=1)
    # A base point is matched along the direction it would rise, so across its edge.
    ring = np.roll(view.base, -2, 0) - np.roll(view.base, 2, 0)
    edge = np.einsum("nij,nj->ni", jac[k.sum():], ring[b])
    normal = np.c_[-edge[:, 1], edge[:, 0]] / (np.linalg.norm(edge, axis=1)[:, None] + 1e-9)
    n = np.r_[view.side_n[k], normal]
    y = np.r_[edges.off[k], edges.lift[b] * np.einsum("ni,ni->n", normal, up)]
    r = p - c
    o = np.zeros(len(p))
    # The move of each point for a unit of each unknown: two shifts and three turns.
    move = np.stack([np.stack([o + 1, o, o], 1), np.stack([o, o + 1, o], 1),
                     np.stack([o, -r[:, 2], r[:, 1]], 1), np.stack([r[:, 2], o, -r[:, 0]], 1),
                     np.stack([-r[:, 1], r[:, 0], o], 1)], 2)
    a = np.einsum("ni,nij,njk->nk", n, jac, move)
    ok = np.isfinite(a).all(1) & np.isfinite(y)
    a, y = a[ok], y[ok]
    trust = np.r_[np.ones(k.sum()), np.full(b.sum(), 0.3)][ok]
    # The turn comes from the sides alone: a curled corner lifts much of the base in view,
    # which would pass for a lean. The shift then comes from both.
    sides = np.r_[np.ones(k.sum(), bool), np.zeros(b.sum(), bool)][ok]
    turn = solve(a[sides], y[sides], np.ones(sides.sum()), [3.0, 3.0, 0.07, 0.07, 0.05])[2:]
    move = solve(a[:, :2], y - a[:, 2:] @ turn, trust, [3.0, 3.0])
    return np.r_[move, np.degrees(turn)]


def solve(a, y, trust, usual):
    """Least squares that lets go of outliers, and leans to small answers: usual is the
    size that each unknown might well have."""
    prior, w = np.diag(1 / np.array(usual) ** 2), trust
    for _ in range(12):
        aw = a * (w / 10)[:, None]  # neighbors share their noise: ten count as one
        q = np.linalg.solve(aw.T @ a + prior, aw.T @ y)
        e = np.abs(y - a @ q)
        s = max(1.0, 1.5 * np.median(e))
        w = trust * np.where(e < 3 * s, (1 - (e / (3 * s)) ** 2) ** 2, 0)
    return q


def agreed(lifts):
    """The lift of each base point that most stills agree on, NaN where they don't: where
    the toolhead is often in the way, its own edges are found, each time elsewhere."""
    got = np.isfinite(lifts)
    few = got.sum(0) < FIRST // 2
    mid = np.nanmedian(np.where(few, 0, lifts), 0)
    near = (np.abs(lifts - mid) < AGREE).sum(0)
    mid[few | (near < AGREED * len(lifts))] = np.nan
    return mid


def level(base, lift):
    """Where the camera's fit puts each base point while the part still lies flat. Points
    not seen yet get theirs from the others: on a shaded face, the base may show only once
    it has come up, and that first sight of it is no sign that it is level."""
    k = np.isfinite(lift)
    xy = base[:, :2] - base[:, :2].mean(0)
    a = np.c_[np.ones(len(xy)), xy / 50]
    m = np.median(lift[k])
    fit = np.linalg.solve(a[k].T @ a[k] + np.diag([0, 5, 5]), a[k].T @ (lift[k] - m))
    out = (a @ fit + m).clip(lift[k].min(), lift[k].max())
    out[k] = lift[k]
    return out


def smooth(v, n):
    """A moving median around a ring that leaves out NaN: n points wide."""
    around = np.stack([np.roll(v, s) for s in range(-(n // 2), n // 2 + 1)])
    few = np.isfinite(around).sum(0) < n * 0.6
    out = np.nanmedian(np.where(few, 0, around), 0)
    out[few] = np.nan
    return out


class Watch:
    def __init__(self, job, cam):
        self.expected, self.cam = Expected(job, cam), cam
        self.parts = {i: Part() for i in job.objects}
        self.noodles, self.noodles_held, self.noodles_told = Noodles(cam), 0, False
        self.strays = None  # cells of the plate with filament out of place

    def add(self, still, layer):
        """Take in a still (BGR) taken while the printer was printing this layer: a list
        of Reports, one a part, and one for the plate if there are noodles."""
        done = layer - 1
        if done not in self.expected.job.layer_z:
            return []
        views = self.expected.views(done)
        h = self.expected.nozzle(done)
        covered = np.zeros(still.shape[:2], bool)
        for v in views.values():
            covered |= v.mask
        edges = {i: measure(still, v, self.cam) for i, v in views.items() if h >= MIN_H}
        # During a filament change the bed drops a few mm, and the printer still says that
        # it is printing. Every base then shows below the plate: not a still to judge.
        if edges and self._bed_is_low(views, edges):
            return []
        out = [self._part(i, v, edges.get(i)) for i, v in views.items()]
        stray = self._noodles(still, covered, h, layer)
        return out + ([stray] if stray else [])

    def _bed_is_low(self, views, edges):
        """Whether most of the bases in view are found, all about as far under the plate.
        Both matter: where a part has been knocked off, a few stray edges are found, and
        those stills must not be thrown away."""
        lift = np.concatenate([e.lift for e in edges.values()])
        got = lift[np.isfinite(lift)]
        if len(got) < max(12, 0.4 * sum(views[i].base_seen.sum() for i in edges)):
            return False
        low, mid, high = np.percentile(got, (20, 50, 80))
        return mid < LOWERED and high - low < 0.6

    def _part(self, i, view, e):
        p, r = self.parts[i], Report(self.expected.name(i))
        r.base_in_view = float(view.base_seen.mean())
        if e is None:
            r.note = f"too low to judge under {MIN_H:g} mm"
            return r
        total = len(view.side) + view.base_seen.sum()
        if total < 30:
            r.note = "too little of it is in view"
            return r
        p.shares.append((np.isfinite(e.off).sum() + np.isfinite(e.lift).sum()) / total)
        p.lifts.append(e.lift)
        q = pose(view, e, self.cam)
        if q is not None:
            p.poses.append(q)
        if len(p.shares) < FIRST:
            r.note = "settling"
            return r

        r.seen = float(np.median(p.shares))
        if r.seen > 0.5:
            p.was_good = True
        if not p.was_good:
            r.note = "can't make out its outline, so it isn't judged"
            return r
        found = "down" if r.seen < 0.35 else None
        if found is None:
            lift = agreed(np.stack(p.lifts))
            if p.first is None and np.isfinite(lift).sum() >= 12:
                p.first = level(view.base, lift)
            r.curl, r.curl_at = self._curl(view, lift, p.first)
            if r.curl is not None and r.curl > CURL:
                found = "curling"
        if found != "down" and len(p.poses) >= FIRST:
            q = np.median(np.stack(p.poses), 0)
            if p.start is None:
                p.start = q
            q = q - p.start
            r.shift, r.lean = float(np.hypot(*q[:2])), float(np.hypot(*q[2:4]))
            if r.lean > LEAN:
                found = "leaning"
            elif r.shift > SHIFT:
                found = "shifted"
        for f in ("down", "leaning", "shifted", "curling"):
            p.held[f] = p.held.get(f, 0) + 1 if f == found else 0
        if found and p.held[found] >= HOLD:
            r.fault, r.new = found, found not in p.told
            p.told.add(found)
        return r

    def _curl(self, view, lift, first):
        """How far the base has come up at its worst place, against the part of it that is
        still stuck down, and where: (mm, (X, Y))."""
        # What was there from the start is the camera's fit, unless it is twice as big.
        got = []
        for v, limit in ((lift if first is None else lift - first, 1.0), (lift, 2.0)):
            s = smooth(v, 7)
            if np.isfinite(s).sum() < 12:
                continue
            up = s - np.nanpercentile(s, STICKS)
            j = int(np.nanargmax(up))
            got.append((up[j] / limit, j))
        if not got:
            return None, None
        size, j = max(got)
        return float(size), (round(float(view.base[j, 0]), 1), round(float(view.base[j, 1]), 1))

    def _noodles(self, still, covered, h, layer):
        score, contrast = filament_score(still, covered)
        if score is None or contrast < TOLD_APART:
            return None
        self.strays = self.noodles.add(score.astype(np.float32), covered, h, self._working(layer))
        self.noodles_held = self.noodles_held + 1 if self.strays.any() else 0
        if self.noodles_held < HOLD:
            return None
        ys, xs = np.nonzero(self.strays)
        r = Report("the plate", fault="noodles", new=not self.noodles_told)
        r.curl_at = (float(xs.mean() * 0.5), float(ys.mean() * 0.5))
        r.note = f"{self.strays.sum() * 0.25:.0f} mm2 of stray filament"
        self.noodles_told = True
        return r

    def _working(self, layer):
        """The X and Y that the nozzle works between on a layer: x0, y0, x1, y1."""
        j = self.expected.job
        seg = j.seg[j.layer == layer].reshape(-1, 2)
        return (0.0, 0.0, 256.0, 256.0) if not len(seg) else (*seg.min(0), *seg.max(0))
