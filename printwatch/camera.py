"""The chamber camera's model: where it sits, where it points, and its fisheye lens.

Coordinates are in mm: X and Y as in the G-code, Z up from the nozzle tip's plane. On a
P1S the bed drops and the toolhead moves only in X and Y, so that plane is fixed in the
picture: the plate under a print h mm tall is at Z = -h, and one model serves every layer.
"""
import functools
import json
import math
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Camera:
    x: float
    y: float
    z: float
    yaw: float  # degrees from +Y toward +X
    pitch: float  # degrees below level
    roll: float
    f: float  # px per radian
    u0: float
    v0: float
    k1: float = 0.0
    k2: float = 0.0
    k3: float = 0.0
    k4: float = 0.0
    width: int = 1280
    height: int = 720

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    def moved(self, **by):
        """This camera with some numbers changed by the given amounts."""
        return replace(self, **{k: getattr(self, k) + v for k, v in by.items()})

    @property
    def pos(self):
        return np.array([self.x, self.y, self.z])

    @functools.cache
    def axes(self):
        """Rows: unit vectors to the camera's right, down and forward."""
        yaw, pitch, roll = np.radians((self.yaw, self.pitch, self.roll))
        fwd = np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch),
                        -math.sin(pitch)])
        right = np.array([math.cos(yaw), -math.sin(yaw), 0.0])
        down = np.cross(fwd, right)
        c, s = math.cos(roll), math.sin(roll)
        return np.array([c * right + s * down, c * down - s * right, fwd])

    def _radius(self, t):
        q = t * t
        return self.f * t * (1 + q * (self.k1 + q * (self.k2 + q * (self.k3 + q * self.k4))))

    def project(self, pts):
        """(N, 2) pixels of (N, 3) points; NaN for points behind the camera."""
        d = (np.asarray(pts, float).reshape(-1, 3) - self.pos) @ self.axes().T
        rho = np.hypot(d[:, 0], d[:, 1])
        t = np.arctan2(rho, d[:, 2])
        s = np.divide(self._radius(t), rho, out=np.full_like(rho, self.f), where=rho > 1e-9)
        out = np.c_[self.u0 + d[:, 0] * s, self.v0 + d[:, 1] * s]
        out[(d[:, 2] <= 1) | (t > 1.25)] = np.nan
        return out

    def to_plane(self, uv, z):
        """(N, 2) X and Y where the rays through pixels meet the level plane at Z = z; NaN
        where they never do."""
        uv = np.asarray(uv, float).reshape(-1, 2)
        d = uv - (self.u0, self.v0)
        r = np.hypot(*d.T)
        grid = np.linspace(0, 1.25, 4001)
        t = np.interp(r, self._radius(grid), grid)
        s = np.divide(np.sin(t), r, out=np.zeros_like(r), where=r > 1e-9)
        ray = np.c_[d * s[:, None], np.cos(t)] @ self.axes()
        far = np.where(ray[:, 2] < -1e-6, (z - self.z) / np.minimum(ray[:, 2], -1e-6), np.nan)
        return self.pos[:2] + far[:, None] * ray[:, :2]

    def jacobian(self, pts, eps=0.05):
        """(N, 2, 3): pixels moved per mm along X, Y and Z at each point."""
        pts = np.asarray(pts, float).reshape(-1, 3)
        return np.stack([(self.project(pts + e) - self.project(pts - e)) / (2 * eps)
                         for e in np.eye(3) * eps], axis=2)
