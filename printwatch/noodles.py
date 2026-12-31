"""Filament where none should be: noodles, strands, blobs, debris, a part lying down.

Every still is flattened onto the plate, so a spot on the plate stays put while the bed
drops, and what the empty plate looks like can be learned spot by spot. A spot is out of
place when it turns from plate to filament color, away from where the G-code has put
anything, and stays so.

The toolhead isn't looked for. It never reaches below the nozzle's plane, and the camera
sits only about 21 mm above that plane, so it can hide a spot on the plate only if the line
of sight to that spot passes over the layer being printed. Those spots are left out, and
the taller the print, the fewer they are.
"""
from collections import deque

import cv2
import numpy as np

GRID = 0.5  # mm per cell
KEEP = 9  # stills the median is taken over
LEARN = 9  # stills before a spot is judged
HEAD = (-32.0, -32.0, 36.0, 45.0)  # mm the toolhead reaches from the nozzle: X and Y, least and most
TURNED = 0.35  # share of the way from plate to filament
AREA, LONG = 8.0, 8.0  # mm2, and mm across: smaller patches are ignored


class Noodles:
    def __init__(self, cam, size=256.0):
        self.cam = cam
        n = int(size / GRID)
        g = (np.arange(n) + 0.5) * GRID
        self.xy = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
        self.n, self.last = n, deque(maxlen=KEEP)
        self.plate = np.zeros((n, n), np.float32)
        self.views = np.zeros((n, n), np.int32)
        self._blind = None, None

    def flatten(self, img, h, flags=cv2.INTER_AREA, fill=float("nan")):
        uv = self.cam.project(np.c_[self.xy, np.full(len(self.xy), -h)])
        uv = np.nan_to_num(uv, nan=-1e4).astype(np.float32).reshape(self.n, self.n, 2)
        return cv2.remap(img, uv, None, cv2.INTER_LINEAR if flags is None else flags,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=fill)

    def hidden(self, h, box):
        """Cells that the toolhead may hide while the nozzle works in box (x0, y0, x1, y1)."""
        low, high = np.array(box[:2]) + HEAD[:2], np.array(box[2:]) + HEAD[2:]
        eye, out = self.cam.pos[:2], np.zeros(len(self.xy), bool)
        for t in np.linspace(0, self.cam.z / (self.cam.z + h), 20):
            p = eye + t * (self.xy - eye)
            out |= ((p > low) & (p < high)).all(1)
        return out.reshape(self.n, self.n)

    def add(self, score, expected, h, box):
        """Take in a still. score: about 1 at filament and 0 at plate (filament_score);
        expected: pixels where parts should be; box: where the nozzle is working. Returns
        the cells out of place."""
        soft = cv2.GaussianBlur(score, (0, 0), 1.2)
        flat = self.flatten(soft, h, None)
        near = cv2.dilate(expected.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(np.float32)
        flat[self.flatten(near, h, None, 1.0) > 0.01] = np.nan
        if self._blind[0] != (h, box):
            self._blind = (h, box), self.hidden(h, box)
        flat[self._blind[1]] = np.nan
        self.last.append(flat)
        stack = np.stack(self.last)
        enough = np.isfinite(stack).sum(0) >= max(3, KEEP // 2)
        now = np.where(enough, np.nanmedian(np.where(enough, stack, 0), 0), np.nan)
        ok = np.isfinite(now)
        turned = ok & (self.views >= LEARN) & (now - self.plate > TURNED) & (now > TURNED)
        out = self.patches(turned)
        # Learn slowly, and never from what is out of place, or it would become normal.
        learn = ok & ~(cv2.dilate(turned.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        rate = np.where(self.views < LEARN, 1 / (self.views + 1), 0.03)
        self.plate[learn] += (rate * (now - self.plate))[learn].astype(np.float32)
        self.views[learn] += 1
        return out

    def patches(self, cells):
        joined = cv2.morphologyEx(cells.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
        big = np.zeros(n, bool)
        big[1:] = ((stats[1:, cv2.CC_STAT_AREA] * GRID ** 2 >= AREA)
                   & (stats[1:, 2:4].max(1) * GRID >= LONG))
        return big[lab] & (joined > 0)
