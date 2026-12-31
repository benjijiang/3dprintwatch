#!/usr/bin/env python3
"""Can the P1S chamber camera see a corner curl? Standard library only.

Frame: X, Y as in the G-code; Z up, measured from the nozzle tip's plane. The bed drops
as the print grows, so the plate under a print h mm tall sits at Z = -h.

The numbers in P1S are one printer's fitted camera, published with the MIT-licensed
kdmukAI-bot/3d-print-monitor (cameras/p1s.json). Another P1S will differ a little.
"""
import math

P1S = dict(pos=(-30.8247, 33.8691, 20.9426), yaw=59.7441, pitch=10.3774, roll=-0.2544,
           f=843.8928, u0=666.0289, v0=337.7536, k=(-0.1302, 0.1472, -0.17762, 0.06712))
W, H = 1280, 720


def dot(a, b):
    return sum(p * q for p, q in zip(a, b))


def axes(c):
    """Unit vectors to the camera's right, down and forward."""
    yaw, pitch, roll = (math.radians(c[n]) for n in ("yaw", "pitch", "roll"))
    fwd = (math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), -math.sin(pitch))
    right = (math.cos(yaw), -math.sin(yaw), 0.0)
    down = (fwd[1] * right[2] - fwd[2] * right[1], fwd[2] * right[0] - fwd[0] * right[2],
            fwd[0] * right[1] - fwd[1] * right[0])
    cr, sr = math.cos(roll), math.sin(roll)
    return (tuple(cr * r + sr * d for r, d in zip(right, down)),
            tuple(cr * d - sr * r for r, d in zip(right, down)), fwd)


def project(p, c=P1S):
    """Pixel (u, v) of a point through the Kannala-Brandt fisheye lens, or None if it is
    behind the camera."""
    right, down, fwd = axes(c)
    d = [a - b for a, b in zip(p, c["pos"])]
    x, y, z = dot(d, right), dot(d, down), dot(d, fwd)
    if z <= 1:
        return None
    rho = math.hypot(x, y)
    t = math.atan2(rho, z)
    r = c["f"] * t * (1 + sum(k * t ** (2 * i + 2) for i, k in enumerate(c["k"])))
    s = r / rho if rho else 0.0
    return c["u0"] + x * s, c["v0"] + y * s


def in_frame(q):
    return q is not None and 0 <= q[0] < W and 0 <= q[1] < H


def px_per_mm(x, y, h):
    """Pixels that a corner at (x, y) moves for each mm it lifts off the plate, under a
    print h mm tall; None if it is out of the frame."""
    a, b = project((x, y, -h)), project((x, y, 1.0 - h))
    return math.dist(a, b) if in_frame(a) and in_frame(b) else None


def check():
    """The project's docs say the nozzle's plane never shows above row 235 anywhere over
    the printable area, and 20 mm above it never above row 188."""
    top = {}
    for z in (0, 20):
        rows = [q[1] for x in range(0, 257, 4) for y in range(0, 257, 4)
                if in_frame(q := project((x, y, z)))]
        top[z] = min(rows)
    return top


if __name__ == "__main__":
    print("check against the published rows (235 and 188):",
          {z: round(v, 1) for z, v in check().items()})
    xs = (20, 60, 100, 128, 160, 200, 240)
    print("\nPixels of motion per 1 mm of corner lift ('-' = out of frame)")
    for h in (2, 10, 40, 80):
        print(f"\nprint {h} mm tall\n  Y\\X " + "".join(f"{x:6d}" for x in xs))
        for y in (240, 200, 160, 128, 90, 50, 15):
            row = (px_per_mm(x, y, h) for x in xs)
            print(f"  {y:4d}" + "".join(f"{v:6.1f}" if v else "     -" for v in row))
