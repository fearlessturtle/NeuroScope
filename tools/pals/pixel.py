"""Pixel the cat: every part as fine triangles with colours."""

from __future__ import annotations

import numpy as np
from nova import BLUE, COAT, DARK, ICE, NAVY, STEEL, mix, paint
from shapes import (
    ball, both, box, chain, curve, drum, join, limb, lock, mesh, noise, patch, placed,
    ring, smin, smooth, without,
)

FUR = (0.24, 0.35, 0.58, 0.85, 0, 0)
WHITE = (0.72, 0.78, 0.88, 0.85, 0, 0)
STRIPE = (0.085, 0.14, 0.30, 0.85, 0, 0)
PATCH = (0.020, 0.040, 0.120, 0.80, 0, 0)
PINK = (0.95, 0.27, 0.32, 0.45, 0, 0)

HEAD = (0, 1.24, 0.36)
TAIL = curve([(0, 0.62, -0.58), (0, 0.72, -0.86), (0, 1.00, -1.04),
              (0, 1.32, -1.02), (0, 1.56, -0.86)], 25)


def ear(p):
    """The right ear: a thick, hollow triangle."""
    q = placed_ear(p)
    x, y, z = q[:, 0], q[:, 1], q[:, 2]
    wide = np.interp(y, [-0.15, 0, 0.16, 0.30, 0.40], [0.26, 0.235, 0.165,
                                                       0.085, 0.0])
    outer = np.hypot(x, z * 2.2) - wide
    outer = np.maximum(outer * 0.62, y - 0.375)
    hollow = np.hypot(x / 0.68, (z - 0.115) * 1.15) - wide * 0.96
    return -smin(-outer, np.maximum(hollow * 0.6, -0.03 - y), 0.02)


def placed_ear(p):
    from shapes import turn
    r = turn((0, 0, 1), -0.42) @ turn((0, 1, 0), 0.25)
    return (p - np.array([0.405, 1.70, 0.33], np.float32)) @ r


def body(p):
    d = join(ball((0, 0.60, -0.16), (0.345, 0.335, 0.50)),
             ball((0, 0.68, 0.17), (0.305, 0.33, 0.29)),
             limb((0, 0.80, 0.18), (0, 1.02, 0.28), 0.24, 0.24), k=0.16)(p)
    front = both(join(limb((0.175, 0.52, 0.24), (0.180, 0.15, 0.27), 0.125,
                           0.100),
                      ball((0.180, 0.095, 0.315), (0.122, 0.095, 0.145)),
                      k=0.06))
    hind = both(join(ball((0.225, 0.50, -0.42), (0.165, 0.235, 0.215)),
                     limb((0.235, 0.36, -0.42), (0.230, 0.16, -0.46), 0.12,
                          0.090),
                     ball((0.230, 0.095, -0.385), (0.120, 0.095, 0.165)),
                     k=0.09))
    d = smin(smin(d, front(p), 0.10), hind(p), 0.10)
    q = np.abs(p[:, 0])
    for x, z in ((0.180, 0.315), (0.230, -0.385)):
        near = smooth(0.06, 0.12, p[:, 2] - z) * smooth(0.17, 0.10, p[:, 1])
        for side in (-0.040, 0.040):
            d = d + 0.016 * near * np.exp(-((q - x - side) / 0.011) ** 2)
    return np.maximum(d, 0.012 - p[:, 1])


def tail(p):
    t = np.linspace(0, 1, len(TAIL))
    fat = 0.085 + 0.045 * np.sin(np.pi * np.clip(t * 0.95 + 0.05, 0, 1)) ** 1.3
    return chain([tuple(q) for q in TAIL], list(fat))(p)


def head(p):
    d = join(ball(HEAD, (0.665, 0.545, 0.53)),
             both(ball((0.40, 1.08, 0.50), (0.245, 0.215, 0.235))), k=0.16)(p)
    sockets = both(ball((0.285, 1.27, 0.955), (0.185, 0.195, 0.10)))
    d = -smin(-d, sockets(p), 0.08)
    muzzle = join(both(ball((0.082, 1.060, 0.845), (0.118, 0.092, 0.085))),
                  ball((0, 1.150, 0.830), (0.075, 0.085, 0.075)),
                  ball((0, 0.985, 0.815), (0.085, 0.060, 0.070)), k=0.035)
    return smin(d, muzzle(p), 0.06)


def fur_part():
    def shape(p):
        q = np.column_stack([np.abs(p[:, 0]), p[:, 1:]])
        d = smin(smin(body(p), tail(p), 0.08), head(p), 0.03)
        return smin(d, ear(q), 0.05)
    p, f = mesh(shape, (-0.9, 0, -1.25), (0.9, 2.2, 1.05), 0.0125)
    x, y, z = p.T
    q = np.column_stack([np.abs(x), y, z])
    c = paint(p, FUR)
    uneven = 0.02 * noise(p, 14, 1)
    on_tail, on_head = tail(p) < 0.03, head(p) < 0.02
    along = np.argmin(((p[:, None] - TAIL[None]) ** 2).sum(-1), axis=1) / 24
    trunk = ~on_tail & ~on_head
    bands = smooth(0.35, 0.8, np.sin(z * 21 + 5 * np.abs(x) + 25 * uneven))
    c = mix(c, STRIPE, 0.75 * bands * smooth(0.56, 0.72, y + uneven) * trunk)
    legs = smooth(0.45, 0.85, np.sin(y * 36 + 9 * uneven))
    legs = legs * smooth(0.50, 0.40, y + uneven)
    c = mix(c, STRIPE, 0.6 * legs * smooth(0.2, 0.3, y) * trunk
            * smooth(0.18, 0.24, np.abs(x)))
    rings = smooth(0.2, 0.7, np.sin(along * 34)) * (along < 0.68)
    c = mix(c, STRIPE, 0.75 * rings * on_tail * (along > 0.08))
    brow = smooth(0.4, 0.8, np.cos(x * 34)) * smooth(1.52, 1.60, y - 0.25
                                                     * np.abs(x))
    c = mix(c, STRIPE, 0.75 * brow * on_head * (np.abs(x) < 0.27))
    for low in (1.12, 1.23):
        c = mix(c, STRIPE, 0.7 * on_head * smooth(0.50, 0.58, np.abs(x))
                * np.exp(-((y - low - 0.1 * (0.6 - z)) / 0.024) ** 2))
    white = np.maximum(smooth(0.44, 0.33, y + uneven) * (np.abs(x) < 0.17),
                       smooth(0.20, 0.27, z + uneven + 0.35 * (0.8 - y)
                              - 0.9 * np.abs(x)) * (y > 0.4))
    white = np.maximum(white, smooth(0.23, 0.18, y + uneven)) * trunk
    snout = 1 - np.sqrt((x / 0.42) ** 2 + ((y - 0.99) / 0.20) ** 2)
    white = np.maximum(white, smooth(-0.1, 0.1, snout + 2 * uneven)
                       * on_head * (z > 0.45))
    blaze = smooth(0.055, 0.03, np.abs(x) + 0.10 * (y - 1.15) + uneven / 2)
    white = np.maximum(white, blaze * on_head * (z > 0.6) * (y > 1.1)
                       * (y < 1.46))
    c = mix(c, WHITE, white)
    spot = 1 - np.sqrt(((x - 0.36) / 0.40) ** 2 + ((y - 1.68) / 0.36) ** 2)
    c = mix(c, PATCH, smooth(-0.04, 0.05, spot + uneven) * (~trunk)
            * ~on_tail * smooth(0.028, 0.045, x + uneven / 2))
    c = mix(c, PATCH, smooth(0.70, 0.74, along + uneven) * on_tail)
    e = placed_ear(q)
    inner = (np.hypot(e[:, 0] / 0.68, (e[:, 2] - 0.115) * 1.15)
             - np.interp(e[:, 1], [-0.15, 0, 0.16, 0.3, 0.4],
                         [0.26, 0.235, 0.165, 0.085, 0]) * 0.96) < 0.012
    inner = inner & (e[:, 1] > 0.0) & (e[:, 2] > -0.05) & (y > 1.68)
    c = mix(c, (0.95, 0.34, 0.40, 0.7, 0, 0), 0.85 * inner)
    blush = np.exp(-(((np.abs(x) - 0.43) / 0.10) ** 2
                     + ((y - 1.075) / 0.06) ** 2)) * (z > 0.5)
    c = mix(c, (1.0, 0.26, 0.30, 0.85, 0, 0), 0.45 * blush)
    # How long the fur is; none on the eyes, the nose and inside the ears.
    long = np.where(on_head, 0.75, 1.0) * np.where(on_tail, 1.35, 1)
    long = np.where((e[:, 1] > 0.02) & (y > 1.72), 0.45, long)
    long = long * np.where(inner, 0.15, 1)
    eye = np.sqrt(((np.abs(x) - 0.285) / 0.215) ** 2 + ((y - 1.27) / 0.225)
                  ** 2) + 9 * (z < 0.6)
    long = long * smooth(0.70, 1.02, eye)
    nose = np.sqrt((x / 0.20) ** 2 + ((y - 1.07) / 0.14) ** 2) + 9 * (z < 0.7)
    long = long * (0.12 + 0.88 * smooth(0.6, 1.35, nose))
    long = long * (0.45 + 0.55 * smooth(0.05, 0.30, y))
    return p, f, c, long


def soft_parts():
    """Nose, whiskers, pads under the paws and long hairs in the ears."""
    parts = []

    def add(shape, low, high, color, step=0.006):
        p, f = mesh(shape, low, high, step)
        parts.append((p, f, paint(p, color)))
    nose = join(ball((0, 1.128, 0.912), (0.046, 0.024, 0.026)),
                ball((0, 1.108, 0.918), (0.022, 0.026, 0.022)), k=0.03)
    add(nose, (-0.08, 1.05, 0.85), (0.08, 1.18, 0.97),
        (0.95, 0.27, 0.33, 0.28, 0, 0), 0.004)
    pads = [both(ball((x, 0.016, z), (0.055, 0.018, 0.045)))
            for x, z in ((0.180, 0.285), (0.230, -0.42))]
    pads += [both(ball((x + s, 0.018, z), (0.019, 0.017, 0.024)))
             for x, z in ((0.180, 0.385), (0.230, -0.305))
             for s in (-0.062, 0, 0.062)]
    add(join(*pads, k=0.004), (-0.38, -0.01, -0.5), (0.38, 0.06, 0.45), PINK)

    def tuft(points, wide, thick, seed, color, tip=None):
        p, f, t, fine = lock(points, wide, thick, (0, 1.2, 0.2), seed,
                             along=16, around=10, ridges=3)
        c = mix(paint(p, color), WHITE, 0.25 + 0.25 * fine)
        parts.append((p, f, mix(c, tip or color, smooth(0.6, 1, t))))
    for s in (-1, 1):
        for n in range(3):
            x = 0.30 + 0.07 * n
            tuft([(s * x, 1.70 + 0.01 * n, 0.44),
                  (s * (x + 0.02), 1.79, 0.45),
                  (s * (x + 0.05), 1.88 - 0.03 * n, 0.40)], 0.018, 0.010,
                 20 + n + s, WHITE)
        for n, (y, rise) in enumerate(((1.085, 0.075), (1.055, 0.01),
                                       (1.025, -0.055))):
            line = curve([(s * 0.13, y, 0.915), (s * 0.36, y + 0.6 * rise,
                                                 0.93),
                          (s * 0.70, y + 0.6 * rise - 0.03, 0.80)], 9)
            thin = np.linspace(0.0050, 0.0022, 9)
            p, f = whisker(line, thin)
            parts.append((p, f, paint(p, (0.95, 0.97, 1.0, 0.4, 0, 0.35))))
    return parts


def whisker(line, thin):
    a = np.linspace(0, 2 * np.pi, 5, endpoint=False)
    points = np.concatenate([q + r * np.column_stack(
        [0 * a, np.cos(a), np.sin(a)]) for q, r in zip(line, thin)])
    faces = []
    for n in range(len(line) - 1):
        for m in range(5):
            i, j = n * 5 + m, n * 5 + (m + 1) % 5
            faces += [(i, j, i + 5), (j, j + 5, i + 5)]
    return points.astype(np.float32), np.array(faces)


def gear_parts():
    """Headphones, collar with a bell, and the little flying pack."""
    parts = []

    def add(shape, low, high, color, step=0.0085):
        p, f = mesh(shape, low, high, step)
        parts.append((p, f, color(p) if callable(color) else paint(p, color)))

    def side(shape):
        return both(placed(placed(shape, (0, 0, 0), (0, 0, 1), -np.pi / 2),
                           (0.700, 1.30, 0.30), (0, 0, 1), 0.06))
    low, high = (-0.95, 1.05, 0.0), (0.95, 1.6, 0.6)
    add(side(placed(ring(0.130, 0.050), (0, -0.015, 0))), low, high, DARK)

    def cup(p):
        d = drum(0.170, 0.052, 0.036)(p)
        r = np.hypot(p[:, 0], p[:, 2])
        return np.maximum(d, -np.maximum(r - 0.090, 0.035 - p[:, 1]))

    def cup_color(p):
        r = np.hypot(p[:, 1] - 1.30, p[:, 2] - 0.30)
        return mix(paint(p, COAT), NAVY, (r < 0.122) * (np.abs(p[:, 0])
                                                        > 0.76))
    add(side(placed(cup, (0, 0.055, 0))), low, high, cup_color)
    add(side(placed(ring(0.098, 0.014), (0, 0.100, 0))), low, high, BLUE,
        0.007)
    add(side(placed(drum(0.052, 0.018, 0.01), (0, 0.095, 0))), low, high,
        STEEL, 0.007)
    a = np.linspace(-1.46, 1.46, 25)
    arc = [(0.765 * np.sin(t), 1.30 + 0.585 * np.cos(t), 0.30) for t in a]
    add(chain(arc, [0.032] * 25), (-0.9, 1.3, 0.2), (0.9, 2.0, 0.4), COAT)
    pad = [(0.60 * np.sin(t), 1.33 + 0.53 * np.cos(t), 0.30)
           for t in np.linspace(-0.5, 0.5, 11)]
    add(chain(pad, [0.045] * 11), (-0.6, 1.6, 0.2), (0.6, 2.0, 0.4), NAVY)

    collar = placed(lambda p: np.maximum(np.abs(np.hypot(
        p[:, 0] / 1.04, p[:, 2]) - 0.292) - 0.022, np.abs(p[:, 1]) - 0.042),
        (0, 0.885, 0.235), (1, 0, 0), 0.38)

    def collared(p):
        d = np.abs((p[:, 1] - 0.885) * 0.93 + (p[:, 2] - 0.235) * 0.37)
        return mix(paint(p, NAVY), BLUE, (d < 0.009) * 1.0)
    add(collar, (-0.4, 0.65, -0.15), (0.4, 1.1, 0.62), collared)

    def bell(p):
        q = p - np.array([0, 0.700, 0.560], np.float32)
        d = np.abs(np.sqrt((q ** 2).sum(1)) - 0.074) - 0.011
        slot = np.maximum(np.abs(q[:, 0]) - 0.010, q[:, 1] + 0.012)
        d = np.maximum(d, -slot)
        for s in (-0.036, 0.036):
            d = np.maximum(d, -(np.hypot(q[:, 0] - s, q[:, 1] + 0.012)
                                - 0.018) * np.where(q[:, 2] > 0, 1, -1))
        band = np.maximum(np.abs(np.hypot(q[:, 0], q[:, 2]) - 0.080) - 0.010,
                          np.abs(q[:, 1] - 0.012) - 0.012)
        return smin(d, band, 0.006)
    add(bell, (-0.12, 0.58, 0.44), (0.12, 0.82, 0.68),
        (0.42, 0.62, 0.95, 0.22, 0.9, 0.0), 0.005)
    add(ball((0, 0.695, 0.560), 0.045), (-0.06, 0.63, 0.50),
        (0.06, 0.76, 0.62), BLUE, 0.006)
    add(placed(ring(0.022, 0.008), (0, 0.785, 0.548), (0, 0, 1), np.pi / 2),
        (-0.04, 0.74, 0.5), (0.04, 0.83, 0.6), STEEL, 0.004)

    def pack(p):
        d = placed(box((0.145, 0.062, 0.165), 0.045), (0, 0.985, -0.16))(p)
        return d + 0.007 * np.exp(-((p[:, 2] + 0.07) / 0.008) ** 2)

    def packed(p):
        c = mix(paint(p, COAT), NAVY, smooth(-0.075, -0.068, p[:, 2]))
        r = np.hypot(p[:, 0], p[:, 2] + 0.18)
        return mix(c, DARK, (r < 0.070) * (p[:, 1] > 1.02) * 1.0)
    add(pack, (-0.2, 0.88, -0.4), (0.2, 1.09, 0.05), packed)
    add(placed(ring(0.052, 0.011), (0, 1.048, -0.18)), (-0.1, 1.0, -0.28),
        (0.1, 1.08, -0.1), BLUE, 0.005)
    add(placed(drum(0.028, 0.012, 0.008), (0, 1.048, -0.18)),
        (-0.05, 1.0, -0.25), (0.05, 1.08, -0.12), ICE, 0.005)
    add(both(limb((0.085, 0.985, -0.32), (0.085, 0.975, -0.385), 0.036,
                  0.047)), (-0.2, 0.85, -0.48), (0.2, 1.1, -0.25), STEEL)
    add(both(ball((0.085, 0.972, -0.415), (0.034, 0.034, 0.018))),
        (-0.2, 0.9, -0.46), (0.2, 1.05, -0.37), ICE)
    strap = placed(lambda p: np.maximum(np.abs(np.hypot(
        p[:, 0], p[:, 1] / 0.985) - 0.350) - 0.016,
        np.abs(p[:, 2]) - 0.032), (0, 0.61, -0.09))
    add(strap, (-0.45, 0.2, -0.2), (0.45, 1.05, 0.0), NAVY)
    for n in (19, 21):
        at, way = TAIL[n], TAIL[n + 1] - TAIL[n - 1]
        about = np.cross([0, 1, 0], way)
        angle = np.arctan2(np.linalg.norm(about), way[1])
        add(placed(ring(0.122 - 0.006 * (n - 19), 0.013), tuple(at),
                   about, angle), at - 0.2, at + 0.2, BLUE)
    return parts


PARTS = {
    "fur": (fur_part, 9000),
    "soft": (soft_parts, 2200),
    "gear": (gear_parts, 8500),
}

SHEETS = {
    "eyes": lambda: patch(head, -0.52, 0.52, 1.03, 1.51, 1.2),
    "mouth": lambda: patch(head, -0.17, 0.17, 0.93, 1.105, 1.2, 25, 17),
}
