"""Nova: every part as fine triangles with colours. ``build.py`` uses it."""

from __future__ import annotations

import numpy as np
from shapes import (
    ball, both, box, chain, drum, join, limb, lock, mesh, noise, patch, placed, ring,
    smin, smooth, without,
)

# red, green, blue, roughness, metal, glow
SKIN = (0.93, 0.60, 0.47, 0.55, 0, 0)
COAT = (0.50, 0.58, 0.74, 0.62, 0, 0)
NAVY = (0.025, 0.050, 0.140, 0.60, 0, 0)
DARK = (0.016, 0.022, 0.042, 0.70, 0, 0)
STEEL = (0.36, 0.44, 0.58, 0.28, 0.9, 0)
BLUE = (0.16, 0.52, 1.0, 0.4, 0, 1)
ICE = (0.72, 0.90, 1.0, 0.3, 0, 0.8)
HAIR = (0.012, 0.028, 0.115, 0.42, 0, 0)
TIPS = (0.06, 0.32, 0.85, 0.42, 0, 0.0)
CROWN = np.array([0, 2.27, -0.02])


def paint(points, base):
    return np.tile(np.array(base, np.float32), (len(points), 1))


def mix(color, other, share):
    share = np.clip(share, 0, 1)[:, None]
    return color * (1 - share) + np.array(other, np.float32) * share


def head():
    skull = join(
        ball((0, 2.29, -0.02), (0.63, 0.60, 0.60)),
        ball((0, 2.02, 0.12), (0.43, 0.33, 0.42)), k=0.22)
    skull = join(skull, ball((0, 1.80, 0.33), 0.085),
                 both(ball((0.30, 2.00, 0.30), (0.19, 0.17, 0.19))), k=0.14)
    eyes = both(ball((0.262, 2.13, 0.665), (0.18, 0.21, 0.085)))
    skull = without(skull, eyes, 0.09)
    skull = join(skull, ball((0, 2.005, 0.598), (0.026, 0.024, 0.030)), k=0.05)
    ear = without(ball((0.62, 2.12, -0.02), (0.06, 0.13, 0.10)),
                  ball((0.675, 2.12, 0.02), (0.03, 0.08, 0.06)))
    return join(skull, both(ear), limb((0, 1.45, -0.03), (0, 1.86, -0.03),
                                       0.135, 0.12), k=0.05)


def head_part():
    p, f = mesh(head(), (-0.8, 1.42, -0.75), (0.8, 3.0, 0.85), 0.012)
    c = paint(p, SKIN)
    blush = np.exp(-(((np.abs(p[:, 0]) - 0.37) / 0.12) ** 2
                     + ((p[:, 1] - 1.965) / 0.07) ** 2)) * (p[:, 2] > 0.2)
    c = mix(c, (1.0, 0.24, 0.24, 0.55, 0, 0), 0.55 * blush)
    nose = np.exp(-((p - [0, 2.005, 0.63]) ** 2).sum(1) / 0.002)
    c = mix(c, (1.0, 0.38, 0.30, 0.45, 0, 0), 0.5 * nose)
    c = mix(c, (0.80, 0.36, 0.28, 0.6, 0, 0),
            0.5 * smooth(1.80, 1.66, p[:, 1]))
    return p, f, c


def hair_parts():
    rng = np.random.default_rng(4)
    parts = []

    def cap(p):
        d = join(ball((0, 2.31, -0.04), (0.70, 0.675, 0.675)),
                 ball((0, 2.04, -0.13), (0.57, 0.42, 0.52)), k=0.2)(p)
        q = p - CROWN - [0, 0.5, -0.12]
        a = np.arctan2(q[:, 0], q[:, 2])
        groove = np.abs(np.sin(a * 17 + 1.2 * np.sin(q[:, 1] * 5)))
        groove += 0.6 * np.abs(np.sin(a * 41 + 2 * q[:, 1]))
        return d - 0.012 * groove

    def face(p):
        d = ball((0, 2.03, 0.72), (0.60, 0.56, 0.70))(p)
        return np.minimum(d, p[:, 1] - 1.72)
    p, f = mesh(without(cap, face, 0.03), (-0.85, 1.65, -0.9),
                (0.85, 3.1, 0.85), 0.012)
    a = np.arctan2(p[:, 0], p[:, 2] + 0.12)
    c = mix(paint(p, HAIR), (0.035, 0.085, 0.29, 0.38, 0, 0),
            0.5 + 0.5 * np.sin(a * 41 + 2 * p[:, 1]))
    parts.append((p, f, c))

    def add(points, wide, thick, seed, ice=0.0, **more):
        p, f, t, fine = lock(points, wide, thick, CROWN, seed, **more)
        c = mix(paint(p, HAIR), (0.035, 0.085, 0.29, 0.36, 0, 0),
                0.45 + 0.4 * fine)
        c = mix(c, TIPS, smooth(1 - ice, 1.0, t) if ice else 0 * t)
        parts.append((p, f, c))

    top = (0.02, 2.985, 0.12)
    for n, (x, low, z, w) in enumerate([
        (-0.52, 2.02, 0.50, 0.135), (-0.37, 2.23, 0.63, 0.135),
        (-0.20, 2.30, 0.695, 0.125), (-0.04, 2.22, 0.735, 0.115),
        (0.12, 2.33, 0.715, 0.12), (0.28, 2.27, 0.67, 0.135),
        (0.44, 2.16, 0.585, 0.135), (0.55, 1.98, 0.47, 0.12),
    ]):
        add([(top[0] + 0.25 * x, top[1], top[2]),
             (0.62 * x, 2.90, 0.45), (0.96 * x, 2.62, z - 0.02),
             (x + 0.05 * np.sin(5 * n), low, z)], w, 0.045, n, 0.12)
    for n in range(7):
        x = -0.45 + 0.15 * n
        add([(0.4 * x, 2.98, 0.2), (0.8 * x, 2.84, 0.52),
             (x, 2.56, 0.70 - 0.45 * x * x),
             (x + rng.uniform(-0.06, 0.06), rng.uniform(2.2, 2.36),
              0.755 - 0.6 * x * x)], 0.035, 0.02, 20 + n, along=30, around=14)
    for s in (-1, 1):
        add([(s * 0.40, 2.80, 0.30), (s * 0.63, 2.52, 0.38),
             (s * 0.645, 2.05, 0.36), (s * 0.57, 1.62, 0.36),
             (s * 0.60, 1.40, 0.42)], 0.105, 0.055, 30 + s, 0.3)
        add([(s * 0.44, 2.80, 0.12), (s * 0.70, 2.45, 0.24),
             (s * 0.70, 2.0, 0.22), (s * 0.63, 1.60, 0.24)],
            0.12, 0.06, 34 + s, 0.2)
    for n in range(13):
        a = np.pi / 2 + 0.16 + n * (np.pi - 0.32) / 12
        x, z = np.sin(a), np.cos(a)
        low = 1.60 + 0.09 * (n % 2) + 0.04 * np.sin(3.1 * n)
        out = 0.62 + 0.05 * (n % 2)
        add([(0.34 * x, 2.88, 0.34 * z - 0.05),
             (0.715 * x, 2.50, 0.70 * z - 0.03),
             (0.725 * x, 2.02, 0.71 * z - 0.05),
             (out * x, 1.76, out * z - 0.06),
             ((out + 0.09) * x, low, (out + 0.09) * z - 0.06)],
            0.145, 0.06, 40 + n, 0.16)
    add([(0.03, 2.95, 0.02), (0.02, 3.14, 0.0), (0.12, 3.24, 0.04),
         (0.25, 3.20, 0.10)], 0.035, 0.022, 60, along=30, around=14)
    add([(-0.02, 2.95, 0.0), (-0.08, 3.09, 0.02), (-0.18, 3.12, 0.06)],
        0.028, 0.018, 61, along=30, around=14)
    return parts


def tail_parts():
    """The ponytail, which swings on its own bones."""
    parts, rng = [], np.random.default_rng(8)
    for n in range(12):
        a, r = n * 2.4, 0.055 + 0.075 * (n % 3) / 2
        x, y = r * np.cos(a), r * np.sin(a)
        end = 1.12 + 0.16 * rng.random()
        path = [(0.4 * x, 2.62 + 0.4 * y, -0.62),
                (1.0 * x, 2.66 + 0.8 * y, -0.84),
                (1.7 * x, 2.34 + 0.4 * y, -1.10 - 0.5 * y),
                (1.8 * x, 1.82, -1.13 - 0.7 * y),
                (1.3 * x + 0.03 * np.sin(n), end, -0.98 - 0.5 * y)]
        p, f, t, fine = lock(path, 0.105, 0.06, (0, 2.2, -0.6), 80 + n)
        c = mix(paint(p, HAIR), (0.035, 0.085, 0.29, 0.36, 0, 0),
                0.45 + 0.4 * fine)
        parts.append((p, f, mix(c, TIPS, smooth(0.55, 1.0, t))))
    return parts


def coat_radius(y):
    """Half width of the coat at each height."""
    return np.interp(y, [0.66, 0.80, 0.98, 1.10, 1.22, 1.38, 1.50, 1.58, 1.66],
                     [0.555, 0.49, 0.385, 0.325, 0.325, 0.345, 0.315, 0.24, 0.17])


def coat_part():
    def shape(p):
        a = np.arctan2(p[:, 0], p[:, 2])
        y = p[:, 1]
        r = coat_radius(y)
        skirt = smooth(1.08, 0.70, y)
        r = r + skirt * (0.030 * np.cos(9 * a + 0.8 * np.sin(3 * a))
                         + 0.014 * np.cos(17 * a + 1.0))
        folds = noise(p * np.array([1, 2.4, 1], np.float32), 13, 3)
        r = r + 0.0065 * folds * (1 - 0.4 * skirt)
        r = r + 0.007 * np.sin(y * 95 + 3 * np.sin(2 * a)) * np.exp(
            -((y - 1.17) / 0.05) ** 2)
        d = (np.hypot(p[:, 0] / 1.05, p[:, 2] / 0.88) - r) * 0.86
        d = np.abs(d + 0.012) - 0.017
        d = np.maximum(d, 0.665 + 0.02 * np.cos(a) - y)
        d = np.maximum(d, y - 1.60)
        gap = 0.012 + 0.62 * np.maximum(1.04 - y, 0)
        cut = np.where(p[:, 2] > 0, gap - np.abs(p[:, 0]), -1)
        d = np.maximum(d, cut * 0.9)
        for line in (np.abs(y - 1.405),
                     np.abs(np.abs(a) - 1.30) * r):
            d = d + 0.007 * np.exp(-(line / 0.007) ** 2)
        return d
    p, f = mesh(shape, (-0.7, 0.62, -0.6), (0.7, 1.64, 0.6), 0.0085)
    a, y = np.arctan2(p[:, 0], p[:, 2]), p[:, 1]
    weave = 0.5 + 0.5 * np.sin(p[:, 1] * 420) * np.sin(a * 190)
    c = mix(paint(p, COAT), (0.40, 0.48, 0.65, 0.66, 0, 0), 0.35 * weave)
    c = mix(c, NAVY, smooth(1.402, 1.408, y))
    c = mix(c, NAVY, (np.abs(a) > 1.30) * (np.abs(a) < 1.62) * 1.0)
    c = mix(c, NAVY, smooth(0.765, 0.760, y))
    c = mix(c, BLUE, (np.abs(y - 0.782) < 0.010) * 1.0)
    c = mix(c, BLUE, (np.abs(y - 1.392) < 0.0065) * 1.0)
    inside = np.hypot(p[:, 0] / 1.05, p[:, 2] / 0.88) < coat_radius(y) - 0.030
    c = mix(c, DARK, 1.0 * inside * (y < 1.05))
    return p, f, c


def trim_part():
    """Belt, collar, hood, zip, pockets, badge and the pack on the back."""
    parts = []

    def add(shape, low, high, color, step=0.009):
        p, f = mesh(shape, low, high, step)
        parts.append((p, f, color(p) if callable(color) else paint(p, color)))

    belt = placed(lambda p: np.maximum(np.abs(
        (np.hypot(p[:, 0] / 1.05, p[:, 2] / 0.88) - 0.349) * 0.9) - 0.018,
        np.abs(p[:, 1]) - 0.038), (0, 1.10, 0))
    add(belt, (-0.45, 1.03, -0.4), (0.45, 1.17, 0.4), DARK)
    buckle = without(placed(box((0.062, 0.05, 0.02), 0.014), (0, 1.10, 0.325)),
                     placed(box((0.034, 0.024, 0.05), 0.008), (0, 1.10, 0.33)))
    add(buckle, (-0.09, 1.02, 0.27), (0.09, 1.18, 0.38), STEEL, 0.006)
    add(placed(box((0.03, 0.02, 0.012), 0.008), (0, 1.10, 0.322)),
        (-0.05, 1.06, 0.28), (0.05, 1.14, 0.35), BLUE, 0.006)

    def pouch(p):
        d = box((0.075, 0.085, 0.045), 0.026)(p)
        return d + 0.006 * np.exp(-((p[:, 1] - 0.025) / 0.008) ** 2)
    for s in (-1, 1):
        at, angle = (s * 0.285, 1.045, 0.205), s * 0.95
        add(placed(pouch, at, (0, 1, 0), angle),
            (min(0, s * 0.45), 0.92, 0.05), (max(0, s * 0.45), 1.17, 0.36),
            NAVY)
        add(placed(ball((0, 0.012, 0.047), 0.013), at, (0, 1, 0), angle),
            (min(0, s * 0.45), 0.98, 0.1), (max(0, s * 0.45), 1.1, 0.36),
            STEEL, 0.005)

    def collar(p):
        a = np.arctan2(p[:, 0], p[:, 2])
        r = 0.175 + 0.30 * (p[:, 1] - 1.56) + 0.006 * np.cos(5 * a)
        d = np.abs(np.hypot(p[:, 0], p[:, 2] + 0.01) - r) * 0.9 - 0.022
        d = smin(d, np.hypot(np.hypot(p[:, 0], p[:, 2] + 0.01) - 0.222,
                             p[:, 1] - 1.70) - 0.028, 0.02)
        d = np.maximum(np.maximum(d, 1.55 - p[:, 1]), p[:, 1] - 1.74)
        return np.maximum(d, np.where(
            p[:, 2] > 0, 0.018 + 0.35 * np.maximum(p[:, 1] - 1.58, 0)
            - np.abs(p[:, 0]), -1))

    def two(p):
        return mix(paint(p, NAVY), COAT, smooth(1.70, 1.705, p[:, 1]))
    add(collar, (-0.35, 1.52, -0.35), (0.35, 1.78, 0.35), two)

    def hood(p):
        d = ball((0, 1.52, -0.25), (0.30, 0.20, 0.17))(p)
        inner = ball((0, 1.63, -0.21), (0.21, 0.14, 0.12))(p)
        return -smin(-d, inner, 0.05) - 0.006 * noise(p, 16, 6)
    add(hood, (-0.4, 1.25, -0.5), (0.4, 1.80, 0.02),
        NAVY)
    ys = np.linspace(1.17, 1.56, 12)
    front = [(0, y, 0.88 * coat_radius(y) + 0.008) for y in ys]
    add(chain(front, [0.011] * 12), (-0.05, 1.12, 0.1), (0.05, 1.62, 0.4),
        BLUE, 0.006)
    add(placed(box((0.017, 0.032, 0.009), 0.006),
               (0, 1.50, 0.88 * float(coat_radius(1.5)) + 0.022)),
        (-0.04, 1.44, 0.2), (0.04, 1.56, 0.36), STEEL, 0.005)
    z = 0.88 * float(coat_radius(1.33)) - 0.018
    pocket = placed(box((0.066, 0.058, 0.02), 0.012), (-0.165, 1.315, z),
                    (0, 1, 0), -0.52)
    add(pocket, (-0.28, 1.22, 0.1), (-0.06, 1.41, 0.4), COAT, 0.006)
    add(limb((-0.185, 1.32, z), (-0.185, 1.415, z + 0.004), 0.010, 0.010),
        (-0.22, 1.28, 0.15), (-0.15, 1.45, 0.36), STEEL, 0.004)
    badge = placed(box((0.056, 0.040, 0.012), 0.010), (0.165, 1.325, z + 0.006),
                   (0, 1, 0), 0.52)

    def shown(p):
        line = (np.abs(p[:, 1] - 1.338) < 0.006) | (
            np.abs(p[:, 1] - 1.314) < 0.006) * (p[:, 0] < 0.17)
        return mix(paint(p, DARK), BLUE, line * 1.0)
    add(badge, (0.06, 1.25, 0.1), (0.28, 1.40, 0.4), shown, 0.0045)

    def pack(p):
        d = placed(box((0.150, 0.165, 0.075), 0.055), (0, 1.27, -0.375))(p)
        d = d + 0.008 * np.exp(-((p[:, 1] - 1.165) / 0.009) ** 2)
        return d

    def packed(p):
        c = mix(paint(p, STEEL), NAVY, smooth(1.170, 1.160, p[:, 1]))
        r = np.hypot(p[:, 0], p[:, 1] - 1.305)
        return mix(c, DARK, (r < 0.085) * (p[:, 2] < -0.40) * 1.0)
    add(pack, (-0.2, 1.05, -0.5), (0.2, 1.48, -0.25), packed)
    hub = placed(ring(0.062, 0.013), (0, 1.305, -0.452), (1, 0, 0), np.pi / 2)
    add(hub, (-0.1, 1.2, -0.5), (0.1, 1.41, -0.4), BLUE, 0.005)
    add(placed(drum(0.034, 0.014, 0.01), (0, 1.305, -0.452), (1, 0, 0),
               np.pi / 2), (-0.06, 1.25, -0.49), (0.06, 1.36, -0.42),
        ICE, 0.005)
    add(both(limb((0.115, 1.12, -0.42), (0.115, 1.055, -0.42), 0.040, 0.052)),
        (-0.2, 0.98, -0.5), (0.2, 1.2, -0.34), STEEL, 0.006)
    return parts


SHOULDER, ELBOW, WRIST = (0.265, 1.475, -0.01), (0.485, 1.215, -0.02), (
    0.675, 0.985, 0.03)


def sleeve_part():
    a, b, w = (np.array(x, np.float32) for x in (SHOULDER, ELBOW, WRIST))

    def shape(p):
        q = np.column_stack([np.abs(p[:, 0]), p[:, 1:]])
        d = join(limb(a, b, 0.112, 0.103), limb(b, w, 0.100, 0.138), k=0.06)(q)
        along = (q - a) @ ((w - a) / np.linalg.norm(w - a))
        gather = np.exp(-((along - 0.335) / 0.085) ** 2) + 0.7 * np.exp(
            -((along - 0.565) / 0.05) ** 2) + 0.35 * np.exp(
            -((along - 0.05) / 0.06) ** 2)
        d = d - 0.009 * gather * np.sin(along * 105 + 4 * q[:, 2] / 0.1)
        d = d - 0.004 * noise(q, 16, 9)
        end = along - 0.638
        d = np.maximum(d, end)
        inside = limb(b, w + (w - b) * 0.3, 0.080, 0.128)(q)
        return np.maximum(d, -np.where(along > 0.56, inside, 1))
    p, f = mesh(shape, (-0.88, 0.84, -0.22), (0.88, 1.64, 0.25), 0.0085)
    q = np.column_stack([np.abs(p[:, 0]), p[:, 1:]])
    along = (q - a) @ ((w - a) / np.linalg.norm(w - a))
    c = mix(paint(p, COAT), NAVY, smooth(0.560, 0.566, along))
    c = mix(c, BLUE, (np.abs(along - 0.550) < 0.009) * 1.0)
    c = mix(c, NAVY, smooth(0.10, 0.09, along))
    out = (q - a) @ np.array([0.72, 0.69, 0], np.float32)
    c = mix(c, NAVY, (np.abs(q[:, 2] + 0.0) < 0.022) * (out > 0.03)
            * (along < 0.54) * (along > 0.12))
    return p, f, c


def hand_part():
    w = np.array(WRIST, np.float32)
    way = np.array(WRIST, float) - ELBOW
    way /= np.linalg.norm(way)
    front = np.array([0, 0, 1.0])
    back = np.cross(way, front)

    def at(along, side, lift=0.0):
        return tuple(w + way * along + front * side + back * lift)
    palm = join(limb(at(-0.10, 0), at(0.02, 0), 0.055, 0.058),
                limb(at(0.075, -0.028), at(0.075, 0.034), 0.056, 0.054),
                k=0.05)
    fingers = [chain([at(0.105, s), at(0.105 + 0.55 * l, s * 1.12, -0.012),
                      at(0.105 + l, s * 1.12, -0.045)], [r, r, 0.88 * r])
               for s, l, r in ((-0.055, 0.075, 0.0215), (-0.019, 0.095, 0.0230),
                               (0.019, 0.099, 0.0235), (0.056, 0.088, 0.0230))]
    thumb = chain([at(0.03, 0.045), at(0.075, 0.092, -0.01),
                   at(0.120, 0.105, -0.028)], [0.030, 0.026, 0.022])
    hand = palm
    for one in (*fingers, thumb):
        hand = join(hand, one, k=0.018)
    p, f = mesh(both(hand), (-1.0, 0.68, -0.14), (1.0, 1.10, 0.22), 0.0062)
    q = np.column_stack([np.abs(p[:, 0]), p[:, 1:]])
    along = (q - w) @ way.astype(np.float32)
    c = mix(paint(p, SKIN), (1, 0.38, 0.30, 0.5, 0, 0),
            0.35 * smooth(0.12, 0.2, along))
    c = mix(c, DARK, smooth(0.124, 0.121, along))
    c = mix(c, BLUE, (np.abs(along - 0.112) < 0.006) * 1.0)
    return p, f, c


HIP, KNEE, ANKLE = (0.150, 0.98, 0.0), (0.170, 0.60, 0.015), (0.178, 0.22, 0)


def leg_part():
    def shape(p):
        q = np.column_stack([np.abs(p[:, 0]), p[:, 1:]])
        d = join(limb(HIP, KNEE, 0.138, 0.098), limb(KNEE, ANKLE, 0.098, 0.085),
                 ball((0.168, 0.60, 0.06), (0.075, 0.08, 0.055)), k=0.06)(q)
        body = ball((0, 1.02, 0), (0.275, 0.20, 0.215))(p)
        d = smin(d, body, 0.05)
        d = d - 0.0035 * np.sin(q[:, 1] * 90 + 5 * q[:, 0]) * np.exp(
            -((q[:, 1] - 0.60) / 0.045) ** 2)
        return np.minimum(d, limb((0, 1.1, 0), (0, 1.52, -0.01), 0.24, 0.165)(p))
    p, f = mesh(shape, (-0.42, 0.18, -0.3), (0.42, 1.72, 0.3), 0.010)
    c = paint(p, DARK)
    x, y = np.abs(p[:, 0]), p[:, 1]
    c = mix(c, NAVY, smooth(0.80, 0.81, y) * (y < 1.1))
    c = mix(c, BLUE, (np.abs(y - 0.79) < 0.009) * 1.0)
    c = mix(c, BLUE, (x > 0.2) * (np.abs(p[:, 2]) < 0.010) * (y < 0.78))
    return p, f, c


def boot_part():
    def shape(p):
        q = np.column_stack([np.abs(p[:, 0]) - 0.182, p[:, 1:]])
        shaft = limb((0, 0.46, -0.005), (0, 0.20, -0.005), 0.148, 0.132)(q)
        shaft = np.maximum(shaft, q[:, 1] - 0.455)
        foot = join(ball((0, 0.145, 0.10), (0.150, 0.125, 0.235)),
                    ball((0, 0.16, -0.03), (0.135, 0.14, 0.145)), k=0.08)(q)
        d = smin(shaft, foot, 0.07)
        d = d - 0.006 * np.sin(q[:, 1] * 80 + 3 * q[:, 2] / 0.1) * np.exp(
            -((q[:, 1] - 0.285) / 0.045) ** 2)
        d = np.maximum(d, 0.075 - q[:, 1])
        for y, r in ((0.395, 0.150), (0.225, 0.150)):
            strap = np.maximum(np.abs(np.hypot(q[:, 0], q[:, 2] * 0.98)
                                      - r) - 0.017, np.abs(q[:, 1] - y) - 0.024)
            d = smin(d, strap, 0.008)
        d = smin(d, np.hypot(np.hypot(q[:, 0], q[:, 2] + 0.005) - 0.142,
                             q[:, 1] - 0.455) - 0.026, 0.01)
        sole = np.maximum(
            np.hypot(q[:, 0] / 0.165, (q[:, 2] - 0.055) / 0.288) - 1,
            0) * 0.17
        sole = np.where(sole > 0, sole, -0.02)
        tread = 0.012 * (np.sin(q[:, 2] * 75) > 0.2) * (q[:, 1] < 0.02)
        sole = np.maximum(sole + 0.010, np.abs(q[:, 1] - 0.046) - 0.046 + tread)
        return smin(d, sole, 0.006)
    p, f = mesh(shape, (-0.40, -0.02, -0.28), (0.40, 0.52, 0.38), 0.0085)
    y, z = p[:, 1], p[:, 2]
    x = np.abs(p[:, 0]) - 0.182
    c = mix(paint(p, NAVY), COAT, smooth(0.185, 0.195, z) * (y < 0.26))
    c = mix(c, COAT, smooth(-0.11, -0.115, z) * (y < 0.19))
    c = mix(c, DARK, (np.abs(y - 0.395) < 0.026) | (np.abs(y - 0.225) < 0.026)
            & (z < 0.17))
    c = mix(c, STEEL, (np.abs(x) < 0.03) * (z > 0.13) * (np.abs(y - 0.395)
                                                        < 0.026))
    c = mix(c, COAT, smooth(0.436, 0.440, y))
    c = mix(c, DARK, smooth(0.094, 0.090, y))
    c = mix(c, ICE, (np.abs(y - 0.050) < 0.013) * 1.0)
    return p, f, c


def gear_parts():
    """Headphones and the goggles above the forehead."""
    parts = []

    def add(shape, low, high, color, step=0.0085):
        p, f = mesh(shape, low, high, step)
        parts.append((p, f, color(p) if callable(color) else paint(p, color)))

    def side(shape):
        return both(placed(shape, (0.77, 2.19, -0.02), (0, 0, 1), -np.pi / 2))
    low, high = (-1.0, 1.9, -0.32), (1.0, 2.48, 0.28)
    add(side(placed(ring(0.165, 0.062), (0, -0.035, 0))), low, high, DARK)

    def cup(p):
        d = drum(0.205, 0.060, 0.045)(p)
        r = np.hypot(p[:, 0], p[:, 2])
        d = d + 0.010 * np.exp(-((r - 0.150) / 0.008) ** 2) * (p[:, 1] > 0)
        return np.maximum(d, -(np.maximum(r - 0.105, 0.045 - p[:, 1])))

    def cup_color(p):
        r = np.hypot(p[:, 1] - 2.19, p[:, 2] + 0.02)
        return mix(paint(p, COAT), NAVY, (r < 0.150) * (np.abs(p[:, 0]) > 0.8))
    add(side(placed(cup, (0, 0.055, 0))), low, high, cup_color)
    add(side(placed(ring(0.115, 0.016), (0, 0.108, 0))), low, high, BLUE, 0.007)
    add(side(placed(drum(0.066, 0.02, 0.012), (0, 0.108, 0))), low, high,
        STEEL, 0.007)
    a = np.linspace(-1.42, 1.42, 25)
    arc = [(0.835 * np.sin(t), 2.24 + 0.86 * np.cos(t), -0.02) for t in a]
    add(chain(arc, [0.036] * 25), (-0.95, 2.2, -0.12), (0.95, 3.2, 0.08), COAT)
    pad = [(0.815 * np.sin(t), 2.24 + 0.835 * np.cos(t), -0.02)
           for t in np.linspace(-0.75, 0.75, 15)]
    add(chain(pad, [0.052] * 15), (-0.75, 2.7, -0.12), (0.75, 3.2, 0.08), NAVY)
    add(both(placed(box((0.030, 0.085, 0.045), 0.02), (0.838, 2.40, -0.02))),
        (-0.95, 2.25, -0.12), (0.95, 2.55, 0.1), STEEL)

    lift = -0.80

    def glass(shape):
        return both(placed(placed(shape, (0, 0, 0), (1, 0, 0), np.pi / 2),
                           (0.195, 2.835, 0.615), (1, 0.28, 0), lift))
    low, high = (-0.5, 2.55, 0.30), (0.5, 3.10, 0.90)
    add(glass(without(drum(0.168, 0.052, 0.024),
                      placed(drum(0.122, 0.05, 0.01), (0, 0.035, 0)), 0.01)),
        low, high, STEEL, 0.007)
    add(glass(placed(ring(0.150, 0.014), (0, 0.050, 0))), low, high, NAVY,
        0.006)
    add(glass(ball((0, 0.012, 0), (0.125, 0.030, 0.125))), low, high,
        (0.10, 0.40, 0.95, 0.08, 0.2, 0.35), 0.007)
    add(limb((-0.05, 2.835, 0.645), (0.05, 2.835, 0.645), 0.022, 0.022),
        (-0.12, 2.74, 0.54), (0.12, 2.92, 0.74), STEEL, 0.006)
    t = np.linspace(0.62, np.pi - 0.3, 14)
    strap = [(0.745 * np.sin(x), 2.70 - 0.10 * (x - 0.62),
              0.70 * np.cos(x) + 0.0) for x in t]
    add(both(chain(strap, [0.030] * 14)), (-0.85, 2.3, -0.8), (0.85, 2.85, 0.7),
        DARK)
    add(placed(ring(0.115, 0.034), (0, 2.655, -0.775), (1, 0, 0),
               np.pi / 2 + 0.1), (-0.2, 2.48, -0.88), (0.2, 2.83, -0.67),
        BLUE, 0.007)
    return parts


PARTS = {
    # name: (makes it, triangles in the light model)
    "head": (head_part, 5200),
    "hair": (hair_parts, 15500),
    "tail": (tail_parts, 4200),
    "coat": (coat_part, 6500),
    "trim": (trim_part, 6000),
    "sleeves": (sleeve_part, 3000),
    "hands": (hand_part, 3200),
    "legs": (leg_part, 1500),
    "boots": (boot_part, 4200),
    "gear": (gear_parts, 6500),
}

SHEETS = {
    "eyes": lambda: patch(head(), -0.50, 0.50, 1.94, 2.42, 1.0),
    "mouth": lambda: patch(head(), -0.16, 0.16, 1.80, 1.98, 1.0, 17, 13),
}
