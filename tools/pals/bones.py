"""The skeletons: where the bones are and which points they move."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def split(share, first, second):
    """Shares points between two bones: 0 is the first, 1 the second."""
    return {first: 1 - share, second: share}


def times(weights, by):
    return {k: w * by for k, w in weights.items()}


def add(*many):
    out = {}
    for weights in many:
        for k, w in weights.items():
            out[k] = out.get(k, 0) + w
    return out


NOVA = {
    "hips": (None, (0, 1.02, 0)),
    "chest": ("hips", (0, 1.16, 0)),
    "head": ("chest", (0, 1.70, -0.02)),
    "tail1": ("head", (0, 2.66, -0.78)),
    "tail2": ("tail1", (0, 2.34, -1.10)),
    "tail3": ("tail2", (0, 1.80, -1.12)),
    "lockL": ("head", (0.62, 2.20, 0.36)),
    "lockR": ("head", (-0.62, 2.20, 0.36)),
    "coatL": ("hips", (0.26, 1.04, 0.0)),
    "coatR": ("hips", (-0.26, 1.04, 0.0)),
    "coatB": ("hips", (0, 1.04, -0.24)),
    "wing": ("chest", (0, 1.31, -0.44)),
}
PIXEL = {
    "body": (None, (0, 0.60, -0.20)),
    "chest": ("body", (0, 0.66, 0.05)),
    "head": ("chest", (0, 0.98, 0.26)),
    "earL": ("head", (0.40, 1.68, 0.33)),
    "earR": ("head", (-0.40, 1.68, 0.33)),
}
for s, k in ((1, "L"), (-1, "R")):
    NOVA |= {
        f"arm{k}": ("chest", (s * 0.265, 1.475, -0.01)),
        f"fore{k}": (f"arm{k}", (s * 0.485, 1.215, -0.02)),
        f"hand{k}": (f"fore{k}", (s * 0.675, 0.985, 0.03)),
        f"leg{k}": ("hips", (s * 0.150, 0.98, 0.0)),
        f"shin{k}": (f"leg{k}", (s * 0.170, 0.60, 0.015)),
    }
    PIXEL |= {
        f"front{k}": ("chest", (s * 0.175, 0.52, 0.24)),
        f"paw{k}": (f"front{k}", (s * 0.180, 0.26, 0.26)),
        f"hind{k}": ("body", (s * 0.225, 0.50, -0.42)),
        f"foot{k}": (f"hind{k}", (s * 0.230, 0.24, -0.45)),
    }
TAIL = [(0, 0.62, -0.58), (0, 0.72, -0.86), (0, 0.86, -0.97),
        (0, 1.02, -1.045), (0, 1.20, -1.05), (0, 1.37, -1.00)]
for n, at in enumerate(TAIL):
    PIXEL[f"tail{n + 1}"] = (f"tail{n}" if n else "body", at)


def sides(x):
    return (("L", x >= 0), ("R", x < 0))


def nova(part, p):
    x, y, z = p.T
    q = np.abs(x)
    if part in ("gear", "head", "hair"):
        head = smooth(1.60, 1.80, y) if part == "head" else np.ones(len(p))
        w = split(head, "chest", "head")
        if part == "hair":
            low = smooth(2.15, 1.70, y) * (z > 0.05) * (q > 0.45)
            low = {f"lock{k}": low * on for k, on in sides(x)}
            w = add(times(w, 1 - sum(low.values())), low)
        return w
    if part == "tail":
        a = smooth(2.62, 2.20, y) * (z < -0.86)
        b = smooth(2.05, 1.60, y)
        return {"tail1": 1 - a, "tail2": a * (1 - b), "tail3": a * b}
    body = split(smooth(1.05, 1.30, y), "hips", "chest")
    if part == "trim":
        return body
    if part == "coat":
        skirt = smooth(1.06, 0.78, y)
        rear = smooth(0.02, -0.28, z)
        w = times(body, 1 - skirt)
        w["coatB"] = skirt * rear
        for k, on in sides(x):
            s = 1 if k == "L" else -1
            w[f"coat{k}"] = skirt * (1 - rear) * smooth(-0.06, 0.06, s * x)
        return w
    if part in ("sleeves", "hands"):
        a, e = np.array([0.265, 1.475]), np.array([0.485, 1.215])
        way = (e - a) / np.linalg.norm(e - a)
        along = (np.column_stack([q, y]) - a) @ way
        up, down = smooth(-0.10, 0.06, along), smooth(0.27, 0.41, along)
        hand = smooth(0.58, 0.68, along) if part == "hands" else 0 * x
        out = {"chest": 1 - up}
        for k, on in sides(x):
            out |= {f"arm{k}": up * (1 - down) * on,
                    f"fore{k}": up * down * (1 - hand) * on,
                    f"hand{k}": up * down * hand * on}
        return out
    down = smooth(1.02, 0.86, y)
    knee = smooth(0.68, 0.52, y) if part == "legs" else np.ones(len(p))
    out = times(body, 1 - down)
    for k, on in sides(x):
        s = 1 if k == "L" else -1
        mine = smooth(-0.03, 0.03, s * x)
        out |= {f"leg{k}": down * (1 - knee) * mine,
                f"shin{k}": down * knee * mine}
    return out


def pixel(part, p):
    x, y, z = p.T
    q = np.abs(x)
    trunk = split(smooth(-0.25, 0.15, z), "body", "chest")
    on_head = smooth(0.0, 0.16, (y - 0.90) + 0.45 * (z - 0.20)) * (z > -0.35)
    if part == "gear":
        bones = {}
        front, bell = (z > 0.12) & (y > 1.05), (z > -0.15) & (y < 1.05)
        tail = (z < -0.75)
        bones["head"] = front * 1.0
        bones["chest"] = (bell & ~front) * 1.0
        last = np.argmin(((p[:, None] - np.array(TAIL)) ** 2).sum(-1), 1)
        for n in range(6):
            bones[f"tail{n + 1}"] = (tail & (last == n)) * 1.0
        bones["body"] = (~front & ~bell & ~tail) * 1.0
        return bones
    if part == "soft":
        on_head = (y > 0.88) * 1.0
    # The tail bones share each point with their neighbours.
    line = np.array(TAIL + [(0, 1.56, -0.86)])
    far = np.linalg.norm(p[:, None] - (line[:-1] + line[1:])[None] / 2,
                         axis=-1)
    share = np.maximum(1 - far / (far.min(1)[:, None] + 0.14), 0) ** 1.5
    share /= share.sum(1)[:, None]
    on_tail = smooth(-0.56, -0.70, z) * (y > 0.45)
    w = times(trunk, (1 - on_head) * (1 - on_tail))
    for n in range(6):
        w[f"tail{n + 1}"] = on_tail * share[:, n]
    ear = smooth(1.66, 1.80, y + 0.25 * (q - 0.40)) * (q > 0.16)
    # The crown between the ears belongs to the head.
    ear = ear * smooth(0.14, 0.24, q)
    w["head"] = on_head * (1 - ear) * (1 - on_tail)
    legs = smooth(0.64, 0.32, y) * (1 - on_head) * (1 - on_tail)
    legs = legs * smooth(0.02, 0.10, q)
    front = smooth(-0.05, 0.10, z)
    w |= {k: w[k] * (1 - legs) for k in ("body", "chest")}
    knee = smooth(0.32, 0.18, y)
    for k, on in sides(x):
        w[f"ear{k}"] = on_head * ear * on
        w[f"front{k}"] = legs * front * (1 - knee) * on
        w[f"paw{k}"] = legs * front * knee * on
        w[f"hind{k}"] = legs * (1 - front) * (1 - knee) * on
        w[f"foot{k}"] = legs * (1 - front) * knee * on
    return w


RIGS = {
    "nova": SimpleNamespace(bones=NOVA, weights=nova),
    "pixel": SimpleNamespace(bones=PIXEL, weights=pixel),
}
