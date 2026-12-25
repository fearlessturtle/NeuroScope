"""
Solid shapes as distance functions, and swept locks of hair.

A shape is a function that gives the distance to its surface for many points
at once, negative inside. Shapes melt into each other with ``join``, which
gives round, organic transitions. ``mesh`` turns a shape into triangles.
Y is up and Z points to the viewer.
"""

from __future__ import annotations

import numpy as np
from skimage.measure import marching_cubes


def length(v):
    return np.sqrt((v * v).sum(-1))


def v(*xyz):
    return np.array(xyz, dtype=np.float32)


def ball(at, radii):
    at, radii = v(*at), v(*np.broadcast_to(radii, 3))

    def shape(p):
        q = (p - at) / radii
        k = length(q)
        return k * (k - 1) / np.maximum(length(q / radii), 1e-6)
    return shape


def limb(a, b, ra, rb):
    """A rounded cone from a to b."""
    a, b = v(*a), v(*b)

    def shape(p):
        ab = b - a
        t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
        return length(p - a - t[:, None] * ab) - (ra + (rb - ra) * t)
    return shape


def chain(points, radii):
    parts = [limb(a, b, ra, rb) for a, b, ra, rb in
             zip(points, points[1:], radii, radii[1:])]
    return lambda p: np.min([s(p) for s in parts], axis=0)


def turn(about, angle):
    x, y, z = np.array(about, dtype=float) / np.linalg.norm(about)
    c, s = np.cos(angle), np.sin(angle)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return (np.eye(3) + s * k + (1 - c) * k @ k).astype(np.float32)


def placed(shape, at=(0, 0, 0), about=(0, 1, 0), angle=0.0):
    r, at = turn(about, angle), v(*at)
    return lambda p: shape((p - at) @ r)


def box(half, round_=0.02):
    half = v(*half) - round_

    def shape(p):
        q = np.abs(p) - half
        return (length(np.maximum(q, 0)) + np.minimum(q.max(-1), 0) - round_)
    return shape


def ring(radius, thick, squash=(1.0, 1.0)):
    """A torus around Y. ``squash`` stretches it along X and Z."""
    def shape(p):
        flat = np.hypot(p[:, 0] / squash[0], p[:, 2] / squash[1]) - radius
        return np.hypot(flat, p[:, 1]) - thick
    return shape


def drum(radius, half, round_=0.02):
    """A flat cylinder around Y with round edges."""
    def shape(p):
        a = np.hypot(p[:, 0], p[:, 2]) - radius + round_
        b = np.abs(p[:, 1]) - half + round_
        return (np.minimum(np.maximum(a, b), 0)
                + np.hypot(np.maximum(a, 0), np.maximum(b, 0)) - round_)
    return shape


def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k / 4


def join(*shapes, k=0.05):
    def shape(p):
        d = shapes[0](p)
        for s in shapes[1:]:
            d = smin(d, s(p), k)
        return d
    return shape


def both(*shapes):
    """Mirrors shapes to the other side."""
    one = join(*shapes, k=1e-4) if len(shapes) > 1 else shapes[0]
    return lambda p: one(np.column_stack([np.abs(p[:, 0]), p[:, 1:]]))


def without(a, b, k=0.02):
    return lambda p: -smin(-a(p), b(p), k)


def noise(p, scale=1.0, seed=0):
    """Smooth, repeatable irregularity between about -1 and 1."""
    rng, out = np.random.default_rng(seed), np.zeros(len(p), np.float32)
    for n in range(7):
        way = rng.normal(size=3)
        way *= scale * (1.0 + 0.45 * n) / np.linalg.norm(way)
        out += np.sin(p @ way.astype(np.float32) + rng.uniform(0, 6.3)) / 2.4
    return out


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mesh(shape, low, high, step):
    """Triangles of the surface inside a box: points and faces."""
    axes = [np.arange(a, b + step, step, dtype=np.float32)
            for a, b in zip(low, high)]
    grid = np.empty([len(a) for a in axes], np.float32)
    yy, zz = np.meshgrid(axes[1], axes[2], indexing="ij")
    flat = np.column_stack([np.zeros(yy.size, np.float32), yy.ravel(),
                            zz.ravel()])
    for n in range(0, len(axes[0]), 8):
        xs = axes[0][n:n + 8]
        p = np.tile(flat, (len(xs), 1))
        p[:, 0] = np.repeat(xs, len(flat))
        grid[n:n + 8] = shape(p).reshape(len(xs), *yy.shape)
    points, faces, _, _ = marching_cubes(grid, 0.0, spacing=(step,) * 3)
    return points + np.array(low, np.float32), faces


def curve(points, many):
    """A smooth line through the given points."""
    p = np.array([2 * np.array(points[0]) - points[1], *points,
                  2 * np.array(points[-1]) - points[-2]], dtype=float)
    out = []
    for t in np.linspace(0, len(points) - 1 - 1e-6, many):
        i, s = int(t), t % 1
        a, b, c, d = p[i:i + 4]
        out.append(0.5 * (2 * b + (c - a) * s + (2 * a - 5 * b + 4 * c - d)
                          * s * s + (3 * b - a - 3 * c + d) * s ** 3))
    return np.array(out)


def lock(points, wide, thick, middle, seed=0, along=44, around=36,
         ridges=7, tip=0.03):
    """
    A lock of hair: a flat, ridged strand that ends in a point.

    ``middle`` is the centre of the head, which the flat side faces.
    """
    rng = np.random.default_rng(seed)
    line = curve(points, along)
    ways = np.gradient(line, axis=0)
    ways /= np.linalg.norm(ways, axis=1)[:, None]
    out = line - np.array(middle)
    side = np.cross(ways, out)
    side /= np.linalg.norm(side, axis=1)[:, None]
    up = np.cross(side, ways)
    t = np.linspace(0, 1, along)
    size = (0.62 + 0.55 * np.sin(np.pi * np.minimum(1, t * 1.15 + 0.12)))
    size *= np.sqrt(np.maximum(1 - t ** 2.6, 0)) * (1 - tip) + tip
    a = np.linspace(0, 2 * np.pi, around, endpoint=False)
    fine = sum(rng.uniform(0.3, 1) * np.cos(n * a + rng.uniform(0, 6.3))
               for n in (ridges, ridges + 4, 2 * ridges + 3)) / 3
    rows = []
    for n in range(along):
        r = 1 + 0.13 * fine * np.sin(np.pi * min(1, t[n] + 0.12)) ** 0.5
        rows.append(line[n] + size[n] * (
            np.outer(np.cos(a) * r * wide, side[n])
            + np.outer(np.sin(a) * r * thick, up[n])))
    points = np.concatenate(rows).astype(np.float32)
    faces = []
    for n in range(along - 1):
        for m in range(around):
            i, j = n * around + m, n * around + (m + 1) % around
            faces += [(i, j, i + around), (j, j + around, i + around)]
    return points, np.array(faces), np.repeat(t, around), np.tile(fine, along)


def patch(shape, left, right, low, high, front, across=33, up=25, off=0.006):
    """
    A smooth sheet just in front of a shape, for painted eyes and mouths.

    Returns points, faces and the place of each point in the picture.
    """
    u, w = np.meshgrid(np.linspace(0, 1, across), np.linspace(0, 1, up))
    u, w = u.ravel(), w.ravel()
    p = np.column_stack([left + (right - left) * u, low + (high - low) * w,
                         np.full(len(u), front)]).astype(np.float32)
    for _ in range(90):
        p[:, 2] -= np.maximum(shape(p), 0) * 0.6
    hit = (shape(p) < 0.004) & (p[:, 2] > 0.1)
    p[:, 2] += off
    faces = []
    for r in range(up - 1):
        for c in range(across - 1):
            i = r * across + c
            if hit[[i, i + 1, i + across, i + across + 1]].all():
                faces += [(i, i + 1, i + across),
                          (i + 1, i + across + 1, i + across)]
    used, faces = np.unique(np.array(faces), return_inverse=True)
    return p[used], faces.reshape(-1, 3), np.column_stack([u, w])[used]


def outward(points, faces):
    """Turns all triangles so that they face out of a closed shape."""
    a, b, c = (points[faces[:, n]].astype(float) for n in range(3))
    inside_out = np.einsum("ij,ij->", a, np.cross(b, c)) < 0
    return faces[:, ::-1] if inside_out else faces
