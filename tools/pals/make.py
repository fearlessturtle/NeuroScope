"""Writes the fine parts of Nova or Pixel to a file for ``build.py``."""

from __future__ import annotations

import sys
import time
from importlib import import_module

import numpy as np
from shapes import outward

who, out = sys.argv[1], sys.argv[2]
model, found = import_module(who), {}
for name, (make, light) in model.PARTS.items():
    start = time.time()
    parts = make()
    parts = parts if isinstance(parts, list) else [parts]
    shift, points, faces, colors, long = 0, [], [], [], []
    for p, f, c, *fur in parts:
        long.append(fur[0] if fur else np.zeros(len(p)))
        points.append(p)
        faces.append(outward(p - p.mean(0), f) + shift)
        colors.append(c)
        shift += len(p)
    found[f"{name}/points"] = np.concatenate(points).astype(np.float32)
    found[f"{name}/faces"] = np.concatenate(faces).astype(np.int32)
    found[f"{name}/colors"] = np.clip(np.concatenate(colors), 0, 1)
    found[f"{name}/fur"] = np.concatenate(long).astype(np.float32)
    found[f"{name}/light"] = light
    print(name, shift, "points", round(time.time() - start, 1), "s", flush=True)
sheets = {}
for name, make in model.SHEETS.items():
    p, f, place = make()
    sheets |= {f"{name}/points": p, f"{name}/faces": f, f"{name}/place": place}
np.savez(out.replace(".npz", "-sheets.npz"), **sheets)
np.savez(out, **found)
