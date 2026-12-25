"""Small drawings for the explanations, as SVG. They hold no data."""

from __future__ import annotations

import math
from base64 import b64encode

BLUE, PALE, GRAY, DARK, AMBER = (
    "#3F93FF", "#BFDCFF", "#8496AE", "#1B2433", "#FFB454",
)


def _line(points: list[tuple[float, float]], color: str = BLUE,
          width: float = 2.5) -> str:
    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return (f'<polyline points="{path}" fill="none" stroke="{color}" '
            f'stroke-width="{width}" stroke-linecap="round" '
            'stroke-linejoin="round"/>')


def _dot(x: float, y: float, r: float, color: str = BLUE) -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}"/>'


def _box(x: float, y: float, w: float, h: float, fill: str = DARK,
         edge: str = GRAY) -> str:
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" '
            f'fill="{fill}" stroke="{edge}" stroke-width="1.5"/>')


def _text(x: float, y: float, words: str, color: str = PALE,
          size: int = 14, anchor: str = "middle") -> str:
    return (f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
            f'text-anchor="{anchor}">{words}</text>')


def _arrow(x: float, y: float, to: float, color: str = GRAY) -> str:
    return _line([(x, y), (to, y)], color, 2) + _line(
        [(to - 6, y - 5), (to, y), (to - 6, y + 5)], color, 2
    )


def _cell(x: float, y: float, r: float, color: str = BLUE,
          reach: float = 2.4) -> str:
    arms = "".join(
        _line([(x, y), (x + r * reach * .6 * math.cos(a + .2),
                        y + r * reach * .6 * math.sin(a + .2)),
               (x + r * reach * math.cos(a), y + r * reach * math.sin(a))],
              color, r / 5)
        for a in (0.5, 1.6, 2.7, 3.7, 4.7, 5.8)
    )
    return arms + _dot(x, y, r, color)


def _pulse(x: float, y: float, size: float = 1.0,
           color: str = BLUE) -> str:
    shape = [(-60, 0), (-12, 0), (-6, 6), (0, -46), (7, 18), (15, 0), (60, 0)]
    return _line([(x + a * size, y + b * size) for a, b in shape], color, 3)


def _grid(x: float, y: float, step: float, lit: set[int]) -> str:
    return "".join(
        _dot(x + step * (n % 6), y + step * (n // 6),
             5.5 if n in lit else 3, PALE if n in lit else GRAY)
        for n in range(24)
    )


def _wave(x: float, y: float, width: float, tall: float, turns: float,
          color: str = BLUE) -> str:
    return _line([(x + width * i / 60,
                   y + tall * math.sin(turns * math.tau * i / 60))
                  for i in range(61)], color)


DRAWINGS = {
    "messages": _cell(70, 80, 15) + _cell(270, 80, 15, GRAY)
    + _arrow(118, 80, 222, PALE) + _pulse(170, 66, .5, PALE)
    + _text(170, 118, "message"),
    "neuron": _cell(130, 80, 24) + _line(
        [(130, 80), (190, 92), (240, 82), (300, 88)], PALE, 5)
    + _text(62, 22, "1 listens") + _text(130, 152, "2 adds up")
    + _text(262, 64, "3 passes on"),
    "spike": _pulse(170, 100, 1.5)
    + _line([(158, 134), (190, 134)], GRAY, 1.5)
    + _text(174, 154, "1/1000 second"),
    "electrode": _cell(80, 78, 17) + "".join(
        f'<path d="M{118 + 16 * n} {52 - 5 * n} q {13 + 3 * n} {26 + 5 * n} 0 '
        f'{52 + 10 * n}" fill="none" stroke="{PALE}" stroke-width="2" '
        f'opacity="{.9 - .25 * n}"/>' for n in range(3))
    + _box(196, 60, 34, 36, "#3A2D12", AMBER) + _arrow(232, 78, 252)
    + _pulse(288, 82, .55) + _text(213, 122, "metal contact")
    + _text(80, 146, "cell"),
    "dish": f'<ellipse cx="170" cy="112" rx="112" ry="28" fill="{DARK}" '
    f'stroke="{GRAY}" stroke-width="2"/><path d="M58 78 v34 M282 78 v34" '
    f'stroke="{GRAY}" stroke-width="2"/><ellipse cx="170" cy="78" rx="112" '
    f'ry="28" fill="none" stroke="{PALE}" stroke-width="2"/>'
    + _cell(120, 104, 8) + _cell(170, 116, 9, PALE) + _cell(220, 102, 8)
    + _text(170, 32, "living cells on a chip"),
    "array": _box(94, 14, 152, 112) + _grid(112, 34, 23, {8, 9, 15})
    + _text(170, 152, "each dot is an electrode"),
    "numbers": _text(20, 44, "0.4 0.3 -1.2", GRAY, 13, "start")
    + _text(20, 68, "-8.9 -52.1 3.0", GRAY, 13, "start")
    + _text(20, 92, "0.2 0.6 -0.1", GRAY, 13, "start")
    + _text(20, 116, "0.3 -0.5 0.9", GRAY, 13, "start")
    + _arrow(150, 78, 186, PALE) + _box(200, 34, 118, 88)
    + "".join(_line([(212 + 13 * n, 110),
                     (212 + 13 * n, 110 - h)], BLUE, 7)
              for n, h in enumerate((18, 34, 62, 48, 26, 40, 14, 22))),
    "questions": "".join(
        _box(14 + 80 * n, 26, 72, 84) + _text(50 + 80 * n, 136, word, PALE, 12)
        for n, word in enumerate(("clean?", "who?", "rhythm?", "together?")))
    + _wave(22, 68, 56, 9, 2) + "".join(
        _line([(104 + x, 40 + 14 * r), (104 + x, 48 + 14 * r)], BLUE, 2.5)
        for r, row in enumerate(((2, 20, 44), (8, 14, 20, 26, 50),
                                 (32,), (4, 28, 48))) for x in row)
    + _wave(182, 54, 56, 10, 1.5) + _wave(182, 88, 56, 6, 5, PALE)
    + _line([(270, 50), (300, 60), (284, 92), (270, 50)], GRAY, 2)
    + _dot(270, 50, 6) + _dot(300, 60, 6, PALE) + _dot(284, 92, 6),
    "loop": _box(24, 44, 100, 66) + _grid(40, 58, 13.5, {7, 8, 13})
    + _box(216, 44, 100, 66) + _dot(286, 66, 5, "#FFFFFF")
    + _line([(226, 62), (226, 90)], BLUE, 5)
    + _arrow(132, 62, 208, PALE) + _line([(208, 94), (132, 94)], AMBER, 2)
    + _line([(138, 89), (132, 94), (138, 99)], AMBER, 2)
    + _text(170, 52, "moves", PALE, 13)
    + _text(170, 116, "good or bad", AMBER, 13)
    + _text(74, 134, "cells") + _text(266, 134, "game"),
    "control": _line([(40, 120), (90, 104), (140, 76), (200, 52), (290, 38)],
                     BLUE, 4)
    + _line([(40, 120), (110, 116), (190, 122), (290, 117)], GRAY, 3)
    + _text(246, 28, "taught", BLUE) + _text(240, 144, "not taught", GRAY)
    + _line([(40, 24), (40, 130), (300, 130)], GRAY, 1.5),
}


def picture(name: str) -> str:
    """The drawing as an address that an image can show."""
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 340 164" '
        'font-family="JetBrains Mono, Consolas, monospace">'
        f"{DRAWINGS[name]}</svg>"
    )
    return "data:image/svg+xml;base64," + b64encode(svg.encode()).decode()
