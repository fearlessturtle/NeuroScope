"""Pixel the cat: the texts, and where it appears."""

import json
import re
import struct

import pytest

from neuroscope.ui import pixel
from neuroscope.ui.shell import PAGES, WORLD

TITLES = [t for group in PAGES.values() for t in group if t != WORLD]


def explained(title):
    """The text for a title, chosen as mascot.js does."""
    return next(
        (text for start, text in pixel.THINGS.items()
         if title.lower().startswith(start)), None,
    )


@pytest.mark.parametrize("title", TITLES)
def test_pixel_has_something_to_say_on_every_page(title):
    said = pixel.lines(title)
    assert said and all(20 < len(text) < 330 for text in said)


def test_a_new_page_gets_a_line_too():
    assert "Something new" in pixel.lines("Something new")[0]


def test_every_text_can_be_reached():
    # A shorter title that begins the same must come later.
    for start, text in pixel.THINGS.items():
        assert start == start.lower()
        assert explained(start) == text, start


def test_the_numbers_and_charts_of_the_dashboard_are_explained(
    open_page, mea,
):
    app = open_page("Dashboard", mea)
    assert not app.exception
    for metric in app.metric:
        assert explained(metric.label), metric.label
    charts = [json.loads(c.proto.spec)["layout"]["title"]["text"]
              for c in app.get("plotly_chart")]
    assert charts
    for title in charts:
        assert explained(title), title


def shown(app):
    return len(app.get("bidi_component"))


def test_pixel_is_on_the_pages_but_not_twice_in_the_world(open_page):
    assert shown(open_page("Dashboard")) == 1
    assert shown(open_page(WORLD)) == 0


def test_pixel_can_be_turned_off(open_page):
    app = open_page("Settings")
    assert shown(app) == 1
    app.toggle(key="pals_choice").set_value(False).run()
    assert not app.exception and shown(app) == 0


def test_the_pictures_are_there():
    for name in ("pixel-calm", "pixel-talk", "pixel-fly", "nova-calm"):
        assert (pixel.WEB / f"{name}.webp").read_bytes()[8:12] == b"WEBP"


def glb(name):
    """The description inside a model file."""
    raw = (pixel.WEB / f"{name}.glb").read_bytes()
    assert raw[:4] == b"glTF"
    size = struct.unpack("<I", raw[12:16])[0]
    return json.loads(raw[20:20 + size])


@pytest.mark.parametrize("name", ["nova", "pixel"])
def test_the_models_have_every_bone_and_part_that_the_app_moves(name):
    model = glb(name)
    bones = {model["nodes"][n]["name"] for n in model["skins"][0]["joints"]}
    parts = {m["name"] for m in model["meshes"]}
    assert {name, "eyes", "mouth"} <= parts
    code = (pixel.WEB / "pals.js").read_text("utf-8")
    start = code.index(f"function {name}()")
    code = code[start:code.index("\n  }\n", start)]
    used = set(re.findall(r"\bb\.(\w+)\.", code))
    used |= {bone + side for side in "LR"
             for bone in re.findall(r'b\["(\w+)" \+ k\]', code)}
    assert used and used <= bones, used - bones
    assert not any("uri" in i for i in model["images"])
    corners = sum(model["accessors"][p["indices"]]["count"]
                  for m in model["meshes"] for p in m["primitives"])
    assert corners / 3 < 62_000
