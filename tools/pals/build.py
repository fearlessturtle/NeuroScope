"""
Builds the light, rigged models of Nova and Pixel from the fine parts.

Run with Blender's own Python, after ``make.py``:

    blender --background --python build.py -- nova.npz out_folder nova

The fine parts have several hundred thousand triangles. Here each part is
made light, unwrapped, and gets the colours, the folds and the soft shadows
of the fine one as pictures. Then it gets a skeleton. All bones point
straight up, so that the app can turn them around the ordinary axes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bones import RIGS  # noqa: E402

source, out, who = sys.argv[-3:]
out = Path(out)
PIXELS = 2048
data = np.load(source)
names = sorted({k.split("/")[0] for k in data.files})
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"


def turned(p):
    """From Y up to Blender's Z up."""
    return np.column_stack([p[:, 0], -p[:, 2], p[:, 1]]).astype(np.float32)


def back(p):
    return np.column_stack([p[:, 0], p[:, 2], -p[:, 1]])


def make(name, points, faces):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(points))
    me.vertices.foreach_set("co", points.ravel())
    me.loops.add(len(faces) * 3)
    me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(len(faces)) * 3)
    me.update(calc_edges=True)
    me.validate()
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    return ob


def colors(ob, name, values):
    values = np.column_stack([values, np.ones(len(values))])
    a = ob.data.attributes.new(name, "FLOAT_COLOR", "POINT")
    a.data.foreach_set("color", values.astype(np.float32).ravel())


def where(ob):
    p = np.empty(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertices.foreach_get("co", p)
    return p.reshape(-1, 3)


def only(*obs):
    bpy.ops.object.select_all(action="DESELECT")
    for ob in obs:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = obs[-1]


def nearest(ob, points):
    from mathutils.kdtree import KDTree
    tree = KDTree(len(points))
    for n, p in enumerate(points):
        tree.insert(p, n)
    tree.balance()
    return np.array([tree.find(p)[1] for p in where(ob)])


fine, light = [], []
for name in names:
    p, f = turned(data[f"{name}/points"]), data[f"{name}/faces"]
    c = data[f"{name}/colors"]
    high = make(f"{name}-fine", p, f)
    colors(high, "col", c[:, :3])
    colors(high, "mat", c[:, 3:6])
    fine.append(high)
    low = make(name, p, f)
    only(low)
    m = low.modifiers.new("fewer", "DECIMATE")
    m.ratio = min(1, int(data[f"{name}/light"]) / len(f))
    bpy.ops.object.modifier_apply(modifier="fewer")
    seen = nearest(low, p)
    a = low.data.attributes.new("_FUR", "FLOAT", "POINT")
    a.data.foreach_set("value", data[f"{name}/fur"][seen])
    spots = back(where(low))
    for bone, share in RIGS[who].weights(name, spots).items():
        g = low.vertex_groups.new(name=bone)
        for n in np.flatnonzero(share > 0.004):
            g.add([int(n)], float(share[n]), "REPLACE")
    light.append(low)
    print(name, len(f), "->", len(low.data.polygons), flush=True)

only(*light)
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.0,
                         area_weight=0.6, scale_to_bounds=False)
bpy.ops.uv.select_all(action="SELECT")
bpy.ops.uv.average_islands_scale()
bpy.ops.uv.pack_islands(rotate=True, margin=0.0022, margin_method="ADD")
bpy.ops.object.mode_set(mode="OBJECT")


def material(ob, link):
    m = bpy.data.materials.new("fine")
    m.use_nodes = True
    ob.data.materials.append(m)
    link(m.node_tree)


def glow_of(name, attribute):
    """A material that shines in the colour of an attribute, for baking."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    a = t.nodes.new("ShaderNodeAttribute")
    a.attribute_name = attribute
    e = t.nodes.new("ShaderNodeEmission")
    o = t.nodes.new("ShaderNodeOutputMaterial")
    t.links.new(a.outputs["Color"], e.inputs["Color"])
    t.links.new(e.outputs[0], o.inputs[0])
    return m


see = {k: glow_of(k, k) for k in ("col", "mat")}
paper = bpy.data.materials.new("paper")
paper.use_nodes = True
target = paper.node_tree.nodes.new("ShaderNodeTexImage")
paper.node_tree.nodes.active = target
for ob in light:
    ob.data.materials.clear()
    ob.data.materials.append(paper)
for ob in fine:
    ob.data.materials.append(see["col"])


def bake(kind, look=None, samples=1, **more):
    image = bpy.data.images.new(f"{who}-{kind}-{look}", PIXELS, PIXELS,
                                float_buffer=True, is_data=True)
    image.generated_color = (0.5, 0.5, 1, 1) if kind == "NORMAL" else (
        0, 0, 0, 1)
    target.image = image
    scene.cycles.samples = samples
    for n, (high, low) in enumerate(zip(fine, light)):
        if look:
            high.data.materials[0] = see[look]
        # Only its own fine part may colour a light part, but all of them
        # throw soft shadows on it.
        for other in fine:
            other.hide_render = other is not high and kind != "AO"
        for other in light:
            other.hide_render = other is not low
        only(high, low)
        bpy.ops.object.bake(
            type=kind, use_selected_to_active=True, cage_extrusion=0.02,
            max_ray_distance=0.05, margin=0, use_clear=False, **more)
    values = np.empty(PIXELS * PIXELS * 4, np.float32)
    image.pixels.foreach_get(values)
    print("baked", kind, look, flush=True)
    return values.reshape(PIXELS, PIXELS, 4)[..., :3]


world = bpy.data.worlds.new("w")
scene.world = world
world.light_settings.distance = 0.45
color = bake("EMIT", "col")
surface = bake("EMIT", "mat")
folds = bake("NORMAL")
shade = bake("AO", samples=48)[..., 0]
mask = surface[..., 0] > 0.01


def spread(image, mask, times=10):
    """Continues the colours past the seams, so that they stay hidden."""
    image, mask = image.copy(), mask.copy()
    for _ in range(times):
        total, count = np.zeros_like(image), np.zeros(mask.shape)
        for axis, step in ((0, 1), (0, -1), (1, 1), (1, -1)):
            m = np.roll(mask, step, axis)
            total += np.roll(image, step, axis) * m[..., None]
            count += m
        new = ~mask & (count > 0)
        image[new] = total[new] / count[new][:, None]
        mask |= new
    return image


shade = np.clip(shade, 0, 1) ** 0.8
light_up = surface[..., 2:3]
tint = np.array([1.15, 1.05, 0.90])
soft = (0.42 + 0.58 * shade)[..., None] ** (tint * (1 - np.clip(
    light_up, 0, 1)))
base = spread(color * soft, mask)
emit = spread(color * light_up, mask)
rough = np.stack([shade, surface[..., 0], surface[..., 1]], -1)
rough, folds = spread(rough, mask), spread(folds, mask)


def picture(name, values, linear, size):
    n = PIXELS // size
    values = values.reshape(size, n, size, n, 3).mean((1, 3))
    if not linear:
        v = np.clip(values, 0, 1)
        values = np.where(v < 0.0031308, 12.92 * v,
                          1.055 * v ** (1 / 2.4) - 0.055)
    image = bpy.data.images.new(name, size, size, is_data=linear)
    full = np.ones((size, size, 4), np.float32)
    full[..., :3] = np.clip(values, 0, 1)
    image.pixels.foreach_set(full.ravel())
    image.filepath_raw = str(out / f"{name}.png")
    image.file_format = "PNG"
    image.save()
    return image


pictures = {
    "color": picture(f"{who}-color", base, False, 2048),
    "rough": picture(f"{who}-rough", rough, True, 1024),
    "folds": picture(f"{who}-folds", folds, True, 1024),
    "glow": picture(f"{who}-glow", emit, False, 512),
}


def finished(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    t = m.node_tree
    b = t.nodes["Principled BSDF"]
    b.inputs["Emission Strength"].default_value = 1

    def image(kind):
        n = t.nodes.new("ShaderNodeTexImage")
        n.image = pictures[kind]
        return n.outputs["Color"]
    t.links.new(image("color"), b.inputs["Base Color"])
    t.links.new(image("glow"), b.inputs["Emission Color"])
    parts = t.nodes.new("ShaderNodeSeparateColor")
    t.links.new(image("rough"), parts.inputs[0])
    t.links.new(parts.outputs[1], b.inputs["Roughness"])
    t.links.new(parts.outputs[2], b.inputs["Metallic"])
    bump = t.nodes.new("ShaderNodeNormalMap")
    t.links.new(image("folds"), bump.inputs["Color"])
    t.links.new(bump.outputs[0], b.inputs["Normal"])
    m.use_backface_culling = True
    return m


for ob in fine:
    bpy.data.objects.remove(ob)
whole = {"fur": [], who: []}
look = finished(who)
for ob in light:
    ob.hide_render = False
    ob.data.materials.clear()
    ob.data.materials.append(look)
    whole["fur" if ob.name == "fur" else who].append(ob)

frame = bpy.data.armatures.new("skeleton")
rig = bpy.data.objects.new("skeleton", frame)
scene.collection.objects.link(rig)
only(rig)
bpy.ops.object.mode_set(mode="EDIT")
for bone, (parent, at) in RIGS[who].bones.items():
    b = frame.edit_bones.new(bone)
    b.head = (at[0], -at[2], at[1])
    b.tail = (at[0], -at[2], at[1] + 0.08)
    b.roll = 0
    if parent:
        b.parent = frame.edit_bones[parent]
bpy.ops.object.mode_set(mode="OBJECT")
for name, obs in whole.items():
    if not obs:
        continue
    only(*obs)
    if len(obs) > 1:
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    ob.name = ob.data.name = name
    ob.modifiers.new("skeleton", "ARMATURE").object = rig
    ob.parent = rig
    if name != "fur":
        ob.data.attributes.remove(ob.data.attributes["_FUR"])
    print(name, len(ob.data.polygons), "triangles")

sheets = np.load(source.replace(".npz", "-sheets.npz"))
for name in ("eyes", "mouth"):
    ob = make(name, turned(sheets[f"{name}/points"]), sheets[f"{name}/faces"])
    corner = np.empty(len(ob.data.loops), np.int32)
    ob.data.loops.foreach_get("vertex_index", corner)
    uv = ob.data.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv", sheets[f"{name}/place"][corner].astype(
        np.float32).ravel())
    ob.data.materials.append(bpy.data.materials.new(name))
    ob.vertex_groups.new(name="head").add(
        list(range(len(ob.data.vertices))), 1.0, "REPLACE")
    ob.modifiers.new("skeleton", "ARMATURE").object = rig
    ob.parent = rig

bpy.ops.object.select_all(action="SELECT")
bpy.ops.wm.save_as_mainfile(filepath=str(out / f"{who}.blend"), compress=True)
bpy.ops.export_scene.gltf(
    filepath=str(out / f"{who}.glb"), export_format="GLB",
    export_image_format="WEBP", export_image_quality=88,
    export_animations=False, export_skins=True, export_attributes=True,
    export_yup=True, export_tangents=False, export_all_influences=False)
print("done", (out / f"{who}.glb").stat().st_size)
