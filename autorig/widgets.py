"""Custom bone shapes ("widgets") for the controls.

Plain bones are a poor grab target: they are thin, they sit inside the mesh, and
an animator has to hunt for them.  Custom shapes replace the bone's own drawing
with a gizmo that is easy to see and easy to click.

The shapes here are built as *frames and arrows* rather than solid blocks — a
solid box hides the limb behind it, while an open frame reads clearly from any
angle.  Geometry is generated from vertices/faces directly (no bpy.ops), so this
works identically in the viewport, from a script, and headlessly.

Widget objects live in an excluded, hidden collection, which is exactly what
Rigify does (``collection.hide_viewport``, ``collection.hide_render``,
``layer_collection.exclude``).  Custom bone shapes are drawn even when their
source objects are hidden, so the widgets are visible while the objects
themselves never clutter the scene, the outliner, or a render.
"""

from __future__ import annotations

import bpy

WIDGET_COLLECTION = "AUTORIG_Widgets"
WIDGET_PREFIX = "WGT-"


# ---------------------------------------------------------------------------
# geometry primitives (all return (verts, faces))
# ---------------------------------------------------------------------------

def _beam(p0, p1, r, up=(0.0, 0.0, 1.0)):
    """A square-section beam from p0 to p1 — one strut of a frame."""
    import mathutils

    a = mathutils.Vector(p0)
    b = mathutils.Vector(p1)
    d = b - a
    length = d.length
    if length < 1e-9:
        return [], []
    axis = d / length
    up_v = mathutils.Vector(up)
    if abs(axis.dot(up_v)) > 0.98:
        up_v = mathutils.Vector((1.0, 0.0, 0.0))
    side = axis.cross(up_v).normalized() * r
    norm = side.cross(axis).normalized() * r
    corners = []
    for s in (-1.0, 1.0):
        for n in (-1.0, 1.0):
            corners.append(side * s + norm * n)
    v = []
    for base in (a, b):
        for c in corners:
            v.append(tuple(base + c))
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 2, 6, 4),
         (1, 5, 7, 3), (0, 4, 5, 1), (2, 3, 7, 6)]
    return v, f


def _merge(*parts):
    verts, faces = [], []
    for pv, pf in parts:
        off = len(verts)
        verts.extend(pv)
        faces.extend(tuple(i + off for i in face) for face in pf)
    return verts, faces


def _translate(part, offset):
    dx, dy, dz = offset
    return ([(v[0] + dx, v[1] + dy, v[2] + dz) for v in part[0]], part[1])


def _cube_frame(size, r):
    """12 struts forming an open cube centred on the origin."""
    h = size * 0.5
    c = [(-h, -h, -h), (h, -h, -h), (h, h, -h), (-h, h, -h),
         (-h, -h, h), (h, -h, h), (h, h, h), (-h, h, h)]
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]
    return _merge(*[_beam(c[i], c[j], r) for i, j in edges])


def _arrow(length, shaft_r, head_r, head_len, axis="Y"):
    """An arrow along the given axis, starting at the origin."""
    if axis == "Y":
        tip, back = (0.0, length, 0.0), (0.0, length - head_len, 0.0)
        base = (0.0, 0.0, 0.0)
        a, b, c, d = ((1, 0, 0), (0, 0, 1), (-1, 0, 0), (0, 0, -1))
    elif axis == "Z":
        tip, back = (0.0, 0.0, length), (0.0, 0.0, length - head_len)
        base = (0.0, 0.0, 0.0)
        a, b, c, d = ((1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0))
    else:
        tip, back = (length, 0.0, 0.0), (length - head_len, 0.0, 0.0)
        base = (0.0, 0.0, 0.0)
        a, b, c, d = ((0, 1, 0), (0, 0, 1), (0, -1, 0), (0, 0, -1))

    shaft = _beam(base, back, shaft_r)
    ring = []
    for off in (a, b, c, d):
        ring.append(tuple(off[k] * head_r for k in range(3)))
    verts = list(shaft[0]) + list(ring) + [tip]
    faces = list(shaft[1])
    o = len(shaft[0])
    faces += [(o, o + 1, o + 4), (o + 1, o + 2, o + 4),
              (o + 2, o + 3, o + 4), (o + 3, o, o + 4),
              (o, o + 3, o + 2), (o, o + 2, o + 1)]
    # fix winding of the pyramid base so it is a closed solid
    faces[-1], faces[-2] = (o, o + 2, o + 1), (o, o + 3, o + 2)
    return verts, faces


def _ring(radius, r, segments=24, plane="XZ"):
    """A closed circular frame — reads as a "swing the joint" target."""
    import math

    verts, faces = [], []
    for i in range(segments):
        a0 = 2 * math.pi * i / segments
        a1 = 2 * math.pi * (i + 1) / segments
        if plane == "XZ":
            p0 = (radius * math.cos(a0), 0.0, radius * math.sin(a0))
            p1 = (radius * math.cos(a1), 0.0, radius * math.sin(a1))
        else:
            p0 = (radius * math.cos(a0), radius * math.sin(a0), 0.0)
            p1 = (radius * math.cos(a1), radius * math.sin(a1), 0.0)
        verts += []
        bv, bf = _beam(p0, p1, r)
        off = len(verts)
        verts.extend(bv)
        faces.extend(tuple(i2 + off for i2 in f) for f in bf)
    return verts, faces


# ---------------------------------------------------------------------------
# widget definitions
# ---------------------------------------------------------------------------

def _move_widget():
    """A ring around the limb plus a short direction arrow: grab anywhere on it."""
    return _merge(
        _ring(0.46, 0.034, segments=20, plane="XZ"),
        _arrow(0.50, 0.048, 0.105, 0.17, axis="Y"),
    )


def _foot_widget():
    """A ring around the ankle plus a short post along the foot direction."""
    return _merge(
        _ring(0.46, 0.034, segments=20, plane="XZ"),
        _beam((0.0, -0.10, 0.0), (0.0, 0.42, 0.0), 0.036),
    )


def _root_widget():
    """A box frame with one arrow rising from its top face.

    IMPORTANT: a custom shape is drawn in BONE space, where +Y runs along the
    bone.  For CTRL_root the bone points straight up, so "up" in widget space
    is +Y, not +Z — using Z here lays the arrow on its side.

    Arrows are deliberately not run through the box on all three axes: drawn
    over a character they read as bars crossing the legs.  A single arrow says
    "this moves the whole figure" and stays out of the way.
    """
    return _cube_frame(1.0, 0.032)


def _swing_widget():
    """A small bead on a stem: a DRAG handle for the bend plane.

    Rotation is locked on these controls, so the shape must not suggest
    twisting.  A bead with a stem reads as "pull me sideways", which is exactly
    what moving the pole does.
    """
    bead = _ring(0.30, 0.055, segments=16, plane="XZ")
    stem = _beam((0.0, -0.55, 0.0), (0.0, -0.18, 0.0), 0.030)
    return _merge(bead, stem)


def _box_widget():
    """A plain frame box, for anything that wants a visible volume."""
    return _cube_frame(0.6, 0.06)


WIDGET_BUILDERS = {
    "root": _root_widget,
    "move": _move_widget,
    "foot": _foot_widget,
    "swing": _swing_widget,
    "box": _box_widget,
}


# ---------------------------------------------------------------------------
# object management
# ---------------------------------------------------------------------------

def widget_collection(create=True):
    """The hidden collection that owns the widget objects."""
    coll = bpy.data.collections.get(WIDGET_COLLECTION)
    if coll is None and create:
        coll = bpy.data.collections.new(WIDGET_COLLECTION)
        bpy.context.scene.collection.children.link(coll)
        # Rigify's own convention: hidden from viewport and render, and
        # excluded from the view layer.  Custom bone shapes still draw.
        coll.hide_viewport = True
        coll.hide_render = True
        _exclude_in_view_layer(coll)
    return coll


def _exclude_in_view_layer(coll):
    vl = bpy.context.view_layer
    stack = [vl.layer_collection]
    while stack:
        lc = stack.pop()
        if lc.collection is coll:
            lc.exclude = True
            return True
        stack.extend(lc.children)
    return False


def get_or_create_widget(name):
    """Return the widget object, building its mesh if needed."""
    obj_name = WIDGET_PREFIX + name
    coll = widget_collection()
    existing = bpy.data.objects.get(obj_name)
    if existing is not None and existing.type == "MESH":
        if coll is not None and coll not in existing.users_collection:
            coll.objects.link(existing)
        return existing

    verts, faces = WIDGET_BUILDERS[name]()
    mesh = bpy.data.meshes.new(obj_name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(obj_name, mesh)
    obj.hide_render = True
    obj.hide_select = True
    if coll is not None:
        coll.objects.link(obj)
    else:
        bpy.context.scene.collection.objects.link(obj)
    return obj


def clear_widgets():
    """Remove widget objects and their collection (used when re-widgeting)."""
    coll = bpy.data.collections.get(WIDGET_COLLECTION)
    for obj in list(bpy.data.objects):
        if obj.name.startswith(WIDGET_PREFIX):
            mesh = obj.data if obj.type == "MESH" else None
            bpy.data.objects.remove(obj, do_unlink=True)
            if mesh is not None and mesh.users == 0:
                bpy.data.meshes.remove(mesh)
    if coll is not None:
        bpy.data.collections.remove(coll)


# ---------------------------------------------------------------------------
# assignment
# ---------------------------------------------------------------------------

# control name -> (widget, size in metres at a 1.7 m character)
def widget_plan():
    """control -> (widget, size in metres, offset along the bone in metres).

    Sizes are given for a 1.7 m character and scaled from there.  The offset
    exists because CTRL_root sits on the floor: without one the box would be a
    cage around the feet rather than a handle on the body.
    """
    return {
        "CTRL_root": ("root", 0.46, 0.78),      # box centred on the pelvis
        "CTRL_hand.L": ("move", 0.30, 0.0),
        "CTRL_hand.R": ("move", 0.30, 0.0),
        "CTRL_foot.L": ("foot", 0.26, 0.02),
        "CTRL_foot.R": ("foot", 0.26, 0.02),
        "CTRL_elbow.L": ("swing", 0.15, 0.0),
        "CTRL_elbow.R": ("swing", 0.15, 0.0),
        "CTRL_knee.L": ("swing", 0.15, 0.0),
        "CTRL_knee.R": ("swing", 0.15, 0.0),
    }


def assign_widgets(arm, height, size_multiplier=1.0, verbose=False):
    """Give every control a custom shape, sized relative to the character.

    ``use_custom_shape_bone_size`` is switched off so the gizmo is a fixed
    physical size: a bone-length-relative widget makes a short control (a pole
    target) vanish, which is the opposite of what is wanted.
    """
    plan = widget_plan()
    scale_ref = height / 1.7
    assigned = {}
    for bone_name, (widget, size, offset) in plan.items():
        pb = arm.pose.bones.get(bone_name)
        if pb is None:
            continue
        obj = get_or_create_widget(widget)
        pb.custom_shape = obj
        pb.use_custom_shape_bone_size = False
        s = size * scale_ref * size_multiplier
        pb.custom_shape_scale_xyz = (s, s, s)
        # the offset is given along the bone's own Y axis, which is what
        # custom_shape_translation uses
        pb.custom_shape_translation = (0.0, offset * scale_ref * size_multiplier, 0.0)
        # always draw the control over the mesh: it is the click target
        try:
            pb.bone.show_wire = True
        except AttributeError:
            pass
        assigned[bone_name] = widget

    # draw controls over the mesh so they can always be clicked
    arm.show_in_front = True
    if verbose:
        print(f"  widgets: {len(assigned)} controls -> "
              f"{len(set(assigned.values()))} shapes in "
              f"'{WIDGET_COLLECTION}' (hidden collection)")
    return assigned


def widgeted_controls(arm):
    """Names of controls that currently have a custom shape."""
    return [pb.name for pb in arm.pose.bones if pb.custom_shape is not None]
