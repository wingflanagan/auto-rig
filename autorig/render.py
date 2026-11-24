"""Preview renders, so a rig can be judged by eye as well as by numbers.

Only imported inside Blender.
"""

from __future__ import annotations

import os

import bpy
from mathutils import Vector


def _bounds(obj):
    lo = [min((obj.matrix_world @ Vector(c))[i] for c in obj.bound_box) for i in range(3)]
    hi = [max((obj.matrix_world @ Vector(c))[i] for c in obj.bound_box) for i in range(3)]
    return Vector(lo), Vector(hi)


def render_views(outdir, objs, views=(("front", (0, -1, 0)), ("back", (0, 1, 0)),
                                      ("left", (-1, 0, 0)), ("right", (1, 0, 0))),
                 resolution=(640, 900), engine="BLENDER_WORKBENCH"):
    """Render orthographic views of the object(s) into ``outdir``.

    Directions are where the camera stands, relative to the model, in Blender
    axes.  The character's own facing is whatever it was rigged from; these are
    just four consistent sides.
    """
    if isinstance(objs, bpy.types.Object):
        objs = [objs]
    os.makedirs(outdir, exist_ok=True)

    scene = bpy.context.scene
    try:
        scene.render.engine = engine
    except TypeError:
        pass
    scene.render.resolution_x, scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False

    lo = Vector((min(_bounds(o)[0].x for o in objs),
                 min(_bounds(o)[0].y for o in objs),
                 min(_bounds(o)[0].z for o in objs)))
    hi = Vector((max(_bounds(o)[1].x for o in objs),
                 max(_bounds(o)[1].y for o in objs),
                 max(_bounds(o)[1].z for o in objs)))
    centre = (lo + hi) * 0.5
    size = max((hi - lo).x, (hi - lo).y, (hi - lo).z, 1e-3)

    cam_data = bpy.data.cameras.new("AutoRigCamera")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = size * 1.15
    cam = bpy.data.objects.new("AutoRigCamera", cam_data)
    scene.collection.objects.link(cam)
    previous_camera = scene.camera
    scene.camera = cam

    written = []
    for name, direction in views:
        d = Vector(direction).normalized()
        cam.location = centre + d * size * 3.0
        cam.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
        path = os.path.join(outdir, f"{name}.png")
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        written.append(path)
        print(f"  rendered {path}")

    scene.camera = previous_camera
    return written
