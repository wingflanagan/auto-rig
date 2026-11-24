#!/usr/bin/env python3
"""Render a rig in a few poses, so deformation can be judged by eye.

    Blender --background --factory-startup --python scripts/pose_test.py -- \
        rigged.blend outdir

Each pose is a checkpoint an animator would actually hit: arms down at the
sides, a deep knee bend, hands in front of the chest, and a spine twist.
"""

from __future__ import annotations

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import bpy
from mathutils import Matrix, Vector


def parse():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    if len(argv) < 2:
        raise SystemExit("usage: pose_test.py -- <rigged.blend> <outdir>")
    return argv[0], argv[1]


def main():
    blend, outdir = parse()
    bpy.ops.wm.open_mainfile(filepath=blend)
    os.makedirs(outdir, exist_ok=True)

    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    body = max((o for o in bpy.data.objects if o.type == "MESH"),
               key=lambda o: len(o.data.vertices))
    scene = bpy.context.scene
    try:
        scene.render.engine = "BLENDER_WORKBENCH"
    except TypeError:
        pass
    scene.render.resolution_x = 760
    scene.render.resolution_y = 940
    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.color_type = "SINGLE"
    shading.show_shadows = True

    from autorig.render import _bounds
    lo, hi = _bounds(body)
    centre = (lo + hi) * 0.5
    size = max((hi - lo).x, (hi - lo).y, (hi - lo).z, 1e-3)

    cam_data = bpy.data.cameras.new("PoseCam")
    cam_data.type = "ORTHO"
    cam = bpy.data.objects.new("PoseCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    def shot(name, direction=(0, 1, 0), scale=1.2, target=None):
        d = Vector(direction).normalized()
        cam_data.ortho_scale = size * scale
        cam.location = (target or centre) + d * size * 3.0
        cam.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
        scene.render.filepath = os.path.join(outdir, f"{name}.png")
        bpy.ops.render.render(write_still=True)
        print("  shot", scene.render.filepath)

    def move(bone, delta):
        pb = arm.pose.bones[bone]
        m = pb.matrix.copy()
        m.translation += Vector(delta)
        pb.matrix = m
        bpy.context.view_layer.update()

    def place(bone, world_target):
        pb = arm.pose.bones[bone]
        m = pb.matrix.copy()
        m.translation = arm.matrix_world.inverted() @ Vector(world_target)
        pb.matrix = m
        bpy.context.view_layer.update()

    def rotate(bone, axis, degrees):
        pb = arm.pose.bones[bone]
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (pb.rotation_quaternion
                                  @ Matrix.Rotation(math.radians(degrees), 4, axis)
                                  .to_quaternion())
        bpy.context.view_layer.update()

    def reset_pose():
        for pb in arm.pose.bones:
            pb.matrix_basis = Matrix()
        bpy.context.view_layer.update()

    h = float(arm.get("autorig_height", 1.7))
    fwd = Vector(arm.get("autorig_forward", (0, 1, 0))).normalized()
    side = Vector((0, 0, 1)).cross(fwd).normalized()

    shot("00_rest", tuple(fwd))
    shot("00_rest_side", tuple(side))

    # 1. arms down at the sides
    for s, sign in (("L", 1.0), ("R", -1.0)):
        start = arm.matrix_world @ arm.pose.bones[f"CTRL_hand.{s}"].head
        place(f"CTRL_hand.{s}",
              start + side * (0.07 * h * sign) + fwd * (0.05 * h)
              + Vector((0, 0, -0.52 * h)))
    shot("01_arms_down", tuple(fwd))
    shot("01_arms_down_3q", tuple((fwd + side * 0.8).normalized()))

    # 2. deep knee bend with the feet planted
    reset_pose()
    move("CTRL_root", (0, 0, -0.30 * h))
    for s in ("L", "R"):
        move(f"CTRL_foot.{s}", (0, 0, 0.30 * h))
    shot("02_squat_3q", tuple((fwd + side * 0.7).normalized()), 1.0)
    shot("02_squat_side", tuple(side), 1.0)

    # 3. hands in front of the chest: elbows must bend backward
    reset_pose()
    for s, sign in (("L", 1.0), ("R", -1.0)):
        start = arm.matrix_world @ arm.pose.bones[f"CTRL_hand.{s}"].head
        place(f"CTRL_hand.{s}",
              start + fwd * (0.30 * h) - side * (sign * 0.26 * h)
              + Vector((0, 0, -0.10 * h)))
    focus = centre + Vector((0, 0, 0.25 * h))
    shot("03_hands_front", tuple(fwd), 1.5, target=focus)
    shot("03_hands_front_top", (0, 0, 1), 1.6, target=focus)

    # 4. spine twist + head turn
    reset_pose()
    up_axis = "Y" if abs(fwd.y) > 0.5 else "X"
    for bone, deg in (("spine1", 22), ("chest", 20), ("neck", 12), ("head", 8)):
        rotate(bone, up_axis, deg)
    shot("04_twist", tuple(fwd))
    print("done: 9 poses in", outdir)


if __name__ == "__main__":
    main()
