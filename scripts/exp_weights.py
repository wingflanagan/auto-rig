#!/usr/bin/env python3
"""A/B two skinning models on the same mesh, pose and camera.

    Blender --background --factory-startup --python scripts/exp_weights.py -- \
        rigged.blend outdir

Renders and measures "legacy" (the inverse-distance^4 model the add-on used) and
"envelope" (the model in ``autorig.blender_rig.compute_weights``) with the arm
rotated down 72 degrees in pure FK:

  strain    = deformed_length / rest_length - 1     (tears show up in the tens)
  drift mm  = absolute edge-length change, what the eye actually sees

Params for the new model can be overridden with EXP_CFG, e.g.
    EXP_CFG="reach=1.5,smooth_iterations=20"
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
import numpy as np
from mathutils import Matrix, Vector

CAM = {}


def weights_legacy(verts, edges, specs, hop_limit=1, smooth_iterations=6,
                   max_influences=4, power=4.0):
    """The model before this change, kept verbatim for comparison."""
    from autorig.blender_rig import _bone_graph_hops, _segment_distance
    names = [s["name"] for s in specs]
    n, b = len(verts), len(names)
    dist = np.empty((n, b))
    for i, s in enumerate(specs):
        dist[:, i] = _segment_distance(verts, s["head"], s["tail"], overshoot=0.0)
    nearest = np.argmin(dist, axis=1)
    hops = _bone_graph_hops(names, {s["name"]: s["parent"] for s in specs})
    allowed = hops[nearest] <= hop_limit
    w = np.where(allowed, 1.0 / np.power(np.maximum(dist, 1e-6), power), 0.0)

    def cap(m):
        drop = np.argpartition(-m, max_influences, axis=1)[:, max_influences:]
        np.put_along_axis(m, drop, 0.0, axis=1)
        return m

    w = cap(w)
    empty = w.sum(axis=1) <= 0
    if empty.any():
        w[empty, nearest[empty]] = 1.0
    w /= w.sum(axis=1, keepdims=True)
    a, c = edges[:, 0], edges[:, 1]
    deg = np.zeros(n)
    np.add.at(deg, a, 1)
    np.add.at(deg, c, 1)
    deg = np.maximum(deg, 1.0)
    for _ in range(smooth_iterations):
        acc = np.zeros_like(w)
        np.add.at(acc, a, w[c])
        np.add.at(acc, c, w[a])
        acc /= deg[:, None]
        w = 0.55 * w + 0.45 * acc
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    w = cap(w)
    return w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)


def main():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    if not argv:
        raise SystemExit("usage: exp_weights.py -- <rigged.blend> <outdir>")
    blend, outdir = argv[0], argv[1]
    bpy.ops.wm.open_mainfile(filepath=blend)
    os.makedirs(outdir, exist_ok=True)

    from autorig import blender_rig as BR

    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    body = max((o for o in bpy.data.objects if o.type == "MESH"),
               key=lambda o: len(o.data.vertices))
    h = float(arm.get("autorig_height", 1.7))
    fwd = Vector(arm.get("autorig_forward", (0, 1, 0))).normalized()

    specs = [{"name": b.name, "head": np.array(b.head_local, dtype=float),
              "tail": np.array(b.tail_local, dtype=float),
              "parent": BR.BONE_PARENTS.get(b.name)}
             for b in arm.data.bones if b.use_deform]
    names = [s["name"] for s in specs]

    me = body.data
    n = len(me.vertices)
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    verts = co.reshape(-1, 3)
    e = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", e)
    edges = e.reshape(-1, 2)
    l0 = np.linalg.norm(verts[edges[:, 0]] - verts[edges[:, 1]], axis=1)
    good = l0 > 2e-3

    cfg = {}
    for kv in (os.environ.get("EXP_CFG") or "").split(","):
        if "=" in kv:
            k, v = kv.split("=")
            cfg[k] = float(v) if "." in v else int(v)

    def posed():
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        ev = body.evaluated_get(dg)
        m = ev.to_mesh()
        c = np.empty(len(m.vertices) * 3)
        m.vertices.foreach_get("co", c)
        out = c.reshape(-1, 3).copy()
        ev.to_mesh_clear()
        return out

    def pose_arm(degrees):
        for s in ("L", "R"):
            arm.pose.bones[f"CTRL_hand.{s}"]["ik_fk"] = 0.0
        arm.update_tag()
        bpy.context.view_layer.update()
        for pb in arm.pose.bones:
            pb.matrix_basis = Matrix()
        arm.update_tag()
        bpy.context.view_layer.update()
        for s in ("L", "R"):
            pb = arm.pose.bones[f"upper_arm.{s}"]
            M = pb.matrix.copy()
            head = M.translation.copy()
            M = Matrix.Rotation(math.radians(degrees), 4, fwd) @ M
            M.translation = head
            pb.matrix = M
            arm.update_tag()
            bpy.context.view_layer.update()

    trials = [("legacy", lambda v, e_, s: weights_legacy(v, e_, s)),
              ("envelope", lambda v, e_, s: BR.compute_weights(v, s, edges=e_,
                                                               **cfg)[0])]
    print(f"mesh {n} verts, {len(edges)} edges, {len(specs)} bones, "
          f"cfg={cfg or 'defaults'}")
    for label, fn in trials:
        W = fn(verts, edges, specs)
        BR.apply_weights(body, W, names)
        pose_arm(72.0)
        P = posed()
        l1 = np.linalg.norm(P[edges[:, 0]] - P[edges[:, 1]], axis=1)
        strain = (l1[good] / l0[good]) - 1.0
        dmm = np.abs(l1 - l0) * 1000.0
        print(f"\n{label}")
        print(f"  strain  p50 {np.percentile(strain,50):+.3f} "
              f"p99 {np.percentile(strain,99):+.3f}  worst {strain.max():+.2f}")
        print(f"  torn > +60%: {int((strain > 0.6).sum()):5d}   "
              f"crushed < -60%: {int((strain < -0.6).sum()):5d}")
        print(f"  edge length change  p99 {np.percentile(dmm[good],99):.2f} mm  "
              f"p99.9 {np.percentile(dmm[good],99.9):.2f} mm  "
              f"max {dmm[good].max():.2f} mm")
        for deg in (40.0, 85.0):
            pose_arm(deg)
            for view in ("front", "outer", "quarter"):
                shot(arm, body, fwd, h, outdir, f"{label}_{int(deg)}_{view}", view)

    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix()
    arm.update_tag()
    bpy.context.view_layer.update()


def shot(arm, body, fwd, h, outdir, label, view):
    scene = bpy.context.scene
    try:
        scene.render.engine = "BLENDER_WORKBENCH"
    except TypeError:
        pass
    scene.render.resolution_x = 820
    scene.render.resolution_y = 820
    sh = scene.display.shading
    sh.light = "STUDIO"
    sh.color_type = "SINGLE"
    sh.show_shadows = True
    sh.show_cavity = True
    sh.cavity_type = "BOTH"
    sh.curvature_ridge_factor = 1.4
    sh.curvature_valley_factor = 1.4
    if "cam" not in CAM:
        from autorig.render import _bounds
        lo, hi = _bounds(body)
        size = max((hi - lo).x, (hi - lo).y, (hi - lo).z, 1e-3)
        cd = bpy.data.cameras.new("ExpCam")
        cd.type = "ORTHO"
        cam = bpy.data.objects.new("ExpCam", cd)
        scene.collection.objects.link(cam)
        scene.camera = cam
        CAM.update(cam=cam, cd=cd, size=size)
    cam, cd, size = CAM["cam"], CAM["cd"], CAM["size"]

    # the left shoulder, seen from straight ahead, from outside, from below
    joint = Vector(arm.matrix_world @ arm.pose.bones["upper_arm.L"].head)
    focus = joint + Vector((0, 0, -0.04 * h)) - fwd * 0.02
    side = Vector((0, 0, 1)).cross(fwd).normalized()
    if float(side.x) < 0:
        side = -side
    dirs = {"front": Vector(fwd),
            "outer": (Vector(fwd) * 0.30 + side).normalized(),
            "quarter": (Vector(fwd) * 0.75 + side * 0.65
                        + Vector((0, 0, -0.35))).normalized()}
    d = dirs[view]
    cd.ortho_scale = size * 0.24
    cam.location = focus + d * size * 3.0
    cam.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    scene.render.filepath = os.path.join(outdir, f"w_{label}.png")
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
