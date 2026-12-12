#!/usr/bin/env python3
"""Diagnose the FK -> IK snap: which joint moves, and why.

    Blender --background --factory-startup --python scripts/diag_snap.py -- \
        rigged.blend [outdir]

Reports, for each limb, the error at the end effector and at the middle joint
after a snap, in millimetres, plus what happened to the pole bone — because a
pole that cannot move cannot reproduce a bend plane.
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

LIMB_KEYS = {
    # target: (upper, lower, mid joint owner, is_leg)
    "CTRL_hand.L": ("upper_arm.L", "forearm.L", "forearm.L", False),
    "CTRL_hand.R": ("upper_arm.R", "forearm.R", "forearm.R", False),
    "CTRL_foot.L": ("thigh.L", "shin.L", "shin.L", True),
    "CTRL_foot.R": ("thigh.R", "shin.R", "shin.R", True),
}
POLE = {"CTRL_hand.L": "CTRL_elbow.L", "CTRL_hand.R": "CTRL_elbow.R",
        "CTRL_foot.L": "CTRL_knee.L", "CTRL_foot.R": "CTRL_knee.R"}


def main():
    argv = sys.argv
    argv = sys.argv[argv.index("--") + 1:] if "--" in argv else []
    if not argv:
        raise SystemExit("usage: diag_snap.py -- <rigged.blend> [outdir]")
    bpy.ops.wm.open_mainfile(filepath=argv[0])
    from autorig import blender_rig as BR

    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    h = float(arm.get("autorig_height", 1.7))
    fwd = Vector(arm.get("autorig_forward", (0, 1, 0))).normalized()
    side = Vector((0, 0, 1)).cross(fwd).normalized()

    def update():
        arm.update_tag()
        bpy.context.view_layer.update()

    def evalp(bone):
        ev = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
        M = ev.matrix_world
        pb = ev.pose.bones[bone]
        return M @ pb.head, M @ pb.tail

    def reset():
        for pb in arm.pose.bones:
            pb.matrix_basis = Matrix()
        update()

    def rotate_world(bone, axis, deg):
        pb = arm.pose.bones[bone]
        M = pb.matrix.copy()
        head = M.translation.copy()
        M = Matrix.Rotation(math.radians(deg), 4, Vector(axis).normalized()) @ M
        M.translation = head
        pb.matrix = M
        update()

    print(f"{'limb':14s} {'mode':8s} {'end err':>9} {'mid err':>9} "
          f"{'pole moved':>11}")
    for target, (upper, lower, mid_owner, is_leg) in LIMB_KEYS.items():
        s = 1.0 if target.endswith(".L") else -1.0
        pole = POLE[target]

        # --- FK -> IK ---------------------------------------------------
        reset()
        arm.pose.bones[target]["ik_fk"] = 0.0
        update()
        # a real FK pose: swing the limb and bend it, with some twist
        rotate_world(upper, side, -40.0 * s)
        rotate_world(upper, fwd, 25.0 * (1 if is_leg else -1))
        rotate_world(lower, side, 45.0 * s)
        before_end = evalp(mid_owner)[1]
        before_mid = evalp(mid_owner)[0]
        pole_before = evalp(pole)[0]

        BR.snap_ikfk(arm, target, to_ik=True)
        after_end = evalp(mid_owner)[1]
        after_mid = evalp(mid_owner)[0]
        pole_after = evalp(pole)[0]
        end_err = (after_end - before_end).length * 1000
        mid_err = (after_mid - before_mid).length * 1000
        pole_moved = (pole_after - pole_before).length * 1000
        print(f"{target:14s} {'fk->ik':8s} {end_err:8.2f}mm {mid_err:8.2f}mm "
              f"{pole_moved:10.2f}mm")

        # --- IK -> FK ---------------------------------------------------
        reset()
        arm.pose.bones[target]["ik_fk"] = 1.0
        update()
        pb = arm.pose.bones[target]
        M = pb.matrix.copy()
        M.translation += Vector((0.05 * h * s, 0.16 * h, -0.26 * h)) if not is_leg \
            else Vector((0.0, 0.14 * h, 0.20 * h))
        pb.matrix = M
        update()
        before_end = evalp(mid_owner)[1]
        before_mid = evalp(mid_owner)[0]
        BR.snap_ikfk(arm, target, to_ik=False)
        after_end = evalp(mid_owner)[1]
        after_mid = evalp(mid_owner)[0]
        print(f"{target:14s} {'ik->fk':8s} "
              f"{(after_end-before_end).length*1000:8.2f}mm "
              f"{(after_mid-before_mid).length*1000:8.2f}mm {'':10s}")

    reset()
    print("\npole_angle used by each IK constraint:")
    for target, (upper, lower, _m, _l) in LIMB_KEYS.items():
        con = arm.pose.bones[lower].constraints["IK"]
        print(f"  {lower:12s} pole_angle {math.degrees(con.pole_angle):+7.1f} deg"
              f"  pole_subtarget {con.pole_subtarget}")
    print("\npole travel constraint:")
    for target in LIMB_KEYS:
        pb = arm.pose.bones[POLE[target]]
        for c in pb.constraints:
            if c.type == "LIMIT_LOCATION":
                print(f"  {pb.name:14s} {c.owner_space} "
                      f"x[{c.min_x:+.3f},{c.max_x:+.3f}] "
                      f"y[{c.min_y:+.3f},{c.max_y:+.3f}] "
                      f"z[{c.min_z:+.3f},{c.max_z:+.3f}]")


if __name__ == "__main__":
    main()
