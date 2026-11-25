"""Blender-side tests: build a real humanoid mesh, rig it, check the result.

Runs inside Blender via tests/run_tests.py.  The meshes here are built from
primitives with known joint positions, so every assertion has ground truth —
these tests do not depend on any external asset.
"""

from __future__ import annotations

import math

import bpy
import numpy as np
from mathutils import Vector

from synthetic_humanoid import P

H = 1.7


def to_blender(p):
    """canonical (x=left, y=up, z=forward) -> Blender (x, y=-forward, z=up)."""
    return Vector((float(p[0]), -float(p[2]), float(p[1])))


# ---------------------------------------------------------------------------
# scene / mesh helpers
# ---------------------------------------------------------------------------

def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _align_z(direction):
    return Vector((0, 0, 1)).rotation_difference(Vector(direction).normalized())


def add_cylinder(p0, p1, r0, r1, name="cyl", segments=20, s=H, rings=12):
    """A tapered tube from p0 to p1 with geometry all along its length.

    Built directly rather than with primitive_cone_add: that primitive creates
    only the two end rings, so the "cylinder" is a hollow tube with no surface
    in between.  A mesh like that cannot represent a leg, and slice statistics
    taken from it are meaningless — which is how a fixture artefact once looked
    like an ankle bug.
    """
    a = to_blender(p0) * s
    b = to_blender(p1) * s
    axis = b - a
    length = axis.length
    if length < 1e-9:
        length = 1e-6
    n = axis / length
    helper = Vector((0, 0, 1)) if abs(n.z) < 0.9 else Vector((1, 0, 0))
    u = n.cross(helper).normalized()
    v = n.cross(u).normalized()

    verts, faces = [], []
    for i in range(rings + 1):
        t = i / rings
        centre = a + axis * t
        r = r0 * s + (r1 * s - r0 * s) * t
        for k in range(segments):
            th = 2 * math.pi * k / segments
            verts.append(centre + (u * math.cos(th) + v * math.sin(th)) * r)
    for i in range(rings):
        for k in range(segments):
            k2 = (k + 1) % segments
            i0, i1 = i * segments, (i + 1) * segments
            faces.append((i0 + k, i0 + k2, i1 + k2, i1 + k))
    # caps
    faces.append(tuple(range(segments - 1, -1, -1)))
    base = rings * segments
    faces.append(tuple(base + k for k in range(segments)))

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(p) for p in verts], [], faces)
    mesh.update()
    ob = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def add_sphere(centre, r, name="sph", segments=24, rings=16, s=H):
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=segments, ring_count=rings, radius=r * s,
        location=to_blender(centre) * s)
    ob = bpy.context.object
    ob.name = name
    return ob


def add_box(lo, hi, name="box", s=H):
    lo_b, hi_b = to_blender(lo) * s, to_blender(hi) * s
    lo_v = Vector((min(lo_b.x, hi_b.x), min(lo_b.y, hi_b.y), min(lo_b.z, hi_b.z)))
    hi_v = Vector((max(lo_b.x, hi_b.x), max(lo_b.y, hi_b.y), max(lo_b.z, hi_b.z)))
    centre = (lo_v + hi_v) * 0.5
    size = hi_v - lo_v
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=centre)
    ob = bpy.context.object
    ob.scale = (size.x, size.y, size.z)
    ob.name = name
    return ob


def join(objs, name="Body"):
    for ob in bpy.context.scene.objects:
        ob.select_set(False)
    for ob in objs:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    body = bpy.context.object
    body.name = name
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    bpy.ops.object.shade_smooth()
    return body


def make_humanoid_object(height=H, name="Body", drop_arm=False,
                         knee_bow=0.0, knee_bend=0.0):
    """A primitive-built T-pose humanoid in Blender coords, plus true joints.

    Every dimension is expressed in proportions of height and multiplied by
    ``height`` exactly once, so the mesh is 1:1 with its ground-truth joints.
    """
    reset_scene()
    s = float(height)
    parts, gt = [], {}

    parts.append(add_cylinder((0, P["hip_y"], 0), (0, 0.70, 0),
                              P["waist_r"], P["waist_r"] * 1.02, "torso_low", s=s))
    parts.append(add_cylinder((0, 0.70, 0), (0, P["neck_y"], 0),
                              P["waist_r"] * 1.02, P["chest_r"], "torso_up", s=s))
    parts.append(add_sphere((0, 0.795, 0), P["chest_r"] * 0.99, "shoulders", s=s))
    parts.append(add_cylinder((0, P["neck_y"], 0), (0, 0.90, 0),
                              P["neck_r"], P["neck_r"], "neck", s=s))
    parts.append(add_sphere((0, P["head_y"], 0.004), P["head_r"], "head", s=s))

    gt["pelvis"] = (0, P["hip_y"], 0)
    gt["spine"] = (0, 0.61, 0)
    gt["spine1"] = (0, 0.70, 0)
    gt["chest"] = (0, 0.79, 0)
    gt["neck"] = (0, P["neck_y"], 0)
    gt["head"] = (0, 0.90, 0)
    gt["head_end"] = (0, P["head_y"] + P["head_r"], 0)

    for side, sg in (("L", 1.0), ("R", -1.0)):
        y = P["shoulder_y"]
        gt[f"clavicle.{side}"] = (sg * 0.055, 0.795, 0)
        gt[f"shoulder.{side}"] = (sg * P["shoulder_x"], y, 0)
        gt[f"elbow.{side}"] = (sg * P["elbow_x"], y, 0)
        gt[f"wrist.{side}"] = (sg * P["wrist_x"], y, 0)
        gt[f"hand_end.{side}"] = (sg * P["tip_x"], y, 0)
        if drop_arm and side == "L":
            continue
        parts.append(add_cylinder((sg * P["shoulder_x"], y, 0),
                                  (sg * P["elbow_x"], y, 0),
                                  P["arm_r"], P["elbow_r"], f"upperarm_{side}", s=s))
        parts.append(add_cylinder((sg * P["elbow_x"], y, 0),
                                  (sg * P["wrist_x"], y, 0),
                                  P["elbow_r"], P["wrist_r"], f"forearm_{side}", s=s))
        parts.append(add_box((sg * P["wrist_x"], y - 0.030, -0.020),
                             (sg * P["tip_x"], y + 0.030, 0.020),
                             f"hand_{side}", s=s))

    for side, sg in (("L", 1.0), ("R", -1.0)):
        hx = sg * P["hip_x"]
        kx = hx + sg * knee_bow          # lateral bow, like a real knee
        kz = knee_bend                   # forward bend of the knee
        gt[f"hip.{side}"] = (hx, P["hip_y"], 0)
        gt[f"knee.{side}"] = (kx, P["knee_y"], kz)
        gt[f"ankle.{side}"] = (hx, P["ankle_y"], 0)
        gt[f"ball.{side}"] = (hx, 0.012, 0.070)
        gt[f"toe_end.{side}"] = (hx, 0.010, P["foot_front"])
        parts.append(add_cylinder((hx, P["hip_y"], 0), (kx, P["knee_y"], kz),
                                  P["thigh_r"], P["thigh_r"] * 0.82,
                                  f"thigh_{side}", s=s))
        parts.append(add_cylinder((kx, P["knee_y"], kz), (hx, P["ankle_y"], 0),
                                  P["shin_r"] * 1.05, P["shin_r"], f"shin_{side}", s=s))
        r = P["foot_r"] * 0.8
        parts.append(add_box((hx - r, 0.0, -P["foot_back"]),
                             (hx + r, P["ankle_y"] * 1.2, P["foot_front"]),
                             f"foot_{side}", s=s))

    body = join(parts, name)
    gt = {k: (v[0] * s, v[1] * s, v[2] * s) for k, v in gt.items()}
    return body, gt


def rig(body, **kw):
    import autorig
    kw.setdefault("verbose", False)
    return autorig.rig([body], **kw)



# A T-pose limb is fully extended, and IK with stretch off cannot reach past the
# chain length, so a test must SHORTEN the reach to force a bend.
JOINT_TO_BONE = {
    "pelvis": ("pelvis", "head"), "chest": ("chest", "head"),
    "neck": ("neck", "head"), "head": ("head", "head"),
    "shoulder.L": ("upper_arm.L", "head"), "elbow.R": ("forearm.R", "head"),
    "wrist.L": ("hand.L", "head"), "hip.L": ("thigh.L", "head"),
    "knee.R": ("shin.R", "head"), "ankle.L": ("foot.L", "head"),
    "shoulder.R": ("upper_arm.R", "head"),
}


def pull_in(arm, spec, fraction=0.35, side_push=0.0):
    """Move an IK control toward its chain root, which forces the joint to bend."""
    from autorig.blender_rig import _set_world
    pb = arm.pose.bones[spec["target"]]
    rest = arm.matrix_world @ pb.head
    root = arm.matrix_world @ arm.pose.bones[spec["upper"]].head
    inward = (root - rest)
    chain = inward.length
    target = rest + inward.normalized() * (fraction * chain)
    if side_push:
        fwd = Vector(arm["autorig_forward"]).normalized()
        target = target + fwd.cross(inward.normalized()) * (side_push * chain)
    _set_world(arm, spec["target"], target)
    bpy.context.view_layer.update()
    return rest


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

def test_rigs_a_synthetic_humanoid():
    body, _ = make_humanoid_object()
    rep = rig(body)
    assert rep["ok"], rep.get("validation", {}).get("problems")
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    assert len([b for b in arm.data.bones if b.use_deform]) == 22
    controls = [b.name for b in arm.data.bones if b.name.startswith("CTRL_")]
    assert "CTRL_root" in controls and "CTRL_hand.L" in controls
    assert "CTRL_knee.R" in controls
    n = rep["validation"]["numbers"]
    assert n["unweighted_vertices"] == 0, n
    assert n["vertices_over_4_influences"] == 0, n
    return (f"{n['vertices']} verts, {rep['landmarks']['measured_joints']} joints "
            f"measured, {len(controls)} controls")


def test_joint_positions_match_ground_truth():
    body, gt = make_humanoid_object()
    rig(body)
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    worst, worst_name = 0.0, ""
    for name in ("pelvis", "chest", "neck", "head", "shoulder.L", "elbow.R",
                 "wrist.L", "hip.L", "knee.R", "ankle.L", "shoulder.R"):
        bone_name, end = JOINT_TO_BONE[name]
        bone = arm.data.bones[bone_name]
        got = arm.matrix_world @ (bone.head_local if end == "head" else bone.tail_local)
        want = to_blender(gt[name])
        err = (got - want).length / H
        if err > worst:
            worst, worst_name = err, name
    assert worst < 0.05, f"{worst_name} off by {worst * 100:.1f}% of height"
    return f"worst bone {worst_name} {worst * 100:.1f}% of height"


def test_ik_drives_and_fk_releases():
    body, _ = make_humanoid_object()
    rig(body)
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    from autorig.blender_rig import _eval_pose, _set_world

    from autorig.blender_rig import LIMBS
    spec = LIMBS["L"]
    pb = arm.pose.bones["CTRL_hand.L"]
    rest = arm.matrix_world @ pb.head
    root = arm.matrix_world @ arm.pose.bones["upper_arm.L"].head
    target = rest + (root - rest).normalized() * (0.35 * (root - rest).length)
    pb["ik_fk"] = 1.0
    arm.update_tag()
    _set_world(arm, "CTRL_hand.L", target)
    bpy.context.view_layer.update()
    ev = _eval_pose(arm)
    reached = (ev.matrix_world @ ev.pose.bones["forearm.L"].tail
               - (ev.matrix_world @ ev.pose.bones["CTRL_hand.L"].head)).length
    assert reached < 0.01, f"IK did not reach: {reached * 100:.1f} cm"

    pb["ik_fk"] = 0.0
    arm.update_tag()
    bpy.context.view_layer.update()
    ev = _eval_pose(arm)
    released = (ev.matrix_world @ ev.pose.bones["forearm.L"].tail
                - (ev.matrix_world @ ev.pose.bones["CTRL_hand.L"].head)).length
    assert released > 0.05, f"FK did not release the chain: {released * 100:.1f} cm"
    return f"IK {reached * 1000:.1f} mm, FK releases {released * 100:.0f} cm"


def test_elbows_bend_back_and_knees_bend_forward():
    """REGRESSION: knees bowed backward and the IK faithfully followed.

    The original test nudged each IK control sideways as well as inward, which
    forces the bend into the pole plane and hides the problem.  An animator
    dragging a foot straight up toward the hip does not do that, so this test
    now pulls straight along the chain and checks the direction at several
    depths.  It is what the user was actually doing when the knees went wrong.
    """
    body, _ = make_humanoid_object()
    rep = rig(body)
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    from autorig.blender_rig import _mid_offset, _set_world, LIMBS, LEGS

    fwd = Vector(arm["autorig_forward"]).normalized()
    for group, label, sign in ((LIMBS, "elbow", -1.0), (LEGS, "knee", 1.0)):
        for side, spec in group.items():
            pb = arm.pose.bones[spec["target"]]
            rest = arm.matrix_world @ pb.head
            root = arm.matrix_world @ arm.pose.bones[spec["upper"]].head
            inward = root - rest
            for frac in (0.25, 0.45, 0.65):
                _set_world(arm, spec["target"], rest + inward * frac)
                bpy.context.view_layer.update()
                off = _mid_offset(arm, spec)
                assert off.length > 1e-4, f"{label}.{side} did not bend at {frac}"
                d = off.normalized().dot(fwd)
                assert d * sign > 0.15, (
                    f"{label}.{side} bends the wrong way when pulled straight "
                    f"to {frac:.0%} (dot facing {d:+.2f}, want sign {sign:+.0f})")
            _set_world(arm, spec["target"], rest)
            bpy.context.view_layer.update()
    return "straight pull: elbows back, knees forward at 25/45/65%"


def test_rest_pose_hinges_point_the_right_way():
    """The joint bow itself must be anatomically correct, before any posing.

    On the real asset the ankle landmark sat ~8 cm forward because the ankle's
    cross-section centroid includes the whole foot; that skewed the hip->ankle
    chord until the knee appeared to bow backwards.  Checking the bow at rest
    catches the cause rather than the symptom.
    """
    body, gt = make_humanoid_object()
    rep = rig(body)
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    fwd = Vector(arm["autorig_forward"]).normalized()
    for base, sign, root_bone, mid_bone in (
            ("knee", 1.0, "thigh", "shin"),
            ("elbow", -1.0, "upper_arm", "forearm")):
        for side in ("L", "R"):
            b = arm.data.bones
            root = arm.matrix_world @ b[f"{root_bone}.{side}"].head_local
            mid = arm.matrix_world @ b[f"{mid_bone}.{side}"].head_local
            end = arm.matrix_world @ b[f"{mid_bone}.{side}"].tail_local
            chord = end - root
            cn = chord / max(chord.length, 1e-9)
            off = mid - (root + cn * float((mid - root).dot(cn)))
            d = off.normalized().dot(fwd)
            assert d * sign > 0.05, (
                f"{base}.{side} bows the wrong way at rest "
                f"(dot facing {d:+.2f}, want sign {sign:+.0f})")
    return "knees bow forward, elbows bow back at rest"


def test_foot_does_not_drag_the_ankle_forward():
    """A foot that sticks out forward must not move the ankle with it."""
    body, gt = make_humanoid_object()
    rep = rig(body)
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    for side in ("L", "R"):
        want = to_blender(gt[f"ankle.{side}"])
        got = arm.matrix_world @ arm.data.bones[f"foot.{side}"].head_local
        depth_err = abs((got - want).dot(Vector((0, 1, 0))))
        assert depth_err < 0.035, (
            f"ankle.{side} is {depth_err * 100:.1f} cm off in depth — the foot "
            "geometry pulled the joint out of the leg")
    return "ankle depth within 3.5 cm of truth"


def test_rerigging_replaces_instead_of_duplicating():
    body, _ = make_humanoid_object()
    rig(body)
    rig(body)
    arms = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    assert len(arms) == 1, f"{len(arms)} armatures after rigging twice"
    assert len(body.vertex_groups) == 22, len(body.vertex_groups)
    mods = [m for m in body.modifiers if m.type == "ARMATURE"]
    assert len(mods) == 1, f"{len(mods)} armature modifiers"
    return "one armature, 22 groups, one modifier"


def test_janky_mesh_still_rigs():
    """Duplicate verts, stray crumbs and zero-area faces must not stop it."""
    body, _ = make_humanoid_object()
    me = body.data
    n = len(me.vertices)
    rng = np.random.default_rng(4)
    me.vertices.add(80)
    for i in range(n, n + 80):
        src = me.vertices[int(rng.integers(0, n))].co
        me.vertices[i].co = src + Vector(tuple(rng.normal(0, 0.9, 3)))
    me.update()
    rep = rig(body)
    assert rep["ok"], rep.get("validation", {}).get("problems")
    n_val = rep["validation"]["numbers"]
    assert n_val["unweighted_vertices"] == 0
    return f"80 stray verts, dropped {rep['landmarks']['dropped_stray_vertices']}"


def test_two_objects_share_one_rig():
    body, _ = make_humanoid_object()
    # a second garment shell offset slightly outward
    dup = body.copy()
    dup.data = body.data.copy()
    dup.name = "Coat"
    bpy.context.scene.collection.objects.link(dup)
    import autorig
    rep = autorig.rig([body, dup], verbose=False)
    assert rep["ok"], rep.get("validation", {}).get("problems")
    arms = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    assert len(arms) == 1
    for ob in (body, dup):
        assert any(m.type == "ARMATURE" for m in ob.modifiers), ob.name
        assert len(ob.vertex_groups) == 22, (ob.name, len(ob.vertex_groups))
    return "both meshes skinned to one armature"


def test_missing_arm_degrades_gracefully():
    body, _ = make_humanoid_object(drop_arm=True)
    rep = rig(body)
    problems = (rep.get("validation") or {}).get("problems") or []
    assert not any("IK misses" in p for p in problems), problems
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    assert "upper_arm.L" in arm.data.bones
    assert any("arm L" in w for w in rep["landmarks"]["warnings"]), \
        rep["landmarks"]["warnings"]
    return "left arm synthesised and flagged"


def test_align_to_blender_convention():
    body, _ = make_humanoid_object()
    # rotate the whole character 90 degrees so it faces +X
    bpy.context.view_layer.objects.active = body
    body.rotation_euler[2] = math.radians(90)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
    rep = rig(body, align=True)
    assert rep["ok"], rep.get("validation", {}).get("problems")
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    fwd = Vector(arm["autorig_forward"]).normalized()
    assert fwd.y < -0.9, f"not facing -Y after align: {tuple(round(v, 2) for v in fwd)}"
    # feet on the floor
    dg = bpy.context.evaluated_depsgraph_get()
    ev = body.evaluated_get(dg)
    zs = [(body.matrix_world @ v.co).z for v in ev.data.vertices]
    assert abs(min(zs)) < 0.01, f"feet {min(zs):.3f} m off the floor"
    return f"facing {tuple(round(v, 2) for v in fwd)}, feet at {min(zs):.4f}"


def test_addon_register_and_unregister():
    import autorig
    import autorig.ui as ui
    ui.unregister() if hasattr(bpy.types.Scene, "autorig") else None
    autorig.register()
    assert hasattr(bpy.types.Scene, "autorig")
    assert hasattr(bpy.types, "AUTORIG_OT_rig") or "autorig.rig" in dir(bpy.ops)
    autorig.unregister()
    assert not hasattr(bpy.types.Scene, "autorig")
    return "registers and unregisters cleanly"


def test_operator_rigs_from_the_panel():
    body, _ = make_humanoid_object()
    import autorig
    autorig.register()
    try:
        for ob in bpy.context.scene.objects:
            ob.select_set(ob is body)
        bpy.context.view_layer.objects.active = body
        bpy.context.scene.autorig.armature_name = "TestRig"
        res = bpy.ops.autorig.rig()
        assert res == {"FINISHED"}, res
        assert "TestRig" in bpy.data.objects
        import autorig.ui as _ui
        rep = _ui._report(bpy.context)
        assert rep, "the operator stored no report for the panel"
        assert rep.get("ok"), rep.get("validation", {}).get("problems")
        # the panel's IK/FK buttons switch the limb
        res = bpy.ops.autorig.ik_fk(limb="CTRL_hand.L", value=0.0)
        assert res == {"FINISHED"}, res
        assert bpy.context.scene.objects["TestRig"].pose.bones["CTRL_hand.L"]["ik_fk"] == 0.0
    finally:
        autorig.unregister()
    return "operator + IK/FK button work"


def test_junk_vertices_with_topology_are_ignored():
    """Disconnected crumbs on a real (faced) mesh must not move the joints."""
    body, gt = make_humanoid_object()
    before = None
    import autorig
    rep0 = autorig.rig([body], verbose=False)
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    before = {b.name: (arm.matrix_world @ b.head_local).copy()
              for b in arm.data.bones}

    # rebuild the same character and add a cluster of stray vertices behind it
    body, gt = make_humanoid_object()
    me = body.data
    n = len(me.vertices)
    rng = np.random.default_rng(7)
    me.vertices.add(60)
    for i in range(n, n + 60):
        me.vertices[i].co = Vector((rng.normal(0, 0.25),
                                    -1.2 + rng.normal(0, 0.25),
                                    1.0 + rng.normal(0, 0.25)))
    me.update()
    rep = autorig.rig([body], verbose=False)
    assert rep["ok"], rep.get("validation", {}).get("problems")
    assert rep["landmarks"]["dropped_stray_vertices"] == 60,         rep["landmarks"]["dropped_stray_vertices"]
    arm = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"][0]
    worst = 0.0
    for name, pos in before.items():
        if name in arm.data.bones:
            d = ((arm.matrix_world @ arm.data.bones[name].head_local) - pos).length
            worst = max(worst, d)
    assert worst < 0.005, f"joints moved {worst * 1000:.1f} mm because of junk"
    return f"60 crumbs dropped, joints moved {worst * 1000:.2f} mm"


# ---------------------------------------------------------------------------
# regression: the rig must not deform the mesh at rest
# ---------------------------------------------------------------------------

def _rest_drift(body, sample=4000):
    """Largest displacement between the source mesh and the bound mesh at rest."""
    n = len(body.data.vertices)
    idx = np.linspace(0, n - 1, min(sample, n)).astype(int)
    base = np.empty(n * 3, dtype=np.float64)
    body.data.vertices.foreach_get("co", base)
    base = base.reshape(-1, 3)[idx]
    ev = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    cur = np.empty(len(ev.data.vertices) * 3, dtype=np.float64)
    ev.data.vertices.foreach_get("co", cur)
    return float(np.abs(cur.reshape(-1, 3)[idx] - base).max())


def test_rest_pose_does_not_deform_the_mesh():
    """REGRESSION: IK constraints used to twist the limbs ~180 degrees at rest.

    The mesh was shipped deformed by up to 257 mm before the animator touched
    anything: the IK solver picked the mirrored branch of the chain, so the
    thighs and shins were twisted about their own axes while the feet stayed
    upright, and the difference was absorbed as shearing across the ankle,
    knee and waist.  Visually the limbs still read as limbs, which is why it
    was reported as "distorted in the waist and ankles" rather than as a
    broken rig.

    The fix is that the pole angle is chosen to make IK a no-op at rest.  This
    test is the guard: it fails loudly if any future change reintroduces a
    twisted rest pose.
    """
    body, _ = make_humanoid_object()
    rep = rig(body)
    assert rep["ok"], (rep.get("validation") or {}).get("problems")
    drift = _rest_drift(body)
    assert drift < 0.002, f"mesh is {drift * 1000:.1f} mm off at rest"

    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    ev = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
    worst = (0.0, "")
    for pb in ev.pose.bones:
        if not pb.bone.use_deform:
            continue
        rot = np.array(pb.matrix_channel)[:3, :3]
        ang = np.degrees(np.arccos(np.clip((np.trace(rot) - 1) / 2, -1, 1)))
        if ang > worst[0]:
            worst = (ang, pb.name)
    assert worst[0] < 2.0, f"{worst[1]} twisted {worst[0]:.1f} deg at rest"
    return f"rest drift {drift * 1000:.3f} mm, worst bone twist {worst[0]:.2f} deg"


def test_rest_pose_holds_with_bowed_knees():
    """A knee that bows off the frontal plane must still bind without a twist.

    This is the case that broke the first fix: when the pole was placed by
    "which way the character faces" instead of by the limb's actual bend, no
    pole angle could reproduce the rest pose and the solver twisted the leg.
    """
    body, _ = make_humanoid_object(knee_bow=0.022, knee_bend=0.010)
    rep = rig(body)
    assert rep["ok"], (rep.get("validation") or {}).get("problems")
    drift = _rest_drift(body)
    assert drift < 0.002, f"mesh is {drift * 1000:.1f} mm off at rest"
    return f"bowed knees, rest drift {drift * 1000:.3f} mm"


def test_rest_pose_holds_on_unevenly_sampled_mesh():
    """Density must not affect rest preservation either."""
    body, _ = make_humanoid_object()
    me = body.data
    rng = np.random.default_rng(11)
    n = len(me.vertices)
    keep = rng.random(n) < 0.55
    co = np.empty(n * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    me.vertices.add(int((~keep).sum()))
    for i, idx in enumerate(np.where(~keep)[0]):
        me.vertices[n + i].co = Vector(co[idx])
    me.update()
    rep = rig(body)
    assert rep["ok"], (rep.get("validation") or {}).get("problems")
    drift = _rest_drift(body)
    assert drift < 0.002, f"mesh is {drift * 1000:.1f} mm off at rest"
    return f"duplicated verts, rest drift {drift * 1000:.3f} mm"


# ---------------------------------------------------------------------------
# control gizmos
# ---------------------------------------------------------------------------

def _find_layer_collection(coll):
    stack = [bpy.context.view_layer.layer_collection]
    while stack:
        lc = stack.pop()
        if lc.collection is coll:
            return lc
        stack.extend(lc.children)
    return None


def test_every_control_has_a_gizmo():
    """Each control must carry a custom shape, or it is a bare bone again.

    Bare bones are the reason the rig was hard to pose: they are thin, they sit
    inside the mesh, and there is nothing obvious to click.  A custom shape is
    what makes a control visible and grabbable.
    """
    body, _ = make_humanoid_object()
    rep = rig(body)
    assert rep["ok"], (rep.get("validation") or {}).get("problems")
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    controls = [b.name for b in arm.data.bones if b.name.startswith("CTRL_")]
    assert len(controls) == 9, controls
    for name in controls:
        pb = arm.pose.bones[name]
        assert pb.custom_shape is not None, f"{name} has no custom shape"
        assert pb.use_custom_shape_bone_size is False, \
            f"{name} scales its gizmo by bone length (pole targets would vanish)"
        assert pb.custom_shape_scale_xyz[0] > 0.02, \
            f"{name} gizmo is too small to click ({pb.custom_shape_scale_xyz[0]:.3f})"
    assert arm.show_in_front is True, "controls must draw over the mesh to be clickable"
    return f"{len(controls)} controls with gizmos, drawn in front"


def test_gizmo_objects_are_hidden_but_present():
    """Widget objects must not clutter the scene, the outliner or a render."""
    body, _ = make_humanoid_object()
    rig(body)
    coll = bpy.data.collections.get("AUTORIG_Widgets")
    assert coll is not None, "widget collection missing"
    assert coll.hide_viewport and coll.hide_render, "widget collection not hidden"
    lc = _find_layer_collection(coll)
    assert lc is not None and lc.exclude, "widget collection not excluded"
    for obj in coll.objects:
        assert obj.type == "MESH"
        assert len(obj.data.vertices) > 0, obj.name
        assert obj.hide_render and obj.hide_select, obj.name
        # a gizmo must live only in the widget collection, never loose in the scene
        assert [c.name for c in obj.users_collection] == [coll.name], obj.users_collection
    return f"{len(coll.objects)} widget objects, hidden and excluded"


def test_gizmo_shapes_are_distinct_per_role():
    """Hands, feet, pole targets and the root must not share one shape."""
    body, _ = make_humanoid_object()
    rig(body)
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    root = arm.pose.bones["CTRL_root"].custom_shape
    hand = arm.pose.bones["CTRL_hand.L"].custom_shape
    foot = arm.pose.bones["CTRL_foot.L"].custom_shape
    pole = arm.pose.bones["CTRL_knee.L"].custom_shape
    names = {root.name, hand.name, foot.name, pole.name}
    assert len(names) == 4, f"roles share shapes: {names}"
    return ", ".join(sorted(names))


def test_rigging_twice_does_not_duplicate_widgets():
    body, _ = make_humanoid_object()
    rig(body)
    first = set(bpy.data.objects.keys())
    rig(body)
    widget_names = [n for n in bpy.data.objects.keys() if n.startswith("WGT-")]
    assert len(widget_names) == len(set(widget_names)), widget_names
    colls = [c.name for c in bpy.data.collections if c.name.startswith("AUTORIG")]
    assert len(colls) == len(set(colls)) == 1, colls
    coll = bpy.data.collections["AUTORIG_Widgets"]
    names = [o.name for o in coll.objects]
    assert len(names) == len(set(names)), names
    return f"{len(coll.objects)} widget objects, no duplicates"


def test_gizmos_survive_save_and_reload():
    """The shapes are object pointers, so a save/reload round-trip must keep them."""
    import tempfile, os
    body, _ = make_humanoid_object()
    rig(body)
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    before = {pb.name: pb.custom_shape.name for pb in arm.pose.bones if pb.custom_shape}
    path = os.path.join(tempfile.mkdtemp(), "wgt_roundtrip.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    after = {pb.name: pb.custom_shape.name for pb in arm.pose.bones if pb.custom_shape}
    assert after == before, f"gizmos changed across save/reload: {before} -> {after}"
    coll = bpy.data.collections.get("AUTORIG_Widgets")
    assert coll is not None and coll.hide_viewport
    return f"{len(after)} gizmos survived reload"


def test_widget_scale_operator_resizes():
    body, _ = make_humanoid_object()
    import autorig
    autorig.register()
    try:
        for ob in bpy.context.scene.objects:
            ob.select_set(ob is body)
        bpy.context.view_layer.objects.active = body
        assert bpy.ops.autorig.rig() == {"FINISHED"}
        arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
        before = arm.pose.bones["CTRL_hand.L"].custom_shape_scale_xyz[0]
        bpy.context.scene.autorig.widget_scale = 2.0
        assert bpy.ops.autorig.widget_scale() == {"FINISHED"}
        after = arm.pose.bones["CTRL_hand.L"].custom_shape_scale_xyz[0]
        assert after > before * 1.8, f"scale did not apply: {before} -> {after}"
        # and selecting controls selects only controls
        bpy.ops.autorig.select_controls()
        sel = [pb.name for pb in arm.pose.bones if getattr(pb, "select", False)]
        assert sel and all(n.startswith("CTRL_") for n in sel), sel
        assert len(sel) == 9, sel
    finally:
        autorig.unregister()
    return f"resize {before:.2f} -> {after:.2f}, 9 controls selectable"


def test_align_works_at_every_turn_angle():
    """REGRESSION: align() was 90 degrees off for anything but a half turn.

    The rotation sign was inverted, which is invisible when the character needs
    exactly 180 degrees (the common case, and the one the reference asset
    needed) but wrong by twice the angle otherwise.  Turn the character by 90,
    180 and 270 degrees and check each lands facing -Y.
    """
    for degrees in (90, 180, 270, -90):
        body, _ = make_humanoid_object()
        bpy.context.view_layer.objects.active = body
        body.rotation_euler[2] = math.radians(degrees)
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
        rep = rig(body, align=True)
        assert rep["ok"], (rep.get("validation") or {}).get("problems")
        arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
        fwd = Vector(arm["autorig_forward"]).normalized()
        assert fwd.y < -0.9, (
            f"turned {degrees} deg: aligned to {tuple(round(v, 2) for v in fwd)}, "
            "expected to face -Y")
        bpy.ops.wm.read_factory_settings(use_empty=True)
    return "facing -Y after 90/180/270/-90 degree turns"


# ---------------------------------------------------------------------------
# animation
# ---------------------------------------------------------------------------

def _mesh_centroid(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    n = len(ev.data.vertices)
    buf = np.empty(n * 3, dtype=np.float64)
    ev.data.vertices.foreach_get("co", buf)
    return buf.reshape(-1, 3).mean(axis=0)


def _place_world(arm, bone, world_pos):
    """Move a control so its head lands at `world_pos` (armature world space).

    The dependency graph is updated after each placement: setting a child's
    matrix reads its parent's *current* pose matrix, so placing a parent and a
    child in one go without an update silently uses a stale parent and offsets
    the child.
    """
    pb = arm.pose.bones[bone]
    m = pb.matrix.copy()
    m.translation = arm.matrix_world.inverted() @ Vector(world_pos)
    pb.matrix = m
    bpy.context.view_layer.update()


def _key_all_controls(arm, frame):
    for pb in arm.pose.bones:
        if pb.name.startswith("CTRL_"):
            pb.keyframe_insert("location", frame=frame, group=pb.name)
            pb.keyframe_insert("rotation_quaternion", frame=frame, group=pb.name)


def test_keyframed_controls_animate_the_mesh():
    """A rig that cannot be animated is not a rig.

    Guards the whole point of the tool: pose a control at one frame, pose it
    differently at another, and the evaluated mesh must actually move between
    them.  The user reported the opposite happening, so this is now covered.
    """
    body, _ = make_humanoid_object()
    rig(body)
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    scene = bpy.context.scene
    rest = {b: (arm.matrix_world @ arm.data.bones[b].head_local).copy()
            for b in ("CTRL_root", "CTRL_hand.L", "CTRL_hand.R")}

    poses = {1: 0.0, 30: -0.22, 60: 0.0}
    for frame, dz in poses.items():
        scene.frame_set(frame)
        for bone in rest:
            _place_world(arm, bone, rest[bone] + Vector((0, 0, dz)))
        bpy.context.view_layer.update()
        _key_all_controls(arm, frame)

    zs = []
    for frame in (1, 15, 30, 45, 60):
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        zs.append(float(_mesh_centroid(body)[2]))
    moved = max(zs) - min(zs)
    assert moved > 0.02, f"mesh barely moved across the animation ({moved * 1000:.1f} mm)"
    # and it must return: the animation interpolates rather than sticking
    assert abs(zs[0] - zs[-1]) < 0.01, f"pose did not return at the end: {zs}"
    assert zs[2] < zs[0] - 0.02, f"mid pose not lower: {zs}"
    return f"mesh travelled {moved * 100:.1f} cm and returned"


def test_ik_controls_animate_through_the_driver():
    """Keying an IK control must move the limb, driver and all."""
    body, _ = make_humanoid_object()
    rig(body)
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    scene = bpy.context.scene
    start = (arm.matrix_world @ arm.data.bones["CTRL_hand.L"].head_local).copy()

    for frame, dz in ((1, 0.0), (40, -0.35)):
        scene.frame_set(frame)
        _place_world(arm, "CTRL_hand.L", start + Vector((0, 0, dz)))
        bpy.context.view_layer.update()
        arm.pose.bones["CTRL_hand.L"].keyframe_insert("location", frame=frame)

    heights = []
    for frame in (1, 20, 40):
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        ev = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
        heights.append(float((ev.matrix_world @ ev.pose.bones["forearm.L"].tail).z))
    assert heights[0] - heights[2] > 0.20, f"wrist did not follow keys: {heights}"
    assert heights[1] < heights[0] - 0.05, f"no interpolation mid-way: {heights}"
    return f"wrist {heights[0]:.2f} -> {heights[2]:.2f} m"


def test_animation_diagnostic_detects_both_cases():
    """The diagnostic must pass a real animation and fail a stuck one."""
    import importlib.util
    import os
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "scripts", "diagnose_animation.py")
    spec = importlib.util.spec_from_file_location("diagnose_animation", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    body, _ = make_humanoid_object()
    rig(body)
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    scene = bpy.context.scene
    rest = (arm.matrix_world @ arm.data.bones["CTRL_root"].head_local).copy()

    # a real animation: passes
    for frame, dz in ((1, 0.0), (30, -0.20)):
        scene.frame_set(frame)
        _place_world(arm, "CTRL_root", rest + Vector((0, 0, dz)))
        bpy.context.view_layer.update()
        _key_all_controls(arm, frame)
    good = mod.diagnose(rig=arm, mesh=body)

    # now collapse every key onto one frame: must be reported as broken
    bpy.ops.wm.read_factory_settings(use_empty=True)
    body, _ = make_humanoid_object()
    rig(body)
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    scene = bpy.context.scene
    rest = (arm.matrix_world @ arm.data.bones["CTRL_root"].head_local).copy()
    for dz in (0.0, -0.20):
        scene.frame_set(1)                      # never advances
        _place_world(arm, "CTRL_root", rest + Vector((0, 0, dz)))
        bpy.context.view_layer.update()
        _key_all_controls(arm, 1)
    bad = mod.diagnose(rig=arm, mesh=body)

    assert good is True, "diagnostic rejected a valid animation"
    assert bad is False, "diagnostic accepted a single-frame 'animation'"
    return "passes a real animation, catches all-keys-on-one-frame"


# ---------------------------------------------------------------------------
# limb control behaviour: no corkscrew, predictable joints
# ---------------------------------------------------------------------------

def _bone_roll(arm, bone, rest_axes):
    """Twist about a bone's own length axis, with the swing removed."""
    ev = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
    M = ev.pose.bones[bone].matrix.to_3x3()
    X, Y, Z = M.col[0].copy(), M.col[1].copy(), M.col[2].copy()
    X0, Y0, Z0 = rest_axes
    swing = Y0.rotation_difference(Y)
    X_un = swing.inverted() @ X
    a = math.degrees(X0.angle(X_un))
    return -a if X0.cross(X_un).dot(Y0) < 0 else a


def _rest_axes(arm, bone):
    ev = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
    M = ev.pose.bones[bone].matrix.to_3x3()
    return M.col[0].copy(), M.col[1].copy(), M.col[2].copy()


def _bow(arm, root, mid, end_bone, fwd):
    ev = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
    h = ev.matrix_world @ ev.pose.bones[root].head
    m = ev.matrix_world @ ev.pose.bones[mid].head
    t = ev.matrix_world @ ev.pose.bones[end_bone].tail
    ch = t - h
    cn = ch / max(ch.length, 1e-9)
    off = m - (h + cn * float((m - h).dot(cn)))
    return off.normalized().dot(fwd), off.length


def test_limb_bones_cannot_be_twisted_by_rotation():
    """REGRESSION: rotating a limb in IK mode produced pure corkscrew.

    With IK driving the chain, a manual rotation contributes nothing to the
    bend (the solver recomputes it) and only the twist survives: a 60 degree
    rotation of the shin gave 60 degrees of corkscrew and no knee bend.  The
    chain bones now have rotation locked, so an interactive rotate is a no-op.
    """
    body, _ = make_humanoid_object()
    rep = rig(body)
    assert rep["ok"], (rep.get("validation") or {}).get("problems")
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    rest = {b: _rest_axes(arm, b) for b in ("shin.L", "forearm.L")}
    for bone in ("shin.L", "forearm.L"):
        pb = arm.pose.bones[bone]
        assert tuple(pb.lock_rotation) == (True, True, True), \
            f"{bone} rotation is not locked"
    bpy.context.view_layer.objects.active = arm
    for o in bpy.context.scene.objects:
        o.select_set(o is arm)
    bpy.ops.object.mode_set(mode="POSE")
    for pb in arm.pose.bones:
        pb.select = pb.name == "shin.L"
    before = _bone_roll(arm, "shin.L", rest["shin.L"])
    bpy.ops.transform.rotate(value=math.radians(60), orient_axis="Y",
                             center_override=arm.pose.bones["shin.L"].head,
                             orient_type="GLOBAL")
    bpy.context.view_layer.update()
    after = _bone_roll(arm, "shin.L", rest["shin.L"])
    assert abs(after - before) < 5.0, \
        f"a 60 deg rotate still twisted the shin by {after - before:.1f} deg"
    return f"rotate blocked (roll {before:.1f} -> {after:.1f} deg)"


def test_pole_travel_is_limited():
    """Dragging the pole on a straight limb used to roll it up to 157 deg."""
    body, _ = make_humanoid_object()
    rep = rig(body)
    assert rep["ok"], (rep.get("validation") or {}).get("problems")
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    for name in ("CTRL_knee.L", "CTRL_elbow.R"):
        pb = arm.pose.bones[name]
        assert any(c.type == "LIMIT_LOCATION" for c in pb.constraints), \
            f"{name} has no travel limit"
        assert tuple(pb.lock_rotation) == (True, True, True), \
            f"{name} rotation is not locked"
        # must NOT hang off a bone in the solved chain: that is a dependency cycle
        chain = {"thigh.L", "thigh.R", "shin.L", "shin.R",
                 "upper_arm.L", "upper_arm.R", "forearm.L", "forearm.R"}
        assert pb.parent is None or pb.parent.name not in chain, \
            f"{name} is parented to {pb.parent.name}, which is in the IK chain"
    return "poles travel-limited, rotation-locked, outside the chain"


def test_knee_stays_forward_when_the_foot_moves():
    """The headline behaviour: move the foot, the knee keeps pointing forward."""
    body, _ = make_humanoid_object()
    rep = rig(body)
    assert rep["ok"], (rep.get("validation") or {}).get("problems")
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    fwd = Vector(arm["autorig_forward"]).normalized()
    side = Vector((0, 0, 1)).cross(fwd).normalized()
    rest_axes = _rest_axes(arm, "shin.L")
    start = (arm.matrix_world @ arm.data.bones["CTRL_foot.L"].head_local).copy()
    worst_roll = 0.0
    for label, delta in (("forward", fwd * 0.18), ("sideways", side * 0.14),
                         ("up", Vector((0, 0, 0.30)))):
        _place_world(arm, "CTRL_foot.L", start + delta)
        d, length = _bow(arm, "thigh.L", "shin.L", "shin.L", fwd)
        roll = _bone_roll(arm, "shin.L", rest_axes)
        worst_roll = max(worst_roll, abs(roll))
        assert d > 0.75, f"knee swung away from forward when foot moved {label} (dot {d:+.2f})"
        _place_world(arm, "CTRL_foot.L", start)
    assert worst_roll < 25.0, f"shin rolled {worst_roll:.0f} deg"
    return f"knee forward, worst roll {worst_roll:.0f} deg"


def test_elbow_stays_backward_when_the_hand_moves():
    body, _ = make_humanoid_object()
    rep = rig(body)
    assert rep["ok"], (rep.get("validation") or {}).get("problems")
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    fwd = Vector(arm["autorig_forward"]).normalized()
    side = Vector((0, 0, 1)).cross(fwd).normalized()
    start = (arm.matrix_world @ arm.data.bones["CTRL_hand.L"].head_local).copy()
    for label, delta in (("forward", fwd * 0.20), ("sideways", side * 0.16)):
        _place_world(arm, "CTRL_hand.L", start + delta)
        d, _ = _bow(arm, "upper_arm.L", "forearm.L", "forearm.L", fwd)
        assert d < -0.30, f"elbow bent the wrong way when hand moved {label} (dot {d:+.2f})"
        _place_world(arm, "CTRL_hand.L", start)
    return "elbow stays behind the chord"


def test_rig_creates_no_dependency_cycle():
    """REGRESSION: hanging the pole off the solved limb created a dependency cycle.

    Parenting an IK pole target to a bone inside the chain being solved makes the
    solver depend on its own output.  Blender reports "Dependency cycle detected"
    and the result is unstable (it crashed on the real asset).  The pole must
    hang off something outside the chain.
    """
    body, _ = make_humanoid_object()
    rep = rig(body)
    assert rep["ok"], (rep.get("validation") or {}).get("problems")
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    chain_bones = {"thigh.L", "thigh.R", "shin.L", "shin.R",
                   "upper_arm.L", "upper_arm.R", "forearm.L", "forearm.R"}
    for poles in (("CTRL_knee.L", "CTRL_knee.R"),
                  ("CTRL_elbow.L", "CTRL_elbow.R")):
        for pole in poles:
            parent = arm.data.bones[pole].parent
            assert parent is None or parent.name not in chain_bones, \
                f"{pole} is parented to {parent.name}, which is in the IK chain"
    # evaluating the pose must not emit a cycle warning; the practical proxy is
    # that the rest pose still holds after a full depsgraph evaluation
    bpy.context.view_layer.update()
    ev = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
    worst = 0.0
    for pb in ev.pose.bones:
        if not pb.bone.use_deform:
            continue
        rot = np.array(pb.matrix_channel)[:3, :3]
        worst = max(worst, math.degrees(math.acos(np.clip((rot.trace() - 1) / 2, -1, 1))))
    assert worst < 2.0, f"rest pose drifted {worst:.1f} deg — cycle or bad calibration"
    return f"no pole inside the chain, rest holds to {worst:.2f} deg"
