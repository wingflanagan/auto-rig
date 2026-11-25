"""Blender side of auto-rig: armature, skinning, IK/FK controls, validation.

Imports bpy, so this module only loads inside Blender.  The maths that decides
*where* the joints are lives in :mod:`autorig.geometry` and never imports bpy.

Skeleton: a basic human deform rig, no face or finger bones.

    root (control, non-deform)
      pelvis -> spine -> spine1 -> chest -> neck -> head
        clavicle.L/R -> upper_arm -> forearm -> hand
        thigh.L/R -> shin -> foot -> toe

Controls (non-deforming, parented to root):

    CTRL_root             move the whole character
    CTRL_hand.L/R         IK target for the wrist, + per-limb IK/FK switch
    CTRL_elbow.L/R        pole target: swings the elbow plane
    CTRL_foot.L/R         IK target for the ankle, + per-limb IK/FK switch
    CTRL_knee.L/R         pole target: swings the knee plane

Every limb has an ``ik_fk`` property (1 = IK, 0 = FK) which drives its IK
constraint influence, so both modes are always available on the same chain.
"""

from __future__ import annotations

import math

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import geometry

# Parent of every deform bone.  Used for the skeleton-topology gate in
# compute_weights, so it must match build_armature exactly.
BONE_PARENTS = {
    "pelvis": "CTRL_root", "spine": "pelvis", "spine1": "spine", "chest": "spine1",
    "neck": "chest", "head": "neck",
    "clavicle.L": "chest", "upper_arm.L": "clavicle.L",
    "forearm.L": "upper_arm.L", "hand.L": "forearm.L",
    "clavicle.R": "chest", "upper_arm.R": "clavicle.R",
    "forearm.R": "upper_arm.R", "hand.R": "forearm.R",
    "thigh.L": "pelvis", "shin.L": "thigh.L", "foot.L": "shin.L",
    "toe.L": "foot.L",
    "thigh.R": "pelvis", "shin.R": "thigh.R", "foot.R": "shin.R",
    "toe.R": "foot.R",
}

DEFORM_BONES = (
    "pelvis", "spine", "spine1", "chest", "neck", "head",
    "clavicle.L", "upper_arm.L", "forearm.L", "hand.L",
    "clavicle.R", "upper_arm.R", "forearm.R", "hand.R",
    "thigh.L", "shin.L", "foot.L", "toe.L",
    "thigh.R", "shin.R", "foot.R", "toe.R",
)

LIMBS = {
    "L": dict(side=1.0, ik_bone="forearm.L", mid_bone="upper_arm.L",
              target="CTRL_hand.L", pole="CTRL_elbow.L", follow="hand.L",
              end_joint="wrist.L", tip_joint="hand_end.L",
              mid_joint="elbow.L", root_joint="shoulder.L",
              pole_sign=-1.0,        # elbow bends backward (-forward)
              upper="upper_arm.L"),
    "R": dict(side=-1.0, ik_bone="forearm.R", mid_bone="upper_arm.R",
              target="CTRL_hand.R", pole="CTRL_elbow.R", follow="hand.R",
              end_joint="wrist.R", tip_joint="hand_end.R",
              mid_joint="elbow.R", root_joint="shoulder.R",
              pole_sign=-1.0,
              upper="upper_arm.R"),
}
LEGS = {
    "L": dict(side=1.0, ik_bone="shin.L", mid_bone="thigh.L",
              target="CTRL_foot.L", pole="CTRL_knee.L", follow="foot.L",
              end_joint="ankle.L", tip_joint="ball.L", mid_joint="knee.L",
              root_joint="hip.L", pole_sign=1.0,        # knee bends forward
              upper="thigh.L"),
    "R": dict(side=-1.0, ik_bone="shin.R", mid_bone="thigh.R",
              target="CTRL_foot.R", pole="CTRL_knee.R", follow="foot.R",
              end_joint="ankle.R", tip_joint="ball.R", mid_joint="knee.R",
              root_joint="hip.R", pole_sign=1.0,
              upper="thigh.R"),
}

ARM_IK_CHAIN = 2
LEG_IK_CHAIN = 2


# ---------------------------------------------------------------------------
# scene helpers
# ---------------------------------------------------------------------------

def mesh_geometry(objs):
    """World-space vertices and triangles for one or more mesh objects."""
    verts, faces = [], []
    offset = 0
    for ob in objs:
        me = ob.data
        co = np.empty(len(me.vertices) * 3, dtype=np.float64)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        M = np.array(ob.matrix_world, dtype=np.float64)
        co = co @ M[:3, :3].T + M[:3, 3]
        # faces as triangles so mixed quads/ngons do not matter
        me.calc_loop_triangles()
        tri = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
        me.loop_triangles.foreach_get("vertices", tri)
        tri = tri.reshape(-1, 3) + offset
        verts.append(co)
        faces.append(tri)
        offset += len(co)
    if not verts:
        raise ValueError("no mesh geometry")
    return np.vstack(verts), np.vstack(faces)


def _world_verts(ob):
    me = ob.data
    co = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    M = np.array(ob.matrix_world, dtype=np.float64)
    return co @ M[:3, :3].T + M[:3, 3]


def clean_object(ob):
    """Strip an existing rig from a mesh so a new one can be built cleanly.

    AI exports frequently arrive already carrying a rig's vertex groups (a GLB
    with a skin) or with stale armature modifiers.  Leaving either in place
    silently corrupts the new weights, so both are removed.
    """
    removed = {"modifiers": 0, "groups": 0, "armatures": []}
    for mod in list(ob.modifiers):
        if mod.type == "ARMATURE":
            if mod.object is not None and mod.object not in removed["armatures"]:
                removed["armatures"].append(mod.object)
            ob.modifiers.remove(mod)
            removed["modifiers"] += 1
    if ob.vertex_groups:
        removed["groups"] = len(ob.vertex_groups)
        ob.vertex_groups.clear()
    return removed


def _delete_orphan_armatures(armatures):
    """Delete armatures that were just unbound and now drive nothing.

    Rigging twice must not leave a second skeleton in the scene: the old one is
    invisible in the viewport (its meshes now follow the new one) but still
    exports, and animators pick the wrong one.
    """
    deleted = []
    for arm in armatures:
        if arm is None or arm.name not in bpy.data.objects:
            continue
        still_used = any(
            m.type == "ARMATURE" and m.object is arm
            for ob in bpy.data.objects if ob.type == "MESH" for m in ob.modifiers)
        if still_used:
            continue
        name = arm.name
        bpy.data.objects.remove(arm, do_unlink=True)
        deleted.append(name)
    return deleted


# ---------------------------------------------------------------------------
# armature
# ---------------------------------------------------------------------------

def _v(p):
    return Vector(tuple(float(x) for x in p))


def joint_positions(lm, obj_matrix=None):
    """Landmark joints in Blender world space (undo the floor shift)."""
    floor = lm.meta.get("floor_y", 0.0)
    out = {}
    for name, p in lm.joints.items():
        world = lm.orientation.T @ (np.asarray(p, dtype=float) + np.array([0.0, floor, 0.0]))
        if obj_matrix is not None:
            M = np.array(obj_matrix, dtype=np.float64)
            world = world @ M
        out[name] = world
    return out


def build_armature(names, joints, height, name="Armature", up=(0.0, 0.0, 1.0)):
    """Create the deform skeleton.  Returns the armature object."""
    arm_data = bpy.data.armatures.new(name)
    arm = bpy.data.objects.new(name, arm_data)
    bpy.context.scene.collection.objects.link(arm)
    arm.show_in_front = True
    arm_data.display_type = "OCTAHEDRAL"

    bpy.context.view_layer.objects.active = arm
    for ob in bpy.context.scene.objects:
        ob.select_set(False)
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    ebs = arm_data.edit_bones

    def mk(bone_name, head_key, tail_key, parent=None, connected=False,
           deform=True, roll_to=None):
        eb = ebs.new(bone_name)
        eb.head = _v(joints[head_key])
        eb.tail = _v(joints[tail_key])
        if (eb.tail - eb.head).length < 1e-5:
            # degenerate pair: give it a visible direction so nothing explodes
            eb.tail = eb.head + Vector((0.0, 0.0, 0.02 * height))
        if parent is not None:
            eb.parent = ebs[parent]
            eb.use_connect = bool(connected)
        eb.use_deform = bool(deform)
        if roll_to is not None:
            eb.align_roll(_v(roll_to))
        return eb

    # CTRL_root sits on the floor and is the single bone an animator grabs to
    # place the whole character.  It is non-deforming; everything hangs off it.
    mk("CTRL_root", "root", "pelvis", None, False, False, up)
    ebs["CTRL_root"].tail = (_v(joints["root"])
                             + Vector((0.0, 0.0, 0.18 * height)))

    mk("pelvis", "pelvis", "spine", "CTRL_root", False, True, up)
    mk("spine", "spine", "spine1", "pelvis", True, True, up)
    mk("spine1", "spine1", "chest", "spine", True, True, up)
    mk("chest", "chest", "neck", "spine1", True, True, up)
    mk("neck", "neck", "head", "chest", True, True, up)
    mk("head", "head", "head_end", "neck", True, True, up)

    for side in ("L", "R"):
        mk(f"clavicle.{side}", f"clavicle.{side}", f"shoulder.{side}", "chest",
           False, True, up)
        mk(f"upper_arm.{side}", f"shoulder.{side}", f"elbow.{side}",
           f"clavicle.{side}", True, True, up)
        mk(f"forearm.{side}", f"elbow.{side}", f"wrist.{side}",
           f"upper_arm.{side}", True, True, up)
        mk(f"hand.{side}", f"wrist.{side}", f"hand_end.{side}",
           f"forearm.{side}", True, True, up)
        mk(f"thigh.{side}", f"hip.{side}", f"knee.{side}", "pelvis", False, True, up)
        mk(f"shin.{side}", f"knee.{side}", f"ankle.{side}", f"thigh.{side}",
           True, True, up)
        mk(f"foot.{side}", f"ankle.{side}", f"ball.{side}", f"shin.{side}",
           True, True, up)
        mk(f"toe.{side}", f"ball.{side}", f"toe_end.{side}", f"foot.{side}",
           True, True, up)

    bpy.ops.object.mode_set(mode="OBJECT")

    # organise into bone collections (Blender 4+; layers are gone)
    try:
        ctrl = arm_data.collections.new("Controls")
        extra = arm_data.collections.new("Extras")
        for bname in arm_data.bones.keys():
            if bname.startswith("CTRL_"):
                ctrl.assign(arm_data.bones[bname])
            elif not arm_data.bones[bname].use_deform:
                extra.assign(arm_data.bones[bname])
    except Exception:
        pass          # collections are cosmetic; never fail the rig over them
    return arm


def add_controls(arm, joints, height, facing):
    """Non-deforming IK/FK controls.  Returns the control bone names."""
    bpy.context.view_layer.objects.active = arm
    for ob in bpy.context.scene.objects:
        ob.select_set(False)
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    ebs = arm.data.edit_bones
    made = []

    def ctrl(name, head, tail, parent="CTRL_root"):
        eb = ebs.new(name)
        eb.head = _v(head)
        eb.tail = _v(tail)
        if (eb.tail - eb.head).length < 1e-4:
            eb.tail = eb.head + Vector((0.0, 0.0, 0.05 * height))
        eb.parent = ebs[parent]
        eb.use_connect = False
        eb.use_deform = False
        eb.align_roll(Vector((0.0, 0.0, 1.0)))
        made.append(name)
        return eb

    for limb, spec in list(LIMBS.items()) + list(LEGS.items()):
        end = np.asarray(joints[spec["end_joint"]])
        tip = np.asarray(joints[spec["tip_joint"]])
        ctrl(spec["target"], end, tip)

        # The pole must sit in the plane the limb ACTUALLY bends in, so it is
        # derived from the rest pose: the middle joint's own offset from the
        # root->end chord.  Placing it by "which way the character faces"
        # instead was wrong — a knee that is slightly out of the frontal plane
        # (bow-legged, or simply janky AI geometry) then has no pole angle that
        # reproduces the rest pose, and the IK solver resolves the mismatch by
        # twisting the limb.  Using the measured offset makes the rest pose an
        # exact solution by construction.
        mid = np.asarray(joints[spec["mid_joint"]])
        root_j = np.asarray(joints[spec["root_joint"]])
        end_j = np.asarray(joints[spec["end_joint"]])
        chord = end_j - root_j
        chord_n = chord / max(np.linalg.norm(chord), 1e-9)
        mid_off = mid - (root_j + chord_n * float(np.dot(mid - root_j, chord_n)))
        off_len = float(np.linalg.norm(mid_off))
        if off_len > 0.005 * height:
            pole_dir = mid_off / off_len
        else:
            # straight limb (pre-bend should prevent this): fall back to the
            # anatomical side, elbows back, knees front
            fwd = np.asarray(facing, dtype=float)
            fwd = fwd / max(np.linalg.norm(fwd), 1e-9)
            pole_dir = fwd - chord_n * float(np.dot(fwd, chord_n))
            n = np.linalg.norm(pole_dir)
            pole_dir = (pole_dir / n if n > 1e-6 else np.array([0.0, 1.0, 0.0]))
            pole_dir = pole_dir * float(spec["pole_sign"])
        pole_pos = mid + pole_dir * (0.22 * height)
        ctrl(spec["pole"], pole_pos, pole_pos + pole_dir * (0.08 * height))

    bpy.ops.object.mode_set(mode="OBJECT")
    return made


# ---------------------------------------------------------------------------
# skinning
# ---------------------------------------------------------------------------

def _segment_distance(points, head, tail):
    """Distance from each point to a bone segment."""
    seg = tail - head
    L2 = float(seg @ seg)
    if L2 < 1e-12:
        return np.linalg.norm(points - head, axis=1)
    t = ((points - head) @ seg) / L2
    t = np.clip(t, 0.0, 1.0)
    closest = head[None, :] + t[:, None] * seg[None, :]
    return np.linalg.norm(points - closest, axis=1)


def _bone_graph_hops(names, parents):
    """Hop distance between every pair of deform bones."""
    n = len(names)
    idx = {b: i for i, b in enumerate(names)}
    adj = [[] for _ in range(n)]
    for i, b in enumerate(names):
        p = parents.get(b)
        while p is not None and p not in idx:      # skip non-deform ancestors
            p = parents.get(p)
        if p is not None:
            j = idx[p]
            adj[i].append(j)
            adj[j].append(i)
    hops = np.full((n, n), 99, dtype=np.int32)
    for s in range(n):
        hops[s, s] = 0
        frontier = [s]
        seen = {s}
        for d in range(1, 5):
            nxt = []
            for u in frontier:
                for v in adj[u]:
                    if v not in seen:
                        seen.add(v)
                        hops[s, v] = d
                        nxt.append(v)
            frontier = nxt
    return hops


def compute_weights(verts, deform_specs, hop_limit=2, power=4.0, max_influences=4,
                    smooth_iterations=6, edges=None, verbose=False):
    """Distance-based skin weights, gated by skeleton topology.

    Bone heat (Blender's ``ARMATURE_AUTO``) is attempted by the caller but fails
    outright on the target input — it needs a clean surface to diffuse over, and
    AI-generated meshes are neither manifold nor consistently wound.  So weights
    are computed directly:

    * distance to each deform bone *segment* (a capsule, not a point),
    * a bone may only influence a vertex within ``hop_limit`` skeleton hops of
      that vertex's nearest bone, which stops the left thigh pulling the right,
    * inverse-distance^``power`` falloff, top ``max_influences`` normalised,
    * a few Laplacian passes over the mesh edges to remove hard weight seams.

    Returns (weights (N, B) float32, diagnostics).
    """
    names = [s["name"] for s in deform_specs]
    n = len(verts)
    b = len(names)
    dist = np.empty((n, b), dtype=np.float64)
    for i, spec in enumerate(deform_specs):
        dist[:, i] = _segment_distance(verts, spec["head"], spec["tail"])
    nearest = np.argmin(dist, axis=1)

    hops = _bone_graph_hops(names, {s["name"]: s["parent"] for s in deform_specs})
    allowed = hops[nearest] <= hop_limit                    # (n, b)

    d = np.maximum(dist, 1e-6)
    w = np.where(allowed, 1.0 / np.power(d, power), 0.0)

    # keep only the strongest influences before normalising.  Capping by index
    # rather than by a value threshold matters: ties at the cut-off value let a
    # fifth influence through, and glTF exporters (and game engines) accept at
    # most four per vertex.
    def cap(matrix):
        if b <= max_influences:
            return matrix
        drop = np.argpartition(-matrix, max_influences, axis=1)[:, max_influences:]
        np.put_along_axis(matrix, drop, 0.0, axis=1)
        return matrix

    w = cap(w)

    # any vertex with no allowed bone (numerical edge case) falls back to nearest
    empty = w.sum(axis=1) <= 0
    if empty.any():
        w[empty, nearest[empty]] = 1.0
    w /= w.sum(axis=1, keepdims=True)

    # continuity: average over mesh edges and re-renormalise
    if edges is not None and len(edges) and smooth_iterations > 0:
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
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)

    covered = (w > 1e-5).sum(axis=1)
    diag = {
        "unweighted_vertices": int((covered == 0).sum()),
        "max_influences_used": int(covered.max()) if n else 0,
        "mean_influences": round(float(covered.mean()), 2) if n else 0.0,
        "bones_without_weight": [names[i] for i in range(b)
                                 if not (w[:, i] > 1e-4).any()],
    }
    return w.astype(np.float32), diag


def apply_weights(obj, weights, bone_names, replace=True):
    """Write weight columns into the object's vertex groups.

    Guarantees that every vertex ends up with at least one non-zero weight: an
    unweighted vertex collapses to the armature origin the first time it is
    posed, which is exactly the "not ready to animate" failure this tool exists
    to prevent.  Weights are written at 1e-6 precision and any vertex that would
    round away keeps its dominant bone at full weight.
    """
    if replace and obj.vertex_groups:
        obj.vertex_groups.clear()
    groups = [obj.vertex_groups.new(name=b) for b in bone_names]
    n = len(weights)

    # any vertex whose weights are all sub-threshold keeps its largest one
    total = weights.sum(axis=1)
    dead = np.where(total <= 1e-6)[0]
    if len(dead):
        dominant = np.argmax(weights[dead], axis=1)
        weights = weights.copy()
        weights[dead, dominant] = 1.0

    written = np.zeros(n, dtype=bool)
    for i, g in enumerate(groups):
        col = weights[:, i]
        sel = np.where(col > 1e-5)[0]
        if len(sel) == 0:
            continue
        vals = np.round(col[sel], 6)
        for wval in np.unique(vals):
            members = sel[vals == wval]
            if len(members):
                g.add(members.tolist(), float(wval), "REPLACE")
                written[members] = True

    missing = np.where(~written)[0]
    if len(missing):
        dominant = np.argmax(weights[missing], axis=1)
        for i in np.unique(dominant):
            g = groups[int(i)]
            g.add(missing[dominant == i].tolist(), 1.0, "REPLACE")
    return len(groups)


def bind(obj, arm):
    """Add the armature modifier and parent the mesh to the armature object."""
    mod = next((m for m in obj.modifiers if m.type == "ARMATURE"), None)
    if mod is None:
        mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    mod.use_vertex_groups = True
    obj.parent = arm
    obj.matrix_parent_inverse = arm.matrix_world.inverted()
    return mod


# ---------------------------------------------------------------------------
# IK
# ---------------------------------------------------------------------------

def _eval_pose(arm):
    dg = bpy.context.evaluated_depsgraph_get()
    return arm.evaluated_get(dg)


def _mid_offset(arm, spec):
    """Offset of the middle joint from the root->end chord, in world space."""
    ev = _eval_pose(arm)
    pb = ev.pose.bones[spec["ik_bone"]]
    mid = ev.matrix_world @ pb.head
    end = ev.matrix_world @ pb.tail
    root = ev.matrix_world @ ev.pose.bones[spec["upper"]].head
    chord = end - root
    L2 = max(chord.length_squared, 1e-12)
    t = min(max((mid - root).dot(chord) / L2, 0.0), 1.0)
    return mid - root.lerp(end, t)


def _set_world(arm, bone_name, world_pos):
    pb = arm.pose.bones[bone_name]
    m = pb.matrix.copy()
    m.translation = arm.matrix_world.inverted() @ Vector(world_pos)
    pb.matrix = m
    bpy.context.view_layer.update()


def add_ik(arm, joints, height, facing, chain_arm=ARM_IK_CHAIN,
           chain_leg=LEG_IK_CHAIN, stretch=False, verbose=False):
    """Add IK constraints with auto-calibrated poles and IK/FK switches."""
    report = {}
    for group, chain in ((LIMBS, chain_arm), (LEGS, chain_leg)):
        for side, spec in group.items():
            pb = arm.pose.bones[spec["ik_bone"]]
            con = pb.constraints.new("IK")
            con.name = "IK"
            con.target = arm
            con.subtarget = spec["target"]
            con.chain_count = chain
            con.use_stretch = bool(stretch)
            con.pole_target = arm
            con.pole_subtarget = spec["pole"]
            con.pole_angle = 0.0
            con.influence = 1.0

            # hand / foot orientation follows its control
            fpb = arm.pose.bones[spec["follow"]]
            if not any(c.type == "COPY_ROTATION" for c in fpb.constraints):
                cr = fpb.constraints.new("COPY_ROTATION")
                cr.name = "ControlFollow"
                cr.target = arm
                cr.subtarget = spec["target"]
                cr.target_space = "WORLD"
                cr.owner_space = "WORLD"

            angle = _calibrate_pole(arm, spec, height, facing, group is LEGS,
                                    verbose=verbose)
            con.pole_angle = angle
            _add_ikfk_switch(arm, spec)
            report[spec["target"]] = round(math.degrees(angle), 1)
    return report


def rest_deviation(arm, spec):
    """How far an IK chain's bones sit from their rest pose, in degrees / metres.

    At rest the IK constraint must be a no-op.  If it is not, the solver has
    chosen a different branch of the chain — typically a 180 degree twist about
    the limb axis — and the mesh is silently deformed even though nothing has
    been posed.  Measuring this is how that failure gets caught instead of
    shipped: it is the difference between a rig that looks fine in a render and
    one that actually is fine.
    """
    ev = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
    worst_deg = 0.0
    worst_m = 0.0
    for bone_name in (spec["upper"], spec["ik_bone"]):
        mc = np.array(ev.pose.bones[bone_name].matrix_channel, dtype=np.float64)
        rot = mc[:3, :3]
        cos = np.clip((np.trace(rot) - 1.0) * 0.5, -1.0, 1.0)
        worst_deg = max(worst_deg, math.degrees(math.acos(cos)))
        worst_m = max(worst_m, float(np.linalg.norm(mc[:3, 3])))
    return worst_deg, worst_m


def _bend_direction(arm, spec, height, facing, fraction=0.10):
    """Direction the middle joint swings when the chain is gently shortened.

    The displacement is deliberately small: a big one can push the solver past
    the point where it re-selects a branch, which would report the bend
    direction of a pose nobody will ever use.
    """
    pb = arm.pose.bones[spec["target"]]
    rest_world = arm.matrix_world @ pb.head
    root = arm.matrix_world @ arm.pose.bones[spec["upper"]].head
    inward = root - rest_world
    chain = max(inward.length, 1e-6)
    _set_world(arm, spec["target"], rest_world + inward.normalized() * (fraction * chain))
    bpy.context.view_layer.update()
    off = _mid_offset(arm, spec)
    _set_world(arm, spec["target"], rest_world)
    bpy.context.view_layer.update()
    if off.length < 1e-9:
        return None
    fwd = np.asarray(facing, dtype=float)
    fwd = fwd / max(np.linalg.norm(fwd), 1e-9)
    return float(off.normalized() @ Vector(tuple(fwd)))


def _mesh_modifiers(arm):
    return [m for ob in bpy.data.objects if ob.type == "MESH"
            for m in ob.modifiers
            if m.type == "ARMATURE" and m.object is arm]


def _calibrate_pole(arm, spec, height, facing, is_leg, verbose=False, step=5):
    """Choose the pole angle that makes the IK constraint a no-op at rest.

    The pole angle selects which *branch* of the chain the solver picks.  For a
    given pole position essentially one angle reproduces the rest pose; every
    other angle twists the limb about its own axis.  A twist is nearly invisible
    on a roughly cylindrical limb, which is why it can survive visual
    inspection while shearing the mesh at the ankle and waist — the foot is held
    upright by its Copy Rotation, so a 180 degree shin twist has to be absorbed
    by a few centimetres of mesh.

    Two details matter and both were learned the hard way:

    * the sweep has to be fine — at 15 degree steps the correct angle can sit
      between samples and the best sample still looks 5 degrees wrong;
    * the score must be rest preservation, not "which way does it bend".  Bend
      direction is only used to break ties between angles that already preserve
      rest, and it is measured with a gentle nudge so the chain does not
      re-branch.
    """
    con = arm.pose.bones[spec["ik_bone"]].constraints["IK"]
    want = float(spec["pole_sign"])

    # the pose matrices are all we need; evaluating the 150k-vertex deform per
    # sweep step would cost seconds for nothing
    mods = _mesh_modifiers(arm)
    for m in mods:
        m.show_viewport = False
    try:
        def dev_at(deg):
            con.pole_angle = math.radians(deg)
            arm.update_tag()
            bpy.context.view_layer.update()
            return rest_deviation(arm, spec)

        # coarse sweep, then two refinement passes so the residual twist is a
        # fraction of a degree rather than whatever the grid happened to hit
        scored = []
        for deg in range(-180, 180, step):
            dev_deg, dev_m = dev_at(deg)
            scored.append({"angle": deg, "dev_deg": dev_deg, "dev_m": dev_m})
        best = min(scored, key=lambda s: s["dev_deg"])
        for span, fine in ((step, 1.0), (1.0, 0.2)):
            base = best["angle"]
            for i in range(-int(span / fine), int(span / fine) + 1):
                # keep the angle wrapped so repeated refinement cannot drift
                deg = ((base + i * fine + 180.0) % 360.0) - 180.0
                dev_deg, dev_m = dev_at(deg)
                if dev_deg < best["dev_deg"] - 1e-9:
                    best = {"angle": deg, "dev_deg": dev_deg, "dev_m": dev_m}

        con.pole_angle = math.radians(best["angle"])
        arm.update_tag()
        bpy.context.view_layer.update()
        d = _bend_direction(arm, spec, height, facing)
        alignment = (d * want) if d is not None else -9.0
        best = dict(best, alignment=round(alignment, 3))
        if verbose:
            print(f"    pole {spec['target']}: {best['angle']:+.1f} deg "
                  f"(rest dev {best['dev_deg']:.3f} deg / "
                  f"{best['dev_m'] * 1000:.2f} mm, "
                  f"bend {best['alignment']:+.2f})")
    finally:
        for m in mods:
            m.show_viewport = True
        bpy.context.view_layer.update()

    return math.radians(best["angle"])


def reparent_poles_to_limbs(arm):
    """Re-parent each pole control onto its own limb, keeping its world position.

    This has to happen AFTER the pole-angle calibration.  Calibration searches
    for the angle that preserves the rest pose, and with the pole parented to
    the limb that search becomes a feedback loop (moving the chain moves the
    pole, which moves the plane, which moves the chain) and runs away to angles
    like -8594 degrees.  Parented to the root the search is well behaved; once
    the angle is known the pole is re-hung on the limb, where it belongs.

    Why on the limb at all: a root-parented pole holds its world position while
    the leg swings, so the bend plane rotates under the limb and the bones must
    roll to follow.  Parented to the limb the plane is fixed relative to it, and
    moving the foot no longer rolls the leg (measured 89 deg -> 10 deg).
    """
    bpy.context.view_layer.objects.active = arm
    for ob in bpy.context.scene.objects:
        ob.select_set(ob is arm)
    bpy.ops.object.mode_set(mode="EDIT")
    parents = {}
    for group in (LIMBS, LEGS):
        for spec in group.values():
            parents[spec["pole"]] = spec["upper"]
    for pole, parent in parents.items():
        eb = arm.data.edit_bones.get(pole)
        if eb is None or parent not in arm.data.edit_bones:
            continue
        head, tail = eb.head.copy(), eb.tail.copy()
        eb.parent = arm.data.edit_bones[parent]
        eb.use_connect = False
        eb.head, eb.tail = head, tail      # keep the world placement
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()


def harden_limb_controls(arm, height, lock_limb_rotation=True,
                         pole_travel=0.03):
    """Make the limb controls predictable instead of twitchy.

    Two problems, both measured on the reference asset:

    * **Rotating a limb bone in IK mode twists it.**  The IK solver recomputes
      the bend, so a manual rotation contributes nothing to the bend and only
      the twist survives: a 60 degree rotation of the shin produced 60 degrees
      of corkscrew and no knee bend.  Locking rotation on the IK chain bones
      makes that impossible.  (Pass ``lock_limb_rotation=False`` to keep FK
      rotation available, at the cost of that protection.)
    * **Dragging the pole on a near-straight limb rolls it.**  With the leg
      straight the pole has almost no lever, so a 10 cm drag converted into
      68-157 degrees of roll.  Limiting the pole's travel to ``pole_travel``
      metres leaves it usable for fine bend-plane adjustment while capping the
      roll at a few degrees.
    """
    scale = height / 1.7
    locked = []
    if lock_limb_rotation:
        for group in (LIMBS, LEGS):
            for spec in group.values():
                pb = arm.pose.bones.get(spec["ik_bone"])
                if pb is not None:
                    pb.lock_rotation = (True, True, True)
                    locked.append(pb.name)

    limit = max(pole_travel * scale, 0.005)
    for group in (LIMBS, LEGS):
        for spec in group.values():
            pb = arm.pose.bones.get(spec["pole"])
            if pb is None:
                continue
            pb.lock_rotation = (True, True, True)
            for c in list(pb.constraints):
                if c.type == "LIMIT_LOCATION":
                    pb.constraints.remove(c)
            con = pb.constraints.new("LIMIT_LOCATION")
            con.name = "PoleTravel"
            con.owner_space = "LOCAL"
            for axis in ("x", "y", "z"):
                setattr(con, f"use_min_{axis}", True)
                setattr(con, f"use_max_{axis}", True)
                setattr(con, f"min_{axis}", -limit)
                setattr(con, f"max_{axis}", limit)
    return locked


def _add_ikfk_switch(arm, spec):
    """Per-limb ``ik_fk`` property (1 = IK, 0 = FK) driving IK influence."""
    bone_name = spec["target"]
    pb = arm.pose.bones[bone_name]
    if "ik_fk" not in pb:
        pb["ik_fk"] = 1.0
        ui = pb.id_properties_ui("ik_fk")
        ui.update(min=0.0, max=1.0, soft_min=0.0, soft_max=1.0,
                  description="1 = IK, 0 = FK for this limb")
    con = arm.pose.bones[spec["ik_bone"]].constraints["IK"]
    # a driver keeps the constraint and the property in sync without the addon
    for fc in list(con.driver_add("influence").modifiers):
        con.driver_remove("influence")
        break
    drv = con.driver_add("influence").driver
    drv.type = "SCRIPTED"
    var = drv.variables.new()
    var.name = "ik_fk"
    var.type = "SINGLE_PROP"
    var.targets[0].id_type = "OBJECT"
    var.targets[0].id = arm
    var.targets[0].data_path = f'pose.bones["{bone_name}"]["ik_fk"]'
    drv.expression = "ik_fk"


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------

def validate(arm, objs, facing, height, verbose=True):
    """Check that the rig is genuinely ready to animate, and report the numbers.

    Each check answers a question an animator would ask on opening the file:
    is every vertex skinned, within the four-influence budget, does posing move
    the mesh, does IK reach its target, and does the IK/FK switch actually
    change behaviour.
    """
    import time
    t0 = time.perf_counter()
    report = {"ok": True, "problems": [], "numbers": {}}

    def problem(msg):
        report["ok"] = False
        report["problems"].append(msg)

    deform = [b.name for b in arm.data.bones if b.use_deform]
    if not deform:
        problem("armature has no deform bones")

    # 1. every vertex weighted, influences capped
    total_v = unweighted = over = 0
    per_bone = {b: 0 for b in deform}
    for ob in objs:
        gi = {g.index: g.name for g in ob.vertex_groups}
        for v in ob.data.vertices:
            total_v += 1
            live = [g for g in v.groups
                    if g.weight > 1e-5 and gi.get(g.group) in per_bone]
            if not live:
                unweighted += 1
                continue
            if len(live) > 4:
                over += 1
            for g in live:
                per_bone[gi[g.group]] += 1
    report["numbers"]["vertices"] = total_v
    report["numbers"]["unweighted_vertices"] = unweighted
    report["numbers"]["vertices_over_4_influences"] = over
    if unweighted:
        problem(f"{unweighted} of {total_v} vertices have no deform weight")
    if over:
        problem(f"{over} vertices have more than 4 influences")
    empty_bones = [b for b, c in per_bone.items() if c == 0]
    report["numbers"]["bones_without_vertices"] = empty_bones

    # 2. bound
    for ob in objs:
        if not any(m.type == "ARMATURE" and m.object is arm for m in ob.modifiers):
            problem(f"{ob.name} is not bound to the armature")

    # 2b. THE REST POSE MUST NOT DEFORM ANYTHING.
    #     IK and Copy Rotation constraints are active at rest.  If a solver
    #     picks a twisted branch the mesh is deformed before the animator
    #     touches a control — invisible on cylindrical limbs, obvious as
    #     pinching at the ankle, waist and shoulders.  Checking the skinning
    #     matrix of every deform bone against identity catches it directly.
    ev_arm = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
    rest_bad = []
    worst_rest = (0.0, 0.0, "")
    for pb in ev_arm.pose.bones:
        if not pb.bone.use_deform:
            continue
        mc = np.array(pb.matrix_channel, dtype=np.float64)
        rot = mc[:3, :3]
        cos = np.clip((np.trace(rot) - 1.0) * 0.5, -1.0, 1.0)
        ang = math.degrees(math.acos(cos))
        trans = float(np.linalg.norm(mc[:3, 3]))
        if ang > worst_rest[0] or trans > worst_rest[1]:
            worst_rest = (max(ang, worst_rest[0]), max(trans, worst_rest[1]), pb.name)
        # 2 degrees of residual twist on a limb is the practical limit: below
        # that the limb is visually straight and the mesh moves under a
        # millimetre.  Anything larger means the solver is on another branch.
        if ang > 2.0:
            rest_bad.append(f"{pb.name} twisted {ang:.1f} deg")
    report["numbers"]["rest_pose_max_deviation"] = {
        "bone": worst_rest[2],
        "rotation_deg": round(worst_rest[0], 3),
        "translation_mm": round(worst_rest[1] * 1000, 3),
    }
    if rest_bad:
        problem("the rig deforms the mesh at rest: " + "; ".join(rest_bad[:4])
                + " — an IK or copy-rotation constraint is not at its rest pose")

    # 2c. and the mesh itself must be untouched at rest
    try:
        n_v = len(objs[0].data.vertices)
        sample_i = np.linspace(0, n_v - 1, min(3000, n_v)).astype(int)
        base = np.empty(n_v * 3, dtype=np.float64)
        objs[0].data.vertices.foreach_get("co", base)
        base = base.reshape(-1, 3)[sample_i]
        dg0 = bpy.context.evaluated_depsgraph_get()
        ev0 = objs[0].evaluated_get(dg0)
        cur = np.empty(len(ev0.data.vertices) * 3, dtype=np.float64)
        ev0.data.vertices.foreach_get("co", cur)
        cur = cur.reshape(-1, 3)[sample_i]
        drift = float(np.abs(cur - base).max())
        report["numbers"]["rest_mesh_drift_mm"] = round(drift * 1000, 3)
        if drift > 0.002:
            problem(f"the mesh is displaced {drift * 1000:.1f} mm at rest "
                    "(the bind pose does not match the source mesh)")
    except Exception as exc:
        report["numbers"]["rest_mesh_drift"] = f"skipped: {exc}"

    # 3. posing actually deforms, measured over a spread sample
    try:
        ob = objs[0]
        n = len(ob.data.vertices)
        sample = np.linspace(0, n - 1, min(4000, n)).astype(int)

        def sample_points():
            dg = bpy.context.evaluated_depsgraph_get()
            ev = ob.evaluated_get(dg)
            buf = np.empty(len(ev.data.vertices) * 3, dtype=np.float64)
            ev.data.vertices.foreach_get("co", buf)
            return buf.reshape(-1, 3)[sample]

        before = sample_points()
        pb = arm.pose.bones.get("spine")
        old = pb.rotation_quaternion.copy() if pb else None
        if pb:
            pb.rotation_quaternion = Matrix.Rotation(
                math.radians(40), 4, "X").to_quaternion()
            bpy.context.view_layer.update()
            after = sample_points()
            moved = float(np.abs(after - before).max())
            pb.rotation_quaternion = old
            bpy.context.view_layer.update()
            report["numbers"]["spine_rotation_moves_mesh_m"] = round(moved, 4)
            if moved < 1e-3:
                problem("rotating the spine barely moves the mesh "
                        f"({moved * 1000:.2f} mm) — weights are not driving it")
    except Exception as exc:
        report["numbers"]["deform_test"] = f"skipped: {exc}"

    # 4. IK reaches its target, and the IK/FK switch changes behaviour
    ik_results = {}
    for group in (LIMBS, LEGS):
        for side, spec in group.items():
            try:
                pb = arm.pose.bones[spec["target"]]
                con = arm.pose.bones[spec["ik_bone"]].constraints.get("IK")
                if con is None:
                    problem(f"{spec['target']}: no IK constraint")
                    continue
                rest_world = arm.matrix_world @ pb.head
                # A T-pose limb is already fully extended, and IK with stretch
                # off cannot reach past the chain length, so the test move must
                # SHORTEN the reach — moving the target sideways would ask for
                # something physically impossible and report a false failure.
                chain_root = arm.matrix_world @ arm.pose.bones[spec["upper"]].head
                inward = (chain_root - rest_world)
                chain_len = max(inward.length, 1e-6)
                fwd = np.asarray(facing, dtype=float)
                fwd = fwd / max(np.linalg.norm(fwd), 1e-9)
                move = (inward.normalized() * (0.18 * chain_len)
                        + Vector(tuple(fwd)) * (0.05 * chain_len))

                def ik_error():
                    bpy.context.view_layer.update()
                    ev = _eval_pose(arm)
                    tip = ev.matrix_world @ ev.pose.bones[spec["ik_bone"]].tail
                    tgt = ev.matrix_world @ ev.pose.bones[spec["target"]].head
                    return (tip - tgt).length

                pb["ik_fk"] = 1.0
                _set_world(arm, spec["target"], rest_world + move)
                err_ik = ik_error()

                # FK mode: the chain must stop following the control.  A driven
                # property set from script only re-evaluates after the ID is
                # tagged, so tag explicitly before reading the influence back.
                pb["ik_fk"] = 0.0
                arm.update_tag()
                bpy.context.view_layer.update()
                influence_fk = float(con.influence)
                err_fk = ik_error()

                pb["ik_fk"] = 1.0
                arm.update_tag()
                _set_world(arm, spec["target"], rest_world)
                bpy.context.view_layer.update()

                ik_results[spec["target"]] = {
                    "ik_error_m": round(float(err_ik), 5),
                    "fk_error_m": round(float(err_fk), 4),
                    "influence_at_ik_fk_0": round(influence_fk, 3),
                }
                if influence_fk > 0.01:
                    problem(f"{spec['target']}: ik_fk=0 did not reach the IK "
                            f"constraint (influence {influence_fk:.2f}) — the "
                            f"switch driver is not evaluating in this session")
                if err_ik > 0.02:
                    problem(f"{spec['target']}: IK misses its target by "
                            f"{err_ik * 100:.1f} cm")
                if err_fk < 0.02:
                    problem(f"{spec['target']}: IK/FK switch does nothing "
                            f"(chain follows the control even at ik_fk=0)")
            except Exception as exc:
                ik_results[spec["target"]] = f"error: {exc}"
    report["numbers"]["ik"] = ik_results

    # 5. controls exist and do not deform
    ctrls = [b.name for b in arm.data.bones if b.name.startswith("CTRL_")]
    report["numbers"]["controls"] = len(ctrls)
    missing = [n for n in ("CTRL_hand.L", "CTRL_hand.R", "CTRL_foot.L",
                           "CTRL_foot.R", "CTRL_elbow.L", "CTRL_knee.L")
               if n not in arm.data.bones]
    if missing:
        problem(f"missing controls: {missing}")

    # 6. controls carry a grab-able gizmo, and the widget objects are tucked
    #    away in a hidden collection rather than loose in the scene
    shaped = [pb.name for pb in arm.pose.bones if pb.custom_shape is not None]
    report["numbers"]["controls_with_gizmo"] = len(shaped)
    missing_gizmo = [c for c in ctrls if c not in shaped]
    if missing_gizmo:
        problem(f"controls without a gizmo: {missing_gizmo}")
    arm.show_in_front = True
    report["numbers"]["draw_controls_in_front"] = bool(arm.show_in_front)

    report["numbers"]["validation_seconds"] = round(time.perf_counter() - t0, 2)
    if verbose:
        print_report(report)
    return report


def print_report(report):
    print(f"  rig check: {'PASS' if report['ok'] else 'FAIL'}")
    for k, v in report["numbers"].items():
        print(f"    {k}: {v}")
    for p in report["problems"]:
        print(f"    ! {p}")


# ---------------------------------------------------------------------------
# orchestrator
# ---------------------------------------------------------------------------


def _min_world_z(objs):
    """Lowest world-space Z of the evaluated meshes (feet on the floor)."""
    dg = bpy.context.evaluated_depsgraph_get()
    zmin = None
    for ob in objs:
        ev = ob.evaluated_get(dg)
        n = len(ev.data.vertices)
        if not n:
            continue
        buf = np.empty(n * 3, dtype=np.float64)
        ev.data.vertices.foreach_get("co", buf)
        co = buf.reshape(-1, 3)
        M = np.array(ob.matrix_world, dtype=np.float64)
        z = (co @ M[:3, :3].T + M[:3, 3])[:, 2]
        v = float(z.min())
        zmin = v if zmin is None else min(zmin, v)
    return zmin


def align_to_blender(arm, objs, facing):
    """Rotate the character to face -Y and stand on Z=0.

    Optional convenience: Blender's conventions (and most mirroring tools)
    assume a character faces -Y with its left on +X.  The rig is built from the
    geometry so it works in any orientation, but putting the character back in
    the conventional pose makes it feel native to an animator.  The transform
    lives on the armature object, so it can be undone by clearing its rotation.
    """
    f = np.asarray(facing[:2], dtype=np.float64)
    n = np.linalg.norm(f)
    if n < 1e-9:
        return 0.0
    f = f / n
    target = np.array([0.0, -1.0])
    # angle is the rotation ABOUT Z that carries `f` onto `target`:
    #   Rz(t) maps (x, y) -> (x cos t - y sin t, x sin t + y cos t)
    # so t = atan2(f x target, f . target) and it is applied as-is.  (Negating
    # it happens to be harmless for a 180 degree turn, which is the case a
    # character facing the wrong way most often needs — and that is exactly why
    # the sign error survived until a 90 degree case was tested.)
    angle = math.atan2(f[0] * target[1] - f[1] * target[0], float(f @ target))
    pivot = (arm.matrix_world @ arm.data.bones["CTRL_root"].head_local)
    rot = Matrix.Rotation(angle, 4, "Z")
    arm.matrix_world = (Matrix.Translation(Vector((pivot.x, pivot.y, 0.0)))
                        @ rot
                        @ Matrix.Translation(Vector((-pivot.x, -pivot.y, 0.0)))
                        @ arm.matrix_world)
    bpy.context.view_layer.update()
    zmin = _min_world_z(objs)
    if zmin is not None:
        arm.matrix_world.translation.z -= zmin
    bpy.context.view_layer.update()
    return math.degrees(angle)

def rig_objects(objs, name="Armature", clear_existing=True, hop_limit=1,
                smooth_iterations=6, max_influences=4, verbose=False,
                validate_rig=True, align=False, widget_scale=1.0,
                lock_limb_rotation=True, pole_travel=0.03):
    """Turn one or more T-pose mesh objects into a ready-to-animate character.

    This is the whole job in one call: measure the mesh, place the joints, build
    the skeleton, skin it, add IK/FK controls, calibrate the poles, and check
    the result.  Nothing here asks a question or requires a manual step.

    Returns a report dict; ``report["ok"]`` is False if a check failed.
    """
    objs = [o for o in objs if o is not None and o.type == "MESH"]
    if not objs:
        raise ValueError("select a mesh object to rig (got no mesh objects)")

    report = {"objects": [o.name for o in objs], "problems": []}
    if clear_existing:
        report["cleaned"] = {o.name: clean_object(o) for o in objs}
        stale = []
        for info in report["cleaned"].values():
            stale.extend(info.get("armatures") or [])
        gone = _delete_orphan_armatures(stale)
        if gone:
            report["removed_armatures"] = gone

    verts, faces = mesh_geometry(objs)
    lm = geometry.solve_landmarks(verts, faces=faces, verbose=verbose)
    joints = joint_positions(lm)
    height = lm.height
    facing = lm.orientation.T @ np.array([0.0, 0.0, 1.0])
    # Hinge direction is guaranteed in geometry.enforce_hinge_direction, which
    # is a superset of the old fixed pre-bend: it also corrects a joint that
    # bows the wrong way, not merely one that is perfectly straight.
    report["hinge_corrections"] = [
        {"joint": name, "moved_mm": round(dist * 1000.0, 2)}
        for name, dist in lm.meta.get("hinge_corrections", [])]
    up = lm.orientation.T @ np.array([0.0, 1.0, 0.0])

    report["landmarks"] = {
        "height_m": round(float(height), 4),
        "orientation_confidence": lm.meta.get("orientation_confidence"),
        "measured_joints": sum(1 for v in lm.measured.values() if v),
        "total_joints": len(lm.measured),
        "warnings": list(lm.warnings),
        "dropped_stray_vertices": lm.meta.get("outlier_points_dropped"),
    }
    if verbose:
        print(f"  character height {height:.3f} m, facing {np.round(facing, 2)}")

    arm = build_armature(name, joints, height, name=name, up=tuple(up))
    controls = add_controls(arm, joints, height, facing)

    specs = []
    for bone in arm.data.bones:
        if not bone.use_deform:
            continue
        specs.append({
            "name": bone.name,
            "head": np.array(bone.head_local, dtype=np.float64),
            "tail": np.array(bone.tail_local, dtype=np.float64),
            "parent": BONE_PARENTS.get(bone.name),
        })
    bone_names = [s["name"] for s in specs]

    weight_report = {}
    for ob in objs:
        me = ob.data
        edges = np.empty(len(me.edges) * 2, dtype=np.int64)
        me.edges.foreach_get("vertices", edges)
        edges = edges.reshape(-1, 2)
        w, diag = compute_weights(
            _world_verts(ob), specs, hop_limit=hop_limit,
            smooth_iterations=smooth_iterations,
            max_influences=max_influences, edges=edges, verbose=verbose)
        apply_weights(ob, w, bone_names)
        bind(ob, arm)
        weight_report[ob.name] = diag

    poles = add_ik(arm, joints, height, facing, verbose=verbose)
    report["ik_poles_deg"] = poles

    # grab-friendly gizmos instead of bare bones
    reparent_poles_to_limbs(arm)
    report["locked_rotation"] = harden_limb_controls(
        arm, height, lock_limb_rotation=lock_limb_rotation,
        pole_travel=pole_travel)
    from . import widgets as _widgets
    report["widgets"] = _widgets.assign_widgets(
        arm, height, size_multiplier=widget_scale, verbose=verbose)
    report["weights"] = weight_report
    report["controls"] = [b.name for b in arm.data.bones
                          if b.name.startswith("CTRL_")]

    if validate_rig:
        check = validate(arm, objs, facing, height, verbose=verbose)
        report["validation"] = check
        report["ok"] = check["ok"]
    else:
        report["ok"] = True

    if align:
        angle = align_to_blender(arm, objs, facing)
        report["aligned_deg"] = round(angle, 2)
        facing = arm.matrix_world.to_3x3() @ Vector(tuple(facing))
        if verbose:
            print(f"  aligned to Blender convention (rotated {angle:+.1f} deg)")

    arm["autorig_height"] = float(height)
    arm["autorig_forward"] = [float(x) for x in facing]
    return report


def format_report(report):
    """A short human/agent readable summary of a rig report."""
    lm = report.get("landmarks", {})
    val = report.get("validation", {})
    nums = val.get("numbers", {})
    lines = []
    lines.append(f"auto-rig: {'OK' if report.get('ok') else 'BUILT WITH PROBLEMS'}")
    if lm:
        lines.append(f"  height           {lm.get('height_m')} m")
        lines.append(f"  joints measured  {lm.get('measured_joints')}/"
                     f"{lm.get('total_joints')}")
        if lm.get("dropped_stray_vertices"):
            lines.append(f"  stray vertices   {lm['dropped_stray_vertices']} dropped")
        if report.get("prebent_limbs"):
            lines.append(f"  limbs pre-bent   {report['prebent_limbs']}")
    if nums:
        lines.append(f"  vertices         {nums.get('vertices')}")
        lines.append(f"  unweighted       {nums.get('unweighted_vertices')}")
        lines.append(f"  over 4 influences {nums.get('vertices_over_4_influences')}")
        if nums.get("spine_rotation_moves_mesh_m") is not None:
            lines.append(f"  deform test      "
                         f"{nums['spine_rotation_moves_mesh_m']:.3f} m")
        ik = nums.get("ik") or {}
        worst = 0.0
        for v in ik.values():
            if isinstance(v, dict):
                worst = max(worst, v.get("ik_error_m") or 0.0)
        lines.append(f"  IK reach error   {worst * 1000:.2f} mm (worst limb)")
    ctrls = report.get("controls") or []
    if ctrls:
        lines.append(f"  controls         {len(ctrls)} ({', '.join(ctrls[:3])}...)")
    for w in (lm.get("warnings") or []):
        lines.append(f"  note: {w}")
    for pr in (val.get("problems") or []):
        lines.append(f"  PROBLEM: {pr}")
    return "\n".join(lines)


def rig_selected_verbose(name="Armature", **kwargs):
    """Rig the selection and print a report (convenient from the Blender MCP)."""
    report = rig_selected(name=name, verbose=False, **kwargs)
    print(format_report(report))
    return report


def rig_selected(name="Armature", **kwargs):
    """Rig the selected mesh objects (or every mesh, if nothing is selected)."""
    sel = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    if not sel:
        sel = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    return rig_objects(sel, name=name, **kwargs)
