"""Diagnose why an animation is not moving, inside a real Blender session.

Run this on the file that is misbehaving:

    Blender --background yourfile.blend --python scripts/diagnose_animation.py

or paste it into Blender's Scripting tab and press Run with the file open.

It answers, in order, the questions that actually decide whether playback can
work, and measures the mesh itself rather than trusting the pose bones:

  1. is the animation data present, and is the action bound to a *slot*?
  2. how many keyframes exist, and on which frames?
  3. does the scene's frame range cover those frames?
  4. when the frame changes, does the evaluated mesh actually move?

Each answer prints PASS / WARN / FAIL with the reason, and the last one is the
ground truth the user cares about: "does the figure move".
"""

from __future__ import annotations

import sys

import bpy
import numpy as np


def _round(v, n=4):
    return round(float(v), n)


def _mesh_signature(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    n = len(ev.data.vertices)
    if not n:
        return None
    buf = np.empty(n * 3, dtype=np.float64)
    ev.data.vertices.foreach_get("co", buf)
    return buf.reshape(-1, 3)


def _key_frames(action):
    """All keyframe positions in an action, for both legacy and slotted layouts."""
    frames = set()
    try:
        for fc in action.fcurves:                       # legacy (< 4.4)
            for k in fc.keyframe_points:
                frames.add(round(k.co[0], 3))
    except Exception:
        pass
    try:
        for layer in action.layers:                     # slotted (4.4+)
            for strip in layer.strips:
                try:
                    bags = strip.channelbags
                except Exception:
                    bags = []
                for bag in bags:
                    for fc in bag.fcurves:
                        for k in fc.keyframe_points:
                            frames.add(round(k.co[0], 3))
    except Exception:
        pass
    return sorted(frames)


def _fcurve_count(action):
    n = 0
    try:
        n += len(action.fcurves)
    except Exception:
        pass
    try:
        for layer in action.layers:
            for strip in layer.strips:
                try:
                    for bag in strip.channelbags:
                        n += len(bag.fcurves)
                except Exception:
                    pass
    except Exception:
        pass
    return n


def diagnose(rig=None, mesh=None):
    scene = bpy.context.scene
    print("=" * 72)
    print("ANIMATION DIAGNOSIS")
    print("=" * 72)

    if rig is None:
        rigs = [o for o in scene.objects if o.type == "ARMATURE"]
        if not rigs:
            print("FAIL  no armature in the scene")
            return False
        rig = rigs[0]
    if mesh is None:
        meshes = [o for o in scene.objects if o.type == "MESH"]
        if not meshes:
            print("FAIL  no mesh in the scene")
            return False
        mesh = max(meshes, key=lambda o: len(o.data.vertices))

    print(f"armature: {rig.name}   mesh: {mesh.name} ({len(mesh.data.vertices)} verts)")

    ok = True
    ad = rig.animation_data
    print(f"\n1. animation data on the armature: "
          f"{'yes' if ad else 'NO'}")
    if ad is None:
        print("   FAIL  the armature has no animation data at all — pressing I "
              "should create it, so no key was actually inserted")
        return False

    action = ad.action
    print(f"   action: {action.name if action else 'NONE'}")
    if action is None:
        # expected on a freshly rigged file: no animation has been keyed yet
        print("   NOTE  no action yet — this file has not been keyframed.")
        print("         If you HAVE pressed I, the keyframes went to another "
              "object/datablock, or the keying set inserted nothing.")
        return None

    slot = getattr(ad, "action_slot", None)
    has_slots = hasattr(action, "slots")
    print(f"   action slot bound: {slot.name_display if slot else 'NONE'}"
          f"   (action slots: {[s.name_display for s in action.slots] if has_slots else 'n/a'})")
    if has_slots and slot is None:
        print("   FAIL  the action has a slot system but none is bound to this "
              "armature, so the action evaluates to nothing (a Blender 4.4+ "
              "pitfall when an action is assigned by script)")
        ok = False

    print(f"   NLA tracks: {len(ad.nla_tracks)}  use_nla: {ad.use_nla}")
    if ad.nla_tracks and ad.use_nla and action is None:
        print("   WARN  playback comes from NLA strips, not an action")

    n_curves = _fcurve_count(action)
    frames = _key_frames(action)
    print(f"\n2. keyframes: {n_curves} fcurves, {len(frames)} distinct frames")
    if frames:
        print(f"   frames: {frames[:12]}{' ...' if len(frames) > 12 else ''}")
    if n_curves == 0:
        print("   FAIL  the action exists but holds no fcurves — nothing was "
              "keyed (an empty action is created when I is pressed with nothing "
              "selected)")
        ok = False
    elif len(frames) == 1:
        print(f"   FAIL  every keyframe sits on frame {frames[0]}. Playback will "
              "show one static pose — the frame counter was not actually "
              "advancing between the keyframe presses")
        ok = False

    print(f"\n3. scene frame range: {scene.frame_start} -> {scene.frame_end}"
          f"   (current {scene.frame_current})")
    if frames and (frames[-1] > scene.frame_end or frames[0] < scene.frame_start):
        print(f"   FAIL  keys live in frames {frames[0]}-{frames[-1]} but the "
              f"scene only plays {scene.frame_start}-{scene.frame_end}")
        ok = False

    print(f"\n4. does the mesh actually move between frames?")
    probe = frames if len(frames) >= 2 else [scene.frame_start, scene.frame_end]
    probe = [probe[0], probe[len(probe) // 2], probe[-1]]
    sigs = []
    for f in probe:
        scene.frame_set(int(f))
        bpy.context.view_layer.update()
        co = _mesh_signature(mesh)
        if co is None:
            print("   FAIL  mesh evaluates to zero vertices")
            return False
        sigs.append(co)
    drift = [float(np.abs(sigs[i + 1] - sigs[i]).max()) for i in range(len(sigs) - 1)]
    for i, f in enumerate(probe):
        print(f"   frame {int(f):5d}: mesh centroid "
              f"{np.round(sigs[i].mean(axis=0), 3)}")
    print(f"   max vertex motion between probes: "
          f"{max(drift) * 1000:.2f} mm")
    if max(drift) < 0.0005:
        print("   FAIL  the mesh does not move at all — the keyed channels do "
              "not drive the deformation")
        ok = False
    else:
        print("   PASS  the mesh moves with the animation")

    print("\n" + "=" * 72)
    print("RESULT:", "animatable — the problem is not in the rig" if ok
          else "an animation problem was found (see FAIL lines above)")
    print("=" * 72)
    return ok


def main():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    ok = diagnose()
    if "bpy" in sys.modules:
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
