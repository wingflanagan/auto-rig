"""Blender UI for auto-rig: one button, plus the options worth exposing.

Only imported from :func:`autorig.register`, so the package stays importable
outside Blender.
"""

from __future__ import annotations

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup

from . import blender_rig

REPORT_KEY = "autorig_report_json"


def _report(context):
    """The last rig report, parsed from JSON.

    The report is stored as a JSON string rather than as a custom property
    directly: Blender's ID-property system cannot represent the nested
    dictionaries and mixed lists the report contains, and assigning one crashes
    Blender outright (seen as an idp_from_PyMapping segfault).  JSON is also
    exactly what the CLI and the MCP path want.
    """
    import json
    raw = context.scene.get(REPORT_KEY)
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except Exception:
        return {}


def _store_report(context, report):
    import json

    def clean(obj):
        if isinstance(obj, dict):
            return {str(k): clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [clean(v) for v in obj]
        if isinstance(obj, (str, bool, int, float)) or obj is None:
            return obj
        return str(obj)

    from . import __version__
    payload = clean(report)
    payload["tool_version"] = __version__
    context.scene[REPORT_KEY] = json.dumps(payload)


class AutoRigSettings(PropertyGroup):
    armature_name: StringProperty(
        name="Armature Name", default="Armature",
        description="Name for the generated armature object")
    clear_existing: BoolProperty(
        name="Replace Existing Rig", default=True,
        description="Remove existing vertex groups and armature modifiers first. "
                    "Leave off to keep another rig's weights intact")
    align_blender: BoolProperty(
        name="Align to Blender Convention", default=False,
        description="Rotate the character to face -Y with the feet on Z=0. "
                    "Off by default so your asset is not moved")
    smooth_iterations: FloatProperty(
        name="Weight Smoothing", default=6.0, min=0.0, max=40.0, step=1.0,
        description="Laplacian passes over the skin weights. Higher is softer "
                    "but can bleed influences across a joint")
    lock_limb_rotation: BoolProperty(
        name="Lock Limb Rotation", default=True,
        description="Stop the shin/forearm/thigh/upper arm from being rotated "
                    "by hand. With IK active a manual rotation only twists the "
                    "limb (corkscrew) instead of bending it. Turn this off if "
                    "you want to pose those bones in FK mode")
    widget_scale: FloatProperty(
        name="Control Size", default=1.0, min=0.3, max=3.0, step=10,
        description="Size of the control gizmos. Raise it if the handles are "
                    "hard to click on a small screen")
    hop_limit: FloatProperty(
        name="Weight Reach (bone hops)", default=1.0, min=1.0, max=3.0, step=1.0,
        description="How far along the skeleton a bone may reach. 1 keeps the "
                    "left leg from pulling the right; 2 is softer and slightly "
                    "riskier on close-together limbs")


class AUTORIG_OT_rig(Operator):
    """Build a complete IK/FK rig for the selected T-pose humanoid mesh"""
    bl_idname = "autorig.rig"
    bl_label = "Auto-Rig Selected"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return any(o.type == "MESH" for o in context.scene.objects) and \
            context.mode in {"OBJECT", "EDIT"}

    def execute(self, context):
        s = context.scene.autorig
        sel = [o for o in context.selected_objects if o.type == "MESH"]
        if not sel:
            sel = [o for o in context.scene.objects if o.type == "MESH"]
            if not sel:
                self.report({"ERROR"}, "No mesh in the scene to rig")
                return {"CANCELLED"}
            self.report({"INFO"}, "Nothing selected — rigging every mesh in the scene")

        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        try:
            report = blender_rig.rig_objects(
                sel, name=s.armature_name, clear_existing=s.clear_existing,
                hop_limit=int(s.hop_limit),
                smooth_iterations=int(s.smooth_iterations),
                widget_scale=float(s.widget_scale),
                lock_limb_rotation=bool(s.lock_limb_rotation),
                verbose=True)
        except Exception as exc:      # noqa: BLE001 - surface it to the user
            import traceback
            traceback.print_exc()
            self.report({"ERROR"}, f"Auto-rig failed: {exc}")
            return {"CANCELLED"}

        _store_report(context, report)
        if not report.get("ok"):
            self.report({"WARNING"},
                        "Rig built, but the check found problems — see the panel")
        else:
            self.report({"INFO"},
                        f"Rigged {len(sel)} mesh(es): "
                        f"{len(report.get('controls', []))} controls, "
                        f"{report['landmarks']['height_m']:.2f} m tall")
        return {"FINISHED"}


class AUTORIG_OT_ikfk(Operator):
    """Switch one limb between IK (1) and FK (0)"""
    bl_idname = "autorig.ik_fk"
    bl_label = "IK/FK Switch"
    bl_options = {"REGISTER", "UNDO"}

    limb: StringProperty()
    value: FloatProperty(default=1.0, min=0.0, max=1.0)

    def execute(self, context):
        arm = context.object if context.object and context.object.type == "ARMATURE" \
            else next((o for o in context.scene.objects if o.type == "ARMATURE"), None)
        if arm is None:
            self.report({"ERROR"}, "No armature")
            return {"CANCELLED"}
        pb = arm.pose.bones.get(self.limb)
        if pb is None or "ik_fk" not in pb:
            self.report({"ERROR"}, f"{self.limb} has no IK/FK switch")
            return {"CANCELLED"}
        pb["ik_fk"] = self.value
        # a driven property only re-evaluates after the ID is tagged, which is
        # exactly what a panel click should guarantee
        arm.update_tag()
        context.view_layer.update()
        return {"FINISHED"}


def _version():
    from . import __version__
    return __version__


class AUTORIG_OT_widget_scale(Operator):
    """Resize the control gizmos on the selected rig"""
    bl_idname = "autorig.widget_scale"
    bl_label = "Resize Controls"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from . import widgets as wgt
        arm = context.object if context.object and context.object.type == "ARMATURE" \
            else next((o for o in context.scene.objects if o.type == "ARMATURE"), None)
        if arm is None:
            self.report({"ERROR"}, "No armature")
            return {"CANCELLED"}
        scale = context.scene.autorig.widget_scale
        wgt.assign_widgets(arm, float(arm.get("autorig_height", 1.7)),
                           size_multiplier=scale, verbose=False)
        self.report({"INFO"}, f"Control gizmos scaled to {scale:.2f}x")
        return {"FINISHED"}


class AUTORIG_OT_select_controls(Operator):
    """Select every control bone, so the whole figure can be moved at once"""
    bl_idname = "autorig.select_controls"
    bl_label = "Select Controls"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = context.object if context.object and context.object.type == "ARMATURE" \
            else next((o for o in context.scene.objects if o.type == "ARMATURE"), None)
        if arm is None:
            self.report({"ERROR"}, "No armature")
            return {"CANCELLED"}
        # the armature has to be the active object before entering Pose Mode
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        for ob in context.scene.objects:
            ob.select_set(ob is arm)
        context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode="POSE")
        for pb in arm.pose.bones:
            want = pb.name.startswith("CTRL_")
            # selection lives on PoseBone in Blender 4.2+/5.x and on Bone in
            # older releases; support both rather than pinning one version
            if hasattr(pb, "select"):
                pb.select = want
            else:                                    # pragma: no cover
                pb.bone.select = want
        self.report({"INFO"}, "Selected all CTRL_ bones")
        return {"FINISHED"}


def action_summary(arm):
    """(n_curves, sorted keyframe list) for the armature's action, or (0, [])."""
    ad = arm.animation_data if arm else None
    if ad is None or ad.action is None:
        return 0, []
    action = ad.action
    frames, curves = set(), 0
    try:                                             # legacy fcurves
        curves += len(action.fcurves)
        for fc in action.fcurves:
            frames.update(round(k.co[0], 3) for k in fc.keyframe_points)
    except Exception:
        pass
    try:                                             # slotted actions (4.4+)
        for layer in action.layers:
            for strip in layer.strips:
                try:
                    bags = strip.channelbags
                except Exception:
                    bags = []
                for bag in bags:
                    curves += len(bag.fcurves)
                    for fc in bag.fcurves:
                        frames.update(round(k.co[0], 3) for k in fc.keyframe_points)
    except Exception:
        pass
    return curves, sorted(frames)


class AUTORIG_OT_key_controls(Operator):
    """Insert a keyframe on every control at the current frame"""
    bl_idname = "autorig.key_controls"
    bl_label = "Key All Controls"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = context.object if context.object and context.object.type == "ARMATURE" \
            else next((o for o in context.scene.objects if o.type == "ARMATURE"), None)
        if arm is None:
            self.report({"ERROR"}, "No armature")
            return {"CANCELLED"}

        # keys every control whatever is selected: pressing "i" keys only the
        # *selected* bones, which silently does nothing when the selection has
        # moved on or nothing is selected at all
        frame = context.scene.frame_current
        n = 0
        for pb in arm.pose.bones:
            if not pb.name.startswith("CTRL_"):
                continue
            pb.keyframe_insert("location", frame=frame, group=pb.name)
            pb.keyframe_insert("rotation_quaternion", frame=frame, group=pb.name)
            pb.keyframe_insert("scale", frame=frame, group=pb.name)
            n += 1
        curves, frames = action_summary(arm)
        self.report({"INFO"},
                    f"Keyed {n} controls at frame {frame}; "
                    f"action now has {len(frames)} keyed frame(s)")
        return {"FINISHED"}


class AUTORIG_PT_panel(Panel):
    bl_label = "Auto-Rig"
    bl_idname = "AUTORIG_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Auto-Rig"

    def draw(self, context):
        layout = self.layout
        s = context.scene.autorig

        # the version is visible so "am I running the build with the fix in it?"
        # is answerable from inside Blender instead of by guessing
        layout.label(text=f"Auto-Rig v{_version()}", icon="INFO")

        col = layout.column(align=True)
        col.prop(s, "armature_name")
        col.prop(s, "clear_existing")
        col.prop(s, "align_blender")
        col.prop(s, "hop_limit")
        col.prop(s, "smooth_iterations")
        col.prop(s, "widget_scale")
        col.prop(s, "lock_limb_rotation")

        layout.separator()
        row = layout.row()
        row.scale_y = 1.6
        row.operator("autorig.rig", icon="ARMATURE_DATA")

        row = layout.row(align=True)
        row.operator("autorig.widget_scale", icon="FULLSCREEN_ENTER")
        row.operator("autorig.select_controls", icon="RESTRICT_SELECT_OFF")

        # --- animation state, so "am I actually keying anything?" is visible
        arm = next((o for o in context.scene.objects if o.type == "ARMATURE"), None)
        curves, frames = action_summary(arm)
        abox = layout.box()
        if curves == 0:
            abox.label(text="No keyframes yet", icon="KEY_HLT")
        else:
            abox.label(text=f"{len(frames)} keyed frame(s), {curves} channels",
                       icon="KEY_HLT")
            if len(frames) > 1:
                abox.label(text=f"frames {frames[0]:.0f} – {frames[-1]:.0f}")
            else:
                abox.label(text="all keys on ONE frame — playback cannot move",
                           icon="ERROR")
            end = context.scene.frame_end
            if frames and frames[-1] > end:
                abox.label(text=f"keys go past frame_end ({end:.0f})", icon="ERROR")
        r = abox.row(align=True)
        r.operator("autorig.key_controls", icon="KEYFRAME_INSERT")

        rep = _report(context)
        if not rep:
            layout.label(text="Put a T-pose character in the scene", icon="INFO")
            return

        layout.separator()
        box = layout.box()
        lm = rep.get("landmarks", {})
        ok = rep.get("ok")
        box.label(text="Ready to animate" if ok else "Built with warnings",
                  icon="CHECKMARK" if ok else "ERROR")
        if lm:
            box.label(text=f"Height {lm.get('height_m')} m")
            box.label(text=f"Joints measured "
                           f"{lm.get('measured_joints')}/{lm.get('total_joints')}")
            conf = lm.get("orientation_confidence")
            if conf is not None:
                box.label(text=f"Orientation confidence {conf:.2f}")

        w = rep.get("weights") or {}
        if w:
            first = next(iter(w.values()))
            box.label(text=f"Unweighted verts {first.get('unweighted_vertices')}")
            box.label(text=f"Max influences {first.get('max_influences_used')}")

        val = rep.get("validation") or {}
        nums = val.get("numbers") or {}
        if nums.get("spine_rotation_moves_mesh_m") is not None:
            box.label(text=f"Deform test {nums['spine_rotation_moves_mesh_m']:.3f} m")
        if nums.get("rest_mesh_drift_mm") is not None:
            box.label(text=f"Rest drift {nums['rest_mesh_drift_mm']:.2f} mm")

        for p in (lm.get("warnings") or [])[:4]:
            box.label(text=p, icon="INFO")
        for p in (val.get("problems") or [])[:6]:
            box.label(text=p, icon="ERROR")

        layout.separator()
        col = layout.column(align=True)
        col.label(text="IK / FK per limb")
        for limb in ("CTRL_hand.L", "CTRL_hand.R", "CTRL_foot.L", "CTRL_foot.R"):
            row = col.row(align=True)
            row.label(text=limb.replace("CTRL_", ""))
            op = row.operator("autorig.ik_fk", text="IK")
            op.limb = limb
            op.value = 1.0
            op = row.operator("autorig.ik_fk", text="FK")
            op.limb = limb
            op.value = 0.0


classes = (AutoRigSettings, AUTORIG_OT_rig, AUTORIG_OT_ikfk,
           AUTORIG_OT_widget_scale, AUTORIG_OT_select_controls,
           AUTORIG_OT_key_controls, AUTORIG_PT_panel)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.autorig = bpy.props.PointerProperty(type=AutoRigSettings)


def unregister():
    del bpy.types.Scene.autorig
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
