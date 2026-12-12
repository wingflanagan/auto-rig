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

# Maps each IK control bone name to a human-readable label for the panel.
_LIMB_LABELS = {
    "CTRL_hand.L":  "Left hand",
    "CTRL_hand.R":  "Right hand",
    "CTRL_foot.L":  "Left foot",
    "CTRL_foot.R":  "Right foot",
}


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
        name="Weight Smoothing", default=40.0, min=0.0, max=200.0, step=10.0,
        description="How hard to even out the weight gradient left by the bone "
                    "envelopes. Only regions whose weights change too fast for "
                    "the surface are touched, so the hands and feet keep their "
                    "definition. Higher is softer; 0 ships the raw envelopes")
    lock_limb_rotation: BoolProperty(
        name="Lock Limb Rotation", default=False,
        description="Prevent direct rotation of shin/forearm bones. "
                    "In IK mode those bones are driven by the IK target, so "
                    "rotating them by hand only twists the limb (corkscrew). "
                    "OFF by default so FK posing works out of the box. "
                    "Turn ON only if you are exclusively using IK and the "
                    "accidental-twist problem bothers you")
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
        skipped = []
        if sel:
            sel, skipped = blender_rig._visible_meshes(sel)
        else:
            sel, skipped = blender_rig.select_meshes_for_rig()
            if not sel:
                self.report({"ERROR"}, "No mesh in the scene to rig")
                return {"CANCELLED"}
            self.report({"INFO"},
                        f"Nothing selected — rigging the main mesh, {sel[0].name}")
        if skipped:
            self.report({"INFO"},
                        "not rigged: " + ", ".join(str(s) for s in skipped))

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

        if skipped:
            report["skipped_objects"] = skipped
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
    """Switch one limb between IK (1) and FK (0), snapping the pose so it doesn't jump"""
    bl_idname = "autorig.ik_fk"
    bl_label = "IK/FK Switch"
    bl_options = {"REGISTER", "UNDO"}

    limb: StringProperty()
    value: FloatProperty(default=1.0, min=0.0, max=1.0)

    @classmethod
    def poll(cls, context):
        return True

    def execute(self, context):
        arm = context.object if context.object and context.object.type == "ARMATURE" \
            else next((o for o in context.scene.objects if o.type == "ARMATURE"), None)
        if arm is None:
            self.report({"ERROR"}, "No armature in scene")
            return {"CANCELLED"}
        pb = arm.pose.bones.get(self.limb)
        if pb is None or "ik_fk" not in pb:
            self.report({"ERROR"}, f"{self.limb} has no IK/FK switch — re-rig the character")
            return {"CANCELLED"}
        try:
            from . import blender_rig
            info = blender_rig.snap_ikfk(arm, self.limb, to_ik=bool(self.value >= 0.5))
        except Exception as exc:
            # Do NOT fall back to a bare mode switch: that is precisely the pose
            # jump this operator exists to prevent, and the animator would get a
            # mangled frame plus a warning instead of an unchanged pose.
            import traceback
            traceback.print_exc()
            self.report({"ERROR"},
                        f"Snap failed, mode left unchanged: {exc}")
            return {"CANCELLED"}
        if info.get("joint", 0.0) > 1.0 or info.get("end", 0.0) > 1.0:
            self.report({"WARNING"},
                        f"Switched with {info['joint']:.1f} mm at the joint, "
                        f"{info['end']:.1f} mm at the wrist/ankle")
        return {"FINISHED"}


def _version():
    from . import __version__
    return __version__


class AUTORIG_OT_widget_scale(Operator):
    """Resize the control gizmos on the selected rig"""
    bl_idname = "autorig.widget_scale"
    bl_label = "Resize Controls"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return True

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

    @classmethod
    def poll(cls, context):
        return True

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

    @classmethod
    def poll(cls, context):
        return True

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

    # Stay visible in Object Mode (for rigging) and Pose Mode (for posing).
    # Without an explicit poll, the N-panel hides the tab the moment the user
    # switches into Pose Mode, which is exactly when the IK/FK controls matter.
    @classmethod
    def poll(cls, context):
        return context.mode in {"OBJECT", "EDIT_ARMATURE", "POSE"}

    def draw(self, context):
        layout = self.layout
        s = context.scene.autorig
        mode = context.mode

        # the version is visible so "am I running the build with the fix in it?"
        # is answerable from inside Blender instead of by guessing
        layout.label(text=f"Auto-Rig v{_version()}", icon="INFO")

        # ------------------------------------------------------------------
        # Rig-build settings — only shown outside Pose Mode so they don't
        # clutter the panel while the animator is posing.
        # ------------------------------------------------------------------
        if mode != "POSE":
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

        # ------------------------------------------------------------------
        # Animation state — always visible so the animator can key at any time
        # ------------------------------------------------------------------
        # In Pose Mode context.object IS the armature; fall back to scene
        # search otherwise.  Using the wrong object reference is what causes
        # arm.pose.bones to throw and silently kill the rest of draw().
        if mode == "POSE" and context.object and context.object.type == "ARMATURE":
            arm = context.object
        else:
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
        try:
            r.operator("autorig.key_controls", icon="KEYFRAME_INSERT")
        except Exception:
            r.label(text="Key Controls unavailable")

        # ------------------------------------------------------------------
        # IK / FK status — always visible; reads live values from the rig
        # ------------------------------------------------------------------
        layout.separator()
        layout.label(text="IK / FK", icon="ARMATURE_DATA")

        if arm is None:
            layout.label(text="No armature in scene", icon="INFO")
        else:
            try:
                self._draw_ikfk(layout, arm)
            except Exception as e:
                layout.label(text=f"IK/FK error: {e}", icon="ERROR")

        # ------------------------------------------------------------------
        # Rig quality numbers — only when a report exists
        # ------------------------------------------------------------------
        rep = _report(context)
        if rep and mode != "POSE":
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
                box.label(
                    text=f"Deform test {nums['spine_rotation_moves_mesh_m']:.3f} m")
            if nums.get("rest_mesh_drift_mm") is not None:
                box.label(text=f"Rest drift {nums['rest_mesh_drift_mm']:.2f} mm")

            for p in (lm.get("warnings") or [])[:4]:
                box.label(text=p, icon="INFO")
            for p in (val.get("problems") or [])[:6]:
                box.label(text=p, icon="ERROR")

    # ------------------------------------------------------------------
    # IK/FK row helper
    # ------------------------------------------------------------------
    @staticmethod
    def _draw_ikfk(layout, arm):
        """Draw one row per limb showing its current mode and a single toggle button.

        The active mode is shown as a text label.  Only the *other* mode is
        shown as a button.  This avoids the disabled/depress rendering trap
        where a greyed-out or depressed button looks like nothing is there.
        """
        col = layout.column(align=True)
        for bone_name, label in _LIMB_LABELS.items():
            pb = arm.pose.bones.get(bone_name)
            row = col.row(align=True)
            row.label(text=label)

            if pb is None or "ik_fk" not in pb:
                row.label(text="not rigged")
                continue

            is_ik = float(pb.get("ik_fk", 1.0)) >= 0.5

            if is_ik:
                # Currently IK — show mode label, then button to switch to FK
                row.label(text="IK")
                op = row.operator("autorig.ik_fk", text="→ FK")
                op.limb = bone_name
                op.value = 0.0
            else:
                # Currently FK — show mode label, then button to switch to IK
                row.label(text="FK")
                op = row.operator("autorig.ik_fk", text="→ IK")
                op.limb = bone_name
                op.value = 1.0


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
