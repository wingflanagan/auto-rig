"""autorig — automatic T-pose humanoid rigging for Blender.

One package, three entry points:

* **Blender addon** — install this folder as an add-on; an "Auto-Rig" tab
  appears in the 3D View sidebar with a single button.
* **CLI** — ``python autorig_cli.py character.glb`` (finds Blender and runs it
  headless for you).
* **MCP / script** — ``import autorig; autorig.rig_selected()`` from any Blender
  Python context, including the Blender MCP's ``execute_blender_code``.

Inside Blender the rigging API is:

    autorig.rig(objs, name="Armature")   # rig a list of mesh objects
    autorig.rig_selected()               # rig the current selection
    autorig.analyse(objs)                # measure only, change nothing

The pure-geometry half (:mod:`autorig.geometry`) never imports bpy, so it can be
tested and reused outside Blender.
"""

from . import geometry

__version__ = "0.1.0"

RIGGING_AVAILABLE = False
_IMPORT_ERROR = None

try:                                  # bpy only exists inside Blender
    from . import blender_rig as _br

    RIGGING_AVAILABLE = True
    rig = _br.rig_objects
    rig_selected = _br.rig_selected
    rig_selected_verbose = _br.rig_selected_verbose
    format_report = _br.format_report
    validate = _br.validate
except Exception as _exc:              # pragma: no cover - outside Blender
    _IMPORT_ERROR = _exc

    def rig(*args, **kwargs):
        raise RuntimeError(
            "autorig.rig() needs Blender's bpy. Run it inside Blender, use "
            "autorig_cli.py, or use the pure geometry helpers in "
            f"autorig.geometry. Import error was: {_IMPORT_ERROR}")


def analyse(objs=None):
    """Measure a scene's mesh and return the landmarks without building a rig."""
    if not RIGGING_AVAILABLE:
        raise RuntimeError("analyse() needs Blender; autorig.geometry works anywhere")
    import bpy
    from . import blender_rig as br
    objs = objs or [o for o in bpy.context.scene.objects if o.type == "MESH"]
    verts, faces = br.mesh_geometry(objs)
    return geometry.solve_landmarks(verts, faces=faces)


# ---------------------------------------------------------------------------
# Blender add-on registration
# ---------------------------------------------------------------------------
bl_info = {
    "name": "Auto-Rig: T-pose Humanoid",
    "author": "Codewhale",
    "version": (0, 1, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > Auto-Rig",
    "description": "One-click IK/FK rig for a T-pose humanoid, robust to "
                   "AI-generated geometry",
    "category": "Rigging",
}


def register():
    from . import ui
    ui.register()


def unregister():
    from . import ui
    ui.unregister()
