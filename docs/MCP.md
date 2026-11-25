# Using auto-rig from an MCP agent

The tool is a Blender add-on plus a CLI; there is no separate server to run. Any
agent that can execute Python inside Blender — including the Blender MCP's
`execute_blender_code` — can drive it directly.

## One-call recipe

With the add-on installed (`./autorig_cli.py --install-addon`), this single call
rigs the selected mesh (or every mesh in the scene if nothing is selected) and
prints a report:

```python
import autorig
autorig.rig_selected_verbose()
```

Returns, for example:

```
auto-rig: OK
  height           1.7000 m
  joints measured  15/29
  vertices         164025
  unweighted       0
  over 4 influences 0
  deform test      0.432 m
  IK reach error   0.03 mm (worst limb)
  controls         9 (CTRL_root, CTRL_hand.L, CTRL_elbow.L...)
```

## If `import autorig` fails

The add-on may not be enabled in that session. Either enable it, or put the
project on `sys.path` first:

```python
import sys
sys.path.insert(0, "/path/to/ai-auto-rig")
import autorig
autorig.rig_selected_verbose()
```

## More control

```python
import autorig

# specific objects, custom armature name, align to Blender convention
report = autorig.rig([bpy.data.objects["Body"]], name="HeroRig", align=True)

# measure only — changes nothing, tells you what it would do
lm = autorig.analyse()
print(lm.summary())
print(lm.warnings)
```

`report` is a plain dict (`ok`, `landmarks`, `weights`, `validation`,
`ik_poles_deg`, `controls`), so an agent can read individual numbers rather than
parse text.

## Typical agent flow

1. `bpy.ops.import_scene.gltf(filepath="character.glb")`
2. `import autorig; autorig.rig_selected_verbose()`
3. Read the printed report. If `ok` is false, the `PROBLEM:` lines say exactly
   which check failed.
4. Save: `bpy.ops.wm.save_as_mainfile(filepath="character_rigged.blend")`
5. Optionally pose and render to check it by eye — see `scripts/pose_test.py`.

## Checking an animation

`autorig` ships a diagnostic for "I keyframed but nothing moves":

```python
import importlib.util
spec = importlib.util.spec_from_file_location(
    "diag", "/path/to/ai-auto-rig/scripts/diagnose_animation.py")
diag = importlib.util.module_from_spec(spec); spec.loader.exec_module(diag)
diag.diagnose()          # prints a PASS/FAIL report, returns True/False/None
```

## Notes

- The add-on and the MCP do not conflict: the add-on is a UI wrapper around the
  same `autorig.rig()` call, so an MCP-driven rig behaves exactly like one built
  from the panel.
- Rendering inside the MCP session is fine; `autorig.render.render_views(dir,
  obj)` writes four orthographic PNGs.
