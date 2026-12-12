# Auto-Rig — automatic IK/FK rigging for T-pose humanoids in Blender

Point it at a T-posed character and it produces a rig you can animate
immediately: a human skeleton, IK arms and legs with pole targets, FK spine, and
skin weights. No prompts, no bone painting, no menu spelunking.

It is built for **AI-generated geometry** — meshes that are blob-like,
non-manifold, inconsistently wound, unevenly sampled, off-centre, mis-scaled, or
carrying stray vertices. Those cases are handled and reported, not crashed on.

Verified end to end on a real 164,025-vertex AI reconstruction (Blender 5.3,
macOS): 0 unweighted vertices, 0 vertices over the four-influence budget, IK
reaching its target within 0.03 mm, elbows bending backward and knees forward,
and the mesh undeformed at rest to within 0.17 mm.

---

## What you get

A basic human armature — no face, no fingers, 22 deforming bones:

```
pelvis → spine → spine1 → chest → neck → head
   ├── clavicle.L/R → upper_arm → forearm → hand
   └── thigh.L/R → shin → foot → toe
```

and nine controls, all non-deforming, so posing never deforms the mesh by
accident:

| control | gizmo | what it does |
| --- | --- | --- |
| `CTRL_root` | orange box around the pelvis | moves the whole character |
| `CTRL_hand.L/R` | ring + arrow at the wrist | IK target — drag to place the hand |
| `CTRL_foot.L/R` | ring + post at the ankle | IK target — drag to place the foot |
| `CTRL_elbow.L/R` | small bead beside the elbow | bend-plane finisher — **drag sideways only** (travel-limited) |
| `CTRL_knee.L/R` | small bead beside the knee | bend-plane finisher — **drag sideways only** (travel-limited) |

Controls are **not bare bones**: each one draws a custom gizmo, so there is a
large, obvious thing to click instead of a thin bone buried in the mesh. Gizmos
draw **in front of the mesh**, so the character body never steals the click.
Size them with **Control Size** in the panel if they are hard to grab.

Spine, neck, head, clavicles, hands and toes are FK: rotate them directly.

**IK/FK per limb, and switching does not move the pose.** Each IK control
carries an `ik_fk` property: `1` = IK, `0` = FK. The panel's **→ IK** / **→ FK**
buttons *snap* the limb across, so the character does not jump: measured on the
deformed mesh, the worst vertex movement across a switch is **under 0.01 mm** in
both directions, on every limb (the built-in check reports it). See
[Snapping between IK and FK](#snapping-between-ik-and-fk).

`ik_fk` also drives the IK constraint's influence directly, so keyframing it is
how you *blend* between the two systems (0.5 = half). A blend is a morph, not a
snap — use the buttons when the pose must not change.

---

## Install

### 1. The add-on (recommended)

One command:

```sh
cd /path/to/ai-auto-rig
./autorig_cli.py --install-addon
```

It builds and installs the add-on into Blender, enables it, and saves your
preferences. Restart Blender if the tab does not appear. Uses `$AUTORIG_BLENDER`
or `$BLENDER` if set, otherwise finds Blender automatically.

**Updating is the same command.** It rebuilds the zip from source first, so it
always installs the code that is on disk — never a stale `dist/` artifact.

> **A running Blender does not pick up new code.** Reinstalling replaces files,
> but Blender keeps the module it already loaded in memory; disabling and
> re-enabling the add-on does *not* reload it either. After updating, restart
> Blender (or run the reload snippet the installer prints). The panel header
> shows the version it is running (`Auto-Rig v…`), so you can always see which build is
> actually loaded.

Or install by hand:

1. `./scripts/build_addon.py` → creates `dist/autorig-<version>.zip`
2. In Blender: **Edit → Preferences → Add-ons → ⌄ (top right) → Install from Disk…**
3. Pick `dist/autorig-<version>.zip`, then tick the checkbox next to
   **Auto-Rig: T-pose Humanoid**.

Then open the **3D Viewport**, press **N**, and choose the **Auto-Rig** tab.

Requirements: Blender 4.2 or newer (developed and verified on 5.3).
Nothing to `pip install` — it uses the `numpy` that ships with Blender.

### 2. Command line

```sh
./autorig_cli.py character.glb                  # → character_rigged.blend
./autorig_cli.py character.glb --render preview # + four PNG views
./autorig_cli.py character.fbx -o hero.blend --align
```

It locates Blender and re-runs itself inside it, so you only need a shell.
`.glb`, `.gltf`, `.fbx`, `.obj` and `.blend` are accepted. If several meshes are
in the file, the largest is rigged (the rest are named in the output). Exit code
is `0` only if the built-in checks passed.

Useful flags: `--align` (rotate the character to face −Y with its feet on
Z = 0), `--hop-limit`, `--smooth`, `--json report.json`, `--armature-name`.

### 3. From an MCP agent / any Blender Python context

With the add-on enabled, `autorig` is importable inside Blender:

```python
import autorig
autorig.rig_selected_verbose()      # rigs the selection, prints a report
```

Or without the add-on, put this project on `sys.path` first.

If you use the Blender MCP, this is a single `execute_blender_code` call — see
[docs/MCP.md](docs/MCP.md).

---

## Use

**Add-on:** select your T-pose character and press **N → Auto-Rig →
Auto-Rig Selected**. With nothing selected it rigs the largest mesh in the scene
and names anything it left alone — select several meshes if your character is
built from more than one.

**Then animate:**

0. Tip: **Select Controls** in the panel selects all nine controls at once, so
   you can grab the whole figure without hunting for bones.

### How to bend a knee or elbow

**Move the foot or the hand.** That is the whole trick, and it is the reliable
way:

- to bend a knee, raise/move `CTRL_foot` — the knee bends forward and the foot
  follows;
- to bend an elbow, bring `CTRL_hand` toward the chest — the elbow bends
  backward.

Measured on the reference asset, stepping up a curb (18 cm forward, 18 cm up):
the knee stays within **4 mm** of the leg line with **under 1°** of shin or
thigh roll. A near-maximum step (45 cm forward, 30 cm up) stays within 4.3 cm
and 12°. Moving the foot sideways as well as up tilts the plane by design — the
leg follows the foot — and the knee bead trims it. Moving the hand keeps the
elbow behind the chord (`dot` −0.84…−0.93).

If a knee ever does bow outward on a long step, it is a bend-*plane* problem,
not a rotation problem: nudge `CTRL_knee`, do not rotate the shin.

**Do not rotate the shin or forearm while IK is driving them.** With IK active
the solver recomputes the bend, so a manual rotation contributes *no* bend — only
the twist survives. Limb rotation is free by default so FK posing works; if you
are animating a limb purely with IK, tick **Lock Limb Rotation** in the panel to
make that mistake impossible.

### Snapping between IK and FK

Pose a limb with the hand/foot control (IK), or rotate the limb bones (FK) —
then use the **→ FK** / **→ IK** buttons in the panel. The pose is preserved:
the tool moves the IK target onto the wrist, drives the bend-pole until the IK
elbow lands exactly where FK had it, and only then hands over. The reverse
direction copies the solver's own result onto the FK bones.

Plain distance-based snapping is not enough for this, and the two reasons are
worth knowing because they are what made the switch jump before:

- every IK constraint carries a calibrated **pole angle** per limb (−178° to
  −9° on the reference asset), and the solver applies it as a rotation about the
  limb axis. Aiming the pole "along the bend" therefore lands the joint off by
  that angle — tens of millimetres at the knee;
- the pole bead's travel limit (±3 cm) would veto the move the snap needs, so
  the snap re-centres the limit on wherever it puts the bead.

One thing a snap cannot carry across: **twist around the limb's own axis.** A
two-bone IK chain has no twist degree of freedom — it is solved from joint
positions and the bend plane — so if you rolled the arm about its length in FK,
that roll has nowhere to live in IK. Joint positions are exact; the twist is
reported in the diagnostics rather than silently lost.

**The bead controls steer the bend plane.** They rotate the plane the joint
folds in — the right tool when a knee points slightly the wrong way. They are
travel-limited (3 cm at 1.7 m): dragging one further does nothing, because on a
near-straight limb a big drag converts into pure twist (measured 68–157° of roll
before the limit). Within the limit, 3 cm moves a bent knee about 5 cm and rolls
the shin ≤10°, so it adjusts rather than corkscrews.

1. Select the armature, enter **Pose Mode**.
2. Drag `CTRL_hand.*` / `CTRL_foot.*` to place hands and feet; the limbs follow.
3. Move `CTRL_elbow.*` / `CTRL_knee.*` to change which way a joint bends.
4. Rotate the spine, neck, head, hands and toes directly (FK).
5. Keyframe. For IK limbs keyframe the controls, not the bones.

**A note on the T-pose.** The rig is built from your mesh's own geometry, so it
does not care which way the character faces. If you want the Blender
convention (facing −Y, feet on Z = 0) — worth doing before you start
animating — either tick **Align to Blender Convention** in the panel or pass
`--align` on the command line.

---

## How it deals with bad geometry

Everything below is measured, and anything that was skipped is reported in the
panel and in `report["landmarks"]["warnings"]`.

| problem in the input | what happens |
| --- | --- |
| character faces any direction, any scale, any position | orientation is inferred from body structure (leg split, wide-at-the-shoulders silhouette, narrow head over a neck, toes pointing forward), not from "the longest axis" |
| arms merged into the torso, or one arm missing | the limb is laid out anthropometrically and flagged; the rest of the rig is unaffected |
| a skirt or long coat hides the crotch | the crotch measurement is rejected as implausible and the hip is triangulated from the crotch ratio, knee and ankle |
| stray vertices, crumbs, loose geometry | disconnected geometry is dropped (topology-based); a sparse tail of strays above the head or below the feet is clipped |
| left and right disagree (janky limbs) | the trustworthy side is mirrored so the rig stays symmetric |
| perfectly straight arms/legs | a ~2° pre-bend is added: a straight two-bone chain is an IK singularity and will not bend |
| limbs twisting into a corkscrew | limb rotation is locked (a manual rotation under IK is pure twist) and pole travel is limited |
| knees or elbows that bow the wrong way | the hinge direction is corrected to the anatomical side (knees forward, elbows back) and reported |
| a knee that sits off the hip→ankle line (bow legs, knock knees) | the knee is put back on the plane the hinge bends in, so a lifted foot bends the knee straight ahead instead of outward, with no corkscrew — reported |
| a foot that skews the leg axis | the ankle is placed from the shin above the foot, so foot geometry cannot drag the joint |
| existing rig on the mesh | its vertex groups, armature modifier and orphaned armature are removed first (toggleable), **without moving the character** — an aligned character keeps its facing |
| bone-heat weighting fails (it does, on this kind of mesh) | weights are built as bone envelopes derived from the mesh itself — per-bone radius, an axial penalty past each bone's ends, an absolute falloff — then relaxed along the mesh edges under a gradient limit (see below) |
| an arm dropping tears the armpit | the shoulder joint no longer sprays arm weight down the ribcage: distance counts extra along a bone's axis past its end, and the falloff is absolute rather than normalised, so a bone 20 cm away scores zero instead of being rescaled into contention. Worst edge stretch fell from 17x to 4.7x |
| the mesh seamed between neighbouring weights | skeleton-topology gating and the four-influence cap are both continuous (blended hop distance, subtract-the-fifth-weight) — a hard gate made adjacent vertices disagree by 0.4 of weight across a 1.5 mm edge |

---

## The built-in check

Every rig is validated before the tool says it is done, and the numbers are
reported:

- **the rig does not deform the mesh at rest** — the skinning matrix of every
  bone is compared against identity, and the bound mesh is compared against the
  source mesh (currently 0.17 mm on the reference asset). This is the check that
  catches a twisted IK rest pose, which is otherwise nearly invisible
- every vertex has at least one deform weight — no vertex collapses to the origin
- no vertex exceeds four influences (the glTF/game-engine budget)
- every deform bone actually has vertices
- rotating the spine moves the mesh
- each IK control reaches its target, and the IK/FK switch really releases the chain
- **switching IK/FK does not move the character** — the deformed mesh is compared
  vertex by vertex across both directions on all four limbs
- controls exist and do not deform

If a check fails, the tool still gives you the rig and tells you what failed
rather than refusing.

---

## Tests

```sh
# pure geometry, no Blender needed (16 tests)
python3 tests/run_tests.py

# everything, including the Blender-side rig suite (53 tests)
/Applications/Blender.app/Contents/MacOS/Blender --background \
    --factory-startup --python tests/run_tests.py
```

The Blender suite builds humanoids from primitives with *known* joint positions
and asserts the rig against that ground truth: joint placement, symmetry, IK
reach, elbow/knee bend direction, re-rigging, two meshes on one skeleton, a
missing arm, stray vertices, and add-on registration. It also pins the two
properties this rig is judged by: **switching IK↔FK moves the mesh by less than
1 mm** (measured in both directions from an arbitrary FK pose), and **the arm
chain does not own the ribcage** under the armpit.

---

## Animating

1. Pose Mode on the armature.
2. Select the control and move it (or use **Select Controls** to grab them all).
3. At each frame, insert a key. **`I` keys only the *selected* bones**, so the
   panel has **Key All Controls**, which keys all nine regardless of selection.
4. Play. The panel shows how many keyed frames exist and warns if every key
   landed on one frame.

### "I keyframe but the figure doesn't move"

Run the diagnostic on the file — it checks each requirement in order and
measures whether the mesh actually moves between frames:

```sh
/Applications/Blender.app/Contents/MacOS/Blender --background yourfile.blend \
    --python scripts/diagnose_animation.py
```

It reports the action, the bound action **slot**, the keyframe count and frames,
the scene range, and the measured vertex motion between frames. The usual
causes, in order of frequency:

- **the frame never advanced**, so every key went to the same frame — playback
  is then a single static pose (the diagnostic names this explicitly);
- **nothing was selected** when `I` was pressed, so no channels were keyed (use
  **Key All Controls**);
- **keys live outside the scene's frame range**;
- an **action with no slot bound** — a Blender 4.4+ pitfall when an action is
  assigned by script, where the action exists but evaluates to nothing.

## If the controls look wrong

- **Controls appear as plain bones, no boxes/arrows.** Check that
  **Object Data Properties → Viewport Display → In Front** is on for the
  armature (the rigger sets it), and that Overlays
  (`Shift+Alt+Z`) are enabled. The gizmos come from the object collection
  `AUTORIG_Widgets`, which is hidden and excluded on purpose — that is the same
  arrangement Blender's own Rigify uses; custom bone shapes still draw from a
  hidden collection.
- **Gizmos too small/large.** Panel → **Control Size**, then
  **Resize Controls**.
- **You want the gizmo objects visible in the outliner.** Un-exclude
  `AUTORIG_Widgets` in the outliner filter. They are set `hide_render` so they
  never appear in a render or export.

## Known limits

- **No fingers, no face.** By design: a basic human armature.
- **Hands are as good as your mesh.** The reference AI reconstruction produces
  flat, blade-like hands; the rig gives them a bone, but it cannot invent
  knuckles.
- **Weights are envelope-based, not geodesic.** They are built from per-bone
  envelopes measured off the mesh plus a skeleton-topology attenuation, not from
  distance travelled over the surface. On a mesh where two body parts are fused
  (arms welded to the torso, legs fused at the knee) a surface-geodesic binder has
  one more clue than this does. Topology attenuation still prevents left/right
  cross-talk.
- **A T-pose armpit is a hard pose.** Rotating a sleeve seventy degrees away
  from a torso it is fused to compresses the axilla no matter how good the
  weights are; the residual is ~19 mm of edge-length change there, and closing
  it the rest of the way takes corrective shape keys, which this tool does not
  build.
- **An IK/FK snap cannot carry twist.** Rolling a limb about its own length in FK
  is not representable by a two-bone IK chain. Joint positions survive the
  switch exactly; the roll does not. Rigify solves this with dedicated twist
  bones.
- **Not a retargeting tool.** It builds a rig for the pose it is given; it does
  not apply motion capture.
- **One character per armature.** Multiple meshes rig fine — select them all, or
  pass them to `rig([objs])`. Nothing selected rigs the largest mesh only, so
  props, markers and stray primitives in the scene are ignored rather than
  measured as body parts.

---

## Layout

```
autorig/
  geometry.py     joint finding and orientation — pure numpy, no bpy, unit-tested
  blender_rig.py  skeleton, skinning, IK, validation
  ui.py           the add-on panel and operators
  render.py       preview renders
autorig_cli.py    one-command CLI (finds Blender and re-runs inside it)
scripts/
  build_addon.py  zip the add-on
  pose_test.py    render posed deformation checks
  exp_weights.py  A/B the skinning models: strain and renders, same pose, same camera
  diag_snap.py    per-joint error across an IK/FK snap
tests/            geometry + Blender suites, and the test runner
docs/             how it works, and the MCP recipe
```
