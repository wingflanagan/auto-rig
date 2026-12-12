# How it works, and the evidence behind each decision

This is the reasoning record. Every design choice here was made because a
simpler one measurably failed on the target input — a 164,025-vertex AI
reconstruction with mixed winding, a fused torso/arm silhouette, baggy sleeves
and flat blade-like hands.

## 1. Orientation: why not "the longest axis is up"?

Because for a T-pose it is a coin flip. The reference character is 1.700 m tall
and 1.647 m across the arms — a 3% difference. Any bbox heuristic ("the longest
axis", "the axis with the most vertices") picks wrong as soon as the arms are
slightly wide, or merged into the torso.

So orientation is chosen by *structure*. All 24 axis-aligned orientations are
scored on five signals:

| signal | weight | why it is reliable |
| --- | --- | --- |
| depth is a small fraction of height | 1.45 | a human is never as deep as it is tall; a limb axis would be |
| two legs split at the midline low down | 1.35 | legs create a real void; a limb axis has none |
| arms make the silhouette widest near the top | 1.15 | the widest horizontal slice of a T-pose is at shoulder height |
| narrow head above a narrow neck at the top end | 1.05 | a hand tapers to a point with nothing wider beyond it |
| the lowest slice sticks out toward the face | 0.80 | toes point forward |
| feet and head both sit near the body midline | 1.25 | along a limb axis both "ends" are hands, half a body off-centre |

Weights came from watching which term actually separated the candidates. The last
one was added specifically because a wide skirt made the arm-span term fail: a
human is a vertical column, and that is true even when a garment is triangular.

Verified on the reference asset: correct orientation, score 4.76 vs 4.02 for the
runner-up, and `world +Z → canonical up` exactly. Verified on 24 synthetic
rotations, a 3× scale change, a translation of 100 m, and a 0.01× scale.

## 2. Joints: measured where the mesh is, not placed from a template

Every joint is a *centroid of the mesh cross-section that contains it*:

- **limb joints** (wrist, ankle) are the narrowest points of the limb's
  thickness profile; **elbows and knees** are the narrowest points between
  them, in the middle of the limb;
- **spine joints** sit on the midline at heights interpolated between the hip
  and the neck, with Z taken from the actual slice centroid, so they follow a
  leaning or hunched torso;
- **the hip** is the median of three independent estimates (crotch + 5%, the
  knee/ankle midpoint doubled, and the anthropometric 0.52 H) — on the reference
  asset all three agree within 1 cm;
- **the midline** is a weighted 2-means over the *lower body only*, because the
  arms wreck a global median. With one arm missing, a global median moved the
  midline 5 cm and put a knee 8 cm off; the lower-body midline does not.

### Trust, not hope

A measurement is only used when it is *prominent and populated*:

- the dip must be deeper than its shoulders by a relative amount — on a limb
  that tapers smoothly from thigh to ankle, the thinnest bin is anywhere at the
  bottom of the taper, and trusting it cost 9 cm;
- the bin must contain a meaningful share of the points — AI meshes are unevenly
  sampled, and a handful of stray points in a sparse bin fakes a narrow waist;
- a crotch measurement outside 0.43–0.55 H is rejected as a garment hem.

When a measurement is rejected, the anthropometric ratio is used and the joint
is marked `measured=False`, so the report can say exactly which joints are
measured and which are ratios. On the reference asset 15 of 29 were measured;
the rest are ratios, and the rig is correct anyway.

Measured accuracy against synthetic ground truth: **mean 1.3% of body height,
worst joint 3.6%**, stable across 24 orientations, 0.01×–37× scale, and
non-uniform resampling.

## 3. Junk geometry

Three approaches were tried, two were wrong:

1. **Per-axis sigma trimming** — amputates the hands. The lateral distribution of
   a T-pose is bimodal (spine peak plus two arms), so arms sit >6 robust sigma
   from the median and get "trimmed" away. Removed; it left the wrist 30 cm
   short.
2. **Spatial-isolation trimming** — preferentially removes the outermost points,
   which are exactly the fingertips and toe tips that define the extents.
3. **Connected components** — correct. Junk in generated meshes is *unconnected*
   geometry: loose vertices and crumbs with no faces. A legitimate separate part
   (a hat, a detached boot) has hundreds of vertices and survives; a crumb has
   one and does not. Costs 0.03 s on 150,000 triangles.

For inputs with no faces at all there is no topology to use, so a bounded
isolation peel is applied instead. That path is best-effort and says so: a
*clustered* blob of junk is indistinguishable from a held prop without
topology, so on face-less point clouds accuracy is not guaranteed — only that
nothing fails.

Additionally the floor and height come from a *dense* part of the vertical
distribution: a sparse tail above the head or below the feet is clipped. A real
head's top 0.5% of vertices spans about 2 cm; a handful of strays spans tens of
centimetres, and that distinction is testable.

## 4. Weighting: why not bone heat

Blender's `ARMATURE_AUTO` (bone heat) fails on the target input. Measured on the
reference asset:

```
Warning: Bone Heat Weighting: failed to find solution for one or more bones
ARMATURE_AUTO result: {'FINISHED'}   # "finished" while most bones got nothing
```

It needs a clean surface to diffuse over, and it returns partial weights silently
— the worst kind of failure, because the rig *looks* bound. So weights are built
directly, as a rigger's bone envelopes would be:

- **each bone gets a radius from the mesh itself**: the 40th percentile of the
  distances of the vertices nearest to it. On the reference asset that lands at
  0.11-0.14 m for the spine, 0.06 for an upper arm, 0.043 for a forearm, 0.024
  for a hand — the limb thicknesses a rigger would have painted. One global
  falloff scale cannot serve a torso and a finger at the same time;
- **distance is charged extra along the bone axis past its ends.** Without this,
  a bone is a *point* beyond its tail, and the shoulder joint sprays upper-arm
  influence straight down into the ribcage. That is the armpit bug in one
  sentence;
- **the falloff is absolute, not relative**: a Gaussian on how far a vertex lies
  outside each bone's shell. A bone 20 cm away lands at zero instead of being
  rescaled back into contention by normalisation. This is the part that lets a
  ribcage vertex belong to the spine rather than to the arm bone whose shoulder
  joint happens to be equally close;
- **skeleton topology is an attenuation, not a gate.** The old gate allowed a
  bone only if it was within one hop of the vertex's *single nearest* bone —
  a step function. Two vertices either side of a bone's Voronoi boundary then
  had nearly disjoint candidate sets, and disagreed about their weights by 0.4
  across a 1.5 mm edge. Now the hop distance is blended across the neighbouring
  bones' shares, so it is continuous in position and still stops the left thigh
  pulling the right;
- **top four influences, capped by subtraction** rather than by dropping the
  fifth. Dropping is discontinuous; subtracting the (N+1)th weight is not, and
  still lands on exactly N influences for the glTF budget;
- **gradient-limited relaxation along the mesh edges.** Plain Laplacian passes
  are diffusion with no anchor: run them long enough and the hand melts into the
  forearm. Instead each pass only exchanges weight where the local gradient
  (weight change per metre of surface) exceeds a limit, so flat regions keep the
  envelope's weights and only the seams move. It stops on its own.

Measured on the reference asset (164,025 vertices), arm rotated 72 degrees down
in FK:

| | old model | envelope model |
| --- | --- | --- |
| worst edge strain | +17.2x | +4.7x |
| edges stretched more than 60% | 1694 | 568 |
| p99.9 edge-length change | 24.3 mm | 5.8 mm |
| worst edge-length change | 63.7 mm | 18.8 mm |
| arm chain's mean weight within 10 cm of the shoulder joint | 0.53 | 0.36 |

0 unweighted vertices, 0 over four influences, every bone populated.

A note on the last row: that ball of vertices contains the sleeve, which *should*
be arm-driven, so the number cannot go to zero. The tearing is what proves the
point — a 2 mm edge stretching to 40 mm means two adjacent vertices disagreed
about which body part they belong to, and no amount of smoothing repairs a
disagreement that large.

What is left after the change is not a defect but the pose: rotating a sleeve
seventy degrees away from the side of a torso it is fused to *has* to compress
the axilla. The worst residual is ~19 mm of edge-length change where the armpit
fold closes, against ~64 mm before.

## 4b. Hinge direction is a fact about the body, not a measurement

Knees and elbows are hinges. A knee's mid-joint travels **toward** the facing
direction when the foot is pulled up (a squat); an elbow's travels **away** from
it when the hand comes to the chest. That is anatomy, and it is not reliably
recoverable from janky geometry.

Second bug found in the field ("the knees bend the wrong way, now"): the knee
landmarks on the reference asset sat **behind** the hip→ankle line, so the IK
faithfully bent them backwards. Cause: the **ankle** landmark was 8 cm too far
forward, because at ankle height (0.039 H) the cross-section centroid includes
the whole foot (z = +0.023) while the shin axis just above it is z = −0.048. A
chord drawn to a forward-skewed ankle makes a correctly-placed knee look like it
bows backwards.

Two changes:

- the ankle's lateral/depth position now comes from the **shin band above the
  foot** (a weighted mean over a range of heights, not a single sample), so foot
  geometry cannot drag the joint out of the leg;
- `enforce_hinge_direction()` guarantees the hinge: the component of the joint's
  bow along the facing direction is clamped to the correct side with a ~2°
  minimum, **and the knee's lateral bow is removed** so the joint sits on the
  sagittal plane the hinge actually moves in (see 4d). The correction is a
  couple of centimetres at most, capped as a fraction of the limb, and it is
  reported. Elbows keep their lateral component: in a T-pose the arm's chord
  runs sideways, so flattening it would drop the elbow out of its natural line.

Verified on the reference asset: knees pulled straight toward the hip now give
`dot(facing) = +0.93…+0.97` (forward) and elbows `-0.86…-0.97` (back), at 25%
and 45% of the reach. Both were re-checked in a side-view render.

## 4d. Hinges need a *plane*, not just a side

Third field report: *"when I pull a character's foot out and up to create a
footstep going up a stair, or stepping from the road onto a curb, the knee
twists outward like a bowleg. Nothing I can do can make it straight... and it
can make the shin twist around itself like a corkscrew."*

Measured on the reference asset, before the fix, pulling `CTRL_foot` to step
onto an 18 cm curb:

```
                              knee sideways   shin roll   thigh roll
rest                             0.4 cm          0°          0°
curb  (fwd 18, up 18)            7.3 cm         -3°         -6°
stair (fwd 30, up 25)           12.1 cm        -11°        -20°
near-max (fwd 45, up 30)        23.3 cm        -48°        -75°
```

Cause: a two-bone IK chain bends **in a plane**, and the plane is the one
containing the hip, the ankle and the pole. The knee sat 3.7 mm laterally off
the hip→ankle chord — ordinary anatomy (hips are wider than ankles) and normal
on generated bodies — so the rest bend plane was tilted ~13° outward. The pole
has to be placed in that tilted plane to keep the rest pose exact (section 5),
so the calibration baked the tilt into `pole_angle`, and every bend swung the
knee out along it. Dragging the pole bead then rotated the same plane about the
chain axis, which at a near-straight chain reads as pure twist — the corkscrew.

Fix, in the skeleton rather than the solver: `enforce_hinge_direction()` removes
the knee's lateral bow, putting the joint on the sagittal plane, and keeps the
2° forward pre-bend that tells the IK which way to fold. It moves the joint
1.9 cm on the reference asset (most of that the pre-bend it already applied), it
cannot deform the mesh — bind pose is the rest pose — and the weights are
computed after the move. Same poses after the fix:

```
                              knee sideways   shin roll   thigh roll
curb  (fwd 18, up 18)            0.4 cm         +0.4°       +0.7°
stair (fwd 30, up 25)            0.9 cm         +1.0°       +1.9°
near-max (fwd 45, up 30)         4.3 cm         +6.9°      +12.0°
```

The residual at the near-maximum step is the pole's own geometry: it is a fixed
point 37 cm in front of the knee, so when the leg swings nearly horizontal the
pole approaches the chain axis and the plane degrades gracefully instead of
flipping. Rest drift went from 0.19 mm to 0.17 mm, weights are unchanged
(0 unweighted, 3.09 mean influences), and the pole bead now moves the knee
4–5 cm across its full 3 cm travel instead of doing nothing.

**Why the tests missed it.** The original test nudged each IK control *sideways*
as well as inward. A sideways nudge forces the bend into the pole plane and
hides a wrong-way joint. An animator dragging a foot straight up does not do
that. The test now pulls straight, at three depths, and additionally checks the
bow direction at rest — because that is where the fault originated.

## 4c. Two more measurement traps found the same way

- **`centroid_at` snapped to the nearest populated bin.** On a mesh with gaps
  between vertex rings, the nearest bin can belong to a different body part —
  this is how a foot moved an ankle. It now interpolates between the nearest
  valid bin on each side, and the ankle uses a band average instead of a point.
- **The test fixture was a hollow tube.** `primitive_cone_add` creates only the
  two end rings, so the synthetic "leg" had no surface in between and slice
  statistics from it were meaningless. The fixture now builds tubes with real
  ring geometry along their length.

Also fixed while here: `align_to_blender` had an **inverted rotation sign**,
which is invisible at exactly 180° (the common case, and what the reference
asset needed) but wrong by twice the angle otherwise. Now tested at 90, 180, 270
and −90 degrees.

## 4d. The corkscrew, and why a "grab the knee" control cannot exist

Reported: "the little diamond-shaped controllers just seem to rotate the shins
and forearms, causing them to get all twisty... if I try to rotate the joints,
the bones themselves start rotating around their long axis".

Measured, with a roll metric validated against known twists (a 15/30/60° applied
rotation reads back as exactly 15/30/60°):

| action | result |
| --- | --- |
| rotate `CTRL_knee` (the pole) | 0.00 mm of joint movement, 0.1° of twist — **does nothing** |
| rotate the shin 60° with IK on | **60° of corkscrew**, 0 cm of extra bend |
| drag the pole 10 cm sideways | knee moves 0.3–2.4 cm, shin rolls **68–93°** |
| drag the pole 8 cm forward | shin rolls **157°** |
| move the foot up 30 cm | knee bends 31.7 cm, roll **+0.5°** |

Three conclusions, each of which changed the design:

1. **Rotating a limb bone under IK is pure twist.** The solver recomputes the
   bend, so the rotation contributes nothing to it and only the roll survives —
   the corkscrew, exactly. Fix: lock rotation on the IK chain bones. A real
   interactive 60° rotate now yields **0.1°** of roll.
2. **The pole has no lever on a near-straight limb.** With the leg straight
   there is no joint offset for the plane to act on, so a pole drag converts
   almost entirely into roll. Fix: limit the pole's travel to 3 cm (at 1.7 m).
   It stays useful for fine bend-plane adjustment; the roll is capped under 10°.
3. **Hanging the pole off the solved limb is not allowed.** It looks attractive
   — a pole parented to the thigh follows the leg, so the bend plane stops
   rotating underneath it (measured: worst roll 89° → 10°). But it creates a
   **dependency cycle**: the IK solver depends on the pole, which is a child of
   a bone the solver is solving. Blender reports "Dependency cycle detected"
   and it crashed outright on the real asset. The pole therefore stays parented
   to `CTRL_root`, and the roll is handled by the travel limit instead.

   (Related trap: calibrating the pole angle with the pole parented to the limb
   turns the search into a feedback loop that runs away to angles like −8594°.)

Net result on the reference asset with the final configuration — foot moves:
knee `dot` 0.95–1.00, roll ≤10°; pole drag (now capped at 3 cm): roll ≤4.8°.

**And the honest limitation:** you cannot "grab the knee and pull it up". On a
two-bone IK chain the joint's position is fully determined by the hip and the
ankle; the only freedom is the bend *plane*. So the reliable way to bend a joint
is to move the end effector — the foot or the hand — which is what the foot and
hand controls do, and which measures cleanly (knee forward at `dot` 0.92–1.00,
elbow behind at −0.84…−0.93).

## 5. The IK singularity nobody mentions (and the bug it caused)

A perfectly straight two-bone chain has no preferred bend direction. Blender's
solver will often leave it straight and simply fail to reach the target — the
hand stops short and nothing looks broken. This is invisible on real characters
(nobody stands with perfectly straight limbs) and guaranteed on clean or
synthetic geometry, which is why the synthetic tests found it and the real asset
did not: that mesh happens to have a 13.7° knee bend.

Every production rig pre-bends the limbs slightly. This one bends a straight
elbow or knee by 3° along the anatomically correct direction (elbows backward,
knees forward) before binding — a couple of millimetres of joint movement.

Poles are then calibrated, but *not* by "which way does it bend" alone. That was
the first attempt and it shipped a broken rig: the mesh deformed by up to
**257 mm at rest**, reported as "distorted in the waist and ankles".

### What went wrong

An IK constraint is active at rest. For a given pole position there is, in
practice, exactly **one** pole angle that reproduces the rest pose — every other
angle twists the limb about its own long axis. A twist is almost invisible on a
roughly cylindrical limb, so the rig still *looked* like a rig. But the foot is
held upright by its Copy Rotation constraint, so a 180° shin twist had to be
absorbed by a few centimetres of mesh across the ankle, and the same twist
propagated up into the hips and waist. Selecting the pole angle purely for bend
direction walks straight into that trap.

Two further details, both found by measurement:

- **the sweep has to be fine.** At 15° steps the correct angle sits between
  samples and the best sample is still 5° wrong. The build now sweeps at 5° and
  refines twice (1°, then 0.2°).
- **the pole has to sit in the plane the limb actually bends in.** Placing it by
  "which way the character faces" fails on any knee that bows off the frontal
  plane — a bowed knee has no rest-preserving angle at all. The pole is now
  derived from the middle joint's own offset from the root→end chord, which
  makes the rest pose an exact solution by construction. That guarantees the
  rest pose, but it inherits whatever tilt the rest bow had — which is why the
  knee is first put back on the sagittal plane (section 4d). The result is a
  pole that is 0% sideways on the reference asset instead of 22–27%, and 0%
  instead of 85% on a strongly bowed test body.

### The current rule

The pole angle is chosen to satisfy, in order:

1. the IK constraint must be a no-op at rest — measured as the deviation of each
   chain bone's skinning matrix from identity, refined to a fraction of a degree;
2. bend direction breaks ties only among angles that already preserve rest.

Result on the reference asset: residual twist 0.00–0.10°, mesh drift at rest
**0.19 mm** (waist 0.09 mm, ankles 0.11 mm), and elbows/knees still bend the
right way.

### The guard

`validate()` now checks `rest_mesh_drift_mm` and any bone twisted more than 2°
at rest, and fails the build if either is exceeded. `test_rest_pose_does_not_
deform_the_mesh` reproduces the original defect if the calibration is ever
reverted — verified by re-introducing the old code, which the test catches
(18.4° twist, 22.6 mm drift on a synthetic character; 257 mm on the real one).

## 5b. Two ways a *re-rig* goes wrong

Both were found while chasing "his right leg bends OK, but his left one bends
the wrong way". Neither is about the knee joint itself; both corrupt the input
to the solver.

**The scene's props were rigged as body parts.** With nothing selected, the
panel fell back to "every mesh in the scene". The reference file also holds a
2 m icosphere (a leftover marker) and the add-on's own widget meshes, so the
landmark solve saw a sphere around the character and a second set of "feet".
Measured: one knee landmark dragged **11.9 cm**, and that leg then folded
sideways — `dot(facing)` **0.12** on the right while the left stayed at 1.00. A
lopsided result like that is easy to describe as one leg being broken. The
fallback now takes the largest mesh by vertex count (the policy the command
line already used), skips the add-on's own widgets and non-rendering helpers,
and lists everything it left out in the panel. Explicitly selecting several
meshes still rigs them all as one character.

**The character turned around.** `align_to_blender` stores the alignment as a
rotation on the *armature object* and lets the mesh follow as its child, so the
mesh's own data stays unrotated. Clearing the old rig deleted that armature,
Blender cleared the parenting, and the mesh snapped back to its unrotated data
— a full **180.00°** turn with **0.00 mm** residual, measured by fitting a
rotation between the two files. Re-rigging to pick up a fix therefore moved the
character, and everything downstream of that (posing, keyframes, camera) was
built on the wrong orientation. Meshes are now detached with their world
transform preserved, so a re-rig is idempotent: measured drift **0.00 mm**
across repeated re-rigs.

**The lesson for `enforce_hinge_direction`.** Moving a knee onto its bend plane
is only safe when the landmark is trustworthy. A knee measured a quarter of a
metre off the leg axis is a bad measurement, not a bow-legged character, so the
flattening move is now capped at 6% of the limb length and the cap firing is
reported as a warning instead of being applied silently.

## 6. Control gizmos (custom bone shapes)

Bare bones are a bad grab target, so every control gets a custom shape: a box
frame for the root, rings + arrows on the hands and feet, diamonds on the pole
targets.

Two details that are easy to get wrong:

- **Custom shapes are drawn in BONE space, where +Y runs along the bone.** The
  first version of the root widget used +Z for "up"; because `CTRL_root`'s bone
  points up, +Z is horizontal in its local frame and the arrow lay on its side.
  The root box also needed a `custom_shape_translation` offset, since
  `CTRL_root`'s head is on the floor — without it the box was a cage around the
  feet instead of a handle on the body.
- **Widget objects live in a hidden, excluded collection** (`AUTORIG_Widgets`),
  matching Rigify exactly: `collection.hide_viewport`, `collection.hide_render`,
  `layer_collection.exclude`. Custom shapes still draw; the objects stay out of
  the outliner, renders and exports.

`use_custom_shape_bone_size` is off, so a gizmo is a fixed physical size. Bone-
length-relative sizing would make the pole targets (short bones) invisible.

## 7. What "verified" means here

- 44 Blender tests and 13 pure-geometry tests, all passing, including
  regression tests that fail if the rig ever deforms the mesh at rest again, if
  a knee or elbow bends the wrong way under a straight pull, if the ankle is
  dragged forward by the foot, if alignment is wrong at any turn angle, if the
  limb bones can be twisted into a corkscrew, or if the knee leaves the forward
  direction when the foot moves.
- The reference AI asset rigged end to end: 164,025 vertices, 22 deform bones,
  9 controls, IK error ≤ 0.03 mm, IK/FK switch releases the chain (8.7 cm hand,
  15.1 cm foot), spine rotation moves the mesh 0.43 m, rest-pose mesh drift
  0.19 mm.
- Posed checks rendered and inspected by eye: arms down (shoulder and sleeve hold
  volume), deep squat (knees bend forward, jeans follow), hands to the chest
  (elbows behind the body), side views (toes point the same way as the face,
  `dot` = 1.00).
- The add-on installed from its zip into a clean Blender configuration, enabled,
  and ran from its own operator — with nothing from the source tree on
  `sys.path`.
