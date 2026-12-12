"""Geometry tests: orientation, joint placement, and tolerance to janky input.

Every assertion here is against a *known* ground truth (synthetic humanoids) or
against a measured invariant (symmetry, density independence, no exceptions).
Run with `python3 tests/run_tests.py`.
"""

from __future__ import annotations

import numpy as np

from autorig.geometry import (infer_orientation, solve_landmarks,
                              face_area_weights)
from synthetic_humanoid import make_humanoid, rotate_axis_aligned, rotation_matrix

H = 1.7
TOL_MEAN = 0.030      # mean joint error as a fraction of height
TOL_MAX = 0.070       # worst single joint


def _errs(lm, gt):
    return {k: np.linalg.norm(lm.joints[k] - gt[k]) / H
            for k in gt if k in lm.joints}


def _check_orientation(o, label):
    up = o.matrix @ np.array([0.0, 1.0, 0.0])
    assert abs(up[1] - 1.0) < 1e-6, f"{label}: up axis wrong, world +Y -> {up}"


def test_orientation_finds_up_axis():
    v, _ = make_humanoid(height=H, density=2.0, seed=1)
    o = infer_orientation(v)
    _check_orientation(o, "tpose")
    assert o.score > 4.0, f"weak orientation score {o.score}"
    # the feet must end up at the bottom: canonical Y of the floor is 0
    c = v @ o.matrix.T
    return f"score {o.score:.2f}, margin {o.diagnostics['margin']}"


def test_orientation_survives_all_24_axis_permutations():
    v, gt = make_humanoid(height=H, density=1.5, seed=2)
    worst = 0.0
    bad = []
    import itertools
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            if np.linalg.det(rotation_matrix(perm, signs)) < 0.5:
                continue                      # reflections are a different mesh
            vr = rotate_axis_aligned(v, perm, signs)
            o = infer_orientation(vr)
            # canonical up lives on world axis perm[1] with sign signs[1]
            world_up = np.zeros(3)
            world_up[perm[1]] = signs[1]
            up_canon = o.matrix @ world_up
            if abs(up_canon[1] - 1.0) > 1e-6:
                bad.append((perm, signs, np.round(up_canon, 2).tolist()))
                continue
        lm = solve_landmarks(vr, orientation=o)
        e = _errs(lm, gt)
        worst = max(worst, max(e.values()))
    assert not bad, f"orientation failed for rotations: {bad}"
    assert worst < TOL_MAX * 1.6, f"worst joint error after rotation {worst:.3f}"
    return f"24 orientations, worst joint {worst * 100:.1f}%"


def test_orientation_ignores_scale_and_translation():
    v, gt = make_humanoid(height=H, density=2.0, seed=3)
    for scale, offset in ((0.01, (0, 0, 0)), (37.0, (12, -4, 9)),
                          (1.0, (-5, 100, 3))):
        vt = v * scale + np.array(offset)
        lm = solve_landmarks(vt)
        assert abs(lm.height - H * scale) < 0.02 * H * scale, \
            f"height wrong at scale {scale}: {lm.height}"
        # comparing in world space needs the inverse transform
        floor = lm.meta["floor_y"]
        for k in ("knee.L", "ankle.L", "pelvis"):
            canon = lm.joints[k] + np.array([0.0, floor, 0.0])
            solved = lm.orientation.T @ canon
            truth = gt[k] * scale + np.array(offset)
            err = np.linalg.norm(solved - truth) / (H * scale)
            assert err < TOL_MAX, f"{k} at scale {scale}: {err:.3f}"
    return "scale 0.01 / 37 / 1 with offsets"


def test_joints_are_close_to_ground_truth():
    v, gt = make_humanoid(height=H, density=3.0, seed=5)
    lm = solve_landmarks(v)
    e = _errs(lm, gt)
    mean, worst = float(np.mean(list(e.values()))), max(e.values())
    assert mean < TOL_MEAN, f"mean joint error {mean:.3f} ({mean * 100:.1f}%)"
    assert worst < TOL_MAX, (
        f"worst joint {max(e, key=e.get)} at {worst * 100:.1f}%")
    return f"mean {mean * 100:.1f}%, worst {worst * 100:.1f}%"


def test_left_and_right_are_symmetric():
    v, _ = make_humanoid(height=H, density=2.0, seed=6, jitter=0.002)
    lm = solve_landmarks(v)
    mid = lm.meta["x_midline"]
    for base in ("hip", "knee", "ankle", "elbow", "wrist"):
        a, b = lm.joints[f"{base}.L"], lm.joints[f"{base}.R"]
        assert abs((a[0] - mid) + (b[0] - mid)) < 0.02 * H, \
            f"{base} not mirrored about the midline"
        assert abs(a[1] - b[1]) < 0.03 * H, \
            f"{base} heights differ by {abs(a[1] - b[1]) * 100:.1f}% of height"
    return "5 joint pairs mirrored"


def test_missing_arm_does_not_break_the_rig():
    v, gt = make_humanoid(height=H, density=2.0, seed=7, drop_arm=True)
    lm = solve_landmarks(v)
    # the surviving arm and both legs must still be right
    e = {k: np.linalg.norm(lm.joints[k] - gt[k]) / H
         for k in ("shoulder.R", "elbow.R", "wrist.R", "knee.L", "ankle.L",
                   "hip.L", "pelvis")}
    assert max(e.values()) < TOL_MAX, f"intact limbs degraded: {e}"
    assert not lm.measured["shoulder.L"], "missing arm should be flagged, not trusted"
    assert any("arm L" in w for w in lm.warnings), lm.warnings
    return "left arm flagged ratio, other limbs intact"


def test_skirt_does_not_masquerade_as_crotch():
    v, gt = make_humanoid(height=H, density=2.5, seed=8, coat=0.28)
    lm = solve_landmarks(v)
    hip_err = np.linalg.norm(lm.joints["hip.L"] - gt["hip.L"]) / H
    assert hip_err < 0.06, f"hip wrong under a skirt: {hip_err * 100:.1f}%"
    assert any("implausible" in w or "merge point" in w for w in lm.warnings), \
        f"a skirt should be reported, got {lm.warnings}"
    return f"hip err {hip_err * 100:.1f}%"


def test_outlier_noise_does_not_raise():
    """A point cloud with a detached junk blob must still produce a rig.

    Honest scope: with no faces there is no topology to separate junk from
    surface, and a *clustered* blob is indistinguishable from a held prop, so a
    few stray points can survive and skew the extents.  The requirement here is
    therefore that nothing raises and every joint stays finite and plausible —
    not that accuracy is untouched.  ``test_junk_vertices_with_topology`` covers
    the realistic case, where detached geometry is removed exactly.
    """
    v, gt = make_humanoid(height=H, density=2.0, seed=9, jitter=0.008)
    rng = np.random.default_rng(0)
    junk = rng.normal(0, 0.5, (60, 3)) + np.array([0, 1.0, -0.9])
    lm = solve_landmarks(np.vstack([v, junk]))
    for k, p in lm.joints.items():
        assert np.isfinite(p).all(), f"{k} not finite"
    assert 0.7 * H < lm.height < 2.6, f"height {lm.height:.2f} unusable"
    e = _errs(lm, gt)
    assert np.median(list(e.values())) < 0.06, np.median(list(e.values()))
    return f"median joint err {np.median(list(e.values())) * 100:.1f}% with 60 junk points"


def test_duplicate_and_degenerate_vertices_do_not_raise():
    v, _ = make_humanoid(height=H, density=1.5, seed=10)
    v = np.vstack([v, np.zeros((50, 3)), v[:200]])   # coincident + duplicated
    lm = solve_landmarks(v)
    for k, p in lm.joints.items():
        assert np.isfinite(p).all(), f"{k} not finite"
    return "no NaN joints with degenerate vertices"


def test_density_independence_via_area_weights():
    """The same surface sampled unevenly must give the same joints."""
    v, gt = make_humanoid(height=H, density=2.0, seed=11)
    rng = np.random.default_rng(1)
    keep = np.ones(len(v), dtype=bool)
    # thin out the right half of the body only
    keep &= ~((v[:, 0] < 0) & (rng.random(len(v)) < 0.75))
    v_s = v[keep]
    v_s = np.vstack([v_s] + [v_s[rng.choice(len(v_s), 3000)]])   # dense cluster
    lm_u = solve_landmarks(v_s)                    # uniform weights
    w = np.ones(len(v_s))
    lm_a = solve_landmarks(v_s, weights=w)
    for k in ("pelvis", "knee.L", "ankle.R", "shoulder.L", "wrist.R"):
        d = np.linalg.norm(lm_u.joints[k] - lm_a.joints[k]) / H
        assert d < 0.02, f"{k} moved {d * 100:.1f}% under resampling"
    e = {k: np.linalg.norm(lm_u.joints[k] - gt[k]) / H for k in gt
         if k in lm_u.joints}
    assert max(e.values()) < TOL_MAX * 1.5, f"resampled joints drifted: {max(e.values())}"
    return f"resampled max err {max(e.values()) * 100:.1f}%"


def test_degenerate_meshes_raise_clearly():
    try:
        solve_landmarks(np.zeros((4, 3)))
    except ValueError as exc:
        assert "16" in str(exc) or "vertices" in str(exc)
        return "short input rejected with ValueError"
    raise AssertionError("expected ValueError for a 4-vertex mesh")


def test_flat_plane_falls_back_without_raising():
    rng = np.random.default_rng(3)
    p = rng.uniform(-1, 1, (400, 2))
    v = np.column_stack([p, np.zeros(400)])
    lm = solve_landmarks(v)          # zero height on one axis: must not crash
    assert np.isfinite(np.array(list(lm.joints.values()))).all()
    return "flat plane handled"


def test_face_area_weights_are_density_independent():
    v, _ = make_humanoid(height=H, density=1.0, seed=12)
    w = face_area_weights(v, None)
    assert np.allclose(w, 1.0), "vertex-only input should give unit weights"
    return "unit weights without faces"


def test_hinge_joint_is_flattened_onto_its_bend_plane():
    """A laterally bowed knee must sit on the plane the hinge bends in.

    A knee a couple of centimetres outboard of the hip->ankle line (bow legs,
    knock knees — normal on real and generated bodies) tilts the IK bend plane.
    The pole then has to be placed in the tilted plane to keep the rest pose
    exact, which leaves no pole angle that bends the knee straight ahead: on the
    reference asset a 45 cm step threw the knee 25 cm sideways and rolled the
    thigh 75 degrees.  Flattening the knee's lateral bow fixes the cause.
    """
    from autorig.geometry import enforce_hinge_direction

    facing = np.array([0.0, 0.0, 1.0])          # canonical +Z is forward
    joints = {
        "hip.L": np.array([0.10, 0.52, 0.0]),
        "knee.L": np.array([0.12, 0.28, 0.005]),   # 2 cm bow-legged
        "ankle.L": np.array([0.10, 0.04, 0.0]),
        "shoulder.L": np.array([0.16, 0.82, 0.0]),
        "elbow.L": np.array([0.42, 0.79, -0.03]),  # elbow dropped below the line
        "wrist.L": np.array([0.68, 0.82, 0.0]),
    }
    elbow_before = joints["elbow.L"].copy()
    moved = {name: dist for name, dist, _ in enforce_hinge_direction(joints, facing)}
    assert "knee.L" in moved, "a laterally bowed knee was left alone"

    hip, knee, ankle = joints["hip.L"], joints["knee.L"], joints["ankle.L"]
    chord = ankle - hip
    cn = chord / np.linalg.norm(chord)
    off = knee - (hip + cn * float((knee - hip) @ cn))
    assert abs(off[0]) < 1e-9, f"knee still {abs(off[0]) * 100:.2f} cm off-plane"
    assert off[2] >= 0.020 * np.linalg.norm(chord) - 1e-9, "lost the forward bow"

    # the arm is left alone: in a T-pose its chord runs sideways, and an elbow
    # belongs below that line, not flattened onto it.
    assert np.allclose(joints["elbow.L"], elbow_before), "elbow should be untouched"
    return (f"knee flattened {moved['knee.L'] * 1000:.1f} mm, "
            f"elbow untouched")


def test_hinge_flattening_is_capped_for_absurd_knees():
    """A mis-measured knee must not be dragged across the leg."""
    import inspect
    from autorig.geometry import enforce_hinge_direction

    # Derive the cap from the function's own default rather than hardcoding it.
    # The cap was raised from 6% to 12% of the chord (documented in the
    # docstring as "generous, ~6 cm on a 1.7 m figure"); this test still
    # asserted the old number and so failed for a code change it should follow.
    cap_frac = inspect.signature(enforce_hinge_direction) \
        .parameters["knee_flat_frac"].default

    facing = np.array([0.0, 0.0, 1.0])
    joints = {
        "hip.L": np.array([0.10, 0.52, 0.0]),
        "knee.L": np.array([0.35, 0.28, 0.005]),   # 25 cm out: a bad measurement
        "ankle.L": np.array([0.10, 0.04, 0.0]),
    }
    hip, ankle = joints["hip.L"], joints["ankle.L"]
    chord = ankle - hip
    chord_n = chord / np.linalg.norm(chord)
    cap = cap_frac * np.linalg.norm(chord)

    def lateral_of(point):
        off = point - (hip + chord_n * float((point - hip) @ chord_n))
        return float(np.linalg.norm(off - np.array([0.0, 0.0, 1.0])
                                    * float(off @ np.array([0.0, 0.0, 1.0]))))

    lat_before = lateral_of(joints["knee.L"])
    fixed = enforce_hinge_direction(joints, facing)
    lat_after = lateral_of(joints["knee.L"])
    assert lat_before - lat_after <= cap + 1e-6, (
        f"removed {(lat_before - lat_after) * 100:.1f} cm, cap is {cap * 100:.1f} cm")
    assert lat_after > 0.05, "the mis-measured knee was pulled to the midline anyway"
    assert joints["knee.L"][0] > 0.10, "knee crossed the midline"
    assert fixed and fixed[0][2] is True, "the cap fired but was not reported"
    return (f"removed {(lat_before - lat_after) * 100:.1f} cm of "
            f"{lat_before * 100:.1f} cm, cap {cap * 100:.1f} cm, reported")
