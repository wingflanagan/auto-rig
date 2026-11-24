"""Synthetic humanoids with KNOWN joint positions, for testing the solver.

Builds uniformly-sampled surfaces (so vertex weights == area weights) for a
T-posed adult of height H, and returns the exact joint positions that the
geometry was constructed from.  Tests compare the solver's output against these.
"""

from __future__ import annotations

import numpy as np

# Proportions of a 1.0-tall T-posed adult (x = lateral half-extents).
P = dict(
    hip_x=0.060, hip_y=0.520,
    knee_y=0.285, ankle_y=0.039,
    thigh_r=0.045, shin_r=0.033,
    waist_r=0.105, chest_r=0.135,
    neck_y=0.870, neck_r=0.033,
    head_y=0.930, head_r=0.062,
    shoulder_y=0.820, shoulder_x=0.100,
    elbow_x=0.255, wrist_x=0.400, tip_x=0.500,
    arm_r=0.033, elbow_r=0.029, wrist_r=0.022,
    foot_back=0.040, foot_front=0.110, foot_r=0.045,
)


def _frame(axis):
    a = np.asarray(axis, dtype=np.float64)
    a /= max(np.linalg.norm(a), 1e-12)
    helper = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(a, helper)
    u /= max(np.linalg.norm(u), 1e-12)
    v = np.cross(a, u)
    return u, v


def _cyl(p0, p1, r0, r1, n, rng):
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    u, v = _frame(p1 - p0)
    t = rng.random(n)
    th = rng.random(n) * 2 * np.pi
    r = r0 + (r1 - r0) * t
    c = p0 + (p1 - p0) * t[:, None]
    return c + r[:, None] * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v)


def _sph(center, r, n, rng):
    c = np.asarray(center, float)
    z = rng.uniform(-1, 1, n)
    th = rng.random(n) * 2 * np.pi
    s = np.sqrt(np.maximum(1 - z * z, 0))
    return c + r * np.stack([s * np.cos(th), z, s * np.sin(th)], axis=1)


def _box(lo, hi, n, rng):
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    ext = np.maximum(hi - lo, 1e-9)
    area = np.array([ext[1] * ext[2], ext[1] * ext[2],
                     ext[0] * ext[2], ext[0] * ext[2],
                     ext[0] * ext[1], ext[0] * ext[1]])
    probs = area / area.sum()
    faces = rng.choice(6, size=n, p=probs)
    p = rng.random((n, 3)) * ext + lo
    for i in range(n):
        f = faces[i]
        ax = f // 2
        p[i, ax] = hi[ax] if f % 2 else lo[ax]
    return p


def make_humanoid(height=1.7, density=1.0, jitter=0.0, seed=0, coat=0.0,
                  drop_arm=False):
    """Return (vertices Nx3 in world = canonical coords, ground-truth joints).

    ``coat`` > 0 widens a skirt from the waist down to that fraction of height,
    which hides the crotch (a realistic failure mode for AI clothing).
    ``drop_arm`` omits the left arm entirely (tests graceful degradation).
    """
    rng = np.random.default_rng(seed)
    s = float(height)
    n = max(30, int(round(260 * density)))
    pts = []
    j = {}

    def add(arr):
        pts.append(arr)

    # torso: stack of two tapered cylinders so the waist is narrower
    add(_cyl((0, P["hip_y"] * s, 0), (0, 0.70 * s, 0),
             P["waist_r"] * s, P["waist_r"] * s * 1.02, n, rng))
    add(_cyl((0, 0.70 * s, 0), (0, P["neck_y"] * s, 0),
             P["waist_r"] * s * 1.02, P["chest_r"] * s, n, rng))
    # shoulders cap
    add(_sph((0, 0.80 * s, 0), P["chest_r"] * s * 0.98, n // 2, rng))
    # head + neck
    add(_cyl((0, P["neck_y"] * s, 0), (0, 0.90 * s, 0),
             P["neck_r"] * s, P["neck_r"] * s, n // 2, rng))
    add(_sph((0, P["head_y"] * s, 0.004 * s), P["head_r"] * s, n, rng))
    j["pelvis"] = np.array([0.0, P["hip_y"] * s, 0.0])
    j["spine"] = np.array([0.0, 0.61 * s, 0.0])
    j["spine1"] = np.array([0.0, 0.70 * s, 0.0])
    j["chest"] = np.array([0.0, 0.79 * s, 0.0])
    j["neck"] = np.array([0.0, P["neck_y"] * s, 0.0])
    j["head"] = np.array([0.0, 0.90 * s, 0.0])
    j["head_end"] = np.array([0.0, (P["head_y"] + P["head_r"]) * s, 0.0])

    # arms (character's left = +X)
    for side, sg in (("L", 1.0), ("R", -1.0)):
        if drop_arm and side == "L":
            j[f"shoulder.{side}"] = np.array([sg * P["shoulder_x"] * s, P["shoulder_y"] * s, 0])
            j[f"elbow.{side}"] = np.array([sg * P["elbow_x"] * s, P["shoulder_y"] * s, 0])
            j[f"wrist.{side}"] = np.array([sg * P["wrist_x"] * s, P["shoulder_y"] * s, 0])
            j[f"hand_end.{side}"] = np.array([sg * P["tip_x"] * s, P["shoulder_y"] * s, 0])
            j[f"clavicle.{side}"] = np.array([sg * 0.055 * s, 0.795 * s, 0])
            continue
        y = P["shoulder_y"] * s
        add(_cyl((sg * P["shoulder_x"] * s, y, 0), (sg * P["elbow_x"] * s, y, 0),
                 P["arm_r"] * s, P["elbow_r"] * s, n, rng))
        add(_cyl((sg * P["elbow_x"] * s, y, 0), (sg * P["wrist_x"] * s, y, 0),
                 P["elbow_r"] * s, P["wrist_r"] * s, n, rng))
        add(_box((min(sg * P["wrist_x"], sg * P["tip_x"]) * s, y - 0.030 * s, -0.020 * s),
                 (max(sg * P["wrist_x"], sg * P["tip_x"]) * s, y + 0.030 * s, 0.020 * s),
                 n // 2, rng))
        j[f"clavicle.{side}"] = np.array([sg * 0.055 * s, 0.795 * s, 0])
        j[f"shoulder.{side}"] = np.array([sg * P["shoulder_x"] * s, y, 0])
        j[f"elbow.{side}"] = np.array([sg * P["elbow_x"] * s, y, 0])
        j[f"wrist.{side}"] = np.array([sg * P["wrist_x"] * s, y, 0])
        j[f"hand_end.{side}"] = np.array([sg * P["tip_x"] * s, y, 0])

    # legs + feet
    for side, sg in (("L", 1.0), ("R", -1.0)):
        hx = sg * P["hip_x"] * s
        add(_cyl((hx, P["hip_y"] * s, 0), (hx, P["knee_y"] * s, 0),
                 P["thigh_r"] * s, P["thigh_r"] * s * 0.80, n, rng))
        add(_cyl((hx, P["knee_y"] * s, 0), (hx, P["ankle_y"] * s, 0),
                 P["shin_r"] * s * 1.05, P["shin_r"] * s, n, rng))
        r = P["foot_r"] * s * 0.85
        add(_box((hx - r, 0.0, -P["foot_back"] * s),
                 (hx + r, P["ankle_y"] * s * 1.2, P["foot_front"] * s), n, rng))
        j[f"hip.{side}"] = np.array([hx, P["hip_y"] * s, 0.0])
        j[f"knee.{side}"] = np.array([hx, P["knee_y"] * s, 0.0])
        j[f"ankle.{side}"] = np.array([hx, P["ankle_y"] * s, 0.0])
        j[f"ball.{side}"] = np.array([hx, 0.012 * s, 0.070 * s])
        j[f"toe_end.{side}"] = np.array([hx, 0.010 * s, P["foot_front"] * s])

    if coat > 0.0:
        top = 0.70 * s
        bot = coat * s
        skirt = _cyl((0, top, 0), (0, bot, 0), P["waist_r"] * s * 1.05,
                     P["waist_r"] * s * 1.9, n * 2, rng)
        skirt[:, 2] *= 0.55          # garments are wide but not that deep
        add(skirt)

    v = np.vstack(pts)
    if jitter > 0:
        v = v + rng.normal(0.0, jitter * s, v.shape)
    # recentre so the feet sit exactly on y = 0
    v[:, 1] -= v[:, 1].min()
    return v, j


def rotate_axis_aligned(v, perm, signs):
    """Apply an axis-aligned rotation: canonical i -> world perm[i] * signs[i]."""
    out = np.empty_like(v)
    for i in range(3):
        out[:, perm[i]] = signs[i] * v[:, i]
    return out


def rotation_matrix(perm, signs):
    m = np.zeros((3, 3))
    for i in range(3):
        m[perm[i], i] = signs[i]
    return m
