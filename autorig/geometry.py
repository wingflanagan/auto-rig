"""Pure-numpy humanoid geometry analysis: orientation + joint landmarks.

No bpy import anywhere in this module, so every function here is unit-testable
outside Blender and inside it.

CANONICAL FRAME (everything downstream is expressed in this frame)

    +X = the character's own LEFT
    +Y = up  (0 = floor under the feet)
    +Z = the direction the character FACES  (the toes point this way)

A 3x3 matrix ``R`` maps world coordinates into the canonical frame::

    c = R @ v            (row-vector form: c = V @ R.T)
    v = R.T @ c

Design rules, dictated by the target input (AI-generated humanoids that are
often non-manifold, mixed-winding, blobby, off-centre and mis-scaled):

* No assumption that the tallest axis is "up".  A T-pose human's arm span is
  within a few percent of their height, so that test is a coin flip.  The
  orientation is chosen by *structure*: feet split in two, narrow head on top,
  arms out at shoulder height, feet pointing forward.
* Every measurement has an anthropometric fallback, and the caller is told
  which measurements were used and which fell back.  Nothing raises on weird
  geometry; it degrades and reports.
* Joints are placed at the *centroid of the mesh cross-section* at that joint's
  height/position, so they follow the actual surface instead of a template.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# Anthropometric fallback ratios, as a fraction of total height measured from
# the floor.  Standard adult proportions (Drillis & Contini); only used when a
# measurement cannot be trusted on the given surface.
# ---------------------------------------------------------------------------
RATIO_CROTCH = 0.470
RATIO_HIP_JOINT = 0.520      # greater trochanter
RATIO_KNEE = 0.285
RATIO_ANKLE = 0.039
RATIO_SHOULDER = 0.818       # acromion (arm joint)
RATIO_NECK = 0.870
RATIO_CHIN = 0.870
RATIO_TOP = 1.0
RATIO_HEAD_BASE = 0.905
RATIO_CLAVICLE_X = 0.075     # clavicle root, fraction of height from midline
RATIO_ELBOW = 0.510          # along the arm, shoulder -> wrist
RATIO_KNUCKLE = 0.845        # hand length before fingertips
RATIO_SHOULDER_X = 0.100     # shoulder joint, fraction of height from midline
RATIO_LEG_X = 0.090          # hip lateral offset when legs cannot be found

ARM_HAND_FRACTION = 0.105    # hand length as a fraction of height


# ---------------------------------------------------------------------------
# small numeric helpers
# ---------------------------------------------------------------------------

def _proper_rotations():
    """The 24 orientation-preserving signed permutation matrices (c = M @ v)."""
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            m = np.zeros((3, 3))
            for row, col in enumerate(perm):
                m[row, col] = signs[row]
            if np.linalg.det(m) > 0.5:
                mats.append(m)
    return mats


def _gauss(x, mu, sigma):
    return float(np.exp(-0.5 * ((x - mu) / max(sigma, 1e-9)) ** 2))


def _sigmoid(x):
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0))))


def _weighted_median(x, w):
    if len(x) == 0:
        return 0.0
    order = np.argsort(x)
    x, w = x[order], w[order]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return float(np.median(x))
    return float(x[np.searchsorted(cw, 0.5 * cw[-1])])


def face_area_weights(vertices, faces):
    """Per-vertex area weights from a triangle mesh.  Robust to junk faces."""
    vertices = np.asarray(vertices, dtype=np.float64)
    n = len(vertices)
    w = np.zeros(n, dtype=np.float64)
    if faces is None or len(faces) == 0:
        return np.ones(n, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    ok = (f >= 0).all(axis=1) & (f < n).all(axis=1)
    f = f[ok]
    if len(f) == 0:
        return np.ones(n, dtype=np.float64)
    a, b, c = (vertices[f[:, 0]], vertices[f[:, 1]], vertices[f[:, 2]])
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    area = np.where(np.isfinite(area), np.abs(area), 0.0)
    contrib = area / 3.0
    for k in range(3):
        np.add.at(w, f[:, k], contrib)
    if not np.isfinite(w).all() or w.sum() <= 0:
        return np.ones(n, dtype=np.float64)
    return w


def _components(n, faces):
    """Connected-component labels for a triangle mesh (vectorised propagation).

    Labels are propagated along edges with pointer jumping instead of a Python
    union-find loop, so a 150k-face mesh costs a handful of numpy passes rather
    than hundreds of thousands of interpreted operations.
    """
    f = np.asarray(faces, dtype=np.int64)
    a = f[:, [0, 1, 2]].ravel()
    b = f[:, [1, 2, 0]].ravel()
    label = np.arange(n, dtype=np.int64)
    for _ in range(64):
        before = label.copy()
        np.minimum.at(label, a, label[b])
        np.minimum.at(label, b, label[a])
        for _ in range(4):                    # pointer jumping
            label = np.minimum(label, label[label])
        if np.array_equal(before, label):
            break
    return label


def sanitize(vertices, faces=None, min_abs=8, min_frac=0.0005,
             max_drop_frac=0.30):
    """Mask of vertices worth using: drop junk without amputating real surface.

    Junk in AI-generated meshes is *disconnected* geometry — loose vertices and
    crumbs left behind by the generator.  Two other tests were tried and both
    were wrong for a T-pose:

    * a per-axis sigma test amputates the hands, because the lateral vertex
      distribution is bimodal (spine peak plus two arms);
    * a spatial-isolation test preferentially removes the outermost points,
      which are exactly the fingertips and toe tips that define the extents.

    Connected components have neither flaw: they only remove geometry with no
    faces attached to the rest of the surface, and a legitimate separate part
    (a hat, a detached boot) is far larger than the threshold and survives.
    """
    v = np.asarray(vertices, dtype=np.float64)
    n = len(v)
    keep = np.isfinite(v).all(axis=1)
    if faces is not None and len(faces):
        f = np.asarray(faces, dtype=np.int64)
        ok = (f >= 0).all(axis=1) & (f < n).all(axis=1)
        f = f[ok]
        if len(f):
            roots = _components(n, f)
            used = np.unique(f)
            counts = np.bincount(roots[used], minlength=n)
            threshold = max(min_abs, int(min_frac * len(used)))
            small = (counts[roots] < threshold) & (counts[roots] > 0)
            # vertices not referenced by any face are loose: drop them too
            referenced = np.zeros(n, dtype=bool)
            referenced[used] = True
            drop = small | (~referenced & keep)
            if drop.mean() <= max_drop_frac:
                keep &= ~drop
            else:
                keep &= referenced       # pathological: keep all face geometry
    return keep


def _iso_once(v, resolution, radius=1):
    """Per-point occupied-neighbour-cell count, used as an isolation score."""
    n = len(v)
    lo = v.min(axis=0)
    span = np.subtract(v.max(axis=0), lo)
    span[span <= 0] = 1.0
    res = int(resolution)
    cell = np.clip(np.floor((v - lo) / span * (res - 1)).astype(np.int64), 0, res - 1)
    key = (cell[:, 0] * res + cell[:, 1]) * res + cell[:, 2]
    uniq, counts = np.unique(key, return_counts=True)
    neigh = np.zeros(len(uniq), dtype=np.int64)
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            for dz in range(-radius, radius + 1):
                q = (((cell[:, 0] + dx).clip(0, res - 1) * res
                      + (cell[:, 1] + dy).clip(0, res - 1)) * res
                     + (cell[:, 2] + dz).clip(0, res - 1))
                pos = np.clip(np.searchsorted(uniq, q), 0, len(uniq) - 1)
                hits = uniq[pos] == q
                np.add.at(neigh, pos[hits], 1)
    return neigh[np.searchsorted(uniq, key)]


def _isolation_mask(v, w=None, resolution=None, max_drop_frac=0.03,
                    min_keep=32, radius=1, passes=4):
    """Fallback for point clouds with no faces: peel off isolated points.

    Grid resolution follows the point count so the test means the same thing on
    a 4k cloud and a 160k mesh.  Crumbs often sit in small clusters, so a single
    pass leaves a few behind that still wreck the bounding box; the pass is
    therefore repeated until it stops finding anything, with a total budget of
    ``max_drop_frac`` so a legitimate sparse surface is never eaten.
    """
    n = len(v)
    keep = np.ones(n, dtype=bool)
    if n < min_keep * 4:
        return keep
    if resolution is None:
        resolution = int(max(24, min(96, round(2.0 * n ** (1.0 / 3.0)))))
    budget = max(int(max_drop_frac * n), 1)
    dropped = 0
    idx = np.arange(n)
    for _ in range(passes):
        if keep.sum() < min_keep * 2 or dropped >= budget:
            break
        sub = idx[keep]
        score = _iso_once(v[sub], resolution, radius=radius)
        isolated = score <= 1
        if not isolated.any():
            break
        victims = sub[isolated][: max(budget - dropped, 0)]
        if not len(victims):
            break
        keep[victims] = False
        dropped += len(victims)
    return keep if keep.sum() >= min_keep else np.ones(n, dtype=bool)


# ---------------------------------------------------------------------------
# slice statistics along one axis# ---------------------------------------------------------------------------
# slice statistics along one axis# ---------------------------------------------------------------------------
# slice statistics along one axis# ---------------------------------------------------------------------------
# slice statistics along one axis# ---------------------------------------------------------------------------
# slice statistics along one axis
# ---------------------------------------------------------------------------

class SliceProfile:
    """Binned statistics of a point cloud along one axis.

    For bins along `coord`, records total weight, the weighted centroid of the
    other two axes, and a thickness (2x weighted RMS radius about that
    centroid).  Empty bins are marked invalid instead of being filled in.
    """

    def __init__(self, coord, others, w, bins=64, lo=None, hi=None):
        coord = np.asarray(coord, dtype=np.float64)
        others = np.asarray(others, dtype=np.float64)
        w = np.asarray(w, dtype=np.float64)
        self.lo = float(coord.min() if lo is None else lo)
        self.hi = float(coord.max() if hi is None else hi)
        self.bins = int(bins)
        span = max(self.hi - self.lo, 1e-12)
        inside = (coord >= self.lo) & (coord <= self.hi)
        idx = np.clip(((coord - self.lo) / span * self.bins).astype(np.int64),
                      0, self.bins - 1)
        idx = np.where(inside, idx, -1)

        self.weight = np.zeros(self.bins)
        self.centroid = np.zeros((self.bins, 2))
        self.m2 = np.zeros((self.bins, 2))
        for b in range(self.bins):
            sel = idx == b
            wb = w[sel]
            tw = float(wb.sum())
            self.weight[b] = tw
            if tw <= 0:
                continue
            ob = others[sel]
            cen = (ob * wb[:, None]).sum(axis=0) / tw
            self.centroid[b] = cen
            d = ob - cen
            self.m2[b] = (d * d * wb[:, None]).sum(axis=0) / tw

        self.center_pos = self.lo + (np.arange(self.bins) + 0.5) / self.bins * span
        self.width = span / self.bins
        valid = self.weight > 0
        self.valid = valid
        # thickness in metres: 2 x weighted RMS radius (sqrt of summed variance)
        var = np.where(valid, self.m2.sum(axis=1), np.nan)
        self.thickness = np.where(valid, 2.0 * np.sqrt(np.maximum(var, 0.0)), np.nan)

    def coord_at(self, frac):
        return self.lo + frac * (self.hi - self.lo)

    def bin_at(self, value):
        span = max(self.hi - self.lo, 1e-12)
        b = int((value - self.lo) / span * self.bins)
        return int(np.clip(b, 0, self.bins - 1))

    def smooth(self, values, sigma_bins=1.5, mask=None):
        """Gaussian-smooth a per-bin series, ignoring invalid bins."""
        v = np.asarray(values, dtype=np.float64).copy()
        ok = np.isfinite(v)
        if mask is not None:
            ok &= mask
        if ok.sum() < 2:
            return v
        r = max(1, int(round(3 * sigma_bins)))
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_bins) ** 2)
        num = np.zeros_like(v)
        den = np.zeros_like(v)
        vv = np.where(ok, v, 0.0)
        for i, kv in enumerate(k):
            shift = i - r
            if shift == 0:
                num += kv * vv
                den += kv * ok
            elif shift > 0:
                num[shift:] += kv * vv[:-shift]
                den[shift:] += kv * ok[:-shift]
            else:
                num[:shift] += kv * vv[-shift:]
                den[:shift] += kv * ok[-shift:]
        out = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
        return np.where(ok, out, np.nan)

    def centroid_at(self, value):
        """Slice centroid + thickness at an arbitrary position.

        Interpolates between the nearest valid bins on each side rather than
        snapping to whichever is closest: on an unevenly sampled surface the
        nearest populated bin can be far away and belong to a different body
        part (this is how a foot once moved the ankle joint 8 cm forward).
        """
        b = self.bin_at(value)
        if self.valid[b]:
            return self.centroid[b].copy(), float(self.thickness[b])
        idx = np.where(self.valid)[0]
        if len(idx) == 0:
            return np.zeros(2), 0.0
        below = idx[idx < b]
        above = idx[idx > b]
        if len(below) and len(above):
            lo, hi = int(below.max()), int(above.min())
            span = max(hi - lo, 1)
            t = float(np.clip((b - lo) / span, 0.0, 1.0))
            cen = self.centroid[lo] * (1.0 - t) + self.centroid[hi] * t
            th = self.thickness[lo] * (1.0 - t) + self.thickness[hi] * t
            return cen, float(th)
        near = int(below.max()) if len(below) else int(above.min())
        return self.centroid[near].copy(), float(self.thickness[near])

    def centroid_in_band(self, lo, hi):
        """Weighted mean slice centroid over a range of positions.

        Averaging a band is far steadier than sampling one height: a single
        height can land in a gap between rings of a sparse mesh, or inside a
        garment fold, and returns nonsense.
        """
        sel = self.valid & (self.center_pos >= lo) & (self.center_pos <= hi)
        if not sel.any():
            return None
        wts = self.weight[sel]
        total = float(wts.sum())
        if total <= 0:
            return None
        return (self.centroid[sel] * wts[:, None]).sum(axis=0) / total


def _thickness_profile(coord, others, w, bins=96):
    return SliceProfile(coord, others, w, bins=bins)


def _argmin_in(profile, values, lo, hi, fallback, edge_bins=2,
               min_prominence=0.04, side_bins=3, min_fill=0.15):
    """Position of a *prominent, populated* local minimum of a series in [lo, hi].

    Returns (position, trusted).  ``trusted`` is False when

      * the dip is not deeper than its shoulders by ``min_prominence``
        (relative) — on a limb that tapers smoothly from thigh to ankle the
        thinnest bin is anywhere at the bottom of the taper, which is not a
        knee, and trusting it costs ~9 cm;
      * the bin is a sampling gap rather than a real narrowing (its weight is
        below ``min_fill`` of the median populated bin) — AI meshes are very
        unevenly sampled, so a few stray points in a sparse bin can fake a
        narrow waist or wrist;
      * the minimum sits on the edge of the search window (a monotone slope);
      * the series is too flat to mean anything.

    Callers fall back to the anthropometric ratio, which is far better than a
    confidently wrong 9 cm error.
    """
    m = profile.center_pos
    sel = (m >= lo) & (m <= hi) & np.isfinite(values)
    if sel.sum() < 2 * side_bins + 2:
        return fallback, False
    idx = np.where(sel)[0]

    # ignore bins that are too sparsely populated to be trusted
    wts = profile.weight[idx]
    populated = wts > 0
    if not populated.any():
        return fallback, False
    median_w = float(np.median(wts[populated]))
    enough = wts >= min_fill * median_w
    if enough.sum() < 2 * side_bins + 2:
        return fallback, False

    sm = profile.smooth(np.asarray(values, dtype=float), sigma_bins=1.2)
    series = np.where(enough, sm[idx], np.nan)
    usable = np.isfinite(series)
    if usable.sum() < 2 * side_bins + 2:
        return fallback, False

    j = int(np.argmin(np.where(usable, series, np.inf)))
    pos = float(m[idx[j]])
    if j < edge_bins or j > len(idx) - 1 - edge_bins:
        return pos, False
    if j - side_bins < 0 or j + side_bins > len(idx) - 1:
        return pos, False
    v = float(series[j])
    if not np.isfinite(v) or v <= 0:
        return pos, False
    left = series[max(0, j - side_bins):j]
    right = series[j + 1:j + 1 + side_bins]
    left = left[np.isfinite(left)]
    right = right[np.isfinite(right)]
    if len(left) == 0 or len(right) == 0:
        return pos, False
    shoulder_val = min(float(left.min()), float(right.min()))
    prominence = (shoulder_val - v) / v
    valid = series[usable]
    flat = (valid.max() - valid.min()) < 0.02 * max(abs(float(np.median(valid))), 1e-9)
    return pos, bool(prominence >= min_prominence and not flat)


def _center_gap_score(x, w, x0, n_bins=48, center_frac=0.16):
    """How empty the midline is: ~1 for two separated legs, ~0 for one blob."""
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if len(x) == 0 or w.sum() <= 0:
        return 0.0
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-9:
        return 0.0
    hist, edges = np.histogram(x, bins=n_bins, range=(lo, hi), weights=w)
    dens = hist / max(hist.max(), 1e-12)
    mid = 0.5 * (edges[1:] + edges[:-1])
    half = (hi - lo) * center_frac * 0.5
    # measure emptiness around the body midline (x0), not the bbox centre
    center = np.abs(mid - x0) <= max(half, 1e-9)
    if not center.any():
        return 0.0
    return float(np.clip(1.0 - dens[center].mean(), 0.0, 1.0))


# ---------------------------------------------------------------------------
# orientation
# ---------------------------------------------------------------------------

@dataclass
class Orientation:
    matrix: np.ndarray          # world -> canonical (c = V @ matrix.T)
    score: float
    candidates: list = field(default_factory=list)   # (score, label, matrix)
    diagnostics: dict = field(default_factory=dict)

    def to_canonical(self, v):
        v = np.asarray(v, dtype=np.float64)
        if v.ndim == 1:
            return self.matrix @ v
        return v @ self.matrix.T

    def to_world(self, c):
        c = np.asarray(c, dtype=np.float64)
        if c.ndim == 1:
            return self.matrix.T @ c
        return c @ self.matrix


def _width_profile(c, w, h, lo_y, bins=48):
    """Horizontal bounding width per vertical bin (max of the x and z extents)."""
    y = c[:, 1] - lo_y
    width = np.full(bins, np.nan)
    span = max(h, 1e-12)
    for b in range(bins):
        y0 = b * span / bins
        y1 = (b + 1) * span / bins
        sel = (y >= y0) & (y < y1)
        if sel.sum() < 4:
            continue
        width[b] = max(np.ptp(c[sel, 0]), np.ptp(c[sel, 2]))
    centers = (np.arange(bins) + 0.5) / bins * span
    return centers, width


def _head_signature(centers, widths, h):
    """Score whether the top of the axis holds a head: a narrow neck, then a lump.

    A tapering shape (a hand at the end of an arm) has its narrowest point at the
    very end with nothing wider beyond it, so it scores ~0.  A real head scores
    high.
    """
    ok = np.isfinite(widths)
    if ok.sum() < 8:
        return 0.0
    neck_sel = ok & (centers > 0.80 * h) & (centers < 0.93 * h)
    head_sel = ok & (centers >= 0.93 * h)
    if neck_sel.sum() < 2 or head_sel.sum() < 1:
        return 0.0
    neck = float(np.min(widths[neck_sel]))
    head = float(np.max(widths[head_sel]))
    if neck <= 1e-9:
        return 0.0
    ratio = head / neck
    wider = _sigmoid((ratio - 1.15) / 0.08)          # 0 for a taper, ~1 for a head
    span_w = float(np.nanmax(widths))
    narrow = float(np.clip(1.0 - (head / max(span_w, 1e-9)) / 0.60, 0.0, 1.0))
    return float(wider * narrow)


def _score_orientation(c, w, diag=None):
    """Human-likeness score for points already in a candidate frame.

    Deliberately structural, because the classic "the tallest axis is up" test
    is a coin flip on a T-pose (arm span ~= height) and "span ~= height" is
    destroyed by a merged or missing arm.  What is reliably true:
      * front-to-back depth is a small fraction of height  (strongest signal)
      * the legs split in two at the midline in the lower body
      * the arms make the silhouette widest near the top
      * the top ends in a head above a narrow neck
      * the feet stick out forward
    """
    out = {}
    lo = c.min(axis=0)
    hi = c.max(axis=0)
    ext = np.maximum(hi - lo, 1e-9)
    h = float(ext[1])
    span, dep = float(ext[0]), float(ext[2])

    # 1. proportions.  Depth must be a small fraction of height; a humanoid is
    #    never as deep as it is tall.  Width is only penalised when absurdly
    #    wide, so a missing or merged arm cannot sink the correct orientation.
    dep_ok = _gauss(dep / h, 0.26, 0.18)
    wide_ok = 1.0 if span / h <= 1.35 else _gauss(span / h, 1.0, 0.18)
    out["proportions"] = float(dep_ok * wide_ok)

    y = c[:, 1] - lo[1]

    # 2. the two legs create a void at the midline in the lower body
    band = (y > 0.03 * h) & (y < 0.42 * h)
    x0 = _weighted_median(c[:, 0], w)
    split = _center_gap_score(c[band, 0], w[band], x0) if band.sum() > 8 else 0.0
    out["leg_split"] = float(np.clip(split, 0.0, 1.0))

    centers, widths = _width_profile(c, w, h, lo[1])
    out["head"] = _head_signature(centers, widths, h)

    # 3. arms: the widest horizontal extent happens at shoulder height, not at
    #    the middle of the axis (which is what a limb axis looks like).
    if np.isfinite(widths).sum() > 4:
        with np.errstate(invalid="ignore"):
            wmax = float(np.nanmax(widths))
            shoulder_band = (centers > 0.68 * h) & (centers < 0.92 * h)
            band_vals = widths[shoulder_band]
            arm_peak = (float(np.nanmax(band_vals))
                        if band_vals.size and np.isfinite(band_vals).any() else 0.0)
        out["arms_out"] = float(np.clip(arm_peak / max(wmax, 1e-9), 0.0, 1.0))
    else:
        out["arms_out"] = 0.0

    # 4. feet point forward: the lowest slice sticks out toward +Z
    foot = (y >= 0.0) & (y < 0.045 * h)
    above = (y >= 0.055 * h) & (y < 0.13 * h)
    if foot.sum() > 4 and above.sum() > 4:
        zf = float(np.average(c[foot, 2], weights=w[foot]))
        za = float(np.average(c[above, 2], weights=w[above]))
        out["feet_forward"] = _sigmoid((zf - za) / (0.012 * h + 1e-9))
    else:
        out["feet_forward"] = 0.5

    # 5. a human is a vertical column: the feet and the head both sit near the
    #    body midline.  Along a limb axis the two ends are hands, half a body
    #    away from the midline, which is what finally separates "up" from
    #    "left-right" when arm span and height are within a few percent.
    def band_offset(lo_frac, hi_frac):
        sel = (y >= lo_frac * h) & (y <= hi_frac * h)
        if sel.sum() < 4 or w[sel].sum() <= 0:
            return 0.0
        return abs(float(_wcentroid(c[sel], w[sel])[0]) - x0) / h

    off = max(band_offset(0.0, 0.05), band_offset(0.95, 1.0))
    out["column"] = float(np.exp(-0.5 * (off / 0.10) ** 2))

    score = (
        1.45 * out["proportions"]
        + 1.35 * out["leg_split"]
        + 1.05 * out["head"]
        + 1.15 * out["arms_out"]
        + 0.80 * out["feet_forward"]
        + 1.25 * out["column"]
    )
    if diag is not None:
        diag.update(out)
        diag.update({"height": h, "span": span, "depth": dep})
    return score


def infer_orientation(vertices, weights=None, max_points=60000, verbose=False):
    """Find the rotation mapping world -> canonical humanoid frame.

    Returns an :class:`Orientation`.  Tries all 24 axis-aligned orientations
    (AI meshes arrive axis-aligned in practice) and keeps the most human one;
    if even the winner is weak, the best guess is still returned with a low
    confidence so the caller can proceed instead of failing.
    """
    v = np.asarray(vertices, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 8:
        raise ValueError("need an (N,3) array of at least 8 vertices")
    v = v[np.isfinite(v).all(axis=1)]
    if len(v) < 8:
        raise ValueError("not enough finite vertices to orient")
    w = np.ones(len(v)) if weights is None else np.asarray(weights, float)
    keep = _isolation_mask(v, w)

    v, w = v[keep], w[keep]
    if len(v) > max_points:
        step = int(np.ceil(len(v) / max_points))
        v, w = v[::step], w[::step]
        w = w / max(w.sum(), 1e-12)

    best = None
    cands = []
    for m in _proper_rotations():
        c = v @ m.T
        diag = {}
        s = _score_orientation(c, w, diag)
        cands.append((s, m, diag))
        if best is None or s > best[0]:
            best = (s, m, diag)
    cands.sort(key=lambda t: -t[0])
    if verbose:
        for s, m, d in cands[:4]:
            print(f"  orient {s:6.3f}  up={np.argmax(np.abs(m[:,1]))} "
                  f"{ {k: round(v_, 3) for k, v_ in d.items() if k != 'height'} }")
    score, mat, diag = best
    diagnostics = dict(diag)
    diagnostics["runner_up"] = round(float(cands[1][0]), 4) if len(cands) > 1 else None
    diagnostics["margin"] = round(float(score - cands[1][0]), 4) if len(cands) > 1 else None
    diagnostics["confidence"] = min(float(score) / 7.05, 1.0) if score else 0.0
    diagnostics["outlier_points_dropped"] = int((~keep).sum())
    return Orientation(matrix=mat, score=float(score),
                       candidates=[(s, m) for s, m, _ in cands[:6]],
                       diagnostics=diagnostics)


# ---------------------------------------------------------------------------
# joint landmarks
# ---------------------------------------------------------------------------

JOINT_ORDER = (
    "root", "pelvis", "spine", "spine1", "chest", "neck", "head",
    "clavicle.L", "shoulder.L", "elbow.L", "wrist.L", "hand_end.L",
    "clavicle.R", "shoulder.R", "elbow.R", "wrist.R", "hand_end.R",
    "hip.L", "knee.L", "ankle.L", "ball.L", "toe_end.L",
    "hip.R", "knee.R", "ankle.R", "ball.R", "toe_end.R",
)


@dataclass
class Landmarks:
    """Joint positions in the canonical frame, plus how they were obtained."""

    joints: dict = field(default_factory=dict)
    height: float = 0.0
    orientation: np.ndarray = field(default_factory=lambda: np.eye(3))
    measured: dict = field(default_factory=dict)   # name -> bool
    meta: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def joint(self, name):
        return self.joints[name]

    def to_world(self, point):
        return self.orientation.T @ np.asarray(point, dtype=np.float64)

    def all_world(self):
        return {k: self.orientation.T @ v for k, v in self.joints.items()}

    def summary(self):
        rows = []
        for name in JOINT_ORDER:
            if name not in self.joints:
                continue
            p = self.joints[name]
            tag = "measured" if self.measured.get(name) else "ratio"
            rows.append(f"  {name:12s} ({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f})  {tag}")
        return "\n".join(rows)


def _wcentroid(points, w):
    tw = float(w.sum())
    if tw <= 0:
        return points.mean(axis=0)
    return (points * w[:, None]).sum(axis=0) / tw


def _find_crotch(c, w, x0, h, warn):
    """Height where the two legs merge into one blob."""
    step = max(0.006 * h, 1e-6)
    levels = np.arange(0.16 * h, 0.62 * h, step)
    vals = np.full(len(levels), np.nan)
    for i, yl in enumerate(levels):
        sel = (c[:, 1] >= yl) & (c[:, 1] < yl + step)
        if sel.sum() < 16:
            continue
        vals[i] = np.percentile(np.abs(c[sel, 0] - x0), 10)
    ok = np.isfinite(vals)
    if ok.sum() < 6:
        warn("crotch: too few usable slices")
        return RATIO_CROTCH * h, False
    base = np.nanmedian(vals[(levels > 0.20 * h) & (levels < 0.33 * h)])
    if not np.isfinite(base) or base < 0.020 * h:
        warn("crotch: no leg separation found (single-column or skirt)")
        return RATIO_CROTCH * h, False
    thr = 0.40 * base
    for i, yl in enumerate(levels):
        if yl < 0.30 * h or not np.isfinite(vals[i]):
            continue
        ahead = vals[i:i + 4]
        ahead = ahead[np.isfinite(ahead)]
        if vals[i] < thr and len(ahead) and (ahead < thr * 1.4).all():
            return float(yl), True
    warn("crotch: merge point not found, using ratio")
    return RATIO_CROTCH * h, False


def _find_arm_centerline(c, w, x0, h):
    """Height and outer extent of the arms (T-pose or drooping)."""
    xa = c[:, 0] - x0
    half_l = float(xa.max())
    half_r = float(-xa.min())
    tip = max(half_l, half_r, 1e-6)
    outer = np.abs(xa) > 0.62 * tip
    if outer.sum() < 8:
        return None
    arm_y = float(_wcentroid(c[outer][:, 1:2], w[outer])[0])
    return {"arm_y": arm_y, "half_l": half_l, "half_r": half_r, "tip": tip}


def _torso_half_width(c, w, x0, h, crotch_y, arm_y):
    lo = crotch_y + 0.06 * h
    hi = arm_y - 0.10 * h
    if hi <= lo:
        lo, hi = crotch_y + 0.02 * h, crotch_y + 0.20 * h
    sel = (c[:, 1] >= lo) & (c[:, 1] <= hi)
    if sel.sum() < 20:
        return 0.10 * h
    return float(np.percentile(np.abs(c[sel, 0] - x0), 97.0))


def _split_legs_and_midline(c, w, crotch_y, h, iterations=10):
    """Body midline and the two leg centres, from the LOWER BODY only.

    The midline must not be measured over the whole mesh: a missing, merged or
    unusually dense arm drags a global median sideways, which then misclassifies
    leg vertices and puts a knee 5-10 cm off.  The legs and pelvis are the part
    of a humanoid that really is symmetric, so a weighted 2-means on x below the
    crotch gives both the midline and the two leg centres directly.
    """
    sel = (c[:, 1] < crotch_y) & (w > 0)
    if sel.sum() < 24:
        x0 = _weighted_median(c[:, 0], w)
        return float(x0), None
    xs, ws = c[sel, 0], w[sel]
    lo = float(np.percentile(xs, 3))
    hi = float(np.percentile(xs, 97))
    if hi - lo < 1e-9:
        return float(_weighted_median(xs, ws)), None
    centers = np.array([lo + 0.30 * (hi - lo), lo + 0.70 * (hi - lo)])
    for _ in range(iterations):
        d = np.abs(xs[:, None] - centers[None, :])
        owner = np.argmin(d, axis=1)
        new = centers.copy()
        for k in range(2):
            m = owner == k
            if ws[m].sum() > 0:
                new[k] = float((xs[m] * ws[m]).sum() / ws[m].sum())
        if np.allclose(new, centers, atol=1e-9):
            break
        centers = new
    sep = abs(centers[1] - centers[0])
    x0 = 0.5 * float(centers.sum())
    # A skirt or a single column leaves the two centres on top of each other;
    # the mean is still a usable midline, but the split carries no information.
    return x0, (sorted(float(v) for v in centers) if sep > 0.04 * h else None)


def _robust_extent(values, tail_frac=0.005, thin_factor=0.08, min_tail=8):
    """Floor and height from a coordinate axis, discarding a thin sparse tail.

    A real body's top 0.5% of vertices sit within a couple of centimetres of
    each other (the crown of the head); a handful of stray vertices sits far
    above it and stretches the bounding box, which then pushes every
    height-derived joint off.  So a tail is only accepted when it is *dense*: if
    the outermost ``tail_frac`` of the points spans more than ``thin_factor`` of
    the total range, it is treated as junk and the range is clipped to the
    quantile instead.  Applied identically at the bottom (feet) and the top.
    """
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    if n < min_tail * 4:
        return float(v.min()), float(v.max()), False
    lo, hi = float(v.min()), float(v.max())
    k = max(int(tail_frac * n), min_tail)
    clipped = False
    top_q = float(np.partition(v, n - k)[n - k])
    bot_q = float(np.partition(v, k)[k])
    span = max(hi - lo, 1e-12)
    if hi - top_q > thin_factor * span:
        hi = top_q
        clipped = True
    if bot_q - lo > thin_factor * span:
        lo = bot_q
        clipped = True
    return lo, hi, clipped


def enforce_hinge_direction(joints, facing, min_bow_frac=0.020,
                            knee_flat_frac=0.12):
    """Guarantee knees bow forward and elbows bow backward — in that plane.

    A human knee and elbow are hinges: the knee's mid-joint travels toward the
    facing direction when the foot is pulled up (a squat), and the elbow's
    travels away from it when the hand comes to the chest.  That direction is a
    fact about the body, but it is *not* reliably recoverable from janky
    geometry — loose trousers, a foot that skews the leg axis, or a ratio-
    fallback landmark can leave the joint bowing the wrong way, and an IK solver
    will faithfully bend whatever way it is told.

    A knee also has to bend in a *plane*, not just toward a side.  A knee that
    sits laterally off the hip->ankle chord (bow legs, knock knees — normal on
    real and AI-generated bodies alike) tilts that plane, and the IK pole has to
    be placed in the tilted plane to keep the rest pose exact, which leaves no
    pole angle that bends the knee straight ahead: a 45 cm step then swings the
    knee ~25 cm sideways and rolls the thigh 75 deg.  So for the knee the
    lateral component of the bow is removed here, putting the joint back on the
    sagittal plane the hinge actually moves in.  The lateral part of the move is
    sub-centimetre on real bodies (3.7 mm on the reference asset; the reported
    distance also includes the forward pre-bend below).  It cannot deform the
    mesh — it changes where the joint is, not the bind pose.

    ``knee_flat_frac`` caps that move as a fraction of the chord.  The cap is
    intentionally generous (12% of the limb length, ~6 cm on a 1.7 m figure):
    typical AI-generated geometry has bow-legs in the 2–5 cm range and they
    must be fully corrected, while a wildly wrong landmark (10+ cm) is
    truncated rather than blindly moved.

    Elbows keep their lateral component: in a T-pose the arm's chord runs
    sideways, so flattening it would drop the elbow out of its natural line.

    Returns ``(joint, moved_metres, was_limited)`` for every joint that moved;
    ``was_limited`` is True when the cap stopped the flattening, which means the
    landmark is suspect and the caller should say so.
    """
    fwd = np.asarray(facing, dtype=float)
    n = np.linalg.norm(fwd)
    if n < 1e-9:
        return []
    fwd = fwd / n

    fixed = []
    for base, sign, root_key, end_key, flatten in (
            ("knee", 1.0, "hip", "ankle", True),
            ("elbow", -1.0, "shoulder", "wrist", False)):
        for side in ("L", "R"):
            mid_key = f"{base}.{side}"
            r_key, e_key = f"{root_key}.{side}", f"{end_key}.{side}"
            if not all(k in joints for k in (mid_key, r_key, e_key)):
                continue
            root = np.asarray(joints[r_key], dtype=float)
            mid = np.asarray(joints[mid_key], dtype=float)
            end = np.asarray(joints[e_key], dtype=float)
            chord = end - root
            chord_len = float(np.linalg.norm(chord))
            if chord_len < 1e-9:
                continue
            chord_n = chord / chord_len
            # facing, projected perpendicular to the chord
            f = fwd - chord_n * float(fwd @ chord_n)
            fn = float(np.linalg.norm(f))
            if fn < 1e-6:
                continue
            f = f / fn
            off = mid - (root + chord_n * float((mid - root) @ chord_n))
            lateral = off - f * float(off @ f)
            along = sign * float(off @ f)          # positive = correct side
            bow = min_bow_frac * chord_len          # ~2 degrees on a limb
            limited = False

            if flatten:
                # Remove the lateral bow, but move the joint by at most
                # ``knee_flat_frac`` of the chord.  The cap bounds the
                # *displacement*, not the residue: a knee landmark that is 25 cm
                # out is a bad measurement, and dragging it to the midline would
                # wreck the leg to satisfy a number.
                cap = knee_flat_frac * chord_len
                nlat = float(np.linalg.norm(lateral))
                limited = nlat > cap
                if nlat > 1e-9:
                    # keep only what lies beyond the cap: zero when the bow is
                    # small enough to remove outright, else remove `cap` of it
                    lateral = lateral * (max(0.0, nlat - cap) / nlat)

            if (not flatten and along >= bow
                    and float(np.linalg.norm(lateral)) < 1e-9):
                continue                            # already leaning correctly

            new_mid = (root + chord_n * float((mid - root) @ chord_n)
                       + lateral + f * (sign * max(along, bow)))
            moved = float(np.linalg.norm(new_mid - mid))
            if moved < 1e-6:
                continue
            joints[mid_key] = new_mid
            fixed.append((mid_key, round(moved, 4), bool(limited)))
    return fixed


def solve_landmarks(vertices, weights=None, faces=None, orientation=None,
                    verbose=False):
    """Place every joint at the centre of the mesh cross-section that contains it.

    Robustness policy: each measurement is attempted; if it is untrustworthy the
    anthropometric ratio for that landmark is used and the joint is marked
    ``measured=False``.  Nothing here raises on odd geometry.

    Ordering matters: the legs are measured first, because the hip joint is
    triangulated from the crotch, the knee and the ankle before the torso chain
    is laid out above it.
    """
    v = np.asarray(vertices, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 16:
        raise ValueError("solve_landmarks needs an (N,3) array of >= 16 vertices")
    n0 = len(v)
    f = None if faces is None else np.asarray(faces, dtype=np.int64)

    # 1. non-finite vertices are unusable, and face indices must follow them
    finite = np.isfinite(v).all(axis=1)
    if not finite.all():
        if f is not None and len(f):
            remap = np.full(n0, -1, dtype=np.int64)
            remap[finite] = np.arange(int(finite.sum()))
            mapped = np.where((f >= 0) & (f < n0), remap[np.clip(f, 0, n0 - 1)], -1)
            f = mapped[(mapped >= 0).all(axis=1)]
        v = v[finite]
        if weights is not None:
            weights = np.asarray(weights, dtype=float)[finite]

    # 2. drop junk: disconnected geometry when topology exists, isolated
    #    points when it does not.  An explicit weights array is subset to match.
    if f is not None and len(f):
        keep = sanitize(v, f)
    else:
        base_w = (np.ones(len(v)) if weights is None
                  else np.asarray(weights, dtype=float))
        keep = _isolation_mask(v, base_w)
    n_dropped = int((~keep).sum())
    if n_dropped:
        v = v[keep]
        if weights is not None:
            weights = np.asarray(weights, dtype=float)[keep]

    # 3. sampling weights: face area when possible, per-vertex otherwise
    if weights is None and f is not None and len(f):
        valid = (f >= 0).all(axis=1) & (f < len(v)).all(axis=1)
        w = face_area_weights(v, f[valid])
    elif weights is None:
        w = np.ones(len(v))
    else:
        w = np.asarray(weights, dtype=float)
        if len(w) != len(v):
            raise ValueError("weights length does not match vertices")
    if w.sum() <= 0:
        w = np.ones(len(v))

    o = infer_orientation(v, w, verbose=verbose) if orientation is None else orientation
    R = o.matrix if isinstance(o, Orientation) else np.asarray(o, dtype=float)
    c = v @ R.T

    warnings = []
    def warn(msg):
        warnings.append(msg)

    # floor and height from a dense part of the vertical distribution, so stray
    # vertices above the head or below the feet cannot rescale the whole rig
    y_lo, y_hi, tail_clipped = _robust_extent(c[:, 1])
    if tail_clipped:
        warn("height: ignored a sparse tail of stray vertices above/below the body")
    y0 = float(y_lo)
    c = c.copy()
    c[:, 1] -= y0
    h = float(y_hi - y_lo)
    if h <= 1e-9:
        raise ValueError("degenerate mesh: zero height along the inferred up axis")
    # midline from the lower body: robust to a missing/dense arm
    crotch_guess = 0.47 * h
    x0, leg_centers = _split_legs_and_midline(c, w, crotch_guess, h)

    def slab(y_lo, y_hi, lateral=None, side=0):
        m = (c[:, 1] >= y_lo) & (c[:, 1] <= y_hi)
        if lateral is not None:
            m &= ((c[:, 0] - x0) * side) > lateral
        ok = m & (w > 0)
        if ok.sum() < 4:
            return None
        return _wcentroid(c[ok], w[ok])

    # ---- 1. legs: crotch, then per-side knee/ankle ----------------------
    measured = {}
    crotch_y, ok = _find_crotch(c, w, x0, h, warn)
    if not (0.43 * h <= crotch_y <= 0.55 * h):
        if ok:
            warn("crotch: measured %.2fH is implausible (skirt/coat hem?); "
                 "using ratio %.2fH" % (crotch_y / h, RATIO_CROTCH))
        ok = False
        crotch_y = RATIO_CROTCH * h
    measured["crotch"] = ok

    # refine with the measured crotch, and take the leg centres with it
    x0_refined, leg_centers2 = _split_legs_and_midline(c, w, crotch_y, h)
    if abs(x0_refined - x0) < 0.12 * h:
        x0 = x0_refined
        leg_centers = leg_centers2 or leg_centers

    leg = {}
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        xa = c[:, 0] - x0
        if leg_centers is not None:
            # assign each low vertex to the nearer of the two detected legs
            own = np.argmin(np.abs(c[:, 0][:, None] - np.array(leg_centers)[None, :]),
                            axis=1)
            want = 1 if sgn > 0 else 0
            sel = ((c[:, 1] < crotch_y + 0.01 * h) & (own == want) & (w > 0))
        else:
            sel = (c[:, 1] < crotch_y + 0.01 * h) & ((xa * sgn) > 0.0) & (w > 0)
        if sel.sum() < 24:
            leg[side] = None
            warn("leg %s: no separable leg; using ratio layout" % side)
            continue
        prof = SliceProfile(c[sel, 1], c[sel][:, [0, 2]], w[sel], bins=80,
                            lo=0.0, hi=crotch_y)
        ankle_y, ok_a = _argmin_in(prof, prof.thickness, 0.012 * h, 0.10 * h,
                                   RATIO_ANKLE * h)
        if not ok_a:
            ankle_y = RATIO_ANKLE * h
        knee_y, ok_k = _argmin_in(prof, prof.thickness, 0.22 * h, 0.35 * h,
                                  RATIO_KNEE * h)
        if not ok_k:
            knee_y = RATIO_KNEE * h
        leg[side] = dict(prof=prof, ankle_y=float(ankle_y), knee_y=float(knee_y))
        measured["ankle.%s" % side] = ok_a
        measured["knee.%s" % side] = ok_k

    # ---- 2. hip height: median of three independent estimates -----------
    est = [crotch_y + 0.05 * h, RATIO_HIP_JOINT * h]
    if all(leg[k] for k in leg):
        ka = np.mean([leg[k]["knee_y"] for k in leg])
        aa = np.mean([leg[k]["ankle_y"] for k in leg])
        est.append(2.0 * float(ka) - float(aa))      # knee is the midpoint
    hip_y = float(np.clip(np.median(est), crotch_y + 0.01 * h, 0.57 * h))

    # ---- 3. torso, neck, head -------------------------------------------
    joints = {}
    pc = slab(hip_y - 0.02 * h, hip_y + 0.02 * h)
    measured["pelvis"] = pc is not None
    pelvis_c = np.array([x0, hip_y, (pc[2] if pc is not None else 0.0)])

    arm = _find_arm_centerline(c, w, x0, h)
    torso_half = _torso_half_width(c, w, x0, h, crotch_y,
                                   arm["arm_y"] if arm else RATIO_SHOULDER * h)
    if arm is None:
        warn("arms: no lateral structure found; using ratio shoulder height")
        arm_y = RATIO_SHOULDER * h
        present = {"L": False, "R": False}
        half = {"L": torso_half + 0.33 * h, "R": torso_half + 0.33 * h}
    else:
        arm_y = arm["arm_y"]
        present = {"L": arm["half_l"] > torso_half + 0.06 * h,
                   "R": arm["half_r"] > torso_half + 0.06 * h}
        half = {"L": arm["half_l"], "R": arm["half_r"]}
    if not (present["L"] and present["R"]):
        warn("arms: one or both arms could not be separated from the torso")

    prof_torso = SliceProfile(c[:, 1], c[:, [0, 2]], w, bins=96)
    neck_y, neck_ok = _argmin_in(prof_torso, prof_torso.thickness,
                                 max(arm_y + 0.02 * h, 0.80 * h), 0.945 * h,
                                 RATIO_NECK * h)
    if not neck_ok:
        neck_y = RATIO_NECK * h
    measured["neck"] = neck_ok
    neck_y = float(np.clip(neck_y, arm_y + 0.01 * h, 0.95 * h))
    head_y = float(min(neck_y + 0.020 * h, 0.985 * h))

    for nm, frac in (("pelvis", 0.0), ("spine", 0.25), ("spine1", 0.50),
                     ("chest", 0.75), ("neck", 1.0)):
        if nm == "pelvis":
            joints["pelvis"] = pelvis_c.copy()
            continue
        yy = hip_y + frac * (neck_y - hip_y)
        cl = slab(yy - 0.012 * h, yy + 0.012 * h)
        measured[nm] = cl is not None
        joints[nm] = np.array([x0, yy, (cl[2] if cl is not None else pelvis_c[2])])
    joints["head"] = np.array([x0, head_y, joints["neck"][2]])
    measured["head"] = True
    top_c = slab(0.965 * h, h + 1e-9)
    joints["head_end"] = np.array([x0, h, float(top_c[2]) if top_c is not None
                                   else joints["neck"][2]])
    measured["head_end"] = True
    joints["root"] = np.array([x0, 0.0, joints["pelvis"][2]])
    measured["root"] = True

    # ---- 4. arms ---------------------------------------------------------
    arm_len_h = 0.332 * h
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        d_tip = half[side]
        shoulder_d = max(torso_half * 0.90, 0.04 * h)
        fallback_wrist = max(d_tip - ARM_HAND_FRACTION * h, shoulder_d + 0.10 * h)
        xa = c[:, 0] - x0
        band = np.abs(c[:, 1] - arm_y) < 0.085 * h
        sel = band & ((xa * sgn) > 0.55 * shoulder_d) & ((xa * sgn) <= d_tip) & (w > 0)
        if present[side] and sel.sum() > 24:
            d = xa[sel] * sgn
            prof = SliceProfile(d, c[sel][:, [1, 2]], w[sel], bins=64,
                                lo=0.0, hi=max(d_tip, 1e-6))
            wrist_d, ok_w = _argmin_in(prof, prof.thickness, 0.55 * d_tip,
                                       0.93 * d_tip, fallback_wrist)
            if not ok_w:
                wrist_d = fallback_wrist
            elbow_fb = shoulder_d + RATIO_ELBOW * (wrist_d - shoulder_d)
            elbow_d, ok_e = _argmin_in(prof, prof.thickness,
                                       shoulder_d + 0.18 * (wrist_d - shoulder_d),
                                       wrist_d - 0.10 * (wrist_d - shoulder_d),
                                       elbow_fb)
            if not ok_e:
                elbow_d = elbow_fb
            measured["wrist.%s" % side] = ok_w
            measured["elbow.%s" % side] = ok_e

            def at(dd, prof=prof, sgn=sgn):
                cen, _ = prof.centroid_at(dd)
                return np.array([x0 + sgn * dd, cen[0], cen[1]])

            joints["wrist.%s" % side] = at(wrist_d)
            joints["elbow.%s" % side] = at(elbow_d)
            joints["shoulder.%s" % side] = at(shoulder_d)
            measured["shoulder.%s" % side] = True
            tip = band & ((xa * sgn) > 0.94 * d_tip) & (w > 0)
            if tip.sum() > 3:
                he = _wcentroid(c[tip], w[tip])
                he[1] = 0.5 * (he[1] + joints["wrist.%s" % side][1])
                joints["hand_end.%s" % side] = he
            else:
                joints["hand_end.%s" % side] = at(
                    min(d_tip, wrist_d + ARM_HAND_FRACTION * h))
            measured["hand_end.%s" % side] = True
        else:
            if not present[side]:
                warn("arm %s: not separated from the torso; ratio layout" % side)
            zc = joints["chest"][2]
            # no arm to measure: put the shoulder where an adult's shoulder
            # joint sits, i.e. a fixed fraction of height off the midline
            shoulder_d = RATIO_SHOULDER_X * h
            joints["shoulder.%s" % side] = np.array([x0 + sgn * shoulder_d, arm_y, zc])
            joints["elbow.%s" % side] = np.array(
                [x0 + sgn * (shoulder_d + 0.186 * h), arm_y, zc])
            joints["wrist.%s" % side] = np.array(
                [x0 + sgn * (shoulder_d + arm_len_h * h), arm_y, zc])
            joints["hand_end.%s" % side] = np.array(
                [x0 + sgn * (shoulder_d + arm_len_h * h + ARM_HAND_FRACTION * h),
                 arm_y, zc])
            for k in ("shoulder", "elbow", "wrist", "hand_end"):
                measured["%s.%s" % (k, side)] = False
        joints["clavicle.%s" % side] = np.array([
            x0 + sgn * max(torso_half * 0.42, 0.03 * h),
            joints["chest"][1] + 0.02 * h, joints["chest"][2]])
        measured["clavicle.%s" % side] = True

    # ---- 5. finish the legs ---------------------------------------------
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        info = leg.get(side)
        if info is None:
            lx = RATIO_LEG_X * h
            joints["hip.%s" % side] = np.array([x0 + sgn * lx, hip_y, 0.0])
            joints["knee.%s" % side] = np.array([x0 + sgn * lx, RATIO_KNEE * h, 0.0])
            joints["ankle.%s" % side] = np.array([x0 + sgn * lx, RATIO_ANKLE * h, 0.0])
            for k in ("hip", "knee", "ankle"):
                measured["%s.%s" % (k, side)] = False
        else:
            prof = info["prof"]

            def leg_at(yy, prof=prof):
                cen, _ = prof.centroid_at(yy)
                return np.array([cen[0], yy, cen[1]])

            joints["knee.%s" % side] = leg_at(info["knee_y"])
            # The ankle's own cross-section includes the whole foot, whose mass
            # sits in front of the leg, so its centroid lands several
            # centimetres forward of the true ankle.  On the reference asset
            # that was +2.3 cm vs -4.8 cm for the shin just above — enough to
            # slant the hip->ankle chord forward and make the knee look like it
            # bows backwards.  Take the lateral/depth position from the shin
            # axis above the foot and keep only the measured height.
            band_lo = min(max(info["ankle_y"] * 1.6, 0.085 * h),
                          info["knee_y"] * 0.75)
            band_hi = min(max(band_lo + 0.10 * h, 0.20 * h),
                          info["knee_y"] * 0.95)
            shin_c = prof.centroid_in_band(band_lo, band_hi)
            if shin_c is None:
                shin_c, _ = prof.centroid_at(band_lo)
            shin_c = np.array([shin_c[0], 0.0, shin_c[1]])
            joints["ankle.%s" % side] = np.array(
                [shin_c[0], info["ankle_y"], shin_c[2]])
            thigh_c = leg_at(max(crotch_y - 0.06 * h, info["ankle_y"] + 0.01 * h))
            joints["hip.%s" % side] = np.array([thigh_c[0], hip_y, thigh_c[2]])
            measured["hip.%s" % side] = True

        ankle = joints["ankle.%s" % side]
        foot = ((c[:, 1] <= max(ankle[1] * 0.75, 0.012 * h))
                & ((c[:, 0] - x0) * sgn > 0.0) & (w > 0))
        if foot.sum() > 8:
            zs = c[foot, 2]
            z_lo, z_hi = float(np.percentile(zs, 3)), float(np.percentile(zs, 97))
            ball_y = max(ankle[1] * 0.30, 0.010 * h)
            joints["ball.%s" % side] = np.array(
                [ankle[0], ball_y, z_lo + 0.70 * (z_hi - z_lo)])
            joints["toe_end.%s" % side] = np.array([ankle[0], ball_y * 0.85, z_hi])
            measured["ball.%s" % side] = True
            measured["toe_end.%s" % side] = True
        else:
            zf = ankle[2]
            joints["ball.%s" % side] = np.array([ankle[0], 0.012 * h, zf + 0.06 * h])
            joints["toe_end.%s" % side] = np.array([ankle[0], 0.010 * h, zf + 0.11 * h])
            for k in ("ball", "toe_end"):
                measured["%s.%s" % (k, side)] = False

    # ---- 6. symmetry repair ---------------------------------------------
    # A rig whose left and right limbs disagree is worse to animate than one
    # whose joints are 2 cm off, so when exactly one side of a pair could be
    # measured its height and lateral offset are mirrored onto the other side.
    for base in ("knee", "ankle", "elbow", "wrist"):
        for a, b in (("L", "R"), ("R", "L")):
            if measured.get("%s.%s" % (base, a)) and not measured.get("%s.%s" % (base, b)):
                src, dst = joints["%s.%s" % (base, a)], joints["%s.%s" % (base, b)]
                joints["%s.%s" % (base, b)] = np.array(
                    [2.0 * x0 - src[0], src[1], src[2]])
                measured["%s.%s" % (base, b)] = True
                warnings.append("%s.%s: mirrored from measured %s.%s"
                                % (base, b, base, a))

    # ---- 7. hinge directions are a fact about the body -----------------
    # Run last so symmetry repair cannot reintroduce a wrong-way joint.
    fwd_canonical = np.array([0.0, 0.0, 1.0])      # canonical +Z is forward
    hinge_fixed = enforce_hinge_direction(joints, fwd_canonical)
    for name, dist, limited in hinge_fixed:
        warnings.append("%s: hinge joint moved %.1f mm so it bends the "
                        "right way in the right plane" % (name, dist * 1000.0))
        if limited:
            warnings.append("%s: the joint sits too far off the limb axis to put "
                            "on its bend plane; it was moved part of the way "
                            "only — check that this landmark was measured" % name)

    meta = {
        "height": h, "x_midline": x0, "crotch_y": crotch_y, "arm_y": arm_y,
        "torso_half_width": torso_half, "neck_y": neck_y, "hip_y": hip_y,
        "orientation_score": round(float(o.score), 4) if isinstance(o, Orientation) else None,
        "orientation_confidence": (round(float(o.diagnostics.get("confidence", 0)), 4)
                                   if isinstance(o, Orientation) else None),
        "floor_y": y0, "outlier_points_dropped": n_dropped,
        "tail_clipped": tail_clipped,
        "vertices_input": n0, "vertices_used": len(v),
        "hinge_corrections": hinge_fixed,
    }
    lm = Landmarks(joints=joints, height=h, orientation=R,
                   measured=measured, meta=meta, warnings=warnings)
    if verbose:
        print("landmarks:")
        print(lm.summary())
        for wmsg in warnings:
            print("  !", wmsg)
    return lm
