"""Track a *visible surface* against fixed and hand-relative hypotheses.

Input views are {camera: (world_xyz, rgb, K, extrinsic_cv[:3])} from that
step, not a goal, estimated grasp pose or simulator mask. An initial view
with both hands away is required. Movement can be supported by independent
views or repeated measurements at different TCP poses. We never infer the
whole object's extent, semantic identity, force closure or safety.

Tracks are internal (some entries reference camera arrays). Log describe(t).
Only t['held'] at the current step can enter motion4.check_path.
"""
from copy import deepcopy
from .clip import visible
import numpy as np
from scipy.ndimage import label
from scipy.spatial.transform import Rotation

_ARMS = ("left", "right")
_ERRORS = (ValueError, TypeError, KeyError, IndexError, AttributeError, FloatingPointError)
_FIELDS = ("name", "arm", "step", "status", "reason", "point", "held", "evidence")


def describe(track):
    return deepcopy({k: track[k] for k in _FIELDS})


def _xyz(x):
    x = np.asarray(x, float)
    if x.shape != (3,) or not np.isfinite(x).all():
        raise ValueError("finite point required")
    return x


def _hand(state, arm):
    h = state.arm(arm)
    p = _xyz(h.tcp_pos)
    g = float(h.gripper)
    if not 0 <= g <= 1:
        raise ValueError("invalid grip")
    rot = Rotation.from_quat(np.roll(h.tcp_quat, -1)).as_matrix()
    if rot.shape != (3, 3):
        raise ValueError("invalid rotation")
    return p, rot, g


def _frame(f):
    w, rgb, k, e = map(np.asarray, f)
    if (w.ndim != 3 or w.shape[-1] != 3 or rgb.shape != w.shape
            or k.shape != (3, 3) or e.shape != (3, 4)
            or min(k[0, 0], k[1, 1]) <= 0 or not np.isfinite(k).all()
            or not np.isfinite(e).all()):
        raise ValueError("bad frame")
    return w, rgb, k, e


def _project(x, f):
    k, e = f[2:]
    q = x @ e[:, :3].T + e[:, 3]
    z = q[..., 2]
    uv = (q @ k.T)[..., :2] / np.maximum(z[..., None], 1e-8)
    return uv, z, z / min(k[0, 0], k[1, 1])


def _similar(c, ref):
    """Bound brightness variation. Color similarity is not identity."""
    gain = np.sum(c*ref, axis=-1) / np.maximum(1., np.sum(ref*ref, axis=-1))
    return np.linalg.norm(c - np.clip(gain, .6, 1.5)[..., None]*ref, axis=-1) <= 24.


def _crop(x, frame, radius):
    """Coherent, depth-limited, connected surface around a named measurement."""
    w, rgb, k, e = frame
    uv, z, scale = _project(x, frame)
    if not .00005 < scale < .025:
        return None
    c, r = np.rint(uv).astype(int)
    n = min(60, max(3, int(np.ceil(radius / scale))))
    if not (0 <= r < w.shape[0] and 0 <= c < w.shape[1]):
        return None
    y0, x0 = max(0, r-n), max(0, c-n)
    cut = np.s_[y0:r+n+1, x0:c+n+1]
    pts, colors = w[cut].astype(float), rgb[cut].astype(float)
    v, u = np.indices(pts.shape[:2])
    px, depth, _ = _project(pts, frame)
    valid = (np.isfinite(pts).all(-1) & np.any(pts != 0, axis=-1) & visible(depth,0)
             & (np.abs(px[..., 0]-u-x0) <= 1.5) & (np.abs(px[..., 1]-v-y0) <= 1.5))
    dist = np.where(valid, np.linalg.norm(pts-x, axis=-1), np.inf)
    ij = np.unravel_index(dist.argmin(), dist.shape)
    if dist[ij] > 2.5*scale:
        return None
    mask = ((dist <= radius) & (np.abs(depth-z) <= max(4*scale, radius/3))
            & _similar(colors, colors[ij]))
    lab, _ = label(mask)
    if not mask[ij] or (lab == lab[ij]).sum() < 9:
        return None
    use = lab == lab[ij]
    pts, colors, dist = pts[use], colors[use], dist[use]
    # Spread witnesses across the patch. One pixel cannot validate a shape.
    chosen = [int(dist.argmin())]
    d = np.full(len(pts), np.inf)
    while len(chosen) < 17:
        d = np.minimum(d, np.linalg.norm(pts - pts[chosen[-1]], axis=-1))
        if d.max() < 1.8*scale:
            break
        chosen.append(int(d.argmax()))
    if len(chosen) < 4:
        return None
    return float(scale), pts[chosen], colors[chosen]


def _rays(x, color, scale, views, *, measure=False):
    """Per-point consensus. Outside, missing, and foreground occlusion abstain."""
    n = len(x)
    seen, empty, conflict = np.zeros((3, n), bool)
    sources = {}
    measured = np.zeros_like(x)
    best = np.full(n, np.inf)
    for cam, f in views.items():
        w, rgb, k, e = f
        uv, z, unit = _project(x, f)
        h, width = w.shape[:2]
        i = np.rint(uv).astype(int)
        u = i[:, 0, None] + np.tile([-1, 0, 1], 3)
        v = i[:, 1, None] + np.repeat([-1, 0, 1], 3)
        ok = (u >= 0) & (u < width) & (v >= 0) & (v < h) & (z[:, None] > 0)
        ix = np.clip(v, 0, h-1), np.clip(u, 0, width-1)
        xyz = w[ix].astype(float)
        px, depth, _ = _project(xyz, f)
        ok &= (np.isfinite(xyz).all(-1) & np.any(xyz != 0, axis=-1) & visible(depth,0)
               & (np.abs(px[..., 0]-u) <= 1.5) & (np.abs(px[..., 1]-v) <= 1.5))
        delta = depth-z[:, None]
        tol = np.maximum(scale, unit)[:, None] * 3
        ok &= visible(z[:,None],tol)
        agree = ok & (np.abs(delta) <= tol)
        match = agree & _similar(rgb[ix].astype(float), color[:, None])
        # A minority of mixed pixels cannot turn an existing surface into air.
        hit = (match.sum(1) >= 3) & (ok.sum(1) >= 5)
        free = ((ok & (delta > tol)).sum(1) >= 5) & ~agree.any(1)
        if measure:
            dist = np.where(match, np.linalg.norm(xyz-x[:, None], axis=-1), np.inf)
            ix = dist.argmin(1)
            use = hit & (dist.min(1) < best)
            measured[use] = xyz[use, ix[use]]
            best[use] = dist.min(1)[use]
        sources[cam] = hit
        seen |= hit
        empty |= free
        conflict |= (agree.sum(1) >= 5) & ~hit
    disagree = seen & (empty | conflict)
    conflict |= disagree
    result = seen & ~conflict, empty & ~conflict, conflict, sources
    return result + (measured, disagree) if measure else result


def _span(x, unit):
    if len(x) < 3:
        return False
    return np.linalg.svd(x-x.mean(0), compute_uv=False)[1] > 1.5*unit


def _emit(t, status, reason, point=None, held=None, **evidence):
    return dict(t, status=status, reason=reason, point=None if point is None else point.tolist(),
                held=held, evidence=evidence)


def _lost(t, why):
    return _emit({k: t[k] for k in ("name", "arm", "step")}, "unknown", why)


def compatible(track, point, state, arm):
    """Caller must also check label, parent and successful current binding."""
    try:
        return bool(track["step"] == state.step and track["arm"] == arm
                    and not (state.terminated or state.truncated)
                    and track["point"] is not None
                    and np.linalg.norm(_xyz(track["point"])-_xyz(point)) <= 3*track["_unit"])
    except _ERRORS:
        return False


def make(name, point, state, arm, views):
    base = dict(name=name, arm=arm, step=int(state.step))
    if not isinstance(name, str) or not name.strip() or arm not in _ARMS:
        raise ValueError("name and arm required")
    try:
        if state.terminated or state.truncated:
            return _lost(base, "ended")
        x = _xyz(point)
        hands = {k: _hand(state, k) for k in _ARMS}
        if hands[arm][2] < .5 or any(np.linalg.norm(h[0]-x) < .08 for h in hands.values()):
            return _lost(base, "no_independent_origin")
        frames = {k:_frame(v) for k,v in views.items()}
        crops = [c for f in frames.values() if (c := _crop(x, f, .045)) is not None]
        if not crops:
            return _lost(base, "missing_origin")
        unit, xs, colors = min(crops, key=lambda c:c[0])
        seen, _, conflict, _ = _rays(xs, colors, unit, frames)
        if conflict[0] or not seen[0] or not _span(xs[seen], unit):
            return _lost(base, "ambiguous_origin")
        t = dict(base, _unit=unit, _xs=xs[seen], _rgb=colors[seen], _initial=frames,
                 _hand=hands[arm], _closed=None, _witness=None)
        return _emit(t, "fixed", "observed_before_contact", xs[0], samples=int(seen.sum()))
    except _ERRORS:
        return _lost(base, "invalid_origin")


def _advance(track, prev, state, arm, views):
    t = dict(track, step=int(state.step))
    if state.terminated or state.truncated:
        return _lost(t, "ended")
    if (arm != t["arm"] or track["step"] != prev.step or state.step != prev.step+1
            or "_xs" not in t or prev.terminated or prev.truncated):
        return _lost(t, "stale")
    before = _hand(prev, arm)
    if any(not np.allclose(a, b, atol=1e-7, rtol=0) for a,b in zip(before, t["_hand"])):
        return _lost(t, "state_discontinuity")
    hand = t["_hand"] = _hand(state, arm)
    tcp, R, grip = hand
    other = _hand(state, _ARMS[1-_ARMS.index(arm)])[0]
    if t["_closed"] is not None and (grip >= .5 or grip > before[2]+1e-4):
        return _lost(t, "released")
    frames = {k:_frame(v) for k,v in views.items()}
    xs, c, u = t["_xs"], t["_rgb"], t["_unit"]
    seen, vacant, bad, _, current, disagreement = _rays(xs, c, u, frames, measure=True)
    if t["_closed"] is None:
        if np.linalg.norm(xs[0]-other) < .08:
            return _lost(t, "other_hand")
        if (vacant.sum() > len(xs)/2 or bad.sum() > len(xs)/2) and np.linalg.norm(xs[0]-tcp) > .08:
            return _lost(t, "source_changed_before_approach")
        fixed = current[0] if seen[0] and seen.sum() >= 3 else None
        if grip >= .5:
            return _emit(t, "fixed" if fixed is not None else "unknown",
                         "observed" if fixed is not None else "occluded", fixed)
        if (before[2] < .5 or np.linalg.norm(xs[0]-tcp) > .08
                or np.linalg.norm(xs[0]-before[0]) > .08):
            return _lost(t, "no_near_closure")
        t["_closed"] = (tcp, R, frames)
        return _emit(t, "hypothesis", "near_closure_only", fixed)
    origin, ori, closed = t["_closed"]
    local = (xs-origin) @ ori
    moved = local @ R.T + tcp
    if np.linalg.norm(moved[0]-other) < .08 or np.linalg.norm(xs[0]-other) < .08:
        return _lost(t, "other_hand")
    if np.linalg.norm(xs[0]-moved[0]) < 6*u:
        return _emit(t, "hypothesis", "insufficient_motion")
    hit, empty, conflict, sources, actual, clash = _rays(moved, c, u, frames, measure=True)
    if seen.sum() > len(xs)/2 and empty.sum() > len(xs)/2:
        return _lost(t, "stationary_evidence")
    initial_free = _rays(moved, c, u, t["_initial"])[1]
    at_close_hit, at_close_free, at_close_conflict, _ = _rays(moved, c, u, closed)
    usable = vacant & hit & initial_free & ~(at_close_hit | at_close_conflict)
    # Exclude support wholly attributable to the wrist or a finger along x.
    external = ((local[:, 0] > .030) | (np.abs(local[:, 2]) > .016)
                | (np.abs(local[:, 1]) > .026))
    evidence = dict(n=len(xs), vacant=int(vacant.sum()), matched=int(hit.sum()),
                    conflict=int(conflict.sum()), initial_free=int(initial_free.sum()),
                    closure_free=int(at_close_free.sum()), joint=int(usable.sum()),
                    external=int((usable & external).sum()))
    if (disagreement[0] or clash[0] or seen.sum() > len(xs)/3
            or conflict.sum() > len(xs)/2 or at_close_hit[0] or at_close_conflict[0]):
        return _emit(t, "unknown", "contradictory_views", **evidence)
    if (usable.sum() < max(4, len(xs)/3) or not _span(local[usable], u)
            or (usable & external).sum() < 2):
        return _emit(t, "unknown", "insufficient_witnesses", **evidence)
    centers = [-frames[k][3][:, :3].T @ frames[k][3][:, 3]
               for k, support in sources.items() if (support & usable).sum() >= 3]
    stereo = any(np.linalg.norm(a-b) > 4*u for a in centers for b in centers)
    witness = track["_witness"]
    repeated = (witness is not None and np.linalg.norm(witness[0]-moved[0]) > 6*u
                and (witness[1] & usable).sum() >= 3)
    # One pose requires two independent cameras and confirmed prior emptiness.
    # Camera obstruction at closure abstains: two distinct poses with a clear
    # pre-approach reference may corroborate the same transported patch.
    stereo = stereo and (usable & at_close_free).sum() >= 3
    if not stereo and not repeated:
        if witness is None:
            t["_witness"] = (moved[0], usable)
        return _emit(t, "hypothesis", "one_pose_only", actual[0] if usable[0] else None, **evidence)
    # Report only the confirmed subset of the original observed surface in TCP
    # coordinates, padded by one sampling unit. No completed 3D object model.
    measured = (actual[usable]-tcp) @ R
    if not _span(measured, u):
        return _emit(t, "unknown", "degenerate_patch", **evidence)
    lo, hi = measured.min(0), measured.max(0)
    held = dict(name=t["name"], size=(hi-lo+2*u).tolist(), offset=((lo+hi)/2).tolist(),
                measured=True, identity_verified=False, evidence="observed surface co-motion",
                partial=True, scale_m=u)
    return _emit(t, "carried", "stereo" if stereo else "repeated_displacement",
                 actual[0] if usable[0] else None, held, **evidence)


def advance(track, prev, state, arm, views):
    """Called once per consecutive public observation, even while approaching."""
    try:
        return _advance(track, prev, state, arm, views)
    except _ERRORS:
        return _lost(dict(track, step=int(state.step)), "invalid_observation")
