"""Small, task-independent measurements supplementing the step-zero patches.

The plane is a horizontal reference, never an assertion of physical support.
Pixel indices are [row, col], rectangles half-open, all lengths in metres.
No point here establishes identity, occupancy behind it or reachability.
"""
import numpy as np
import cv2
from .clip import visible

_CAMERAS = ("head", "left_wrist", "right_wrist")
_LIMIT = 12


def _view(frame):
    w, rgb, k, e = frame
    w, k, e = (np.asarray(a, dtype=float) for a in (w, k, e))
    if (w.ndim != 3 or w.shape[2] != 3 or rgb.shape != w.shape
            or k.shape != (3, 3) or e.shape != (3, 4)
            or not np.isfinite(k).all() or not np.isfinite(e).all()
            or min(k[0, 0], k[1, 1]) <= 0):
        raise ValueError("invalid camera frame")
    rows, cols = np.indices(w.shape[:2])
    h, width = rows.shape
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        valid = np.isfinite(w).all(-1) & np.any(w != 0, axis=-1)
        image = (w @ e[:, :3].T + e[:, 3]) @ k.T
        depth = image[..., 2]
        # A positive finite depth alone need not belong to this pixel.
        valid &= (np.isfinite(image).all(-1) & visible(depth,0)
                  & (np.abs(image[..., 0]/depth-cols) <= 1.5)
                  & (np.abs(image[..., 1]/depth-rows) <= 1.5))
    focal = float(min(k[0, 0], k[1, 1]))
    scale = np.where(valid, depth/focal, 0.)
    valid &= np.isfinite(scale) & (scale > 0)
    # The border is the outer eighth along either image axis.
    border = ((np.minimum(rows, h-1-rows) < (h+7)//8)
              | (np.minimum(cols, width-1-cols) < (width+7)//8))
    return dict(w=w, k=k, e=e, valid=valid, scale=scale, border=border, depth=depth)


def _plane(head):
    valid = head["valid"]
    z = head["w"][..., 2]
    total = int(valid.sum())
    result = dict(camera="head", z_m=None, confidence="unknown", inliers=0, valid=total,
                  fraction=None, band_m=None, rival_fraction=None)
    if total < 9:
        return result
    unit = float(np.median(head["scale"][valid]))
    if not np.isfinite(unit) or unit <= 0:
        return result
    # Use the same full-width sliding window on raw z for both modes.
    # The support count of a noisy patch must not depend on bin edges.
    band = 3*unit
    values = np.sort(z[valid])
    stop = np.searchsorted(values, values+band, side="right")
    starts = np.arange(total)
    sizes = stop-starts
    count = int(sizes.max())
    best = np.flatnonzero(sizes == count)
    # Prefer the tighter interval at equal support. A separate competing
    # mode of equal size will still force abstention below.
    i = int(best[np.argmin(values[stop[best]-1]-values[best])])
    j = int(stop[i])
    # Both secondary candidates use the same bandwidth. The lower one
    # may slide down to end *before* i; neither can reuse any primary ray.
    lower = (np.minimum(stop[:i], i)-starts[:i]).max(initial=0)
    upper = sizes[j:].max(initial=0)
    rival = int(max(lower, upper))
    # A skewed peak's raw median may be too close to an endpoint to
    # cover the interval. Keep all counted measurements inside this band.
    center = float(np.clip(np.median(values[i:j]), values[j-1]-band/2, values[i]+band/2))
    inliers = valid & (z >= values[i]) & (z <= values[j-1])
    result.update(inliers=count, fraction=round(count/total, 5), band_m=3*unit,
                  rival_fraction=round(rival/total, 5))
    xy = head["w"][inliers, :2]
    if (count < max(9, total/4) or rival >= .8*count
            or np.linalg.eigvalsh(np.cov(xy.T)).min() < unit**2):
        return result
    result.update(z_m=center, confidence="dominant" if count >= total/2 else "tentative")
    return result


def _stats(view, mask):
    n = int(mask.sum())
    if not n:
        return dict(n=0, z_range_m=None)
    z = view["w"][..., 2][mask]
    return dict(n=n, z_range_m=[float(z.min()), float(z.max())])


def _neighbours(view, mask):
    """Count local support without imposing an object-area threshold."""
    d = view["depth"]
    margin = 3*view["scale"]
    h, w = d.shape
    padded = np.pad(np.where(mask, d, np.inf), 1, constant_values=np.inf)
    votes = np.zeros(mask.shape, np.uint8)
    with np.errstate(invalid="ignore"):
        for i in range(3):
            for j in range(3):
                votes += mask & (np.abs(padded[i:i+h, j:j+w]-d) <= margin)
    return votes


def _sites(view, zone, mask, votes):
    """Select tied pixels of one locally coherent patch as a group.

    A distant member is retained separately from the most locally supported
    member. No area sort, hull, signed-axis preference or extrapolation.
    """
    valid = mask & (votes >= 3)
    if not valid.any():
        return []
    rows, cols = np.nonzero(valid)
    n = votes[rows, cols]
    unit = float(np.median(view["scale"][valid]))
    depth = np.rint(view["depth"][rows, cols]/(3*unit))
    result = []
    for far in (zone == "border", zone != "border"):
        # Resolve distance ties by local coherence, and coherence ties by
        # proximity to the median of the measured pixels in that stratum.
        keep = depth == depth.max() if far else np.ones_like(n, dtype=bool)
        keep &= n == n[keep].max()
        dist = (rows-np.median(rows[keep]))**2 + (cols-np.median(cols[keep]))**2
        keep &= dist == dist[keep].min()
        # Prefer interior samples in an even-sized patch. The absolute
        # offsets keep ties at reflected locations exactly symmetric.
        for axis, size in zip((rows, cols), mask.shape):
            center_dist = np.abs(2*axis + 1 - size)
            keep &= center_dist == center_dist[keep].min()
        # Exact ties can straddle the axis. Never break them by scan order.
        if int(keep.sum()) > _LIMIT:
            continue
        group = list(zip(rows[keep].tolist(), cols[keep].tolist()))
        fresh = [rc for rc in group if all(rc not in old for old in result)]
        if fresh:
            result.append(fresh)
    return result


def _ray(point, view, scale):
    q = view["e"] @ np.r_[point, 1.]
    if not visible(q[2],3*max(scale,q[2]/min(view["k"][0,0],view["k"][1,1]))):
        return "outside"
    col, row = (view["k"] @ q)[:2]/q[2]
    h, w = view["valid"].shape
    if not (-.5 < row < h-.5 and -.5 < col < w-.5):
        return "outside"
    # Symmetric window about the projected point, including half pixels.
    a = slice(max(0, int(np.ceil(row-1.5))), min(h, int(np.floor(row+1.5))+1))
    b = slice(max(0, int(np.ceil(col-1.5))), min(w, int(np.floor(col+1.5))+1))
    ok = view["valid"][a, b]
    if int(ok.sum()) * 2 <= ok.size:
        return "unknown"
    diff = view["depth"][a, b][ok] - q[2]
    tolerance = 3*max(scale, float(np.median(view["scale"][a, b][ok])))
    for tag, mask in (("depth_match", np.abs(diff) <= tolerance),
                      ("occluded", diff < -tolerance), ("free", diff > tolerance)):
        if mask.sum()*2 > diff.size:
            return tag
    return "unknown"


def _region(camera, side, zone, rc, views, mask, votes):
    v = views[camera]
    r, c = rc
    point = v["w"][r, c]
    scale = float(v["scale"][r, c])
    # Bounds belong to the contiguous measured depth layer, not to a
    # hypothesized object. Never bridge an invalid pixel or a second layer.
    layer = mask & (np.abs(v["depth"]-v["depth"][r, c]) <= 3*scale)
    canvas = layer.astype(np.uint8)
    count, _, _, (x, y, width, height) = cv2.floodFill(canvas, None, (c, r), 2, flags=4)
    pts = v["w"][canvas == 2]
    rays = {k: ("measured" if k == camera else _ray(point, other, scale))
            for k, other in views.items()}
    return dict(camera=camera, side=side, zone=zone, rc=[r, c], xyz=point.tolist(),
                bbox_rc=[y, x, y+height, x+width], n=count,
                xyz_min=pts.min(0).tolist(), xyz_max=pts.max(0).tolist(),
                local_pixels=int(votes[r, c]), scale_m=3*scale, views=rays,
                conflict="free" in rays.values())


def describe(frames):
    """Return finite JSON-compatible evidence including unrepresented bands.

    Each view counts every valid projection. A representative requires three
    nearby same-band pixels at compatible depth. A small sample budget is
    shared across strata. Omitted areas remain unknown; no completion claim.
    """
    if set(frames) != set(_CAMERAS):
        raise ValueError("three public camera frames required")
    views = {k: _view(frames[k]) for k in _CAMERAS}
    plane = _plane(views["head"])
    report = dict(coverage="unknown", plane=plane, views={}, regions=[])
    requests = []
    for camera, view in views.items():
        valid = view["valid"]
        stats = _stats(view, valid)
        stats["valid"] = stats.pop("n")
        stats.update(total=int(valid.size), bands={}, border=_stats(view, valid & view["border"]))
        report["views"][camera] = stats
        if plane["z_m"] is None or not valid.any():
            continue
        delta = view["w"][..., 2] - plane["z_m"]
        band = np.maximum(plane["band_m"], 3*view["scale"])
        for side, cond in (("above", delta > band), ("below", delta < -band)):
            mask = valid & cond
            votes = _neighbours(view, mask)
            for zone, subset in (("border", view["border"]), ("interior", ~view["border"])):
                area = mask & subset
                entry = _stats(view, area)
                entry["represented"] = 0
                stats["bands"][side+"_"+zone] = entry
                for rank, group in enumerate(_sites(view, zone, area, votes)):
                    # Keep the two wrist cameras exchangeable. Spatial ties
                    # share the budget rather than selecting a preferred side.
                    priority = (camera != "head", rank, zone != "border")
                    requests.append((priority, camera, side, zone, group, entry, mask, votes))
    regions = report["regions"]
    for priority in sorted({req[0] for req in requests}):
        layer = [req for req in requests if req[0] == priority]
        # Do not spend a second slot on the same measured location in
        # an overlapping view. Its ray is already recorded above.
        layer = [(pr, cam, side, zone, [
                    rc for rc in group if not any(a["camera"] != cam and
                        np.linalg.norm(views[cam]["w"][rc] - a["xyz"]) <= a["scale_m"]
                        for a in regions)], ent, mask, votes)
                 for pr, cam, side, zone, group, ent, mask, votes in layer]
        if len(regions)+sum(len(req[4]) for req in layer) > _LIMIT:
            continue
        for _, camera, side, zone, group, entry, mask, votes in layer:
            for rc in group:
                regions.append(_region(camera, side, zone, rc, views, mask, votes))
                entry["represented"] += 1
    return report
