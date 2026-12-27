"""Triangulate a local measured RGB-D surface. No filling or extrapolation.

build((world_xyz, rgb, K, extrinsic_cv[:3]), [row, col]) returns a partial
surface, *not* an object segment, thickness, or evidence of manipulability.
Units are metres. Faces are zero-indexed and face the input camera.
"""
from collections import deque
from binding7.clip import visible
import numpy as np


def _continuous(z, valid, unit, axis):
    """A steep edge needs another consistent sample along the same direction."""
    z, ok = (np.swapaxes(a, axis, -1) for a in (z, valid))
    good = ok[..., 1:] & ok[..., :-1]
    dz = np.diff(z, axis=-1)
    agrees = (good[..., 1:] & good[..., :-1]
              & (np.abs(np.diff(dz, axis=-1)) <= .5*unit))
    smooth = np.abs(dz) <= .8*unit
    smooth[..., :-1] |= agrees
    smooth[..., 1:] |= agrees
    return np.swapaxes(good & smooth & (np.abs(dz) <= 4*unit), axis, -1)


def _component(mask, r, c):
    """One connected set of cells sharing edges, not just a corner."""
    best = []
    for seed in ((r-1, c-1), (r-1, c), (r, c-1), (r, c)):
        if not mask[seed]:
            continue
        component = []
        queue = deque([seed])
        mask[seed] = False
        while queue:
            i, j = queue.popleft()
            component.append((i, j))
            for a, b in ((i-1,j), (i+1,j), (i,j-1), (i,j+1)):
                if 0 <= a < mask.shape[0] and 0 <= b < mask.shape[1] and mask[a,b]:
                    mask[a,b] = False
                    queue.append((a,b))
        if len(component) > len(best):
            best = component
    return sorted(best)


def _triangles(w, z, valid, unit, center, stride, eye):
    # Twenty cells per dimension, anchored at a measured grid vertex.
    start = center-10*stride
    nodes = start+np.arange(21)*stride
    cells = nodes[:-1]
    win = np.lib.stride_tricks.sliding_window_view
    def blocks(a, shape):
        return win(a, shape)[cells[:, None], cells]
    n = stride+1
    good = blocks(valid, (n,n)).all((-2,-1))
    good &= blocks(_continuous(z, valid, unit, 0), (stride,n)).all((-2,-1))
    good &= blocks(_continuous(z, valid, unit, 1), (n,stride)).all((-2,-1))
    if stride > 1:
        # A coarse triangle may pass only if every *original* pixel lies
        # near its face. Inverse depth is affine on a pinhole-viewed plane.
        iz = 1./blocks(z, (n,n))
        a, b = iz[..., 0, 0, None, None], iz[..., 0, -1, None, None]
        d, e = iz[..., -1, 0, None, None], iz[..., -1, -1, None, None]
        v, u = np.indices((n,n), dtype=float)/stride
        pred = a + (b-a)*u + (d-a)*v + (e-b-d+a)*np.minimum(u,v)
        residual = np.abs(iz-pred)/(iz*pred)
        good &= (residual <= .6*unit).all((-2,-1))

    cells = _component(good, 10, 10)
    if not cells:
        return None
    corners = np.array(cells)[:,None,:] + [[0,0],[0,1],[1,1],[1,0]]
    ij, index = np.unique(corners.reshape(-1,2), axis=0, return_inverse=True)
    vertices = w[nodes[ij[:,0]], nodes[ij[:,1]]]
    faces = index.reshape(-1,4)[:, [0,1,2,0,2,3]].reshape(-1,3)
    a,b,c = vertices[faces].transpose(1,0,2)
    normal = np.cross(b-a, c-a)
    facing = np.sum(normal*(eye-a), axis=1)
    if np.any(np.abs(facing) < 1e-16) or not np.isfinite(facing).all():
        return None
    faces[facing < 0] = faces[facing < 0, ::-1]
    return vertices.tolist(), faces.tolist()


def build(frame, rc):
    """Fit the connected patch at a measured pixel; return None if unsupported.

    'scale' is the anchor's larger pinhole pixel footprint, not a confidence
    interval. RGB and XYZ are the anchor observation, never inferred labels.
    """
    xyz, rgb, k, e = map(np.asarray, frame)
    if (xyz.ndim != 3 or xyz.shape[-1] != 3 or xyz.shape != rgb.shape
            or k.shape != (3,3) or e.shape != (3,4)
            or not np.isfinite(k).all() or not np.isfinite(e).all()
            or min(k[0,0], k[1,1]) <= 0):
        return None
    rc = np.asarray(rc, dtype=float)
    if rc.shape != (2,) or not np.isfinite(rc).all() or not np.array_equal(rc, np.rint(rc)):
        return None
    r, c = map(int, rc)
    h, width = xyz.shape[:2]
    if not (0 <= r < h and 0 <= c < width):
        return None
    point = np.asarray(xyz[r,c], dtype=float)
    if (not np.isfinite(point).all() or not np.any(point)
            or not np.isfinite(rgb[r,c]).all()):
        return None
    depth = float(e[2,:3] @ point + e[2,3])
    unit = depth / float(min(k[0,0], k[1,1]))
    if not np.isfinite(unit) or unit <= 0 or not visible(depth,0):
        return None
    # Nominal half-width 45 mm, capped at 60 input pixels per direction.
    stride = min(6, max(1, round(.045/(10*unit))))
    center = 10*stride+1
    vv, uu = np.indices((2*center+1,)*2)
    vv += r-center
    uu += c-center
    inside = (vv >= 0) & (uu >= 0) & (vv < h) & (uu < width)
    local = xyz[np.clip(vv,0,h-1), np.clip(uu,0,width-1)].astype(float)
    valid = inside & np.isfinite(local).all(-1) & np.any(local != 0, axis=-1)
    local[~valid] = point
    camera = local @ e[:,:3].T + e[:,3]
    z = camera[..., 2]
    px = camera @ k.T
    valid &= visible(z,0) & (np.abs(px[...,0]-z*uu) <= 1.5*z) & (np.abs(px[...,1]-z*vv) <= 1.5*z)
    if not valid[center,center]:
        return None
    z = np.where(valid, z, depth)
    eye = -e[:,:3].T @ e[:,3]
    for spacing in range(stride, 0, -1):
        patch = _triangles(local, z, valid, unit, center, spacing, eye)
        if patch is not None:
            vertices, faces = patch
            return dict(vertices=vertices, faces=faces, anchor=point.tolist(),
                        scale=unit, rgb=rgb[r,c].tolist())
    return None
