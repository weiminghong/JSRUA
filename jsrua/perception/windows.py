"""Current calibrated image crops. No world map, history or simulator labels."""
import re

import numpy as np


CAMERAS = ("head", "left_wrist", "right_wrist")
NAME = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]{0,39}")


def check_windows(windows, held_out=None):
    if held_out is not None and held_out not in CAMERAS:
        raise ValueError("unknown check camera")
    if type(windows) != dict or not 1 <= len(windows) <= 8:
        raise ValueError("expected named crops")
    pixels = 0
    for name, box in windows.items():
        if (not NAME.fullmatch(name) or type(box) != list or len(box) != 5 or
                box[0] == held_out or name == "check" or
                box[0] not in CAMERAS or any(type(v) != int for v in box[1:])):
            raise ValueError("invalid crop")
        _, r, c, height, width = box
        pixels += height * width
        if min(r, c) < 0 or min(height, width) <= 0 or pixels > 8192:
            raise ValueError("crop dimensions or budget")
    return windows


def vector(a, shape):
    array = np.asarray(a)
    if array.shape != shape or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError("invalid geometry")
    return array.astype(float)


def calibration(robot, camera, step):
    meta = robot.camera_meta(camera, step=step)
    k = vector(meta["intrinsic_K"], (3, 3))
    e = vector(meta["extrinsic_cv"][:3], (3, 4))
    if min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1]):
        raise ValueError("invalid intrinsics")
    return dict(K=k.tolist(), E=e.tolist())


def calibrated_depth(robot, camera, step):
    matrices = calibration(robot, camera, step)
    depth = np.asarray(robot.depth(camera, step=step))
    if depth.ndim != 2 or depth.dtype.kind not in "fiu":
        raise ValueError("invalid depth")
    return dict(camera=camera, **matrices, depth=depth, rc=[0,0])


def capture(robot, state, windows):
    cameras, crops = {}, {}
    for key, box in check_windows(windows).items():
        camera, r, c, height, width = box
        if camera not in cameras:
            view = calibrated_depth(robot, camera, state.step)
            image = np.asarray(robot.image(camera, step=state.step))
            depth = view["depth"]
            if image.shape != (*depth.shape, 3) or image.dtype != np.uint8:
                raise ValueError("unaligned sensors")
            cameras[camera] = image, depth, view["K"], view["E"]
        image, depth, k, e = cameras[camera]
        if r + height > depth.shape[0] or c + width > depth.shape[1]:
            raise ValueError("crop outside frame")
        roi = np.s_[r:r+height, c:c+width]
        z = depth[roi]
        crops[key] = dict(camera=camera, rc=[r, c], K=k, E=e, rgb=image[roi].tolist(),
                          depth=np.where(np.isfinite(z) & (z > 0), z, None).tolist())
    arms = {}
    for side in ("left", "right"):
        arm = state.arm(side)
        arms[side] = {attr: vector(getattr(arm, attr), (size,)).tolist()
                      for attr, size in (("eef_pos", 3), ("tcp_pos", 3), ("eef_quat", 4))}
        arms[side]["gripper"] = float(arm.gripper)
    return dict(step=state.step, arms=arms, crops=crops)


def _depth_test(depth, r, c, expected, focal):
    """Conservative local check, in metres. One pixel is a scale proxy, not calibration."""
    patch = np.asarray(depth[max(0, r-1):r+2, max(0, c-1):c+2], dtype=float)
    if patch.shape != (3, 3) or not (np.isfinite(patch) & (patch > 0)).all():
        return {"support": "unknown"}
    low, high = float(patch.min()), float(patch.max())
    scale = float(patch[1, 1] / focal)
    if expected < low - scale:
        status = "free"
    elif expected > high + scale:
        status = "foreground"
    elif low >= expected - scale and high <= expected + scale:
        status = "consistent"
    else:
        status = "mixed"
    return dict(support=status, neighborhood_m=[low, high], pixel_scale_m=scale)


def separating_sites(checks, choices):
    """Every pair preferring different actions needs a site that tells them apart."""
    pairs = []
    for i, a in enumerate(checks):
        for j, b in enumerate(checks[:i]):
            if choices[i] == choices[j]:
                continue
            sites = sorted(k for k in a.keys() & b.keys()
                           if {a[k]["support"], b[k]["support"]} == {"consistent", "free"})
            pairs.append(dict(branches=[j, i], sites=sites))
    return pairs


def evidence(nodes, crops):
    """Project only declared surface sites. Report axial depth, never infer contact."""
    views = {}
    for name, node in nodes.items():
        if not node["site"]:
            continue
        point = [*node["matrix"][12:15], 1.]
        for key, crop in crops.items():
            camera = np.asarray(crop["E"]) @ point
            if camera[2] <= 0:
                continue
            k = np.asarray(crop["K"])
            u, v, z = k @ camera
            r, c = round(v / z) - crop["rc"][0], round(u / z) - crop["rc"][1]
            depth = crop["depth"]
            if not (0 <= r < len(depth) and 0 <= c < len(depth[0])):
                continue
            observed = depth[r][c]
            observed = (float(observed) if observed is not None and
                        np.isfinite(observed) and observed > 0 else None)
            residual = None if observed is None else float(observed - z)
            result = dict(rc=[r, c], camera=crop["camera"], observed_m=observed,
                          expected_m=float(z), residual_m=residual)
            if key == "check":
                result.update(_depth_test(depth, r, c, z, min(k[0, 0], k[1, 1])))
            views[name + "/" + key] = result
    return views
