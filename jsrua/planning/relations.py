"""Resolve policy intents against the measured scene, without invoking a robot."""
from copy import deepcopy
import math

import numpy as np

from jsrua.perception.windows import NAME, vector


class NeedObservation(Exception):
    """An unresolved relation is recoverable. Never issue a motion ticket."""


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def command(action):
    if type(action) is not dict or action.get("arm") not in ("left", "right"):
        raise ValueError("invalid arm")
    kind = action.get("action")
    if kind == "move_to":
        fields = {"action", "arm", "xyz", "substeps"}
        if "quat" in action:
            fields.add("quat")
        for key, n in (("xyz", 3), ("quat", 4)):
            if key not in fields:
                continue
            v = action.get(key)
            if type(v) is not list or len(v) != n or not all(map(number, v)):
                raise ValueError("invalid pose")
            if key == "quat" and abs(math.hypot(*v) - 1) > .001:
                raise ValueError("invalid rotation")
        count = action.get("substeps")
    elif kind == "rotate_wrist":
        fields = {"action", "arm", "delta_yaw_deg", "substeps"}
        if not number(action.get("delta_yaw_deg")):
            raise ValueError("invalid yaw")
        count = action.get("substeps")
    elif kind in ("set_gripper", "release"):
        fields = {"action", "arm", "steps", "val"}
        if not number(action.get("val")) or not 0 <= action["val"] <= 1:
            raise ValueError("invalid opening")
        count = action.get("steps")
    else:
        raise ValueError("unsupported action")
    if set(action) != fields or type(count) is not int or not 1 <= count <= 50:
        raise ValueError("invalid command fields or duration")
    return deepcopy(action)


def rotation(quat):
    q = vector(quat, (4,))
    norm = np.linalg.norm(q)
    if abs(norm - 1) > .001:
        raise ValueError("invalid wxyz quaternion")
    w, x, y, z = q / norm
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def _bounded(delta, limit):
    distance = np.linalg.norm(delta)
    return delta * (limit / distance) if distance > limit else delta


def _track(goal, start, sample, lever_change, limit):
    """Use a local translation estimate only within the observed stroke."""
    if not sample:
        return goal
    length = np.linalg.norm(goal - start)
    if np.linalg.norm(lever_change) > length:
        return goal
    prior = vector(sample["remaining_m"], (3,))
    stroke = np.linalg.norm(vector(sample["delta_m"], (3,)))
    if not length or not stroke or not np.any(prior):
        return goal
    correction = _bounded(prior, min(length, stroke))
    adjusted = goal + correction
    if limit is not None:
        adjusted = start + _bounded(adjusted - start, limit)
    return adjusted


def resolve(intent, state, *, compensate=True):
    """Convert a node-local goal to the backend's world EEF convention."""
    if type(intent) is not dict or "xyz" in intent:
        raise ValueError("expected an anchored intent")
    args = intent.copy()
    name = args.pop("node", None)
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ValueError("expected node name")
    node = state["nodes"].get(name)
    if node is None:
        raise NeedObservation("missing_node")
    if name in state.get("tracking", {}).get("blocked", []):
        raise NeedObservation("unverified_anchor")
    needs = args.pop("requires", list(state["effects"]))
    if (type(needs) is not list or not needs or
            any(type(k) is not str or not NAME.fullmatch(k) for k in needs)):
        raise ValueError("expected measurement keys")
    if any(not number(state["effects"].get(k)) for k in needs):
        raise NeedObservation("missing")
    if set(needs).intersection(state.get("clipped", [])):
        raise NeedObservation("clipped")
    if "tolerance_m" in args:
        tol = args.pop("tolerance_m")
        if not number(tol) or tol < 0:
            raise ValueError("invalid tolerance")
        if not any(k.startswith(name + "/") and number(v["residual_m"])
                   and abs(v["residual_m"]) <= tol for k,v in state["evidence"].items()):
            raise NeedObservation("unverified_site")
    arm = state["arms"].get(args.get("arm"))
    if arm is None:
        raise ValueError("unknown arm")
    matrix = vector(node["matrix"], (16,)).reshape(4,4).T
    anchor = matrix[:3,3]
    if "within_m" in args:
        limit = args.pop("within_m")
        if not number(limit) or limit < 0:
            raise ValueError("invalid distance")
        if np.linalg.norm(vector(arm["tcp_pos"], (3,)) - anchor) > limit:
            raise NeedObservation("outside_relation")
    if args.get("action") == "move_to":
        local = vector(args.pop("offset", [0,0,0]), (3,))
        goal = anchor + matrix[:3,:3] @ local
        tip = args.pop("tip", "tcp")
        start = vector(arm["eef_pos"], (3,))
        lever = vector(arm["tcp_pos"], (3,)) - start
        target_lever = lever
        if "quat" in args:
            target_lever = rotation(args["quat"]) @ rotation(arm["eef_quat"]).T @ lever
        if tip == "tcp":
            goal = goal - target_lever
        elif tip != "eef":
            raise ValueError("unknown controlled point")
        # Enforce an authored approach line in the *current* local frame.
        # Resolve the lateral error before allowing progress along its axis.
        approach = args.pop("approach", None)
        if approach is not None:
            if type(approach) is not dict or set(approach) != {"axis","tolerance_m"}:
                raise ValueError("invalid approach")
            tol = approach["tolerance_m"]
            axis = matrix[:3,:3] @ vector(approach["axis"], (3,))
            norm = np.linalg.norm(axis)
            if not number(tol) or tol <= 0 or not math.isfinite(norm) or norm < 1e-9:
                raise ValueError("invalid approach line")
            axis /= norm
            rotation_delta = target_lever - lever if tip == "tcp" else np.zeros(3)
            delta = goal + rotation_delta - start
            lateral = delta - np.dot(delta, axis) * axis
            if np.linalg.norm(lateral) > tol:
                goal = start + lateral - rotation_delta
                compensate = False
        limit = None
        if "limit_m" in args:
            limit = args.pop("limit_m")
            if not number(limit) or limit <= 0:
                raise ValueError("invalid translation limit")
            if np.linalg.norm(goal - start) > limit:
                goal = start + _bounded(goal - start, limit)
        if compensate:
            sample = state.get("endpoints", {}).get(args["arm"])
            goal = _track(goal, start, sample, target_lever - lever, limit)
        args["xyz"] = goal.tolist()
    return command(args)


def forecast_issue(state, predictions):
    for p in predictions:
        for k, value in p.items():
            if value is None or state["effects"].get(k) is None:
                return "missing"
            if k in state.get("clipped", []):
                return "clipped"
            bounds = state.get("pixel_ranges", {}).get(k)
            if bounds and not any(lo <= value <= hi for lo,hi in bounds):
                return "outside_view"
    return None
