"""Straight-line rehearsal for measured local surfaces, in metres.

Reuse WorldRUA d22db31 rsr.motion.judge.judge_motion unchanged with an
analytic clearance adapter. It receives one entity/component pair at a time
to keep evidence even after a conflict. This is NOT the WorldRUA planner:
TCP is a point, held geometry a translating sphere with constant world
offset, and scene entities visible surface proxies, not complete solids.
No IK, other links, self-collision, contact dynamics or occluded geometry.
"""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

import os
_PIN = "WorldRUA-d22db312b518f69ca1be5a09ffdde1f2ad89faa3"
_default=Path(__file__).resolve().parents[2] / _PIN
if not _default.is_dir() and (_default.parent.parent/'world8'/_PIN).is_dir():
    _default=_default.parent.parent/'world8'/_PIN
_UPSTREAM=Path(os.environ.get('JSRUA_WORLDRUA',str(_default))).resolve()
sys.path.insert(0, str(_UPSTREAM))
try:
    from rsr.motion import judge as _official
    from rsr.base import policy as _policy
finally:
    sys.path.pop(0)
for module in (_official, _policy):
    if _UPSTREAM not in Path(module.__file__).resolve().parents:
        raise ImportError("WorldRUA revision mismatch")

_CAMERAS = ("head", "left_wrist", "right_wrist")
_SCOPE = "visible linear TCP point and fixed-offset payload only"


def _vec(x):
    p = np.asarray(x, float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("expected finite world XYZ")
    return p


def _metric(x):
    v = float(x)
    if not np.isfinite(v) or v < 0:
        raise ValueError("expected nonnegative metres")
    return v


def _closest(start, end, point):
    d = end - start
    t = float(np.clip((point-start) @ d / (d @ d), 0., 1.)) if d @ d else 0.
    return start + t*d, t


class _Pair:
    """Supply only the measured clearance API consumed by judge_motion."""
    def __init__(self, gap, fraction, sigma, payload_sigma):
        self.value = (gap, fraction)
        self.payload = payload_sigma is not None
        self.surface = SimpleNamespace(sigma=sigma)
        self.load = SimpleNamespace(sigma=payload_sigma)
        self.mode = "sim"
        self.fine_model_version = None
        self.H = SimpleNamespace(
            policy={"execute_undecided": False}, twin=self,
            model=SimpleNamespace(version=0, get=self.get))

    def get(self, name):
        return {"surface": self.surface, "load": self.load}[name]

    def held(self, arm):
        return {"name": "load"} if self.payload else None

    def clearances(self, arm, q, path_pos, trees, *, separate_payload, witnesses):
        return ({}, {"surface": self.value}) if self.payload else ({"surface": self.value}, {})

    def verdict(self):
        # Protected includes every non-exempt surface. A starting overlap is
        # not silently discarded for a carried body without support semantics.
        status, queries, _, _ = _official.judge_motion(
            self, None, None, None, None, {"surface"})
        return status.lower(), queries


def _check(name, item, a, b, component, radius=0., extra=None):
    p = _vec(item["xyz"])
    sigma = _metric(item["sigma"])
    size = _metric(item["radius"])
    role = item["role"]
    if role not in ("obstacle", "object", "goal", "part"):
        raise ValueError("unrecognized role")
    views = item["views"]
    if not isinstance(views, (list, tuple)) or not all(isinstance(c, str) and c for c in views):
        raise ValueError("invalid view provenance")
    views = sorted(set(views))
    confirmed = item["verified"] is True and bool(views)
    q, t = _closest(a, b, p)
    gap = float(np.linalg.norm(p-q)) - size - radius
    required = _official.K_CONF * (sigma + _official.SIGMA_ROBOT + (extra or 0.))
    if not np.isfinite([gap, required, t]).all():
        raise ValueError("nonfinite clearance")
    native, queries = _Pair(gap, t, sigma, extra).verdict()
    status, reason = native, {"feasible":"clear_of_proxy", "undecided":"uncertainty_band",
                              "infeasible":"proxy_conflict"}[native]
    if not confirmed and status != "feasible":
        status, reason = "undecided", "unverified_proximity"
    return dict(entity=name, role=role, component=component, status=status, reason=reason,
                verified=confirmed, views=views, path_fraction=t, closest=q.tolist(),
                clearance=gap, required=required, margin=gap-required,
                needed_sigma_mm=queries[0]["needed_sigma_mm"] if queries else None)


def judge(start, end, entities, touch, held=None):
    """Return a JSON-safe verdict for one candidate and the limiting witness.

    Entity xyz is a world point; radius and sigma are metres. A goal is also
    measured geometry. Only exact touch names and the named load are omitted.
    held.offset is a world displacement from TCP, not a TCP-frame vector.
    The optional load name must identify the carried entity, if present.
    margin is minimum clearance minus uncertainty budget across checked pairs.
    A suggested camera is a missing observation, not a visibility prediction.
    """
    out = dict(status="undecided", margin=None, reason="missing_geometry",
               scope=_SCOPE, checks=[], excluded=[], suggested_view=None,
               k=float(_official.K_CONF), robot_sigma=float(_official.SIGMA_ROBOT),
               penetration_threshold=float(_official.PEN))
    try:
        a, b = _vec(start), _vec(end)
        if not isinstance(entities, dict) or not isinstance(touch, (list,tuple,set,frozenset)):
            raise ValueError("invalid scene")
        if not all(isinstance(k,str) and k for k in [*entities, *touch]):
            raise ValueError("invalid entity name")
        skip = set(touch)
        if held is not None:
            delta = _vec(held["offset"])
            radius, sigma = _metric(held["radius"]), _metric(held["sigma"])
            if "name" in held:
                if not isinstance(held["name"], str) or not held["name"]:
                    raise ValueError("invalid payload name")
                skip.add(held["name"])
            if held.get("measured", True) is not True:
                out["reason"] = "unverified_payload"
                return out
        out["excluded"] = sorted(skip.intersection(entities))
        for name in sorted(entities.keys()-skip):
            item = entities[name]
            out["checks"].append(_check(name, item, a, b, "tcp"))
            if held is not None:
                out["checks"].append(_check(name, item, a+delta, b+delta, "payload", radius, sigma))
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError, FloatingPointError):
        out["reason"] = "invalid_geometry"
        return out

    checks = out["checks"]
    if not checks:
        out["reason"] = "only_exempt_contacts" if out["excluded"] else "missing_geometry"
        return out
    order = {"infeasible": 0, "undecided": 1, "feasible": 2}
    critical = min(checks, key=lambda x:(order[x["status"]], x["margin"]))
    out.update(status=critical["status"], reason=critical["reason"],
               margin=min(c["margin"] for c in checks),
               entity=critical["entity"], component=critical["component"])
    if out["status"] == "undecided":
        out["suggested_view"] = next((k for k in _CAMERAS if k not in critical["views"]), None)
    return out
