"""Read-only diagnostics for isolated numeric policies. Never execute generated
source on the host. Run returned probes through the same isolated worker.
"""
import ast
from dataclasses import asdict
import json
import numpy as np

from jsrua.planning.choice import preview_offer
from jsrua.planning.relations import NeedObservation, resolve
from .feedback import History, observed_transition
from .javascript import javascript
from .receipts import audit_scene_actions


def binding_effect(state, intent, crops, *, intervention=None):
    """Recompute one fixed intent. No actor, ticket, future frame or success score.

    With no intervention, supplied crops must reproduce the logged measurements.
    A manually supplied correspondence is a design probe, not policy evidence.
    """
    from jsrua.perception.windows import evidence
    from jsrua.scene.bindings import bind, measure, proposed_nodes, verify_bindings
    verify_bindings(state)
    logged = state.get("tracking", {}).get("anchors", {})
    specs = {k: v["spec"] for k, v in logged.items()}
    if intervention is not None:
        specs.update(intervention)
    if not specs:
        raise ValueError("no image bindings to replay")
    with javascript("function build() {}", "scene") as run:
        current = measure(run, crops, specs, frozenset())
    if intervention is None and current != logged:
        raise ValueError("image does not reproduce recorded anchors")

    def evaluate(anchors):
        nodes = proposed_nodes(state)
        graph = bind(nodes, anchors)
        snapshot = dict(state, nodes=nodes, tracking=graph, evidence=evidence(nodes, crops))
        try:
            return dict(command=resolve(intent, snapshot), stop=None)
        except NeedObservation as exc:
            return dict(command=None, stop=str(exc))

    raw, corrected = evaluate({}), evaluate(current)
    a, b = raw["command"], corrected["command"]
    return dict(intervention=intervention is not None, raw=raw, corrected=corrected,
                permission_changed=(a is None) != (b is None),
                command_changed=a != b if a is not None and b is not None else None)


def _decision_prefix(events, attempt):
    """Recover the live four-record window, stopping before the chosen dispatch."""
    builds, recent = [], []
    for event in events:
        kind = event["op"]
        if kind == "js_program":
            recent.clear()
        elif kind == "js_dispatch":
            dispatched = (event["action"], event.get("nominal", event["action"]))
        elif kind == "js_receipt" and event["complete"]:
            recent = [*recent[-1:], dispatched]
        elif kind == "js_build":
            if builds and (event["sources"][0] != builds[-1]["sources"][0]
                           or event["record"]["action"] is None):
                builds.clear()
            if builds and event["step"] == builds[-1]["step"]:
                builds.pop()
            builds = [*builds[-3:], event]
        elif kind == "js_decision" and event["attempt"] == attempt:
            return builds, recent, event
    raise ValueError("decision not found")


def _stale_scene(history):
    """Hold the previous scene outputs. Preserve current arm state and actual motion."""
    previous, row = history.records[-2:]
    prior, current = previous["state"], row["state"]
    transition = current["last_transition"]
    if not transition or row["action"] is None or current["interrupted"] is not None:
        raise ValueError("need a completed transition")
    state = dict(current)
    for key in ("nodes", "evidence", "effects", "pixels", "clipped", "pixel_ranges"):
        state[key] = prior[key]
    if "tracking" in prior:
        state["tracking"] = prior["tracking"]
    else:
        state.pop("tracking", None)
    predictions = [transition["predicted"], *(a["predicted"] for a in transition["alternatives"])]
    updated = observed_transition(row["idx"], row["action"], predictions, prior, state)
    state.update(last_transition=updated, forecast_error=updated["error"])
    return History((*history.observations[:-1], history.observations[-2]),
                   (*history.records[:-1], dict(row, state=state)))


def scene_effect(events, ledger, attempt, policy):
    """One-step diagnostic on an executed decision. No ticket, motion or score rollout.

    The intervention replaces post-build outputs, not raw images. Rebind the
    same intent, then independently rerun the policy to detect cancellation.
    """
    from jsrua.scene.live import source_id
    events = list(events)
    audit_scene_actions(events, ledger)
    builds, recent, row = _decision_prefix(events, attempt)
    if not any(e["op"] == "js_dispatch" and e["attempt"] == attempt for e in events):
        raise ValueError("decision was not dispatched")
    if len(builds) < 2:
        raise ValueError("need an earlier observation")
    prev, last = builds[-2:]
    if (row["checks"] is not None or last["alternatives"] or prev["alternatives"]
            or last.get("feedback_version") not in (2,3) or last["mode"] not in ("graph", "program")
            or prev["mode"] != last["mode"] or prev["sources"] != last["sources"]
            or last["sources"] != row["sources"] or source_id(policy) != row["sources"][1]):
        raise ValueError("need an unreviewed single scene and matching sources")
    if any(prev[k] != last[k] for k in ("windows", "next_windows", "check_camera")):
        raise ValueError("observation windows changed")
    history = History(tuple(b["readout"] for b in builds), tuple(b["record"] for b in builds))
    held = _stale_scene(history)
    with javascript(policy, "policy") as evaluate:
        intents, vote, reason = preview_offer(history, recent, evaluate, last["check_camera"])
        if reason or intents != row["intents"] or any(
                json.loads(json.dumps(row.get(k) if k == "reference_score" else row[k])) != json.loads(json.dumps(v))
                for k, v in asdict(vote).items()):
            raise ValueError("could not reproduce factual decision")
        menu, alternative, stop = preview_offer(held, recent, evaluate, last["check_camera"])
    try:
        fixed = resolve(intents[vote.selected], held.records[-1]["state"])
        blocked = None
    except NeedObservation as exc:
        fixed, blocked = None, str(exc)
    action = alternative.action if stop is None else None
    # An index is comparable only for the same ordered menu of commands.
    ranked = (action is not None and len(vote.candidates) > 1
              and alternative.candidates == vote.candidates)
    return dict(step=vote.step, action=vote.action, fixed_intent_action=fixed,
                fixed_intent_blocked=blocked, held_action=action, held_stop=stop,
                menu_changed=menu != intents, permission_changed=stop is not None,
                command_changed=action != vote.action if action is not None else None,
                ranking_changed=alternative.selected != vote.selected if ranked else None)


def boolean_branches(source, entry="predict"):
    """Named, direct calls with literal Boolean returns. Skip ambiguous helpers."""
    functions = {n.name: n for n in ast.parse(source).body
                 if isinstance(n, ast.FunctionDef)}
    if entry not in functions:
        return []
    candidates = set()
    for call in ast.walk(functions[entry]):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name):
            name = call.func.id
            if name in functions and name != entry:
                returns = [n.value for n in ast.walk(functions[name]) if isinstance(n, ast.Return)]
                if returns and all(isinstance(x, ast.Constant) and type(x.value) is bool
                                   for x in returns):
                    candidates.add(name)
    return sorted(candidates)


def inverted(source, name):
    """Counterfactual diagnostic only. No execution or host imports."""
    if name not in boolean_branches(source):
        raise ValueError("not an eligible program branch")
    return source + f"""
_original_condition = {name}
def {name}(*args, **kwargs):
    return not _original_condition(*args, **kwargs)
"""


_CAPTURE = """
_original_measure = measure
def measure(rgb, xyz, state):
    saved = np.median
    arrays = []
    def observe(arr, *a, **kw):
        result = saved(arr, *a, **kw)
        if (isinstance(arr, np.ndarray) and arr.ndim == 2 and arr.shape[1] == 3
            and 0 < len(arr) <= 20000 and np.shape(result) == (3,)
            and np.all(np.isfinite(arr)) and len(arrays) < 16):
            arrays.append((arr.copy(), list(result)))
        return result
    np.median = observe
    try:
        values = _original_measure(rgb, xyz, state)
    finally:
        np.median = saved
    groups = []
    for arr, center in arrays:
        keys = [[k for k, v in values.items() if v is not None and v == x] for x in center]
        if any(len(c) != 1 for c in keys):
            continue
        # Require exact measurement provenance in a single sensor.
        for cam, cloud in xyz.items():
            raw = np.ascontiguousarray(cloud, dtype=np.float64).reshape(-1, 3)
            row = np.dtype((np.void, 24))
            x = raw.view(row).ravel()
            y = np.ascontiguousarray(arr, dtype=np.float64).view(row).ravel()
            ids = np.flatnonzero(np.isin(x, y))
            if (len(ids) == len(arr) and np.array_equal(np.sort(x[ids]), np.sort(y))):
                take = ids[::max(1, (len(ids)+511)//512)]
                group = dict(keys=[c[0] for c in keys], camera=cam,
                             ids=take.tolist(), count=len(ids))
                if group not in groups:
                    groups.append(group)
                break
    return dict(values=values, groups=groups[:8])
"""


def capture_medians(source):
    """Instrument the readout inside a disposable Python worker."""
    return source + _CAPTURE


def displacements(keys, observed, forecasts):
    """Project only the translations implied by model-supplied coordinates."""
    if len(keys) != 3 or len(set(keys)) != 3:
        raise ValueError("three distinct keys required")
    out = []
    for values in (observed, *forecasts):
        if any(values.get(k) is None for k in keys):
            return None
        xyz = np.array([values[k] for k in keys], dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            return None
        out.append(xyz)
    return [x - out[0] for x in out[1:]]


def contrast(points, deltas, observe):
    """Only count evidence for one alternative and against the other."""
    if len(deltas) != 2:
        raise ValueError("pair required")
    x = np.asarray(points, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("invalid points")
    (ha, ea), (hb, eb) = [observe(x + d) for d in deltas]
    if any(v.dtype != bool or v.shape != (len(x),) for v in (ha, ea, hb, eb)):
        raise ValueError("expected per-point observations")
    return (int(np.sum(ha & ~ea & eb & ~hb)), int(np.sum(hb & ~eb & ea & ~ha)))
