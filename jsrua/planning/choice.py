"""One observed state, competing model forecasts, one committed action.

The policy owns measurement, proposals, dynamics and utility. The host owns
input separation, candidate identity, comparison and execution. No policy
callback gets a live robot or a task-specific scoring function.
"""
from copy import deepcopy
from dataclasses import dataclass
import math

from jsrua.runtime.feedback import History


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
    elif kind == "set_gripper":
        fields = {"action", "arm", "steps", "val"}
        if not number(action.get("val")) or not 0 <= action["val"] <= 1:
            raise ValueError("invalid opening")
        count = action.get("steps")
    else:
        raise ValueError("unsupported action")
    if set(action) != fields or type(count) is not int or not 1 <= count <= 50:
        raise ValueError("invalid command fields or duration")
    return deepcopy(action)


def context(history, mode):
    """Two lossless access paths to the same episode-local record."""
    if mode == "program":
        return {"measurements": list(history.observations),
                "records": list(history.records)}
    if mode != "graph":
        raise ValueError("unknown representation")
    graph = history.graph()
    h, a = graph.history(history.records[-1]["idx"])
    if h != list(history.observations) or a != list(history.records):
        raise ValueError("graph changed public history")
    nodes = {}
    for (t, key), v in graph.nodes.items():
        nodes.setdefault(key, {})[str(t)] = v
    return {"nodes": nodes, "states": {str(t): v for t, v in graph.states.items()},
            "edges": list(graph.edges), "incoming": graph.start["action"]}


@dataclass(frozen=True)
class Decision:
    step: int
    candidates: tuple
    forecasts: tuple
    scores: tuple
    selected: int
    tied: bool
    without: dict

    @property
    def action(self):
        return deepcopy(self.candidates[self.selected])


def decide(history: History, mode, evaluate):
    """evaluate runs each stage in a fresh process. Utility sees no action,
    ordinal, other candidate, private result, or cumulative execution budget.
    """
    state = context(history, mode)

    def call(name, *args):
        return evaluate(name, *deepcopy((state, *args)))

    proposals = call("propose")
    if type(proposals) is not list or not 2 <= len(proposals) <= 4:
        raise ValueError("expected two to four alternatives")
    actions = tuple(map(command, proposals))
    if any(a in actions[:i] for i, a in enumerate(actions)):
        raise ValueError("duplicate action")
    current = history.observations[-1]
    predictions = tuple(call("predict", a) for a in actions)
    for p in predictions:
        if type(p) is not dict or not 1 <= len(p) <= 6 or not set(p) <= set(current):
            raise ValueError("forecast outside measured fields")
        if p.keys() != predictions[0].keys() or not all(v is None or number(v) for v in p.values()):
            raise ValueError("incomparable forecasts")

    # Score each distinct readout once. Identical forecasts must be tied,
    # even if the policy uses randomness or an internal clock.
    cache = {}
    def utility(p):
        key = tuple(sorted(p.items()))
        if key not in cache:
            value = call("value", p)
            if not number(value):
                raise ValueError("invalid utility")
            cache[key] = value
        return cache[key]

    def rank(rows):
        values = tuple(map(utility, rows))
        best = max(values)
        return values, values.index(best), values.count(best) > 1

    scores, winner, tied = rank(predictions)
    # Replace one varying readout with its measured value in every branch.
    # A tie is recorded separately from a strict change of preference.
    without = {}
    for key in predictions[0]:
        if len({p[key] for p in predictions}) < 2:
            continue
        alt = [{**p, key: current[key]} for p in predictions]
        values, pick, draw = rank(alt)
        without[key] = dict(scores=values, selected=pick, tied=draw)
    return Decision(history.records[-1]["idx"], actions, predictions, scores,
                    winner, tied, without)
