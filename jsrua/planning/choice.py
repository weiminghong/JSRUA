"""One observed state, competing model forecasts, one committed action.

The policy owns measurement, proposals, dynamics and utility. The host owns
input separation, candidate identity, comparison and execution. No policy
callback gets a live robot or a task-specific scoring function.
"""
from copy import deepcopy
from dataclasses import dataclass
import math

from jsrua.runtime.feedback import History


@dataclass(frozen=True)
class ReviewRule:
    """Set by the host before an episode. Scheduled indices refer to robot steps."""
    mode: str = "disagreement"
    steps: frozenset = frozenset()
    budget: int | None = None

    def __post_init__(self):
        if self.mode not in ("never", "always", "disagreement", "scheduled"):
            raise ValueError("unknown review mode")
        if (type(self.steps) is not frozenset or any(type(i) != int or i < 0 for i in self.steps)
                or (self.mode != "scheduled" and self.steps)):
            raise ValueError("invalid review schedule")
        if self.budget is not None and (type(self.budget) != int or self.budget < 0):
            raise ValueError("invalid query budget")

    def request(self, step, reason, used):
        if self.budget is not None and used >= self.budget:
            return False
        return (self.mode == "always" or
                (self.mode == "disagreement" and reason == "disagreement") or
                (self.mode == "scheduled" and step in self.steps))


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
        data = {"measurements": list(history.observations), "records": list(history.records)}
        if "effects" in history.records[-1]["state"]:
            data["effects"] = [r["state"]["effects"] for r in history.records]
        return data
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
    preference: tuple | None = None

    @property
    def action(self):
        return deepcopy(self.candidates[self.selected])


def command_echo(actions, forecasts):
    """Detect an exact varying command projection, regardless of output field names."""
    columns = [tuple(p[k] for p in forecasts) for k in forecasts[0]]
    varying = [v for v in columns if len(set(v)) > 1]
    if not varying:
        return False
    targets = [tuple(a["xyz"][i] if "xyz" in a else a["val"] for a in actions)
               for i in range(3)]
    return any(v in targets for v in varying)


def decide(history: History, mode, evaluate, *, candidates=None, diagnose=True):
    """evaluate runs each stage in a fresh process. Utility sees no action,
    ordinal, other candidate, private result, or cumulative execution budget.
    """
    state = context(history, mode)

    def call(name, *args):
        return evaluate(name, *deepcopy((state, *args)))

    proposals = call("propose") if candidates is None else list(candidates)
    if type(proposals) is not list or not 2 <= len(proposals) <= 4:
        raise ValueError("expected two to four alternatives")
    actions = tuple(map(command, proposals))
    if any(a in actions[:i] for i, a in enumerate(actions)):
        raise ValueError("duplicate action")
    effects = history.records[-1]["state"].get("effects")
    current = effects if effects is not None else history.observations[-1]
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
    preference = None
    # Do not invent object motion just to distinguish alternative approaches.
    # A separate geometric preference is eligible only for identical forecasts.
    if effects is not None and all(p == predictions[0] for p in predictions):
        values = tuple(call("prefer", a) for a in actions)
        if all(map(number, values)):
            preference = values
            best = max(values)
            winner, tied = values.index(best), values.count(best) > 1
    # Replace one varying readout with its measured value in every branch.
    # A tie is recorded separately from a strict change of preference.
    without = {}
    for key in predictions[0] if diagnose else ():
        if len({p[key] for p in predictions}) < 2:
            continue
        alt = [{**p, key: current[key]} for p in predictions]
        values, pick, draw = rank(alt)
        without[key] = dict(scores=values, selected=pick, tied=draw)
    return Decision(history.records[-1]["idx"], actions, predictions, scores,
                    winner, tied, without, preference)


def readout_effect(history, recorded, evaluate):
    """Offline only. Replace the latest scalars, fixing candidates and all images'
    extracted geometry. Never execute either choice or estimate task success.
    """
    if len(history.records) < 2 or history.records[-1]["idx"] != recorded.step:
        raise ValueError("need the exact observed decision prefix")
    old, current = history.observations[-2:]
    if old.keys() != current.keys() or any(
            not number(value) for row in (old, current) for value in row.values()):
        raise ValueError("incomparable readouts")

    if decide(history, "program", evaluate, candidates=recorded.candidates) != recorded:
        raise ValueError("cannot reproduce recorded scores")
    frozen = History((*history.observations[:-1], old), history.records)
    alt = decide(frozen, "program", evaluate, candidates=recorded.candidates)
    comparable = not (alt.tied or recorded.tied) and all(
        number(v) for d in (recorded, alt) for p in d.forecasts for v in p.values())
    return dict(step=recorded.step, selected=recorded.selected,
                frozen=alt.selected, scores=alt.scores,
                changed=(alt.selected != recorded.selected) if comparable else None)


def compare_scenes(histories, evaluate, *, candidates=None):
    """Vary only the latest scene. Never let a branch replace the action menu."""
    if not 1 <= len(histories) <= 3:
        raise ValueError("expected one to three interpretations")
    if candidates is None:
        alternatives = [dict(readout=h.observations[-1], state=h.records[-1]["state"])
                        for h in histories[1:]]
        candidates = evaluate("propose", deepcopy(context(histories[0], "program")),
                              deepcopy(alternatives))
        if type(candidates) is not list:
            raise ValueError("expected an action array")
    decisions = []
    for h in histories:
        if h.records[:-1] != histories[0].records[:-1] or h.observations[:-1] != histories[0].observations[:-1]:
            raise ValueError("different evidence prefix")
        row, anchor = h.records[-1], histories[0].records[-1]
        if (row["idx"] != anchor["idx"] or row["action"] != anchor["action"] or
                row["state"]["arms"] != anchor["state"]["arms"]):
            raise ValueError("different robot state")
        d = decide(h, "program", evaluate, candidates=candidates, diagnose=not decisions)
        candidates = d.candidates
        if decisions and d.forecasts[0].keys() != decisions[0].forecasts[0].keys():
            raise ValueError("incomparable scene predictions")
        decisions.append(d)
    if any(h.records[-1]["state"].get("effects",h.observations[-1]).get(k) is None
           or any(p[k] is None for p in d.forecasts)
           for h, d in zip(histories, decisions) for k in d.forecasts[0]):
        return decisions, "missing"
    if any(command_echo(d.candidates, d.forecasts) for d in decisions):
        return decisions, "command_echo"
    if any(d.tied for d in decisions):
        return decisions, "tie"
    if len({d.selected for d in decisions}) != 1:
        return decisions, "disagreement"
    return decisions, None
