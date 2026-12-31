"""One observed state, competing model forecasts, one committed action.

The policy owns measurement, proposals, dynamics and utility. The host owns
input separation, candidate identity, comparison and execution. No policy
callback gets a live robot or a task-specific scoring function.
"""
from copy import deepcopy
from dataclasses import dataclass
import math

from jsrua.perception.windows import check_windows
from jsrua.runtime.feedback import History, repeated_move
from .relations import NeedObservation, command, forecast_issue, number, resolve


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


def exceeds_reference(score, reference):
    """Roundoff at the scale of the two utilities cannot authorize a move."""
    return score > reference and score - reference > 8 * max(math.ulp(score), math.ulp(reference))


@dataclass(frozen=True)
class Decision:
    step: int
    candidates: tuple
    forecasts: tuple
    scores: tuple
    selected: int
    tied: bool
    without: dict
    reference_score: float | None = None

    @property
    def improves(self):
        return self.reference_score is None or exceeds_reference(self.scores[self.selected], self.reference_score)

    @property
    def action(self):
        return deepcopy(self.candidates[self.selected])


def command_echo(actions, forecasts):
    """Detect an exact varying command projection, regardless of output field names."""
    columns = [tuple(p[k] for p in forecasts) for k in forecasts[0]]
    varying = [v for v in columns if len(set(v)) > 1]
    if not varying:
        return False
    targets = [tuple(a["xyz"][i] if "xyz" in a else a.get("val", a.get("delta_yaw_deg")) for a in actions)
               for i in range(3)]
    return any(v in targets for v in varying)


def decide(history: History, mode, evaluate, *, candidates=None, diagnose=True, compare=False):
    """evaluate runs each stage in a fresh process. Utility sees no action,
    ordinal, other candidate, private result, or cumulative execution budget.
    """
    state = context(history, mode)

    def call(name, *args):
        return evaluate(name, *deepcopy((state, *args)))

    proposals = call("propose") if candidates is None else list(candidates)
    # Singletons are accepted only after the live scene has bound an intent.
    minimum = 1 if candidates is not None and "pixel_ranges" in history.records[-1]["state"] else 2
    if type(proposals) is not list or not minimum <= len(proposals) <= 4:
        raise ValueError("expected a relation or a comparison")
    actions = tuple(map(command, proposals))
    if any(a in actions[:i] for i, a in enumerate(actions)):
        raise ValueError("duplicate action")
    effects = history.records[-1]["state"].get("effects")
    current = effects if effects is not None else history.observations[-1]
    predictions = tuple(call("predict", a) for a in actions)
    needs_value = compare or len(actions) > 1
    if not needs_value and predictions == (None,):
        predictions = ({},)
    for p in predictions:
        if type(p) is not dict or not int(needs_value) <= len(p) <= 6 or not set(p) <= set(current):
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

    if not needs_value:
        return Decision(history.records[-1]["idx"], actions, predictions, (0.,), 0, False, {})
    scores, winner, tied = rank(predictions)
    # The reference is a measurement vector, never a command. Equal vectors
    # use the same score even if the model's utility is nondeterministic.
    reference = utility({k: current[k] for k in predictions[0]}) if compare else None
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
                    winner, tied, without, reference)


def readout_effect(history, recorded, evaluate):
    """Offline only. Replace the latest scalars, fixing candidates and all images'
    extracted geometry. Never execute either choice or estimate task success.
    """
    if len(history.records) < 2 or history.records[-1]["idx"] != recorded.step:
        raise ValueError("need the exact observed decision prefix")
    opts = dict(candidates=recorded.candidates, compare=recorded.reference_score is not None)
    if decide(history, "program", evaluate, **opts) != recorded:
        raise ValueError("cannot reproduce recorded scores")
    if len(recorded.candidates) == 1:
        return dict(step=recorded.step, selected=recorded.selected, frozen=None,
                    scores=None, changed=None, reason="no_comparison")
    old, current = history.observations[-2:]
    if old.keys() != current.keys() or any(
            not number(value) for row in (old, current) for value in row.values()):
        raise ValueError("incomparable readouts")

    frozen = History((*history.observations[:-1], old), history.records)
    alt = decide(frozen, "program", evaluate, **opts)
    comparable = not (alt.tied or recorded.tied) and all(
        number(v) for d in (recorded, alt) for p in d.forecasts for v in p.values())
    return dict(step=recorded.step, selected=recorded.selected,
                frozen=alt.selected, scores=alt.scores,
                changed=(alt.selected != recorded.selected) if comparable else None,
                reason=None if comparable else "tie_or_missing")


def propose_menu(histories, evaluate):
    """Shared by live control and one-step replay. No sensor or actuator calls."""
    alternatives = [dict(readout=h.observations[-1], state=h.records[-1]["state"])
                    for h in histories[1:]]
    raw = evaluate("propose", context(histories[0], "program"), alternatives)
    if raw is None or raw == []:
        return [], None, False
    if type(raw) is dict and set(raw) == {"look"}:
        return [], raw["look"], False
    compare = type(raw) is dict and set(raw) == {"compare"}
    if compare:
        raw = raw["compare"]
    intents = raw if isinstance(raw, list) else [raw]
    if not 1 <= len(intents) <= 4:
        raise ValueError("intent count")
    # Materialize PyRUA defaults before prediction. Replay and dispatch still
    # require explicit, identical fields. Never replace an invalid value.
    for intent in intents:
        if type(intent) is not dict:
            continue
        if intent.get("requires") == []:
            del intent["requires"]
        kind = intent.get("action")
        if kind in ("move_to", "rotate_wrist"):
            intent.setdefault("substeps", 25)
        if kind in ("release", "set_gripper"):
            intent.setdefault("steps", 10)
            if kind == "release":
                intent.setdefault("val", 1.)
    return intents, None, compare


def compare_scenes(histories, evaluate, *, candidates, compare=False):
    """Vary only the latest scene. Never let a branch replace the action menu."""
    if not 1 <= len(histories) <= 3:
        raise ValueError("expected one to three interpretations")
    decisions = []
    for h in histories:
        if h.records[:-1] != histories[0].records[:-1] or h.observations[:-1] != histories[0].observations[:-1]:
            raise ValueError("different evidence prefix")
        row, anchor = h.records[-1], histories[0].records[-1]
        if (row["idx"] != anchor["idx"] or row["action"] != anchor["action"] or
                row["state"]["arms"] != anchor["state"]["arms"]):
            raise ValueError("different robot state")
        d = decide(h, "program", evaluate, candidates=candidates, diagnose=not decisions, compare=compare)
        candidates = d.candidates
        if decisions and d.forecasts[0].keys() != decisions[0].forecasts[0].keys():
            raise ValueError("incomparable scene predictions")
        decisions.append(d)
    for h,d in zip(histories, decisions):
        issue = forecast_issue(h.records[-1]["state"], d.forecasts)
        if issue:
            return decisions, issue
    if any(command_echo(d.candidates, d.forecasts) for d in decisions):
        return decisions, "command_echo"
    if any(d.tied for d in decisions):
        return decisions, "tie"
    if len({d.selected for d in decisions}) != 1:
        return decisions, "disagreement"
    if any(not d.improves for d in decisions):
        return decisions, "no_predicted_gain"
    return decisions, None


def preview_offer(history, recent, evaluate, camera):
    """Evaluate a single interpretation without a ticket, a new image or a robot."""
    intents, look, compare = propose_menu([history], evaluate)
    if not intents:
        if look is not None:
            check_windows(look, camera)
        return intents, None, "look_requested" if look is not None else "review_required"
    try:
        actions = [resolve(i, history.records[-1]["state"]) for i in intents]
    except NeedObservation as exc:
        return intents, None, str(exc)
    (vote,), reason = compare_scenes([history], evaluate, candidates=actions, compare=compare)
    nominal = resolve(intents[vote.selected], history.records[-1]["state"], compensate=False)
    if reason is None and repeated_move(recent, vote.action, nominal):
        reason = "repeated_move"
    return intents, vote, reason
