"""Associate an author's image landmarks with named graph frames.

Only translation is inferred. Descendants keep their relative transform
unless they have an independent observation. No implicit grasp or attachment.
"""
from copy import deepcopy
import math

from jsrua.perception.windows import NAME, vector
from jsrua.planning.relations import number


def measure(run, crops, requested, known):
    if type(requested) is not dict or len(requested.keys() | known) > 4:
        raise ValueError("expected at most four named anchors")
    specs = dict.fromkeys(sorted(known))
    specs.update(requested)
    if not specs:
        return {}
    for name, spec in specs.items():
        if not NAME.fullmatch(name) or name in ("constructor", "prototype"):
            raise ValueError("invalid anchor name")
        if spec is None:
            continue
        required = {"view", "rc", "band", "radius_m"}
        if type(spec) is not dict or set(spec) not in (required, required | {"normal"}):
            raise ValueError("invalid anchor fields")
        view, rc = spec["view"], spec["rc"]
        if (type(view) is not str or view not in crops or type(rc) is not list or len(rc) != 2
                or any(type(i) is not int or not 0 <= i < size for i, size in
                       zip(rc, (len(crops[view]["depth"]), len(crops[view]["depth"][0]))))):
            raise ValueError("expected crop-local anchor pixel")
        if any(not number(spec[k]) or spec[k] <= 0 for k in ("band", "radius_m")):
            raise ValueError("invalid anchor tolerance")
        if "normal" in spec and not math.isclose(math.hypot(*vector(spec["normal"], (3,))), 1, abs_tol=.001):
            raise ValueError("expected unit surface normal")
    positions = run("measure", crops, specs)
    return {name: dict(spec=spec, xyz=positions[name]) for name, spec in specs.items()}


def bind(nodes, anchors):
    """Resolve translations from the raw graph exactly once, in parent order."""
    if not anchors:
        return {}
    if not anchors.keys() <= nodes.keys():
        raise ValueError("anchor without matching node")
    shifts, blocked, proposals = {}, [], {}

    def visit(name):
        if name in shifts:
            return shifts[name]
        node = nodes[name]
        parent = node["parent"]
        delta = visit(parent) if parent else [0., 0., 0.]
        prior = node["matrix"][12:15]
        if name in anchors and delta is not None:
            obs = anchors[name]
            point, spec = obs["xyz"], obs["spec"]
            if point is None:
                delta = None
            else:
                point = vector(point, (3,)).tolist()
                if not spec or not number(spec["radius_m"]) or spec["radius_m"] <= 0:
                    raise ValueError("invalid association")
                delta = ([a-b for a,b in zip(point,prior)]
                         if math.dist(point,prior) <= spec["radius_m"] else None)
        if delta is None:
            blocked.append(name)
        elif name in anchors or any(delta):
            proposals[name] = prior
            node["matrix"][12:15] = [a+b for a,b in zip(prior, delta)]
        shifts[name] = delta
        return delta

    for name in nodes:
        visit(name)
    return dict(anchors=anchors, blocked=sorted(blocked), proposals=proposals)


def proposed_nodes(state):
    """Recover the graph before the most recent image correction."""
    nodes = deepcopy(state["nodes"])
    for name, prior in state.get("tracking", {}).get("proposals", {}).items():
        nodes[name]["matrix"][12:15] = vector(prior, (3,)).tolist()
    return nodes


def verify_bindings(state):
    """Replay the graph propagation recorded in the host ledger."""
    graph = state.get("tracking")
    if graph is None:
        return
    nodes = proposed_nodes(state)
    if bind(nodes, graph["anchors"]) != graph or nodes != state["nodes"]:
        raise ValueError("inconsistent anchor propagation")
