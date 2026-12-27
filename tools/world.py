"""Pure geometry and branching for the RoboTwin scene adapter.

evaluate_payload accepts a single measured frame, a batch of frames,
initial reference proposals, relocation evidence or a truth-table query.
It never calls the robot. Distances are metres; input pixel keys use uv.
"""
import json
import math
from types import SimpleNamespace


_BITS = ("fresh", "live", "clean", "fixed", "carried", "closer",
         "towardGoal", "stableGrip", "clear")


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _vector(x, n=3):
    return isinstance(x, (tuple, list)) and len(x) == n and all(map(_finite, x))


def _distance(a, b):
    # Scale first and use compensated summation, as in the original
    # three-axis distance. A last-bit change can flip a strict threshold.
    d = [abs(x-y) for x, y in zip(a, b)]
    scale = max(d)
    if not scale:
        return 0.
    total = error = 0.
    for x in d:
        t = x / scale
        term = t*t - error
        updated = total + term
        error = (updated-total) - term
        total = updated
    return math.sqrt(total) * scale


def _millimetres(x):
    """Display precision only. Half-millimetre ties round up."""
    v = x * 1000
    lo = math.floor(v)
    return (lo + (v-lo >= 0.5)) / 1000


def _vote(view):
    samples = view.get("samples")
    scale = view.get("sigma")
    if not samples or not _finite(scale) or scale <= 0:
        return "unseen"
    # Upper median, including even samples at image boundaries.
    depth = sorted(s[0] for s in samples)[len(samples)//2]
    if not _finite(depth):
        return "unseen"
    if depth < -scale:
        return "occluded"
    if depth > scale:
        return "free"
    inliers = sum(abs(z) <= scale and c <= view.get("chroma", -1) for z, c in samples)
    return "surface" if 2*inliers > len(samples) else "ambiguous"


def _rays(views):
    votes = [_vote(v) for v in views]
    if "surface" in votes:
        state = "conflict" if "free" in votes else "surface"
    elif "free" in votes:
        state = "free"
    else:
        state = "occluded" if "occluded" in votes else "unknown"
    return dict(state=state, votes=votes)


def _decision(e):
    if any(type(e[k]) is not bool for k in _BITS):
        raise ValueError("invalid evidence")
    key = sum(e[k] << i for i, k in enumerate(_BITS))
    valid = e["fresh"] and e["live"] and e["clean"] and e["clear"]
    approach = e["fixed"] and not e["carried"] and e["closer"]
    carry = not e["fixed"] and e["carried"] and e["stableGrip"] and e["towardGoal"]
    return dict(key=key, allow=valid and (approach or carry))


def _contradiction(f, hand):
    """An independent rigid peer can contradict an apparent grasp."""
    for peer in f.get("rigidPeers") or ():
        if (f["now"] != f["before"]+1 or peer["now"] != f["now"]
                or peer["before"] != f["before"]):
            continue
        p, q = f["p"], hand.moved
        b, c = peer["p"], peer["moved"][hand.name]
        span = peer["sigma"] + f["sigma"]
        if _distance(b, c) <= 2*peer["sigma"] or _distance(p, q) <= 2*f["sigma"]:
            continue
        # b and p must start distinct. Neither b nor c may be q now.
        # A new point c may occupy a location vacated by p, however.
        if min(_distance(b, p), _distance(b, q), _distance(c, q)) <= span:
            continue
        old = _rays(peer["views"]["fixed"])
        moved = _rays(peer["views"][hand.name])
        if ("surface", "free") in zip(old["votes"], moved["votes"]):
            mixed = ("conflict" in (old["state"], moved["state"])
                     or "ambiguous" in moved["votes"])
            return dict(name=peer["name"], fixedVotes=old["votes"], movedVotes=moved["votes"],
                        reason="rigid_view_conflict" if mixed else "rigid_part_conflict")
    return None


def _candidate(f, h):
    if (not all(_vector(h[k]) for k in ("eef", "prev", "cur", "moved"))
            or not _finite(h["reach"]) or h["reach"] <= 0):
        raise ValueError("invalid arm")
    p, sigma, goal = f["p"], f["sigma"], f["goal"]
    name = h["name"]
    old, gap = _distance(h["prev"], p), _distance(h["cur"], p)
    changing = bool(h.get("closing") or h.get("opening"))
    stable = not changing and bool(h.get("sealed"))
    view = _rays(f["views"][name])
    previous = _rays((f.get("previous") or {}).get(name) or ())
    carried = (stable and old < h["reach"] and _distance(h["moved"], p) > sigma
               and view["state"] == "surface")
    approach = old-gap > sigma and not h.get("sealed") and not changing and gap > h["reach"]
    toward = goal is not None and _distance(goal, p)-_distance(goal, h["moved"]) > sigma
    return SimpleNamespace(name=name, old=old, gap=gap, travel=_distance(h["cur"], h["prev"]),
                           cur=h["cur"], moved=h["moved"], eef=h["eef"], reach=h["reach"],
                           opening=bool(h.get("opening")), closing=bool(h.get("closing")),
                           sealed=bool(h.get("sealed")), stable=stable, view=view, previous=previous,
                           carried=carried, approach=approach, toward=toward)


def _competes(other, hand, sigma):
    return (other.carried or other.gap <= other.reach
            or (hand.carried and _distance(other.cur, hand.moved) <= other.reach+sigma)
            or (other.closing and other.old <= other.reach))


def _endpoint(hand, others, goal, scale):
    # Only for an unchanged orientation and no slip. Neither this nor
    # the Lean predicate certifies the swept path or the grasp.
    shift = [g-m for g, m in zip(goal, hand.moved)]
    tcp = [x+d for x, d in zip(hand.cur, shift)]
    conflict = any(min(_distance(a.cur, goal), _distance(a.cur, tcp)) <= a.reach+scale
                   for a in others)
    return shift, conflict


def _evaluate(f):
    p, goal, now, before, sigma = (f[k] for k in ("p", "goal", "now", "before", "sigma"))
    if (not all(_finite(x) and x == int(x) for x in (now, before))
            or not _vector(p) or not _finite(sigma) or sigma <= 0
            or goal is not None and not _vector(goal)):
        raise ValueError("invalid scene")
    target_scale = f.get("goalSigma")
    if target_scale is not None and (not _finite(target_scale) or target_scale <= 0):
        raise ValueError("invalid destination scale")
    fixed = _rays(f["views"]["fixed"])
    hands = [_candidate(f, h) for h in f["arms"]]
    relevant = [a for a in hands if f.get("arm") in (None, a.name)]
    if not relevant:
        raise ValueError("no compatible arm")
    following = [a for a in relevant if a.carried]
    approaching = [a for a in relevant if a.approach]
    hand = (following or approaching or [min(relevant, key=lambda a: a.gap)])[0]
    others = [a for a in hands if a is not hand]
    conflict = (fixed["state"] == "conflict" or any(
        a.view["state"] == "conflict" and a.stable and a.old < a.reach for a in hands))
    shared = (len(following) > 1 or len(approaching) > 1
              or any(_competes(a, hand, sigma) for a in others))
    released = hand.opening or bool(f.get("released"))
    fresh, live = now > before, not f.get("done")
    initial, lost, changed = (bool(f.get(k)) for k in ("initial", "identityLost", "goalChanged"))
    new = hand.previous["state"] == "free" and "ambiguous" not in hand.previous["votes"]
    ambiguous = bool(following) and (fixed["state"] != "free" or not new)
    route = (fresh and live and not initial and not lost and len(following) == 1
             and not ambiguous and not conflict and not shared and not released)
    contradiction = _contradiction(f, hand) if route else None
    route = route and contradiction is None
    # A stationary observation cannot certify that an earlier grasp persists.
    held = next((a for a in hands if a.name == f.get("holdArm")), None)
    possible = (held is not None and held.stable and not released and not changed and not lost
                and not route and not conflict and fresh and live and _distance(held.moved, p) <= sigma)
    hold = "moving" if route else "possible" if possible else "released" if released else "unknown"
    holder = hand.name if route else held.name if possible else None
    shift, blocked = None, False
    if route and goal is not None and not changed:
        shift, blocked = _endpoint(hand, others, goal, max(sigma, target_scale or 0))
    clean = bool(f.get("clean")) and not (changed or lost or released or initial)
    surface = fixed["state"] == "surface"
    clear = (not (blocked or possible or conflict or shared or ambiguous)
             and (route or (surface and len(approaching) == 1)))
    evidence = dict(fresh=fresh, live=live, clean=clean, fixed=surface, carried=route,
                    closer=len(approaching) == 1, towardGoal=hand.toward, stableGrip=hand.stable,
                    clear=clear)
    permit = _decision(evidence)

    # Ordered by precedence: stale observations cannot issue a new target.
    if not live:
        branch, reason = "stop", "native_end"
    elif not fresh and not initial:
        branch, reason = "stop", "stale"
    elif lost:
        branch, reason = "rebind", "inconsistent_binding"
    elif conflict:
        branch, reason = "rebind", "inconsistent_views"
    elif changed:
        branch, reason = "rebind", "goal_changed"
    elif released:
        branch, reason = "inspect", "verify_release"
    elif not f.get("clean"):
        branch, reason = "recover", "review_motion"
    elif contradiction:
        branch, reason = "inspect", contradiction["reason"]
    elif blocked:
        branch, reason = "inspect", "destination_hand_conflict"
    elif possible:
        branch, reason = "inspect", "stationary_hold_unverified"
    elif shared:
        branch, reason = "inspect", "ambiguous_hands"
    elif ambiguous:
        branch, reason = "inspect", "ambiguous_attachment" if new else "destination_not_new"
    elif initial and surface and (hand.gap <= hand.reach or hand.sealed):
        branch, reason = "inspect", "verify_initial_contact"
    elif initial and surface:
        branch, reason = "approach", "initial_surface"
    elif permit["allow"]:
        branch, reason = ("carry", "transport_progress") if route else ("approach", "approach_progress")
    elif route:
        branch, reason = "inspect", "review_hold_and_goal"
    elif surface and hand.gap <= hand.reach:
        branch, reason = "inspect", "inspect_contact"
    elif surface and hand.closing:
        branch, reason = "inspect", "inspect_closure"
    elif surface and hand.stable and hand.travel > sigma:
        branch, reason = "recover", "closed_without_target_motion"
    elif surface and hand.travel <= sigma and not f.get("attempted"):
        branch, reason = "inspect", "stationary"
    elif surface:
        branch, reason = "recover", "target_not_approached"
    elif fixed["state"] == "occluded":
        branch, reason = "inspect", "target_occluded"
    else:
        branch, reason = "rebind", "rebind_displaced_target" if fixed["state"] == "free" else "verify_identity"

    visible = not (lost or conflict or ambiguous) and live and (fresh or initial)
    point = (hand.moved if route else p if surface else None) if visible else None
    delta = shift if permit["allow"] else None
    target = [x+d for x, d in zip(hand.eef, delta)] if delta is not None else None
    gaps = [[a.name, _millimetres(a.old), _millimetres(a.gap), a.view["state"]] for a in hands]
    return dict(step=now, branch=branch, reason=reason, **permit, hold=hold, holdArm=holder,
                conflictPart=contradiction["name"] if contradiction else None,
                contradiction=contradiction, evidence=evidence, arm=hand.name, fixed=fixed,
                previous=hand.previous, anchor=point, source=point, delta=delta, targetEEF=target,
                gaps=gaps, votes=(hand.view if route else fixed)["votes"])


def _relocation(f):
    p, scale, items = f["p"], f["sigma"], f["candidates"]
    if not _vector(p) or not _finite(scale) or scale <= 0 or f["now"] != f["before"]+1:
        return dict(ok=False, reason="epoch")
    if f.get("ambiguous") or len(items) < 2:
        return dict(ok=False, reason="insufficient_unique_views")
    if len({a["camera"] for a in items}) != len(items):
        return dict(ok=False, reason="duplicate_view")
    points = [a["xyz"] for a in items]
    if (not all(_vector(x) and scale < _distance(x, p) <= 8*scale for x in points)
            or any(_distance(x, y) > scale for i, x in enumerate(points) for y in points[:i])):
        return dict(ok=False, reason="incompatible_candidates")
    current = _rays(f["is"])
    if (_rays(f["old"])["state"] != "free" or _rays(f["was"])["state"] != "free"
            or current["state"] != "surface" or current["votes"].count("surface") < 2):
        return dict(ok=False, reason="unverified_change")
    return dict(ok=True, reason="new_multiview_surface", xyz=points[0], votes=current["votes"])


def _key(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False)


def _initial(f):
    """Allocate the six anonymous references across distinct visible patches."""
    if f.get("step") != 0:
        raise ValueError("initial frame required")
    pool, rejected = [], []
    plane = f.get("plane")
    for c in f["candidates"]:
        p, scale, uv, extent = c["xyz"], c["sigma"], c["uv"], c["extent"]
        if (not _vector(p) or not _finite(scale) or scale <= 0 or len(c["views"]) != 3
                or not _vector(uv, 2) or not _vector(extent, 4)):
            raise ValueError("invalid candidate")
        obs = _rays(c["views"])
        votes = obs["votes"]
        if obs["state"] != "surface" or votes[0] != "surface":
            reason = "depth_conflict" if obs["state"] == "conflict" else "no_head_support"
            rejected.append(dict(uv=uv, votes=votes, reason=reason))
            continue
        u, v = uv
        w, h = extent[2:]
        if not _finite(plane) or abs(p[2]-plane) <= scale or min(w, h) < 3:
            rejected.append(dict(uv=uv, votes=votes, reason="indistinct_surface"))
            continue
        margin = 1.
        if f.get("size"):
            width, height = f["size"]
            if not (0 <= u < width and 0 <= v < height):
                raise ValueError("out-of-frame reference")
            margin = min(1., 2*min(u, v, width-1-u, height-1-v)/max(w, h))
        ref = dict(uv=uv, xyz=p, sigma=scale, votes=votes, extent=extent, offset=p[2]-plane)
        support = votes.count("surface")
        weight = margin * math.sqrt(support * math.log1p(w*h))
        order = (-w*h, -support, scale, v, u, _key(ref))
        pool.append(SimpleNamespace(ref=ref, xyz=p, sigma=scale, support=support,
                                    weight=weight, order=order))

    def reject(a, reason):
        rejected.append(dict(uv=a.ref["uv"], votes=a.ref["votes"], reason=reason))

    def distance(a, b):
        return _distance(a.xyz, b.xyz)-a.sigma-b.sigma

    # If no points are above the estimated plane, the plane may be background.
    above = any(a.ref["offset"] > 0 for a in pool)
    distinct = []
    for a in sorted(pool, key=lambda x: (-x.support, x.sigma, x.order)):
        if above and a.ref["offset"] < 0:
            reject(a, "below_reference_plane")
        elif any(distance(a, b) <= 0 for b in distinct):
            reject(a, "redundant")
        else:
            distinct.append(a)

    selected = []
    distinct.sort(key=lambda a: a.order)
    while distinct and len(selected) < 6:
        def score(i):
            a = distinct[i]
            return min(distance(a, b) for b in selected)*a.weight
        index = max(range(len(distinct)), key=score) if selected else 0
        selected.append(distinct.pop(index))
    for a in distinct:
        reject(a, "budget")
    selected.sort(key=lambda a: a.order)
    refs = {f"R{i}": a.ref for i, a in enumerate(selected, 1)}
    return dict(refs=refs, rejected=sorted(rejected, key=_key))


def _wire(x):
    """Detach outputs and keep integral-valued quantities as JSON integers."""
    if isinstance(x, dict):
        return {k: _wire(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [_wire(v) for v in x]
    if isinstance(x, float) and x.is_integer() and abs(x) < 1e21:
        return int(x)
    return x


def evaluate_payload(data):
    """Evaluate scene evidence without external I/O or side effects."""
    if isinstance(data, list):
        return [_wire(_evaluate(f)) for f in data]
    if data.get("exhaustive"):
        return [_decision({k: bool(index & (1 << i)) for i, k in enumerate(_BITS)})
                for index in range(1 << len(_BITS))]
    if data.get("initial") and isinstance(data.get("candidates"), list):
        return _wire(_initial(data))
    if data.get("relocation"):
        return _wire(_relocation(data))
    return _wire(_evaluate(data))
