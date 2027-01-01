"""Filter replay edges by execution evidence, independently of task outcome.

Receipts belong to the evaluator. Never append them to the policy history.
A break ends an uninterrupted run, even if the next image looks identical.
"""
from collections.abc import Mapping
import math


def measured_miss(target, endpoint, reported, distance):
    """Match PyRUA's 10 mm reach test and verify the measured endpoint."""
    def xyz(v):
        return (isinstance(v, (tuple, list)) and len(v) == 3 and
                all(type(x) in (int, float) and math.isfinite(x) for x in v))
    return (xyz(target) and xyz(endpoint) and xyz(reported)
            and type(distance) in (int, float) and math.isfinite(distance)
            and distance > .01 and math.dist(target, endpoint) > .01
            and math.dist(reported, endpoint) <= 1e-6
            and abs(math.dist(target, reported) - distance) <= 1e-6)


def planned_count(command, waypoints):
    """RPent downsamples long paths but never pads short ones. Jaw steps are exact."""
    if command["action"] in ("move_to", "rotate_wrist"):
        if type(waypoints) is not int or not 0 <= waypoints <= command["substeps"]:
            raise ValueError("missing or inconsistent waypoint count")
        return waypoints
    if command["action"] not in ("set_gripper", "release") or waypoints is not None:
        raise ValueError("unexpected primitive receipt")
    return command["steps"]


def execution_kind(command, receipt):
    """Classify one logged command. Incomplete evidence is never a full move."""
    if not isinstance(command, Mapping) or not isinstance(receipt, Mapping):
        return "unknown"
    requested = receipt.get("requested_steps")
    executed = receipt.get("executed_steps")
    expected = command.get("substeps", command.get("steps"))
    if any(type(n) is not int for n in (expected, requested, executed)):
        return "unknown"
    if expected <= 0 or not 0 <= executed <= requested:
        return "unknown"
    if executed == 0 and receipt.get("completed") is False:
        return "unexecuted"
    if requested != expected or executed == 0:
        return "unknown"
    if receipt.get("plan_status") not in (None, "Success"):
        return "unknown"
    if executed < requested and receipt.get("completed") is False:
        return "partial"
    if executed == requested and receipt.get("completed") is True:
        return "complete"
    return "unknown"


def complete_runs(records):
    """Yield consecutive destination indices, without bridging invalid edges."""
    run = []
    last = None
    for row in records:
        index = row["step_idx"]
        if type(index) is not int or (last is not None and index <= last):
            raise ValueError("expected strictly increasing integer indices")
        ok = execution_kind(row.get("command"), row.get("result")) == "complete"
        if run and (not ok or index != last + 1):
            yield tuple(run)
            run = []
        if ok:
            run.append(index)
        last = index
    if run:
        yield tuple(run)


def matched_replay(history, proposed, receipts, evaluate):
    """Run all views on the same observed prefix. Never pass receipts to evaluate.

    The first observation is the anchor. Each subsequent receipt must correspond
    to the logged action leading into that observation. Callers provide only
    public state and actions in history, never raw simulator records.
    """
    from .feedback import MODES, replay

    edges = history.records[1:]
    if set(receipts) != {r["idx"] for r in edges}:
        raise ValueError("missing or out-of-window evidence")
    for row in edges:
        if execution_kind(row["action"], receipts[row["idx"]]) != "complete":
            raise ValueError("cannot score a full transition")
    results = {mode: replay(history, proposed, mode, evaluate) for mode in MODES}
    program, graph = results["program"], results["graph"]
    if any(v["choice"] != program["choice"] for v in results.values()):
        raise ValueError("inconsistent policy outputs")
    for field in ("unchanged_readout", "candidate", "forecast_readout"):
        if program.get(field) != graph.get(field):
            raise ValueError("inconsistent representations")
    if results["check"].get("unchanged_readout") != program.get("unchanged_readout"):
        raise ValueError("inconsistent intervention")
    for i, step in enumerate(program["trace"]):
        if graph["edges"][i] != (step["from"], step["to"]):
            raise ValueError("inconsistent action edge")
        for key in set(graph["nodes"]).union(step["forecast"]):
            if (key not in graph["nodes"] or graph["nodes"][key][i] !=
                    [step["forecast"].get(key), step["error"].get(key)]):
                raise ValueError("inconsistent forecast evidence")
    return results


def _check_vote(vote, menu, step, *, bound=False, reference=None):
    from jsrua.planning.choice import number
    scores = vote["scores"]
    if (vote["step"] != step or vote["candidates"] != menu or
            not (1 if bound else 2) <= len(menu) <= 4 or len(scores) != len(menu) or
            len(vote["forecasts"]) != len(menu) or not all(map(number, scores))):
        raise ValueError("inconsistent review inputs")
    pref = vote.get("preference")
    ref = vote.get("reference_score")
    if (reference is not None and not number(ref)) or (reference is None and ref is not None):
        raise ValueError("inconsistent reference score")
    if bound and (pref is not None or (len(menu)==1 and ref is None and scores[0] != 0)):
        raise ValueError("unexpected preference or relation score")
    if bound:
        forecasts = vote["forecasts"]
        for i, forecast in enumerate(forecasts):
            if (not isinstance(forecast, dict) or ((len(menu) > 1 or ref is not None) and not forecast)
                    or forecast.keys() != forecasts[0].keys()
                    or any(v is not None and not number(v) for v in forecast.values())
                    or any(forecast == forecasts[j] and scores[i] != scores[j] for j in range(i))):
                raise ValueError("inconsistent forecast scores")
            if ref is not None and (not forecast.keys() <= reference.keys() or
                    (all(reference[k] == v for k,v in forecast.items()) and scores[i] != ref)):
                raise ValueError("inconsistent persistence comparison")
    if pref is not None:
        if (len(pref) != len(menu) or not all(map(number,pref)) or len(set(scores)) != 1
                or any(p != vote["forecasts"][0] for p in vote["forecasts"])):
            raise ValueError("invalid tie resolution")
        scores = pref
    best = max(scores)
    if (type(vote["selected"]) is not int or vote["selected"] != scores.index(best)
            or vote["tied"] is not (scores.count(best) > 1)):
        raise ValueError("inconsistent review ranking")


def _legacy_transition(step, action, predicted, build, state):
    """Read-only reconstruction for frozen single-forecast records."""
    from .feedback import motion_feedback, prediction_error
    previous = build["record"]["state"]
    before, actual = previous["effects"], state["effects"]
    clipped = state["clipped"] if "next_windows" in build else ()
    unavailable = set(clipped).union(previous["clipped"]) if "next_windows" in build else ()
    transition = dict(step=step, before=before, predicted=predicted, observed=actual,
                      error=prediction_error(actual, predicted, clipped),
                      change=prediction_error(actual, before, unavailable))
    if "interrupted" in previous:
        transition["movement"] = motion_feedback(action, previous["arms"], state["arms"])
    if "next_windows" in build:
        transition["action"] = action
    return transition


def _verify_restart(build, row, receipt, call, interrupted):
    """A second decision in this program needs a new, unlinked observation."""
    from .feedback import motion_feedback
    cmd = interrupted["action"]
    state = row["record"]["state"]
    native = call.get("summary", {})
    step = build["step"] + 1
    if (build["mode"] not in ("graph", "program") or row["mode"] != build["mode"]
            or row["sources"] != build["sources"] or row["windows"] != build["next_windows"]
            or row["check_camera"] != build["check_camera"]
            or step != row["step"] or step != row["record"]["idx"] or step != receipt["step"]
            or row["record"]["action"] is not None or state["last_transition"] is not None
            or state["clipped"] or not state["effects"] or state["effects"] != interrupted["observed"]
            or any(v is None for v in state["effects"].values())
            or cmd["action"] != "move_to" or receipt["stop"] != "completed"
            or not 0 < receipt["executed"] == receipt["waypoints"]
            or native.get("plan_status") != "Success" or native.get("success") is not True
            or native.get("stop_reason") != "completed" or native.get("executed_steps") != receipt["executed"]
            or not measured_miss(cmd["xyz"], state["arms"][cmd["arm"]]["eef_pos"],
                                 native.get("final_eef_xyz"), native.get("final_dist_m"))
            or interrupted["movement"] != motion_feedback(
                cmd, build["record"]["state"]["arms"], state["arms"])):
        raise ValueError("unverified restart after missed endpoint")


def same_pose(rejected, command, arms):
    """A different path length or quaternion sign is not a different goal."""
    if not rejected or command["action"] != "move_to" or rejected["arm"] != command["arm"]:
        return False
    default = arms[command["arm"]]["eef_quat"]
    a, b = (c.get("quat", default) for c in (rejected, command))
    return (math.dist(rejected["xyz"], command["xyz"]) <= 1e-9
            and min(math.dist(a,b), math.dist(a,[-x for x in b])) <= 1e-9)


def retained_record(previous, interrupted):
    # No new action edge, endpoint, forecast score or estimator sample.
    state = dict(previous, interrupted=interrupted, last_transition=None,
                 forecast_error={}, endpoints={})
    return dict(idx=interrupted["step"], action=None, state=state)


def _verify_rejection(build, row, receipt, call, interrupted):
    from .feedback import motion_feedback
    cmd = interrupted["action"]
    previous = build["record"]["state"]
    native = call.get("summary", {})
    if (build["mode"] not in ("graph", "program") or build["alternatives"]
            or any(row[k] != build[k] for k in ("mode","sources","windows","next_windows",
                                               "check_camera","readout","alternatives"))
            or row["step"] != build["step"] + 1 or row["step"] != receipt["step"]
            or row["record"] != retained_record(previous, interrupted)
            or interrupted["movement"] != motion_feedback(cmd, previous["arms"], previous["arms"])
            or cmd["action"] != "move_to" or receipt["stop"] != "plan_failed"
            or receipt["executed"] != 0 or receipt["waypoints"] != 0
            or native.get("plan_status") != "Fail" or native.get("success") is not False
            or native.get("stop_reason") != "plan_failed"
            or type(native.get("executed_steps")) is not int or native["executed_steps"] != 0):
        raise ValueError("unverified planning rejection")
    return cmd


def audit_scene_actions(events, ledger):
    """Join host reviews to the full native ledger, never to truncated MCP feedback.

    A changed primary preference says nothing about counterfactual task success.
    A call without a complete transition is reported separately.
    """
    from .feedback import endpoint_history, observed_transition, repeated_move
    from jsrua.scene.bindings import verify_bindings
    from jsrua.planning.choice import command_echo, exceeds_reference
    from jsrua.planning.relations import NeedObservation, resolve, forecast_issue
    motions = iter(row for row in ledger if row["stateful"])
    recent = []
    summary = []
    prior = decision = active = None
    revision = last = 0
    build = expected = stop = interrupted = bound = None
    held = None
    rejected = None
    restarted = False
    for row in events:
        op = row["op"]
        if held and op not in ("js_stop_observation", "js_build", "js_program"):
            raise ValueError("motion before stop review")
        if op == "js_program":
            recent.clear()
            decision = None
            held, restarted = None, False
            rejected = None
        elif op == "js_build":
            if active or prior or row["revision"] != revision + 1:
                raise ValueError("incomplete transition or revision gap")
            if stop or row["record"]["state"].get("interrupted") != interrupted:
                raise ValueError("stop evidence mismatch")
            if (expected is not None and bound and build["mode"] != "snapshot"
                    and build["sources"][0] != row["sources"][0]):
                raise ValueError("missing post-action observation")
            version = row.get("feedback_version", 1)
            if (version not in (1, 2, 3) or (version >= 2 and "next_windows" not in row)
                    or (build and version != build.get("feedback_version", 1))):
                raise ValueError("unexpected feedback protocol")
            state = row["record"]["state"]
            if build and ("after_miss" in build) != ("after_miss" in row):
                raise ValueError("changed restart protocol")
            rejection = row.get("after_rejection", False)
            if (type(rejection) is not bool or rejection and (not held or rejected or version != 3)
                    or row.get("after_miss", False) is not (held is not None and not rejection)):
                raise ValueError("missing or unexpected restart")
            if rejection:
                rejected = _verify_rejection(build, row, held, call, interrupted)
                held = None
            elif held is not None:
                if restarted or version != 3:
                    raise ValueError("consecutive or unsupported restart")
                _verify_restart(build, row, held, call, interrupted)
                held, restarted = None, True
            same_source = build and build["sources"][0] == row["sources"][0]
            verify_bindings(state)
            anchors = state.get("tracking", {}).get("anchors", {})
            if same_source:
                previous_graph = build["record"]["state"].get("tracking", {})
                if not previous_graph.get("anchors", {}).keys() <= anchors.keys():
                    raise ValueError("lost anchor identity")
            if expected is not None and same_source:
                step, action, predictions = expected
                if version == 3 and action["action"] == "move_to":
                    native = call.get("summary", {}).get("final_eef_xyz")
                    if native is not None:
                        endpoint = state["arms"][action["arm"]]["eef_pos"]
                        if not math.dist(native, endpoint) <= 1e-6:
                            raise ValueError("endpoint differs from native measurement")
                if version >= 2:
                    transition = observed_transition(step, action, predictions, build["record"]["state"], state)
                else:
                    transition = _legacy_transition(step, action, predictions[0], build, state)
                error = transition["error"]
                if (step != row["step"] or row["record"]["idx"] != step
                        or row["record"]["action"] != action or row["error"] != error
                        or state["forecast_error"] != error or state["last_transition"] != transition):
                    raise ValueError("forecast observation mismatch")
            elif version >= 2:
                same_frame = same_source and build["step"] == row["step"]
                frozen = build["record"]["state"]["last_transition"] if same_frame else None
                error = frozen["error"] if frozen else {}
                if state["last_transition"] != frozen or row["error"] != error or state["forecast_error"] != error:
                    raise ValueError("altered transition without a motion")
            if version == 3:
                previous = build["record"]["state"]["endpoints"] if same_source else {}
                endpoints = endpoint_history(previous, state["last_transition"])
                if state.get("endpoints") != endpoints:
                    raise ValueError("unverified endpoint history")
            elif "endpoints" in state:
                raise ValueError("unexpected endpoint history")
            if version >= 2:
                for alternate in row["alternatives"]:
                    other = alternate["record"]["state"]
                    verify_bindings(other)
                    if other.get("tracking", {}).get("anchors", {}) != anchors:
                        raise ValueError("alternative changed anchor measurements")
                    if other.get("endpoints") != state.get("endpoints"):
                        raise ValueError("alternative changed endpoint history")
                    if any(other[k] != state[k] for k in ("effects", "pixels", "clipped", "arms",
                                                          "forecast_error", "last_transition")):
                        raise ValueError("alternative changed observed evidence")
            expected = stop = None
            revision, build = row["revision"], row
            if bound is not None and bound != ("next_windows" in build):
                raise ValueError("scene protocol changed mid-episode")
            bound = "next_windows" in build
            if bound != ("pixel_ranges" in build["record"]["state"]):
                raise ValueError("scene evidence missing")
            if bound:
                from jsrua.scene.live import prediction_ranges
                state = build["record"]["state"]
                if prediction_ranges(state["pixels"], build["windows"], build["next_windows"]) != state["pixel_ranges"]:
                    raise ValueError("inconsistent measurement extent")
            prior = decision = None
        elif op == "js_pause":
            if (not build or active or prior or row["attempt"] <= last or row["revision"] != revision
                    or row["step"] != build["step"] or row["sources"] != build["sources"]):
                raise ValueError("invalid observation pause")
            last, decision = row["attempt"], None
        elif op == "js_before_review":
            if prior or active:
                raise ValueError("review without closing the previous choice")
            prior = row
        elif op == "js_decision":
            if (active or not build or row["attempt"] <= last or row["revision"] != revision
                    or row["step"] != build["step"] or row["sources"] != build["sources"]
                    or len(row["initial"]) != len(build["alternatives"]) + 1
                    or len(row["initial"]) != len(row["alternatives"]) + 1
                    or (prior is None) != (row["checks"] is None)):
                raise ValueError("out of order decision")
            last = row["attempt"]
            reference = None
            if bound:
                intents = row.get("intents")
                if row.get("basis") == "improvement":
                    reference = build["record"]["state"]["effects"]
                if (not isinstance(intents,list) or
                        (reference is None and row.get("basis") != ("relation" if len(intents)==1 else "forecast"))):
                    raise ValueError("missing intent")
                try:
                    resolved = [resolve(i,build["record"]["state"]) for i in intents]
                except NeedObservation as exc:
                    raise ValueError("unsupported intent") from exc
                if list(row["candidates"]) != resolved:
                    raise ValueError("scene target mismatch")
            for vote in (row, *row["alternatives"]):
                _check_vote(vote, row["candidates"], row["step"], bound=bound, reference=reference)
            if version == 3 and row.get("nominal") != resolve(
                    intents[row["selected"]], build["record"]["state"], compensate=False):
                raise ValueError("nominal target mismatch")
            if row["checks"] is not None:
                from jsrua.perception.windows import separating_sites
                for vote in prior["votes"]:
                    _check_vote(vote, row["candidates"], row["step"], bound=bound, reference=reference)
                if (not prior or prior["attempt"] != last or prior["step"] != row["step"]
                        or prior["revision"] != revision or prior["sources"] != row["sources"]
                        or len(row["checks"]) != len(row["initial"])
                        or separating_sites(row["checks"], row["initial"]) != row["separating"]
                        or [v["selected"] for v in prior["votes"]] != row["initial"]):
                    raise ValueError("unmatched review or changed menu")
            elif row["initial"] != [v["selected"] for v in (row, *row["alternatives"])]:
                raise ValueError("preference changed without a review")
            prior, decision = None, row
        elif op == "js_dispatch":
            if (not decision or decision["abstain"] is not None or row["revision"] != revision
                    or row["step"] != decision["step"] or row["attempt"] != last):
                raise ValueError("unapproved dispatch")
            i = decision["selected"]
            cmd = decision["candidates"][i]
            nominal = decision["nominal"] if version == 3 else cmd
            if version == 3 and row.get("nominal") != nominal:
                raise ValueError("dispatched nominal target mismatch")
            if bound:
                try:
                    for branch in build["alternatives"]:
                        if resolve(decision["intents"][i], branch["record"]["state"]) != cmd:
                            raise ValueError("ambiguous target")
                except NeedObservation as exc:
                    raise ValueError("unverified scene hypothesis") from exc
                for vote in (decision, *decision["alternatives"]):
                    ref = vote.get("reference_score")
                    if ref is not None and not exceeds_reference(vote["scores"][i], ref):
                        raise ValueError("dispatch without predicted improvement")
                    if (forecast_issue(build["record"]["state"], vote["forecasts"]) or
                            (len(decision["candidates"])>1 and not all(vote["forecasts"]))):
                        raise ValueError("unsupported visual prediction")
            if "effects" in build["record"]["state"]:
                if rejected and same_pose(rejected, cmd, build["record"]["state"]["arms"]):
                    raise ValueError("repeated rejected pose")
                if "interrupted" in build["record"]["state"] and repeated_move(recent, cmd, nominal):
                    raise ValueError("repeated move without review")
                observed = build["record"]["state"]["effects"]
                for vote in (decision, *decision["alternatives"]):
                    if (command_echo(vote["candidates"], vote["forecasts"]) or
                            any(v is None or observed.get(k) is None
                                for p in vote["forecasts"] for k,v in p.items())):
                        raise ValueError("unverified forecast")
            if (cmd != row["action"] or decision["forecasts"][i] != row["predicted"] or
                    (len(set(decision["initial"])) > 1 and
                     (not decision["checks"] or not decision["separating"] or
                      any(not p["sites"] for p in decision["separating"]))) or
                    any(v["tied"] or v["selected"] != i
                        for v in [decision, *decision["alternatives"]])):
                raise ValueError("selection mismatch")
            call = next(motions, None)
            if (not call or not call["ok"] or call.get("error") or
                    call["tool"] != cmd["action"] or
                    call["kwargs"] != {k:v for k,v in cmd.items() if k != "action"}):
                raise ValueError("native command mismatch")
            active, decision = (decision, call, cmd), None
        elif op == "js_receipt":
            if not active or row["attempt"] != last or row["revision"] != revision:
                raise ValueError("unmatched receipt")
            offer, call, cmd = active
            if "effects" in build["record"]["state"]:
                interrupted = None
                if row["complete"]:
                    restarted = False
                    rejected = None
                    recent = [*recent[-1:],(cmd, nominal)]
                    expected = (row["step"], cmd, [v["forecasts"][offer["selected"]]
                                                  for v in (offer, *offer["alternatives"])])
                elif "interrupted" in build["record"]["state"] or row["executed"] > 0:
                    stop = (last, row["step"], row["stop"])
                    if "after_miss" in build:
                        held = row
            count = row["executed"]
            requested = planned_count(cmd, row["waypoints"])
            if (type(count) != int or not 0 <= count <= requested or
                    type(row["delta"]) is not int or type(call["env_steps"]) is not int or
                    count != call["env_steps"] or count != row["delta"] or
                    (row["complete"] and (not count or row["step"] != offer["step"] + 1 or
                     row["stop"] != "completed" or count != requested))):
                raise ValueError("native step mismatch")
            summary.append(dict(step=offer["step"], command=cmd, complete=row["complete"],
                                planned=requested, executed=count, extra_views=offer["extra_views"],
                                reviewed=offer["checks"] is not None,
                                changed_primary=offer["initial"][0] != offer["selected"]))
            active = None
        elif op == "js_stop_observation":
            if not stop or stop[:2] != (row["attempt"], row["step"]):
                raise ValueError("unmatched stop observation")
            if "interrupted" in build["record"]["state"]:
                interrupted = {k:v for k,v in row.items() if k not in ("op","attempt")}
                if (row["action"] != cmd or row["executed"] != count or row["stop"] != stop[2]
                        or row["before"] != build["record"]["state"]["effects"]
                        or (not count and row["observed"] is not None)):
                    raise ValueError("invalid stop evidence")
            stop = None
    if expected is not None and bound and build["mode"] != "snapshot":
        raise ValueError("missing post-action observation")
    if active or prior or stop or next(motions, None) is not None:
        raise ValueError("missing receipt or unaccounted motion")
    return summary
