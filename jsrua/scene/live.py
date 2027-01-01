"""Episode-scoped scene computation between real RoboTwin primitive calls."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
from secrets import token_hex
from time import perf_counter

from jsrua.perception.windows import (
    NAME, calibrated_depth, capture, check_windows, evidence, separating_sites, vector,
)
from jsrua.planning.choice import ReviewRule, compare_scenes, number, preview_offer, propose_menu
from jsrua.planning.relations import NeedObservation, resolve
from jsrua.scene.bindings import bind, measure
from jsrua.runtime.feedback import History, endpoint_history, motion_feedback, observed_transition, repeated_move
from jsrua.runtime.javascript import StageRejected, javascript
from jsrua.runtime.receipts import measured_miss, planned_count, retained_record, same_pose


def source_id(text):
    if type(text) != str or not text.strip() or len(text.encode()) > 49152:
        raise ValueError("invalid inline JS")
    return sha256(text.encode()).hexdigest()


def validate(result):
    nodes, values = result["nodes"], result["readout"]
    if type(nodes) != dict or not 1 <= len(nodes) <= 32:
        raise ValueError("component count")
    for name, node in nodes.items():
        if not NAME.fullmatch(name) or set(node) != {"matrix", "parent", "site", "bounds"}:
            raise ValueError("component fields")
        if type(node["site"]) != bool:
            raise ValueError("invalid site")
        m = vector(node["matrix"], (16,))
        if m[3::4].tolist() != [0, 0, 0, 1]:
            raise ValueError("non-affine transform")
        if node["bounds"] is not None:
            lo, hi = vector(node["bounds"], (2, 3))
            if (lo > hi).any():
                raise ValueError("inverted local bounds")
        parent, seen = node["parent"], {name}
        while parent is not None:
            if parent not in nodes or parent in seen:
                raise ValueError("unknown or cyclic parent")
            seen.add(parent)
            parent = nodes[parent]["parent"]
    if (type(values) != dict or not 1 <= len(values) <= 24 or
            any(not NAME.fullmatch(k) or not (v is None or number(v)) for k, v in values.items())):
        raise ValueError("invalid readout")
    if result["memory"] is not None and type(result["memory"]) != dict:
        raise ValueError("expected memory object or null")
    if len(json.dumps(result["memory"], allow_nan=False)) > 8192:
        raise ValueError("memory budget")


def current_branch(history, candidate, crops):
    """Share the actual past. A competing interpretation cannot append an event."""
    row = history.records[-1]
    primary = row["state"]["nodes"]
    nodes, values = candidate["nodes"], candidate["readout"]
    if nodes.keys() != primary.keys() or values.keys() != history.observations[-1].keys():
        raise ValueError("competing scenes require aligned identities and readouts")
    state = dict(row["state"], nodes=nodes, evidence=evidence(nodes, crops))
    if "tracking" in row["state"]:
        state["tracking"] = candidate["tracking"]
    return History((*history.observations[:-1], values),
                   (*history.records[:-1], dict(row, state=state)))


def observe(run, crops, known=frozenset()):
    # The JS worker creates a new context. Never send command, memory or arm state.
    output = run("observe", crops)
    pixels, clipped, values = {}, [], output
    if type(output) is dict and type(output.get("effects")) is dict:
        if set(output) - {"effects","pixels","clipped","anchors"}:
            raise ValueError("unknown observer output")
        values = output["effects"]
        pixels = output.get("pixels", {})
        clipped = output.get("clipped", [])
        if (type(pixels) is not dict or type(clipped) is not list or
                not set(pixels) <= set(values) or not set(clipped) <= set(values)):
            raise ValueError("invalid measurement support")
        for key, spec in pixels.items():
            if (type(spec) is not list or len(spec)!=2 or spec[0] not in crops
                    or spec[1] not in ("row","col")):
                raise ValueError("invalid pixel reference")
            crop = crops[spec[0]]
            axis = int(spec[1]=="col")
            start = crop["rc"][axis]
            size = len(crop["rgb"][0]) if axis else len(crop["rgb"])
            if values[key] is not None and not start <= values[key] <= start+size-1:
                raise ValueError("observation outside crop")
    if (type(values) is not dict or not 1 <= len(values) <= 6 or
            any(not NAME.fullmatch(k) or not (v is None or number(v)) for k,v in values.items())):
        raise ValueError("observe must return 1-6 scalar effects")
    requested = output.get("anchors", {}) if "effects" in output else {}
    return values, pixels, clipped, measure(run, crops, requested, known)


def prediction_ranges(pixels, current, following):
    ranges = {}
    for k,(name,axis) in pixels.items():
        if name not in following or current[name][0] != following[name][0]:
            raise ValueError("pixel measurement needs the same camera")
        i = 1 if axis == "row" else 2
        start = following[name][i]
        ranges[k] = [[start,start+following[name][i+2]-1]]
    return ranges


def with_check(history, views):
    row = history.records[-1]
    state = dict(row["state"], evidence={**row["state"]["evidence"], **views})
    return History(history.observations, (*history.records[:-1], dict(row, state=state)))


class LiveScene:
    """One policy, one mutable scene. Branches share data, never an actuator."""
    def __init__(self, robot, log, mode="program", *, review=ReviewRule()):
        if mode not in ("program", "graph", "snapshot"):
            raise ValueError("unsupported representation")
        self.robot, self.log, self.mode = robot, log, mode
        self.review, self.queries = review, 0
        self.source = self.policy = self.identity = None
        self.revision = 0
        self.attempt = 0
        self.pending = self.history = None
        self.memory, self.nodes = None, {}
        self.anchor_names = frozenset()
        self.ready = False
        self.status = "uninitialized"
        self.last_error = None
        self.incoming = self.forecast = self.origin = None
        self.paused = False
        self.restarted = False
        self.rejected = None
        self.branches = ()
        self.checks = None
        self.previous_review = None
        self.stage = None
        self.comparison = None
        self.interrupted = None
        self.recent = []
        self.look_step = None
        self._capture = self._prior_crops = self.observation_effect = None

    def begin(self):
        self.recent.clear()
        self.rejected = None
        self.restarted = False
        self.observation_effect = None
        self.paused = False
        self.pending = None
        self.stage = None

    def _state(self):
        state = self.robot.state()
        if state.truncated or state.terminated:
            raise ValueError("episode ended")
        return state

    def _current(self):
        if (self.paused or not self.ready or
                self.history.records[-1]["idx"] != self._state().step):
            self.pending = None
            raise ValueError("current scene required")

    def reconstruct(self, source, windows, policy, memory=None, *, check_camera=None):
        self.pending, self.ready, self.status = None, False, "needs_build"
        identity = (source_id(source), source_id(policy))
        if self.paused:
            raise ValueError("inspect primitive feedback first")
        if not self.identity or identity[0] != self.identity[0] or memory is not None:
            # JS treats {} as truthy. Only the author can initialize an absent state.
            seed = deepcopy(memory)
            if seed is not None and (type(seed) != dict or len(json.dumps(seed, allow_nan=False)) > 8192):
                raise ValueError("invalid seed")
            if not self.identity or identity[0] != self.identity[0]:
                self.history, self.nodes, self.incoming = None, {}, None
                self.anchor_names = frozenset()
                self.forecast = self.origin = self.previous_review = None
                self.comparison = None
            elif self.origin is not None:
                self.origin = (self.origin[0], seed, *self.origin[2:])
            self.memory = seed
        self.identity = identity
        self.stage = "crop specification or pixel budget"
        self.windows = deepcopy(check_windows(windows, check_camera))
        self.check_camera = check_camera
        self.source, self.policy = source, policy
        self._refresh(self._state())
        return self.components()

    @contextmanager
    def _evaluate(self, source, kind):
        try:
            with javascript(source, kind) as run:
                yield run
        except StageRejected as exc:
            self.stage = str(exc)
            raise

    def _refresh(self, state, *, stopped_frame=None):
        started = perf_counter()
        self.ready, self.pending, self.status = False, None, "needs_build"
        self.stage = "crop coordinates or camera"
        frame = stopped_frame if stopped_frame is not None else capture(self.robot, state, self.windows)
        # A same-frame edit replaces an observation, never advances the estimator twice.
        origin = (state.step, self.memory, self.nodes, self.incoming, self.forecast)
        if self.origin and self.origin[0] == state.step:
            origin = self.origin
        incoming = origin[3]
        frame["action"] = incoming
        frame["previousReview"] = self.previous_review
        past, rows = (), ()
        if self.history:
            prev = self.history.records[-1]
            if state.step == prev["idx"]:
                past, rows = self.history.observations[:-1], self.history.records[:-1]
            elif state.step == prev["idx"] + 1 and incoming is not None:
                past, rows = self.history.observations[-3:], self.history.records[-3:]
        history, result, windows = self._build(frame, origin, past, rows, self.windows, self.comparison)
        if self.mode == "snapshot":
            self.source = None
        record, values = history.records[-1], history.observations[-1]
        if stopped_frame is not None:
            measured = record["state"]
            if (measured["clipped"] or measured["effects"] != self.interrupted["observed"]
                    or any(v is None for v in measured["effects"].values())):
                raise ValueError("unconfirmed stop observation")
        transition = record["state"]["last_transition"]
        error = record["state"]["forecast_error"]
        branches = [current_branch(history, candidate, frame["crops"])
                    for candidate in result["alternatives"]]
        self._prior_crops = None
        if self._capture and incoming and rows and not branches and self.source:
            step, sources, layout, crops = self._capture
            if step + 1 == state.step and sources == self.identity and layout == self.windows:
                self._prior_crops = crops
        self._capture = (state.step, self.identity, self.windows, frame["crops"]) if not branches else None
        self.log(dict(op="js_build", step=state.step, mode=self.mode, sources=self.identity, feedback_version=3,
                      after_miss=stopped_frame is not None,
                      elapsed_s=perf_counter()-started,
                      revision=self.revision+1, windows=self.windows, check_camera=self.check_camera, readout=values,
                      record=record, error=error, next_windows=windows,
                      alternatives=[dict(record=b.records[-1], readout=b.observations[-1])
                                    for b in branches]))
        self.branches, self.checks = (history, *branches), None
        self.origin, self.comparison = origin, transition
        self.history, self.revision = history, self.revision + 1
        self.anchor_names = frozenset(record["state"].get("tracking", {}).get("anchors", {}))
        self.windows, self.nodes, self.memory = windows, deepcopy(result["nodes"]), result["memory"]
        for name,local in result.get("localNodes", {}).items():
            self.nodes[name].pop("matrix")
            self.nodes[name]["local"] = local
        self.last_error, self.incoming, self.forecast = error, None, None
        self.ready, self.status = True, "ready"
        self.stage = None

    def _build(self, frame, origin, past, rows, layout, transition):
        """Evaluate the supplied frame without committing memory or issuing motion."""
        step, memory, nodes, incoming, predictions = origin
        kind = "graph" if self.mode == "graph" else "scene"
        self.stage = "source compilation or observe(crops)"
        with self._evaluate(self.source, kind) as run:
            effects, pixels, clipped, anchors = observe(run, frame["crops"], self.anchor_names)
            frame["effects"] = effects
            frame["clipped"] = clipped
            frame["anchors"] = anchors
            measurement = dict(arms=frame["arms"], effects=effects, clipped=clipped, pixels=pixels)
            if incoming and rows and predictions and (not transition or transition["step"] != step):
                transition = observed_transition(step, incoming, predictions, rows[-1]["state"], measurement)
            # Reframing can improve a state estimate, never rewrite a scored prediction.
            frame["last_transition"] = transition
            self.stage = "build, component fields or readout"
            result = run("build", frame, memory, nodes)
        for branch in (result, *result["alternatives"]):
            validate(branch)
            if anchors:
                branch["tracking"] = bind(branch["nodes"], anchors)
        windows = check_windows(result.get("windows", layout), self.check_camera)
        views = evidence(result["nodes"], frame["crops"])
        values = result["readout"]
        error = transition["error"] if transition else {}
        endpoints = endpoint_history(rows[-1]["state"]["endpoints"] if rows else {}, transition)
        public = dict(**measurement, nodes=result["nodes"], evidence=views, endpoints=endpoints,
                      interrupted=self.interrupted, last_transition=transition, forecast_error=error,
                      pixel_ranges=prediction_ranges(pixels, layout, windows))
        if anchors:
            public["tracking"] = result["tracking"]
        record = dict(idx=step, state=public, action=incoming)
        history = History((*past, values), (*rows, record))
        return history, result, windows

    def _observation_effect(self, decision):
        """Rebuild once with previous calibrated crops and the current pre-build memory."""
        if self._prior_crops is None:
            return None
        current = self.history.records[-1]["state"]
        frame = dict(step=decision.step, arms=current["arms"], action=self.origin[3],
                     previousReview=self.previous_review, crops=self._prior_crops)
        stage = self.stage
        try:
            held, result, _ = self._build(frame, self.origin, self.history.observations[:-1],
                                          self.history.records[:-1], self._capture[2], None)
            if result["alternatives"]:
                return None
            with self._evaluate(self.policy, "policy") as evaluate:
                _, vote, stop = preview_offer(held, self.recent, evaluate, self.check_camera)
        except (ValueError, TypeError, KeyError, IndexError, ArithmeticError):
            # Previous images can be outside the domain of a current-frame estimator.
            # A failed comparison is never evidence of an unchanged command.
            return dict(step=decision.step, status="unavailable")
        finally:
            self.stage = stage
        old = held.records[-1]["state"]
        changed = sorted(k for k in current["effects"].keys() | old["effects"].keys()
                         if k not in current["effects"] or k not in old["effects"]
                         or current["effects"][k] != old["effects"][k])
        report = dict(step=decision.step, status="compared", changed_effects=changed,
                      nodes_changed=current["nodes"] != old["nodes"], prior_stop=stop,
                      command_fields=None)
        if "tracking" in current or "tracking" in old:
            now = current.get("tracking", {}).get("anchors", {})
            then = old.get("tracking", {}).get("anchors", {})
            report["changed_anchors"] = sorted(
                k for k in now.keys() | then.keys()
                if now.get(k, {}).get("xyz") != then.get(k, {}).get("xyz"))
        if stop is None:
            a, b = decision.action, vote.action
            report["command_fields"] = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
            if "xyz" in a and "xyz" in b and a["arm"] == b["arm"]:
                report["delta_m"] = [x-y for x,y in zip(a["xyz"], b["xyz"])]
        return report

    def summary(self):
        return dict(mode=self.mode, revision=self.revision, status=self.status,
                    extra_views=self.queries,
                    step=self.history.records[-1]["idx"] if self.ready else None,
                    error=self.last_error if self.ready else None,
                    last_transition=self.comparison, interrupted=self.interrupted, check=self.stage,
                    observation_effect=self.observation_effect)

    def components(self):
        self._current()
        return deepcopy(dict(self.summary(), **self.history.records[-1]["state"],
                             readout=self.history.observations[-1], windows=self.windows,
                             checks=self.checks, alternatives=[
                                 dict(**b.records[-1]["state"], readout=b.observations[-1])
                                 for b in self.branches[1:]]))

    def _check_view(self, choices):
        if self.checks is None:
            step = self.history.records[-1]["idx"]
            self.queries += 1
            check = calibrated_depth(self.robot, self.check_camera, step)
            self.checks = [evidence(b.records[-1]["state"]["nodes"], {"check": check})
                           for b in self.branches]
        pairs = separating_sites(self.checks, choices)
        if any(not pair["sites"] for pair in pairs):
            return None, pairs
        return [with_check(h, v) for h, v in zip(self.branches, self.checks)], pairs

    def _pause(self, reason, windows=None):
        step = self.history.records[-1]["idx"]
        if windows is not None:
            check_windows(windows, self.check_camera)
            if (self.look_step == step or self.source is None or
                    (self.review.budget is not None and self.queries >= self.review.budget)):
                reason = "review_required"
            else:
                self.look_step = step
                self.queries += 1
                self.windows = deepcopy(windows)
                self._refresh(self._state())
                reason = "reobserved"
        self.stage = reason
        result = dict(abstain=reason, step=step, revision=self.revision)
        self.log(dict(op="js_pause", attempt=self.attempt, sources=self.identity, **result))
        return result

    def propose(self):
        started = perf_counter()
        self.pending = None
        self._current()
        self.attempt += 1
        self.stage = "propose must reference a current node, with local offset instead of xyz"
        with self._evaluate(self.policy, "policy") as evaluate:
            intents, look, compare = propose_menu(self.branches, evaluate)
            if not intents:
                return self._pause("review_required", look)
            try:
                actions = [resolve(i, self.history.records[-1]["state"]) for i in intents]
            except NeedObservation as missing:
                return self._pause(str(missing))
            self.stage = "invalid forecast keys, scores or duplicate commands"
            votes, reason = compare_scenes(self.branches, evaluate, candidates=actions, compare=compare)
        initial = [d.selected for d in votes]
        pairs = []
        queried = self.check_camera is not None and (
            self.checks is not None or self.review.request(votes[0].step, reason, self.queries))
        before_check = perf_counter()
        if queried:
            self.log(dict(op="js_before_review", step=votes[0].step, revision=self.revision,
                          attempt=self.attempt,
                          rule=self.review.mode, reason=reason, cached=self.checks is not None,
                          sources=self.identity, votes=[asdict(d) for d in votes]))
            checked, pairs = self._check_view(initial)
            if checked is not None:
                with self._evaluate(self.policy, "policy") as evaluate:
                    updated, reason = compare_scenes(checked, evaluate, candidates=votes[0].candidates,
                                                     compare=compare)
                if updated[0].forecasts[0].keys() != votes[0].forecasts[0].keys():
                    raise ValueError("forecast fields changed during review")
                votes = updated
            elif reason == "disagreement":
                reason = "indistinguishable"
        decision = votes[0]
        if reason is None:
            try:
                if any(resolve(intents[decision.selected], h.records[-1]["state"]) != decision.action
                       for h in self.branches[1:]):
                    reason = "ambiguous_target"
            except NeedObservation:
                reason = "ambiguous_target"
        nominal = resolve(intents[decision.selected], self.history.records[-1]["state"], compensate=False)
        if reason is None and repeated_move(self.recent, decision.action, nominal):
            reason = "repeated_move"
        if reason is None and same_pose(self.rejected, decision.action, self.history.records[-1]["state"]["arms"]):
            reason = "rejected_pose"
        self.stage = reason
        reviewed_at = perf_counter()
        probe = reason is None and not queried and self._prior_crops is not None
        effect = self._observation_effect(decision) if probe else None
        comparison_s = perf_counter() - reviewed_at if probe else 0.
        self.observation_effect = effect
        result = dict(**asdict(decision), revision=self.revision, abstain=reason, nominal=nominal,
                      observation_effect=effect,
                      initial=initial, checks=self.checks if queried else None, separating=pairs,
                      intents=intents, basis="improvement" if compare else "relation" if len(intents)==1 else "forecast",
                      alternatives=[asdict(d) for d in votes[1:]])
        finished = perf_counter()
        self.log(dict(op="js_decision", sources=self.identity, attempt=self.attempt,
                      elapsed_s=finished-started, review_s=reviewed_at-before_check if queried else 0.,
                      comparison_s=comparison_s,
                      extra_views=self.queries, **result))
        if reason is None:
            ticket = token_hex(16)
            predictions = [v.forecasts[decision.selected] for v in votes]
            self.pending = ticket, decision, deepcopy(intents[decision.selected]), self.revision, predictions
            result["ticket"] = ticket
        return deepcopy(result)

    def _retain_unmoved(self, after, receipt):
        """Revalidate the exact input without treating a planner call as motion."""
        started = perf_counter()
        action = self.interrupted["action"]
        if (action["action"] != "move_to" or self.source is None or not self._capture
                or self.rejected or receipt.stop_reason != "plan_failed"
                or receipt.planned is not False or receipt.reached is not False
                or receipt.arm != action["arm"] or list(receipt.target_xyz) != action["xyz"]
                or receipt.waypoints != 0 or receipt.terminated or receipt.truncated
                or after.terminated or after.truncated or after.actions_left <= 0):
            return False
        step, sources, layout, crops = self._capture
        previous = self.history.records[-1]["state"]
        if step + 1 != after.step or sources != self.identity:
            return False
        try:
            frame = capture(self.robot, after, layout)
        except Exception:
            return False
        if frame["arms"] != previous["arms"] or frame["crops"] != crops:
            return False
        record = retained_record(previous, self.interrupted)
        values = self.history.observations[-1]
        self.log(dict(op="js_build", step=after.step, mode=self.mode, sources=sources,
                      feedback_version=3, after_miss=False, after_rejection=True,
                      elapsed_s=perf_counter()-started, revision=self.revision+1,
                      windows=layout, check_camera=self.check_camera, readout=values,
                      record=record, error={}, next_windows=self.windows, alternatives=[]))
        self.history = History((values,), (record,))
        self.branches, self.checks = (self.history,), None
        self.origin = (after.step, self.origin[1], self.origin[2], None, None)
        self._capture = (after.step, sources, layout, crops)
        self._prior_crops = self.observation_effect = self.previous_review = None
        self.rejected, self.last_error, self.stage = action, {}, None
        self.revision += 1
        self.ready, self.paused, self.status = True, False, "ready"
        return True

    def perform(self, ticket):
        from jsrua.backends.pyrua.program import dispatch_choice
        pending, self.pending = self.pending, None
        self._current()
        if not pending or type(ticket) != str or ticket != pending[0]:
            raise ValueError("no current decision")
        decision = pending[1]
        action = decision.action
        if pending[3] != self.revision or resolve(pending[2], self.history.records[-1]["state"]) != action:
            raise ValueError("stale relation")
        requested = action.get("steps", action.get("substeps"))
        state = self._state()
        if state.actions_left < requested:
            raise ValueError("insufficient action budget")
        # Invalidate before calling the backend, even when a caller catches an exception.
        self.ready, self.paused, self.status = False, True, "inspect_receipt"
        nominal = resolve(pending[2], self.history.records[-1]["state"], compensate=False)
        self.log(dict(op="js_dispatch", attempt=self.attempt, revision=self.revision, step=decision.step,
                      nominal=nominal, action=action, predicted=decision.forecasts[decision.selected]))
        receipt = dispatch_choice(self.robot, decision)
        after = self.robot.state()
        waypoints = getattr(receipt, "waypoints", None)
        planned = planned_count(action, waypoints)
        complete = (after.step == decision.step + 1 and receipt.arm == action["arm"]
                    and type(receipt.actions_used) is int and 0 < receipt.actions_used == planned
                    and receipt.stop_reason == "completed"
                    and after.take_action_cnt - state.take_action_cnt == planned
                    and not (after.terminated or after.truncated or receipt.terminated or receipt.truncated))
        restart = False
        if action["action"] in ("move_to","rotate_wrist"):
            target = action.get("xyz", list(state.arm(action["arm"]).eef_pos))
            full_path = complete and receipt.planned is True and list(receipt.target_xyz) == target
            complete = full_path and receipt.reached is True
            restart = (full_path and action["action"] == "move_to" and receipt.reached is False
                       and not self.restarted and self.source is not None and after.actions_left > 0
                       and measured_miss(target, list(after.arm(action["arm"]).eef_pos),
                                         getattr(receipt, "final_eef_pos", None),
                                         getattr(receipt, "final_dist_m", None)))
        else:
            complete = complete and receipt.target == action["val"]
        self.log(dict(op="js_receipt", attempt=self.attempt, step=after.step, complete=complete,
                      revision=self.revision, delta=after.take_action_cnt-state.take_action_cnt,
                      waypoints=waypoints, executed=receipt.actions_used, stop=receipt.stop_reason))
        stopped = None
        self.interrupted = None
        if complete:
            self.restarted = False
            self.rejected = None
            self.recent = [*self.recent[-1:], (action, nominal)]
            self.previous_review = (dict(step=decision.step, views=self.checks)
                                    if self.checks is not None else None)
            self.incoming = action
            self.forecast = pending[4]
            if self.source is not None:
                self._refresh(after)
            else:
                self.status = "needs_build"
            self.paused = False
        else:
            self.comparison = None
            if (after.step == state.step + 1 and not (after.terminated or after.truncated)
                    and receipt.actions_used > 0 and self.source is not None):
                # Observe the actual stop, without turning a partial move into a
                # successful transition or issuing another command on this ticket.
                try:
                    frame = capture(self.robot, after, self.windows)
                    with javascript(self.source, "graph" if self.mode == "graph" else "scene") as run:
                        stopped, _, clipped, _ = observe(run, frame["crops"], self.anchor_names)
                        for key in clipped:
                            stopped[key] = None
                except Exception:
                    stopped = None
            # Preserve evidence across a program boundary, without appending an
            # action edge to the next estimator or scoring the old forecast.
            side = action["arm"]
            endpoint = vector(after.arm(side).eef_pos, (3,)).tolist()
            previous = self.history.records[-1]["state"]
            movement = motion_feedback(action, previous["arms"], {side:dict(eef_pos=endpoint)})
            self.interrupted = dict(step=after.step, action=action, executed=receipt.actions_used,
                                    stop=receipt.stop_reason, movement=movement,
                                    before=previous["effects"], observed=stopped)
            self.log(dict(op="js_stop_observation", attempt=self.attempt, **self.interrupted))
            if (type(receipt.actions_used) is int and receipt.actions_used == 0
                    and state.take_action_cnt == after.take_action_cnt and self._retain_unmoved(after, receipt)):
                return dict(scene=self.summary(), receipt=receipt, stopped=None)
            self.stage = "inspect incomplete motion and reconstruct in a new program"
            self.history, self.memory, self.nodes = None, None, {}
            self.origin = self.forecast = self.incoming = None
            self._capture = self._prior_crops = None
            self.previous_review = None
            self.observation_effect = None
            if restart and stopped and all(v is not None for v in stopped.values()):
                # Cold start at the measured pose. Never advance a failed edge,
                # reuse a prediction, or actuate until a fresh offer is accepted.
                try:
                    self._refresh(after, stopped_frame=frame)
                except (ValueError, TypeError, ArithmeticError, IndexError, KeyError):
                    self.ready, self.status = False, "inspect_receipt"
                    self.stage = "reconstruction failed after missed endpoint"
                else:
                    # Readiness belongs to the new observation. The miss remains
                    # explicit in the native receipt and state.interrupted.
                    self.restarted, self.paused = True, False
        return dict(scene=self.summary(), receipt=receipt, stopped=stopped)
