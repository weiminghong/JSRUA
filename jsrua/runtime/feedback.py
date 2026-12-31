"""Episode-local replay of policy measurements, forecasts, and commands.

Only the supplied prefix is exposed. Transitions are actual logged actions, never
the unexecuted alternatives. Both representations use the policy's own dynamics.
"""
from copy import deepcopy
from dataclasses import dataclass
import math

MODES = ('free', 'check', 'program', 'graph')


def motion_feedback(action, before, after):
    """Separate measured EEF displacement from target error and visual change."""
    side = action["arm"]
    a, b = before[side]["eef_pos"], after[side]["eef_pos"]
    delta = [y-x for x,y in zip(a,b)]
    error = ([y-x for x,y in zip(b,action["xyz"])] if "xyz" in action else None)
    return dict(arm=side, delta_m=delta, remaining_m=error)


def prediction_error(values, forecast, unavailable=()):
    """Signed measurement residuals. Unknowns do not count as zero error."""
    def valid(x):
        return type(x) in (int, float) and math.isfinite(x)
    return {k: (values[k] - v if k not in unavailable and valid(values.get(k)) and valid(v) else None)
            for k, v in (forecast or {}).items()}


def observed_transition(step, action, predictions, prior, current):
    """Compare all interpretations on one executed action and one camera observation."""
    before, after = prior["effects"], current["effects"]
    unavailable = set(prior["clipped"]) | set(current["clipped"])
    for key in prior["pixels"].keys() | current["pixels"].keys():
        if prior["pixels"].get(key) != current["pixels"].get(key):
            unavailable.add(key)

    def residual(p):
        return prediction_error(after, p, unavailable)

    primary, *alternatives = predictions
    return dict(step=step, action=action, before=before, observed=after,
                predicted=primary, error=residual(primary), change=residual(before),
                alternatives=[dict(predicted=p, error=residual(p)) for p in alternatives],
                movement=motion_feedback(action, prior["arms"], current["arms"]))


def endpoint_history(previous, transition):
    """Keep one measured endpoint per arm within the three visible action edges."""
    if not transition:
        return {}
    step = transition["step"]
    action = transition["action"]
    arm = action["arm"]
    result = {k: v for k, v in previous.items() if k != arm and 0 < step - v["step"] < 3}
    if action["action"] == "move_to":
        result[arm] = dict(step=step, **transition["movement"])
    return result


def repeated_move(recent, action, nominal):
    """Check both the scene goal and the actual backend command."""
    return (action["action"] == "move_to" and len(recent) >= 2 and
            (all(sent == action for sent, _ in recent[-2:]) or
             all(goal == nominal for _, goal in recent[-2:])))


@dataclass(frozen=True)
class History:
    observations: tuple
    records: tuple

    def __post_init__(self):
        if not self.records or len(self.records) != len(self.observations):
            raise ValueError('empty or misaligned history')
        start = self.records[0]['idx']
        for i, (values, row) in enumerate(zip(self.observations, self.records)):
            if row['idx'] != start + i:
                raise ValueError('noncontiguous history')
            if not isinstance(values, dict) or not all(
                type(k) is str and (v is None or
                (type(v) in (int, float, bool) and math.isfinite(v)))
                for k, v in values.items()
            ):
                raise ValueError('expected flat finite measurements')

    def graph(self):
        """Each measurement is a node. One directed event links two snapshots."""
        nodes, edges = {}, []
        for pos, (state, rec) in enumerate(zip(self.observations, self.records)):
            i = rec['idx']
            for key, value in state.items():
                nodes[i, key] = value
            if pos:
                edges.append((i - 1, i, deepcopy(rec['action'])))
        return TemporalGraph(nodes, tuple(edges), deepcopy(self.records[0]), {
            row['idx']: deepcopy(row['state']) for row in self.records})


@dataclass(frozen=True)
class TemporalGraph:
    nodes: dict
    edges: tuple
    start: dict
    states: dict

    def history(self, end):
        if end not in self.states:
            raise ValueError('outside history')
        records = [deepcopy(self.start)]
        for src, dst, action in self.edges:
            if dst > end:
                break
            if src != records[-1]['idx'] or dst != src + 1:
                raise ValueError('invalid edge')
            records.append(dict(idx=dst, state=self.states[dst], action=action))
        if records[-1]['idx'] != end:
            raise ValueError('missing edge')
        return ([{key: v for (time, key), v in self.nodes.items() if time == row['idx']}
                 for row in records], records)


def replay(history, proposed, mode, evaluate):
    """evaluate(function, H, A, u) runs a fresh isolated program each time.

    The graph evaluates the same transition on predecessor nodes. The caller
    chooses which evidence is delivered. No extra sensors or task constants.
    """
    if mode not in MODES:
        raise ValueError('unknown mode')
    graph = history.graph() if mode == 'graph' else None
    H, A = list(history.observations), list(history.records)

    def prefix(n):
        if graph is not None:
            return graph.history(A[n - 1]['idx'])
        return H[:n], A[:n]

    def run(name, h, a, u):
        return evaluate(name, *deepcopy((h, a, u)))

    h, a = prefix(len(H))
    result = {'choice': run('choose', h, a, proposed)}
    if mode == 'free':
        return result
    if len(h) > 1:
        result['unchanged_readout'] = run('choose', h[:-1] + [h[-2]], a, proposed)
    if mode == 'check':
        return result
    # Evaluate one-step predictions using only observations preceding each edge.
    steps = []
    for i in range(1, len(H)):
        h0, a0 = prefix(i)
        u = A[i]['action']
        forecast = run('predict', h0, a0, u)
        if not isinstance(forecast, dict):
            raise ValueError('invalid prediction')
        error = {k: v - forecast[k] for k, v in H[i].items()
                 if v is not None and forecast.get(k) is not None}
        steps.append({'from': A[i-1]['idx'], 'to': A[i]['idx'],
                      'forecast': forecast, 'error': error})
    result['candidate'] = run('predict', h, a, proposed)
    # The factual robot state stays fixed. Replace only the latest readout.
    if steps:
        estimate = {k: steps[-1]['forecast'].get(k) for k in h[-1]}
        result['forecast_readout'] = run('choose', h[:-1] + [estimate], a, proposed)
    if graph is None:
        result['trace'] = steps
    else:
        result['edges'] = [(x['from'], x['to']) for x in steps]
        keys = dict.fromkeys(k for x in steps for k in x['forecast'])
        result['nodes'] = {k: [[x['forecast'].get(k), x['error'].get(k)]
                               for x in steps] for k in keys}
    return result
