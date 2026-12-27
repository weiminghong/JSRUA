"""Executable scene declarations and incremental, observation-bound action recipes.

Astra runs ordinary Python once. Only data produced by the builder survives.
No user function or actuator is called by graph evaluation.
"""
from copy import deepcopy
import math
import re


def _name(value):
    if type(value) is not str or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,63}', value):
        raise ValueError('expected a component name')
    return value


def _number(v):
    if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
        raise ValueError('expected a finite nonnegative distance in metres')
    return float(v)


class Program:
    """One frame-bound set of Python declarations. Names are stable references."""
    def __init__(self, step, revision):
        self.frame = step, revision
        self.nodes = {}
        self.relations = {}
        self.actions = {}

    def _put(self, group, name, value):
        _name(name)
        if name in self.nodes or name in self.relations or name in self.actions:
            raise ValueError('duplicate declaration: ' + name)
        group[name] = deepcopy(value)
        return name

    def use(self, name):
        """Include an existing measured component without reusing its old pixels."""
        return self._put(self.nodes, name, None)

    def object(self, name, *, views, role='object', shape='surface',
               position=None, size=None, rotation=None):
        return self._put(self.nodes, name, dict(views=views, role=role, shape=shape,
                         position=position, size=size, rotation=rotation, parent=None))

    def part(self, name, parent, *, views, shape='surface', position=None,
             size=None, rotation=None):
        return self._put(self.nodes, name, dict(views=views, role='part', shape=shape,
                         position=position, size=size, rotation=rotation, parent=_name(parent)))

    def relate(self, name, kind, a, b, *, margin=0.):
        """above and near compare sites. inside tests a site against a solid hypothesis."""
        if kind not in ('above', 'near', 'inside') or a == b:
            raise ValueError('expected above, near or inside on distinct components')
        return self._put(self.relations, name, dict(kind=kind, a=_name(a), b=_name(b),
                                                   margin=_number(margin)))

    def prepare(self, name, target, arm, *, height=.08, above=None, requires=()):
        if arm not in ('left', 'right') or not _number(height):
            raise ValueError('choose a hand and a positive height')
        if type(requires) not in (list, tuple):
            raise ValueError('requires must list relation names')
        return self._put(self.actions, name, dict(target=_name(target), arm=arm,
                         height=float(height), above=None if above is None else _name(above),
                         requires=[_name(k) for k in requires]))

    def validate(self, live):
        if not self.nodes:
            raise ValueError('empty scene')
        for spec in self.nodes.values():
            if spec is not None and spec['role'] == 'part' and not spec.get('parent'):
                raise ValueError('declare a part with its parent')
        for name, spec in self.nodes.items():
            if spec is None and name not in live:
                raise ValueError('unknown binding: ' + name)
            seen = set()
            while name is not None:
                if name in seen or name not in self.nodes:
                    raise ValueError('declare each ancestor once, without cycles')
                seen.add(name)
                node = self.nodes[name] or live.get(name)
                if not node:
                    raise ValueError('missing component: ' + name)
                name = node.get('parent')
        for r in self.relations.values():
            if not {r['a'], r['b']} <= self.nodes.keys():
                raise ValueError('undeclared relation endpoint')
        for action in self.actions.values():
            if (action['target'] not in self.nodes or
                    action['above'] is not None and action['above'] not in self.nodes or
                    not set(action['requires']) <= self.relations.keys()):
                raise ValueError('undeclared action input')
            target = action['target']
            if (self.nodes[target] or live[target])['role'] not in ('object', 'part'):
                raise ValueError('prepare needs an object or part')


def install(s, program):
    m = s._m
    if type(program) is not Program or program.frame != (m.st.step, s._revision):
        raise ValueError('rebuild declarations on the current frame')
    if s._draft or m.st.terminated or m.st.truncated:
        raise ValueError('resolve pending edits or ended episode')
    p = deepcopy(program)
    p.validate(s._live)
    for name, spec in p.nodes.items():
        if spec is None and (s._stale(name) or not m.labels.get(name)):
            raise ValueError('cannot reuse an unresolved binding')
    try:
        for name, spec in p.nodes.items():
            if spec is not None:
                s.add(name, **spec)
                if name in m.labels:
                    s._draft[name]['require_uid'] = m.labels[name]
        if s._draft:
            result = s.check()
            if not result['ready']:
                return result
    except Exception:
        if s._draft:
            s.discard()
        raise
    # Store symbolic declarations and explicit identities, never a saved motion.
    s._graph = Graph(p, s, getattr(s._graph, 'generation', 0) + 1)
    s._recipe_offer = s._advance_offer = None
    m._write(dict(op='program_compiled', step=m.st.step, generation=s._graph.generation,
                  bindings=deepcopy(s._graph.ids), relations=p.relations, actions=p.actions))
    return dict(ready=True, **s.components())


def _component(s, name, uid):
    m = s._m
    spec = s._live.get(name, {})
    track = m.mem.get(uid) or {}
    bound = bool(uid and m.labels.get(name) == uid and not s._stale(name) and name in s._live)
    fresh = (bound and not s._draft and not m.st.terminated and not m.st.truncated
             and getattr(m, '_measurement_step', m.st.step) == m.st.step
             and m.mem._step == m.st.step)
    loc = s.where(name) if fresh else {}
    survey = s.surface(name) if fresh else {}
    point = loc.get('xyz') if loc.get('xyz_kind') == 'surface_estimate' else None
    solid = loc.get('geometry_hypothesis')
    return dict(uid=uid, bound=bound, parent=spec.get('parent'), role=spec.get('role'),
                shape=spec.get('shape'), current_measurement=bool(fresh),
                captured_step=spec.get('step'), pixels=deepcopy(spec.get('views', {})),
                state=track.get('state') if bound else 'unbound',
                version=track.get('version'), site_m=point,
                samples=survey.get('samples', 0), support=survey.get('support', 'unknown'),
                observed_views=survey.get('views', []), paired=survey.get('point_paired', False),
                surface_estimate={k:survey[k] for k in ('center_m','span_m','normal','axis')
                                  if survey.get(k) is not None},
                site_source='rgbd' if point is not None else 'unknown',
                carried_estimate=survey.get('carried'),
                solid_hypothesis=({k: solid[k] for k in ('shape','position','size','rotation')}
                                  if solid else None), contact_authorized=False)


def _relation(r, a, b):
    x, y = a['site_m'], b['site_m']
    margin = r['margin']
    value = None
    source = 'measured_sites'
    if r['kind'] == 'inside':
        source = 'site_in_hypothesized_volume'
        solid = b['solid_hypothesis']
        if x is not None and solid and y is not None:
            from scipy.spatial.transform import Rotation
            p = abs(Rotation.from_quat(solid['rotation']).inv().apply(
                [i-j for i,j in zip(x, solid['position'])]))
            half = [v/2 - margin for v in solid['size']]
            if solid['shape'] == 'sphere':
                value = math.hypot(*p) <= half[0]
            elif solid['shape'] == 'cylinder':
                value = bool(math.hypot(*p[:2]) <= half[0] and p[2] <= half[2])
            else:
                value = all(i <= j for i,j in zip(p, half))
    elif x is not None and y is not None:
        value = bool(x[2] > y[2] + margin if r['kind']=='above' else math.dist(x,y) <= margin)
    return dict(**r, value=value, source=source, contact_authorized=False)


class Graph:
    def __init__(self, program, scene, generation):
        self.generation = generation
        self.ids = {name: scene._m.labels[name] for name in program.nodes}
        self.relations = program.relations
        self.actions = program.actions
        self.keys = {}
        self.values = {}
        self.versions = {}
        self.pending = set()

    def _derive(self, name, inputs, calculate, changed):
        if self.keys.get(name) != inputs:
            self.values[name] = calculate()
            self.keys[name] = deepcopy(inputs)
            self.versions[name] = self.versions.get(name, 0) + 1
            changed.append(name)
            self.pending.add(name)
        return self.values[name]

    def refresh(self, s):
        nodes = {n: _component(s,n,uid) for n,uid in self.ids.items()}
        changed, relations, actions = [], {}, {}
        # A rebound parent invalidates its descendants, even at identical pixels.
        for node in nodes.values():
            parent = node['parent']
            while parent:
                if not nodes[parent]['bound']:
                    node.update(bound=False, site_m=None, site_source='unknown', samples=0,
                                current_measurement=False, carried_estimate=None,
                                surface_estimate={}, observed_views=[], state='unbound',
                                solid_hypothesis=None, support='unknown', paired=False)
                parent = nodes[parent]['parent']
        for name, r in self.relations.items():
            a, b = nodes[r['a']], nodes[r['b']]
            inputs = (a['site_m'], b['site_m'], b['solid_hypothesis'] if r['kind']=='inside' else None)
            relations[name] = self._derive(name, inputs, lambda: _relation(r,a,b), changed)
        for name, recipe in self.actions.items():
            target, ref = recipe['target'], recipe['above']
            t = nodes[target]
            z = nodes[ref]['site_m'] if ref else None
            gates = {k: relations[k]['value'] for k in recipe['requires']}
            inputs = (t['bound'], t['state'], t['current_measurement'], t['site_m'],
                      t['support'], t['paired'], t['surface_estimate'],
                      z[2] if z is not None else None, gates)
            def evaluate():
                h = recipe['height']
                if not t['bound']:
                    status = 'identity_review'
                elif not t['current_measurement']:
                    status = 'missing_evidence'
                elif t['state'] in ('held','pending','released'):
                    status = 'attachment_review'
                elif t['site_m'] is None:
                    status = 'site_review'
                elif (ref and z is None) or any(v is None for v in gates.values()):
                    status = 'missing_evidence'
                elif not all(gates.values()):
                    status = 'condition_false'
                else:
                    status = 'preview'
                    if ref:
                        h += max(0., z[2] - t['site_m'][2])
                return dict(**recipe, status=status, clearance_m=h if status=='preview' else None,
                            conditions=gates, contact_authorized=False)
            actions[name] = self._derive(name, inputs, evaluate, changed)
        return deepcopy(dict(generation=self.generation, revision=s._revision, step=s._m.st.step,
                             components=nodes, relations=relations, actions=actions,
                             recomputed=changed, versions=self.versions))

    def feedback(self, s):
        """Summarize changes since the last Program boundary, including in-call edits."""
        graph = self.refresh(s)
        return dict(generation=self.generation, recomputed=sorted(self.pending),
                    actions={k:dict(target=v['target'], arm=v['arm'], status=v['status'],
                                    height=v['clearance_m'], conditions=v['conditions'])
                             for k,v in graph['actions'].items()},
                    api='s.propose(action_name)' if self.actions else 's.components()')


def propose(s, name):
    graph = s.components()
    action = graph['actions'][name]
    status = action['status']
    target = action['target']
    s._recipe_offer = s._advance_offer = None
    if status not in ('preview', 'site_review'):
        return dict(action=name, next='review', reason=status, conditions=action['conditions'])
    plan = s.decide(target, action['arm'], height=action['clearance_m'] or action['height'])
    if status == 'site_review' and plan['proposal']['kind'] != 'reanchor':
        s._advance_offer = None
        return dict(action=name, next='review', reason='inspect target', target=target)
    offer = dict(action=name, generation=graph['generation'], version=graph['versions'][name],
                 plan=plan, next=plan['proposal']['kind'])
    s._recipe_offer = deepcopy(offer)
    return offer


def perform(s, offer, allow_look, steps):
    import jsrua.planning.decisions as decisions
    saved = s._recipe_offer
    s._recipe_offer = None
    reject = dict(next='review', reason='refresh the authored action', primitive_requests=0,
                  contact_authorized=False, completed=False)
    if not saved or type(offer) is not dict or not decisions._same(saved, offer):
        return reject
    name = saved['action']
    graph = s.components()
    if (graph['generation'] != saved['generation'] or
            graph['versions'][name] != saved['version']):
        return reject
    # advance rechecks the entire physical scene, even for unchanged recipes.
    result = s.advance(saved['plan'], allow_look=allow_look, steps=steps)
    result.pop('current', None)
    result['recipe'] = s.components()['actions'][name]
    return result
