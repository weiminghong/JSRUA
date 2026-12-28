"""Read-only diagnostics for isolated numeric policies. Never execute generated
source on the host. Run returned probes through the same isolated worker.
"""
import ast
import numpy as np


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
