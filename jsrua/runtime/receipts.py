"""Filter replay edges by execution evidence, independently of task outcome.

Receipts belong to the evaluator. Never append them to the policy history.
A break ends an uninterrupted run, even if the next image looks identical.
"""
from collections.abc import Mapping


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
