# JSRUA

JSRUA is a Python scene and control layer for PyRUA-Lean Program mode.
A single model-authored `run(robo)` program can register objects, inspect
RGB-D observations, and choose robot actions. The integration targets Astra
with no VLA and no training. JavaScript is not in the execution path.

## What changes after an observation?

Suppose a wrist view loses the originally selected pixel. The object can
still have a visible surface. The controller checks which samples are
consistent across views and whether another track could own them. If a
different point passes the checks, it can update the inspection reference
under the same object ID. This edit issues no motion and grants no contact.
A new proposal must be checked before execution.

- `authored.py` exposes the persistent scene and the program guide.
- `surfaces.py` tracks partial surface support. Hidden extent remains unknown.
- `policy14.py` validates a replacement site and reports which assumptions
  to revisit after feedback. A lateral estimate depends on a proposed plane.
- `motionplan.py` and `decisions.py` rank views and open-hand preparations,
  then recheck the selected proposal against the current scene. One advance
  can request at most one noncontact motion. Closing requires separate checks.
- `depth_check.py` passes numeric geometry to a fixed Blender worker for
  depth comparisons. A rendered surface adds no independent observation.

## Offline check

Use Python 3.11 on Linux. Obtain the two external inputs in
[THIRD_PARTY.md](THIRD_PARTY.md) before importing the package.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export JSRUA_WORLDRUA=/path/to/WorldRUA
export JSRUA_ALOHA=/path/to/aloha-agilex
export CUDA_VISIBLE_DEVICES=''
python -B -m unittest -v test_public
```

The synthetic tests cover a lost anchor, a stale decision, an expired
measurement, and the limits of a single-view estimate. They use no model,
network, actuator, recorded episode or renderer. The calibration files
are read at import. To run geometry checks outside these tests, set
`JSRUA_BLENDER` to an absolute executable path with a working headless
Blender installation, including its shared libraries and scripts.

## Program interface

Inside an existing Program host, use a task-selected label, pixel and arm.
Pixels are [row, column] and world distances are in metres.

```python
def inspect(robo, label, pixel, arm):
    s = robo.scene
    s.add(label, views={"head": pixel})
    if not s.check()["ready"]:
        return None
    return s.surface(label), s.decide(label, arm)
```

This example stops before motion. Inspect the proposal and current evidence
before calling `s.advance`. Re-query after an edit or move. See `authored.GUIDE`
for the control sequence and stop conditions.

If the original pixel loses support, check the proposed replacement in RGB.
Refresh the proposal before editing the site. The edit does not move the arm.

```python
def refresh_site(s, name, height):
    proposal = s.decide(name, height=height)["proposal"]
    if proposal["kind"] == "reanchor":
        return s.reanchor(name, **proposal["measurement"])
    return None
```

After a measured open-hand move misses its target pose, the next menu
excludes that pose for the same arm, object, version and observation.
A change of scene revision expires the exclusion. Other candidates still
undergo the usual visibility, contact and path checks.

This repository contains the scene layer and synthetic checks. The external
Program host, model access, launch infrastructure, private replay records
and benchmark assets are excluded. Geometry proxies cannot certify physical
safety or task success. Feedback identifies dependencies to review. The
implementation can recompute a full menu and makes no minimal-recomputation
or performance guarantee.
