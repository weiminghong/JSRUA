# JSRUA

JSRUA is a Python scene and control layer for PyRUA-Lean Program mode.
A single model-authored `run(robo)` program can register objects, inspect
RGB-D observations, and choose robot actions. The integration targets Astra
with no VLA and no training. JavaScript is not in the execution path.

See [architecture and isolation](docs/architecture.md) for the migration
map and supported API. Import `toolkit` from `jsrua.agent.session` on the
trusted host. Program execution requires Linux and libseccomp.so.2. Supply
inline source. The isolated worker cannot open files or import local helpers.

## Write a scene program

In `run(robo)`, use Python to construct a [scene program](SCENE_PROGRAM.md).
The example below takes two pixels selected from the current head image.
It returns a preview without moving. The reference is a measured site.
Its height provides no guarantee of obstacle clearance.

```python
def preview(robo, item_pixel, reference_pixel, arm):
    s = robo.scene
    p = s.program()
    item = p.object("item", views={"head": item_pixel})
    ref = p.object("reference", views={"head": reference_pixel}, role="goal")
    p.relate("higher", "above", item, ref)
    p.prepare("stage", item, arm, above=ref, height=.08)
    graph = s.compile(p)
    if not graph["ready"]:
        return graph
    return graph, s.propose("stage")
```

Use `p.part(name, parent, views=...)` for real parts. Use `p.use(name)` to
include a live binding in a new program without resubmitting stale pixels.
For a conditional action, pass `requires=["higher"]` to `p.prepare`. A false
or unknown condition prevents a motion preview. A preview may still offer
a same-object site edit. A measured reference above the target increases
the requested preparation height by the difference in z.

Inspect the offer before calling `s.perform(offer, allow_look=True)`. This
can request one noncontact primitive or make a site edit. Read
`s.components()` to inspect observed sites, hypothesized solids, conditions,
recipe versions and recomputed nodes. Re-propose after any change.
Run `python -B -m unittest tests.unit.test_scene_program` for asset-free graph tests.
With the external calibration, WorldRUA and Blender installed, run
`python -B -m unittest tests.integration.test_scene_blender` to compile a synthetic scene
through the real depth worker.

## What changes after an observation?

Suppose a wrist view loses the originally selected pixel. The object can
still have a visible surface. The controller checks which samples are
consistent across views and whether another track could own them. If a
different point passes the checks, it can update the inspection reference
under the same object ID. This edit issues no motion and grants no contact.
A new proposal must be checked before execution.

- `jsrua/agent/session.py` exposes the persistent scene and the program guide.
- `jsrua/perception/surfaces.py` tracks partial surface support. Hidden extent remains unknown.
- `jsrua/revision/policy.py` validates a replacement site and reports which assumptions
  to revisit after feedback. A lateral estimate depends on a proposed plane.
- `jsrua/planning/motionplan.py` and `jsrua/planning/decisions.py` rank views and open-hand preparations,
  then recheck the selected proposal against the current scene. One advance
  can request at most one noncontact motion. Closing requires separate checks.
- `jsrua/backends/blender/depth.py` passes numeric geometry to a fixed Blender worker for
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
python -B -m unittest -v tests.integration.test_public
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
