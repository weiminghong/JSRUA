# Scene and control contract

The inline Python entry is `run(robo)`. Inside it, set `s = robo.scene`.
Use the JS strings and regions authored for the current scene.

```python
s.reconstruct(source, windows, policy, check_camera=optional_view)
current = s.components()
offer = s.propose()
if "ticket" in offer:
    result = s.perform(offer["ticket"])
```

The ticket is necessary but does not oblige the caller to act. Inspect the
selected command, receipt and updated scene. A stopped or partial primitive
requires feedback review. Do not execute an old ticket or assume a successful
grasp. The commands target a simulator.

## Data entering the scene

- `windows` maps short names to `[camera,row,column,height,width]`. Use head,
  left_wrist or right_wrist. Up to eight crops and 8192 total pixels. Reserve
  the name `check`. A check camera is excluded from all build crops.
- Define `observe(crops)` in the scene source. It receives only camera crops
  in a fresh context and returns 1–6 named scalar visual measurements of the
  object or interaction. Use null for unknowns. The host repeats the same
  measurement after motion and passes the result to build as `frame.effects`.
- `build(frame,memory,previousNodes)` receives the current step, actual arm
  poses and gripper commands, incoming command if known and named crops. Each
  crop has RGB bytes, optical-axis depth in metres or null, origin rc, camera
  intrinsics K and world-to-camera CV extrinsics E. `unproject(crop,r,c)`
  returns a THREE.Vector3 at a local pixel or null. For a landmark matched
  across cameras, `fitSite([[crop,row,col],...])` fits a point to 2–3 optical
  rays and reports pixel reprojection errors and distances to each ray.
  It returns null on degenerate geometry. Good conditioning cannot establish
  object identity. `frame.previousReview` carries the prior pre-action check
  with its step index after a completed motion. It is historical evidence.
- Construct any synchronous Three.js hierarchy. Give components stable names.
  Set `userData.site=true` only on origins intended as visible surface sites.
  Return `{root,readout,memory,windows,alternatives}`. Only root and readout
  are required. The JS worker walks the object tree and extracts up to 32
  named components, including parents, column-major world transforms, local
  mesh bounds and site flags. Shapes, links and inferred identity are hypotheses.
- The graph condition returns `nodes` in place of root. Each node has
  `{parent,matrix,bounds,site}` where parent and bounds can be null.
  It can edit previousNodes and run arbitrary JS with the same math functions.
  A detached Object3D, a world xyz array or a record with xyz in place of
  matrix is normalized to the same format. Nested Object3D trees are rejected.
- Readouts are 1–24 named scalar estimates or null. Memory is a JSON object
  bounded to 8192 serialized characters. Optional windows apply to the next
  observation. Rebuilding the same step starts from the pre-frame memory.
  Changing the scene source starts a new history. A new seed replaces memory
  without dropping the measured history for unchanged source.
- Up to two alternatives may supply matching nodes or roots and readouts.
  They must use the same component IDs and readout names. They share the
  factual prefix and never advance it. Only the primary build can write memory.

## Data entering control

A separate JS source defines `propose(h,alternatives)`, `predict(h,a)` and
`value(h,p)`. Each stage starts in a fresh JS context. The history h contains
up to four aligned measurements and records. A record has idx, incoming action
and state with arms, nodes, evidence and primary forecast errors. The proposal
stage can inspect the additional interpretations as an array of {readout,state}.

Propose 2–4 distinct commands. Allowed forms are `move_to` with arm, xyz,
optional quat and substeps, and `set_gripper` with arm, val and steps. Use world
EEF coordinates in metres, quaternion wxyz and 1–50 native steps. A gripper
command of 0 closes and 1 opens. Forecast the next values of a common subset
of keys from `h.effects`, the observer history. Higher finite utility wins.
Identical forecasts share a score. Only when all predictions are identical
may `prefer(h,a)` rank commands separately. Such choices are logged as
preference. Missing evidence, unresolved ties, exact varying command copies
and disagreement withhold a ticket. A transformed command or constant observer
can still be uninformative. Compare predictions with persistence and inspect
the actual images before claiming object tracking or contact.

The latest `state.last_transition` contains its step, before, predicted,
observed, error and change. Only the dispatched candidate gets measured.
Movement reports actual EEF displacement and the remaining target offset in
metres. Two consecutive completed identical moves in one run require review
before a third identical request. The host never substitutes its own action.
An interrupted move may return a separate stopped observation. It consumes
the ticket and requires a new program. The next build exposes the attempt as
`state.interrupted`, separate from the history of completed motions. No
intermediate servo feedback is implied.

By default, a strict disagreement triggers an optional reserved camera query
at the same time index. Each pair with different preferred commands needs
a common site consistent with depth in one branch and predicted in free
space in the other. The controller sees `state.evidence["id/check"]` with
expected_m, observed_m and residual_m, then scores the same commands again.
Residual is observed minus expected axial depth. Foreground occlusion does not
demonstrate motion, object identity or grasp. The host attaches no task labels.

The host consumes a ticket before dispatch and rechecks the episode step,
budget and command. The next observation can advance history only after a
consistent full receipt. For a Cartesian move, substeps caps the number of
waypoints. Even a shorter native plan must reach the target and execute every
planned waypoint. The action counter and native ledger must agree. Gripper
steps remain exact. Snapshot mode discards the scene source after each
build and needs resubmission. Source reuse in program mode does not preserve a
mutable JS heap. Each invocation re-executes the build on bounded input.

The three scene conditions allow state, RGB, depth, camera metadata, show,
the pinned guide and the four scene methods. They expose no direct motion or
world-map callback. Base keeps the native motion calls and no scene extension.
Keep untrusted code out of the host. Only Linux uses the production transport.
