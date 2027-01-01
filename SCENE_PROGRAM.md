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

## From image evidence to a command

Both scene modes feed the same dynamic graph. The program supplies a Three.js
tree and the graph condition supplies records. Both supply an observer and a
policy. Only the constructor differs. Compare them under identical sensor,
action and model budgets. A comparison of these modes alone cannot establish
the value of measurement updates, which both modes share.

1. `observe(crops)` returns `{effects,anchors}`. Identify up to four visible
   landmarks by stable node name. Each value is `{view,rc,band,radius_m}` or
   null. Use integer crop-local [row,column], an optical depth tolerance in
   metres and a maximum world-space distance from the proposed node origin.
2. In a separate JS context the host measures a single local ray with median
   depth from a five-pixel cross. A depth jump larger than the band invalidates
   the point. Adding a unit world `normal` instead requests the visible planar
   center. The fit must remain inside the crop and agree within the band when
   repeated at 0.75 and 1.25 times the stated tolerance. This is a sensitivity
   check. The three fits share one observation.
3. `build` sees `frame.anchors[name].xyz` or a null position. Provide the
   proposed node and its named descendants even during occlusion. After
   extraction the host binds the origin to the measured position and shifts
   all descendants by the same translation. A separately measured descendant
   gets its own position if its ancestors remain valid. Rotations, scales and
   bounds still come from the author. No contact state is inferred.
4. A missing binding, a failed fit or an out-of-radius match blocks the
   dependent subtree. Unrelated nodes remain available. Names persist for
   the same source. Changing the source starts a new identity scope. The
   author is responsible for semantic correspondence. A plausible measurement
   on a different object can still be wrong.
5. `propose` sees the corrected graph and `state.tracking`. The resolver
   converts node-local offsets to current world goals. A move may supply
   `approach:{axis:[x,y,z],tolerance_m}`. When the controlled point lies
   outside this line tolerance, the requested translation removes the
   perpendicular error first. This constraint is evaluated before translation
   limits and does not certify the swept path. It never commands a second move.
6. The next observation rebuilds the graph before another ticket is issued.
   Keep the geometry of an imagined destination separate from a visible
   landmark. A program without anchors has no automatic measurement correction.

For offline checks, `jsrua.runtime.contrast.binding_effect` keeps the intent,
robot state and raw graph fixed. Pass the same calibrated crops as the logged
build. The function verifies that the measured coordinates agree and compares
the uncorrected and corrected command or reason for stopping. Setting
`intervention` marks a manual correspondence probe. Never attribute such a
probe to the original author or score the old trajectory after a divergence.
The separate live crop comparison reruns the policy and can reveal cases
where the policy cancels the correction.

The design draws on [DovSG's local scene updates](https://github.com/BJHYZJ/DovSG/blob/master/dovsg/controller.py#L1270-L1302)
and [ReKep's fresh observations and constraint checks](https://github.com/huangwl18/ReKep/blob/main/main.py#L101-L162).
Here the update uses local calibrated image regions and runs at primitive
boundaries. No external mapping, keypoint model or trajectory solver is required.

## Visible surface measurements

Both modes expose `surfaceFrame(crop,row,col,normal,band)` inside JS. The
author chooses a local seed pixel, a world normal and an optical depth
tolerance in metres. The seed depth sets the plane offset. Four-connected
pixels that agree with that plane are rectified by an inverse homography.
A minimum-area rectangle encloses the projected pixel centres. The return
value contains world arrays `center`, `shortAxis`, `longAxis`, ascending
`spans` in metres, the pixel count `count` and a crop-edge flag `clipped`.
Invalid or collinear support gives null. A plane through the camera is
singular. Near-square patches can swap axes. Axis signs are arbitrary.
Touching the image boundary, occlusion, disconnected support and a wrong
normal can all bias the fit. Vary the band or view to check sensitivity.
This measurement supplies no motion, task label, hidden extent or grasp test.

## Data entering the scene

- `windows` maps short names to `[camera,row,column,height,width]`. Use head,
  left_wrist or right_wrist. Up to eight crops and 8192 total pixels. Reserve
  the name `check`. A check camera is excluded from all build crops.
- Define `observe(crops)` in the scene source. It receives only camera crops
  in a fresh context and returns 1–6 named scalar visual measurements of the
  object or interaction. Use null for unknowns. The host repeats the same
  measurement after motion and passes the result to build as `frame.effects`.
  Alternatively return `{effects,pixels,clipped}`. Declare global pixel
  measurements with `pixels:{u:["view","col"]}` or the row equivalent.
  Mark unreliable keys in `clipped`. Their errors are unknown. The policy
  sees the next crop's coordinate ranges. `trackPixels(crop,accept)` returns
  the global centroid, count and boundary flag for pixels accepted by
  `accept(rgb,depth,r,c)`. `projectSite(crop,xyz)` returns local image
  coordinates, depth and an inside flag, or null behind the camera.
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
  For a child that follows its parent, use `{parent:"frame",local:[x,y,z]}`
  or a 16-number local transform. This form persists in previousNodes.
  The policy always receives the composed world matrix.
- Readouts are 1–24 named scalar estimates or null. Memory is null or a JSON object
  bounded to 8192 serialized characters. On a fresh start without a seed,
  including a source change or reset after interrupted motion, the first
  `build` receives `null` for memory. Initialize it in JS, e.g.
  `memory ??= {}`, before reading fields. To use the former empty-object
  convention, explicitly seed a new source with `memory={}`. An empty object
  returned by a build or an omitted output memory becomes `{}` on the next
  frame. Explicit output `null` clears memory. The host never retries with
  invented state. Optional windows apply to the next
  observation. Rebuilding the same step starts from the pre-frame memory.
  Changing the scene source starts a new history. A new seed replaces memory
  without dropping the measured history for unchanged source.
- Up to two alternatives may supply matching nodes or roots and readouts.
  They must use the same component IDs and readout names. They share the
  factual prefix and never advance it. Only the primary build can write memory.

## Data entering control

A separate JS source defines `propose(h,alternatives)` and, for comparisons,
`predict(h,a)` and `value(h,p)`. Each stage starts in a fresh JS context. The history h contains
up to four aligned measurements and records. A record has idx, incoming action
and state with arms, nodes, evidence and primary forecast errors. The proposal
stage can inspect the additional interpretations as an array of {readout,state}.

For one geometric goal, return one intent. For example, given an existing
component named `part` and a visual measurement named `u`:

```js
function propose(h) {
    return {action:"move_to", arm:"left", node:"part", offset:[0,0,0],
            requires:["u"], substeps:3}
}
```

The host transforms the local offset through the current part and converts
the TCP goal to world EEF coordinates using the measured tool offset and
optional target quaternion (wxyz). Use `tip:"eef"` for an EEF goal.
World xyz is rejected in intents. Optional `limit_m` caps EEF translation.
For both scene representations the resolver keeps the geometric EEF target
as `nominal` and supplies the backend command to prediction and execution.
Within the last three completed transitions, `state.endpoints` retains each
arm's latest move residual (sent target minus measured endpoint) and actual
travel. A later translation adds that residual, bounded by both the new
nominal travel and the previous measured travel, then reapplies `limit_m`.
It skips correction when rotating the tool would displace the tip more
than the nominal translation. A same-arm non-move invalidates the estimate.
Source replacement or an interruption clears the history. A reframe cannot
advance it. Both the command and the nominal goal are checked for repetition.
The native reach test is unchanged and uses the sent target. A bias reversal
can increase error at the intended site. Report the distances separately.

`solveLocal(initial,radius,cost)` searches a bounded 3D box for a low-cost
offset using the policy's cost. It returns {offset,value} without certifying
feasibility. Wrist rotation takes `rotate_wrist`, delta_yaw_deg and substeps.
`set_gripper` and `release` take val and steps. Use 1–50 steps or substeps.
The menu fills omitted fields using PyRUA defaults before recording the
intent and evaluating forecasts. Defaults are 25 substeps, 10 gripper steps
and val 1.0 for release only. Explicit invalid fields remain invalid.
All forms require arm and node. Omitting `requires` or passing `requires:[]`
requires every observed effect. A nonempty list selects specific keys.
The host removes an empty list before resolving and recording the intent.
Missing or clipped required effects block the command in both modes.
When a JS call throws, `scene_update.check` can report the stage and a
fixed error category. A script can throw deliberately. Treat the category
as a debugging hint only. It provides no observation or permission to move.
Optional `within_m` bounds the distance from TCP to the node and `tolerance_m`
requires a matching surface depth residual. Neither proves contact.

Return [] to pause or {look:windows} to request a new crop. A successful
reframe consumes one query at the same step. Propose again after reobserved.
At most one such reframe per step is available while source is installed.

For 2–4 distinct intents forecast a common nonempty subset of `h.effects`
for every resolved command. Higher finite utility wins. Identical forecasts
share a score. Missing or clipped required evidence, out-of-view pixel
predictions, tied winners, exact varying command copies and inconsistent
selected targets across scene interpretations withhold a ticket. A plain
single intent needs no prediction and never counts as a ranked comparison.

For an action that depends on a predicted improvement, `propose` can return
`{compare:[intent]}` or up to four intents inside the array. Supply both
`predict` and `value`. The worker scores the current observed values for the
same keys as the forecasts. Each scene interpretation must agree on a unique
winner that beats its own `reference_score` by more than eight units in
the last place at the larger score magnitude. Otherwise there is no ticket.
`no_predicted_gain` means that at least one interpretation failed the strict
comparison. A review repeats the comparison with its new evidence.
This reference only represents unchanged measurements. It is neither an
executed action nor a simulation of what the world would do while waiting.
It is inappropriate if preserving the measurements is the goal.
Record comparisons against persistence separately from action rankings.
After a complete move, compare the magnitude of `last_transition.error` to
that of `change` for each valid key in its own units. A smaller error beats
persistence on this observation. Missing values have no such interpretation.
A transformed command or constant observer
can still be uninformative. Compare predictions with persistence and inspect
the actual images before claiming object tracking or contact.

Before dispatch, a proposal can include `observation_effect`. A comparison
reuses the previous calibrated crops with the current arm state, action,
pre-build memory and program. The isolated runtime recomputes the readout,
motion residuals, nodes and decision. Only the current frame can yield a
ticket. The comparison cannot trigger camera reads, update memory or act.
It uses additional CPU time, recorded as `comparison_s`.

For `status="compared"`, inspect the step, changed effect keys, node change
flag, prior stop reason and exact command field differences. For moves of
the same arm, `delta_m` is current minus previous-image EEF target.
An unchanged command can be appropriate. An unavailable comparison or a
withheld prior command gives no command comparison. A program summary can
carry the last proposal's report, indexed by its pre-action step.
Only consecutive, single-interpretation observations with unchanged source
and crop layout are eligible. Reframing or an extra review skips the check.
The difference measures program sensitivity. It does not certify object
identity, correctness or a causal effect on task success.

Before it rebuilds the scene, `build` receives `frame.last_transition`.
It is null initially. The policy receives the same record through
`state.last_transition`. It contains step, action, before, predicted,
observed, error, change, alternatives and movement. Only the dispatched
candidate gets measured. The primary forecast and every entry in
`alternatives` (in the preceding build's order) concern this same command.
Each alternative has predicted and error. Compare signed residuals
(observed minus predicted) with change (observed minus before) per key.
Missing, clipped or relabelled pixel measurements have null residuals.
Reframing may update effects but cannot replace this first measurement.
The program owns any decision about which hypotheses to keep. Matching a
single observation does not establish an object's identity or contact mode.
Movement reports actual EEF displacement and the remaining target offset in
metres. Two consecutive completed identical moves in one run require review
before a third identical request. The host never substitutes its own action.
An interrupted move consumes its ticket. The next build exposes the attempt as
`state.interrupted`, separate from the history of completed motions. If a
planned translation executed every waypoint but missed the 10 mm reach
tolerance, the host checks the reported endpoint against the measured arm
and rebuilds from the same stopped image with fresh memory. Status
`ready` describes the scene. Check `receipt.reached` for the motion outcome.
Inspect the miss in `state.interrupted` and the new components before deciding
whether to request a fresh proposal. There is no automatic motion or score
for the interrupted forecast. A second consecutive miss in the program,
incomplete path, absent measurement or terminal state requires stopping.
The ledger records `after_miss` on the new build and checks the native receipt.

For a rejected `move_to` plan with zero waypoints and zero executed steps,
the host can revalidate a single interpretation by checking both arms and
recapturing the identical calibrated RGB-D crops. It retains the readout,
nodes and memory without advancing the estimator. It starts a fresh history
with `after_rejection` in the ledger, no motion edge and no prediction score.
The caller can request a different action. A second consecutive rejection
ends the program. Substep changes and quaternion sign flips do not change
the rejected pose. Every attempt consumes its normal primitive allowance.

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
Initial camera dimensions accompany the views. Calibration remains available
through `camera_meta`. A read-only program still consumes a full call.
Current sensor queries and conditional actions can share a program.
Keep untrusted code out of the host. Only Linux uses the production transport.
