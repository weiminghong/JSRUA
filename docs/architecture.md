# One Program entry point

The supported import is `from jsrua.agent.session import toolkit`. Wrap a fresh
PyRUA-Lean Program class once for each episode. Use Program mode with no VLA.
The host supplies the user task, current calibrated images and an episode log.
Do not give the policy a host object, a replay directory or an API client.

## Call flow

Formerly the host loaded authored.py, which called agent9.py and a mixture
of numbered planning modules. An older toolkit could also be constructed
from agent9.py. The scene extension passed generated Python to the in-process
Program executor. There is now one toolkit. A new revision edits that toolkit
in place. Git records the earlier source.

```text
trusted host
  session.toolkit -> PyRUA Program adapter -> runtime.program.execute
    isolated worker: run(robo) -> JSON request
    trusted parent: explicit per-episode callback
      scene.program -> scene compiler -> components / observations
      scene.propose -> planning -> revision checks
      scene.perform -> validate current offer -> control -> calibrated adapter
      robot.* -> existing native primitive and submit checks
    current measurement / result -> worker -> bounded output
  session -> current episode feedback
```

The host keeps object identities and pending proposals. A builder is scoped to
one program. Compiling consumes its handle. A changed observation can invalidate
a proposal. Re-propose against the updated measurement. Missing depth stays
unknown. The optional Blender subprocess receives numeric geometry only.
It never runs generated source. Graph checks do not establish a good grasp.
Native commands do not automatically use the scene planner.

## Module ownership

| Former files | Current location and responsibility |
| --- | --- |
| authored, agent9, workflow | agent/session, store, workflow. Episode state and feedback |
| scene_program, scene9, compiler9, entity10 | scene. Declarations, state and compilation |
| association10, visibility10, surfaces, fit, sections10, sight10, line10 | perception. Observation association and local geometry |
| memory9, evidence13 | memory. Tracks and support |
| grasp10, grasp13 | planning/front_layer and candidates. Both computations have callers |
| decision10, decisions, motionplan, path9, alternatives, geometry8, approach10, placement10, reach10, viewpoint10 | planning. Candidate generation and motion checks |
| policy14, feedback10, focus13, reobserve10, refine13 | revision. Feedback and new measurements |
| coupling10 | control. Relative motion evidence |
| depth_check, depth_worker | backends/blender. Numeric validation |
| binding7 | Calibrated RGB-D, kinematics and native path adapter |

Removed the old toolkit factories, transfer review wrapper, obsolete scene
attachment and their unused guard toolchain. No historical policy is imported
by the current package. Run historical audits outside the agent. Never resume
a frozen run with new source hashes.

## Isolation and compatibility

Linux with libseccomp.so.2 is required. Each invocation starts a fresh Python
interpreter with isolated imports, a small environment, closed inherited
descriptors and a temporary working directory. The trusted bootstrap loads
NumPy and installs a syscall allowlist before reading source. The worker
cannot open files, create sockets or start processes. It has no persistent
workspace files. Use inline code only. The parent validates method names and
dispatches JSON data. There is no fallback to in-process execution.

This is a restricted subset of PyRUA. File-based helpers, arbitrary imports,
native return-object methods and arbitrary Python callbacks are unsupported.
Timeouts bound worker I/O, not an already executing native primitive. The
host must enforce its own primitive limits. Only code and primitive arguments
needed for the current run should be supplied. Replay storage, model transport
and the integrity of host callbacks are outside the worker boundary. This
is an offline-tested implementation, not a security certification.

Both RoboTwin arms use the same inline Program contract. Apply
`inline_prompt` from `jsrua.backends.pyrua.contract` to the upstream prompt
before adding any scene instructions. The host must supply the pinned
RPent guide under the episode workspace. `robo.guide()` returns its verified
UTF-8 text on demand. The worker never receives a filesystem handle. No
guide path or file name can be selected by the policy. Only `code` is
accepted by `run_program`. This differs from the original file-based API.

The private loopback MCP fixture uses `tests/isolation/mcp_probe.py` to
place a fresh random marker outside the episode, check the prompt, tool
results and image bytes, and exercise denied paths and a linked file.
It also simulates an unavailable worker and checks that no action occurs.
These probes use a stationary test backend and never run in live episodes.
Passing the probes covers these specific channels, not all possible leaks.

Run `python -B -m unittest discover -s tests -t .` from the repository root
with the external dependencies in THIRD_PARTY.md. The tests use no model or
live robot. Linux-only isolation tests must run on Linux before deployment.

## Offline policy diagnostics

Use `jsrua.runtime.receipts.matched_replay` with a `feedback.History` of
public scalar measurements and sanitized records containing only `idx`,
`state` and the incoming `action`. The first record anchors the window.
Supply execution receipts separately, keyed by the following destination
indices. Use `complete_runs` to split logs at gaps, partial executions and
planning failures. A receipt confirms execution counts, not task success.
Never include evaluation state, outcomes or future observations in history.

The caller provides an isolated evaluator for `choose(H,A,u)` and
`predict(H,A,u)`. Both use earlier observations H, robot records A and
a candidate command u. Each call must start a fresh worker. The four returns
cover a decision, a stale-readout intervention, forecast residuals in time
order, and the same data indexed by measurement on a temporal graph. Pair
checks reject inconsistent decisions and numeric evidence. After any command
diverges from the log, score only individual proposals on original prefixes.

`contrast` instruments simple literal-Boolean helpers and selected XYZ
medians. Run instrumented source only in the isolated worker. Verify the
original readout, sensor names and row indices on the host before looking
up points. Compare two translations using a callback that returns Boolean
surface and empty-space masks. Occluded, conflicting and indeterminate
points abstain. This can test a predicted surface displacement, not identify
an object, prove a grasp or certify a safe action. These diagnostics are
separate from the live agent and introduce no additional robot tools.

## Candidate selection in simulation

The [RAP interfaces](https://github.com/maitrix-org/llm-reasoners/blob/main/reasoners/base.py)
separate action enumeration, world transitions and evaluation. The
[CLIPort evaluation loop](https://github.com/cliport/cliport/blob/master/cliport/eval.py)
commits one action before taking the next observation. This implementation
borrows those boundaries. It uses neither library, trained weights nor tree search.

1. Construct a new `ForecastEvaluator` for each model revision. Its four
   entry points run in the existing isolated worker. Only `measure` receives
   current RGB and XYZ arrays. Keep a bounded window of public observations
   and remeasure it if the source changes.
2. Pass the resulting `History` to `planning.choice.decide`. Program mode
   reads chronological measurements and records. Graph mode indexes the
   same observations by key and time and exposes incoming actions as edges.
   The first incoming action is preserved. A round trip checks equality.
3. The model proposes two to four primitives, predicts measured fields
   for each, and writes the scalar utility. Utility receives history and one
   forecast, without an action or candidate index. The host maximizes utility
   with a recorded first-index tie break. Equal forecasts share a score
   only within that decision. A field intervention restores its current
   value for every alternative, recording ties separately from reversals.
4. Call `dispatch_choice` only on the simulation host. It checks the current
   step before issuing the selected primitive. Discard the decision and
   read a new observation and execution receipt before choosing again.
   A planning failure is an attempted command with zero executed motion.

These are development interfaces for the same runtime. They do not modify
the frozen benchmark launcher or expose new MCP tools. Both modes allow
model-written Python. A difference between separately sampled programs
can reflect sampling or measurement changes. Replacing a forecast field
tests score sensitivity only, not whether another action would have succeeded.
