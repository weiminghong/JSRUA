# JSRUA

JSRUA is a research harness for a single coding agent in PyRUA-Lean Program
mode with No-VLA. The agent writes a local Three.js scene and a separate
decision program. Python carries the inline tool call. The host resolves
motion relative to current scene components, compares forecasts when there
are competing commands, and refreshes the scene after each complete primitive.
The programmable graph gets the same control and measurement tools.
It requires no task-specific training.

**Research question.** When a scene admits several interpretations, can the
agent spend additional perception only on differences that change the next
command? The benefit of keeping executable geometry over a programmable graph
is an open question. See [design and scope](docs/architecture.md) and the
[program contract](SCENE_PROGRAM.md).

## Host integration

Use a fresh robot and a fresh factory per episode. The host chooses
`mode="base"`, `"graph"`, `"snapshot"` or `"program"` before creating the toolkit.

```python
from jsrua.agent.session import toolkit, episode_prompt
from pyrualean.arms import ArmToolkit

factory = toolkit(ArmToolkit, episode_log_path, mode="program")
tools = factory(robo, arm="program", workspace=current_workspace)
prompt = episode_prompt(tools, task_card, current_camera_files, budget_s=budget_s)
```

Use this prompt once. It preserves the upstream scoring instructions, task
card and operating guidance, excluding bullets tied to unavailable APIs.
Only `run_program` and `finish` are exposed. The external launcher must switch
to this factory and prompt together. It must not assume a calibrated pipeline
attribute, a Python scene builder, or a second copy of the guide. Pin the JS
worker and extraction script alongside Python and dependency manifests.
Task assets, launcher and model transport are not distributed here.

## Dependencies

Use a Linux virtual environment with libseccomp.so.2 and the upstream PyRUA-Lean
source on the host. Install the minimal public scene dependencies in the same
environment as the host Python. Workers use isolated imports. npm supplies
Three.js. No Node process executes generated source.

```bash
python -m pip install 'numpy>=1.26' 'Pillow>=10' quickjs-ng==0.18.0.2
npm ci --ignore-scripts --no-audit --no-fund
export CUDA_VISIBLE_DEVICES=''
python -B -m unittest tests.unit.test_live tests.integration.test_live_tool
```

The fixtures use generated pixels, fixed scripts and a synthetic actuator.
On Windows they replace the Linux transport with trusted fixtures. Production
refuses to execute policies there. These checks cannot demonstrate autonomous
model behavior, physical safety, task success or a representation advantage.

To check action counts with the upstream RoboTwin primitives, point
`RPENT_ROOT` at a trusted RPent checkout and include it in `PYTHONPATH`.
Run `python -B -m unittest tests.integration.test_native_path`. This test drives
the upstream path sampler, joint command loop and PyRUA ledger with a synthetic
path planner and environment. It checks short paths, downsampling, failed plans,
gripper interpolation and early stops during both movement and closure.
On Windows the test loads the primitive module directly, substituting only the
unused server and model imports. No external robot or model is called.

The calibrated geometry library remains available for separate offline checks
through `jsrua.scene.registration`. It requires the external resources in
[THIRD_PARTY.md](THIRD_PARTY.md) and the additional packages in
`requirements.txt`. Its Python builder, Blender and dense geometry are
outside the live JS controller. Never resume a frozen batch with changed source.
