# Dependencies and attribution

The live agent uses [Three.js](https://github.com/mrdoob/three.js) 0.183.2
(MIT) via npm and [quickjs-ng](https://pypi.org/project/quickjs-ng/) 0.18.0.2
via Python. Both are installed separately. The generated scene and decision
programs run in QuickJS. The WorldRUA, calibrated geometry and Blender
dependencies below apply to offline geometry checks.

- WorldRUA, revision `d22db312b518f69ca1be5a09ffdde1f2ad89faa3`.
  Set `JSRUA_WORLDRUA` to the checkout containing `rsr/`. The integration
  imports motion judging, policy and perception features. The front-layer
  logic in `jsrua/planning/front_layer.py` adapts WorldRUA grasp logic for local observations.
  See [license](provenance/WorldRUA-LICENSE) and [notice](provenance/WorldRUA-NOTICE).
  Those files describe the upstream project and its distribution.
- HERON-WorldRUA, revision `99e5953`, informed the approach search,
  motion checks and execution design. See `jsrua/planning/alternatives.py` and
  `binding7/motion4.py`.
- RoboTwin Aloha-AgileX calibration and robot geometry are external.
  Set `JSRUA_ALOHA` to the embodiment directory containing `config.yml`,
  both `collision_aloha_{left,right}.yml` files and
  `urdf/arx5_description_isaac.urdf`. Use the exact revisions identified
  by the SHA-256 values in `binding7/kin4.py`. Full arm masking also
  requires the matching meshes referenced in the URDF.
- PyRUA-Lean supplies the Program host and robot interface. Blender
  supplies the optional headless geometry runtime. Install these separately
  under their respective terms. Python dependencies are in `requirements.txt`.

No robot asset files, upstream checkouts, model weights or benchmark
episodes are bundled. The upstream notice does not grant a license to
unrelated project files.
