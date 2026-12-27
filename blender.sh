#!/usr/bin/env bash
set -euo pipefail
unset PYTHONPATH PYTHONHOME
if [[ -n "${JSRUA_BLENDER:-}" ]]; then
  exec "$JSRUA_BLENDER" -b -noaudio --factory-startup --python-exit-code 1 "$@"
fi
if [[ -x ../app/usr/bin/blender && -f ../blender.sh ]]; then
  cd ..
  exec bash ./blender.sh "$@"
fi
exec blender -b -noaudio --factory-startup --python-exit-code 1 "$@"
