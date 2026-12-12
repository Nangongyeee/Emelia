#!/usr/bin/env bash
# Copy our frozen copy of fyj's validated bridge source, apply patch_bridge.py, build only the bridge.
# usage: bash robot/bridge/build.sh [ultra|sonic]       (gain set compiled into the bridge)
# Output: ~/xty/hrsi_bridge_<gain set>/build/utol_g1_active_bridge
# SRC: read-only copy of fyj/our_real_deploy_sonic_utol_c11700_ar100_trace_timefix_20260913 (cpp + vendor),
# frozen 2026-10-29 with MANIFEST.sha256; later edits in fyj's directories never reach our bridge.
set -euo pipefail
GAINS="${1:-ultra}"
SRC=/home/unitree/xty/bridge_src/fyj_timefix_20260913
DST=/home/unitree/xty/hrsi_bridge_$GAINS
(cd "$SRC" && sha256sum --quiet -c MANIFEST.sha256)
rm -rf "$DST" && mkdir -p "$DST"
cp -r "$SRC/cpp" "$SRC/vendor" "$DST/" && chmod -R u+w "$DST"
python3 "$(dirname "$0")/patch_bridge.py" "$DST" "$GAINS"
cmake -S "$DST/cpp" -B "$DST/build" -DCMAKE_BUILD_TYPE=Release > "$DST/cmake.log"
cmake --build "$DST/build" --target utol_g1_active_bridge -j6 2>&1 | tail -n 3
ls -la "$DST/build/utol_g1_active_bridge"
