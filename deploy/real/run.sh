#!/usr/bin/env bash
# usage: bash real/run.sh calib|remote|infer|pose|full
#   calib : NatNet only; box calibration (robot/calibrate.py), the robot is not touched
#   remote: NatNet + bridge READ_ONLY (never armed, no SONIC); echoes every remote button (robot/test_remote.py)
#   infer : NatNet + bridge READ_ONLY (never armed, no SONIC) + conductor shadow inference
#   pose / full : also SONIC (zmq_manager, rt/sonic_lowcmd); the patched bridge is the only rt/lowcmd owner
# Ctrl+C at any point: bridge -> DAMPING, every child stopped, script exits.
set -uo pipefail
STAGE="${1:?usage: run.sh calib|remote|infer|pose|step|full}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
# Everything outside the system python / CUDA comes from ~/xty (byte-identical copies, 2026-10-29, MANIFEST.sha256):
#   SONIC binary + models + launcher = fyj's validated our_real_deploy_sonic_utol_c11700_ar100_trace_timefix_20260913,
#   TensorRT 10.7 libs (SONIC binary), onnxruntime 1.16 libs, pyzmq 26.2 (conductor)
TP="${EMELIA_TP:-/home/unitree/xty/third_party}"
SONIC_ROOT="${SONIC_ROOT:-$TP/sonic_fyj_timefix_20260913}"
export PYTHONPATH="${EMELIA_PYLIB:-$REPO}:/home/unitree/xty/pylib" PYTHONNOUSERSITE=1
read -r GAINS EXECUTOR BOX_NAME GOAL_NAME < <(python3 -c "import json; c = json.loads(''.join(l for l in open('$(dirname "$0")/config.json') if not l.lstrip().startswith('//'))); print(c['gain_set'], c['executor'], c.get('mocap_box_name', 'box'), c.get('mocap_goal_name') or '-')")
export HRSI_EXECUTOR=$EXECUTOR           # hrsi_deploy/contract.py: control period and gains of the student
BRIDGE="${HRSI_BRIDGE:-/home/unitree/xty/hrsi_bridge_$GAINS/build/utol_g1_active_bridge}"     # built by real/bridge/build.sh $GAINS
[[ -x "$BRIDGE" ]] || { echo "missing $BRIDGE: run bash real/bridge/build.sh $GAINS" >&2; exit 2; }
echo "bridge gain set: $GAINS, student executor: $EXECUTOR, mocap box: $BOX_NAME, mocap goal: $GOAL_NAME"
PY=/usr/bin/python3                      # system python has tensorrt (not the conda env)
RT=/dev/shm/hrsi_handover; IFACE="${G1_IFACE:-enP8p1s0}"   # tmpfs, user-writable: no sudo prompt
[[ -t 0 ]] || { echo "run from an interactive G1 terminal" >&2; exit 2; }
# One run.sh at a time: it holds this lock until it exits (children get fd 9 closed, so leftovers never hold it).
LOCK=/dev/shm/hrsi_run.lock
exec 9>>"$LOCK"
flock -n 9 || { echo "run.sh is already running (pid $(cat "$LOCK")): Ctrl+C in its terminal, or kill $(cat "$LOCK")" >&2; exit 2; }
echo $$ > "$LOCK"
# Every child of run.sh carries HRSI_RUN_TAG. With the lock free, tagged processes are leftovers of an earlier run.sh
# whose cleanup was cut short: Ctrl+C only latches the bridge in DAMPING (it keeps running until SIGTERM), and a second
# Ctrl+C used to kill run.sh before its SIGTERM. They are stopped the way stop_all does: DAMPING, SIGTERM, SIGKILL.
ours() { grep -lsz '^HRSI_RUN_TAG=hrsi_run$' /proc/[0-9]*/environ | cut -d/ -f3; }
# By executable, not command line (pgrep -f also matched any tail/grep/ssh command that merely named them).
robot_procs() {
  for p in /proc/[0-9]*; do
    case "$(readlink "$p/exe" 2>/dev/null)" in */utol_g1_active_bridge|*/g1_deploy_onnx_ref) echo "${p#/proc/}";; esac
  done
}
left=$(ours)
if [[ -n "$left" ]]; then
  echo "leftovers of an earlier run.sh (bridge, SONIC, natnet):"
  ps -o pid,etime,args -p "$(echo $left | tr ' ' ,)" | cut -c1-150
  read -r -p "robot supported? Enter = bridge -> DAMPING and stop them, Ctrl+C = cancel " _
  [[ -d "$RT" ]] && touch "$RT/stop.request"; sleep 0.5
  kill $left 2>/dev/null; sleep 1; kill -9 $left 2>/dev/null; sleep 0.3
  [[ -z "$(ours)" ]] || { echo "could not stop: $(ours)" >&2; exit 2; }
fi
if [[ -n "$(robot_procs)" ]]; then   # not started by run.sh: never killed here
  echo "a SONIC/bridge process not started by run.sh is running (kill it by PID):" >&2
  ps -o pid,etime,args -p "$(robot_procs | paste -sd,)" | cut -c1-150 >&2; exit 2
fi
export HRSI_RUN_TAG=hrsi_run

mkdir -p "$RT"
rm -f "$RT"/*
pids=()
stop_all() {
  trap '' INT TERM HUP; trap - EXIT     # a second Ctrl+C or a closed terminal must not cut the cleanup short
  echo; echo "stopping: bridge -> DAMPING"
  touch "$RT/stop.request"; sleep 0.5
  kill "${pids[@]}" 2>/dev/null; sleep 0.5; kill -9 "${pids[@]}" 2>/dev/null
  wait "${pids[@]}" 2>/dev/null
  exit "${1:-0}"
}
trap 'stop_all 130' INT TERM HUP
trap 'stop_all $?' EXIT
wait_for() {   # wait_for <seconds> <description> <command...>
  local t_end=$((SECONDS + $1)) what=$2; shift 2
  until "$@"; do
    (( SECONDS < t_end )) || {
      echo "timeout waiting for $what" >&2
      # the bridge does not log why it is not arm-ready; a motor fault is the usual cause, and SONIC prints it
      grep -s -m3 'FAULT' "$RT/sonic.log" >&2
      exit 3; }
    sleep 0.2
  done
}

cd "$REPO"
if [[ "$GOAL_NAME" != "-" ]]; then
  (exec $PY -m real.natnet_bridge --server-ip "${MOCAP_SERVER_IP:-192.168.5.82}" --local-ip "${MOCAP_LOCAL_IP:-192.168.5.32}" \
     --destination-ip "${MOCAP_LOCAL_IP:-192.168.5.32}" --destination-port 15150 --anchor-name anchor --box-name "$BOX_NAME" \
     --goal-name "$GOAL_NAME" > "$RT/natnet.log" 2>&1) 9>&- & pids+=($!)
else
  (exec $PY -m real.natnet_bridge --server-ip "${MOCAP_SERVER_IP:-192.168.5.82}" --local-ip "${MOCAP_LOCAL_IP:-192.168.5.32}" \
     --destination-ip "${MOCAP_LOCAL_IP:-192.168.5.32}" --destination-port 15150 --anchor-name anchor --box-name "$BOX_NAME" > "$RT/natnet.log" 2>&1) 9>&- & pids+=($!)
fi
if [[ "$STAGE" == calib ]]; then      # box calibration: Motive only, robot untouched
  sleep 2; $PY -u -m real.calibrate 9>&-; exit
fi
READ_ONLY_STAGE=0; [[ "$STAGE" == infer || "$STAGE" == remote ]] && READ_ONLY_STAGE=1
if (( ! READ_ONLY_STAGE )); then
  # LD_LIBRARY_PATH comes before the binary's RUNPATH (/opt/onnxruntime, ~/TensorRT-10.7.0.23); the vendored cyclonedds
  # is byte-identical to /usr/local/lib's
  OUR_REAL_DEPLOY_ROOT="$SONIC_ROOT" TENSORRT_ROOT="$TP/TensorRT-10.7.0.23" onnxruntime_ROOT="$TP/onnxruntime" \
  LD_LIBRARY_PATH="$SONIC_ROOT/sonic_candidate/source/gear_sonic_deploy/thirdparty/unitree_sdk2/thirdparty/lib/aarch64" \
  ONBOARD_NETWORK_INTERFACE="$IFACE" SONIC_INPUT_TYPE=zmq_manager SONIC_ZMQ_HOST=127.0.0.1 \
    "$SONIC_ROOT/onboard/scripts/run_sonic_candidate.sh" > "$RT/sonic.log" 2>&1 9>&- & pids+=($!)
fi
# 500 Hz bridge trace (state, SONIC command, student target, command sent) for every armed session
TRACE_DIR="${EMELIA_TRACE_DIR:-$REPO/runs/bridge_traces}"; mkdir -p "$TRACE_DIR"
OUR_REAL_BRIDGE_TRACE_PATH="$TRACE_DIR/bridge_$(date +%Y%m%d_%H%M%S).bin" \
"$BRIDGE" "$IFACE" "$RT/state.sock" "$RT/target.sock" "$RT" I_ACCEPT_REAL_ROBOT_LOW_LEVEL_CONTROL \
  ACTIVE_SONIC_HANDOVER "$SONIC_ROOT/configs/sonic_g1_default_q.txt" > "$RT/bridge.log" 2>&1 9>&- & pids+=($!)

# The bridge prints this line once; its status file is overwritten every 0.25 s, so do not poll that.
# grep -s: the first polls can come before the background bridge has created its log.
wait_for 30 "bridge READ_ONLY ready (see $RT/bridge.log)" grep -qs 'READ_ONLY arm preconditions are stable' "$RT/bridge.log"
if [[ "$STAGE" == remote ]]; then
  $PY -u -m real.test_remote 9>&-; exit
fi
$PY -u -m real.conductor --stage "$STAGE" 2>&1 9>&- | tee "$RT/conductor.log" 9>&-    # arming: remote Start or keyboard y
