"""Real-robot sequence, the same as sim/handover.py:

  WALK     SONIC planner, Unitree joystick -> walk to the box     (Y: continue once the box is at the trajectory's start)
  POSE     SONIC streamed pose: measured q -> ULTRA default (2 s) + hold 1 s, SONIC keeps balancing
  HANDOVER write handover.request; the bridge waits 25 fresh student targets + stationary, then blends 0.3 s
  STUDENT  student every C.CONTROL_DT (17 ms ULTRA students, 20 ms SONIC-token student) until the box rests at the
           goal / timeout / chatter / B (no posture guard: a pickup
           tilts the pelvis 45-65 deg in the references). A fall (see fallen) latches the bridge in DAMPING.
  RETURN   SONIC back to planner mode (re-plans from the measured pose), motion.complete -> 0.5 s blend
           -> WALK again
One take (config one_take, a list of trajectories): each WALK waits for the next point's box start; the point advances
after a placed episode only, from the last back to the first.

--stage infer : bridge never armed; the student runs on live state + mocap, outputs only logged (test 1)
--stage pose  : also the POSE phase, no handover (suspended test 2)
--stage full  : everything
The bridge stays the only owner of rt/lowcmd. Select on the remote latches DAMPING in the bridge.
"""
import argparse
import json
import re
import select
import socket
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from hrsi_deploy import contract as C
from hrsi_deploy.bridge_ipc import StateSocketReceiver, TargetSocketSender, atomic_token, bridge_status
from hrsi_deploy.ultra_student import (BOX_FRAMES, TRAINING_HEADING, SparseReference, UltraStudent, align, attach,
                                       from_world, heading as ultra_heading, mask, playback, start_target)
from real.diagnose import diagnose
from real import calibrate, step_test
from real.mocap import Calibration, Mocap, heading
from real.sonic_zmq import IDLE, Joystick, SonicZmq, min_jerk_pose_trajectory

ROOT = Path(__file__).resolve().parents[1]
STUDENT_DT, SONIC_DT, WINDOW = C.CONTROL_DT, 0.02, 50


# robot/trajectories/<task>_<sim2sim episode>.npz (2026-11-12): fixed references the deployer played with success and
# gait ok in MuJoCo sim2sim. rows: pelvis pos 3 | quat xyzw 4 | box pos 3 | quat xyzw 4 | velocity 3 | q 29 (MuJoCo
# order), world frame, without the hold (playback adds it). Per task: the object the student is told it handles (the
# sim2sim object), its mesh frame in the calibrated cube frame (ultra_student.BOX_FRAMES), the intent (carry 0, push 1,
# pull 2, kick 3).
INTENT_NAMES = {0: 'carry', 1: 'push', 2: 'pull', 3: 'kick'}
TASKS = dict(
    largebox_carry=dict(box_frame='training', size_cm=[47.115421, 45.873013, 40.789548], intent=0),
    crate_carry=dict(box_frame='crate', size_cm=[55.50005, 27.800152, 38.52154], intent=0),
    largebox_push=dict(box_frame='training', size_cm=[47.115421, 45.873013, 40.789548], intent=1),
    crate_push=dict(box_frame='crate', size_cm=[55.50005, 27.800152, 38.52154], intent=1),
    largebox_pull=dict(box_frame='training', size_cm=[47.115421, 45.873013, 40.789548], intent=2),
    suitcase_pull=dict(box_frame='suitcase', size_cm=[40.993014, 53.152221, 41.329098], intent=2))


def load_config(path=ROOT / 'real/config.json'):
    """robot/config.json with // comment lines; a key given twice is an error."""
    def unique(pairs):
        keys = [k for k, _ in pairs]
        assert len(keys) == len(set(keys)), f'config.json: duplicate {sorted({k for k in keys if keys.count(k) > 1})}'
        return dict(pairs)
    return json.loads(''.join(line for line in open(path) if not line.lstrip().startswith('//')), object_pairs_hook=unique)


def load_trajectory(cfg):
    """(its TASKS entry, playback rows) of config.json trajectory."""
    d = np.load(ROOT / 'real/trajectories' / f'{cfg["trajectory"]}.npz')
    return TASKS[str(d['task'])], playback(d['rows'])


def load_points(cfg):
    """The episodes' trajectories in turn: config one_take (the one-take mode, 2026-11-12), else trajectory alone.
    Per point: name, TASKS entry, playback rows, box start (x, y [m], yaw [deg]) and end (x, y), robot frame at handover,
    student inputs (one_take_inputs, one per point; else student_inputs)."""
    names = cfg['one_take'] or [cfg['trajectory']]
    inputs = cfg['one_take_inputs'] if cfg['one_take'] else [cfg['student_inputs']]
    assert len(inputs) == len(names), f'one_take_inputs {inputs}: one per one_take point'
    points = []
    for name, inp in zip(names, inputs):
        task, rows = load_trajectory(dict(cfg, trajectory=name))
        start, end = start_target(rows, task['box_frame'])
        points.append((name, task, rows, np.array(start), np.array(end), inp))
    return points


def describe(k, points):
    name, task, rows, (sx, sy, syaw), (ex, ey), inputs = points[k]
    intent_str = INTENT_NAMES.get(task['intent'], f'intent={task["intent"]}')
    return (f'point {k + 1}/{len(points)} {name} ({len(rows) * STUDENT_DT:.1f} s with the hold, '
            f'{intent_str}, inputs {inputs}): put the box at x {sx:.2f} y {sy:+.2f} m yaw {syaw:+.0f} deg, '
            f'it goes to x {ex:.2f} y {ey:+.2f} m (robot frame at handover)')
MOCAP_GAP_S = 0.3              # longest tolerated mocap dropout during the student phase (anchor; box on the floor)
BOX_GAP_LIFTED_S = 1.0         # box dropout tolerated once it is lifted: arms and torso hide its markers in the carry
BOX_LIFTED_M = 0.05            # lifted = this much above its height at the episode's first measurement
PLANNER_BACK_TIMEOUT_S = 5.0   # after the student ends, hand back even if SONIC's planner did not report


class Robot:
    """State from the bridge, remote bytes, mocap; one place that turns them into student inputs."""

    def __init__(self, cfg):
        rt = Path(cfg['runtime_dir'])
        self.rt, self.state = rt, StateSocketReceiver(str(rt / 'state.sock'))
        self.remote = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        (rt / 'state.sock.remote').unlink(missing_ok=True)
        self.remote.bind(str(rt / 'state.sock.remote')); self.remote.setblocking(False)
        self.raw_remote, self.remote_packets = bytes(40), 0
        self.mocap, self.calib = Mocap(), Calibration(ROOT / 'real/calibration.json')
        # real pelvis read 0.73 m vs 0.785 m in sim at handover; sim: -5 cm costs 79% -> 65% success
        Calibration.pelvis_z_offset = cfg['pelvis_z_offset_m']
        self.targets = TargetSocketSender(str(rt / 'target.sock'))
        self.kp, self.kd = C.deploy_gains(cfg['waist_kp_scale'], cfg['waist_kd_scale'], cfg['gain_set'])  # = bridge gains
        self.feedforward = cfg['clipped_torque_feedforward']
        self.box_z0 = None                # box height at an episode's first measurement, for the lifted-box dropout allowance

    def poll(self):
        frame = self.state.poll_latest()
        while True:
            try:
                self.raw_remote = self.remote.recv(64); self.remote_packets += 1
            except BlockingIOError:
                break
        return frame

    def stage(self):
        return bridge_status(self.rt).get('stage', '')

    def student_measurement(self, frame, goal):
        """Each body's last tracked pose is used; arms may hide box markers for a moment. Returns None (the student phase
        then ends) after MOCAP_GAP_S without the anchor, or without the box: MOCAP_GAP_S while it is on the floor,
        BOX_GAP_LIFTED_S once it is lifted (the student meanwhile sees its last pose; self.box_age records how old)."""
        pose, age = self.mocap.get_each()
        if 'anchor' not in pose or 'box' not in pose:
            self.lost = 'anchor and box'; return None
        lifted = self.box_z0 is not None and self.calib.box(pose)[0][2] > self.box_z0 + BOX_LIFTED_M
        box_gap = BOX_GAP_LIFTED_S if lifted else MOCAP_GAP_S
        if age['anchor'] > MOCAP_GAP_S or age['box'] > box_gap:
            self.lost = f'anchor {age["anchor"]:.2f} s' if age['anchor'] > MOCAP_GAP_S else f'box {age["box"]:.2f} s (allowed {box_gap} s)'
            return None
        self.box_age = age['box']
        base_pos, base_rot = self.calib.pelvis(pose, frame.imu_quat_wxyz)
        box_pos, box_rot = self.calib.box(pose)
        if self.box_z0 is None:
            self.box_z0 = box_pos[2]
        return dict(q=np.array(frame.q), qd=np.array(frame.dq), omega_body=np.array(frame.gyro),
                    base_quat_xyzw=base_rot.as_quat(), base_pos=base_pos,
                    box_pos=box_pos, box_quat_xyzw=box_rot.as_quat(), goal=goal)

    def box_in_robot_frame(self):
        """Box centre x, y in the robot frame and the box yaw relative to the robot, folded to +-45 deg (a cube):
        with the box placed square and centred in front, a calibration check reads [d, 0] and 0 deg."""
        pose, age = self.mocap.get()
        if pose is None or age > 0.05:
            return None
        yaw = self.calib.pelvis_heading(pose['anchor'][1])
        centre, rot = self.calib.box(pose)
        d = centre - pose['anchor'][0]
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], (np.degrees(heading(rot.apply([1, 0, 0])) - yaw) + 45) % 90 - 45])

    def goal_in_robot_frame(self):
        """Optional mocap goal marker: returns (np.array([gx, gy, dist]), world_pos) in the robot frame, or None."""
        pose, age = self.mocap.get()
        gpos, gage = self.mocap.get_goal()
        if pose is None or age > 0.05 or gpos is None or gage > 0.25:
            return None
        yaw = self.calib.pelvis_heading(pose['anchor'][1])
        d = gpos - pose['anchor'][0]
        c, s = np.cos(yaw), np.sin(yaw)
        gx, gy = c * d[0] + s * d[1], -s * d[0] + c * d[1]
        return np.array([gx, gy, float(np.hypot(gx, gy))]), gpos

    def send_target(self, frame, q_des):
        """The bridge latches DAMPING for targets outside the joint range (contract.SAFE_Q_*). Training never clips the target,
        so the clipped part of the PD torque goes as feed-forward (bridge patch 8 caps the total at 0.8 effort)."""
        q = np.clip(q_des, C.SAFE_Q_LOWER, C.SAFE_Q_UPPER)
        self.targets.send(frame.sequence, q, self.kp, self.kd, active=True,
                          tau_ff=self.kp * (q_des - q) if self.feedforward else np.zeros(29))


def fallen(m, cfg):
    """Pelvis low and pitched over, or rolled over. Pelvis < 0.54 m with tilt > 45 deg never holds 0.3 s in the
    228 large-box references (|roll| <= 27 deg there). The safety harness stops a forward fall at a pelvis height
    of 0.505-0.525 m (2026-10-24/27 logs), so the earlier 0.52 m / 55 deg could miss it."""
    x, y, z, w = m['base_quat_xyzw']
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))
    roll = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    return (m['base_pos'][2] < cfg['fall_pelvis_z_m'] and tilt > cfg['fall_tilt_deg']) or abs(roll) > cfg['fall_roll_deg']


def planner_ready_count(log):
    """SONIC prints 'motion name is planner_motion' on the first start, but on a streamed->planner
    switch only 'Reference motion name: planner_motion' (heading re-init of the new planner motion)."""
    return len(re.findall('motion name is planner_motion|Reference motion name: planner_motion',
                          Path(log).read_text(errors='ignore')))


def wait(robot, cond, timeout, what, tick=None):
    t_end = time.monotonic() + timeout
    while not cond():
        if tick:
            tick()
        assert robot.stage() != 'DAMPING', f'bridge DAMPING while waiting for {what}'
        assert time.monotonic() < t_end, f'timeout waiting for {what}'
        time.sleep(0.005)


def main(cfg, stage):
    robot, sonic, joy = Robot(cfg), SonicZmq(), Joystick()
    log_dir = Path.home() / 'xty/runs' / time.strftime('%Y%m%d_%H%M%S'); log_dir.mkdir(parents=True)
    assert cfg['executor'] == C.EXECUTOR, f'config executor {cfg["executor"]} but HRSI_EXECUTOR={C.EXECUTOR}: start via real/run.sh'
    goal_marker = bool(cfg.get('mocap_goal_name'))
    if goal_marker:
        task_name = cfg.get('goal_task', 'largebox_carry')
        task = TASKS[task_name]
        name = f'goal_marker_{task_name}'
        rows = None
        start = np.array(cfg.get('goal_box_start', [0.45, 0.0, 0.0]), float)
        inputs = 'goalpose'
        points = [(name, task, rows, start, None, inputs)]
    else:
        # 'full': the trajectory's pelvis + box keyframes and per-tick joint targets; 'goalpose': its end box only
        points = load_points(cfg)
        name, task, rows, start, _, inputs = points[0]
    student = UltraStudent(str(ROOT / cfg['student_engine']), 'A', task['size_cm'], task['box_frame'],
                           qd_alpha=cfg['qd_alpha'], intent=task['intent'], show_intent=cfg['student_show_intent'],
                           keyframes='full' if inputs == 'full' else None)
    student.max_step = cfg['max_target_step_rad']
    if goal_marker:
        rmin, rmax = cfg.get('goal_distance_range_m', [0.6, 2.2])
        print(f'intent {"shown" if cfg["student_show_intent"] else "hidden"}; '
              f'LIVE MOCAP GOAL MARKER mode (rigid body "{cfg["mocap_goal_name"]}", task {task_name}, '
              f'box start {np.round(start, 2).tolist()}, goal range {rmin:.1f}..{rmax:.1f} m, inputs goalpose)')
    else:
        print(f'intent {"shown" if cfg["student_show_intent"] else "hidden"}; '
              + (f'ONE TAKE, {len(points)} points in turn:' if len(points) > 1 else 'trajectory:'))
        for k in range(len(points)):
            print('  ' + describe(k, points))
    print_config(cfg, robot)
    if stage == 'infer':                  # bridge READ_ONLY: nothing reaches the motors
        print('infer: student runs on live state + mocap, outputs logged to', log_dir)
        while True:
            time.sleep(STUDENT_DT); frame = robot.poll()
            if frame is not None and robot.box_in_robot_frame() is not None:
                if goal_marker:
                    gm = robot.goal_in_robot_frame()
                    if gm is not None or robot.calib.psi is not None:
                        shadow_student(robot, student, frame, None, task, log_dir,
                                       goal_world=None if gm is None else gm[1])
                else:
                    shadow_student(robot, student, frame, rows, task, log_dir)
    arm(robot, joy)
    start_sonic(robot, sonic, cfg)
    print('SONIC active. Left stick walk, right stick turn, X = forward-axis calibration (X, walk >= 1 m, X), '
          'Y = start (box at the trajectory start), B = abort student, Select = DAMPING')
    episode, k = 0, 0
    while True:
        name, task, rows, start, _, inputs = points[k]
        if len(points) > 1:
            print('\n\anext: ' + describe(k, points), flush=True)
        locked_goal = walk(robot, sonic, joy, start, cfg, stage)
        episode += 1
        print(f'\nepisode {episode} ({name}): SONIC moves to the student start pose')
        frame = stream_start_pose(robot, sonic, cfg)
        if stage == 'pose':
            return_to_planner(robot, sonic, cfg); continue
        if stage == 'step':
            step_test_episode(robot, sonic, cfg, log_dir); continue
        student.observation.size = np.asarray(task['size_cm'], float) / 100     # this point's object and intent
        student.observation.command[0] = task['intent']
        keyframes = 'full' if inputs == 'full' else None                       # and inputs
        student.observation.mask = mask('A', keyframes, cfg['student_show_intent'])
        student.observation.full = keyframes == 'full'
        if goal_marker:
            goal = attach_goal_marker(robot, student, frame, task, locked_goal)
        else:
            goal = attach_trajectory(robot, student, frame, rows, task)
        end, rec = student_episode(robot, sonic, joy, student, cfg, goal)
        if rec:
            log = {key: np.array([r[key] for r in rec]) for key in rec[0]}
            np.savez(log_dir / f'episode{episode:02d}.npz', end=end, goal=goal, anchor_to_pelvis=robot.calib.anchor_to_pelvis,
                     trajectory=name, inputs=inputs, box_frame=student.observation.box_frame,
                     world_angle=student.world[0], world_shift=student.world[1],
                     pelvis_z_offset=cfg['pelvis_z_offset_m'], **log)
            try:                                  # a diagnosis bug must not stop the episode loop on the robot
                print(f'episode {episode} diagnosis: ' + diagnose(dict(log, end=end, goal=goal), dict(cfg, trajectory=name)),
                      flush=True)
            except Exception as error:
                print(f'episode {episode} diagnosis failed: {error!r}', flush=True)
        if end in ('damping', 'fall'):
            print('bridge latched DAMPING: Ctrl+C, then restart run.sh'); return
        print(f'episode {episode}: {end}, logged {len(rec)} ticks; stage {robot.stage()}')
        if end == 'placed':
            k = (k + 1) % len(points)
        elif len(points) > 1:
            print(f'not placed: point {k + 1} again')
        joy.facing = 0.0                      # the re-initialised planner frame starts at the current heading


def print_config(cfg, robot):
    active = dict(ultra=0.8, sonic=0.98)[cfg['gain_set']]
    print(f'executor {C.EXECUTOR}: student every {STUDENT_DT * 1e3:.0f} ms (real box {cfg["box_size_cm"]} cm)')
    print(f'config: gains {cfg["gain_set"]} (waist kp x{cfg["waist_kp_scale"]}, kd x{cfg["waist_kd_scale"]}), '
          f'target slew limit {cfg["max_target_step_rad"]} rad/tick, chatter guard {cfg["chatter_window15_rad"]}\n'
          f'student {cfg["student_engine"]}; clipped-torque feed-forward {cfg["clipped_torque_feedforward"]}; '
          f'ACTIVE torque cap {active} x effort, ankle pitch '
          f'{max(cfg["ankle_pitch_effort_fraction"], active) * 50:.0f} Nm (compiled into the bridge)\n'
          f'fall -> DAMPING: pelvis < {cfg["fall_pelvis_z_m"]} m and tilt > '
          f'{cfg["fall_tilt_deg"]} deg, or |roll| > {cfg["fall_roll_deg"]} deg, for {cfg["fall_hold_s"]} s\n'
          f'pelvis = anchor + R_pelvis {np.round(robot.calib.anchor_to_pelvis, 3).tolist()} + z {cfg["pelvis_z_offset_m"]}',
          flush=True)


def arm(robot, joy):
    """Remote Start (SONIC's native convention) or keyboard y arms low-level control."""
    print('\aRobot supported, people clear, operator holding Select?\n'
          'Press START on the remote (or y + Enter on the keyboard) to arm low-level control', flush=True)
    while True:
        time.sleep(0.01); robot.poll()
        if 'start' in joy.read(robot.raw_remote)[3] or (select.select([sys.stdin], [], [], 0)[0] and sys.stdin.readline().strip().lower() == 'y'):
            break
    atomic_token(robot.rt, 'arm.request', 'ARM_OUR_G1_LOW_LEVEL_CONTROL')
    print('armed: bridge homes to SONIC\'s default pose (6 s), then SONIC starts', flush=True)


def start_sonic(robot, sonic, cfg):
    """SONIC in planner mode; the bridge must already be in WAIT_FOR_SONIC."""
    wait(robot, lambda: robot.stage() == 'WAIT_FOR_SONIC', 120, 'bridge WAIT_FOR_SONIC')
    ready = planner_ready_count(cfg['sonic_log'])
    wait(robot, lambda: planner_ready_count(cfg['sonic_log']) > ready, 10, 'SONIC planner',
         tick=lambda: (sonic.command(start=1, planner=1), sonic.planner(IDLE), time.sleep(0.02)))
    atomic_token(robot.rt, 'sonic_activate.request', 'ACTIVATE_SONIC_PLANNER')
    wait(robot, lambda: robot.stage() == 'SONIC_ACTIVE', 10, 'SONIC_ACTIVE',
         tick=lambda: (sonic.planner(IDLE), time.sleep(0.02)))


def walk(robot, sonic, joy, start, cfg, stage):
    """SONIC walks on the joystick until Y with the box at the trajectory's start (in_envelope). X, walk straight >= 1 m, X
    calibrates the pelvis forward axis and the anchor height (calibrate.py). In live goal-marker mode (mocap_goal_name),
    also requires the goal marker to be freshly tracked within goal_distance_range_m and returns its world position."""
    goal_marker = bool(cfg.get('mocap_goal_name'))
    rmin, rmax = cfg.get('goal_distance_range_m', [0.6, 2.2])
    next_t, walk_start, walk_log = time.monotonic(), None, []
    while True:
        next_t += SONIC_DT; time.sleep(max(0, next_t - time.monotonic()))
        frame = robot.poll()
        if walk_start is not None and frame is not None:
            pose, age = robot.mocap.get()
            if age < 0.05:
                walk_log.append((pose['anchor'][0][2], np.roll(frame.imu_quat_wxyz, -1), np.array(frame.q)))
        lx, ly, rx, edges = joy.read(robot.raw_remote)
        sonic.command(start=0, planner=1); sonic.planner(*joy.planner_command(lx, ly, rx))
        box = robot.box_in_robot_frame()
        inside = in_envelope(box, start, cfg)
        gm = robot.goal_in_robot_frame() if goal_marker else None
        goal_ok = (not goal_marker) or (gm is not None and rmin <= gm[0][2] <= rmax)
        if int(next_t / SONIC_DT) % 25 == 0:
            walked = '' if walk_start is None else \
                f'  [calib walk {np.linalg.norm((robot.mocap.get()[0]["anchor"][0] - walk_start[0])[:2]):.2f} m, press X to finish]'
            at = '-' if box is None else f'{np.round(box[:2], 2)} yaw {box[2]:+3.0f} deg'
            gstr = ''
            if goal_marker:
                if gm is None:
                    gstr = ' | goal: NOT TRACKED'
                else:
                    gx, gy, gd = gm[0]
                    tag = '' if rmin <= gd <= rmax else f' OUT OF RANGE ({rmin:.1f}..{rmax:.1f}m)'
                    gstr = f' | goal [{gx:+.2f}, {gy:+.2f}] ({gd:.2f}m{tag})'
            hint = walk_hint(box, inside, start, cfg)
            if inside and goal_marker and not goal_ok:
                hint = 'wait for goal marker in range'
            print(f'\rbox {at}{gstr}  move: {hint}{walked}      ', end='', flush=True)
        if 'Y' in edges and ((inside and goal_ok) or stage == 'step'):      # the step test needs no box
            if goal_marker and gm is not None:
                gx, gy, gd = gm[0]
                print(f'\nY received: locked goal marker at robot-frame x={gx:+.2f} y={gy:+.2f} m (dist {gd:.2f} m)', flush=True)
                return gm[1]
            return None
        if 'Y' in edges:
            if not inside:
                print(f'\n\aY received, but the box is not at the start {np.round(start, 2)}: {box}', flush=True)
            else:
                print(f'\n\aY received, but goal marker is missing or outside {rmin:.1f}..{rmax:.1f} m: {None if gm is None else np.round(gm[0], 2)}', flush=True)
        if 'X' in edges:
            pose, _ = robot.mocap.get()
            if walk_start is None:
                walk_start, walk_log = pose['anchor'], []
                print('\n\aX: walk straight forward >= 1 m, then press X', flush=True)
            else:
                text = calibrate.save_forward_axis(walk_start, pose['anchor'])
                if text.startswith('saved') and len(walk_log) > 50:
                    z, quat, q = (np.array(v) for v in zip(*walk_log))
                    text += '\n' + calibrate.save_anchor_offset(z, quat, q, robot.calib.anchor_to_pelvis)
                print('\n\a' + text, flush=True)
                robot.calib, walk_start = Calibration(ROOT / 'real/calibration.json'), None   # keeps the class z offset


def box_delta(box, start):
    """Difference (dx, dy [m], dyaw [deg]) with 90-deg cube-symmetry wrap on yaw into [-45, +45)."""
    d = np.asarray(box, float) - np.asarray(start, float)
    d[2] = (d[2] + 45.0) % 90.0 - 45.0
    return d


def in_envelope(box, start, cfg):
    """The box (robot frame x, y [m], yaw [deg] folded to +-45) within box_start_tolerance of the trajectory's start."""
    return box is not None and bool((np.abs(box_delta(box, start)) < cfg['box_start_tolerance']).all())


def walk_hint(box, inside, start, cfg):
    """How the robot must move so the box reaches the trajectory's start."""
    if box is None:
        return 'no mocap'
    if inside:
        return 'AT START, press Y'
    half = np.asarray(cfg['box_start_tolerance'])
    d = box_delta(box, start)
    dx, dy, da = d - np.clip(d, -0.8 * half, 0.8 * half)   # box turned left of the heading: turn left
    return ' '.join(s for s in [f'{"forward" if dx > 0 else "back"} {abs(dx):.2f} m' if abs(dx) > 1e-3 else '',
                                f'{"left" if dy > 0 else "right"} {abs(dy):.2f} m' if abs(dy) > 1e-3 else '',
                                f'turn {"left" if da > 0 else "right"} {abs(da):.0f} deg' if abs(da) > 0.5 else ''] if s)


def stream_start_pose(robot, sonic, cfg):
    """SONIC streams measured q -> the ULTRA default pose (min jerk) + a hold, balancing throughout. Returns the
    state frame at the end, the handover state."""
    frame = robot.poll()
    traj = min_jerk_pose_trajectory(np.array(frame.q), C.DEFAULT_Q, cfg['pose_seconds'], cfg['pose_hold_seconds'])
    sonic.command(start=0, planner=0)
    k, next_t = 0, time.monotonic()
    while k < len(traj):
        next_t += SONIC_DT; time.sleep(max(0, next_t - time.monotonic()))
        sonic.command(start=0, planner=0); sonic.pose(traj[np.minimum(k + np.arange(WINDOW), len(traj) - 1)], k); k += 1
    frame = robot.poll()
    print(f'pose error at handover {np.abs(np.array(frame.q) - C.DEFAULT_Q).max():.3f} rad')
    return frame


def attach_goal_marker(robot, student, frame, task, goal_world):
    """Live mocap goal-marker mode (pure goalpose, no reference trajectory): align IMU yaw to mocap yaw, lock the cube's
    90-deg turn so the student always sees the k=0 training mesh orientation (BOX_FRAMES[task['box_frame']]), align the
    student world to TRAINING_HEADING (-Y), and place the goal at goal_world XY with the box's floor height Z."""
    pose, _ = robot.mocap.get()
    robot.calib.align(pose, frame.imu_quat_wxyz)
    base, rot = robot.calib.pelvis(pose, frame.imu_quat_wxyz)
    box, box_rot = robot.calib.box(pose)
    H_base = Rotation.from_euler('z', -ultra_heading(rot.as_quat())).as_matrix()
    seen = H_base @ box_rot.as_matrix()
    target_frame = BOX_FRAMES[task['box_frame']]
    turns = [Rotation.from_euler('z', 90 * k, degrees=True).as_matrix() @ target_frame for k in range(4)]
    student.observation.box_frame = max(turns, key=lambda T: np.trace(target_frame.T @ seen @ T))
    student.world = align(base, rot.as_quat(), (0.0, 0.0), TRAINING_HEADING)
    student.reference = None
    end = np.array(goal_world, float).copy()
    end[2] = box[2]                       # goal sits at the physical box's resting floor height
    yaw = np.arctan2(*rot.apply([1, 0, 0])[1::-1]); d = end - base
    gx, gy = np.cos(yaw) * d[0] + np.sin(yaw) * d[1], -np.sin(yaw) * d[0] + np.cos(yaw) * d[1]
    print(f'goal marker attached: placement x {gx:+.2f} y {gy:+.2f} m (dist {np.hypot(gx, gy):.2f} m) from pelvis', flush=True)
    return end


def attach_trajectory(robot, student, frame, rows, task):
    """Align IMU yaw to mocap yaw while standing still, then lay the trajectory on the measured robot and box as
    sim/handover.deploy_episode does (ultra_student.attach): its frame-0 pelvis on the measured pelvis (the student's
    world), the cube turn nearest its frame-0 box as the box frame the student sees. 'full' plays its keyframes from the
    blend (student.reset) on time, whether or not the robot keeps up. Returns the goal = its end box (mocap world)."""
    pose, _ = robot.mocap.get()
    robot.calib.align(pose, frame.imu_quat_wxyz)
    base, rot = robot.calib.pelvis(pose, frame.imu_quat_wxyz)
    box, box_rot = robot.calib.box(pose)
    student.observation.box_frame, student.world = attach(rows, base, rot.as_quat(), box_rot.as_quat(),
                                                           BOX_FRAMES[task['box_frame']])
    student.reference = SparseReference(rows) if student.observation.full else None
    end = from_world(rows[-1, 7:10], student.world)
    end[2] = box[2]                       # the real box rests at its own start height (a crate reference ends lower)
    yaw = np.arctan2(*rot.apply([1, 0, 0])[1::-1]); d = end - base
    print(f'trajectory attached: placement x {np.cos(yaw) * d[0] + np.sin(yaw) * d[1]:.2f} '
          f'y {-np.sin(yaw) * d[0] + np.cos(yaw) * d[1]:+.2f} m from the pelvis', flush=True)
    return end


def student_episode(robot, sonic, joy, student, cfg, goal):
    """Handover, the student until an end condition, then back to SONIC. Returns (end, per-tick records).
    Ends: placed / timeout / chatter / operator_abort / mocap_lost hand back to SONIC; fall and damping latch DAMPING."""
    student.reset(); robot.box_z0 = None; atomic_token(robot.rt, 'handover.request', 'SWITCH_TO_UTOL')
    rec, end, rest, t0, blended, ready = [], None, 0, time.monotonic(), False, 10 ** 9
    next_t, prev_box, m_last, handed_back, t_end, down = time.monotonic(), None, None, False, 0.0, 0
    while end is None or not handed_back or robot.stage() in ('ACTIVE', 'UTOL_FINAL_HOLD'):
        next_t += STUDENT_DT; time.sleep(max(0, next_t - time.monotonic()))
        sonic.command(start=0, planner=0 if end is None else 1)   # no new pose frames: SONIC holds the last one
        frame = robot.poll(); st = robot.stage()
        if st == 'UTOL_BLEND' and not blended:
            student.reset(); blended, t0 = True, time.monotonic()      # history starts with the blend (as in sim)
        if st == 'DAMPING':               # Select or a bridge fault: motors are already damped
            end, handed_back = end or 'damping', True; print('\abridge DAMPING', bridge_status(robot.rt).get('reason')); break
        m = robot.student_measurement(frame, goal)
        if m is None:
            if m_last is None:            # lost before any measurement: no target was sent, so the bridge is still on SONIC
                end = 'mocap_lost'; print(f'\amocap lost before the handover: {robot.lost}; request withdrawn', flush=True)
                (robot.rt / 'handover.request').unlink(missing_ok=True); return_to_planner(robot, sonic, cfg)
                handed_back = True; break
            # markers hidden by a fall (2026-10-27 13:38: hanging in the harness at roll -70 deg, pelvis 0.525 m)
            # would otherwise hand the fallen robot to SONIC before the 0.3 s fall hold completes
            if end is None and m_last is not None and fallen(m_last, cfg):
                end, handed_back = 'fall', True
                (robot.rt / 'stop.request').touch(); print('\amocap lost while fallen: bridge -> DAMPING', flush=True)
            if end is None:
                end, t_end = 'mocap_lost', time.monotonic(); print(f'\amocap lost: {robot.lost}', flush=True)
                ready = planner_ready_count(cfg['sonic_log']); sonic.command(start=0, planner=1); sonic.planner(IDLE)
            m = m_last
        m_last = m
        q_des = student.act(m)
        robot.send_target(frame, q_des)
        edges = joy.read(robot.raw_remote)[3]
        box_v = 0 if prev_box is None else np.linalg.norm(m['box_pos'] - prev_box) / STUDENT_DT; prev_box = m['box_pos']
        fresh = robot.box_age < 0.05      # a held (hidden) box pose does not move: it must not count as resting
        rest = rest + 1 if fresh and np.linalg.norm(m['box_pos'] - goal) < 0.2 and box_v < 0.1 and m['box_pos'][2] < goal[2] + 0.05 else 0
        rec.append(dict(t=time.monotonic(), stage=st, q=m['q'], qd=m['qd'], gyro=m['omega_body'], imu=np.array(frame.imu_quat_wxyz),
                        base_pos=m['base_pos'], base_quat=m['base_quat_xyzw'], box_pos=m['box_pos'],
                        box_quat=m['box_quat_xyzw'], action=student.previous_action.copy(), q_des=q_des, box_age=robot.box_age))
        if end is None and blended and st == 'ACTIVE':
            down = down + 1 if fallen(m, cfg) else 0
            if down * STUDENT_DT >= cfg['fall_hold_s']:   # on the floor: damp the motors, never hand it to SONIC
                end, handed_back = 'fall', True
                (robot.rt / 'stop.request').touch(); print('\afall detected: bridge -> DAMPING', flush=True)
            elif rest >= 30:
                end = 'placed'
            elif time.monotonic() - t0 > cfg['student_timeout_s']:
                end = 'timeout'
            elif len(rec) > 16 and np.abs(np.diff([r['q_des'] for r in rec[-16:]], axis=0)).mean() > cfg['chatter_window15_rad']:
                # sustained chatter: mean |dq_des| over 15 ticks (0.25 s). Sim with friction, 48 refs: max 0.34
                # (successful runs included); the first real failure: median 0.42, max 0.64.
                end = 'chatter'
            elif 'B' in edges:
                end = 'operator_abort'
            if end and end != 'fall':
                print(f'student end: {end}; SONIC re-plans from the measured pose')
                ready, t_end = planner_ready_count(cfg['sonic_log']), time.monotonic()
                sonic.command(start=0, planner=1); sonic.planner(IDLE)
        if end and not handed_back and (planner_ready_count(cfg['sonic_log']) > ready
                                        or time.monotonic() - t_end > PLANNER_BACK_TIMEOUT_S):
            atomic_token(robot.rt, 'motion.complete', 'MOTION_REFERENCE_COMPLETE'); handed_back = True
        if end is None and not blended and time.monotonic() - t0 > 5:
            end = 'handover_not_started'; print(f'bridge did not start the blend within 5 s: {bridge_status(robot.rt)}')
            (robot.rt / 'handover.request').unlink(missing_ok=True); return_to_planner(robot, sonic, cfg)
            handed_back = True; break
        if end:
            sonic.planner(IDLE)
    return end, rec


def step_test_episode(robot, sonic, cfg, log_dir):
    """Handover to a constant ULTRA-default-pose target (training gains), PD steps, hand back to SONIC."""
    hold = lambda: robot.send_target(robot.poll(), C.DEFAULT_Q)
    atomic_token(robot.rt, 'handover.request', 'SWITCH_TO_UTOL')
    t_end = time.monotonic() + 5
    while robot.stage() != 'ACTIVE' and time.monotonic() < t_end:
        sonic.command(start=0, planner=0); hold(); time.sleep(STUDENT_DT)
    if robot.stage() != 'ACTIVE':
        print('handover did not complete:', bridge_status(robot.rt)); (robot.rt / 'handover.request').unlink(missing_ok=True)
        return_to_planner(robot, sonic, cfg); return
    step_test.run(robot, log_dir)
    if robot.stage() == 'DAMPING':
        return
    ready, t_end = planner_ready_count(cfg['sonic_log']), time.monotonic() + PLANNER_BACK_TIMEOUT_S
    while planner_ready_count(cfg['sonic_log']) <= ready and time.monotonic() < t_end:
        sonic.command(start=0, planner=1); sonic.planner(IDLE); hold(); time.sleep(STUDENT_DT)
    atomic_token(robot.rt, 'motion.complete', 'MOTION_REFERENCE_COMPLETE')
    t_end = time.monotonic() + 3
    while robot.stage() != 'SONIC_ACTIVE' and time.monotonic() < t_end:
        sonic.planner(IDLE); hold(); time.sleep(STUDENT_DT)
    print('step test done, back to SONIC:', robot.stage(), flush=True)


def return_to_planner(robot, sonic, cfg):
    """Never raises: while the planner is not back, SONIC keeps holding the last streamed pose (safe)."""
    ready, t_end = planner_ready_count(cfg['sonic_log']), time.monotonic() + 10
    while planner_ready_count(cfg['sonic_log']) <= ready and time.monotonic() < t_end:
        sonic.command(start=0, planner=1); sonic.planner(IDLE); time.sleep(0.02)
    print('SONIC planner back, walking enabled' if time.monotonic() < t_end else
          '\aSONIC planner did not report back within 10 s; it holds the last pose. Check sonic.log', flush=True)


def shadow_student(robot, student, frame, rows, task, log_dir, goal_world=None):
    """Suspended test 1: the student runs on live data at the SONIC rate, outputs are only logged."""
    if robot.calib.psi is None:
        if rows is None:
            robot.shadow_goal = attach_goal_marker(robot, student, frame, task, goal_world)
        else:
            robot.shadow_goal = attach_trajectory(robot, student, frame, rows, task)   # aligns the IMU yaw too
        student.reset()
    m = robot.student_measurement(frame, robot.shadow_goal)
    t = time.perf_counter(); q_des = student.act(m)
    with open(log_dir / 'shadow.jsonl', 'a') as f:
        f.write(json.dumps(dict(ms=round((time.perf_counter() - t) * 1e3, 2), q_des=q_des.round(4).tolist(),
                                q=np.round(m['q'], 4).tolist())) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=['infer', 'pose', 'step', 'full'], required=True)
    a = p.parse_args()
    cfg = load_config()
    try:
        main(cfg, a.stage)
    finally:
        # If the conductor dies while the student owns the motors, hand them back to SONIC:
        # the bridge would otherwise hold the last student target, which falls (sim: 3/4).
        if bridge_status(Path(cfg['runtime_dir'])).get('stage') == 'ACTIVE':
            SonicZmq().command(start=0, planner=1)
            atomic_token(Path(cfg['runtime_dir']), 'motion.complete', 'MOTION_REFERENCE_COMPLETE')
