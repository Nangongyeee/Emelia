"""PD step response on the real G1 (robot SUSPENDED), compared later with sim/step_sim.py.

Runs through the patched bridge's normal student path: SONIC stands -> SONIC tracks ULTRA's default pose ->
handover (0.3 s blend) -> this script holds ULTRA's default pose with training gains and, one joint at a time,
adds a +STEP rad step for 1 s, then returns for 1 s. Every state frame (~500 Hz) is logged.
The conductor then hands back to SONIC. Select = DAMPING at any time.
Run with: bash real/run.sh step
"""
import time
from pathlib import Path

import numpy as np

from hrsi_deploy import contract as C
from hrsi_deploy.bridge_ipc import atomic_token, bridge_status

JOINTS = ['waist_yaw_joint', 'left_shoulder_roll_joint', 'right_shoulder_roll_joint', 'left_shoulder_pitch_joint',
          'right_elbow_joint', 'right_hip_pitch_joint', 'waist_roll_joint']
STEP, HOLD_S, REST_S = 0.10, 1.0, 1.0


def run(robot, log_dir):
    """Called by the conductor once the bridge is in UTOL_BLEND/ACTIVE with a stationary robot."""
    rows, base = [], C.DEFAULT_Q.astype(float)
    schedule = []
    for name in JOINTS:
        schedule += [(None, REST_S), (C.JOINT_NAMES.index(name), HOLD_S)]
    schedule += [(None, REST_S)]
    for joint, seconds in schedule:
        target = base.copy()
        if joint is not None:
            target[joint] += STEP
            print(f'step {C.JOINT_NAMES[joint]} +{STEP} rad', flush=True)
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end:
            frame = robot.poll()
            st = bridge_status(robot.rt).get('stage', '')
            if st == 'DAMPING':
                print('bridge DAMPING:', bridge_status(robot.rt).get('reason')); return save(rows, log_dir)
            robot.send_target(frame, target)
            rows.append((time.monotonic(), -1 if joint is None else joint, *target, *frame.q, *frame.dq, *frame.tau_est))
            time.sleep(0.002)
    return save(rows, log_dir)


def save(rows, log_dir):
    a = np.array(rows)
    path = Path(log_dir) / 'step_test.npz'
    np.savez(path, t=a[:, 0], joint=a[:, 1], q_des=a[:, 2:31], q=a[:, 31:60], qd=a[:, 60:89], tau_est=a[:, 89:118],
             kp=C.KP, kd=C.KD, joints=np.array(JOINTS), step=STEP)
    print('saved', path, len(a), 'samples', flush=True)
    return path
