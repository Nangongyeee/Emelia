"""G1 leg forward kinematics in numpy (the robot has no MuJoCo): lowest point and tilt of each sole with the pelvis at
the origin and its true attitude, from the IMU quaternion and the 29 joint angles (MuJoCo/SDK order).
Constants: robot/legs_g1.npz, exported from the training MJCF by tools/export_legs.py (same result as tools/feet.py).
"""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

L = dict(np.load(Path(__file__).with_name('legs_g1.npz')))


def feet(quat_xyzw, q):
    """quat_xyzw [N,4], q [N,29] -> lowest sole point z [N,2] (pelvis at the origin) and sole tilt from the floor
    plane [N,2] in deg; columns left, right."""
    low, tilt = [], []
    for s in range(2):
        rot, pos = R.from_quat(quat_xyzw), np.zeros((len(q), 3))
        for k in range(6):
            pos = pos + rot.apply(L['pos'][s, k])
            rot = rot * R.from_quat(L['quat_xyzw'][s, k]) * R.from_rotvec(L['axis'][s, k] * q[:, 6 * s + k, None])
        m = rot.as_matrix()
        low.append((m[:, 2] @ L['sole'][s].T).min(1) + pos[:, 2])
        tilt.append(np.degrees(np.arccos(np.clip(m[:, 2, 2], -1, 1))))
    return np.stack(low, 1), np.stack(tilt, 1)
