"""Frozen inference contract of the gen4 student (ULTRA v5 large-box carry).

Every number here is copied from the training code, not tuned for hardware:

* joint order / default pose: third_party/ultra/sim2sim_teacher.py JOINT_NAMES_29,
  ultra_g1_retarget.py init_dof, configs/student_manifests/normalizer_values.json
* PD gains, effort limits: third_party/ultra/env/tasks/humanoid_g1.py:230-255
* action -> target: humanoid.py:495-501, q_des = 3 * clip(a, -1, 1) (absolute angle,
  _initial_dof_pos is zero), torque clipped to 0.8 * effort in simulation
* control period: sim dt 1 ms x controlFrequencyInv 17
"""
from __future__ import annotations

import numpy as np

JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
N_JOINTS = 29

CONTROL_DT = 0.017
ACTION_SCALE = 3.0
SIM_EFFORT_FRACTION = 0.8

DEFAULT_Q = np.array([
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
    0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0,
], dtype=np.float32)

KP = np.array([
    40.179238, 99.098428, 40.179238, 99.098428, 28.501246, 28.501246,
    40.179238, 99.098428, 40.179238, 99.098428, 28.501246, 28.501246,
    40.179238, 28.501246, 28.501246,
    14.250623, 14.250623, 14.250623, 14.250623, 14.250623, 16.778327, 16.778327,
    14.250623, 14.250623, 14.250623, 14.250623, 14.250623, 16.778327, 16.778327,
], dtype=np.float32)

KD = np.array([
    2.557890, 6.308802, 2.557890, 6.308802, 1.814446, 1.814446,
    2.557890, 6.308802, 2.557890, 6.308802, 1.814446, 1.814446,
    2.557890, 1.814446, 1.814446,
    0.907223, 0.907223, 0.907223, 0.907223, 0.907223, 1.068142, 1.068142,
    0.907223, 0.907223, 0.907223, 0.907223, 0.907223, 1.068142, 1.068142,
], dtype=np.float32)

ARMATURE = np.array([
    0.010178, 0.025102, 0.010178, 0.025102, 0.007219, 0.007219,
    0.010178, 0.025102, 0.010178, 0.025102, 0.007219, 0.007219,
    0.010178, 0.007219, 0.007219,
    0.003610, 0.003610, 0.003610, 0.003610, 0.003610, 0.004250, 0.004250,
    0.003610, 0.003610, 0.003610, 0.003610, 0.003610, 0.004250, 0.004250,
], dtype=np.float32)

EFFORT_LIMIT = np.array([
    88, 139, 88, 139, 50, 50,
    88, 139, 88, 139, 50, 50,
    88, 50, 50,
    25, 25, 25, 25, 25, 5, 5,
    25, 25, 25, 25, 25, 5, 5,
], dtype=np.float32)

Q_LOWER = np.array([
    -2.5307, -0.5236, -2.7576, -0.087267, -0.87267, -0.2618,
    -2.5307, -2.9671, -2.7576, -0.087267, -0.87267, -0.2618,
    -2.618, -0.52, -0.52,
    -3.0892, -1.5882, -2.618, -1.0472, -1.972222, -1.614430, -1.614430,
    -3.0892, -2.2515, -2.618, -1.0472, -1.972222, -1.614430, -1.614430,
], dtype=np.float32)

Q_UPPER = np.array([
    2.8798, 2.9671, 2.7576, 2.8798, 0.5236, 0.2618,
    2.8798, 0.5236, 2.7576, 2.8798, 0.5236, 0.2618,
    2.618, 0.52, 0.52,
    2.6704, 2.2515, 2.618, 2.0944, 1.972222, 1.614430, 1.614430,
    2.6704, 1.5882, 2.618, 2.0944, 1.972222, 1.614430, 1.614430,
], dtype=np.float32)

# The bridge only accepts targets inside this range: the full joint range since 2026-11-01 (robot/bridge/patch_bridge.py
# 10; the inner 90% before). Same float32 arithmetic as the bridge's SafePositionLower/Upper, so its bounds are these.
_CENTER = 0.5 * (Q_LOWER + Q_UPPER)
_HALF = 0.5 * (Q_UPPER - Q_LOWER)
SAFE_Q_LOWER = (_CENTER - _HALF).astype(np.float32)
SAFE_Q_UPPER = (_CENTER + _HALF).astype(np.float32)

# Task conditioning for large-box carry: intent carry = 0, object-local mesh
# extent in cm (largebox_100_100_100.obj extents x ballSize 1.0 x 100).
INTENT_CARRY = 0
TRAINING_LARGEBOX_SIZE_CM = np.array([47.115421, 45.873013, 40.789548], dtype=np.float32)
# That mesh is a scanned box whose faces are not along its axes (fitted to the mesh normals, 2026-10-24):
# rows = face axes in mesh coordinates, the third one vertical; faces 32.4 x 34.3 x 36.4 cm.
TRAINING_LARGEBOX_FACES = np.array([[0.882726, 0.466132, 0.059285],
                                    [-0.452222, 0.877021, -0.162266],
                                    [-0.127632, 0.116427, 0.984964]])
# The face frame in the pelvis-yaw frame at lift in 119 of the 228 references (the other 109: this one turned
# 90/180/270 deg about vertical). Face axis 1 points left, 2 forward, 3 down: the references carry the mesh upside down.
TRAINING_LARGEBOX_FACES_AT_LIFT = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1.0]])
# Box actor origin relative to its mesh bounds (obj bounds z in [-0.1982, 0.2097]).
TRAINING_LARGEBOX_ORIGIN_ABOVE_BOTTOM_M = 0.19819215

# Model tensor shapes (batch 1).
HISTORY = 10
PROPRIO_DIM = 93
CURRENT_DIM = 114
OBJECT_HISTORY_DIM = 12
RAW_DIM = 107


WAIST = slice(12, 15)


def deploy_gains(waist_kp_scale=1.0, waist_kd_scale=1.0, gain_set='ultra'):
    """Training gains (or SONIC's, for diagnosis) with the waist rescaled; the bridge is compiled with the same values."""
    if gain_set == 'sonic':                  # exactly what the SONIC binary sends; no waist rescaling
        from .sonic import KP as SONIC_KP, KD as SONIC_KD
        return SONIC_KP.astype(np.float32), SONIC_KD.astype(np.float32)
    kp, kd = KP.copy(), KD.copy()
    kp[WAIST] *= waist_kp_scale; kd[WAIST] *= waist_kd_scale
    return kp, kd


def action_to_target(action: np.ndarray) -> np.ndarray:
    """Absolute PD target exactly as ULTRA computes it."""
    return ACTION_SCALE * np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)


# HRSI_EXECUTOR=sonic (robot/run.sh exports config.json "executor"): the SONIC-token student (sonicq, 2026-10-29) runs
# at 50 Hz with SONIC's gains and the 7520-22 hip pitch, as in its IsaacGym training. Unset = the ULTRA students.
import os as _os
EXECUTOR = _os.environ.get('HRSI_EXECUTOR', 'ultra')
if EXECUTOR == 'sonic':
    from .sonic import KP as _SONIC_KP, KD as _SONIC_KD
    CONTROL_DT = .020
    KP, KD = _SONIC_KP.astype(np.float32), _SONIC_KD.astype(np.float32)
    ARMATURE = ARMATURE.copy(); ARMATURE[[0, 6]] = .025102
    EFFORT_LIMIT = EFFORT_LIMIT.copy(); EFFORT_LIMIT[[0, 6]] = 139.
    SIM_EFFORT_FRACTION = 1.
PHYSICS_DT = .001
CONTROL_SUBSTEPS = round(CONTROL_DT / PHYSICS_DT)
