"""NumPy port of the student's observation construction.

Mirrors src/ultra_distill/student_core.py:conditions and
reused_dit/prior/observations.py:condition_from_query_history exactly:

raw frame (107): q(29) qd(29) omega_body(3) base_quat_xyzw(4) base_pos_w(3)
                 box_pos_w(3) box_quat_xyzw(4) goal_w(3) previous_action(29)
history: 11 raw frames, oldest first; the last one is the current query.

All object/goal quantities are expressed in the *current* base-yaw frame,
including the ten past box poses, so world-frame raw frames are stored and
re-expressed every tick.
"""
from __future__ import annotations

import numpy as np

from . import contract as C

Q = slice(0, 29)
QD = slice(29, 58)
OMEGA = slice(58, 61)
BASE_QUAT = slice(61, 65)
BASE_POS = slice(65, 68)
BOX_POS = slice(68, 71)
BOX_QUAT = slice(71, 75)
GOAL = slice(75, 78)
PREV_ACTION = slice(78, 107)


def quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True).clip(1e-8)
    x, y, z, w = np.moveaxis(q, -1, 0)
    tx, ty, tz = 2 * x, 2 * y, 2 * z
    twx, twy, twz = tx * w, ty * w, tz * w
    txx, txy, txz = tx * x, ty * x, tz * x
    tyy, tyz, tzz = ty * y, tz * y, tz * z
    m = np.stack([
        1 - (tyy + tzz), txy - twz, txz + twy,
        txy + twz, 1 - (txx + tzz), tyz - twx,
        txz - twy, tyz + twx, 1 - (txx + tyy),
    ], axis=-1)
    return m.reshape(q.shape[:-1] + (3, 3))


def yaw_from_quat_xyzw(q: np.ndarray) -> np.ndarray:
    x, y, z, w = np.moveaxis(np.asarray(q, dtype=np.float64), -1, 0)
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def yaw_matrix(yaw) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def rotation_6d(m: np.ndarray) -> np.ndarray:
    return m[..., :2, :].reshape(m.shape[:-2] + (6,))


def rotation_6d_to_matrix(d6: np.ndarray) -> np.ndarray:
    a1, a2 = d6[..., :3], d6[..., 3:6]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True).clip(1e-12)
    a2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 = a2 / np.linalg.norm(a2, axis=-1, keepdims=True).clip(1e-12)
    return np.stack([b1, b2, np.cross(b1, b2)], axis=-2)


def rotation_log(delta: np.ndarray) -> np.ndarray:
    v = 0.5 * np.array([delta[2, 1] - delta[1, 2], delta[0, 2] - delta[2, 0],
                        delta[1, 0] - delta[0, 1]])
    s = np.linalg.norm(v)
    c = np.clip((np.trace(delta) - 1) * 0.5, -1, 1)
    angle = np.arctan2(s, c)
    return v * (angle / s if s > 1e-7 else 1.0)


def proprio(raw: np.ndarray) -> np.ndarray:
    """[T,107] -> [T,93]: q-default, qd, omega, projected gravity, previous action."""
    R = quat_xyzw_to_matrix(raw[:, BASE_QUAT])
    gravity = np.einsum('tji,j->ti', R, np.array([0., 0., -1.]))
    return np.concatenate([raw[:, Q] - C.DEFAULT_Q, raw[:, QD], raw[:, OMEGA],
                           gravity, raw[:, PREV_ACTION]], axis=-1)


def build_condition(history: np.ndarray, size_cm: np.ndarray) -> dict[str, np.ndarray]:
    """[11,107] raw history -> physical (unnormalized) model inputs, batch 1."""
    history = np.asarray(history, dtype=np.float64)
    if history.shape != (C.HISTORY + 1, C.RAW_DIM) or not np.isfinite(history).all():
        raise ValueError(f'history must be finite [11,107], got {history.shape}')
    size = np.asarray(size_cm, dtype=np.float64).reshape(3)
    prop = proprio(history)
    base_pos = history[-1, BASE_POS]
    yaw = yaw_matrix(yaw_from_quat_xyzw(history[-1, BASE_QUAT]))
    box_pos = (history[:, BOX_POS] - base_pos) @ yaw              # R_yaw^T (p - b)
    box_rot = np.einsum('ji,tjk->tik', yaw, quat_xyzw_to_matrix(history[:, BOX_QUAT]))
    pose = np.concatenate([box_pos, rotation_6d(box_rot)], axis=-1)   # [11,9]
    goal = (history[-1, GOAL] - base_pos) @ yaw
    # Causal finite difference of the last two poses, both in the current frame.
    r_prev, r_now = rotation_6d_to_matrix(pose[-2, 3:]), rotation_6d_to_matrix(pose[-1, 3:])
    velocity = np.concatenate([(pose[-1, :3] - pose[-2, :3]) / C.CONTROL_DT,
                               rotation_log(r_now @ r_prev.T) / C.CONTROL_DT])
    current = np.concatenate([prop[-1], pose[-1], size, velocity, goal])
    objects = np.concatenate([pose[:-1], np.broadcast_to(size, (C.HISTORY, 3))], axis=-1)
    f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)[None]
    return {'current_context': f32(current), 'proprio_history': f32(prop[:-1]),
            'object_history': f32(objects), 'object_size_cm': f32(size)}


class RawHistory:
    """Rolling 11-frame raw buffer with the evaluation reset convention."""

    def __init__(self):
        self.frames: np.ndarray | None = None

    def reset(self, raw: np.ndarray) -> None:
        raw = np.asarray(raw, dtype=np.float64).copy()
        raw[PREV_ACTION] = 0.0
        self.frames = np.repeat(raw[None], C.HISTORY + 1, axis=0)

    def push(self, raw: np.ndarray) -> None:
        assert self.frames is not None, 'reset() first'
        self.frames = np.concatenate([self.frames[1:], np.asarray(raw, dtype=np.float64)[None]])

    @property
    def ready(self) -> bool:
        return self.frames is not None


def raw_frame(q, qd, omega_body, base_quat_xyzw, base_pos_w, box_pos_w, box_quat_xyzw,
              goal_w, previous_action) -> np.ndarray:
    raw = np.concatenate([q, qd, omega_body, base_quat_xyzw, base_pos_w, box_pos_w,
                          box_quat_xyzw, goal_w, previous_action]).astype(np.float64)
    if raw.shape != (C.RAW_DIM,):
        raise ValueError(f'raw frame must be 107-D, got {raw.shape}')
    return raw
