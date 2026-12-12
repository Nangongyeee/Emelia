"""SONIC (GR00T whole-body controller) re-implemented from gear_sonic_deploy.

planner (10 Hz, open loop in its own frame) -> 50 Hz reference
encoder(reference, base IMU quat) -> 64-D token
decoder(token, 10-tick proprio history) -> 29-D action -> q_des = default + scale * action

Joint order: MuJoCo/SDK order outside, IsaacLab order inside the networks.
Constants: gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/policy_parameters.hpp.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp


def _session(path):
    from .onnx_session import session  # sim only; the robot runs the real SONIC binary
    return session(path)

IL_TO_MJ = np.array([0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8, 11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28])
MJ_TO_IL = np.array([0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28])

_W = 20 * np.pi                                  # natural frequency used to derive the gains
_ARM = dict(a5020=0.003609725, a7520_14=0.010177520, a7520_22=0.025101925, a4010=0.00425)
_EFF = dict(a5020=25.0, a7520_14=88.0, a7520_22=139.0, a4010=5.0)
_MOTOR = ['a7520_22', 'a7520_22', 'a7520_14', 'a7520_22', 'a5020', 'a5020'] * 2 + ['a7520_14', 'a5020', 'a5020'] \
         + ['a5020'] * 5 + ['a4010'] * 2 + ['a5020'] * 5 + ['a4010'] * 2
_DOUBLE = np.zeros(29, bool); _DOUBLE[[4, 5, 10, 11, 13, 14]] = True     # ankles + waist roll/pitch: 2x gains
KP = np.array([_ARM[m] * _W ** 2 for m in _MOTOR]) * np.where(_DOUBLE, 2, 1)
KD = np.array([2 * 2 * _ARM[m] * _W for m in _MOTOR]) * np.where(_DOUBLE, 2, 1)
ACTION_SCALE = np.array([0.25 * _EFF[m] / (_ARM[m] * _W ** 2) for m in _MOTOR])
DEFAULT_Q = np.array([-0.312, 0, 0, 0.669, -0.363, 0] * 2 + [0, 0, 0]
                     + [0.2, 0.2, 0, 0.6, 0, 0, 0] + [0.2, -0.2, 0, 0.6, 0, 0, 0])

IDLE, SLOW_WALK = 0, 1
CONTEXT_Z = 0.788740


def heading(rot: R) -> R:
    m = rot.as_matrix()
    return R.from_euler('z', np.arctan2(m[1, 0], m[0, 0]))


class Planner:
    """planner_sonic.onnx: 4 context frames -> up to 64 frames at 30 Hz (root xyz, quat wxyz, 29 q)."""

    def __init__(self, path):
        self.session = _session(path)

    def __call__(self, context, mode, speed, move_dir, face_dir):
        f = lambda *a: np.array(a, dtype=np.float32).reshape(1, -1)
        out, n = self.session.run(None, dict(
            context_mujoco_qpos=context[None].astype(np.float32), target_vel=np.array([speed], np.float32),
            mode=np.array([mode], np.int64), movement_direction=f(*move_dir), facing_direction=f(*face_dir),
            random_seed=np.array([1234], np.int64), has_specific_target=np.zeros((1, 1), np.int64),
            specific_target_positions=np.zeros((1, 4, 3), np.float32), specific_target_headings=np.zeros((1, 4), np.float32),
            allowed_pred_num_tokens=np.array([[0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0]], np.int64), height=np.array([-1], np.float32)))
        return resample_50hz(out[0, :int(n[0])])


def resample_50hz(p30):
    """30 Hz planner rows -> 50 Hz reference dict (root pos, root quat xyzw, IsaacLab-order q and qd)."""
    n = len(p30)
    t = np.arange(int(n / 30 * 50)) * 0.6
    i0 = np.floor(t).astype(int); i1 = np.minimum(i0 + 1, n - 1); a = (t - i0)[:, None]
    lerp = lambda x: (1 - a) * x[i0] + a * x[i1]
    quats = R.from_quat(p30[:, [4, 5, 6, 3]])
    rot = R.concatenate([Slerp([0, 1], quats[[j, k]])([b]) for j, k, b in zip(i0, i1, a[:, 0])])
    q = lerp(p30[:, 7:])[:, MJ_TO_IL]
    qd = np.diff(q, axis=0, append=q[-1:]) * 50; qd[-1] = qd[-2]
    return dict(pos=lerp(p30[:, :3]), rot=rot, q=q, qd=qd)


class Sonic:
    def __init__(self, folder):
        self.planner = Planner(f'{folder}/planner_sonic.onnx')
        self.encoder = _session(f'{folder}/model_encoder.onnx')
        self.decoder = _session(f'{folder}/model_decoder.onnx')
        self.command = (IDLE, -1.0, (0, 0, 0), (1, 0, 0))

    # -- start / re-start (the operator's Start button) -------------------------
    def start(self, q_mj, base_quat_wxyz, keep_history=False):
        """Plan from the measured joints, align the planner heading to the current IMU heading.

        keep_history=True is what the real binary does on a streamed->planner switch: the planner
        re-initialises, but the decoder's 10-tick history and last action keep running.
        """
        context = np.zeros((4, 36)); context[:, 2] = CONTEXT_Z; context[:, 3] = 1; context[:, 7:] = q_mj
        self.command = (IDLE, -1.0, (0, 0, 0), (1, 0, 0))
        self.ref, self.cur, self.tick, self.tracking = self.planner(context, *self.command), 0, 0, False
        base = R.from_quat(np.roll(base_quat_wxyz, -1))
        self.delta = heading(base) * heading(self.ref['rot'][0]).inv()
        if not keep_history:
            self.last_action = np.zeros(29)
            self.history = [self._entry(q_mj, np.zeros(29), np.zeros(3), base, self.last_action)] * 10

    def track_pose(self, q_target_mj, seconds=2.0, start_q_mj=None):
        """Replace the planner reference by a min-jerk joint motion to a fixed pose, then hold it.

        Root orientation stays at the current reference frame, so SONIC keeps balancing in place
        while its joints move to q_target (e.g. the student's training initial pose).
        """
        self.command = (IDLE, -1.0, (0, 0, 0), (1, 0, 0))
        start = self.ref['q'][self.cur] if start_q_mj is None else np.asarray(start_q_mj)[MJ_TO_IL]
        r = np.clip(np.arange(int(seconds * 50) + 50) / (seconds * 50), 0, 1)[:, None]
        p = r ** 3 * (10 - 15 * r + 6 * r ** 2)
        q = (1 - p) * start + p * np.asarray(q_target_mj)[MJ_TO_IL]
        n = len(q)
        self.ref = dict(pos=np.repeat(self.ref['pos'][self.cur][None], n, 0), rot=R.concatenate([self.ref['rot'][self.cur]] * n),
                        q=q, qd=np.diff(q, axis=0, append=q[-1:]) * 50)
        self.cur, self.tracking = 0, True

    def set_command(self, mode, speed=-1.0, move_dir=(0, 0, 0), face_dir=(1, 0, 0)):
        """Directions are world-frame unit vectors; converted into the planner frame."""
        to_planner = lambda v: self.delta.inv().apply(np.asarray(v, float)) if np.any(v) else np.zeros(3)
        self.command = (mode, speed, to_planner(move_dir), to_planner(face_dir))
        self._replan()

    # -- one 50 Hz tick ----------------------------------------------------------
    def act(self, q_mj, dq_mj, gyro, base_quat_wxyz):
        base = R.from_quat(np.roll(base_quat_wxyz, -1))
        self.history = self.history[1:] + [self._entry(q_mj, dq_mj, gyro, base, self.last_action)]
        token = self.encoder.run(None, {'obs_dict': self._encoder_obs(base)[None].astype(np.float32)})[0][0]
        h = self.history
        obs = np.concatenate([token, *[e[2] for e in h], *[e[0] for e in h], *[e[1] for e in h],
                              *[e[4] for e in h], *[e[3] for e in h]])
        action = self.decoder.run(None, {'obs_dict': obs[None].astype(np.float32)})[0][0]
        self.last_action = action
        self.tick += 1
        if self.command[0] != IDLE and self.tick % 50 == 0 and not self.tracking:   # moving modes replan every 1 s
            self._replan()
        self.cur = min(self.cur + 1, len(self.ref['q']) - 1)
        return DEFAULT_Q + ACTION_SCALE * action[IL_TO_MJ]

    def _entry(self, q_mj, dq_mj, gyro, base, last_action):
        gravity = base.inv().apply([0, 0, -1.0])
        return ((q_mj - DEFAULT_Q)[MJ_TO_IL], np.asarray(dq_mj)[MJ_TO_IL], np.asarray(gyro), gravity, last_action)

    def _encoder_obs(self, base):
        frames = np.minimum(self.cur + 5 * np.arange(10), len(self.ref['q']) - 1)
        rel = [(base.inv() * self.delta * self.ref['rot'][int(f)]).as_matrix()[:, :2].reshape(6) for f in frames]
        obs = np.zeros(1762)
        obs[4:294] = self.ref['q'][frames].reshape(-1)
        obs[294:584] = self.ref['qd'][frames].reshape(-1)
        obs[601:661] = np.concatenate(rel)
        return obs

    def _replan(self):
        """Context = current plan two ticks ahead at 30 Hz spacing; cross-fade over 8 frames."""
        old, cur = self.ref, self.cur
        t = (cur + 2) / 50 + np.arange(4) / 30
        idx = np.minimum(t * 50, len(old['q']) - 1)
        i0 = np.floor(idx).astype(int); i1 = np.minimum(i0 + 1, len(old['q']) - 1); a = (idx - i0)[:, None]
        context = np.zeros((4, 36))
        context[:, :3] = (1 - a) * old['pos'][i0] + a * old['pos'][i1]
        context[:, 3:7] = np.roll(old['rot'][i0].as_quat(), 1, axis=1)
        context[:, 7 + MJ_TO_IL] = (1 - a) * old['q'][i0] + a * old['q'][i1]
        new = self.planner(context, *self.command)
        n_new = len(new['q'])
        f = np.arange(2 + n_new)
        fo = np.minimum(f + cur, len(old['q']) - 1); fn = np.clip(f - 2, 0, n_new - 1)
        w = np.clip((f - 2) / 8, 0, 1)[:, None]
        merged = {k: (1 - w) * old[k][fo] + w * new[k][fn] for k in ('pos', 'q', 'qd')}
        merged['rot'] = R.concatenate([Slerp([0, 1], R.concatenate([old['rot'][int(i)], new['rot'][int(j)]]))([float(b)])
                                       for i, j, b in zip(fo, fn, w[:, 0])])
        self.ref, self.cur = merged, 0
