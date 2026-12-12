"""Drive the SONIC binary (--input-type zmq_manager) over its packed-ZMQ protocol.

Wire format (zmq_packed_message_subscriber.hpp): topic + 1280-byte null-padded JSON header
+ concatenated little-endian field blobs. SONIC's SUB sockets connect to the PUB bound here.
Topics: command {start, stop, planner}, planner {mode, movement, facing, speed, height},
pose v1 {joint_pos, joint_vel [N,29] IsaacLab order, body_quat [N,4] wxyz, frame_index [N]}.
`stop` is never sent: SONIC exits and its final command is damping.
"""
import json

import numpy as np
import zmq

from hrsi_deploy.sonic import MJ_TO_IL

HEADER = 1280
DTYPE = {np.dtype('<f4'): 'f32', np.dtype('<i4'): 'i32', np.dtype('<i8'): 'i64', np.dtype('u1'): 'u8'}
IDLE, SLOW_WALK = 0, 1


def pack(topic, fields, v=1):
    meta, blobs = [], []
    for name, value, dtype in fields:
        a = np.ascontiguousarray(np.asarray(value, dtype=dtype)).reshape(np.shape(value) or (1,))
        meta.append(dict(name=name, dtype=DTYPE[a.dtype], shape=list(a.shape)))
        blobs.append(a.tobytes())
    header = json.dumps(dict(v=v, endian='le', count=1, fields=meta), separators=(',', ':')).encode()
    return topic + header.ljust(HEADER, b'\0') + b''.join(blobs)


class SonicZmq:
    def __init__(self, address='tcp://127.0.0.1:5556'):
        self.pub = zmq.Context.instance().socket(zmq.PUB)
        self.pub.bind(address)

    def command(self, start, planner):
        self.pub.send(pack(b'command', [('start', [int(start)], 'u1'), ('stop', [0], 'u1'), ('planner', [int(planner)], 'u1')]))

    def planner(self, mode, movement=(0, 0, 0), facing=(1, 0, 0), speed=-1.0):
        self.pub.send(pack(b'planner', [('mode', [mode], '<i4'), ('movement', movement, '<f4'), ('facing', facing, '<f4'),
                                        ('speed', [speed], '<f4'), ('height', [-1.0], '<f4')]))

    def pose(self, q_mj_frames, first_index):
        """Frames [first_index, first_index + N) of a joint trajectory; upright, current-heading root."""
        q = np.asarray(q_mj_frames)[:, MJ_TO_IL]
        qd = np.diff(q, axis=0, append=q[-1:]) * 50
        n = len(q)
        self.pub.send(pack(b'pose', [('joint_pos', q, '<f4'), ('joint_vel', qd, '<f4'),
                                     ('body_quat', np.tile([1.0, 0, 0, 0], (n, 1)), '<f4'),
                                     ('frame_index', first_index + np.arange(n), '<i8')], v=1))


def min_jerk_pose_trajectory(q_from, q_to, seconds, hold_seconds, hz=50):
    r = np.clip(np.arange(int((seconds + hold_seconds) * hz)) / (seconds * hz), 0, 1)[:, None]
    return np.asarray(q_from) + (np.asarray(q_to) - q_from) * r ** 3 * (10 - 15 * r + 6 * r ** 2)


class Joystick:
    """Unitree wireless_remote bytes -> SONIC planner command (same mapping as SONIC's gamepad)."""
    BUTTONS = dict(R1=0, L1=1, start=2, select=3, R2=4, L2=5, A=8, B=9, X=10, Y=11)

    def __init__(self):
        self.facing, self.pressed = 0.0, set()

    def read(self, raw):
        buttons = int.from_bytes(raw[2:4], 'little')
        lx, rx, ry, _, ly = np.frombuffer(raw[4:24], '<f4')
        now = {k for k, b in self.BUTTONS.items() if buttons >> b & 1}
        edges, self.pressed = now - self.pressed, now
        return lx, ly, rx, edges

    def planner_command(self, lx, ly, rx, dt=0.02):
        """Planner frame: x = robot heading at planner init. Left stick moves, right stick turns."""
        if abs(rx) > 0.05:
            self.facing -= 2.0 * rx * dt
        face = (np.cos(self.facing), np.sin(self.facing), 0)
        mag = np.hypot(lx, ly)
        if mag < 0.05:
            return IDLE, (0, 0, 0), face, -1.0
        heading = np.arctan2(ly, lx) - np.pi / 2 + self.facing
        return SLOW_WALK, (np.cos(heading), np.sin(heading), 0), face, float(np.clip(0.2 + 0.6 * mag, 0.2, 0.8))
