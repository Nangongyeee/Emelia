"""Motive rigid bodies (natnet_bridge.py JSON over UDP) -> pelvis and box poses in one Z-up world.

Only relative poses reach the student, so the Motive origin never matters. Calibration
(calibration.json, written by calibrate.py) makes the marker frames irrelevant:

  pelvis orientation = Rz(psi) * R_imu        IMU gives roll/pitch exactly; psi aligns IMU yaw
                                              to the mocap yaw once, at handover
  pelvis heading     = horizontal direction of R_anchor @ pelvis_forward_in_anchor
  pelvis position    = p_anchor + R_pelvis @ anchor_to_pelvis_m
  box pose           = (p_box + R_box @ box_center_in_marker,  R_box @ R_marker_to_box)

No Euler angles anywhere except one atan2 for a heading.
"""
import json
import socket
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation as R

# natnet_bridge.py emits [Motive X, -Motive Z, Motive Y] (already Z-up); this is the measured setup.
NATNET_TO_WORLD = R.identity()


def rot_wxyz(q):
    return R.from_quat(np.roll(np.asarray(q, float), -1))


def heading(vector):
    return float(np.arctan2(vector[1], vector[0]))


class Mocap:
    """Latest anchor/box poses. A daemon thread keeps reading the UDP stream."""

    def __init__(self, port=15150, bind='0.0.0.0'):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((bind, port))
        self.latest, self.stamp, self.lock = None, 0.0, threading.Lock()
        self.last = {}                    # per body: (position, rotation, time) of its last tracked frame
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            packet = json.loads(self.sock.recv(16384))
            now = time.monotonic()
            pose = {name: (NATNET_TO_WORLD.apply(packet[name]['position_m']),
                           NATNET_TO_WORLD * rot_wxyz(packet[name]['quaternion_wxyz']) * NATNET_TO_WORLD.inv())
                    for name in ('anchor', 'box', 'goal') if name in packet and packet[name]['tracked']}
            with self.lock:
                for name, p in pose.items():
                    self.last[name] = (*p, now)
                if 'anchor' in pose and 'box' in pose:
                    self.latest, self.stamp = {'anchor': pose['anchor'], 'box': pose['box']}, now

    def get(self):
        """The last frame with both anchor and box tracked, and its age [s]."""
        with self.lock:
            return self.latest, time.monotonic() - self.stamp

    def get_goal(self):
        """Last tracked world position [m] of the optional 'goal' rigid body, and its age [s]."""
        with self.lock:
            if 'goal' not in self.last:
                return None, float('inf')
            return np.array(self.last['goal'][0], float), time.monotonic() - self.last['goal'][2]

    def get_each(self):
        """Each body's last tracked pose, and the age [s] of each: ({name: (position, rotation)}, {name: age})."""
        with self.lock:
            now = time.monotonic()
            return {k: v[:2] for k, v in self.last.items()}, {k: now - v[2] for k, v in self.last.items()}


class Calibration:
    def __init__(self, path):
        c = json.load(open(path))
        self.forward_in_anchor = np.array(c['pelvis_forward_in_anchor'])
        self.anchor_to_pelvis = np.array(c['anchor_to_pelvis_m'])
        self.box_center_in_marker = np.array(c['box_center_in_marker_m'])
        self.marker_to_box = R.from_matrix(c['marker_to_box_matrix'])
        self.psi = None                                   # IMU-yaw -> mocap-yaw, set by align()

    def pelvis_heading(self, anchor_rot):
        return heading(anchor_rot.apply(self.forward_in_anchor))

    def align(self, pose, imu_wxyz):
        """Call while standing still: fixes the constant yaw between IMU world and mocap world."""
        imu = rot_wxyz(imu_wxyz)
        self.psi = self.pelvis_heading(pose['anchor'][1]) - heading(imu.apply([1, 0, 0]))

    pelvis_z_offset = 0.0     # world-z correction, set from config.json (anchor sits below the pelvis origin)

    def pelvis(self, pose, imu_wxyz):
        rot = R.from_euler('z', self.psi) * rot_wxyz(imu_wxyz)
        return pose['anchor'][0] + rot.apply(self.anchor_to_pelvis) + [0, 0, self.pelvis_z_offset], rot

    def box(self, pose):
        p, r = pose['box']
        return p + r.apply(self.box_center_in_marker), r * self.marker_to_box
