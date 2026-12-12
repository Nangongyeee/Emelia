"""Mocap calibration, written into robot/calibration.json (only the measured part is replaced).

Box  (robot not needed):  bash real/run.sh calib
  A  box flat on the floor inside a taped outline
  B  rotated 180 deg about vertical, back inside the outline
  C  from A, slid ~0.3 m straight along one of its edges (any edge of the 40 cm cube)
  centre xy = midpoint of A and B (fixed point of the 180 deg turn), box x axis = direction A->C,
  centre z = floor + height/2. Marker placement and marker-frame orientation therefore do not matter.

Pelvis forward axis + anchor height (robot walking under SONIC, conductor WALK phase), redo both after re-creating the
anchor rigid body or re-attaching its markers:
  remote X -> walk straight forward >= 1 m -> remote X     (save_forward_axis, save_anchor_offset below)
Pelvis position = anchor + R_pelvis anchor_to_pelvis_m (anchor_offset below; the walk fits its z, a carry also its x):
  python3 -m real.calibrate anchor ~/xty/runs/<date>/episode01.npz [...]    writes x and z fitted on carries
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from real import legs

PATH = Path(__file__).with_name('calibration.json')
CONFIG = json.loads(''.join(l for l in open(Path(__file__).with_name('config.json')) if not l.lstrip().startswith('//')))
SOLE_SINK_M = 0.005     # the sole sits 0.5 cm in the floor: sim control of tools/anchor_offset.py (2026-10-27)


def update(**values):
    calib = json.load(open(PATH)); calib.update(values); calib.pop('note', None)
    json.dump(calib, open(PATH, 'w'), indent=2)


def save_forward_axis(anchor_start, anchor_end):
    """anchor_*: (position, Rotation) of the anchor rigid body before/after a straight walk."""
    d = anchor_end[0] - anchor_start[0]; d[2] = 0
    if np.linalg.norm(d) < 1.0:
        return f'walk only {np.linalg.norm(d):.2f} m, need >= 1 m; not saved'
    forward = anchor_start[1].inv().apply(d / np.linalg.norm(d))
    update(pelvis_forward_in_anchor=forward.tolist(), walk_distance_m=float(np.linalg.norm(d)))
    return f'saved pelvis forward axis {np.round(forward, 3)} from a {np.linalg.norm(d):.2f} m walk'


def anchor_offset(anchor_z, quat_xyzw, q, d):
    """anchor_to_pelvis_m from the feet. With the lower sole flat (< 4 deg) the true pelvis height is floor_z minus that
    sole's lowest point (pelvis attitude + joint angles, robot/legs.py). pelvis = anchor + R d, so R[2] . d = true
    height - anchor z per tick. Fits d_z; d_x too once the pelvis pitch spans > 20 deg (a carry; a walk stays upright).
    d_y (needs roll) and, without that pitch, d_x stay as given. Returns (d or None, one-line summary)."""
    low, tilt = legs.feet(quat_xyzw, q)
    i, lower = np.arange(len(q)), low.argmin(1)
    ok = (tilt[i, lower] < 4) & (anchor_z > 0.3)
    if ok.sum() < 50:
        return None, f'anchor offset: only {ok.sum()} flat-foot ticks'
    rz = R.from_quat(quat_xyzw[ok]).as_matrix()[:, 2]                   # world-z row of the pelvis attitude
    b = CONFIG['floor_z'] - low[i, lower][ok] - SOLE_SINK_M - anchor_z[ok]
    pitch = np.degrees(np.arcsin(np.clip(-rz[:, 0], -1, 1)))
    d = np.array(d, float)
    if np.ptp(pitch) > 20:
        d[[0, 2]] = np.linalg.lstsq(rz[:, [0, 2]], b - rz[:, 1] * d[1], rcond=None)[0]
    else:
        d[2] = np.median((b - rz[:, :2] @ d[:2]) / rz[:, 2])
    return d, (f'anchor_to_pelvis_m {np.round(d, 3).tolist()} from {ok.sum()} flat-foot ticks, pelvis pitch '
               f'{pitch.min():+.0f}..{pitch.max():+.0f} deg ({"x and z" if np.ptp(pitch) > 20 else "z only"}), '
               f'residual {(b - rz @ d).std() * 100:.1f} cm')


def save_anchor_offset(anchor_z, quat_xyzw, q, d):
    new, text = anchor_offset(anchor_z, quat_xyzw, q, d)
    if new is None:
        return text + ', not saved'
    update(anchor_to_pelvis_m=new.tolist())
    return f'saved {text} (was {np.round(d, 3).tolist()})'


def episode_anchor(path):
    """anchor z, pelvis quat, q of a conductor episode log (its pelvis = anchor + R anchor_to_pelvis)."""
    e = np.load(path)
    rz = R.from_quat(e['base_quat']).as_matrix()[:, 2]
    return e['base_pos'][:, 2] - rz @ e['anchor_to_pelvis'] - e['pelvis_z_offset'], e['base_quat'], e['q']


def mean_box_pose(mocap, seconds=2.0):
    ps, rs, t_end = [], [], time.monotonic() + seconds
    while time.monotonic() < t_end:
        pose, age = mocap.get()
        if pose is not None and age < 0.05:
            ps.append(pose['box'][0]); rs.append(pose['box'][1].as_quat())
        time.sleep(0.01)
    return np.mean(ps, 0), R.from_quat(rs).mean(), len(ps)


def box():
    from real.mocap import Mocap
    mocap, poses = Mocap(), {}
    for step, text in [('A', 'box flat inside the taped outline'), ('B', 'rotated 180 deg, back inside the outline'),
                       ('C', 'from A, slid ~0.3 m straight along one edge')]:
        input(f'{step}: {text}, hands off, then Enter ')
        poses[step] = mean_box_pose(mocap)
        print(f'   {poses[step][2]} frames, marker at {np.round(poses[step][0], 3)}')
    (pa, ra, _), (pb, _, _), (pc, _, _) = poses['A'], poses['B'], poses['C']
    center = np.array([*(0.5 * (pa[:2] + pb[:2])), CONFIG['floor_z'] + CONFIG['box_size_cm'][2] / 200])
    x = pc - pa
    box_at_a = R.from_euler('z', np.arctan2(x[1], x[0]))
    update(box_center_in_marker_m=ra.inv().apply(center - pa).tolist(),
           marker_to_box_matrix=(ra.inv() * box_at_a).as_matrix().tolist(),
           box_checks=dict(slide_m=float(np.linalg.norm(x[:2])), marker_height_A_minus_B_m=float(pa[2] - pb[2]),
                           marker_tilt_deg=float(np.degrees(np.arccos(ra.apply([0, 0, 1])[2])))))
    print('saved box calibration:', json.dumps(json.load(open(PATH)), indent=1))


if __name__ == '__main__':
    if sys.argv[1:2] == ['anchor']:          # x and z of the anchor offset from carries (the pelvis pitches 40-50 deg)
        z, quat, q = (np.concatenate(v) for v in zip(*map(episode_anchor, sys.argv[2:])))
        print(save_anchor_offset(z, quat, q, json.load(open(PATH))['anchor_to_pelvis_m']))
    else:
        box()
