"""Why an episode ended, in numbers. robot/conductor.py prints it after every episode; offline:
python3 -m real.diagnose ~/xty/runs/<run>/episode01.npz [...]

Phases from the box height (z0 = its height at the first tick): lifted = above z0 + 0.10 m, put down = back below
z0 + 0.05 m after a lift. Times are from the student's first tick. The first line is the verdict (how and in which
phase it ended); the lines below are the numbers behind it, against the conductor's guards (robot/config.json).
"""
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from hrsi_deploy import contract as C


def diagnose(log, cfg):
    end, goal = str(log['end']), np.asarray(log['goal'])
    active = np.flatnonzero(log['stage'] == 'ACTIVE')
    a0 = active[0] if len(active) else 0
    ts = log['t'] - log['t'][a0]
    box, pelvis, q, q_des = log['box_pos'], log['base_pos'][:, 2], log['q'], log['q_des']
    R = Rotation.from_quat(log['base_quat'])
    tilt = np.degrees(np.arccos(np.clip(R.apply([0, 0, 1.])[:, 2], -1, 1)))
    roll = R.as_euler('xyz', degrees=True)[:, 0]
    dist = np.linalg.norm(box[:, :2] - goal[:2], axis=1)
    z0 = box[0, 2]
    lift = next((i for i in range(len(ts)) if box[i, 2] > z0 + .10), None)
    down = None if lift is None else next((i for i in range(lift, len(ts)) if box[i, 2] < z0 + .05), None)

    phase = ('before the lift' if lift is None else 'during the carry' if down is None else
             f'after the put-down ({dist[down]:.2f} m from the goal, {ts[-1] - ts[down]:.1f} s before the end)')
    push = 'push' in cfg['trajectory']                    # a push task: the box is meant to stay on the floor
    pull = 'pull' in cfg['trajectory']                    # a pull task: the box is meant to stay on the floor
    floor_task = push or pull
    task_label = 'pull' if pull else 'push'
    if end == 'placed':
        verdict = f'PLACED {dist[-1]:.2f} m from the goal' + (
            f' (lifted, though a {task_label} task)' if floor_task and lift is not None else
            ' (pushed there, never lifted)' if lift is None and not floor_task else '')
    elif end == 'timeout' and floor_task and lift is None:
        verdict = (f'TIMEOUT {task_label}ing: box moved {np.linalg.norm(box[-1, :2] - box[0, :2]):.2f} m, closest '
                   f'{dist.min():.2f} m to the goal')
    elif end in ('fall', 'damping'):
        past = (q > C.Q_UPPER + .1) | (q < C.Q_LOWER - .1)
        tail = slice(max(0, len(ts) - 20), None)
        if past[tail].any():
            j = np.flatnonzero(past[tail].any(0))[0]
            cause = f'{C.JOINT_NAMES[j]} past its limit + 0.1 rad (bridge)'
        elif (np.abs(roll[tail]) > cfg['fall_roll_deg']).any():
            cause = f'fall guard |roll| > {cfg["fall_roll_deg"]} deg'
        elif ((pelvis[tail] < cfg['fall_pelvis_z_m']) & (tilt[tail] > cfg['fall_tilt_deg'])).any():
            cause = (f'fall guard: pelvis {pelvis[tail].min():.2f} m < {cfg["fall_pelvis_z_m"]} and tilt '
                     f'{tilt[tail].max():.0f} > {cfg["fall_tilt_deg"]} deg')
        else:
            cause = 'bridge DAMPING (no guard condition in the log: see bridge.log)'
        verdict = f'{end.upper()} {phase}: {cause}'
    elif end == 'timeout' and lift is None:
        moved = np.linalg.norm(box[-1, :2] - box[0, :2])
        verdict = (f'PUSHED, never lifted: box moved {moved:.2f} m along the floor, top {box[:, 2].max() - z0:+.2f} m'
                   if moved > .2 else 'STALLED, never lifted')
    elif end == 'timeout' and down is None:
        verdict = f'TIMEOUT still carrying, closest {dist.min():.2f} m to the goal'
    elif end == 'timeout':
        verdict = (f'TIMEOUT after the put-down at the goal: the box did not settle' if dist[down] < .2 else
                   f'DROPPED {dist[down]:.2f} m from the goal')
    else:
        verdict = f'{end.upper()} {phase}'

    bent = next((i for i in range(a0, len(ts)) if tilt[i] > 25), None)
    s = slice(a0, None)
    lim = C.Q_UPPER[14]
    pinned = (q[s, 14] >= lim - .03).mean() * 100
    over = np.maximum(q_des[s] - C.Q_UPPER, C.Q_LOWER - q_des[s])
    dq = np.abs(np.diff(q_des[s], axis=0)).mean(1)
    w15 = np.convolve(dq, np.ones(15) / 15, 'valid').max() if len(dq) >= 15 else dq.max()
    lines = [verdict,
             '  timeline: ' + ' | '.join(
                 [f'crouched {ts[bent]:.1f} s' if bent is not None else 'never crouched'] +
                 ([f'lifted {ts[lift]:.1f} s (top {box[:, 2].max():.2f} m)'] if lift is not None else ['never lifted']) +
                 ([f'put down {ts[down]:.1f} s, {dist[down]:.2f} m from the goal'] if down is not None else []) +
                 [f'closest {dist.min():.2f} m', f'ended {ts[-1]:.1f} s ({end})']),
             f'  posture: pelvis min {pelvis[s].min():.2f} m, tilt max {tilt[s].max():.0f} deg, |roll| max {np.abs(roll[s]).max():.0f}'
             f' deg; fall guard: pelvis < {cfg["fall_pelvis_z_m"]} m and tilt > {cfg["fall_tilt_deg"]} deg, or |roll| >'
             f' {cfg["fall_roll_deg"]} deg, for {cfg["fall_hold_s"]} s',
             f'  waist: pitch at its {lim:.2f} rad limit {pinned:.0f}% of the student ticks; roll {q[s, 13].min():+.2f}..'
             f'{q[s, 13].max():+.2f} rad',
             f'  targets: beyond a joint limit on {int((over > 0).any(1).sum())}/{len(over)} ticks (worst '
             f'{C.JOINT_NAMES[over.max(0).argmax()]} {over.max():+.2f} rad over); jitter {dq.mean():.3f} rad/tick, max '
             f'15-tick {w15:.2f} (chatter guard {cfg["chatter_window15_rad"]})']
    if 'box_age' in log:
        lines.append(f'  mocap: box pose age max {np.max(log["box_age"]):.2f} s')
    return '\n'.join(lines)


if __name__ == '__main__':
    from real.conductor import load_config
    cfg = load_config()
    for path in sys.argv[1:]:
        print(f'== {path}\n{diagnose(np.load(path, allow_pickle=True), cfg)}')
