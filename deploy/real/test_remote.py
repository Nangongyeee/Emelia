"""Remote test (bridge READ_ONLY, motors never armed): every button press is echoed.

Y rings the terminal bell and prints the box-start check the conductor applies to Y.
Run with: bash real/run.sh remote
"""
import json
import time

import numpy as np

from hrsi_deploy.ultra_student import start_target
from real.conductor import Robot, in_envelope, load_config, load_trajectory
from real.sonic_zmq import Joystick

cfg = load_config()
task, rows = load_trajectory(cfg)
start = start_target(rows, task['box_frame'])[0]
robot, joy = Robot(cfg), Joystick()
print('press remote buttons (Y = callback), move the sticks; Ctrl+C to quit', flush=True)
t_print = 0
while True:
    time.sleep(0.01)
    robot.poll()
    lx, ly, rx, edges = joy.read(robot.raw_remote)
    for name in sorted(edges - {'Y'}):
        print(f'button {name}', flush=True)
    if 'Y' in edges:
        box = robot.box_in_robot_frame()
        inside = in_envelope(box, start, cfg)
        print(f'\a*** Y CALLBACK ***  box in robot frame {None if box is None else np.round(box, 2)}  '
              f'-> conductor would {"START" if inside else f"IGNORE (box not at the trajectory start {np.round(start, 2)})"}', flush=True)
    if time.monotonic() - t_print > 1:
        t_print = time.monotonic()
        print(f'  remote packets {robot.remote_packets:6d}  buttons 0x{robot.raw_remote[2:4].hex()}  '
              f'lx {lx:+.2f} ly {ly:+.2f} rx {rx:+.2f}', flush=True)
