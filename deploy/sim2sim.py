#!/usr/bin/env python3
"""Standalone MuJoCo Sim2Sim for Emelia (GR_e16000.onnx).

Runs the self-contained GR_e16000.onnx deployment policy (destination-only,
50 Hz control in 1 kHz MuJoCo physics) on Unitree G1 across all 5 core
locomanipulation tasks:
  - largebox_carry
  - smallbox_carry
  - plasticbox_push
  - largebox_push
  - plasticbox_carry

Default mode is headless: specify a task and a target goal pose (x, y) within
the reachable range, and this script renders a MuJoCo MP4 video.

Examples:
  python deploy/sim2sim.py --task largebox_carry --goal 1.2 0.3 --out demo.mp4
  python deploy/sim2sim.py --task plasticbox_push --goal 1.0 -0.4 --out push.mp4
  python deploy/sim2sim.py --task largebox_carry --goal 1.2 0.3 --viewer
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

os.environ["HRSI_EXECUTOR"] = "sonic"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

DEPLOY_DIR = Path(__file__).resolve().parent
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from hrsi_deploy import contract as C
from hrsi_deploy.sonic import DEFAULT_Q as SONIC_DEFAULT_Q
from hrsi_deploy.ultra_student import BOX_FRAMES, UltraStudent, align

ASSETS_DIR = DEPLOY_DIR / "assets"
DEFAULT_MODEL = DEPLOY_DIR / "models" / "GR_e16000.onnx"

# Nominal training object physics (matching IsaacGym / fixed_id_physics.json)
OBJECTS = {
    "largebox": {
        "asset": "largebox_100_100_100",
        "size_cm": [47.115421, 45.873013, 40.789548],
        "mass_kg": 0.9485126733779907,
        "friction": 0.6,
        "box_frame": "training",
        "rgba": "0.85 0.60 0.30 1",
    },
    "smallbox": {
        "asset": "smallbox_100_100_100",
        "size_cm": [38.488955, 43.584460, 23.528662],
        "mass_kg": 0.3158015310764313,
        "friction": 0.6,
        "box_frame": "measured",
        "rgba": "0.78 0.56 0.34 1",
    },
    "plasticbox": {
        "asset": "plasticbox_100_100_100",
        "size_cm": [55.500050, 27.800152, 38.521540],
        "mass_kg": 1.2893720865249634,
        "friction": 0.6,
        "box_frame": "crate",
        "rgba": "0.24 0.55 0.78 1",
        "collision_center_m": [0.00137882, 0.00652641, -0.00280434],
        "inertia_diagonal": [0.02424833433633371, 0.04904088688146457, 0.04140070621381619],
    },
}

# Verified 5-task specs and reachable radial goal bounds (m) relative to robot start
TASKS = {
    "largebox_carry":   {"task_id": 0, "object": "largebox",   "intent": 0, "r_min": 0.45, "r_max": 2.40, "default_goal": (1.2, 0.3)},
    "smallbox_carry":   {"task_id": 1, "object": "smallbox",   "intent": 0, "r_min": 0.45, "r_max": 2.20, "default_goal": (1.1, -0.3)},
    "plasticbox_push":  {"task_id": 2, "object": "plasticbox", "intent": 1, "r_min": 0.45, "r_max": 1.80, "default_goal": (1.0, 0.2)},
    "largebox_push":    {"task_id": 3, "object": "largebox",   "intent": 1, "r_min": 0.45, "r_max": 1.70, "default_goal": (1.0, -0.2)},
    "plasticbox_carry": {"task_id": 4, "object": "plasticbox", "intent": 0, "r_min": 0.45, "r_max": 2.60, "default_goal": (1.3, 0.4)},
}


def load_obj_vertices(obj_path: Path) -> np.ndarray:
    verts = []
    with obj_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.asarray(verts, dtype=np.float64)


def build_scene_xml(obj_name: str, offwidth: int = 960, offheight: int = 540) -> tuple[str, np.ndarray]:
    spec = OBJECTS[obj_name]
    g1_xml = (ASSETS_DIR / "g1" / "g1_29dof.xml").read_text(encoding="utf-8")
    meshdir = (ASSETS_DIR / "g1" / "meshes").as_posix()
    g1_xml = g1_xml.replace('meshdir="meshes"', f'meshdir="{meshdir}"')

    obj_path = ASSETS_DIR / "objects" / spec["asset"] / f"{spec['asset']}.obj"
    if not obj_path.exists():
        raise FileNotFoundError(f"Missing object mesh: {obj_path}")

    if "collision_center_m" in spec:
        cx, cy, cz = spec["collision_center_m"]
        hx, hy, hz = [s / 200.0 for s in spec["size_cm"]]
        ix, iy, iz = spec["inertia_diagonal"]
        corners = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T * np.asarray(spec["size_cm"]) / 200.0
        vertices = corners + np.asarray(spec["collision_center_m"])
        box_body = f'''
    <body name="box" pos="0.45 0 0.2">
      <freejoint name="box_free"/>
      <inertial pos="{cx:.6f} {cy:.6f} {cz:.6f}" mass="{spec["mass_kg"]:.6f}" diaginertia="{ix:.8f} {iy:.8f} {iz:.8f}"/>
      <geom name="box_geom" type="box" pos="{cx:.6f} {cy:.6f} {cz:.6f}" size="{hx:.6f} {hy:.6f} {hz:.6f}"
            friction="{spec["friction"]} 0.01 0.01" condim="3" solimp="0.99 0.99 0.01" solref="0.01 1"
            rgba="0 0 0 0" mass="0"/>
      <geom name="box_visual" type="mesh" mesh="box_mesh" contype="0" conaffinity="0" rgba="{spec["rgba"]}" mass="0"/>
    </body>'''
    else:
        vertices = load_obj_vertices(obj_path)
        box_body = f'''
    <body name="box" pos="0.45 0 0.2">
      <freejoint name="box_free"/>
      <geom name="box_geom" type="mesh" mesh="box_mesh" mass="{spec["mass_kg"]:.6f}"
            friction="{spec["friction"]} 0.01 0.01" condim="3" solimp="0.99 0.99 0.01" solref="0.01 1"
            rgba="{spec["rgba"]}"/>
    </body>'''

    extra = f'''
  <asset><mesh name="box_mesh" file="{obj_path.as_posix()}"/></asset>
  <worldbody>{box_body}
    <body name="goal_marker" mocap="true" pos="1 0 0.01">
      <geom type="cylinder" size="0.20 0.006" rgba="0.18 0.88 0.45 0.45" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <visual><global offwidth="{offwidth}" offheight="{offheight}"/></visual>
</mujoco>'''
    return re.sub(r"</mujoco>\s*$", extra, g1_xml), vertices


class EmeliaSimWorld:
    """Nominal 1 kHz MuJoCo physics world for Unitree G1 + target object."""

    def __init__(self, obj_name: str, offwidth: int = 960, offheight: int = 540):
        self.obj_name = obj_name
        self.spec = OBJECTS[obj_name]
        xml, self.box_vertices = build_scene_xml(obj_name, offwidth=offwidth, offheight=offheight)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.model.opt.timestep = C.PHYSICS_DT
        self.data = mujoco.MjData(self.model)

        m = self.model
        joints = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in C.JOINT_NAMES]
        self.qadr = np.array([m.jnt_qposadr[j] for j in joints])
        self.vadr = np.array([m.jnt_dofadr[j] for j in joints])
        m.dof_armature[self.vadr] = C.ARMATURE
        m.jnt_actfrcrange[np.asarray(joints)[[0, 6]]] = [-139.0, 139.0]
        m.dof_damping[self.vadr] = 0.0
        m.dof_frictionloss[self.vadr] = 0.0
        m.geom_friction[:, 0] = 1.0
        m.geom_friction[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "box_geom"), 0] = self.spec["friction"]

        self.act = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in C.JOINT_NAMES])
        self.box_q = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "box_free")]
        self.box_v = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "box_free")]
        self.goal_mocap = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "goal_marker")]

        self.kp = C.KP.astype(np.float64)
        self.kd = C.KD.astype(np.float64)
        self.effort = C.SIM_EFFORT_FRACTION * C.EFFORT_LIMIT.astype(np.float64)
        self.upright_frame = BOX_FRAMES[self.spec["box_frame"]]
        if obj_name == "smallbox":
            self.upright_frame = Rotation.from_euler("z", 90.0, degrees=True).as_matrix() @ self.upright_frame
        self.time = 0.0

    def q(self): return self.data.qpos[self.qadr].copy()
    def qd(self): return self.data.qvel[self.vadr].copy()
    def base_pos(self): return self.data.qpos[0:3].copy()
    def base_quat_xyzw(self):
        w, x, y, z = self.data.qpos[3:7]
        return np.array([x, y, z, w], dtype=np.float64)
    def omega_body(self): return self.data.qvel[3:6].copy()
    def box_pos(self): return self.data.qpos[self.box_q:self.box_q + 3].copy()
    def box_quat_xyzw(self):
        w, x, y, z = self.data.qpos[self.box_q + 3:self.box_q + 7]
        return np.array([x, y, z, w], dtype=np.float64)

    def reset_standing(self, box_x: float = 0.45, box_y: float = 0.0, box_yaw_deg: float = 0.0, goal_xy=(1.2, 0.0)):
        mujoco.mj_resetData(self.model, self.data)
        self.time = 0.0
        # Place G1 upright at origin in SONIC default standing pose
        self.data.qpos[0:3] = [0.0, 0.0, 0.793]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[self.qadr] = SONIC_DEFAULT_Q
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        # Place box upright resting cleanly on floor in front of robot
        rot = Rotation.from_euler("z", box_yaw_deg, degrees=True).as_matrix() @ self.upright_frame
        z_rest = -float((self.box_vertices @ rot.T)[:, 2].min())
        q_xyzw = Rotation.from_matrix(rot).as_quat()
        self.data.qpos[self.box_q:self.box_q + 3] = [box_x, box_y, z_rest]
        self.data.qpos[self.box_q + 3:self.box_q + 7] = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]
        self.data.qvel[self.box_v:self.box_v + 6] = 0.0

        # Place goal marker at target XY (and resting height)
        goal = np.array([goal_xy[0], goal_xy[1], z_rest], dtype=np.float64)
        self.data.mocap_pos[self.goal_mocap] = [goal[0], goal[1], 0.008]
        mujoco.mj_forward(self.model, self.data)

        # Brief 300 ms PD settle so feet & box make clean floor contact
        for _ in range(300):
            self.substep(SONIC_DEFAULT_Q)
        self.time = 0.0
        return goal

    def substep(self, q_des: np.ndarray):
        tau = self.kp * (q_des - self.data.qpos[self.qadr]) - self.kd * self.data.qvel[self.vadr]
        self.data.ctrl[self.act] = np.clip(tau, -self.effort, self.effort)
        mujoco.mj_step(self.model, self.data)
        self.time += C.PHYSICS_DT


class HeadlessRecorder:
    """Headless MuJoCo camera recorder writing H.264/MP4 video."""

    def __init__(self, world: EmeliaSimWorld, path: Path, width: int = 960, height: int = 540, fps: int = 25):
        self.world = world
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.width, self.height, self.fps = width, height, fps
        self.renderer = mujoco.Renderer(world.model, height=height, width=width)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.azimuth = 135.0
        self.cam.elevation = -22.0
        self.cam.distance = 3.6
        self.frames = []

    def capture(self, hud_lines: list[str] | None = None):
        mid = 0.5 * (self.world.base_pos() + self.world.box_pos())
        self.cam.lookat[:] = [mid[0], mid[1], 0.55]
        self.renderer.update_scene(self.world.data, self.cam)
        rgb = self.renderer.render().copy()
        if hud_lines:
            try:
                import cv2
                for idx, line in enumerate(hud_lines):
                    y = 28 + idx * 24
                    cv2.putText(rgb, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(rgb, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 248, 250), 1, cv2.LINE_AA)
            except Exception:
                pass
        self.frames.append(rgb)

    def close(self):
        self.renderer.close()
        if not self.frames:
            return
        # Prefer imageio (H.264) if installed, else fall back to OpenCV mp4v
        try:
            import imageio.v2 as imageio
            with imageio.get_writer(str(self.path), fps=self.fps, codec="libx264", quality=7, macro_block_size=1) as w:
                for f in self.frames:
                    w.append_data(f)
            return
        except Exception:
            pass
        import cv2
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(self.path), fourcc, self.fps, (self.width, self.height))
        for f in self.frames:
            writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        writer.release()


def run_episode(
    task_name: str,
    goal_xy: tuple[float, float],
    model_path: Path,
    out_video: Path | None = None,
    viewer: bool = False,
    box_x: float = 0.45,
    box_y: float = 0.0,
    box_yaw_deg: float = 0.0,
    duration_s: float = 12.0,
    width: int = 960,
    height: int = 540,
) -> dict:
    task = TASKS[task_name]
    obj_name = task["object"]
    spec = OBJECTS[obj_name]

    world = EmeliaSimWorld(obj_name, offwidth=width, offheight=height)
    goal = world.reset_standing(box_x=box_x, box_y=box_y, box_yaw_deg=box_yaw_deg, goal_xy=goal_xy)

    student = UltraStudent(
        str(model_path),
        group="A",
        size_cm=spec["size_cm"],
        box_frame="measured",
        intent=task["intent"],
        keyframes=None,
        noise_scale=0.0,
        diffusion_noise=False,
        show_intent=True,
    )
    student.world = align(world.base_pos(), world.base_quat_xyzw())
    student.reset()

    rec = HeadlessRecorder(world, out_video, width=width, height=height, fps=25) if (out_video and not viewer) else None
    substeps = int(round(C.CONTROL_DT / C.PHYSICS_DT))
    total_ticks = int(round(duration_s / C.CONTROL_DT))

    min_err = float("inf")
    fell = False
    settled_ticks = 0
    done_time = None

    def step_once(tick: int) -> tuple[float, bool]:
        nonlocal min_err, fell, settled_ticks, done_time
        m = {
            "q": world.q(),
            "qd": world.qd(),
            "omega_body": world.omega_body(),
            "base_quat_xyzw": world.base_quat_xyzw(),
            "base_pos": world.base_pos(),
            "box_pos": world.box_pos(),
            "box_quat_xyzw": world.box_quat_xyzw(),
            "goal": goal,
        }
        q_des = student.act(m)
        for _ in range(substeps):
            world.substep(q_des)

        box_err = float(np.linalg.norm(world.box_pos()[:2] - goal[:2]))
        min_err = min(min_err, box_err)
        if world.base_pos()[2] < 0.40:
            fell = True
        if box_err < 0.20 and np.linalg.norm(world.data.qvel[world.box_v:world.box_v + 3]) < 0.08:
            settled_ticks += 1
            if settled_ticks >= 25 and done_time is None:
                done_time = world.time
        else:
            settled_ticks = 0

        if rec is not None and tick % 2 == 0:
            status = "PLACED" if done_time is not None else ("FELL" if fell else "RUNNING")
            rec.capture([
                f"Emelia GR_e16000 | {task_name} | goal=({goal[0]:.2f}, {goal[1]:.2f}) m",
                f"t={world.time:5.2f}s | box_err={box_err*100:5.1f} cm | pelvis_z={world.base_pos()[2]:.2f} m | {status}",
            ])
        return box_err, (fell or (done_time is not None and world.time >= done_time + 1.0))

    if viewer:
        import mujoco.viewer
        with mujoco.viewer.launch_passive(world.model, world.data) as v:
            for tick in range(total_ticks):
                if not v.is_running():
                    break
                t0 = time.perf_counter()
                _, stop = step_once(tick)
                v.sync()
                dt = C.CONTROL_DT - (time.perf_counter() - t0)
                if dt > 0:
                    time.sleep(dt)
                if stop:
                    break
    else:
        for tick in range(total_ticks):
            _, stop = step_once(tick)
            if stop:
                break
        if rec is not None:
            rec.close()

    final_err = float(np.linalg.norm(world.box_pos()[:2] - goal[:2]))
    success = (min_err < 0.20) and (not fell)
    return {
        "task": task_name,
        "goal_xy": [float(goal[0]), float(goal[1])],
        "success": success,
        "fell": fell,
        "min_xy_err_cm": round(min_err * 100.0, 2),
        "final_xy_err_cm": round(final_err * 100.0, 2),
        "duration_s": round(world.time, 2),
        "video": str(out_video) if (out_video and not viewer) else None,
    }


def main():
    p = argparse.ArgumentParser(description="Emelia GR_e16000 MuJoCo Sim2Sim (headless video or interactive viewer)")
    p.add_argument("--task", choices=list(TASKS.keys()), default="largebox_carry", help="Locomanipulation task")
    p.add_argument("--goal", type=float, nargs=2, metavar=("X", "Y"), default=None,
                   help="Target box XY in robot start frame [m], e.g. --goal 1.2 0.3")
    p.add_argument("--box-x", type=float, default=0.45, help="Initial box X in front of robot [m] (default: 0.45)")
    p.add_argument("--box-y", type=float, default=0.0, help="Initial box Y offset [m] (default: 0.0)")
    p.add_argument("--box-yaw", type=float, default=0.0, help="Initial box yaw [deg] (default: 0.0)")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to GR_e16000.onnx")
    p.add_argument("--out", type=Path, default=None, help="Output MP4 path (headless mode; default: sim2sim_<task>.mp4)")
    p.add_argument("--duration", type=float, default=12.0, help="Max episode duration [s] (default: 12.0)")
    p.add_argument("--viewer", action="store_true", help="Launch interactive MuJoCo viewer instead of headless MP4")
    p.add_argument("--force", action="store_true", help="Allow goal outside recommended reachable radius")
    args = p.parse_args()

    if not args.model.exists():
        print(f"ERROR: model not found: {args.model}", file=sys.stderr)
        print("Download GR_e16000.onnx first: python deploy/download_models.py", file=sys.stderr)
        sys.exit(1)

    task = TASKS[args.task]
    goal_xy = tuple(args.goal) if args.goal is not None else task["default_goal"]
    dist = float(np.hypot(goal_xy[0], goal_xy[1]))
    if not args.force and not (task["r_min"] <= dist <= task["r_max"]):
        print(
            f"ERROR: goal ({goal_xy[0]:.2f}, {goal_xy[1]:.2f}) has radius {dist:.2f} m, "
            f"outside recommended range [{task['r_min']:.2f}, {task['r_max']:.2f}] m for {args.task}. "
            f"Pass --force to override.",
            file=sys.stderr,
        )
        sys.exit(2)

    out_video = None if args.viewer else (args.out or Path(f"sim2sim_{args.task}.mp4"))
    res = run_episode(
        task_name=args.task,
        goal_xy=goal_xy,
        model_path=args.model,
        out_video=out_video,
        viewer=args.viewer,
        box_x=args.box_x,
        box_y=args.box_y,
        box_yaw_deg=args.box_yaw,
        duration_s=args.duration,
    )
    print(
        f"[{res['task']}] goal=({res['goal_xy'][0]:.2f}, {res['goal_xy'][1]:.2f}) m | "
        f"success={res['success']} | fell={res['fell']} | "
        f"min_err={res['min_xy_err_cm']:.1f} cm | final_err={res['final_xy_err_cm']:.1f} cm | "
        f"t={res['duration_s']:.2f}s"
    )
    if res["video"]:
        print(f"Saved headless MuJoCo video: {res['video']}")


if __name__ == "__main__":
    main()
