"""ultra-student (ULTRA VAE student, e1000 teacher, 2026-11-01): raw measurements -> the 1130-D training observation
-> ONNX / TensorRT (prior mean, zero VAE noise, mean action) -> absolute PD target.

The observation is the IsaacGym student observation (ultra_student/student_obs.py on ultra_g1_distill_obj_v2vae.py)
without noise, built from what the robot measures:
  [0:3]       root goal                 0 (masked); keyframes 'box+pelvis': pelvis - keyframe pelvis (world xy), yaw diff
  [3:7]       command                   [intent, 0, 0, 0] (carry 0, push 1); masked for A unless show_intent
  [7:38]      local keyframe goal       0 (masked; dense per-frame joint targets, never given)
  [38:1050]   body: this tick's proprio frame (92) + 10 past frames, oldest first. Frame = pelvis angular velocity in
              the WORLD frame 3 | roll, pitch 2 | q 29 | qd 29 (waist x0.05) | previous action 29
  [1050:1071] box, pelvis heading frame: goal - box 3 (goal = placement point, or the keyframe box) | goal rotation 6
              (0, masked) | box - pelvis 3 (z = box height) |
              box rotation (tangent, normal: its x and z axes) 6 | box size 3 [m]
  [1071:1130] mask bits: root goal 3, local goal 31, to-goal 3, goal rotation 6, box position 3, box rotation+size 9,
              command 4. Masked inputs do not reach the network (zeroed and their tokens scaled to 0).
History as IsaacGym keeps it: the past frames are the buffer before this tick's frame is appended. The first tick of an
episode sees zeros, the second ten copies of the first frame, the third ten copies of the second, then a rolling window.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from . import contract as C

SEGMENTS = (3, 31, 3, 6, 3, 9, 4)
# The box frame the student sees, applied on the right of the measured one. 'measured': as is (the calibrated cube frame,
# z up, as sonicq5 is deployed; or the reference's own box frame in the sims). 'training': the cube frame turned into the
# training large box's mesh frame as the references carry it (faces 1 left, 2 forward, 3 down; contract.py): the large
# box's z axis points down in every training reference (largebox |z . down| >= 0.98), the small box's up.
# 'crate': the cube frame turned into the plastic crate's mesh frame as its carry references hold it (mesh y up in all
# 1614 of them; columns = mesh axes in the cube frame).
# 'suitcase': the calibrated cube frame turned into suitcase_100_100_100.obj's mesh frame (OBB fitted to the scanned
# mesh: row 0 = thickness 26.9 cm, row 1 = width 39.3 cm, row 2 = height 52.6 cm along mesh +Y; det = +1).
BOX_FRAMES = dict(
    measured=np.eye(3),
    training=C.TRAINING_LARGEBOX_FACES_AT_LIFT @ C.TRAINING_LARGEBOX_FACES,
    crate=np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]]),
    suitcase=np.array([[-0.737862, -0.030989, -0.674239],
                       [-0.674494, -0.002923,  0.738275],
                       [-0.024850,  0.999515, -0.018745]]),
)


def mask(group, keyframes=None, show_intent=False):
    """B: its training masks. A: ULTRA's sparse object_obs inputs (no root / local keyframe goal, no goal rotation),
    with the box position kept (our 9-D slot holds rotation + size, no position) and the command hidden (A's stage 2
    trains it hidden; it needs hand-to-box distances). A with keyframes (SparseReference): the to-goal slot holds the
    keyframe box; 'box+pelvis' also shows the pelvis keyframe (root goal, student_obs.A_SPARSE_MASKS). Never the dense
    per-frame joint targets (local goal). 'full' (sims only): every reference input of ULTRA's full_track but the
    command, i.e. also the per-frame joint targets and the keyframe box rotation; the rows need q (columns 17:46).
    show_intent (deployer-4 gait round GL / GR, 2026-11-12): A with the command shown, [intent, 0, 0, 0]."""
    full = keyframes == 'full'
    return np.repeat([keyframes in ('box+pelvis', 'full'), full, 1, full, 1, 1, group == 'B' or show_intent],
                     SEGMENTS).astype(np.float32)


def yaw(q):
    x, y, z, w = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class Observation:
    def __init__(self, group, size_cm, box_frame='measured', intent=0, keyframes=None, show_intent=False):
        self.mask, self.size, self.full = mask(group, keyframes, show_intent), np.asarray(size_cm, float) / 100, keyframes == 'full'
        self.command = np.array([intent, 0, 0, 0], float)
        self.box_frame = BOX_FRAMES[box_frame] if isinstance(box_frame, str) else np.asarray(box_frame)
        self.reset()

    def reset(self):
        self.past, self.t = np.zeros((10, 92)), 0

    def __call__(self, m, previous_action, keyframe=None, local=None):
        """keyframe: a world-frame reference row (SparseReference) = pelvis pos 3 | pelvis quat 4 | box pos 3 | ...;
        then the root goal is ULTRA's (pelvis - keyframe pelvis in world xy, keyframe yaw - yaw, unwrapped) and the
        to-goal target is the keyframe box instead of m['goal']. local ('full'): the next reference row; then the local
        goal is ULTRA's (its roll, pitch - ours | q - its q) and the goal rotation the keyframe box's (heading frame)."""
        R = Rotation.from_quat(m['base_quat_xyzw'])
        x, y, z, w = m['base_quat_xyzw']
        roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
        qd = np.array(m['qd'], float); qd[12:15] *= .05
        frame = np.concatenate([R.apply(m['omega_body']), [roll, pitch], m['q'], qd, previous_action])
        body = np.concatenate([frame, self.past.ravel()])
        self.past = np.tile(frame, (10, 1)) if self.t <= 1 else np.vstack([self.past[1:], frame])
        self.t += 1
        forward = R.apply([1, 0, 0])
        H = Rotation.from_euler('z', -np.arctan2(forward[1], forward[0])).as_matrix()
        box, base, goal = (np.asarray(m[k], float) for k in ('box_pos', 'base_pos', 'goal'))
        root_goal = np.zeros(3)
        if keyframe is not None:
            root_goal = np.r_[base[:2] - keyframe[:2], yaw(keyframe[3:7]) - yaw(m['base_quat_xyzw'])]
            goal = keyframe[7:10]
        rel = box - base; rel[2] = box[2]
        box_rot = Rotation.from_quat(m['box_quat_xyzw']).as_matrix() @ self.box_frame       # the training mesh frame
        rot = H @ box_rot
        local_goal, rot_to_goal = np.zeros(31), np.zeros(6)
        if local is not None:                     # ULTRA: heading x (keyframe box^-1 x box) x heading^-1, tan-norm
            lx, ly, lz, lw = local[3:7]
            local_goal = np.r_[np.arctan2(2 * (lw * lx + ly * lz), 1 - 2 * (lx * lx + ly * ly)) - roll,
                               np.arcsin(np.clip(2 * (lw * ly - lz * lx), -1, 1)) - pitch, np.asarray(m['q']) - local[17:46]]
            diff = H @ Rotation.from_quat(keyframe[10:14]).as_matrix().T @ box_rot @ H.T     # keyframe: already mesh frame
            rot_to_goal = np.r_[diff[:, 0], diff[:, 2]]
        task = np.concatenate([H @ (goal - box), rot_to_goal, H @ rel, rot[:, 0], rot[:, 2], self.size])
        return np.concatenate([root_goal, self.command, local_goal, body, task, self.mask]).astype(np.float32)


class SonicProprio:
    """sonic-ultra (2026-11-02): the 930-D SONIC proprio after the 1130-D observation, as sonicq/sonic_ultra/sonic_env.py
    builds it in training: 10 frames, current last (an episode's first frame fills all 10), of body angular velocity 3 |
    q - SONIC default 29 | qd 29 | previous action in SONIC units 29 (0 while it is all zero) | gravity in the body frame 3,
    IsaacLab order; each block flattened over the frames (sonicq5 src/sonic_proprio.py)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.h = None

    def __call__(self, m, previous_action):
        from .sonic import ACTION_SCALE, DEFAULT_Q, MJ_TO_IL
        previous = np.asarray(previous_action, float)
        previous = (3 * previous - DEFAULT_Q) / ACTION_SCALE if previous.any() else previous
        gravity = Rotation.from_quat(m['base_quat_xyzw']).inv().apply([0, 0, -1.])
        frame = np.concatenate([m['omega_body'], (np.asarray(m['q']) - DEFAULT_Q)[MJ_TO_IL], np.asarray(m['qd'])[MJ_TO_IL],
                                previous[MJ_TO_IL], gravity])
        self.h = np.tile(frame, (10, 1)) if self.h is None else np.vstack([self.h[1:], frame])
        return np.concatenate([self.h[:, a:b].ravel() for a, b in ((0, 3), (3, 32), (32, 61), (61, 90), (90, 93))])


# Reference rows, world frame: pelvis pos 3 | pelvis quat xyzw 4 | box pos 3 | box quat xyzw 4 | box velocity 3
# (hoi_data columns 0:7 and 71:81). library.npz (ultra_student/sparse_library.py): the large-box carry training references.
TAIL = 295                     # ULTRA's terminal hold under the SONIC executor (tail_reference.py)


def playback(rows):
    """Stored rows -> as the SONIC-executor training plays them: velocities x 17/20, then 295 frames of the last pose."""
    rows = np.array(rows, float); rows[:, 14:17] *= 17 / 20
    hold = np.repeat(rows[-1:], TAIL, 0); hold[:, 14:17] = 0
    return np.vstack([rows, hold])


class SparseReference:
    """ULTRA's keyframe goals (ultra_g1_distill_obj_v2vae.py _compute_observations_student): the reference advances one
    frame per control tick from the episode start; the keyframe is 60-119 frames ahead (box moving >= 0.2 m/s there) or
    120-239 (slower), held until its time comes, then the next one. rows: playback() output, world frame."""

    def __init__(self, rows, seed=0):
        self.rows, self.rng = rows, np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.t, self.left = 0, 0

    def __call__(self):
        last = len(self.rows) - 1
        self.left -= self.t > 0
        if self.t <= 1 or self.left <= 0:
            slow = np.linalg.norm(self.rows[min(self.t, last), 14:17]) < .2
            self.left = self.rng.integers(120, 240) if slow else self.rng.integers(60, 120)
        self.t += 1
        return self.rows[min(min(self.t - 1, last) + self.left, last)]


def heading(q):
    forward = Rotation.from_quat(q).apply([1, 0, 0])
    return np.arctan2(forward[..., 1], forward[..., 0])


# The student's world. Two of its inputs are not invariant to a turn of the world about z: the pelvis angular velocity
# and the root goal are world-frame. Every training reference starts facing -y (frame-0 heading -88..-91 deg), so the
# measurements are turned (and shifted) into a world where the handover pelvis is the reference's frame-0 pelvis.
TRAINING_HEADING = -np.pi / 2


def align(base_pos, base_quat, target_pos=(0., 0.), target_heading=TRAINING_HEADING):
    """(angle, shift) taking the measured world to the student's: the pelvis at base_pos / base_quat goes to target_pos
    (xy) facing target_heading."""
    angle = target_heading - heading(base_quat)
    return angle, np.asarray(target_pos)[:2] - Rotation.from_euler('z', angle).apply(base_pos)[:2]


def to_world(m, world):
    angle, shift = world
    turn = Rotation.from_euler('z', angle)
    p = lambda v: turn.apply(v) + [*shift, 0]
    q = lambda v: (turn * Rotation.from_quat(v)).as_quat()
    return {**m, 'base_pos': p(m['base_pos']), 'box_pos': p(m['box_pos']), 'goal': p(m['goal']),
            'base_quat_xyzw': q(m['base_quat_xyzw']), 'box_quat_xyzw': q(m['box_quat_xyzw'])}


def from_world(p, world):
    """A student-world point back in the measured world (e.g. the reference's placement point, for the conductor)."""
    angle, shift = world
    return Rotation.from_euler('z', -angle).apply(np.asarray(p) - [*shift, 0])


def start_target(rows, box_frame='training'):
    """Frame-0 box of a reference in its pelvis heading frame: x, y [m] and the yaw of its faces [deg] folded to +-45
    (a cube; robot/conductor.py box_in_robot_frame reads the real box the same way); and its end box x, y there.
    box_frame: the BOX_FRAMES key of the reference's object ('training' = the large box, 'crate')."""
    H = Rotation.from_euler('z', -heading(rows[0, 3:7]))
    x, y, _ = H.apply(rows[0, 7:10] - rows[0, 0:3])
    axis = C.TRAINING_LARGEBOX_FACES[0] if box_frame == 'training' else BOX_FRAMES[box_frame][0]   # a cube face in mesh axes
    face = (H * Rotation.from_quat(rows[0, 10:14])).apply(axis)
    return np.array([x, y, (np.degrees(np.arctan2(face[1], face[0])) + 45) % 90 - 45]), H.apply(rows[-1, 7:10] - rows[0, 0:3])[:2]


def attach(rows, base_pos, base_quat, box_quat, box_frame=BOX_FRAMES['training']):
    """One fixed trajectory on the measured robot and box, as sim/handover.deploy_episode does: (the student's box frame,
    its world). The world puts the measured pelvis on the trajectory's frame-0 pelvis (align); the box frame is the turn
    of a cube about its vertical axis (k x 90 deg) that brings the measured box nearest the trajectory's frame-0 box.
    The placement point in the measured world: from_world(rows[-1, 7:10], world)."""
    H = lambda q: Rotation.from_euler('z', -heading(q))
    reference = (H(rows[0, 3:7]) * Rotation.from_quat(rows[0, 10:14])).as_matrix()
    turns = [Rotation.from_euler('z', 90 * k, degrees=True).as_matrix() @ box_frame for k in range(4)]
    seen = (H(base_quat) * Rotation.from_quat(box_quat)).as_matrix()
    turn = max(turns, key=lambda T: np.trace(reference.T @ seen @ T))      # largest trace = smallest rotation angle
    return turn, align(base_pos, base_quat, rows[0, :3], heading(rows[0, 3:7]))


def runner(path):
    """(obs [1,W], vae_noise [1,64] or None) -> action (29): .plan = TensorRT (robot), .onnx = onnxruntime (sim).
    Models exported with --noise take vae_noise (None -> zeros); WAM takes noise [1,29]. W: 1130 (ultra-student) or 2060
    (sonic-ultra: + SonicProprio). Returns (run, takes_vae_noise, W); run.diffusion identifies WAM."""
    zero = np.zeros((1, 64), np.float32)
    if path.endswith('.plan'):
        from .trt_engine import FixedTensorRtModel
        trt = FixedTensorRtModel(path)
        if 'kvs' in trt.outputs:             # WAM as X_cond.plan + X_steps.plan: TensorRT 10.3 can't build it whole on the G1
            steps = FixedTensorRtModel(path.replace('_cond.plan', '_steps.plan'))
            run = lambda obs, n=None: steps(**trt(obs=obs), noise=np.zeros((1, 29), np.float32) if n is None else n)['action'][0]
            run.diffusion = True
            return run, False, trt.inputs['obs'][0][1]
        noisy = 'vae_noise' in trt.inputs
        diffusion = 'noise' in trt.inputs
        name = 'noise' if diffusion else 'vae_noise'
        default = np.zeros((1, 29), np.float32) if diffusion else zero
        run = lambda obs, n=None: trt(obs=obs, **({name: default if n is None else n} if noisy or diffusion else {}))['action'][0]
        run.diffusion = diffusion
        return run, noisy, trt.inputs['obs'][0][1]
    from .onnx_session import session as make_session
    session = make_session(path)
    inputs = {x.name: x.shape for x in session.get_inputs()}
    noisy = 'vae_noise' in inputs
    diffusion = 'noise' in inputs
    name = 'noise' if diffusion else 'vae_noise'
    default = np.zeros((1, 29), np.float32) if diffusion else zero
    run = lambda obs, n=None: session.run(['action'], {'obs': obs, **({name: default if n is None else n} if noisy or diffusion else {})})[0][0]
    run.diffusion = diffusion
    return run, noisy, inputs['obs'][1]


class UltraStudent:
    """The conductor's / sim's student interface (as Student): reset(), act(m) -> q_des, previous_action, max_step."""

    def __init__(self, model_path, group, size_cm, box_frame='measured', qd_alpha=1.0, intent=0, keyframes=None,
                 noise_scale=0., noise_off_above_m=None, noise_per_episode=False, diffusion_noise=True, show_intent=False):
        """keyframes (group A): None = the placement point alone; 'box' / 'box+pelvis' = keyframe goals from
        self.reference (a SparseReference, set before reset()). self.world: None or align(...), measurements are
        turned into the student's world. noise_scale: VAE noise ~ N(0, noise_scale^2) per tick, z = prior mean +
        prior std x noise (0 = the evaluated branch; training samples with 1); needs a model exported with --noise.
        noise_off_above_m: no noise while the box is more than this above its height at the first tick, i.e. while it is
        carried (None = noise throughout). Back on when the box comes down: without it the student stalls holding the
        box a few cm above the floor at the goal, as it stalls in the crouch (MuJoCo, 2026-11-01).
        noise_per_episode: as ULTRA's training (ultra_agent_distill_vae.py reset_vae_noise): one noise draw per episode
        (at reset), held for the whole episode; noise_off_above_m does not apply.
        diffusion_noise: WAM only, fresh N(0,I) every tick; False uses x_T=0 (independent of the VAE settings).
        show_intent: the command [intent, 0, 0, 0] is shown (models trained with it: GL / GR); intent carry 0 / push 1."""
        self.run, noisy, width = runner(model_path)
        self.diffusion_noise = diffusion_noise
        assert noisy or not noise_scale, f'{model_path} has no vae_noise input: export it with --noise'
        self.noise_scale, self.noise_off_above_m, self.noise_per_episode = noise_scale, noise_off_above_m, noise_per_episode
        self.reference, self.world = None, None
        self.observation = Observation(group, size_cm, box_frame, intent, keyframes, show_intent)
        self.sonic = SonicProprio() if width == 2060 else None     # sonic-ultra models
        self.qd_alpha, self.max_step = qd_alpha, None      # max_step: rad per tick on q_des, None = training
        self.rng = np.random.default_rng(0)                # set by the sims; a reproducible noise stream
        self.reset()

    def reset(self):
        self.observation.reset()
        if self.sonic is not None:
            self.sonic.reset()
        if self.reference is not None:
            self.reference.reset()
        self.previous_action, self.qd_filtered = np.zeros(29), None
        self.box_z0 = None
        self.episode_noise = (self.noise_scale * self.rng.standard_normal((1, 64))).astype(np.float32)

    def act(self, m):
        z = float(m['box_pos'][2])
        self.box_z0 = z if self.box_z0 is None else self.box_z0
        carried = self.noise_off_above_m is not None and z > self.box_z0 + self.noise_off_above_m
        qd = np.asarray(m['qd'], float)
        self.qd_filtered = qd if self.qd_filtered is None else self.qd_alpha * qd + (1 - self.qd_alpha) * self.qd_filtered
        keyframe = None if self.reference is None else self.reference()
        local = None                              # 'full': the reference row of the next tick (ULTRA's local goal)
        if self.observation.full:
            local = self.reference.rows[min(self.reference.t, len(self.reference.rows) - 1)]
        m = {**m, 'qd': self.qd_filtered}
        obs = self.observation(m if self.world is None else to_world(m, self.world), self.previous_action, keyframe, local)
        if self.sonic is not None:
            obs = np.concatenate([obs, self.sonic(m, self.previous_action)]).astype(np.float32)
        if self.noise_per_episode:
            noise = self.episode_noise if self.noise_scale else None
        else:
            noisy = self.noise_scale and not carried
            noise = (self.noise_scale * self.rng.standard_normal((1, 64))).astype(np.float32) if noisy else None
        if self.run.diffusion:
            noise = self.rng.standard_normal((1, 29)).astype(np.float32) if self.diffusion_noise else None
        action = np.clip(self.run(obs[None], noise), -1, 1)
        if self.max_step is not None and self.observation.t > 1:
            step = self.max_step / C.ACTION_SCALE
            action = self.previous_action + np.clip(action - self.previous_action, -step, step)
        self.previous_action = action                      # the model sees what was executed
        return C.action_to_target(action)
