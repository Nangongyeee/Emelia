"""Gen4 student: raw measurements -> ONNX action sampler -> absolute PD target."""
from __future__ import annotations

import numpy as np

from . import contract as C
from .observation import RawHistory, build_condition, raw_frame


class Student:
    def __init__(self, model_path: str, size_cm=C.TRAINING_LARGEBOX_SIZE_CM, noise='fresh', seed=0, smooth=1.0,
                 qd_alpha=1.0):
        """model_path: .onnx (onnxruntime, sim) or .plan (TensorRT, robot).
        qd_alpha: EMA on the joint velocity the student sees (1.0 = raw = training). The real G1's measured qd
        spikes to +-6 rad/s while the joint moves < 3 rad/s (backlash during torque reversals); replaying the real
        log with qd EMA 0.3 halves the tick-to-tick action jumps (tools/replay_qd_filter.py)."""
        self.smooth = smooth          # executed = smooth * new + (1 - smooth) * previous; 1.0 = training
        self.qd_alpha, self.qd_filtered = qd_alpha, None
        self.max_step = None          # rad per 17 ms tick; None = training (no limit)
        self.slew_joints = slice(0, 29)  # joints the slew limit applies to
        if model_path.endswith('.plan'):
            from .trt_engine import FixedTensorRtModel
            trt = FixedTensorRtModel(model_path)
            self.inputs = set(trt.inputs)
            self.run = lambda feed: trt(**feed)['action'][0]
        else:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(model_path, options, providers=['CPUExecutionProvider'])
            self.inputs = {x.name for x in session.get_inputs()}
            self.run = lambda feed: session.run(['action'], feed)[0][0]
        self.size_cm = np.asarray(size_cm, dtype=np.float32)
        self.noise, self.rng = noise, np.random.default_rng(seed)
        self.fixed_noise = self.rng.standard_normal((1, 29)).astype(np.float32)
        self.history = RawHistory()
        self.reset()

    def reset(self) -> None:
        """Next act() starts a new episode: its frame is repeated 11x with zero previous action."""
        self.previous_action = np.zeros(29)
        self.history.frames = None
        self.qd_filtered = None

    def act(self, measurement: dict) -> np.ndarray:
        """Current measurement -> q_des (29). Called once per 17 ms control period."""
        if self.history.ready:
            self.history.push(self._raw(measurement))
        else:
            self.history.reset(self._raw(measurement))
        inputs = build_condition(self.history.frames, self.size_cm)
        if 'initial_noise' in self.inputs:              # gen4 diffusion sampler; the SONIC-token student has no noise input
            inputs['initial_noise'] = self.fixed_noise if self.noise == 'fixed' else self.rng.standard_normal((1, 29)).astype(np.float32)
        if 'intent_id' in self.inputs:                  # five-task students (sonicq5): carry 0, push 1; deploy carries
            inputs['intent_id'] = np.zeros(1, dtype=np.int64)
        action = np.clip(self.run(inputs), -1, 1)
        if self.history.frames[-2, 78:].any():          # no filtering on the first tick of an episode
            action = self.smooth * action + (1 - self.smooth) * self.previous_action
            if self.max_step is not None:               # slew limit on the PD target: |dq_des| <= max_step rad/tick
                limit = np.full(29, np.inf); limit[self.slew_joints] = self.max_step / C.ACTION_SCALE
                action = self.previous_action + np.clip(action - self.previous_action, -limit, limit)
        self.previous_action = action                   # the model sees what was executed
        return C.action_to_target(action)

    def _raw(self, m: dict) -> np.ndarray:
        qd = np.asarray(m['qd'], float)
        self.qd_filtered = qd if self.qd_filtered is None else self.qd_alpha * qd + (1 - self.qd_alpha) * self.qd_filtered
        return raw_frame(m['q'], self.qd_filtered, m['omega_body'], m['base_quat_xyzw'], m['base_pos'],
                         m['box_pos'], m['box_quat_xyzw'], m['goal'], self.previous_action)
