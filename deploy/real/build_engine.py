"""Build the TensorRT engine with the same TensorRT the runtime imports (python3 tensorrt on the G1).

usage: python3 real/build_engine.py models/gen4_student.onnx models/gen4_student.plan [parity.npz]
  ultra-student: python3 real/build_engine.py models/X.onnx models/X.plan models/X.parity.npz
"""
import sys
import time

import numpy as np
import tensorrt as trt

onnx_path, plan_path = sys.argv[1:3]
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(0)
parser = trt.OnnxParser(network, logger)
assert parser.parse_from_file(onnx_path), [parser.get_error(i) for i in range(parser.num_errors)]
config = builder.create_builder_config()          # FP32: no precision change versus the checked ONNX
config.clear_flag(trt.BuilderFlag.TF32)           # TensorRT enables TF32 matmuls on Orin by default
open(plan_path, 'wb').write(builder.build_serialized_network(network, config))
print('built', plan_path, 'with TensorRT', trt.__version__)

sys.path.insert(0, '.')
from hrsi_deploy.trt_engine import FixedTensorRtModel  # noqa: E402
model = FixedTensorRtModel(plan_path)
if len(sys.argv) > 3 and 'codes' not in np.load(sys.argv[3]):
    # ultra-student (ultra_student/export_onnx.py writes X.parity.npz: IsaacGym observations, onnxruntime's actions)
    p = np.load(sys.argv[3])
    err = max(np.abs(model(**{k: p[k][i:i + 1] for k in model.inputs})['action'][0] - p['action'][i]).max()
              for i in range(len(p['obs'])))
    print(f'parity vs onnxruntime, {len(p["obs"])} IsaacGym observations (inputs {sorted(model.inputs)}): max action error {err:.2e}')
    assert err < 1e-4, 'TensorRT differs from onnxruntime'
elif len(sys.argv) > 3:
    # parity against onnxruntime (made on the training server, robot/parity_inputs.py): the same FSQ codes must give the
    # same action; a different code is only allowed where onnxruntime's pre-round value sits within 1e-4 of a half integer
    p = np.load(sys.argv[3])
    rows = []
    for i in range(len(p['action'])):
        out = model(**{k: p[k][i:i + 1] for k in model.inputs})
        flip = out['fsq_integer_codes'][0] != p['codes'][i]
        margin = np.abs(p['u'][i] - np.floor(p['u'][i]) - 0.5)
        rows.append((np.abs(out['action'][0] - p['action'][i]).max(), flip.sum(), bool((margin[flip] < 1e-4).all())))
    err, flips, near = map(np.array, zip(*rows))
    print(f'parity vs onnxruntime, {len(rows)} inputs: equal codes {int((flips == 0).sum())}, max action error there '
          f'{err[flips == 0].max():.2e}; differing codes {int((flips > 0).sum())}, all within 1e-4 of a boundary: {bool(near.all())}')
    assert err[flips == 0].max() < 1e-4 and near.all(), 'TensorRT differs from onnxruntime'
feed = {name: np.random.default_rng(0).standard_normal(shape).astype(dtype) for name, (shape, dtype) in model.inputs.items()}
if 'object_size_cm' in feed:
    feed['object_size_cm'][:] = 45
if 'intent_id' in feed:
    feed['intent_id'][:] = 0                      # carry; random ints would index outside the 2-row intent embedding
for _ in range(50):
    model(**feed)
t = time.perf_counter()
for _ in range(500):
    model(**feed)
print(f'python TensorRT call: {(time.perf_counter() - t) / 500 * 1e3:.2f} ms')
