"""Reference outputs of a deployment ONNX for real/build_engine.py's TensorRT parity check (run on the training server).

usage: python robot/parity_inputs.py model.onnx inputs.npz out.npz
inputs.npz: physical model inputs, one row per sample (e.g. the G4 export's held-out teacher histories).
Saves the inputs, onnxruntime's action, FSQ integer codes and pre-round values u (the 'Round' node's input).
"""
import sys

import numpy as np
import onnx
import onnxruntime as ort

model_path, inputs_path, out_path = sys.argv[1:4]
graph = onnx.load(model_path)
rnd = [n for n in graph.graph.node if n.op_type == 'Round']
assert len(rnd) == 1
graph.graph.output.append(onnx.helper.make_tensor_value_info(rnd[0].input[0], onnx.TensorProto.FLOAT, [1, 2, 32]))
session = ort.InferenceSession(graph.SerializeToString(), providers=['CPUExecutionProvider'])
names = [x.name for x in session.get_inputs()]
x = dict(np.load(inputs_path))
rows = [session.run(['action', 'fsq_integer_codes', rnd[0].input[0]], {k: x[k][i:i + 1] for k in names})
        for i in range(len(x[names[0]]))]
action, codes, u = (np.concatenate(v) for v in zip(*rows))
np.savez(out_path, **{k: x[k] for k in names}, action=action, codes=codes, u=u)
print(f'{len(action)} samples -> {out_path}; min distance of u to a rounding boundary {np.abs(u - np.floor(u) - .5).min():.2e}')
