"""One-thread ONNX sessions; tests may select a visible CUDA device without changing deployment defaults."""
import os


def session(path):
    import onnxruntime as ort
    options=ort.SessionOptions()
    options.intra_op_num_threads=options.inter_op_num_threads=1
    device=os.environ.get('HRSI_ORT_DEVICE')
    providers=['CPUExecutionProvider'] if device is None else [
        ('CUDAExecutionProvider',dict(device_id=int(device),use_tf32=0,arena_extend_strategy='kSameAsRequested')),
        'CPUExecutionProvider']
    s=ort.InferenceSession(str(path),options,providers=providers)
    if device is not None:assert 'CUDAExecutionProvider' in s.get_providers(),s.get_providers()
    return s
