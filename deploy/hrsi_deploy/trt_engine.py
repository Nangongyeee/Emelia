"""Fixed-shape TensorRT 10 runner using only NumPy and libcudart."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np


class _CudaRuntime:
    HOST_TO_DEVICE = 1
    DEVICE_TO_HOST = 2

    def __init__(self):
        self.lib = ctypes.CDLL("libcudart.so")
        self.lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.cudaFree.argtypes = [ctypes.c_void_p]
        self.lib.cudaMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                             ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
        self.lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        self.lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]

    def check(self, code, operation):
        if code != 0:
            raise RuntimeError(f"CUDA failure {code} during {operation}")

    def malloc(self, size):
        pointer = ctypes.c_void_p()
        self.check(self.lib.cudaMalloc(ctypes.byref(pointer), int(size)), "cudaMalloc")
        return pointer

    def stream(self):
        pointer = ctypes.c_void_p()
        self.check(self.lib.cudaStreamCreate(ctypes.byref(pointer)), "cudaStreamCreate")
        return pointer

    def copy_async(self, destination, source, size, direction, stream):
        self.check(self.lib.cudaMemcpyAsync(destination, source, int(size), direction, stream),
                   "cudaMemcpyAsync")

    def synchronize(self, stream):
        self.check(self.lib.cudaStreamSynchronize(stream), "cudaStreamSynchronize")


class FixedTensorRtModel:
    def __init__(self, path: str | Path):
        import tensorrt as trt

        self.trt = trt
        self.cuda = _CudaRuntime()
        self.runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"failed to deserialize TensorRT engine: {path}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("failed to create TensorRT execution context")
        self.stream = self.cuda.stream()
        self.inputs, self.outputs, self.buffers = {}, {}, {}
        for index in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(index)
            shape = tuple(int(value) for value in self.engine.get_tensor_shape(name))
            if any(value <= 0 for value in shape):
                raise RuntimeError(f"engine tensor is not fixed-shape: {name}={shape}")
            dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
            host = np.empty(shape, dtype=dtype)
            device = self.cuda.malloc(host.nbytes)
            self.buffers[name] = (host, device)
            self.context.set_tensor_address(name, int(device.value))
            target = self.inputs if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else self.outputs
            target[name] = (shape, dtype)

    def __call__(self, **inputs):
        if set(inputs) != set(self.inputs):
            raise ValueError(f"TensorRT input names differ: {sorted(inputs)} != {sorted(self.inputs)}")
        for name, (shape, dtype) in self.inputs.items():
            value = np.ascontiguousarray(inputs[name], dtype=dtype)
            if value.shape != shape:
                raise ValueError(f"TensorRT input {name} shape {value.shape} != {shape}")
            host, device = self.buffers[name]
            np.copyto(host, value)
            self.cuda.copy_async(device, ctypes.c_void_p(host.ctypes.data), host.nbytes,
                                 self.cuda.HOST_TO_DEVICE, self.stream)
        if not self.context.execute_async_v3(stream_handle=int(self.stream.value)):
            raise RuntimeError("TensorRT execute_async_v3 failed")
        for name in self.outputs:
            host, device = self.buffers[name]
            self.cuda.copy_async(ctypes.c_void_p(host.ctypes.data), device, host.nbytes,
                                 self.cuda.DEVICE_TO_HOST, self.stream)
        self.cuda.synchronize(self.stream)
        return {name: self.buffers[name][0].copy() for name in self.outputs}

    def close(self):
        stream = getattr(self, "stream", None)
        if stream is not None:
            self.cuda.lib.cudaStreamDestroy(stream)
            self.stream = None
        for _, device in getattr(self, "buffers", {}).values():
            self.cuda.lib.cudaFree(device)
        self.buffers = {}

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
