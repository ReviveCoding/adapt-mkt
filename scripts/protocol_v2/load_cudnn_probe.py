"""Directly probe the cuDNN sublibrary required by Meridian's JAX convolution."""

import ctypes

ctypes.CDLL("libcudnn_engines_tensor_ir.so.9")
print("cudnn_tensor_ir_loaded")
