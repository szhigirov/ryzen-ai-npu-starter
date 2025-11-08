
import onnxruntime as ort

print("ONNX Runtime version:", ort.__version__)
print("Available providers:", ort.get_available_providers())

try:
    sess = ort.InferenceSession(None)
except Exception:
    pass

preferred = [
    "AMDExecutionProvider",
    "DmlExecutionProvider",
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
]

print("\nPriority suggestion:", preferred)
