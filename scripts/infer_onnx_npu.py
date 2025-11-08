
import argparse, time, numpy as np
from PIL import Image
import onnxruntime as ort

def preprocess(image_path):
    img = Image.open(image_path).convert("RGB").resize((224,224))
    arr = np.array(img).astype(np.float32)/255.0
    # normalize as in torchvision
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean)/std
    arr = arr.transpose(2,0,1)[None, ...]
    return arr

def pick_provider(preferred):
    available = ort.get_available_providers()
    for p in preferred:
        if p in available:
            return p
    return available[0]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--provider", default=None,
                   help="AMDExecutionProvider | DmlExecutionProvider | CUDAExecutionProvider | CPUExecutionProvider")
    args = p.parse_args()

    preferred = ["AMDExecutionProvider","DmlExecutionProvider","CUDAExecutionProvider","CPUExecutionProvider"]
    provider = args.provider or pick_provider(preferred)
    print("Using provider:", provider)

    sess = ort.InferenceSession(args.model, providers=[provider])
    x = preprocess(args.image)
    input_name = sess.get_inputs()[0].name

    # warmup
    for _ in range(3):
        _ = sess.run(None, {input_name: x})

    t0 = time.perf_counter()
    y = sess.run(None, {input_name: x})
    dt = (time.perf_counter() - t0)*1000
    print(f"Inference time: {dt:.2f} ms")
    print("Output shape:", [a.shape for a in y])

if __name__ == "__main__":
    main()
